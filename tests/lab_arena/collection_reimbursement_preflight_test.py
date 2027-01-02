from uuid import uuid4

import pytest

from lab_arena import collection_intake, contracts
from lab_arena.collection_pool import POOL_TERMS_BY_RATE, POOL_TERMS_PUBLISHED_RATE_HASH
from lab_arena import collection_reimbursement as reimbursement


HOTKEY = "5" + "1" * 47
TERMS = "sha256:" + "a" * 64
SIGNATURE = "b" * 128


def job_record(*, terms=TERMS, rate=15000, first_dispatch_at_unix_us=None):
    return {
        "job_id": str(uuid4()),
        "registration_id": str(uuid4()),
        "miner_hotkey": HOTKEY,
        "provider": "openrouter",
        "provider_key_id": str(uuid4()),
        "terms_sha256": terms,
        "reward_rate_bps": rate,
        "first_dispatch_at_unix_us": first_dispatch_at_unix_us,
    }


def agreement_for(job, *, timestamp=199, cap=120, **changes):
    body = {
        "schema": reimbursement.AGREEMENT_SCHEMA,
        "job_id": job["job_id"],
        "registration_id": job["registration_id"],
        "miner_hotkey": job["miner_hotkey"],
        "provider": job["provider"],
        "provider_key_id": job["provider_key_id"],
        "terms_sha256": job["terms_sha256"],
        "reward_rate_bps": job["reward_rate_bps"],
        "max_reimbursement_microusd": cap,
        **changes,
    }
    return contracts.build_signed_request(
        scope=collection_intake.SCOPE["register"],
        round_id=collection_intake.scope_id("live"),
        hotkey=job["miner_hotkey"],
        body=body,
        timestamp=timestamp,
        request_id="c" * 32,
        sign_message=lambda _: SIGNATURE,
    )


def verify_signature(hotkey, signature, message):
    return hotkey == HOTKEY and signature == "0x" + SIGNATURE and bool(message)


def native_acceptance_for(job, agreement, *, accepted_at_unix_us=199_000_100):
    return {
        "schema": reimbursement.ACCEPTANCE_SCHEMA,
        "status": "accepted",
        "job_id": job["job_id"],
        "registration_id": job["registration_id"],
        "miner_hotkey": job["miner_hotkey"],
        "provider": job["provider"],
        "provider_key_id": job["provider_key_id"],
        "terms_sha256": job["terms_sha256"],
        "reward_rate_bps": job["reward_rate_bps"],
        "agreement_request_id": agreement["request_id"],
        "agreement_sha256": contracts.request_bytes_hash(agreement),
        "max_reimbursement_microusd": agreement["body"]["max_reimbursement_microusd"],
        "accepted_at_unix_us": accepted_at_unix_us,
    }


def verify_native_acceptance(job, expected_hash, readback):
    if not isinstance(readback, dict) or readback.get("agreement_sha256") != expected_hash:
        raise ValueError("native row does not bind the exact signed agreement")
    if readback.get("job_id") != job["job_id"]:
        raise ValueError("native row belongs to another job")
    return readback


def verify_actual_cost(job, proof):
    # A native receipt verifier would check signed billing and its exact job/key.
    # The caller-supplied amount is deliberately ignored.
    if proof != {"job_id": job["job_id"], "receipt": "verified", "cost_microusd": 999999}:
        raise ValueError("receipt mismatch")
    return 100


def enable_test_terms(monkeypatch):
    monkeypatch.setattr(
        reimbursement,
        "APPROVED_REIMBURSEMENT_TERMS_HASHES",
        frozenset({TERMS}),
    )


def test_predispatch_validation_binds_signed_terms_to_native_acceptance(monkeypatch):
    enable_test_terms(monkeypatch)
    job = job_record()
    agreement = agreement_for(job, cap=120)
    native = native_acceptance_for(job, agreement)

    validated = reimbursement.validate_reimbursement_predispatch(
        job=job,
        agreement=agreement,
        native_readback=native,
        now_unix_us=200_000_000,
        verify_signature=verify_signature,
        verify_native_acceptance=verify_native_acceptance,
    )

    assert validated.job_id == job["job_id"]
    assert validated.registration_id == job["registration_id"]
    assert validated.miner_hotkey == HOTKEY
    assert validated.provider == "openrouter"
    assert validated.provider_key_id == job["provider_key_id"]
    assert validated.terms_sha256 == TERMS
    assert validated.max_reimbursement_microusd == 120
    assert validated.accepted_at_unix_us == 199_000_100
    assert validated.agreement_sha256 == native["agreement_sha256"]


def test_settlement_reuses_agreement_and_keeps_actual_cost_separate(monkeypatch):
    enable_test_terms(monkeypatch)
    job = job_record(first_dispatch_at_unix_us=201_000_000)
    agreement = agreement_for(job, cap=120)
    native = native_acceptance_for(job, agreement)

    settled = reimbursement.settle_reimbursement(
        job=job,
        agreement=agreement,
        native_readback=native,
        actual_cost_proof={"job_id": job["job_id"], "receipt": "verified", "cost_microusd": 999999},
        now_unix_us=205_000_000,
        verify_signature=verify_signature,
        verify_native_acceptance=verify_native_acceptance,
        verify_actual_cost=verify_actual_cost,
    )

    assert settled.actual_provider_cost_microusd == 100
    assert settled.uncapped_reward_target_microusd == 150
    assert settled.reward_target_microusd == 120
    assert settled.capped_amount_microusd == 30
    assert settled.first_dispatch_at_unix_us == 201_000_000


def test_agreed_ceiling_above_actual_reward_does_not_reduce_it(monkeypatch):
    enable_test_terms(monkeypatch)
    job = job_record(first_dispatch_at_unix_us=201_000_000)
    agreement = agreement_for(job, cap=200)
    settled = reimbursement.settle_reimbursement(
        job=job,
        agreement=agreement,
        native_readback=native_acceptance_for(job, agreement),
        actual_cost_proof={"job_id": job["job_id"], "receipt": "verified", "cost_microusd": 999999},
        now_unix_us=205_000_000,
        verify_signature=verify_signature,
        verify_native_acceptance=verify_native_acceptance,
        verify_actual_cost=verify_actual_cost,
    )
    assert settled.actual_provider_cost_microusd == 100
    assert settled.reward_target_microusd == settled.uncapped_reward_target_microusd == 150
    assert settled.capped_amount_microusd == 0


def test_current_enrollment_terms_do_not_authorize_a_cap():
    current_terms = {digest for _, digest in POOL_TERMS_BY_RATE.values()}
    current_terms.add(POOL_TERMS_PUBLISHED_RATE_HASH)
    assert reimbursement.APPROVED_REIMBURSEMENT_TERMS_HASHES == frozenset()
    assert not (current_terms & reimbursement.APPROVED_REIMBURSEMENT_TERMS_HASHES)
    assert "actual settled generator charges" in POOL_TERMS_BY_RATE[12500][0]
    assert "maximum reimbursement" not in POOL_TERMS_BY_RATE[12500][0]

    job = job_record(terms=POOL_TERMS_PUBLISHED_RATE_HASH)
    agreement = agreement_for(job)
    with pytest.raises(reimbursement.ReimbursementPreflightError, match="terms_not_approved"):
        reimbursement.validate_reimbursement_predispatch(
            job=job,
            agreement=agreement,
            native_readback=native_acceptance_for(job, agreement),
            now_unix_us=200_000_000,
            verify_signature=verify_signature,
            verify_native_acceptance=verify_native_acceptance,
        )


@pytest.mark.parametrize(
    ("job_change", "agreement_change", "error"),
    [
        ({"reward_rate_bps": 15001}, {}, "reward_rate_invalid"),
        ({"provider": "other"}, {}, "provider_invalid"),
        ({"job_id": str(uuid4())}, {}, "agreement_job_binding_invalid"),
        ({"registration_id": str(uuid4())}, {}, "agreement_job_binding_invalid"),
        ({"terms_sha256": "sha256:" + "d" * 64}, {}, "agreement_job_binding_invalid"),
        ({"reward_rate_bps": 13000}, {}, "agreement_job_binding_invalid"),
        ({"provider_key_id": str(uuid4())}, {}, "agreement_job_binding_invalid"),
        ({}, {"max_reimbursement_microusd": True}, "reimbursement_cap_invalid"),
        ({}, {"max_reimbursement_microusd": 0}, "reimbursement_cap_invalid"),
    ],
)
def test_preflight_rejects_mismatched_or_invalid_signed_terms(
    monkeypatch, job_change, agreement_change, error
):
    monkeypatch.setattr(
        reimbursement,
        "APPROVED_REIMBURSEMENT_TERMS_HASHES",
        frozenset({TERMS, "sha256:" + "d" * 64}),
    )
    original = job_record()
    agreement = agreement_for(original, **agreement_change)
    native = native_acceptance_for(original, agreement)
    job = {**original, **job_change}
    with pytest.raises(reimbursement.ReimbursementPreflightError, match=error):
        reimbursement.validate_reimbursement_predispatch(
            job=job,
            agreement=agreement,
            native_readback=native,
            now_unix_us=200_000_000,
            verify_signature=verify_signature,
            verify_native_acceptance=verify_native_acceptance,
        )


def test_preflight_rejects_started_jobs_and_changed_native_readback(monkeypatch):
    enable_test_terms(monkeypatch)
    started = job_record(first_dispatch_at_unix_us=199_000_200)
    agreement = agreement_for(started)
    with pytest.raises(reimbursement.ReimbursementPreflightError, match="already_dispatched"):
        reimbursement.validate_reimbursement_predispatch(
            job=started,
            agreement=agreement,
            native_readback=native_acceptance_for(started, agreement),
            now_unix_us=200_000_000,
            verify_signature=verify_signature,
            verify_native_acceptance=verify_native_acceptance,
        )

    job = job_record()
    agreement = agreement_for(job)
    native = native_acceptance_for(job, agreement)
    native["max_reimbursement_microusd"] += 1
    with pytest.raises(reimbursement.ReimbursementPreflightError, match="native_acceptance_binding_invalid"):
        reimbursement.validate_reimbursement_predispatch(
            job=job,
            agreement=agreement,
            native_readback=native,
            now_unix_us=200_000_000,
            verify_signature=verify_signature,
            verify_native_acceptance=verify_native_acceptance,
        )


def test_preflight_requires_server_acceptance_after_signature_and_exact_key_binding(monkeypatch):
    enable_test_terms(monkeypatch)
    job = job_record()
    agreement = agreement_for(job)
    too_early = native_acceptance_for(job, agreement, accepted_at_unix_us=199_000_000)
    with pytest.raises(reimbursement.ReimbursementPreflightError, match="acceptance_time_invalid"):
        reimbursement.validate_reimbursement_predispatch(
            job=job,
            agreement=agreement,
            native_readback=too_early,
            now_unix_us=200_000_000,
            verify_signature=verify_signature,
            verify_native_acceptance=verify_native_acceptance,
        )

    changed_key = native_acceptance_for(job, agreement)
    changed_key["provider_key_id"] = str(uuid4())
    with pytest.raises(reimbursement.ReimbursementPreflightError, match="native_acceptance_binding_invalid"):
        reimbursement.validate_reimbursement_predispatch(
            job=job,
            agreement=agreement,
            native_readback=changed_key,
            now_unix_us=200_000_000,
            verify_signature=verify_signature,
            verify_native_acceptance=verify_native_acceptance,
        )


def test_settlement_rejects_dispatch_before_or_at_acceptance_and_unverified_cost(monkeypatch):
    enable_test_terms(monkeypatch)
    job = job_record(first_dispatch_at_unix_us=199_000_100)
    agreement = agreement_for(job)
    native = native_acceptance_for(job, agreement)
    with pytest.raises(reimbursement.ReimbursementPreflightError, match="dispatch_precedes_agreement"):
        reimbursement.settle_reimbursement(
            job=job,
            agreement=agreement,
            native_readback=native,
            actual_cost_proof={},
            now_unix_us=205_000_000,
            verify_signature=verify_signature,
            verify_native_acceptance=verify_native_acceptance,
            verify_actual_cost=verify_actual_cost,
        )

    job["first_dispatch_at_unix_us"] = 201_000_000
    with pytest.raises(reimbursement.ReimbursementPreflightError, match="actual_cost_unverified"):
        reimbursement.settle_reimbursement(
            job=job,
            agreement=agreement,
            native_readback=native,
            actual_cost_proof={"job_id": str(uuid4()), "receipt": "verified", "cost_microusd": 100},
            now_unix_us=205_000_000,
            verify_signature=verify_signature,
            verify_native_acceptance=verify_native_acceptance,
            verify_actual_cost=verify_actual_cost,
        )


def test_preflight_rejects_bad_signature_and_bad_native_provenance(monkeypatch):
    enable_test_terms(monkeypatch)
    job = job_record()
    agreement = agreement_for(job)
    native = native_acceptance_for(job, agreement)
    with pytest.raises(reimbursement.ReimbursementPreflightError, match="agreement_signature_invalid"):
        reimbursement.validate_reimbursement_predispatch(
            job=job,
            agreement=agreement,
            native_readback=native,
            now_unix_us=200_000_000,
            verify_signature=lambda *_: False,
            verify_native_acceptance=verify_native_acceptance,
        )
    with pytest.raises(reimbursement.ReimbursementPreflightError, match="native_acceptance_unverified"):
        reimbursement.validate_reimbursement_predispatch(
            job=job,
            agreement=agreement,
            native_readback=native,
            now_unix_us=200_000_000,
            verify_signature=verify_signature,
            verify_native_acceptance=lambda *_: (_ for _ in ()).throw(ValueError("untrusted")),
        )
