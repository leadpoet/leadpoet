"""A finalized nonpayable run can release emission room while its unknown bill still holds miner funds."""

from psycopg2.extras import Json
import pytest

from lab_arena import weight_state
from tests.lab_arena.collection_rewards_test import BURN, GENESIS, SIGNER, valuation
from tests.lab_arena.collection_ordered_fallback_pg_test import install
from tests.lab_arena.collection_v3_governor_pg_test import (
    capacity,
    claim,
    db,
    digest,
    gov,
    pool,
)


def publish(p, epoch):
    basis = p.rpc("reward_quotes", epoch)
    signature = weight_state.build_accepted_weight_state(
        SIGNER,
        network="finney",
        genesis_hash=GENESIS,
        netuid=71,
        epoch=epoch,
        valid_from_block=50,
        valid_until_block=409,
        burn_hotkey=BURN,
        issued_at="2026-11-23T00:01:00Z",
        reward_basis=dict(
            basis, valuation=valuation(50) if basis["job_count"] else None
        ),
    )
    p.sql(
        "select public.lab_arena_publish_weight_state_v1('finney',71,%s,%s,%s)",
        (epoch, signature["state_hash"], Json(signature)),
    )
    return signature


def public_facts(p, job):
    return p.sql(
        """select jsonb_build_array(j.status,j.price_microusd,j.artifact_sha256,j.accepted_epoch,
                    c.reserved_microusd,r.cost_microusd,r.provider_id,
                    exists(select from collection_unsettled_standing_calls u
                           where(u.job_id,u.request_id)=(c.job_id,c.request_id)))
                    from collection_jobs j join collection_calls c using(job_id)
                    left join collection_call_receipts r using(job_id,request_id) where j.job_id=%s""",
        (job["job_id"],),
        owner=True,
    )


def test_only_signed_irrecoverable_failure_frees_future_rewards_not_the_miners_grant(
    gov,
):
    p = gov
    install(p, 785)
    capacity(p)
    token = "sha256:" + digest("nonpayable-lease")

    def failed(name, hold, artifact):
        j = claim(p, name, token=token)
        assert p.reserve(j, token, "generate-1", hold) == "reserved"
        p.record(j, token, "generate-1", None, "gen-" + name, status=502)
        p.rpc("finish", j["job_id"], token, "failed", Json({}), artifact, 201)
        return j

    closed = failed("terminal-unpriced", 10, None)
    interrupted = failed(
        "recoverable-unpriced", 20, "sha256:" + digest("stored-interruption")
    )
    earned = claim(p, "legitimate-graded-negative", token=token)
    assert p.reserve(earned, token, "earned", 10) == "reserved"
    p.record(earned, token, "earned", 10, "gen-qualified")
    p.finish(earned, token, epoch=201, passed=False)
    original = public_facts(p, closed)
    original_other = public_facts(p, interrupted)
    original_earning = public_facts(p, earned)
    assert original == [
        "failed",
        0,
        None,
        None,
        10,
        None,
        "gen-terminal-unpriced",
        True,
    ]
    assert original_earning[0] == "accepted" and original_earning[1] == 15

    def funding_room():
        return p.sql(
            "select collection_pool_available_v1(%s,null)",
            (closed["openrouter_key_id"],),
            owner=True,
        )

    signed_room = funding_room()
    assert capacity(p, 202)
    original_epoch = p.rpc("epoch_liability", 201)
    assert original_epoch == 60 and p.rpc("epoch_liability", 202) == 45
    install(p, 825)
    assert p.rpc("epoch_liability", 202) == 45  # no signed closure yet
    doc = publish(p, 202)
    assert (
        p.rpc("epoch_liability", 202) == 30
    )  # only the stored interruption retains future emission room
    assert p.rpc("epoch_liability", 201) == original_epoch
    assert (
        public_facts(p, closed) == original
        and public_facts(p, earned) == original_earning
    )
    assert (
        public_facts(p, interrupted) == original_other and funding_room() == signed_room
    )
    # The acceptance-only evidence path cannot promote this failed row without its original interruption.
    with pytest.raises(p.driver.Error, match="failed standing source mismatch"):
        p.sql(
            """insert into collection_verified_finalizations
              (job_id,interruption_sha256,manifest_sha256,training_status,source_epoch,target_microusd)
              values(%s,%s,%s,'accepted',202,15)""",
            (
                closed["job_id"],
                "sha256:" + digest("fake-source"),
                "sha256:" + digest("fake-manifest"),
            ),
            owner=True,
        )
    p.rpc(
        "settle_generation",
        closed["job_id"],
        "generate-1",
        "gen-terminal-unpriced",
        digest("generate-1response"),
        digest("verified-provider-read"),
        7,
    )
    assert public_facts(p, closed) == [
        "failed",
        0,
        None,
        None,
        10,
        7,
        "gen-terminal-unpriced",
        False,
    ]
    assert funding_room() == signed_room + 3 and p.rpc("epoch_liability", 202) == 30
    assert (
        p.sql(
            "select state_doc from lab_arena_accepted_weight_states where epoch=202",
            owner=True,
        )
        == doc
    )
    # A later application of this deployment preserves the initial effective epoch.
    assert capacity(p, 203)
    before = p.sql(
        "select pg_get_functiondef('public.collection_epoch_liability_v1(bigint)'::regprocedure)",
        owner=True,
    )
    install(p, 825)
    assert (
        p.sql(
            "select pg_get_functiondef('public.collection_epoch_liability_v1(bigint)'::regprocedure)",
            owner=True,
        )
        == before
    )
    assert p.rpc("epoch_liability", 203) == 30


def test_old_covered_provider_maximum_can_fund_a_new_native_claim_exactly_once(gov):
    p = gov
    install(p, 785)
    capacity(p)
    tk = "sha256:" + digest("unknown-final-bill")
    old = claim(p, "original-no-output", token=tk, cost=100)
    assert p.reserve(old, tk, "generate-1", 90) == "reserved"
    p.record(old, tk, "generate-1", None, "gen-original-unknown", status=502)
    p.rpc("finish", old["job_id"], tk, "failed", Json({}), None, 201)
    # The 90% cap is 180 here. The old 135 emission reserve blocks a 150 draw.
    assert capacity(p, 202, amount=200)
    signed = publish(p, 202)
    assert capacity(p, 203, amount=200)
    assert claim(p, "new-genuine-work", epoch=203, token=tk, cost=100) is None
    key = old["openrouter_key_id"]
    ask = "select collection_pool_available_v1(%s,null)"
    before = p.sql(ask, (key,), owner=True)
    install(p, 825)
    assert (
        p.rpc("epoch_liability", 202) == 135
    )  # original policy, before this deployment
    assert p.rpc("epoch_liability", 203) == 0
    assert p.sql(ask, (key,), owner=True) == before
    new = claim(p, "new-genuine-work", epoch=203, token=tk, cost=100)
    assert new and new["job_id"] != old["job_id"]
    assert claim(p, "over-cap", epoch=203, token=tk, cost=100) is None
    assert p.rpc("epoch_liability", 203) == 150
    assert p.reserve(new, tk, "real", 80) == "reserved"
    p.record(new, tk, "real", 70, "gen-new-priced")
    p.finish(new, tk, epoch=203)
    assert p.rpc("epoch_liability", 203) == 105
    assert p.rpc("reward_quotes", 204)["job_count"] == 1
    assert public_facts(p, old)[5] is None and public_facts(p, old)[7] is True
    assert p.sql(ask, (key,), owner=True) == before - 70
    assert (
        p.sql(
            "select state_doc from lab_arena_accepted_weight_states where epoch=202",
            owner=True,
        )
        == signed
    )


def test_late_bill_on_replayable_interruption_can_still_earn_its_full_target(gov):
    p = gov
    install(p, 785)
    capacity(p)
    tk = "sha256:" + digest("recoverable")
    j = claim(p, "real-completion", token=tk)
    src, manifest = ("sha256:" + digest(s) for s in ("src", "manifest"))
    assert p.reserve(j, tk, "generate-1", 80) == "reserved"
    p.record(j, tk, "generate-1", None, "gen-delayed")
    p.rpc("finish", j["job_id"], tk, "failed", Json({}), src, 201)
    assert capacity(p, 202)
    prior = publish(p, 202)
    install(p, 825)
    assert p.rpc("epoch_liability", 202) == 120
    p.rpc(
        "settle_generation",
        j["job_id"],
        "generate-1",
        "gen-delayed",
        digest("generate-1response"),
        digest("late"),
        45,
    )
    p.sql(
        """insert into collection_verified_finalizations
          (job_id,interruption_sha256,manifest_sha256,training_status,source_epoch,target_microusd)
          values(%s,%s,%s,'code_rejected',202,68)""",
        (j["job_id"], src, manifest),
        owner=True,
    )
    assert p.rpc("epoch_liability", 202) == 68
    assert p.rpc("reward_quotes", 203)["quotes_microusd"] == {j["miner_hotkey"]: 68}
    assert (
        p.sql(
            "select state_doc from lab_arena_accepted_weight_states where epoch=202",
            owner=True,
        )
        == prior
    )


def test_a_signature_before_terminal_completion_cannot_release_any_unknown_bill(gov):
    p = gov
    install(p, 785)
    capacity(p)
    tk = "sha256:" + digest("not-yet-terminal")
    j = claim(p, "boundary-race", token=tk)
    assert p.reserve(j, tk, "generate-1", 40) == "reserved"
    # The source quote was closed while a live job could still produce evidence.
    p.record(j, tk, "generate-1", None, "gen-inflight", status=502)
    assert capacity(p, 202)
    frozen = publish(p, 202)
    install(p, 825)
    assert p.rpc("epoch_liability", 202) == 150
    p.rpc("finish", j["job_id"], tk, "failed", Json({}), None, 201)
    assert p.rpc("epoch_liability", 202) == 60
    assert p.rpc("epoch_liability", 203) == 60
    assert (
        p.sql(
            "select state_doc from lab_arena_accepted_weight_states where epoch=202",
            owner=True,
        )
        == frozen
    )


def test_missing_database_artifact_is_never_sufficient_proof(gov):
    p = gov
    install(p, 785)
    capacity(p)
    token = "sha256:" + digest("positive-evidence")
    # Each source has the very same failed/zero/no-artifact tuple and a final
    # signed epoch. All multi-call jobs retain their holds.
    for name, state, cost, provider_id in (
        ("previous-success", 200, 1, "gen-paid"),
        ("unpriced-success", 200, None, "gen-unpriced"),
        ("lost-connection", 0, None, "gen-transport"),
        ("unacknowledged", None, None, None),
        ("nonzero-on-error", 502, 1, "gen-billed"),
        ("unidentified", 403, None, None),
        ("only-refusals", 403, 0, "gen-known-zero"),
    ):
        j = claim(p, name, token=token)
        assert p.reserve(j, token, "generate-1", 10) == "reserved"
        if state is not None:
            p.record(j, token, "generate-1", cost, provider_id, status=state)
        assert p.reserve(j, token, "generate-2", 10) == "reserved"
        p.record(j, token, "generate-2", None, "gen-" + name, status=502)
        p.rpc("finish", j["job_id"], token, "failed", Json({}), None, 201)
    capacity(p, 202)
    publish(p, 202)
    held = p.rpc("epoch_liability", 202)
    install(p, 825)
    assert p.rpc("epoch_liability", 202) == held
    assert (
        p.sql("select count(*)from collection_unsettled_standing_calls", owner=True)
        == 11
    )


def test_late_billing_cannot_reintroduce_a_released_multi_call_hold(gov):
    p = gov
    install(p, 785)
    capacity(p)
    tk = "sha256:" + digest("separate-calls")
    j = claim(p, "multiple-declines", token=tk)
    for request, hold in (("generate-1", 10), ("generate-2", 20)):
        assert p.reserve(j, tk, request, hold) == "reserved"
        p.record(j, tk, request, None, "gen-" + request, status=502)
    p.rpc("finish", j["job_id"], tk, "failed", Json({}), None, 201)
    other = claim(p, "non-generator", token=tk)
    assert p.reserve(other, tk, "grade-1", 10) == "reserved"
    p.record(other, tk, "grade-1", None, "gen-identifier", status=502)
    p.rpc("finish", other["job_id"], tk, "failed", Json({}), None, 201)
    capacity(p, 202)
    publish(p, 202)
    install(p, 825)
    assert p.rpc("epoch_liability", 202) == 60
    p.rpc(
        "settle_generation",
        j["job_id"],
        "generate-1",
        "gen-generate-1",
        digest("generate-1response"),
        digest("provider-statement"),
        7,
    )
    assert p.rpc("epoch_liability", 202) == 45
