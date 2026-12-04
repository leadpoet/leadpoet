"""Exercise route-interruption reimbursement against disposable PostgreSQL."""

import pytest
from psycopg2.extras import Json

from tests.lab_arena.collection_costly_outcome_admission_pg_test import draw, setup_grant
from tests.lab_arena.collection_nonpayable_emission_room_pg_test import publish
from tests.lab_arena.collection_ordered_fallback_pg_test import install
from tests.lab_arena.collection_single_cap_claim_pg_test import current, db, pool
from tests.lab_arena.collection_v3_governor_pg_test import capacity, digest


@pytest.fixture
def interrupted(current, request):
    p = current
    setup_grant(p)
    for migration in (785, 825, 851):
        install(p, migration)
    job, token = draw(p, "reimbursement")
    assert p.reserve(job, token, "generate-1", 40) == "reserved"
    assert p.reserve(job, token, "generate-2", 40) == "reserved"
    p.record(job, token, "generate-1", 4, "provider-429", status=429)
    p.record(job, token, "generate-2", None, "gen-late", status=200)
    proof = "sha256:" + digest("private-interruption")
    p.rpc("finish", job["job_id"], token, "failed",
          Json({"incomplete_generator_sha256": proof}), None, 201)
    assert capacity(p, 202, amount=getattr(request, "param", 100_000_000))
    publish(p, 202)
    install(p, 866)
    return p, job, proof


def _rpc(p, proofs, apply=True):
    return p.sql(
        "select public.collection_reimburse_verified_interruption_v1(%s,%s)",
        (Json(proofs), apply),
        owner=True,
    )


def test_preview_apply_and_retry_are_receipt_scoped(interrupted):
    p, job, proof = interrupted
    item = {
        "job": job["job_id"],
        "batch": job["batch_id"],
        "proof": proof,
        "cause": "CollectionRouteBackoff",
    }
    with pytest.raises(p.driver.Error, match="duplicate interruption proof job"):
        _rpc(p, [item, item], apply=False)
    assert _rpc(p, [{**item, "cause": "CollectionCallError"}])["recorded"] == 0
    assert _rpc(p, [{**item, "proof": "sha256:" + "0" * 64}])["recorded"] == 0
    preview = _rpc(p, [item], apply=False)
    assert preview["eligible"] == 1
    assert preview["recorded"] == 0
    assert preview["known_microusd"] == 4
    assert preview["amount_microusd"] == 6
    assert preview["unpriced_calls"] == 1
    assert p.sql("select count(*) from collection_interrupted_reimbursements", owner=True) == 0

    result = _rpc(p, [item])
    assert result["recorded"] == 1 and result["reimbursed"] == 1
    assert p.sql(
        """select jsonb_build_array(request_id,source_epoch,cost_microusd,reward_microusd,reward_rate_bps)
           from collection_interrupted_reimbursements where job_id=%s""",
        (job["job_id"],),
        owner=True,
    ) == ["generate-1", 202, 4, 6, 15000]
    assert p.sql(
        "select jsonb_build_array(status,price_microusd,accepted_epoch,artifact_sha256) from collection_jobs where job_id=%s",
        (job["job_id"],),
        owner=True,
    ) == ["failed", 0, None, None]
    quote = p.rpc("reward_quotes", 203)
    assert quote["source_epoch"] == 202
    assert quote["job_count"] == 1
    assert quote["quotes_microusd"] == {job["miner_hotkey"]: 6}
    retry = _rpc(p, [item])
    assert retry["recorded"] == 0 and retry["already_recorded"] == 1
    assert p.sql(
        "select count(*) from collection_interrupted_reimbursements where job_id=%s",
        (job["job_id"],),
        owner=True,
    ) == 1


def test_late_receipt_uses_cumulative_rounding_and_untrusted_roles_cannot_credit(interrupted):
    p, job, proof = interrupted
    item = {
        "job": job["job_id"],
        "batch": job["batch_id"],
        "proof": proof,
        "cause": "CollectionRouteBackoff",
    }
    assert _rpc(p, [item])["recorded"] == 1
    # The second call was reserved before the failure but its receipt arrived late.
    p.rpc("settle_generation", job["job_id"], "generate-2", "gen-late",
          digest("generate-2response"), digest("billing-read"), 5)
    late = _rpc(p, [item])
    assert late["recorded"] == 1
    assert late["known_microusd"] == 5
    assert late["amount_microusd"] == 8
    assert p.sql(
        "select jsonb_build_array(sum(cost_microusd),sum(reward_microusd)) from collection_interrupted_reimbursements where job_id=%s",
        (job["job_id"],),
        owner=True,
    ) == [9, 14]
    bad = {**item, "cause": "TimeoutError"}
    assert _rpc(p, [bad])["recorded"] == 0
    for role in ("anon", "authenticated", "service_role", "lab_arena_service"):
        assert not p.sql(
            "select has_function_privilege(%s,'public.collection_reimburse_verified_interruption_v1(jsonb,boolean)','execute')",
            (role,),
        )


@pytest.mark.parametrize("interrupted", [5], indirect=True)
def test_insufficient_epoch_room_defers_the_same_target_in_preview_and_apply(interrupted):
    p, job, proof = interrupted
    item = {"job": job["job_id"], "batch": job["batch_id"],
            "proof": proof, "cause": "CollectionRouteBackoff"}
    for apply in (False, True):
        result = _rpc(p, [item], apply)
        assert result["deferred_jobs"] == 1
        assert result["deferred_target_microusd"] == 6
        assert result["recorded"] == 0
    assert not p.rpc("reward_quotes", 203)["quotes_microusd"]
