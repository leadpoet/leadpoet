"""Settled miner-funded usage on unfinished standing jobs is paid, against disposable PostgreSQL."""

import pytest
from psycopg2.extras import Json

from tests.lab_arena.collection_costly_outcome_admission_pg_test import draw, setup_grant
from tests.lab_arena.collection_nonpayable_emission_room_pg_test import publish
from tests.lab_arena.collection_ordered_fallback_pg_test import install
from tests.lab_arena.collection_single_cap_claim_pg_test import current, db, pool  # noqa: F401
from tests.lab_arena.collection_v3_governor_pg_test import capacity, digest


def credits(p, job):
    return p.sql(
        """select coalesce(jsonb_agg(jsonb_build_array(request_id,source_epoch,cost_microusd,reward_microusd)
           order by recorded_at,request_id),'[]') from collection_settled_usage_credits where job_id=%s""",
        (job["job_id"],), owner=True)


def facts(p, job):
    return p.sql("select jsonb_build_array(status,price_microusd,accepted_epoch) from collection_jobs where job_id=%s",
                 (job["job_id"],), owner=True)


@pytest.fixture
def settled(current):
    p = current
    setup_grant(p)
    for migration in (785, 825, 851):
        install(p, migration)
    before, before_token = draw(p, "before-cutover")
    assert p.reserve(before, before_token, "generate-1", 40) == "reserved"
    p.record(before, before_token, "generate-1", 3, "gen-before", status=200)
    p.rpc("finish", before["job_id"], before_token, "failed", Json({}), None, 201)
    install(p, 866)
    install(p, 907)
    install(p, 907)  # A second apply is a no-op.
    install(p, 960)
    install(p, 960)  # A retry must preserve the function and its permissions.
    return p, before


def test_failed_job_pays_settled_usage_at_its_rate_and_late_receipts_follow(settled):
    p, before = settled
    job, token = draw(p, "failed-run")
    assert p.reserve(job, token, "generate-1", 40) == "reserved"
    assert p.reserve(job, token, "generate-2", 40) == "reserved"
    p.record(job, token, "generate-1", 4, "gen-paid", status=200)
    p.record(job, token, "generate-2", None, "gen-late", status=200)
    p.rpc("finish", job["job_id"], token, "failed", Json({}), None, 201)

    assert credits(p, job) == [["generate-1", 201, 4, 6]]
    assert facts(p, job) == ["failed", 0, None]
    # The finish epoch holds each job once: credit 6 + uncredited 40 x 1.5 + the earlier job's 3 x 1.5 -> 5,
    # the same 71 as the unfinished-spend hold ceil((4 + 40) x 1.5) + 5 without the credit.
    assert p.sql("select public.collection_epoch_liability_v1(201)", owner=True) == 6 + 60 + 5
    quote = p.rpc("reward_quotes", 202)
    assert quote["quotes_microusd"] == {job["miner_hotkey"]: 6} and quote["job_count"] == 1
    # The job that finished before the migration keeps its original outcome.
    assert credits(p, before) == [] and facts(p, before) == ["failed", 0, None]

    # A late receipt in the same open epoch keeps cumulative rounding: 9 x 1.5 = 13.5 -> 14.
    p.rpc("settle_generation", job["job_id"], "generate-2", "gen-late",
          digest("generate-2response"), digest("billing-read"), 5)
    assert credits(p, job) == [["generate-1", 201, 4, 6], ["generate-2", 201, 5, 8]]
    assert p.rpc("reward_quotes", 202)["quotes_microusd"] == {job["miner_hotkey"]: 14}

    # Signing closes source epoch 201 with the credits in it.
    assert capacity(p, 202)
    signed = publish(p, 202)
    assert signed["reward_basis"]["quotes_microusd"] == {job["miner_hotkey"]: 14}
    assert p.sql("select public.collection_credit_settled_usage_sweep_v1(10)", owner=True)["credited_calls"] == 0


def test_receipt_after_signing_enters_the_next_open_epoch(settled):
    p, _ = settled
    job, token = draw(p, "rejected-run")
    assert p.reserve(job, token, "generate-1", 40) == "reserved"
    assert p.reserve(job, token, "generate-2", 40) == "reserved"
    p.record(job, token, "generate-1", 4, "gen-first", status=200)
    p.record(job, token, "generate-2", None, "gen-after", status=200)
    p.rpc("finish", job["job_id"], token, "rejected",
          Json({"training_status": "incomplete", "completion_reason": "output_limit"}),
          "sha256:" + digest("rejected-artifact"), 201)
    assert credits(p, job) == [["generate-1", 201, 4, 6]]
    assert capacity(p, 202)
    publish(p, 202)
    p.rpc("settle_generation", job["job_id"], "generate-2", "gen-after",
          digest("generate-2response"), digest("billing-read"), 5)
    assert credits(p, job) == [["generate-1", 201, 4, 6], ["generate-2", 202, 5, 8]]
    assert p.rpc("reward_quotes", 203)["quotes_microusd"] == {job["miner_hotkey"]: 8}
    # The signed epoch replays byte for byte.
    assert p.rpc("reward_quotes", 202)["quotes_microusd"] == {job["miner_hotkey"]: 6}


def test_credited_job_cannot_also_be_accepted_and_roles_are_bounded(settled):
    p, _ = settled
    job, token = draw(p, "credited-run")
    assert p.reserve(job, token, "generate-1", 40) == "reserved"
    p.record(job, token, "generate-1", 4, "gen-credited", status=200)
    p.rpc("finish", job["job_id"], token, "failed", Json({}), None, 201)
    assert credits(p, job) == [["generate-1", 201, 4, 6]]
    body = p.sql("select pg_get_functiondef('public.collection_verify_funding_v1()'::regprocedure)", owner=True)
    assert "collection_settled_usage_credits" in body
    reimburse = p.sql("select pg_get_functiondef('public.collection_reimburse_verified_interruption_v1(jsonb,boolean)'::regprocedure)",
                      owner=True)
    assert "collection_settled_usage_credits s WHERE s.job_id=j.job_id" in reimburse
    for role in ("anon", "authenticated", "service_role", "lab_arena_service"):
        assert not p.sql("select has_function_privilege(%s,'public.collection_credit_settled_usage_v1(uuid)','execute')", (role,))
        assert not p.sql("select has_table_privilege(%s,'public.collection_settled_usage_credits','insert')", (role,))
    assert p.sql("select has_function_privilege('lab_arena_service','public.collection_credit_settled_usage_sweep_v1(integer)','execute')")
    with pytest.raises(p.driver.Error):
        p.sql("delete from collection_settled_usage_credits where job_id=%s", (job["job_id"],), owner=True)


def test_sweep_pays_a_credit_deferred_while_epochs_were_being_signed(settled):
    from contextlib import closing
    p, _ = settled
    job, token = draw(p, "deferred-run")
    assert p.reserve(job, token, "generate-1", 40) == "reserved"
    p.record(job, token, "generate-1", 4, "gen-deferred", status=200)
    # Another session holds every candidate epoch lock, as a signer would.
    with closing(p.driver.connect(**p.dsn)) as signer, signer.cursor() as cur:
        cur.execute("begin")
        for epoch in range(202, 206):
            cur.execute("select pg_advisory_xact_lock(hashtextextended(%s,0))", (f"collection_reward_epoch:{epoch}",))
        p.rpc("finish", job["job_id"], token, "failed", Json({}), None, 201)
        assert credits(p, job) == [] and facts(p, job) == ["failed", 0, None]
        signer.rollback()
    assert p.sql("select public.collection_credit_settled_usage_sweep_v1(10)", owner=True) == {"jobs": 1, "credited_calls": 1}
    assert credits(p, job) == [["generate-1", 201, 4, 6]]
    assert p.sql("select public.collection_credit_settled_usage_sweep_v1(10)", owner=True)["credited_calls"] == 0


def test_deferred_late_bill_can_retry_after_seven_days_without_reopening_signed_quotes(settled):
    from contextlib import closing

    p, before = settled
    job, token = draw(p, "late-retry")
    for request in ("generate-1", "generate-2"):
        assert p.reserve(job, token, request, 40) == "reserved"
    p.record(job, token, "generate-1", 4, "gen-early", status=200)
    p.record(job, token, "generate-2", None, "gen-pending", status=200)
    p.rpc("finish", job["job_id"], token, "failed", Json({}), None, 201)

    # Advance the disposable fixture clock eight days, preserving the cutover order.
    with p.driver.connect(**p.dsn) as conn, conn.cursor() as cur:
        cur.execute("set local session_replication_role=replica")
        cur.execute("update collection_settled_usage_cutover set cutover_at=cutover_at-interval '8 days'")
        cur.execute("update collection_jobs set finished_at=finished_at-interval '8 days' where job_id in (%s,%s)",
                    (before["job_id"], job["job_id"]))

    assert capacity(p, 202)
    publish(p, 202)
    signed = p.rpc("reward_quotes", 202)
    with closing(p.driver.connect(**p.dsn)) as signer, signer.cursor() as cur:
        for epoch in range(203, 207):
            cur.execute("select pg_advisory_xact_lock(hashtextextended(%s,0))", (f"collection_reward_epoch:{epoch}",))
        p.rpc("settle_generation", job["job_id"], "generate-2", "gen-pending",
              digest("generate-2response"), digest("billing-read"), 5)
        assert credits(p, job) == [["generate-1", 201, 4, 6]]
        signer.rollback()

    assert p.rpc("credit_settled_usage_sweep", 1) == {"jobs": 1, "credited_calls": 1}
    assert credits(p, job) == [["generate-1", 201, 4, 6], ["generate-2", 202, 5, 8]]
    assert p.rpc("credit_settled_usage_sweep", 1) == {"jobs": 0, "credited_calls": 0}
    assert credits(p, before) == []
    assert p.rpc("reward_quotes", 202) == signed
    assert p.rpc("reward_quotes", 203)["quotes_microusd"] == {job["miner_hotkey"]: 8}
