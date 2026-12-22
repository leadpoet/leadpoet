import hashlib
import json
import time
from types import SimpleNamespace

import pytest

from lab_arena import broker, store
from tests.lab_arena.lab_arena_pg_harness import (
    DEFAULT_MIGRATIONS,
    database_with_lab_arena_migration,
)
from tests.lab_arena.locked_collection_pipeline_test import registered, claim


@pytest.fixture(scope="module")
def database():
    yield from database_with_lab_arena_migration(
        DEFAULT_MIGRATIONS
        + (
            "720-locked-collection-intake.sql",
            "721-locked-collection-reward-epoch.sql",
            "722-collection-call-budget.sql",
            "723-collection-pilot-prices.sql",
            "724-collection-scenario-ranking.sql",
            "725-collection-generator-roster.sql",
            "726-collection-first-paid-job.sql",
            "727-collection-synthetic-funding.sql",
            "728-collection-pilot-attempts.sql",
            "729-collection-ready-judge-recovery.sql",
            "746-reconcile-collection-generation.sql",
            "750-pending-collection-billing.sql",
            "877-settle-unbilled-provider-refusals.sql",
            "1091-collection-billing-windows.sql",
        )
    )


def test_terminal_receipt_can_settle_once_only_from_its_original_key_and_generation(
    database,
):
    from scripts import reconcile_collection_generation as rc

    pg, dsn = database

    def connect():
        db = pg.connect(**dsn)
        db.autocommit = True
        return db

    db = store.PsycopgTransport(connect, role="lab_arena_service")
    miner = registered(db, "M")
    job = claim(miner, "late-receipt", "P1-s1001")
    rid = job["job_id"]
    lease = store.hash_lease_token(job["lease_token"])
    request = "generate-1"
    gen = "gen-1700000000-readback1234567"
    args = dict(p_job=rid, p_lease=lease, p_request=request)
    db.rpc(
        "collection_reserve_call_v1",
        dict(args, p_provider="openrouter", p_hash="a" * 64, p_amount=40000),
    )
    db.rpc(
        "collection_record_call_v1",
        dict(args, p_hash="b" * 64, p_provider_id=gen, p_cost=None, p_status=429),
    )
    miner.complete(rid, job["lease_token"], "failed", {}, None, 7)

    class Http:
        def __init__(self, body):
            self.body = body
            self.calls = []

        def send(self, **kw):
            assert kw["method"] == "GET" and kw["url"].endswith(gen)
            self.calls.append(kw["url"])
            return broker.ProviderResponse(200, {}, json.dumps(self.body).encode())

    class Vault:
        def runtime_key(self, row, provider):
            assert row["provider"] == provider == "openrouter"
            return "not-real-test-key"

    pending = lambda: db.rpc(
        "collection_pending_billing_v1", {"p_after_job": None, "p_after_request": None}
    )
    original = next(item for item in pending() if item["job"] == rid)
    created = original["created_unix"]
    with pg.connect(**dsn) as c, c.cursor() as q:
        q.execute("SET ROLE lab_arena_service")
        def window(start, end, after=None):
            q.execute(
                "SELECT public.collection_pending_billing_window_v1(%s,%s,%s,%s)",
                (after, request if after else None, start, end),
            )
            return q.fetchone()[0]

        assert window(created, created + 1) == [original]
        assert window(created - 1, created) == []
        assert window(created, created + 1, rid) == []
        assert window(None, created + 1) == []
        q.execute(
            "SELECT has_function_privilege('anon',"
            "'public.collection_pending_billing_window_v1(uuid,text,bigint,bigint)','EXECUTE')"
        )
        assert not q.fetchone()[0]
    bad = Http({"data": {"id": "gen-other", "total_cost": 0}})
    assert rc.reconcile(db, Vault(), bad, rid, request)["status"] == "unresolved"
    with pg.connect(**dsn) as c, c.cursor() as q:
        q.execute(
            "select cost_microusd from collection_call_receipts where job_id=%s", (rid,)
        )
        assert q.fetchone() == (None,)
    good = Http({"data": {"id": gen, "total_cost": 0}})
    result = rc.reconcile(db, Vault(), good, rid, request)
    assert result["status"] == "settled" and result["cost_microusd"] == 0
    assert (
        rc.reconcile(db, Vault(), good, rid, request)["status"] == "settled"
        and len(good.calls) == 1
    )
    assert not any(item["job"] == rid for item in pending())
    with pg.connect(**dsn) as c, c.cursor() as q:
        q.execute(
            "select cost_microusd,http_status,response_hash,provider_id from collection_call_receipts where job_id=%s",
            (rid,),
        )
        assert q.fetchone() == (0, 429, "b" * 64, gen)
        q.execute(
            "select count(*) from collection_generation_settlements where job_id=%s",
            (rid,),
        )
        assert q.fetchone() == (1,)
        q.execute("savepoint denied")
        with pytest.raises(pg.Error, match="immutable|append-only"):
            q.execute(
                "update collection_call_receipts set cost_microusd=9 where job_id=%s",
                (rid,),
            )
        q.execute("rollback to denied")
        q.execute("set local role lab_arena_service")
        with pytest.raises(pg.Error, match="permission"):
            q.execute("select * from collection_generation_settlements")
    db.close()


def test_poll_reads_only_eligible_owner_material_and_preserves_original_charge(
    database,
):
    from scripts import reconcile_collection_generation as rc
    from lab_arena import collection_launch_review

    pg, dsn = database

    def connect():
        conn = pg.connect(**dsn)
        conn.autocommit = True
        return conn

    db = store.PsycopgTransport(connect, role="lab_arena_service")
    miner = registered(db, "N")
    job = claim(miner, "late-owner-receipt", "P1-s1002")
    rid = job["job_id"]
    scope = dict(p_job=rid, p_lease=store.hash_lease_token(job["lease_token"]))

    def save(request, provider, cost, status):
        val = dict(**scope, p_request=request)
        assert (
            db.rpc(
                "collection_reserve_call_v1",
                dict(**val, p_provider=provider, p_hash="b" * 64, p_amount=20000),
            )["status"]
            == "reserved"
        )
        db.rpc(
            "collection_record_call_v1",
            dict(
                **val,
                p_hash="e" * 64,
                p_provider_id="gen-" + request,
                p_cost=cost,
                p_status=status
            ),
        )

    save("generate-1", "openrouter", 400, 200)
    save("original-owner", "judge", 900, 200)
    save("missing-owner", "judge", None, 429)

    def page():
        return db.rpc(
            "collection_pending_billing_v1",
            {"p_after_job": None, "p_after_request": None},
        )

    assert page() == []
    artifact = "sha256:" + "e" * 64
    miner.complete(
        rid,
        job["lease_token"],
        "accepted",
        {"training_status": "cannot_judge"},
        artifact,
        8,
    )
    assert page() == [
        dict(
            job=rid,
            request="missing-owner",
            provider="judge",
            source=artifact,
            generation="gen-missing-owner",
            control_generation="gen-original-owner",
            control_cost=900,
        )
    ]
    arg = dict(
        p_job=rid,
        p_source=artifact,
        p_request="missing-owner",
        p_generation="gen-missing-owner",
        p_cost=600,
        p_hash="1" * 64,
    )
    assert db.rpc("collection_reconcile_launch_judge_v1", arg)["status"] == "reconciled"
    assert page() == []
    assert db.rpc("collection_reconcile_launch_judge_v1", arg)["status"] == "reconciled"
    with pg.connect(**dsn) as conn, conn.cursor() as q:
        q.execute(
            "SELECT prior.cost_microusd,learned.cost_microusd,j.price_microusd FROM collection_call_receipts prior JOIN collection_launch_judge_costs learned USING(job_id,request_id) JOIN collection_jobs j USING(job_id) WHERE prior.job_id=%s",
            (rid,),
        )
        assert q.fetchone() == (None, 600, 0)
        q.execute(
            "SELECT has_function_privilege('anon','collection_pending_billing_v1(uuid,text)','EXECUTE')"
        )
        assert q.fetchone() == (False,)
    db.close()


def test_unbilled_refusal_settles_at_zero_only_after_a_day_of_missing_generation(database):
    from scripts import reconcile_collection_generation as rc

    pg, dsn = database

    def connect():
        db = pg.connect(**dsn)
        db.autocommit = True
        return db

    db = store.PsycopgTransport(connect, role="lab_arena_service")
    def failed_call(name, status, hotkey, scenario):
        miner = registered(db, hotkey)
        job = claim(miner, "refusal-" + name, scenario)
        args = dict(p_job=job["job_id"], p_lease=store.hash_lease_token(job["lease_token"]), p_request="generate-1")
        db.rpc("collection_reserve_call_v1", dict(args, p_provider="openrouter", p_hash="a" * 64, p_amount=40000))
        db.rpc("collection_record_call_v1",
               dict(args, p_hash="c" * 64, p_provider_id="gen-refusal-" + name, p_cost=None, p_status=status))
        miner.complete(job["job_id"], job["lease_token"], "failed", {}, None, 7)
        return job["job_id"]

    def age(rid):
        with pg.connect(**dsn) as c, c.cursor() as q:
            q.execute("SET LOCAL session_replication_role=replica")
            q.execute("update collection_calls set created_at=now()-interval '25 hours' where job_id=%s", (rid,))

    def receipt(rid):
        with pg.connect(**dsn) as c, c.cursor() as q:
            q.execute("select r.cost_microusd,s.cost_microusd,s.lookup_hash from collection_call_receipts r"
                      " left join collection_generation_settlements s using(job_id,request_id) where r.job_id=%s", (rid,))
            return q.fetchone()

    class Missing:
        body = b'{"error":{"code":404,"message":"Generation not found"}}'

        def send(self, **kw):
            assert kw["method"] == "GET"
            return broker.ProviderResponse(404, {}, self.body)

    class Vault:
        def runtime_key(self, row, provider):
            return "not-real-test-key"

    refused = failed_call("429", 429, "R", "P1-s1101")
    transport = failed_call("0", 0, "S", "P1-s1102")
    # A fresh refusal may still be priced late, so it keeps its reservation.
    first = rc.reconcile(db, Vault(), Missing(), refused, "generate-1")
    assert first["status"] == "unresolved" and first["generation_lookup_http"] == 404
    assert receipt(refused) == (None, None, None)
    age(refused)
    age(transport)
    lookup = hashlib.sha256(Missing.body).hexdigest()
    assert rc.reconcile(db, Vault(), Missing(), refused, "generate-1") == {"status": "settled", "cost_microusd": 0}
    assert receipt(refused) == (0, 0, lookup)
    assert rc.reconcile(db, Vault(), Missing(), refused, "generate-1") == {"status": "settled", "cost_microusd": 0}
    # A transport error may have been billed; it is never settled from a missing lookup.
    assert rc.reconcile(db, Vault(), Missing(), transport, "generate-1")["status"] == "unresolved"
    assert receipt(transport) == (None, None, None)
    direct = dict(p_job=transport, p_request="generate-1", p_generation="gen-refusal-0",
                  p_response_hash="c" * 64, p_lookup_hash=lookup)
    assert db.rpc("collection_settle_unbilled_refusal_v1", direct)["reason"] == "not_an_aged_refusal"
    pending = db.rpc("collection_pending_billing_v1", {"p_after_job": None, "p_after_request": None})
    assert refused not in {item["job"] for item in pending} and transport in {item["job"] for item in pending}
    # The settlement binds the exact original receipt, not a caller-chosen one.
    other = failed_call("403", 403, "T", "P1-s1103")
    age(other)
    forged = dict(p_job=other, p_request="generate-1", p_generation="gen-refusal-403",
                  p_response_hash="d" * 64, p_lookup_hash=lookup)
    with pytest.raises(store.ArenaStoreError):
        db.rpc("collection_settle_unbilled_refusal_v1", forged)
    assert receipt(other) == (None, None, None)
    assert db.rpc("collection_settle_unbilled_refusal_v1", dict(forged, p_response_hash="c" * 64))["status"] == "settled"
    # A sweep that lost the race reports the existing settlement.
    assert db.rpc("collection_settle_unbilled_refusal_v1", dict(forged, p_response_hash="c" * 64)) == {
        "status": "settled", "cost_microusd": 0}
    with pg.connect(**dsn) as c, c.cursor() as q:
        q.execute("select has_function_privilege('anon','collection_settle_unbilled_refusal_v1(uuid,text,text,text,text)','EXECUTE')")
        assert q.fetchone() == (False,)

    # The transport error still settles from an exact positive charge, which
    # also leaves the shared module ledger without an open bill.
    class Priced:
        body = json.dumps({"data": {"id": "gen-refusal-0", "total_cost": 0.0002}}).encode()

        def send(self, **kw):
            return broker.ProviderResponse(200, {}, self.body)

    assert rc.reconcile(db, Vault(), Priced(), transport, "generate-1") == {"status": "settled", "cost_microusd": 200}
    assert transport not in {item["job"] for item in db.rpc(
        "collection_pending_billing_v1", {"p_after_job": None, "p_after_request": None})}
    db.close()
