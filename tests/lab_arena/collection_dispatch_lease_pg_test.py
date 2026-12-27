"""Exercise both dispatch writers across an observed lock wait and lease expiry."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from uuid import uuid4

import pytest
from psycopg2.extras import Json

from tests.lab_arena.collection_evidence_lookup_payer_pg_test import (
    A, ROUTES, SCRIPTS, apply, call, db, digest, enroll, lease, pool, research_chain,
)
from tests.lab_arena.provider_inference_authority_postgres_test import (
    _claim, _enroll, _job, current, provider_pool,
)
from tests.postgres_migration_harness import wait_until_blocked

MIGRATION = SCRIPTS / "1268-vault-dispatch-lease.sql"


def _shorten_new_leases(p):
    # Only shorten this disposable job at creation. Leave its immutability guard intact.
    with closing(p.driver.connect(**p.dsn)) as conn, conn, conn.cursor() as cur:
        cur.execute("""
            CREATE FUNCTION short_lease() RETURNS trigger LANGUAGE plpgsql AS $short$
            BEGIN NEW.lease_expires_at := clock_timestamp() + interval '8 seconds'; RETURN NEW; END $short$;
            CREATE TRIGGER short_lease BEFORE INSERT ON collection_jobs FOR EACH ROW EXECUTE FUNCTION short_lease()
        """)


def _consume_after_deadline(p, job_id, consume, block):
    with closing(p.driver.connect(**p.dsn)) as owner, owner.cursor() as cur, closing(
        p.driver.connect(**p.dsn, options="-c statement_timeout=25000")
    ) as waiter:
        cur.execute("SET LOCAL statement_timeout = '16s'")
        if block == "job":
            cur.execute("SELECT FROM collection_jobs WHERE job_id=%s FOR UPDATE", (job_id,))
            assert cur.rowcount == 1
        elif block == "reservation":
            cur.execute("SELECT FROM collection_calls WHERE job_id=%s AND request_id='waiting' FOR UPDATE", (job_id,))
            assert cur.rowcount == 1
        else:
            assert block == "insert"
            cur.execute("LOCK TABLE collection_vault_dispatches IN SHARE MODE")
        other = type(p)((p.driver, p.dsn))
        other.sql_connection = waiter
        with ThreadPoolExecutor(max_workers=1) as threads:
            pending = threads.submit(consume, other, "waiting")
            try:
                wait_until_blocked(owner, waiter.get_backend_pid(), owner.get_backend_pid())
                cur.execute("SELECT lease_expires_at>clock_timestamp() FROM collection_jobs WHERE job_id=%s", (job_id,))
                assert cur.fetchone()[0], "lease must still be live when the consumer blocks"
                cur.execute("SELECT pg_sleep(greatest(0, extract(epoch FROM lease_expires_at-clock_timestamp()))) "
                            "FROM collection_jobs WHERE job_id=%s", (job_id,))
                cur.execute("SELECT lease_expires_at<=clock_timestamp(),pg_backend_pid()=ANY(pg_blocking_pids(%s)) "
                            "FROM collection_jobs WHERE job_id=%s", (waiter.get_backend_pid(), job_id))
                assert cur.fetchone() == (True, True)
            finally:
                owner.rollback()
            return pending.result(timeout=25)


def test_upgrade_preserves_an_existing_dispatch_receipt_and_the_callers_rights(pool):
    p = pool
    research_chain(p)
    enroll(p, 1, "openrouter")
    payer = enroll(p, 2, "deepline")
    token = "sha256:" + digest("upgrade")
    job = lease(p, token, "upgrade", ["research-upgrade"])
    assert call(p, job, token, payer, "first", 1000, 300, "dl-1")["status"] == "recorded"

    def original():
        return p.sql("SELECT jsonb_build_array(to_jsonb(d),to_jsonb(r)) FROM collection_vault_dispatches d "
                     "JOIN collection_call_receipts r USING(job_id,request_id) WHERE d.job_id=%s AND d.request_id='first'",
                     (job["job_id"],), owner=True)

    before = original()
    assert before[0]["receipt"] and before[1]["cost_microusd"] == 300
    acl = p.sql("SELECT nspacl FROM pg_namespace WHERE nspname='public'", owner=True)
    apply(p, MIGRATION)
    apply(p, MIGRATION)
    assert p.sql("SELECT nspacl FROM pg_namespace WHERE nspname='public'", owner=True) == acl
    assert original() == before
    assert p.rpc("vault_readback", job["job_id"], "first", digest(payer["envelope"]),
                 before[0]["boot"], digest("request:first"))
    assert call(p, job, token, payer, "second", 1000, 400, "dl-2")["status"] == "recorded"

    # The caller retains no direct rights on the table or the new trigger function.
    assert p.sql("""
        SELECT NOT prosecdef AND proowner='lab_arena_owner'::regrole
           AND proconfig=ARRAY['search_path=pg_catalog']
           AND NOT has_function_privilege('lab_arena_service',oid,'EXECUTE')
           AND NOT has_table_privilege('lab_arena_service','collection_vault_dispatches','INSERT')
        FROM pg_proc WHERE oid='public.collection_dispatch_lease_guard_v1()'::regprocedure
    """, owner=True)


@pytest.mark.parametrize("provider,block", [("openrouter", "job"), ("deepline", "reservation")])
def test_dispatch_waiting_across_lease_expiry(pool, provider, block):
    p = pool
    research_chain(p)
    apply(p, MIGRATION)
    payers = {key: enroll(p, i, key) for i, key in enumerate(("openrouter", "deepline"), 1)}
    payer = payers[provider]
    token = "sha256:" + digest("lease")
    _shorten_new_leases(p)
    job = lease(p, token, "lease", ["research-deadline"])
    jid, boot = job["job_id"], str(uuid4())

    def consume(client, request):
        return client.rpc(
            "consume_research_request", jid, token, request, boot, digest(payer["envelope"]),
            payer["hotkey"], digest(request), None, job["batch_id"], job["scenario_id"],
            job["model"], ROUTES[A] if provider == "openrouter" else None, 1000,
        )

    for request in ("early", "waiting"):
        assert p.reserve(job, token, request, 1000, provider=provider) == "reserved"
    assert consume(p, "early")["authorized"]
    assert consume(p, "early") is None
    assert _consume_after_deadline(p, jid, consume, block) is None
    assert consume(p, "waiting") is None
    assert p.sql("SELECT array_agg(request_id) FROM collection_vault_dispatches WHERE job_id=%s",
                 (jid,), owner=True) == ["early"]
    assert p.rpc("vault_readback", jid, "early", digest(payer["envelope"]), boot, digest("early"))
    assert not p.rpc("vault_readback", jid, "waiting", digest(payer["envelope"]), boot, digest("waiting"))

    # Only a previously authorized dispatch can still record a provider bill.
    reply = digest("late")
    document = dict(boot_id=boot, standing_job=jid, standing_request="early", provider=provider,
                    outcome="response", request_sha256=digest("early"), response_sha256=reply,
                    response_status="200")
    document["deepline_request_id" if provider == "deepline" else "generation_id"] = "gen-early"
    receipt = Json(dict(signature="ab" * 32, public_key="02" + "c" * 64, document=document))
    assert p.rpc("record_vault_call", jid, token, "early", reply, "gen-early", 300, 200, receipt)["status"] == "recorded"
    assert p.sql("SELECT cost_microusd FROM collection_call_receipts WHERE job_id=%s AND request_id='early'",
                 (jid,), owner=True) == 300


def test_inference_waiting_for_dispatch_insert_cannot_outlive_lease(provider_pool):
    # Even after the inference wrapper and the inner consumer have checked
    # the lease, the insert itself may wait for a relation lock.
    p = provider_pool
    apply(p, MIGRATION)
    registration, metadata, consent_hash = _enroll(p, 7)
    _shorten_new_leases(p)
    job, token = _job(p, "provider-inference-wait", registration)

    def consume(client, request):
        claim = _claim(job, token, metadata, consent_hash, "inference-" + request)
        return client.rpc("consume_provider_inference", Json(claim))

    for request in ("early", "waiting"):
        assert p.reserve(job, token, "inference-" + request, 80) == "reserved"
    assert consume(p, "early")["authorized"]
    assert _consume_after_deadline(p, job["job_id"], consume, "insert") is None
    assert p.sql("SELECT array_agg(request_id) FROM collection_vault_dispatches WHERE job_id=%s",
                 (job["job_id"],), owner=True) == ["inference-early"]
