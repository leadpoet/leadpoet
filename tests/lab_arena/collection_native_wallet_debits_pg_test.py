"""Compare the installed fresh provider-credit lookup to its native predecessor at identical snapshots."""

from datetime import datetime, timezone, timedelta
from uuid import uuid4
import pytest
from psycopg2.extras import Json
from tests.lab_arena.collection_ordered_fallback_pg_test import install
from tests.lab_arena.collection_v3_governor_pg_test import gov, pool, db, claim, digest
from tests.lab_arena.collection_provider_credit_pg_test import funded, register, proof


@pytest.fixture
def wallet(funded):
    p = funded
    p.original = (
        p.sql(
            "select prosrc from pg_proc where oid='public.collection_credit_debits_v1(uuid[],timestamptz)'::regprocedure",
            owner=True,
        )
        .replace("p_keys", "$1")
        .replace("at_time", "$2")
    )
    install(p, 819)
    install(p, 819)
    return p


def compare(p, keys, at):
    with p.driver.connect(**p.dsn) as conn, conn.cursor() as c:
        c.execute("set transaction isolation level repeatable read read only")
        c.execute("set local role lab_arena_owner")
        c.execute("prepare baseline(uuid[],timestamptz) as " + p.original)
        c.execute("execute baseline(%s::uuid[],%s)", (keys, at))
        expected = c.fetchone()[0]
        c.execute(
            "select public.collection_credit_debits_v1(%s::uuid[],%s)", (keys, at)
        )
        assert c.fetchone()[0] == expected
        return expected


def test_original_invoices_and_holds_survive_reenrollment(wallet):
    p = wallet
    amount = 1000
    grant = register(p, 1, 1, 5000, proof("account", 5000))
    key = grant[6].adapted["key_id"]
    token = "sha256:" + digest("paid")
    first = claim(p, "complete", cost=amount, token=token)
    assert p.reserve(first, token, "original", 120) == "reserved"
    p.record(first, token, "original", 80, "gen-paid")
    p.finish(first, token)
    token2 = "sha256:" + digest("incomplete")
    miss = claim(p, "incomplete", cost=amount, token=token2)
    assert p.reserve(miss, token2, "known", 100) == "reserved"
    p.record(miss, token2, "known", 70, "gen-closed")
    assert p.reserve(miss, token2, "missing", 110) == "reserved"
    p.record(miss, token2, "missing", None, "gen-pending", status=200)
    p.rpc("finish", miss["job_id"], token2, "failed", Json({}), None, 201)
    cut = datetime.now(timezone.utc)
    assert compare(p, [key], cut) == 110
    assert compare(p, [key], None) == 110
    assert compare(p, [key], cut - timedelta(hours=1)) == 260
    assert compare(p, [], cut) == 0
    assert compare(p, [str(uuid4())], cut) == 0
    assert compare(p, [key], cut + timedelta(hours=1)) == 110
    assert compare(p, None, cut) == 0
    token3 = "sha256:" + digest("open")
    running = claim(p, "active", cost=amount, token=token3)
    assert p.reserve(running, token3, "partial", 13) == "reserved"
    assert compare(p, [key], cut) == 1110
    assert compare(p, [key, key], cut) == 1110
    assert p.rpc("revoke", grant[0], grant[1], "live")["status"] == "revoked"
    assert compare(p, [key], cut) == 123
    # Every prior key with the same fingerprint remains in the exposure.
    repl = list(
        p.enrollment(
            2,
            1,
            5000,
            fingerprint=grant[6].adapted["fingerprint"],
            alter={"terms_sha256": grant[4].adapted["body"]["terms_sha256"]},
        )
    )
    assert p.rpc("register", *repl)["status"] == "enrolled"
    assert compare(p, [repl[6].adapted["key_id"]], cut) == 123
    assert compare(p, [key, repl[6].adapted["key_id"]], cut) == 123
    # Late original invoices reduce the unresolved tail even after revocation.
    out = p.rpc(
        "settle_generation",
        miss["job_id"],
        "missing",
        "gen-pending",
        digest("missingresponse"),
        digest("late-original-paid"),
        81,
    )
    assert out == {"status": "settled", "cost_microusd": 81}
    assert compare(p, [key], cut) == 13
    assert compare(p, [key], cut - timedelta(days=1)) == 244


def test_original_unreceipted_and_zero_with_expired_leases(wallet):
    p = wallet
    grant = register(p, 1, 1, 5000, proof("account", 5000))
    key = grant[6].adapted["key_id"]
    token = "sha256:" + digest("expired-source")
    j = claim(p, "unreceipted", cost=1000, token=token)
    assert p.reserve(j, token, "zero", 120) == "reserved"
    p.record(j, token, "zero", 0, "zero")
    assert p.reserve(j, token, "missingreceipt", 207) == "reserved"
    cut = datetime.now(timezone.utc)
    assert compare(p, [key], cut) == 1000
    with p.driver.connect(**p.dsn) as d, d.cursor() as c:
        # Only in this disposable PostgreSQL fixture, simulate reaching the lease deadline.
        c.execute("set local session_replication_role=replica")
        c.execute(
            "update collection_jobs set lease_expires_at=clock_timestamp()-interval '1 second' where job_id=%s",
            (j["job_id"],),
        )
    assert compare(p, [key], cut) == 207


def test_priced_overage_respects_exact_finished_boundary_and_shared_fingerprint(wallet):
    p = wallet
    grant = register(p, 1, 1, 10_000, proof("boundary", 8_000))
    mine = grant[6].adapted["key_id"]
    other = register(p, 2, 1, 4_000, proof("other-wallet", 3_000))[6].adapted["key_id"]
    token = "sha256:" + digest("finished-boundary")
    job = claim(p, "finished-boundary", cost=1000, token=token)
    assert job["openrouter_key_id"] == mine
    assert p.reserve(job, token, "oversize-original", 40) == "reserved"
    p.record(job, token, "oversize-original", 107, "boundary-provider-receipt")
    # A late over-reservation invoice stays an original cost, even when the
    # guarded paid finalizer cannot accept this run.
    p.rpc("finish", job["job_id"], token, "failed", Json({}), None, 201)
    end = p.sql(
        "select finished_at from collection_jobs where job_id=%s",
        (job["job_id"],),
        owner=True,
    )
    assert compare(p, [mine, other, mine, None], end) == 107
    assert compare(p, [mine], end + timedelta(microseconds=1)) == 0
    assert compare(p, [other], end) == 0
    assert not p.sql(
        "select has_function_privilege('lab_arena_service','public.collection_credit_debits_v1(uuid[],timestamptz)','execute')"
    )
