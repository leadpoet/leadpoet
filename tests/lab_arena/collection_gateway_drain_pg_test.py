"""A host gateway release must leave a funded worker time to finish its vault calls."""

from pathlib import Path

import pytest

from tests.lab_arena.collection_standing_pool_pg_test import db, digest, pool

GUARD = "lab_arena_restart_guard:" + "1" * 64
OWNER = "lab_arena_restart_owner:" + "2" * 64


@pytest.fixture
def funded_pool(pool):
    migration = Path(__file__).resolve().parents[2] / "scripts/869-drain-funded-jobs-before-gateway-restart.sql"
    with pool.driver.connect(**pool.dsn) as conn, conn.cursor() as cur:
        cur.execute(migration.read_text())
        cur.execute(migration.read_text())
    return pool


def acquire(pool, scope):
    generation = pool.sql(
        "select (public.lab_arena_restart_guard_state_v1()->>'guard_generation')::bigint"
    )
    return pool.sql(
        "select public.lab_arena_acquire_restart_guard_v1(%s,%s,%s,120,%s,%s,%s)",
        (GUARD, OWNER, generation, "a" * 40, scope, "native funded lease regression"),
    )


@pytest.mark.parametrize("scope", ["gateway", "all", "validator"])
def test_gateway_shutdown_waits_for_original_funded_lease(funded_pool, scope):
    pool = funded_pool
    pool.activate()
    enrollment = pool.register(1, 1, 90_000)
    token = "sha256:" + digest("original lease")
    job = pool.claim("guarded draw", cases=["P9-s1001"], token=token)
    assert job["registration_id"] == enrollment[0]
    assert pool.reserve(job, token, "generate-1", 400) == "reserved"
    pool.record(job, token, "generate-1", 280, "gen-funded-before-drain")
    state = acquire(pool, scope)
    guarded = scope in ("gateway", "all")
    assert state["drain"]["preserved"] is (not guarded)
    assert state["drain"]["current_leased_count"] == int(guarded)
    lease = (GUARD, OWNER, state["guard_generation"])
    phase = "gateway_destructive" if guarded else "validator_destructive"
    authorize = "select public.lab_arena_authorize_restart_phase_v1(%s,%s,%s,%s)"
    if guarded:
        with pytest.raises(pool.driver.Error, match="not_quiescent|not_drained|not_preserved"):
            pool.sql(authorize, (*lease, phase))
    assert pool.claim("prohibited new draw") is None
    # The existing grant, receipt and final reward still use their ordinary paths.
    assert pool.reserve(job, token, "generate-2", 200) == "reserved"
    pool.record(job, token, "generate-2", 100, "gen-funded-during-drain")
    assert pool.finish(job, token, passed=False)["status"] == "accepted"
    complete = pool.sql("select public.lab_arena_restart_quiescence_v1(%s,%s,%s)", lease)
    assert complete["preserved"]
    assert pool.sql(authorize, (*lease, phase))["restart_phase"] == phase


def test_expired_lease_no_longer_needs_gateway_access(funded_pool):
    pool = funded_pool
    pool.activate()
    pool.register(1, 1, 90_000)
    # Give the test lease a short lifetime at creation. All later updates still
    # go through the normal immutability guard.
    with pool.driver.connect(**pool.dsn) as conn, conn.cursor() as cur:
        cur.execute("""
            create function test_short_lease() returns trigger language plpgsql as $$
            begin
                new.lease_expires_at := new.created_at + interval '1 microsecond';
                return new;
            end $$;
            create trigger test_short_lease before insert on public.collection_jobs
                for each row execute function test_short_lease()
        """)
    job = pool.claim("expired", cases=["P9-s1001"])
    assert pool.sql(
        "select lease_expires_at <= clock_timestamp() from public.collection_jobs where job_id=%s",
        (job["job_id"],),
        owner=True,
    )
    drain = acquire(pool, "gateway")["drain"]
    assert drain["current_leased_count"] == 0
    assert drain["preserved"]
