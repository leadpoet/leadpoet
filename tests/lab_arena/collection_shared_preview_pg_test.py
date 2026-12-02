"""Model-only reads may overlap. Funded leases, registration, expiry and deployment remain exclusive."""
from contextlib import contextmanager
from types import SimpleNamespace

from tests.lab_arena.collection_worker_start_pg_test import set_window

import psycopg2
import pytest

from tests.lab_arena.collection_front_rank_pg_test import prepare
from tests.lab_arena.collection_ordered_fallback_pg_test import install, select
from tests.lab_arena.collection_single_cap_claim_pg_test import INKLING, acquire, current, db, pool


@contextmanager
def shared_control(p):
    with p.driver.connect(**p.dsn) as conn, conn.cursor() as c:
        for key in ("lab-arena-claim-control", "collection_claim:finney:71"):
            c.execute("select pg_advisory_xact_lock_shared(hashtextextended(%s,0))", (key,))
        yield


def attempt(p, name, model):
    with p.driver.connect(**p.dsn) as conn, conn.cursor() as c:
        c.execute("set local lock_timeout='200ms'")
        c.execute("set local role lab_arena_service")

        def rpc(name, *args):
            assert name == "governed_claim"
            c.execute("select collection_governed_claim_v1(" + ",".join(["%s"] * len(args)) + ")", args)
            return c.fetchone()[0]

        return acquire(SimpleNamespace(harness=p.harness, rpc=rpc), name, (INKLING,), expected=model)


def test_model_only_preview_shares_controls_but_issuance_and_expiry_still_serialize(current):
    p = current
    prepare(p)
    for n in (820, 823, 828, 828):
        install(p, n)
    existing_jobs = p.sql("select count(*) from collection_jobs", owner=True)
    select(p, "active", 0, 0, 100)
    assert acquire(p, "active", (INKLING,), expected=None) == {"model": INKLING}
    with shared_control(p):
        assert attempt(p, "active", None) == {"model": INKLING}
        with pytest.raises(psycopg2.errors.LockNotAvailable):
            attempt(p, "active", INKLING)
        with pytest.raises(psycopg2.errors.LockNotAvailable):
            attempt(p, "unregistered", None)
    with p.driver.connect(**p.dsn) as conn, conn.cursor() as c:
        c.execute("select pg_advisory_xact_lock(hashtextextended('lab-arena-claim-control',0))")
        with pytest.raises(psycopg2.errors.LockNotAvailable):
            attempt(p, "active", None)
    assert p.sql("select count(*) from collection_jobs", owner=True) == existing_jobs
    job = attempt(p, "active", INKLING)
    assert job and job["model"] == INKLING
    set_window(p, job, -1)
    with shared_control(p), pytest.raises(psycopg2.errors.LockNotAvailable):
        attempt(p, "active", None)
    assert attempt(p, "active", None) is None
    assert p.sql("select status from collection_jobs where job_id=%s", (job["job_id"],), owner=True) == "failed"


def test_previous_model_only_result_does_not_authorize_revoked_spending(current):
    from tests.lab_arena.collection_provider_credit_pg_test import proof, register

    p = current
    normal = register(p, 1, 1, 1_000, proof("original-account", 1_000))
    for n in (799, 811, 812, 813, 820, 823, 828):
        install(p, n)
    select(p, "withdrawn", 0, 0, 100)
    assert attempt(p, "withdrawn", None) == {"model": INKLING}
    with shared_control(p):
        assert attempt(p, "withdrawn", None) == {"model": INKLING}
    p.rpc("revoke", normal[0], normal[1], "live")
    assert attempt(p, "withdrawn", INKLING) is None
    assert attempt(p, "withdrawn", None) is None
