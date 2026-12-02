"""Read-only eligibility and a single funded writer can overlap under the operator controls."""
from contextlib import contextmanager
from concurrent.futures import ThreadPoolExecutor

import psycopg2
import pytest

from tests.lab_arena.collection_front_rank_pg_test import prepare
from tests.lab_arena.collection_ordered_fallback_pg_test import install, select
from tests.lab_arena.collection_provider_credit_pg_test import proof, register
from tests.lab_arena.collection_shared_preview_pg_test import attempt, shared_control
from tests.lab_arena.collection_single_cap_claim_pg_test import INKLING, acquire, current, db, pool


@contextmanager
def transaction_lock(p, name):
    with p.driver.connect(**p.dsn) as conn, conn.cursor() as cursor:
        cursor.execute("select pg_advisory_xact_lock(hashtextextended(%s,0))", (name,))
        yield


def test_one_funded_writer_progresses_under_shared_eligibility_reads(current):
    p = current
    prepare(p)
    for number in (820, 823, 828, 830, 830):
        install(p, number)
    for name in ("first", "next"):
        select(p, name, 0, 0, 100)
        assert acquire(p, name, (INKLING,), expected=None) == {"model": INKLING}

    with shared_control(p):
        assert attempt(p, "first", INKLING)["model"] == INKLING
    with transaction_lock(p, "collection_standing_funded_writer:finney:71"):
        assert attempt(p, "next", None) == {"model": INKLING}
        with pytest.raises(psycopg2.errors.LockNotAvailable):
            attempt(p, "next", INKLING)
    for control in ("lab-arena-claim-control", "collection_claim:finney:71"):
        with transaction_lock(p, control):
            for expected in (None, INKLING):
                with pytest.raises(psycopg2.errors.LockNotAvailable):
                    attempt(p, "next", expected)
    assert attempt(p, "next", INKLING)["slot"] == 0
    assert attempt(p, "next", INKLING) is None


def test_paid_readers_racing_for_one_grant_cannot_double_commit_its_budget(current):

    p = current
    grant = register(p, 1, 1, 200, proof("one-funded-grant", 200))
    for n in (799, 811, 812, 813, 820, 823, 828, 830):
        install(p, n)
    models = (INKLING,) * 12
    assert acquire(p, "finite-funds", models, cost=100, expected=None) == {"model": INKLING}

    def claim(_):
        return acquire(p, "finite-funds", models, cost=100, expected=INKLING)

    with ThreadPoolExecutor(8) as workers:
        jobs = [j for j in workers.map(claim, range(12)) if j]
    assert len(jobs) == len({j["job_id"] for j in jobs}) == 2
    assert {j["slot"] for j in jobs} == {0, 1}
    assert all(j["registration_id"] == grant[0] for j in jobs)
    assert acquire(p, "finite-funds", models, cost=100, expected=None) is None
