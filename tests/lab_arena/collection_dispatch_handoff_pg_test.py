"""A full paid worker cohort may include one real dispatch crossing the first finish."""
from contextlib import closing
import time

import pytest

from tests.lab_arena.collection_accounted_capacity_pg_test import fund
from tests.lab_arena.collection_capacity_readiness_pg_test import set_limit
from tests.lab_arena.collection_costly_outcome_admission_pg_test import setup_grant
from tests.lab_arena.collection_ordered_fallback_pg_test import install
from tests.lab_arena.collection_single_cap_claim_pg_test import INKLING, acquire, current, db, pool
from tests.lab_arena.collection_v3_governor_pg_test import capacity, digest


@pytest.fixture
def handoff_pool(current, monkeypatch):
    # Keep the actual admission clock running. As in roster_pool, reuse one backend
    # for serial fixture calls. Pool.sql still commits each call with SET LOCAL ROLE.
    with closing(current.driver.connect(**current.dsn)) as conn:
        monkeypatch.setattr(current, "sql_connection", conn)
        yield current


@pytest.mark.parametrize(
    "late_index,already_finished,late_delay,qualifies",
    [(-1, 1, 0, True), (-1, 2, 0, False), (-2, 1, 0, False), (-1, 1, 5.1, False)],
)
def test_one_paid_handoff_at_the_full_128_tier(handoff_pool, late_index, already_finished, late_delay, qualifies):
    p = handoff_pool
    setup_grant(p)
    install(p, 838)
    install(p, 841)
    install(p, 852)
    install(p, 852)
    p.sql("update collection_worker_limit set lanes=128, changed_at=clock_timestamp()", owner=True)
    assert capacity(p)
    token = "sha256:" + digest("funded-dispatch")
    jobs = []
    for i in range(128):
        job = acquire(p, "handoff", models=(INKLING,) * 128, token=token)
        assert job
        jobs.append(job)
        if i != 128 + late_index:
            fund(p, job, token, 20)
    for job in jobs[:already_finished]:
        p.finish(job, token)
    if late_delay:
        time.sleep(late_delay)
    fund(p, jobs[late_index], token, 20)
    for job in jobs[already_finished:]:
        p.finish(job, token, passed=False)

    if qualifies:
        assert set_limit(p, 256) == 256
    else:
        with pytest.raises(p.driver.Error, match="prior worker tier lacks"):
            set_limit(p, 256)
        assert p.rpc("worker_lanes") == 128
