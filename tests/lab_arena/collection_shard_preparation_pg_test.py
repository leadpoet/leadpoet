"""Prepared workers race through the unchanged native cap and spend authorizations."""
from concurrent.futures import ThreadPoolExecutor

from scripts.run_locked_collection import governed_lane_ids
from tests.lab_arena.collection_front_rank_pg_test import prepare, INKLING, acquire, current, db, pool
from tests.lab_arena.collection_ordered_fallback_pg_test import install


def test_prepared_callers_cannot_oversubscribe_or_duplicate_funded_draws(current):
    p = current
    prepare(p)
    for n in (818, 820, 823, 828, 830):
        install(p, n)
    p.sql("update collection_worker_limit set lanes=66 where singleton", owner=True)
    slots = [lane for shard in range(3) for lane in governed_lane_ids(66, shard, preparing=True)]
    assert len(slots) == 72
    models = (INKLING,) * len(slots)

    def funded(_):
        observed = acquire(p, "bounded-host-workers", models, expected=None)
        if not observed:
            return None
        assert observed == {"model": INKLING}
        return acquire(p, "bounded-host-workers", models, expected=INKLING)

    with ThreadPoolExecutor(8) as workers:
        jobs = [job for job in workers.map(funded, slots) if job]
    assert len(jobs) == len({job["slot"] for job in jobs}) == 66
    assert len({job["job_id"] for job in jobs}) == 66
    assert p.sql("select max(concurrent_claims) from collection_governed_jobs", owner=True) == 66
    assert acquire(p, "bounded-host-workers", models, expected=None) is None
