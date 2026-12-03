"""Exercise promotion with full funded overlap and a separate recent economic sample."""
import pytest
from psycopg2.extras import Json

from tests.lab_arena.collection_capacity_readiness_pg_test import set_limit
from tests.lab_arena.collection_ordered_fallback_pg_test import install
from tests.lab_arena.collection_v3_governor_pg_test import A, B, capacity, claim, db, digest, gov, pool


def setup_tier(p):
    install(p, 805)
    install(p, 818)
    p.sql("update collection_worker_limit set lanes=66, changed_at=now()", owner=True)
    assert capacity(p)
    return "sha256:" + digest("accounted-capacity")


def fund(p, job, token, cost):
    assert p.reserve(job, token, "generate-1", cost) == "reserved"
    p.record(job, token, "generate-1", cost, "gen-" + job["job_id"])


def test_paid_overlap_with_completed_failures_and_recent_covered_spend(gov):
    p = gov
    token = setup_tier(p)
    jobs = []
    for i in range(66):
        job = claim(p, "overlap", cost=1000, models=(A, B) * 33, token=token)
        fund(p, job, token, 20 if i < 59 else 800)
        if i in (64, 65):
            assert p.reserve(job, token, "uncertain", 150) == "reserved"
        jobs.append(job)
    for i, job in enumerate(jobs):
        if i < 59:
            p.finish(job, token, passed=i % 2 == 0, epoch=201)
        else:
            p.rpc("finish", job["job_id"], token, "failed", Json({}), None, 201)
    with pytest.raises(p.driver.Error):
        set_limit(p, 128)  # Original 95% gate refuses this closed funded group.
    install(p, 838)
    install(p, 838)
    for _ in range(7):
        job = claim(p, "recovery", cost=1000, token=token)
        fund(p, job, token, 20)
        p.finish(job, token, epoch=201)
    with pytest.raises(p.driver.Error):
        set_limit(p, 128)  # Recent targets still fall short of total provider spend.
    for _ in range(13):
        job = claim(p, "recovery", cost=1000, token=token)
        fund(p, job, token, 800)
        p.finish(job, token, passed=False, epoch=201)
    with pytest.raises(p.driver.Error):
        set_limit(p, 128)  # Positive against known bills, negative including both outstanding holds.
    job = claim(p, "recovery", cost=1000, token=token)
    fund(p, job, token, 800)
    p.finish(job, token, epoch=201)
    with pytest.raises(p.driver.Error):
        set_limit(p, 256)
    assert set_limit(p, 128) == 128
    with pytest.raises(p.driver.Error):
        p.rpc("set_worker_lanes", 256)
    assert p.sql(
        "select sum(price_microusd) from collection_jobs where job_id=any(%s::uuid[]) and status='failed'",
        ([j["job_id"] for j in jobs],), owner=True,
    ) == 0


def test_overlapping_leases_without_overlapping_billed_jobs_do_not_scale(gov):
    p = gov
    token = setup_tier(p)
    install(p, 838)
    jobs = [claim(p, "serial", models=(A, B) * 33, token=token) for _ in range(66)]
    for job in jobs:
        fund(p, job, token, 20)
        p.finish(job, token, epoch=201)
    with pytest.raises(p.driver.Error):
        set_limit(p, 128)
    assert p.rpc("worker_lanes") == 66
