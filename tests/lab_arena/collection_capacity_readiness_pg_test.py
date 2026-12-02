"""Capacity can tolerate observed, accounted failures without paying for them."""

import pytest
from psycopg2.extras import Json

from tests.lab_arena.collection_v3_governor_pg_test import (
    A,
    B,
    ROUTES,
    capacity,
    claim,
    db,
    digest,
    gov,
    pool,
)
from tests.lab_arena.collection_ordered_fallback_pg_test import install


def set_limit(p, n):
    return p.sql("select collection_set_worker_lanes_v1(%s)", (n,), owner=True)


def test_funded_occupancy_with_two_terminal_failures_can_scale(gov):
    p = gov
    install(p, 805)
    install(p, 818)
    install(p, 818)
    # Fixture setup only. Exercise every actual lease, reservation, invoice and finish.
    p.sql(
        "update collection_worker_limit set lanes=40,changed_at=clock_timestamp()",
        owner=True,
    )
    assert capacity(p)
    token = "sha256:" + digest("source")
    jobs = [claim(p, "mixed", models=(A, B) * 20, token=token) for _ in range(40)]
    assert all(jobs)
    for i, j in enumerate(jobs):
        if i == 39:
            continue
        assert p.reserve(j, token, "generation", 50) == "reserved"
        p.record(j, token, "generation", 20, "gen-" + j["job_id"])
        if i < 38:
            p.finish(j, token, passed=(i % 2 == 0), epoch=201)
        else:
            p.rpc("finish", j["job_id"], token, "failed", Json({}), None, 201)
    with pytest.raises(p.driver.Error):
        set_limit(p, 66)  # The full group still contains an unfinished job.
    last = jobs[-1]
    assert p.reserve(last, token, "generation", 50) == "reserved"
    p.record(last, token, "generation", None, "gen-last", status=502)
    p.rpc("finish", last["job_id"], token, "failed", Json({}), None, 201)
    with pytest.raises(p.driver.Error):
        set_limit(p, 128)
    p.rpc("route_backoff", A, ROUTES[A], 120)
    p.rpc("route_backoff", B, ROUTES[B], 120)
    with pytest.raises(p.driver.Error):
        set_limit(p, 66)
    # A local outage is compatible with scaling the available route.
    p.sql(
        "update collection_route_backoff set unavailable_until=now()-interval '1 second' where model=%s",
        (B,),
        owner=True,
    )
    assert set_limit(p, 66) == 66
    assert (
        p.sql(
            "select price_microusd from collection_jobs where job_id=%s",
            (last["job_id"],),
            owner=True,
        )
        == 0
    )
    assert (
        p.sql(
            "select count(*) from collection_unsettled_standing_calls where job_id=%s",
            (last["job_id"],),
            owner=True,
        )
        == 1
    )
    with pytest.raises(p.driver.Error):
        set_limit(p, 128)
    assert set_limit(p, 40) == 40


@pytest.mark.parametrize("incomplete,unfunded", [(3, False), (1, True)])
def test_low_quality_or_unfunded_overlap_does_not_qualify(gov, incomplete, unfunded):
    p = gov
    install(p, 805)
    install(p, 818)
    p.sql("update collection_worker_limit set lanes=40, changed_at=now()", owner=True)
    assert capacity(p)
    tk = "sha256:" + digest("threshold")
    jobs = [claim(p, "limits", models=(A, B) * 20, token=tk) for _ in range(40)]
    for i, j in enumerate(jobs):
        if i != 39 or not unfunded:
            p.reserve(j, tk, "generate-1", 80)
            p.record(j, tk, "generate-1", 30, "gen-" + j["job_id"])
        if i < 40 - incomplete:
            p.finish(j, tk, epoch=201)
        else:
            p.rpc("finish", j["job_id"], tk, "failed", Json({}), None, 201)
    with pytest.raises(p.driver.Error):
        set_limit(p, 66)
    assert p.rpc("worker_lanes") == 40
    with pytest.raises(p.driver.Error):
        p.rpc("set_worker_lanes", 66)
