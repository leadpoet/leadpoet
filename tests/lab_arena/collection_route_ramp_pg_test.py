"""Route hints and funded claims must agree even when a stale preview races."""

from concurrent.futures import ThreadPoolExecutor

import pytest
from psycopg2.extras import Json

from tests.lab_arena.collection_ordered_fallback_pg_test import install, select
from tests.lab_arena.collection_v3_governor_pg_test import A, B, ROUTES, claim
from tests.lab_arena.ranked_evaluation_vault_postgres_test import (
    current, db, digest, pool, ranked_pool,  # noqa: F401
)


@pytest.mark.parametrize("teacher_first", [False, True])
def test_route_ramp_and_healthy_fallback(ranked_pool, teacher_first):
    p = ranked_pool
    for version in (865, 868, 870):
        install(p, version)
    if teacher_first:
        for version in (871, 872):
            install(p, version)
    install(p, 873)
    install(p, 879)
    install(p, 879)
    if not teacher_first:
        for version in (871, 872, 879):
            install(p, version)
    p.sql("DELETE FROM public.collection_selected_slots", owner=True)
    name = "route-ramp"
    models = (B,) * 12 + (A,)
    for slot in range(len(models)):
        select(p, name, slot, 0, 100)
    token = "sha256:" + digest("route-test")

    def draw(expected):
        return claim(p, name, models=models, expected=expected, epoch=205, token=token)

    def visible():
        return p.rpc("routable_packs", Json(ROUTES)) == ["pool-" + digest(name)]

    assert draw(None) == {"model": B}
    delay, required = (240, 8) if teacher_first else (60, 2)
    p.rpc("route_backoff", B, ROUTES[B], delay)
    assert draw(None) == {"model": A}
    assert draw(A)["reward_rate_bps"] == 13000
    assert not visible()
    p.sql("UPDATE collection_route_backoff SET unavailable_until=now()-interval '1 second' "
          "WHERE model=%s", (B,), owner=True)
    assert visible()
    with ThreadPoolExecutor(2) as workers:
        results = list(workers.map(draw, [B, B]))
    assert results.count(None) == 1
    probe, = [r for r in results if r]
    assert not visible()
    for i in range(required):
        request = f"probe-{i}"
        assert p.reserve(probe, token, request, 10) == "reserved"
        p.record(probe, token, request, 3, "gen-" + request)
        p.finish(probe, token, passed=False, epoch=205)
        probe = draw(B)
        assert probe["reward_rate_bps"] == 13000
        assert visible() == (i + 1 == required)
        assert draw(None) == ({"model": B} if i + 1 == required else None)
    assert draw(B)
    assert not visible()
    # A freshly selected healthy pack remains reachable during recovery.
    select(p, "healthy", 0, 0, 100)
    assert claim(p, "healthy", models=(A,), epoch=205, expected=None) == {"model": A}
    healthy = claim(p, "healthy", models=(A,), epoch=205, expected=A, token=token)
    assert healthy["reward_rate_bps"] == 13000
    p.rpc("finish", healthy["job_id"], token, "failed", Json({}), None, 205)
    assert draw(None) is None
    p.sql("UPDATE collection_route_backoff SET unavailable_until=now()-interval '16 minutes' "
          "WHERE model=%s", (B,), owner=True)
    assert visible() and draw(None) == {"model": B}
