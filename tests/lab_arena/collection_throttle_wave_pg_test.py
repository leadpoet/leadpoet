"""A burst of receipts from one route is one cooldown, not repeated failed probes."""
from concurrent.futures import ThreadPoolExecutor

from tests.lab_arena.collection_ordered_fallback_pg_test import install
from tests.lab_arena.collection_v3_governor_pg_test import db, gov, pool


def test_parallel_throttle_wave_honors_existing_hold_and_next_probe(gov):
    route = ("example/model", "approved/route")
    for _ in range(2):
        install(gov, 850)

    def note(wait):
        return gov.rpc("route_backoff", *route, wait)

    def stored():
        return gov.sql(
            "select delay_seconds from collection_route_backoff where model=%s and route=%s",
            route, owner=True,
        )

    first = note(0)
    with ThreadPoolExecutor(max_workers=4) as workers:
        assert list(workers.map(note, [0] * 4)) == [first] * 4
    assert stored() == 30
    gov.sql("update collection_route_backoff set unavailable_until=now()-interval '1 second'"
            " where model=%s and route=%s", route, owner=True)
    second = note(0)
    assert second > first and stored() == 60
    explicit = note(240)
    assert explicit > second and stored() == 240
    assert note(0) == explicit
    assert gov.rpc("route_backoff", route[0], "other/route", 0) < explicit
