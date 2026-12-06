"""The standing allocator must not turn a teacher registration into an open draw."""

from uuid import uuid4

from psycopg2.extras import Json

from lab_arena.collection_intake import STANDING_ROUTES
from lab_arena.collection_pool import POOL_TERMS_HASH
from lab_arena.collection_programs import SMALL_C4_PAIR
from tests.lab_arena.collection_ordered_fallback_pg_test import install, select
from tests.lab_arena.ranked_evaluation_vault_postgres_test import (
    current, db, digest, pool, ranked_pool,  # noqa: F401
)


def test_only_selected_matched_p8_draws_are_admitted(ranked_pool):
    p = ranked_pool
    for migration in (865, 868, 870):
        install(p, migration)
    small, flash = SMALL_C4_PAIR
    models = list(SMALL_C4_PAIR) * 2
    routes = {m: STANDING_ROUTES[m].tag for m in models}
    name = "small-c4"
    sid = "P8-s10000017"

    def claim(roster=models, pins=routes, cases=None, expected=None):
        return p.rpc(
            "governed_claim", str(uuid4()), "sha256:" + digest(str(uuid4())),
            "pool-" + digest(name), "live", p.harness,
            Json(cases or [sid] * len(roster)), Json(roster), Json(dict.fromkeys(roster, 0)),
            Json(dict.fromkeys(roster, 25000)), POOL_TERMS_HASH, expected, 205, Json(pins),
        )

    denied = {"error": "invalid_pool_experiment"}
    assert claim() == denied
    count = "select count(*) from public.collection_selected_slots"
    before = p.sql(count, owner=True)
    install(p, 871)
    install(p, 871)
    assert p.sql(count, owner=True) == before
    # With an empty selection, ordinary pool fallback must never buy this pair.
    p.sql("delete from public.collection_selected_slots", owner=True)
    assert claim() is None
    assert claim([small], {small: routes[small]}) == denied
    assert claim(pins={**routes, small: "other/fp4"}) == denied
    assert claim(pins={**routes, flash: "deepinfra/fp4"}) == denied
    assert claim(cases=["P9-s10000017"] * 4) == denied
    assert claim(cases=["P8-s10000200"] * 4) == denied
    assert claim(cases=[sid] * 3 + ["P8-s10000018"]) == denied
    select(p, name, 0, 0, 24999)
    assert claim() is None
    p.sql("delete from public.collection_selected_slots where batch_id=%s",
          ("pool-" + digest(name),), owner=True)
    select(p, name, 0, 0, 25000)
    assert claim() == {"model": small}
    job = claim(expected=small)
    assert job["model"] == small and job["slot"] == 0
    assert claim() is None
