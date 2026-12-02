"""The priority-zero work rank needs no lower-ranked spare-funding map."""

from psycopg2.extras import Json

from tests.lab_arena.collection_ordered_fallback_pg_test import install, select
from tests.lab_arena.collection_provider_credit_pg_test import proof, register
from tests.lab_arena.collection_single_cap_claim_pg_test import (
    INKLING,
    INKLING_ROUTE,
    acquire,
    current,
    db,
    pool,
)
from tests.lab_arena.collection_v3_governor_pg_test import A, ROUTES, digest


def measured(p, name, expected, models=(INKLING, A), budgets=None):
    from uuid import uuid4
    from lab_arena.collection_pool import POOL_TERMS_HASH

    with p.driver.connect(**p.dsn) as conn, conn.cursor() as c:
        c.execute("set local track_functions='all'")
        c.execute("set local role lab_arena_service")
        c.execute(
            """select public.collection_governed_claim_v1(
            %s,%s,%s,'live',%s,%s,%s,%s,%s,%s,%s,201,%s)""",
            (
                str(uuid4()),
                "sha256:" + digest(str(uuid4())),
                "pool-" + digest(name),
                p.harness,
                Json(["P9-s1001"] * len(models)),
                Json(list(models)),
                Json(dict.fromkeys(models, 0)),
                Json(dict.fromkeys(models, 100) if budgets is None else budgets),
                POOL_TERMS_HASH,
                expected,
                Json({m: INKLING_ROUTE if m == INKLING else ROUTES[m] for m in models}),
            ),
        )
        job = c.fetchone()[0]
        c.execute(
            "select coalesce(pg_stat_get_xact_function_calls('public.collection_phase_grant_map_v1(text)'::regprocedure),0)"
        )
        return job, c.fetchone()[0]


def prepare(p):
    register(p, 1, 1, 100000, proof("normal", 100000))
    for n in (799, 811, 812, 813):
        install(p, n)


def test_ready_front_slot_keeps_selection_and_avoids_phase_replay(current):
    p = current
    prepare(p)
    select(p, "mixed", 0, 0, 100)
    select(p, "mixed", 1, 1, 100)
    assert measured(p, "mixed", None) == ({"model": INKLING}, 1)
    install(p, 820)
    install(p, 820)
    assert measured(p, "mixed", None) == ({"model": INKLING}, 0)
    assert measured(p, "mixed", A) == (None, 0)
    job, reads = measured(p, "mixed", INKLING)
    assert job["slot"] == 0 and reads == 0
    # An existing running higher-ranked job still holds its floor.
    assert measured(p, "mixed", None) == (None, 1)


def test_held_front_slot_falls_back_to_exact_spare_key(current):
    p = current
    prepare(p)
    # Larger floor and a smaller, independently funded grant below it.
    register(p, 2, 1, 100, proof("small", 100))
    select(p, "top", 0, 0, 250)
    select(p, "later", 0, 1, 100)
    assert acquire(p, "top", models=(INKLING,), cost=250, expected=None) == {
        "model": INKLING
    }
    p.rpc("route_backoff", INKLING, INKLING_ROUTE, 120)
    assert measured(p, "later", None, (A,)) == ({"model": A}, 1)
    install(p, 820)
    row, reads = measured(p, "later", A, (A,))
    assert row["miner_hotkey"] == "5" + "C" * 47 and reads == 1


def test_same_pack_front_refusal_runs_original_full_query_before_issuing(current):
    p = current
    prepare(p)
    lower = register(p, 2, 1, 101, proof("spare", 101))
    budgets = {INKLING: 250, A: 100}
    select(p, "both", 0, 0, 250)
    select(p, "both", 1, 1, 100)
    assert measured(p, "both", None, budgets=budgets) == ({"model": INKLING}, 1)
    p.rpc("route_backoff", INKLING, INKLING_ROUTE, 120)
    assert measured(p, "both", None, budgets=budgets) == ({"model": A}, 1)
    install(p, 820)
    assert measured(p, "both", None, budgets=budgets) == ({"model": A}, 1)
    j, reads = measured(p, "both", A, budgets=budgets)
    assert reads == 1 and j["slot"] == 1 and j["registration_id"] == lower[0]
