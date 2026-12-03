"""Route loss and affordability use the same authoritative funding candidates."""
from psycopg2.extras import Json

from tests.lab_arena.collection_costly_outcome_admission_pg_test import finish, setup_grant
from tests.lab_arena.collection_ordered_fallback_pg_test import install
from tests.lab_arena.collection_provider_credit_pg_test import proof, register
from tests.lab_arena.collection_single_cap_claim_pg_test import current, db, pool
from tests.lab_arena.collection_v3_governor_pg_test import A, B, ROUTES


def observed(p, routes, cap):
    with p.driver.connect(**p.dsn) as conn, conn.cursor() as c:
        c.execute("set local track_functions='all'")
        c.execute("set local role lab_arena_owner")
        c.execute("select collection_unpriced_route_funds_v1(%s,%s)", (Json(routes), cap))
        result = c.fetchone()[0]
        c.execute("select coalesce(pg_stat_get_xact_function_calls("
                  "'public.collection_funding_candidates_v1(integer)'::regprocedure),0)")
        return result, c.fetchone()[0]


def test_loss_checks_reuse_the_same_candidates_and_clear_routes_remain_lazy(current):
    p = current
    setup_grant(p)
    for i in range(3):
        finish(p, f"loss-{i}", 50)
    for n in (834, 835, 836):
        install(p, n)
    normal = register(p, 2, 1, 130, proof("independent-funded", 124))[6].adapted["key_id"]
    reserve = register(p, 3, 0, 9000)[6].adapted["key_id"]
    routes = {A: ROUTES[A], B: ROUTES[B]}
    caps = (1, 124, 125, 9001, None)
    original = {cap: observed(p, routes, cap) for cap in caps}
    assert original[125][0]["allowed"][A] == {normal: [124, 1], reserve: [125, 0]}
    assert original[125][1] == 2
    assert observed(p, {B: ROUTES[B]}, 125) == (None, 0)
    install(p, 842)
    install(p, 842)
    for cap in caps:
        assert observed(p, routes, cap) == (original[cap][0], 1)
    assert observed(p, {B: ROUTES[B]}, 125) == (None, 0)
    assert not p.sql("select has_function_privilege('lab_arena_service',"
                     "'public.collection_unpriced_route_funds_v1(jsonb,bigint)','execute')")
