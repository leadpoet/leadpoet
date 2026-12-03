"""A lost-route funding map needs only the greatest draw the frozen pack can request."""

from psycopg2.extras import Json

from tests.lab_arena.collection_costly_outcome_admission_pg_test import finish, setup_grant
from tests.lab_arena.collection_ordered_fallback_pg_test import install
from tests.lab_arena.collection_provider_credit_pg_test import proof, register
from tests.lab_arena.collection_single_cap_claim_pg_test import current, db, pool
from tests.lab_arena.collection_v3_governor_pg_test import A, B, ROUTES, claim


def test_frozen_maximum_preserves_eligible_keys_priority_and_loss_holds(current):
    p = current
    setup_grant(p)
    for i in range(3):
        finish(p, f"priced-loss-{i}", 50)
    install(p, 834)
    normal = register(p, 2, 1, 130, proof("other-account", 124))
    reserve = register(p, 3, 0, 9_000)
    routes = Json({A: ROUTES[A], B: ROUTES[B]})

    def read(*args):
        slots = ", ".join(["%s"] * (len(args) + 1))
        return p.sql(
            f"select public.collection_unpriced_route_funds_v1({slots})",
            (routes, *args),
            owner=True,
        )

    install(p, 835)
    original = read()
    assert original["allowed"][A][normal[6].adapted["key_id"]] == [124, 1]
    assert original["allowed"][A][reserve[6].adapted["key_id"]] == [9_000, 0]
    install(p, 836)
    install(p, 836)
    install(p, 835)
    assert read() == original == read(None)
    for maximum in (1, 123, 124, 125, 9_001):
        bounded = read(maximum)
        assert bounded["all"] == min(original["all"], maximum)
        assert bounded["normal"] == min(original["normal"], maximum)
        assert bounded["allowed"].keys() == original["allowed"].keys()
        for model, by_key in original["allowed"].items():
            assert bounded["allowed"][model] == {
                key: [min(available, maximum), rank]
                for key, (available, rank) in by_key.items()
            }

    assert not p.sql(
        "select has_function_privilege('lab_arena_service',"
        "'public.collection_unpriced_route_funds_v1(jsonb,bigint)','execute')"
    )
    assert claim(p, "within-normal", models=[A], cost=100)["registration_id"] == normal[0]
    assert claim(p, "use-reserve", models=[A], cost=135)["registration_id"] == reserve[0]
    assert claim(p, "too-large", models=[A], cost=9_001) is None

    # A later edit to the canonical policy must also apply to the fast path.
    with p.driver.connect(**p.dsn) as connection, connection.cursor() as cursor:
        cursor.execute("set local role rate_test_migrator")
        cursor.execute("select pg_get_functiondef('public.collection_unpriced_route_funds_v1(jsonb)'::regprocedure)")
        definition = cursor.fetchone()[0]
        cursor.execute(definition.replace("RETURN allowed;", "RETURN jsonb_build_object('revised', true);"))
    assert read(100) == read() == {"revised": True}
