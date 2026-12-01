"""A normal grant with a known positive balance outranks every unobserved or reserve grant."""
from types import SimpleNamespace

import pytest
from psycopg2.errors import LockNotAvailable

from tests.lab_arena.collection_ordered_fallback_pg_test import install
from tests.lab_arena.collection_provider_credit_pg_test import funded, proof, register
from tests.lab_arena.collection_unpriced_route_pg_test import scoped
from tests.lab_arena.collection_v3_governor_pg_test import A, claim, db, gov, pool


def preview_reads(p, locked=None):
    with p.driver.connect(**p.dsn) as conn, conn.cursor() as cursor:
        cursor.execute("set local track_functions='all'")
        cursor.execute("set local role lab_arena_service")

        def rpc(name, *args):
            assert name == "governed_claim"
            cursor.execute(
                "select public.collection_governed_claim_v1(" + ",".join(["%s"] * len(args)) + ")",
                args,
            )
            return cursor.fetchone()[0]

        observer = SimpleNamespace(harness=p.harness, rpc=rpc)
        assert claim(observer, "cold-grants", models=(A,), cost=100, expected=None) == {"model": A}
        if locked is not None:
            for table, id_field, value in (("collection_registrations", "registration_id", locked[0]),
                                           ("collection_keys", "key_id", locked[6].adapted["key_id"])):
                with p.driver.connect(**p.dsn) as contender, contender.cursor() as other:
                    other.execute("set local role lab_arena_owner")
                    with pytest.raises(LockNotAvailable):
                        other.execute(f"select 1 from {table} where {id_field}=%s for update nowait", (value,))

        cursor.execute(
            "select pg_stat_get_xact_function_calls('public.collection_pool_available_v1(uuid,uuid)'::regprocedure)"
        )
        return cursor.fetchone()[0]


def test_qualified_normal_skips_unrelated_payer_ledgers_and_lock_is_preserved(scoped):
    p, funded_normal = scoped
    install(p, 793)
    for i in range(2, 9):
        register(p, i, 1, 90_000)
    register(p, 9, 0, 300_000, proof("large-reserve", 300_000))
    old_reads = preview_reads(p)
    install(p, 808)
    install(p, 808)
    assert preview_reads(p, funded_normal) <= old_reads - 6
    assert claim(p, "cold-grants", models=(A,), cost=100)["registration_id"] == funded_normal[0]


def test_unconfirmed_normal_precedes_reserve_and_neither_can_overspend(scoped):
    p, normal = scoped
    install(p, 793)
    install(p, 808)
    assert p.rpc("revoke", normal[0], normal[1], "live")["status"] == "revoked"
    other = register(p, 2, 1, 850)
    reserve = register(p, 3, 0, 3_000, proof("reserve", 2_100))
    assert claim(p, "normal", models=(A,), cost=800)["registration_id"] == other[0]
    assert claim(p, "backup", models=(A,), cost=1_800)["registration_id"] == reserve[0]
    assert claim(p, "no-eligible-payer", models=(A,), cost=900) is None


def test_shared_confirmed_credit_and_oldest_tie_under_simultaneous_claims(scoped):
    from concurrent.futures import ThreadPoolExecutor

    p, initial = scoped
    install(p, 793)
    install(p, 808)
    p.rpc("revoke", initial[0], initial[1], "live")
    older = register(p, 2, 1, 30_000, proof("shared", 10_000))
    register(p, 3, 1, 30_000, proof("shared", 10_000))
    separate = register(p, 4, 1, 7_000, proof("separate", 7_000))
    with ThreadPoolExecutor(2) as threads:
        runs = list(threads.map(lambda i: claim(p, f"parallel-{i}", models=(A,), cost=6_000), range(2)))
    assert {r["registration_id"] for r in runs} == {older[0], separate[0]}


def test_full_schema_separates_licensed_research_from_sandbox_payer(pool):
    from tests.lab_arena.collection_live_gtm_research_pg_test import _claim_research, _research_enrollment
    from tests.lab_arena.collection_pool_reward_rate_pg_test import migrate
    from tests.lab_arena.collection_v3_governor_pg_test import capacity, install_governor

    p = pool
    migrate(p)
    install_governor(p)
    for n in (774, 776, 777, 778, 779, 780, 782, 783, 786, 787, 788, 789, 790, 791, 792,
              793, 794, 795, 797, 798, 803, 806, 807, 808):
        install(p, n)
    p.activate()
    assert capacity(p)
    normal = register(p, 1, 1, 12_000, proof("synthetic", 12_000))
    licensed = _research_enrollment(p, 3, 1, 30_000)
    assert p.rpc("register", *licensed)["status"] == "enrolled"
    assert claim(p, "synthetic", models=(A,), cost=100)["registration_id"] == normal[0]
    assert _claim_research(p, "wrong-license", licensed_registration=normal[0]) is None
    assert _claim_research(p, "licensed", licensed_registration=licensed[0])["registration_id"] == licensed[0]
