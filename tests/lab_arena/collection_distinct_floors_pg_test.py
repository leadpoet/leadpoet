"""Use the original per-wallet proof once for equal floors in one statement."""
from tests.lab_arena.collection_front_rank_pg_test import (
    INKLING, acquire, current, db, measured, pool, prepare,
)
from tests.lab_arena.collection_ordered_fallback_pg_test import install, select
from tests.lab_arena.collection_provider_credit_pg_test import proof, register


def ranked_map(p):
    with p.driver.connect(**p.dsn) as conn, conn.cursor() as c:
        c.execute("set local track_functions='all'")
        c.execute("set local role lab_arena_owner")
        c.execute("select public.collection_phase_grant_map_v1(NULL)")
        ranks = c.fetchone()[0]
        c.execute("""select coalesce(pg_stat_get_xact_function_calls(
            'public.collection_spare_grants_v1(bigint)'::regprocedure),0)""")
        return ranks, c.fetchone()[0]


def test_identical_floors_read_original_wallets_once(current):
    p = current
    prepare(p)
    install(p, 820)
    small = register(p, 2, 1, 40, proof("independent-spare", 40))
    # Register each immutable pack before marking ranks. An unknown pack has floor one.
    for name, cap in (("first", 100), ("second", 100), ("third", 30)):
        assert acquire(p, name, (INKLING,), cost=cap, expected=None)
    for rank, (name, cap) in enumerate((("first", 100), ("second", 100), ("third", 30))):
        select(p, name, 0, rank, cap)
    prior, calls = ranked_map(p)
    assert calls == 2 and prior["1"] == prior["2"] and prior["2"]["maximum"] == 40
    install(p, 823)
    install(p, 823)
    assert ranked_map(p) == (prior, 1)
    assert measured(p, "first", None, (INKLING,)) == ({"model": INKLING}, 0)
    assert acquire(p, "third", (INKLING,), cost=30)["registration_id"] == small[0]


def test_unaffordable_pack_skips_spare_funding_and_leases_nothing(current):
    p = current
    prepare(p)
    install(p, 820)
    select(p, "too-large", 0, 0, 100)
    select(p, "too-large", 1, 1, 100)
    p.sql("update collection_epoch_capacity set target_limit_microusd=149 where epoch=201", owner=True)
    assert measured(p, "too-large", INKLING) == (None, 1)
    install(p, 823)
    assert measured(p, "too-large", INKLING) == (None, 0)
    p.sql("update collection_epoch_capacity set target_limit_microusd=150 where epoch=201", owner=True)
    job, calls = measured(p, "too-large", INKLING)
    assert job["slot"] == 0 and calls == 0


def test_different_floors_and_unknown_batches_remain_distinct(current):
    p = current
    prepare(p)
    install(p, 820)
    register(p, 2, 1, 40, proof("tiny", 40))
    register(p, 3, 1, 90, proof("medium", 90))
    for name, cap in (("top", 100), ("middle", 80), ("last", 25)):
        assert acquire(p, name, (INKLING,), cost=cap, expected=None)
    for rank, (name, cap) in enumerate((("top", 100), ("middle", 80), ("last", 25))):
        select(p, name, 0, rank, cap)
    before, calls = ranked_map(p)
    assert calls == 2 and before["1"]["maximum"] == 90 and before["2"]["maximum"] == 40
    install(p, 823)
    assert ranked_map(p) == (before, 2)
    select(p, "unregistered", 0, 0, 100)
    closed = {"keys": {}, "normal": 0, "maximum": 0}
    assert ranked_map(p) == ({"1": closed, "2": closed}, 0)
