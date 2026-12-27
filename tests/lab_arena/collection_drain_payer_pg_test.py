"""1264: one account pays until it cannot. Then the one with the most free money starts. Reserves stay last."""
from contextlib import closing
from pathlib import Path

import pytest

from tests.lab_arena.collection_ordered_fallback_pg_test import install
from tests.lab_arena.collection_rate_independent_pg_test import done, production_shape, revoke
from tests.lab_arena.collection_rate_migration_pg_test import draw, enroll, read, stack
from tests.lab_arena.ranked_evaluation_vault_postgres_test import (  # noqa: F401 (pytest fixtures)
    current, db, pool, ranked_pool,
)

CLAIM = ("select prosrc from pg_proc where oid='public.collection_governed_claim_v1"
         "(uuid,text,text,text,text,jsonb,jsonb,jsonb,jsonb,text,text,bigint,jsonb)'::regprocedure")
CAP = 20_000_000


@pytest.fixture
def before(ranked_pool):  # noqa: F811
    p = ranked_pool
    stack(p)
    production_shape(p)
    for version in (880, 882, 901, 904):
        install(p, version)
    p.sql("update collection_registrations set revoked_at=now() where revoked_at is null", owner=True)
    p.draws = 0
    return p


@pytest.fixture
def drained(before):
    install(before, 1264)
    once = before.sql(CLAIM, owner=True)
    install(before, 1264)
    assert before.sql(CLAIM, owner=True) == once  # A second run changes nothing.
    return before


def fund(p, index, account, usd, **alter):
    grant = enroll(p, index, CAP, account, **alter)
    grant = dict(rid=grant[0], key=grant[6].adapted["key_id"], hotkey=grant[1])
    money(p, grant, usd)
    return grant


def money(p, grant, usd, **age):
    """One fixture cent is a thousandth of a real one, so the user's 1,000 dollars is 1,000,000 here."""
    read(p, grant["key"], int(usd * 1000), **age)


def payer(p):
    p.draws += 1
    job = done(p, draw(p, f"drain-{p.draws}", 0))
    return job and job["registration_id"]


def test_the_owner_example_pays_from_one_account_at_a_time(drained):
    p = drained
    one, two = fund(p, 3, "miner-1", 1000), fund(p, 4, "miner-2", 200)
    reserve = fund(p, 5, "miner-3", 10_000, priority=0)
    for left in (1000, 500, 199, 120, 60):  # It keeps paying below miner 2's balance.
        money(p, one, left)
        assert payer(p) == one["rid"]
    money(p, one, 0)
    assert payer(p) == two["rid"]
    money(p, one, 500)  # A top-up waits. Miner 2 is the one being drained.
    assert payer(p) == two["rid"]
    money(p, two, 0)
    assert payer(p) == one["rid"]
    money(p, one, 0)
    assert payer(p) == reserve["rid"] == payer(p)
    money(p, two, 100)  # Any normal money goes before the reserve again.
    assert payer(p) == two["rid"]


def test_before_this_change_the_larger_balance_took_every_start(before):
    p = before
    one, two = fund(p, 3, "miner-1", 1000), fund(p, 4, "miner-2", 200)
    assert payer(p) == one["rid"]
    money(p, one, 199)
    assert payer(p) == two["rid"]
    original = p.sql(CLAIM, owner=True)
    install(p, 1264)
    money(p, two, 150)
    assert payer(p) == two["rid"]  # Miner 2 paid last, so it is the one drained now.
    template = Path(__file__).parents[2] / "scripts/1264-drain-one-payer-first-rollback.sql.template"
    for _ in range(2):
        with closing(p.driver.connect(**p.dsn)) as conn, conn, conn.cursor() as c:
            c.execute("set role rate_test_migrator")
            c.execute(template.read_text())
        assert p.sql(CLAIM, owner=True) == original
    assert payer(p) == one["rid"]


def test_a_pause_does_not_hand_the_queue_to_a_small_new_account(drained):
    p = drained
    one = fund(p, 3, "miner-1", 1000)
    assert payer(p) == one["rid"]
    money(p, one, 900, minutes_ago=600)
    small = fund(p, 4, "newcomer", 60)  # Enrolling gives the newcomer the only fresh reading.
    assert payer(p) == one["rid"]
    # An account that left does not hold the place open.
    revoke(p, one["rid"])
    assert payer(p) == small["rid"]


def test_the_next_payer_is_the_richest_and_not_an_earlier_one(drained):
    p = drained
    earlier = fund(p, 3, "earlier", 300)
    assert payer(p) == earlier["rid"]
    money(p, earlier, 0)
    now, rich = fund(p, 4, "now", 400), None
    assert payer(p) == now["rid"]
    money(p, earlier, 100)
    rich = fund(p, 5, "rich", 800)
    assert payer(p) == now["rid"]
    money(p, now, 0)
    assert payer(p) == rich["rid"]
    # The same holds when the paying account withdraws instead of running dry.
    money(p, now, 700)
    revoke(p, rich["rid"])
    assert payer(p) == now["rid"]


def test_the_place_belongs_to_the_account_and_not_to_one_key(drained):
    p = drained
    first, other = fund(p, 3, "miner-1", 300), fund(p, 4, "miner-2", 200)
    sibling = fund(p, 5, "miner-1", 300)
    assert payer(p) in (first["rid"], sibling["rid"])
    for grant in (first, sibling):
        money(p, grant, 100)
    revoke(p, first["rid"])
    assert payer(p) == sibling["rid"]
    # More keys on one account add no money and no turns.
    money(p, sibling, 0)
    assert payer(p) == other["rid"]


def test_reserves_drain_one_at_a_time_too(drained):
    p = drained
    big, small = fund(p, 3, "reserve-1", 500, priority=0), fund(p, 4, "reserve-2", 200, priority=0)
    assert payer(p) == big["rid"]
    money(p, big, 100)
    assert payer(p) == big["rid"]
    money(p, big, 0)
    assert payer(p) == small["rid"]
