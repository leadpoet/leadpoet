"""Real native claim and funding order with multiple frozen cohorts."""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from psycopg2.extras import Json
import pytest
from tests.lab_arena.collection_provider_credit_pg_test import funded, proof, register
from tests.lab_arena.collection_v3_governor_pg_test import (
    A,
    B,
    ROUTES,
    capacity,
    claim,
    db,
    gov,
    pool,
    digest,
)


def install(p, n):
    (file,) = (
        Path(__file__).resolve().parents[2].joinpath("scripts").glob(str(n) + "-*.sql")
    )
    with p.driver.connect(**p.dsn) as conn, conn.cursor() as c:
        c.execute("set role rate_test_migrator")
        c.execute(file.read_text())


@pytest.fixture
def ordered(funded):
    for n in (777, 778, 783, 786, 788, 789, 803):
        install(funded, n)
    return funded


def select(p, batch, slot, rank, cap):
    p.sql(
        "insert into public.collection_selected_slots(batch_id,slot,work_rank,draw_cap) values(%s,%s,%s,%s)",
        ("pool-" + digest(batch), slot, rank, cap),
        owner=True,
    )


def test_lower_draw_uses_only_stranded_key_and_preserves_new_funding(ordered):
    p = ordered
    low = register(p, 1, 1, 48, proof("small-wallet", 100000))
    medium = register(p, 2, 1, 22, proof("tiny-wallet", 100000))
    large = register(p, 3, 1, 10000, proof("large-wallet", 10000))
    for i in range(5):
        select(p, "top", i, 0, 100)
    assert claim(p, "top", cost=100, expected=None) == {"model": A}
    # An unaffordable model before the eligible cheaper one must not starve this pack.
    select(p, "middle", 0, 1, 110)
    select(p, "middle", 1, 1, 45)
    select(p, "bottom", 0, 2, 18)
    assert claim(p, "middle", cost={A: 110, B: 45}, expected=None) == {"model": B}
    mid = claim(p, "middle", cost={A: 110, B: 45}, expected=B)
    assert mid["registration_id"] == low[0] and mid["slot"] == 1
    cheap = claim(p, "bottom", cost=18, expected=A)
    assert cheap["registration_id"] == medium[0]
    high = claim(p, "top", cost=100)
    assert high["registration_id"] == large[0]
    assert claim(p, "middle", cost={A: 110, B: 45}) is None


def test_fallback_protects_shared_and_temporarily_reserved_capacity(ordered):
    p = ordered
    high = register(p, 1, 1, 110, proof("wallet", 110))
    register(p, 2, 1, 45, proof("wallet", 110, key_room=45))
    separate = register(p, 3, 1, 400, proof("other-wallet", 20))
    select(p, "high", 0, 0, 90)
    select(p, "high", 1, 0, 90)
    select(p, "low", 0, 1, 18)
    select(p, "low", 2, 1, 18)
    assert claim(p, "high", expected=None, cost=90) == {"model": A}
    tk = "sha256:" + digest("high")
    j = claim(p, "high", expected=A, cost=90, token=tk)
    assert j["registration_id"] == high[0]
    # The high key now has only 20 of free signed allowance. Releasing its
    # active reservation can restore its ability to fund the other 90 draw.
    taken = claim(p, "low", cost=18, expected=A)
    assert taken["registration_id"] == separate[0]
    assert claim(p, "low", cost=18, expected=A) is None


def test_no_overissue_under_race_and_no_rank_downgrade_without_proof(ordered):
    p = ordered
    register(p, 1, 1, 48)  # unknown provider balance
    limited = register(p, 2, 0, 49, proof("bounded", 49))
    select(p, "main", 0, 0, 100)
    assert claim(p, "main", cost=100, expected=None) == {"model": A}
    for i in range(8):
        select(p, "extra", i, 1, 45)
    with ThreadPoolExecutor(max_workers=5) as workers:
        out = list(workers.map(lambda _: claim(p, "extra", cost=45), range(8)))
    won = [x for x in out if x]
    assert len(won) == 1 and won[0]["registration_id"] == limited[0]
    # A new large normal grant must not be spent by lower-priority previews.
    big = register(p, 3, 1, 2000, proof("arrived", 2000))
    assert claim(p, "extra", cost=45) is None
    assert claim(p, "main", cost=100)["registration_id"] == big[0]


def test_finishing_high_price_tier_releases_correct_remaining_floor(ordered):
    p = ordered
    grant = register(p, 3, 1, 75, proof("partial", 90))
    big = register(p, 4, 1, 1000, proof("separate", 1000))
    select(p, "first", 0, 0, 100)
    select(p, "first", 1, 0, 50)
    select(p, "next", 0, 1, 60)
    # 75 could still pay the pending 50 draw. Neither it nor the large new
    # grant may service the 60 fallback before the lower top draw is terminal.
    assert claim(p, "next", expected=None, cost=60) is None
    assert "pool-" + digest("next") not in p.rpc("selected_packs")
    token = "sha256:" + digest("finish")
    job = claim(p, "first", expected=B, cost={A: 100, B: 50}, token=token)
    assert job["slot"] == 1
    assert claim(p, "next", expected=None, cost=60) is None
    p.rpc("finish", job["job_id"], token, "failed", Json({}), None, 201)
    assert "pool-" + digest("next") in p.rpc("selected_packs")
    assert claim(p, "next", expected=A, cost=60)["registration_id"] == grant[0]
    assert (
        claim(p, "first", expected=A, cost={A: 100, B: 50})["registration_id"] == big[0]
    )


def test_understated_or_unconfirmed_candidate_is_not_an_affordability_bound(ordered):
    p = ordered
    register(p, 1, 1, 200, proof("test", 200))
    select(p, "priority", 0, 0, 100)
    assert claim(p, "priority", expected=None, cost=100) == {"model": A}
    select(p, "fallback", 0, 1, 45)
    # A corrupted hint must not make a 200 grant look too small for a real 100 slot.
    p.sql(
        "update public.collection_selected_slots set draw_cap=400 where batch_id=%s",
        ("pool-" + digest("priority"),),
        owner=True,
    )
    assert claim(p, "fallback", expected=A, cost=45) is None
    assert claim(p, "priority", expected=A, cost=100) is None


def test_shared_wallet_can_use_true_surplus_and_preserve_the_higher_grant(ordered):
    p = ordered
    lower = register(p, 1, 1, 45, proof("ample", 600, key_room=45))
    upper = register(p, 2, 1, 160, proof("ample", 600))
    select(p, "source", 0, 0, 100)
    assert claim(p, "source", cost=100, expected=None) == {"model": A}
    select(p, "extra", 0, 1, 45)
    assert claim(p, "extra", cost=45)["registration_id"] == lower[0]
    assert claim(p, "source", cost=100)["registration_id"] == upper[0]


def test_unregistered_higher_pack_cannot_release_an_affordable_grant(ordered):
    p = ordered
    expensive = register(p, 1, 1, 200, proof("normal", 200))
    small = register(p, 2, 1, 45, proof("smaller", 45))
    select(p, "higher", 0, 0, 400)
    select(p, "lower", 0, 1, 45)
    assert claim(p, "lower", cost=45, expected=A) is None
    # A no-spend preview records the immutable manifest even when the hint is incorrect.
    assert claim(p, "higher", cost=100, expected=None) is None
    assert claim(p, "lower", cost=45, expected=A) is None
    p.sql(
        "update public.collection_selected_slots set draw_cap=100 where batch_id=%s",
        ("pool-" + digest("higher"),),
        owner=True,
    )
    assert claim(p, "lower", cost=45, expected=A)["registration_id"] == small[0]
    assert claim(p, "higher", cost=100, expected=A)["registration_id"] == expensive[0]
