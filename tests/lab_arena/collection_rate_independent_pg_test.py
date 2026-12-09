"""Funded keys stay eligible across reward-rate changes; the reserve takes over and hands back."""

from contextlib import closing

import pytest

from lab_arena.collection_pool import POOL_TERMS_BY_RATE, POOL_TERMS_PUBLISHED_RATE_HASH
from lab_arena.collection_pool import pool_target_microusd
from tests.lab_arena.collection_ordered_fallback_pg_test import install, select
from tests.lab_arena.collection_v3_governor_pg_test import claim
from tests.lab_arena.collection_rate_migration_pg_test import draw, enroll, grants, history, read, stack
from tests.lab_arena.ranked_evaluation_vault_postgres_test import (  # noqa: F401 (pytest fixtures)
    current, db, digest, pool, ranked_pool,
)

OLD = POOL_TERMS_BY_RATE[15000][1]
FIXED = POOL_TERMS_BY_RATE[13000][1]
VARIABLE = POOL_TERMS_PUBLISHED_RATE_HASH


def production_shape(p):
    """Install the other functions 882 patches, as production has them."""
    for version in (838, 841, 852):
        install(p, version)
    # The same out-of-migration operator bootstrap as the auto-refill test.
    with closing(p.driver.connect(**p.dsn)) as conn, conn, conn.cursor() as c:
        c.execute("CREATE ROLE arena_queue_priority NOLOGIN NOSUPERUSER NOCREATEDB NOCREATEROLE INHERIT")
        c.execute("CREATE SCHEMA IF NOT EXISTS arena_ops AUTHORIZATION lab_arena_owner")
    install(p, 844)
    p.sql(
        "CREATE TABLE arena_ops.collection_queue_scope_registry ("
        " scope_sha256 text PRIMARY KEY REFERENCES arena_ops.approved_scopes(scope_sha256),"
        " queue_scope_receipt text NOT NULL, scope_members jsonb NOT NULL,"
        " registered_at timestamptz NOT NULL DEFAULT clock_timestamp())",
        owner=True,
    )
    for version in (875, 878):
        install(p, version)


def publish(p, rate):
    """The one place the multiplier is set, changed as a migration would."""
    with closing(p.driver.connect(**p.dsn)) as conn, conn, conn.cursor() as c:
        c.execute(
            "CREATE OR REPLACE FUNCTION public.collection_pool_reward_rate_bps_v1() RETURNS integer"
            " LANGUAGE sql STABLE SET search_path=pg_catalog AS $$ SELECT %s $$" % int(rate)
        )


def done(p, job):
    """Close a draw so the fixture's four worker lanes stay open; returns the job."""
    if job is not None:
        p.sql("update collection_jobs set status='failed',finished_at=now() where job_id=%s", (job["job_id"],), owner=True)
    return job


def rate_of(p, job_id):
    return p.sql("select reward_rate_bps from collection_jobs where job_id=%s", (job_id,), owner=True)


def revoke(p, rid):
    p.sql("update collection_registrations set revoked_at=now() where registration_id=%s", (rid,), owner=True)


def test_rate_changes_keep_every_funded_grant_eligible_at_its_agreed_rate(ranked_pool):
    p = ranked_pool
    stack(p)
    production_shape(p)
    install(p, 880)
    install(p, 882)
    install(p, 882)  # a second run changes nothing
    proof = "select public.collection_hint_lower_ranks_closed_v1()"
    before = p.sql(proof, owner=True)
    install(p, 885)
    install(p, 885)
    assert p.sql(proof, owner=True) == before
    install(p, 890)
    install(p, 890)
    assert p.sql(proof, owner=True) == before
    (old,) = grants(p, OLD)
    (fixed,) = grants(p, FIXED)
    before = history(p)

    # The 1.30x wallet is empty: the 1.50x grant funds work again, at its signed 1.50x.
    read(p, fixed["key"], 0)
    legacy = done(p, draw(p, "rate-free", 0))
    assert legacy["registration_id"] == old["rid"] and rate_of(p, legacy["job_id"]) == 15000

    # A grant on the published-rate terms earns whatever is published when a run is authorized.
    variable = enroll(p, 3, 20_000_000, "variable-miner", terms_sha256=VARIABLE)
    first = done(p, draw(p, "rate-free", 1))
    assert first["registration_id"] == variable[0] and rate_of(p, first["job_id"]) == 13000
    token = "sha256:" + digest("rate-free-settlement")
    for slot, rate in ((2, 12000), (3, 14000)):  # a cut, then a raise, with no re-enrollment
        publish(p, rate)
        select(p, "rate-free", slot, 0, 100)
        job = claim(p, "rate-free", epoch=205, token=token)
        assert job["registration_id"] == variable[0] and rate_of(p, job["job_id"]) == rate
        # The bill and payout use the run's own rate.
        assert p.reserve(job, token, "gen", 77) == "reserved"
        p.record(job, token, "gen", 77, "gen-" + job["job_id"])
        p.finish(job, token, passed=False, epoch=205)
        price = (77 * rate + 9999) // 10000
        assert pool_target_microusd({"reward_rate_bps": rate}, 77) == price
        assert p.sql("select price_microusd from collection_jobs where job_id=%s", (job["job_id"],), owner=True) == price
        assert p.sql("select jsonb_agg(to_jsonb(x)) from collection_jobs j, collection_job_payees_v1(j) x where j.job_id=%s",
                     (job["job_id"],), owner=True) == [{"miner_hotkey": variable[1], "price_microusd": price}]
    assert rate_of(p, first["job_id"]) == 13000  # authorized runs keep their rate
    assert p.sql("select collection_standing_max_rate_bps_v1()", owner=True) == 15000
    # A malformed published rate funds nothing on the published-rate text, and no job records it.
    publish(p, 13050)
    assert p.sql("select collection_standing_grant_rate_bps_v1(%s)", (VARIABLE,), owner=True) is None
    with pytest.raises(Exception, match="standing-funded assignment is immutable"):
        p.sql("update collection_jobs set reward_rate_bps=14000 where job_id=%s", (first["job_id"],), owner=True)
    check = p.sql("select pg_get_constraintdef(oid) from pg_constraint where conname='collection_standing_job_rate'", owner=True)
    assert "(reward_rate_bps >= 10000) AND (reward_rate_bps <= 20000)" in check and " % 100) = 0)" in check
    publish(p, 14000)

    # Fixed-rate grants never follow the published rate.
    read(p, variable[6].adapted["key_id"], 0)
    read(p, fixed["key"], 20_000_000)
    job = done(p, draw(p, "rate-free", 4))
    assert job["registration_id"] == fixed["rid"] and rate_of(p, job["job_id"]) == 13000

    # Revocation still ends a grant's funding, whatever its terms.
    for rid in (fixed["rid"], old["rid"], variable[0]):
        revoke(p, rid)
    assert done(p, draw(p, "rate-free", 5)) is None
    assert [row for row in history(p) if row["job"] in {r["job"] for r in before}] == before


def test_reserve_takes_over_from_empty_shared_wallet_and_hands_back(ranked_pool):
    p = ranked_pool
    stack(p)
    production_shape(p)
    install(p, 880)
    install(p, 882)
    (old,) = grants(p, OLD)
    revoke(p, old["rid"])
    (normal,) = grants(p, FIXED)
    sibling = enroll(p, 3, 20_000_000, "ranked-original")
    reserve = enroll(p, 4, 20_000_000, "our-reserve", priority=0, terms_sha256=VARIABLE)
    read(p, sibling[6].adapted["key_id"], 20_000_000, minutes_ago=20)

    payers = []
    read(p, normal["key"], 20_000_000)
    payers.append(done(p, draw(p, "reserve", 0)))  # normal funding first; the reserve does not compete
    read(p, normal["key"], 0)
    payers.append(done(p, draw(p, "reserve", 1)))  # the shared wallet is empty: the reserve takes over
    payers.append(done(p, draw(p, "reserve", 2)))
    read(p, normal["key"], 20_000_000)
    payers.append(done(p, draw(p, "reserve", 3)))  # funded again: back to the normal miner
    assert [job["registration_id"] for job in payers] == [normal["rid"], reserve[0], reserve[0], normal["rid"]]
    assert all(rate_of(p, job["job_id"]) == 13000 for job in payers)
    assert len({job["job_id"] for job in payers}) == len({job["slot"] for job in payers}) == 4

    # Neither normal nor reserve funding left: work pauses instead of failing on empty keys.
    read(p, normal["key"], 0)
    read(p, reserve[6].adapted["key_id"], 0)
    assert done(p, draw(p, "reserve", 4)) is None


def test_stale_credit_and_fresh_spare_phase_floors_after_890(ranked_pool):
    p = ranked_pool
    stack(p)
    production_shape(p)
    install(p, 880)
    install(p, 882)
    install(p, 885)
    prior_prosrc = p.sql(
        "select prosrc from pg_proc where oid='public.collection_phase_grant_map_v1(text)'::regprocedure",
        owner=True,
    ).replace("p_batch", "%(batch)s::text")
    install(p, 890)
    install(p, 890)

    def check_equivalent(*batches):
        for batch in (None, *batches):
            expected = p.sql(prior_prosrc, {"batch": batch}, owner=True)
            actual = p.sql("select public.collection_phase_grant_map_v1(%s)", (batch,), owner=True)
            assert actual == expected

    (old,) = grants(p, OLD)
    (normal,) = grants(p, FIXED)
    spare = enroll(p, 3, 40, "small-spare-miner")
    select(p, "rank1-pack", 0, 1, 30)
    select(p, "rank2-pack", 0, 2, 20)
    b0, b1, b2 = ("pool-" + digest(n) for n in ("rank0-pack", "rank1-pack", "rank2-pack"))
    check_equivalent(b0, b1, b2)

    # Unregistered rank-0 pack closes all lower ranks without wallet evaluation.
    select(p, "rank0-pack", 0, 0, 100)
    check_equivalent(b0, b1, b2)

    # Register rank-0 pack via preview claim, then compare under fresh vs stale credit.
    read(p, old["key"], 20_000_000)
    read(p, normal["key"], 20_000_000)
    read(p, spare[6].adapted["key_id"], 40)
    assert claim(p, "rank0-pack", cost=100, epoch=205, expected=None) == {"model": "deepseek/deepseek-v4-pro-0813"}
    check_equivalent(b0, b1, b2)
    assert p.sql("select public.collection_phase_grant_map_v1(NULL)", owner=True)["1"]["maximum"] == 40

    # Expire all provider credit observations (> 15m): cold-start fast path matches exact map.
    p.sql("update collection_provider_credit set observed_at=now()-interval '20 minutes'", owner=True)
    assert p.sql("select public.collection_hint_lower_ranks_closed_v1()", owner=True) is False
    check_equivalent(b0, b1, b2)
    assert p.sql("select public.collection_phase_grant_map_v1(NULL)", owner=True) == {
        "1": {"keys": {}, "normal": 0, "maximum": 0},
        "2": {"keys": {}, "normal": 0, "maximum": 0},
    }
