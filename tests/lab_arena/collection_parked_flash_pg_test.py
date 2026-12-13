"""Prospective route parking cannot erase a frozen draw, an existing lease, or another route's protection."""
from uuid import uuid4

import pytest
from psycopg2.extras import Json

from lab_arena.collection_intake import STANDING_ROUTES, STANDING_SUCCESSOR_TAGS
from tests.lab_arena.collection_ordered_fallback_pg_test import install, ordered, select
from tests.lab_arena.collection_provider_credit_pg_test import funded, proof, register
from tests.lab_arena.collection_v3_governor_pg_test import A, B, ROUTES, claim, db, digest, gov, pool

FLASH = "deepseek/deepseek-v4.1-flash-1017"
FLEX = STANDING_ROUTES[FLASH].tag
assert FLEX == "particle-ai/us/flex"
SUCCESSOR = STANDING_SUCCESSOR_TAGS[FLASH]
assert SUCCESSOR == "cohere/fp8"


def prepare(p):
    for version in (790, 804, 809):
        install(p, version)
    register(p, 1, 1, 100_000, proof("normal", 100_000))


def draw(p, batch, models, **kwargs):
    routes = {model: FLEX if model == FLASH else ROUTES[model] for model in models}
    return claim(p, batch, models=models, routes=routes, cost=100, **kwargs)


def unpark(p):
    p.sql("update collection_worker_limit set park_flash_flex=false where singleton", owner=True)


@pytest.mark.parametrize("prior_cap", [100, None])
def test_parked_high_slot_releases_a_lower_healthy_sibling_without_new_flash_purchase(ordered, prior_cap):
    p = ordered
    prepare(p)
    select(p, "mixed", 0, 0, prior_cap)
    select(p, "mixed", 1, 1, 100)
    both = (FLASH, B)
    assert draw(p, "mixed", both, expected=None) == {"model": FLASH}
    install(p, 810)
    assert draw(p, "mixed", both, expected=None) == {"model": B}
    assert draw(p, "mixed", both, expected=FLASH) is None
    assert p.rpc("routable_packs", Json({FLASH: FLEX})) == ["pool-" + digest("mixed")]
    assert draw(p, "mixed", both, expected=B)["slot"] == 1
    assert p.rpc("selected_packs") == []
    assert p.rpc("routable_packs", Json({})) == []
    assert draw(p, "mixed", both) is None
    assert p.sql("select count(*) from collection_selected_slots", owner=True) == 2
    unpark(p)
    # Reapplication must respect an explicit operational recovery.
    install(p, 810)
    assert draw(p, "mixed", both, expected=FLASH)["slot"] == 0


def test_existing_flash_lease_replays_and_running_draw_remains_protected(ordered):
    p = ordered
    prepare(p)
    select(p, "flash", 0, 0, 100)
    select(p, "later", 0, 1, 100)
    job, token = str(uuid4()), "sha256:" + digest("existing")
    old = draw(p, "flash", (FLASH,), job=job, token=token)
    assert old["slot"] == 0
    install(p, 810)
    assert draw(p, "flash", (FLASH,), job=job, token=token) == old
    assert draw(p, "later", (B,)) is None
    p.rpc("finish", job, token, "failed", Json({}), None, 201)
    assert draw(p, "later", (B,))["slot"] == 0


def test_ephemeral_flash_hold_protects_its_route_and_other_funding_floors(ordered):
    p = ordered
    prepare(p)
    install(p, 810)
    unpark(p)
    select(p, "top", 0, 0, 100)
    select(p, "lower", 0, 1, 100)
    p.rpc("route_backoff", FLASH, FLEX, 120)
    # An unregistered higher batch cannot be assumed to contain only Flash.
    assert draw(p, "lower", (B,)) is None
    assert draw(p, "top", (FLASH,), expected=None) is None
    assert draw(p, "lower", (B,), expected=None) == {"model": B}
    # Another eligible top-priority draw must still protect its funding.
    select(p, "other-top", 0, 0, 100)
    assert draw(p, "other-top", (A,), expected=None) == {"model": A}
    assert draw(p, "lower", (B,)) is None
    assert p.sql("select unavailable_until>now() from collection_route_backoff where model=%s and route=%s",
                 (FLASH, FLEX), owner=True)


def test_unrestricted_selection_denies_flash_and_keeps_controls_owner_only(ordered):
    p = ordered
    prepare(p)
    install(p, 810)
    assert p.rpc("selected_packs") is None
    assert p.rpc("routable_packs", Json({})) is None
    assert draw(p, "new-flash", (FLASH,), expected=None) is None
    assert draw(p, "new-flash", (FLASH,)) is None
    assert p.sql("select count(*) from collection_jobs where batch_id=%s", ("pool-" + digest("new-flash"),), owner=True) == 0
    for role in ("anon", "authenticated", "service_role", "lab_arena_service"):
        assert p.sql(
            "select has_column_privilege(%s,'public.collection_worker_limit','park_flash_flex','UPDATE') "
            "or has_function_privilege(%s,'public.collection_unavailable_flash_v1()','EXECUTE')",
            (role, role), owner=True,
        ) is False
    unpark(p)
    # Changing the route string cannot turn a frozen standing Flash draw into
    # a purchase from a different supplier, even after the real route recovers.
    assert claim(p, "new-flash", models=(FLASH,), routes={FLASH: "particle-ai/us"}) is None
    assert draw(p, "new-flash", (FLASH,))["slot"] == 0


def test_current_schema_keeps_route_recovery_lanes_and_licensed_grants_intact(pool):
    from tests.lab_arena.collection_live_gtm_research_pg_test import _claim_research, _research_enrollment
    from tests.lab_arena.collection_pool_reward_rate_pg_test import migrate
    from tests.lab_arena.collection_v3_governor_pg_test import capacity, install_governor

    p = pool
    migrate(p)
    install_governor(p)
    for n in (774, 776, 777, 778, 779, 780, 782, 783, 786, 787, 788, 789, 790, 791, 792,
              793, 794, 795, 797, 798, 803, 804, 805, 806, 807, 808, 809):
        install(p, n)
    p.activate()
    assert capacity(p)
    sales = register(p, 1, 1, 10_000, proof("sales", 10_000))
    research = _research_enrollment(p, 3, 1, 20_000)
    assert p.rpc("register", *research)["status"] == "enrolled"
    p.rpc("route_backoff", FLASH, FLEX, 120)
    parked_at = p.sql("select unavailable_until from collection_route_backoff where model=%s", (FLASH,), owner=True)
    install(p, 810)
    assert p.sql("select unavailable_until from collection_route_backoff where model=%s", (FLASH,), owner=True) == parked_at
    assert p.rpc("worker_lanes") == 4
    assert draw(p, "working", (FLASH,B))["registration_id"] == sales[0]
    assert _claim_research(p, "wrong-license", licensed_registration=sales[0]) is None
    assert _claim_research(p, "proper-license", licensed_registration=research[0])["registration_id"] == research[0]


def test_successor_route_claims_new_flash_draws_and_registered_particle_draws_stay_claimable(ordered):
    p = ordered
    prepare(p)
    install(p, 810)
    unpark(p)
    assert claim(p, "new-cohere", models=(FLASH,), routes={FLASH: SUCCESSOR}) is None
    install(p, 947)
    install(p, 947)  # Reapplication is a no-op.
    assert draw(p, "registered-particle", (FLASH,))["slot"] == 0
    assert claim(p, "new-cohere", models=(FLASH,), routes={FLASH: SUCCESSOR})["slot"] == 0
    # Any other route string still cannot buy a standing Flash draw.
    assert claim(p, "other-route", models=(FLASH,), routes={FLASH: "particle-ai/us"}) is None
    assert claim(p, "other-route", models=(FLASH,), routes={FLASH: "cohere/fp8/fast"}) is None


@pytest.mark.parametrize("held", [FLEX, SUCCESSOR])
def test_park_flag_and_a_cooldown_on_either_route_still_park_every_flash_draw(ordered, held):
    p = ordered
    prepare(p)
    install(p, 810)
    install(p, 947)
    assert claim(p, "parked", models=(FLASH,), routes={FLASH: SUCCESSOR}) is None
    unpark(p)
    p.rpc("route_backoff", FLASH, held, 120)
    assert claim(p, "held-cohere", models=(FLASH,), routes={FLASH: SUCCESSOR}) is None
    assert draw(p, "held-particle", (FLASH,)) is None
    assert p.sql("select count(*) from collection_jobs where model=%s", (FLASH,), owner=True) == 0
