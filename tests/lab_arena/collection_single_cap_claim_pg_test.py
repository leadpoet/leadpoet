"""A paid one-model pack needs only the exact final payer to prove its uniform budget."""

from types import SimpleNamespace

import pytest

from tests.lab_arena.collection_ordered_fallback_pg_test import install, select
from tests.lab_arena.collection_provider_credit_pg_test import proof, register
from tests.lab_arena.collection_pool_reward_rate_pg_test import migrate
from tests.lab_arena.collection_v3_governor_pg_test import (
    A,
    B,
    ROUTES,
    capacity,
    claim,
    db,
    digest,
    install_governor,
    pool,
)
from tests.lab_arena.collection_unpriced_route_pg_test import evidence

INKLING = "thinkingmachines/inkling-2-mini"
INKLING_ROUTE = "primeintellect/fp4"


@pytest.fixture
def current(pool):
    p = pool
    migrate(p)
    install_governor(p)
    for n in (
        774,
        776,
        777,
        778,
        779,
        780,
        782,
        783,
        786,
        787,
        788,
        789,
        790,
        791,
        792,
        793,
        794,
        795,
        797,
        798,
        803,
        804,
        805,
        806,
        807,
        808,
        809,
        810,
    ):
        install(p, n)
    p.activate()
    assert capacity(p)
    return p


def acquire(p, name="student", models=(INKLING,) * 8, **kwargs):
    routes = {m: INKLING_ROUTE if m == INKLING else ROUTES[m] for m in models}
    return claim(p, name, models=models, routes=routes, **kwargs)


def first_paid(p, name="student", models=(INKLING,) * 8):
    token = "sha256:" + digest(name + "-token")
    job = acquire(p, name, models, token=token)
    assert job and p.reserve(job, token, "generate-1", 40) == "reserved"
    p.record(job, token, "generate-1", 20, "gen-" + name)
    p.finish(job, token, passed=False)
    assert p.sql(
        "select status='accepted' and price_microusd>0 and artifact_sha256 is not null from collection_jobs where job_id=%s",
        (job["job_id"],),
        owner=True,
    )
    return job


def measured(p, name="student", models=(INKLING,) * 8, **kwargs):
    with p.driver.connect(**p.dsn) as conn, conn.cursor() as c:
        c.execute("set local track_functions='all'")
        c.execute("set local role lab_arena_service")

        def rpc(fn, *args):
            assert fn == "governed_claim"
            c.execute(
                "select collection_governed_claim_v1("
                + ",".join(["%s"] * len(args))
                + ")",
                args,
            )
            return c.fetchone()[0]

        result = acquire(
            SimpleNamespace(harness=p.harness, rpc=rpc), name, models, **kwargs
        )
        c.execute(
            "select pg_stat_get_xact_function_calls('public.collection_funding_limits_v1(integer)'::regprocedure)"
        )
        return result, c.fetchone()[0] or 0


def test_only_previously_paid_single_model_claims_skip_the_maximum(current):
    p = current
    normal = register(p, 1, 1, 100_000, proof("funded", 100_000))
    reserve = register(p, 2, 0, 150_000, proof("backup", 150_000))
    first_paid(p)
    assert measured(p, expected=None) == ({"model": INKLING}, 1)
    install(p, 811)
    install(p, 811)
    assert measured(p, expected=None) == ({"model": INKLING}, 0)
    paid, n = measured(p, expected=INKLING)
    assert paid["registration_id"] == normal[0] and paid["slot"] == 1 and n == 0
    assert measured(p, "new", expected=None) == ({"model": INKLING}, 1)
    multi = (INKLING, B) * 4
    first_paid(p, "mixed", multi)
    preview, n = measured(p, "mixed", multi, expected=None)
    assert preview and n == 1
    p.rpc("revoke", normal[0], normal[1], "live")
    paid, n = measured(p, expected=INKLING)
    assert paid["registration_id"] == reserve[0] and n == 0
    p.rpc("revoke", reserve[0], reserve[1], "live")
    assert measured(p, expected=None) == (None, 0)
    assert measured(p, expected=INKLING) == (None, 0)


def test_homogeneous_claim_respects_rank_epoch_route_and_partial_grant(current):
    p = current
    initial = register(p, 1, 1, 100_000, proof("wallet", 100_000))
    first_paid(p)
    install(p, 811)
    select(p, "student", 1, 1, 100)
    select(p, "protected", 0, 0, 125)
    assert acquire(p, expected=None) is None
    assert claim(p, "protected", models=(B,), cost=125, expected=None) == {"model": B}
    assert acquire(p, expected=None) is None
    p.sql(
        "delete from collection_selected_slots where batch_id=%s",
        ("pool-" + digest("protected"),),
        owner=True,
    )
    assert acquire(p, expected=None) == {"model": INKLING}
    assert capacity(p, 202, amount=130)
    assert acquire(p, epoch=202, expected=None) is None
    assert capacity(p, 203, amount=100_000)
    p.rpc("route_backoff", INKLING, INKLING_ROUTE, 120)
    assert acquire(p, epoch=203, expected=None) is None
    p.sql(
        "update collection_route_backoff set unavailable_until=now()-interval '1 hour'",
        owner=True,
    )
    assert p.rpc("revoke", initial[0], initial[1], "live")["status"] == "revoked"
    register(p, 3, 1, 99, proof("insufficient", 5000))
    assert acquire(p, epoch=203, expected=None) is None


def test_unpriced_route_still_needs_an_independently_fundable_account(current):
    p = current
    register(p, 1, 1, 100_000, proof("account", 100_000))
    models = (A,) * 8
    first_paid(p, "expert", models)
    install(p, 811)
    for i in range(3):
        evidence(p, A, ROUTES[A], "bad-" + str(i), "gen-missing-" + str(i))
    assert measured(p, "expert", models, expected=None)[0] is None
    fresh = register(p, 2, 1, 100_000, proof("other", 100_000))
    job, _ = measured(p, "expert", models, expected=A)
    assert job["registration_id"] == fresh[0]


def test_no_catalog_or_spend_on_revoked_grant_or_unaffordable_parallel_draws(current):
    from concurrent.futures import ThreadPoolExecutor
    from lab_arena.collection_prices import claim_at_current_price
    from tests.lab_arena.collection_live_gtm_research_pg_test import (
        _research_enrollment,
    )

    p = current
    donor = register(p, 1, 1, 220, proof("limited", 220))
    first_paid(p)
    install(p, 811)
    with ThreadPoolExecutor(8) as workers:
        issued = list(workers.map(lambda _: acquire(p, expected=INKLING), range(8)))
    jobs = [j for j in issued if j]
    assert len(jobs) == 2 and {j["slot"] for j in jobs} == {1, 2}
    assert all(j["registration_id"] == donor[0] for j in jobs)
    licensed = _research_enrollment(p, 3, 1, 100_000)
    assert p.rpc("register", *licensed)["status"] == "enrolled"
    assert claim_at_current_price(
        lambda *, expected_model: acquire(p, expected=expected_model),
        lambda _: pytest.fail(
            "private validation or catalog lookup on an unaffordable slot"
        ),
    ) == (None, None)


def test_legacy_cross_provider_decline_still_uses_the_full_funding_maximum(current):
    p = current
    donor = register(p, 1, 1, 100000, proof("normal", 100000))
    prior = first_paid(p)
    # Historic/imported record outside the modern reservation writer's provider/key mapping.
    with p.driver.connect(**p.dsn) as conn, conn.cursor() as c:
        c.execute("set local role lab_arena_owner")
        c.execute(
            """insert into collection_calls(job_id,request_id,provider,key_id,request_hash,reserved_microusd)
          values (%s,'legacy-decline','deepline',%s,%s,1)""",
            (prior["job_id"], prior["openrouter_key_id"], digest("old")),
        )
        c.execute(
            """insert into collection_call_receipts(job_id,request_id,response_hash,cost_microusd,http_status)
          values (%s,'legacy-decline',%s,0,401)""",
            (prior["job_id"], digest("reply")),
        )
    assert measured(p, expected=None) == (None, 1)
    install(p, 811)
    assert measured(p, expected=None) == (None, 1)
    register(p, 2, 0, 9000, proof("available", 9000))
    # As in the original selector, another qualifying grant clears the per-pack
    # maximum and the normal final payer still wins its independent selection.
    job, n = measured(p, expected=INKLING)
    assert job["registration_id"] == donor[0] and n == 1


def test_future_preliminary_rule_returns_to_original_path(current):
    p = current
    register(p, 1, 1, 100_000, proof("funded", 100_000))
    first_paid(p)
    install(p, 811)
    assert measured(p, expected=None) == ({"model": INKLING}, 0)
    # A future stricter grant rule must control even previously paid packs.
    with p.driver.connect(**p.dsn) as conn, conn.cursor() as c:
        c.execute("set role rate_test_migrator")
        c.execute("grant create on schema public to lab_arena_owner")
        c.execute(
            """create or replace function public.collection_funding_limits_v1(p_priority integer default null)
        returns table(all_grants bigint, normal_grants bigint)
        language sql stable security definer set search_path=pg_catalog as 'select 0::bigint,0::bigint'"""
        )
        c.execute("revoke create on schema public from lab_arena_owner")
    assert measured(p, expected=None) == (None, 1)
    assert measured(p, expected=INKLING) == (None, 1)
