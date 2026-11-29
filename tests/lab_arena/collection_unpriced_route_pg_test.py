"""Only repeated terminal original-bill gaps defer an account, model and route."""

from concurrent.futures import ThreadPoolExecutor
import pytest
from psycopg2.extras import Json
from tests.lab_arena.collection_provider_credit_pg_test import funded, register, proof
from tests.lab_arena.collection_ordered_fallback_pg_test import install, select
from tests.lab_arena.collection_v3_governor_pg_test import (
    gov,
    pool,
    db,
    claim,
    A,
    B,
    ROUTES,
    digest,
)


@pytest.fixture
def scoped(funded):
    for n in (777, 778, 783, 786, 787, 788, 789, 790, 791, 792):
        install(funded, n)
    p = funded
    old, hot = p.sql(
        "select array[registration_id::text,miner_hotkey] from collection_registrations where miner_hotkey=%s",
        ("5" + "A" * 47,),
        owner=True,
    )
    p.rpc("revoke", old, hot, "live")
    first = register(p, 1, 1, 100_000, proof("common", 1_000_000))
    return p, first


def evidence(
    p,
    model,
    route,
    label,
    original,
    cost=None,
    http=200,
    wait=60,
    terminal=True,
    request="generate-1",
):
    token = "sha256:" + digest(label)
    j = claim(
        p, label, expected=model, models=[model], routes={model: route}, token=token
    )
    assert j and p.reserve(j, token, request, 80) == "reserved"
    p.record(j, token, request, cost, original, status=http)
    if terminal:
        p.rpc("finish", j["job_id"], token, "failed", Json({}), None, 201)
        if wait is not None:
            # Fixture clock only; these immutable tenures are never edited in production.
            with p.driver.connect(**p.dsn) as conn, conn.cursor() as c:
                c.execute("set local session_replication_role=replica")
                c.execute(
                    "update public.collection_jobs set finished_at=clock_timestamp()-%s*interval '1 second' where job_id=%s",
                    (wait, j["job_id"]),
                )
    return j, token


def test_bad_payer_model_and_route_are_isolated_and_exact_settlement_reopens(scoped):
    p, first = scoped
    cases = [
        evidence(p, A, ROUTES[A], "err-" + str(i), "gen-" + str(i)) for i in range(3)
    ]
    sibling = register(p, 2, 1, 200_000, proof("common", 200_000))
    assert claim(p, "before", expected=None, models=[A], routes={A: ROUTES[A]}) == {
        "model": A
    }
    install(p, 793)
    assert claim(p, "scoped", expected=None, models=[A], routes={A: ROUTES[A]}) is None
    assert claim(p, "scoped", expected=A, models=[A], routes={A: ROUTES[A]}) is None
    with ThreadPoolExecutor(max_workers=6) as runners:
        attempted = list(
            runners.map(
                lambda _: claim(
                    p, "scoped", expected=A, models=[A], routes={A: ROUTES[A]}
                ),
                range(8),
            )
        )
    assert attempted == [None] * 8
    assert p.rpc("batch_jobs", "pool-" + digest("scoped")) == []
    # The same credentials remain usable for sibling models on this route and
    # the same model on another explicitly supplied route.
    assert (
        claim(p, "model", expected=B, models=[B], routes={B: ROUTES[A]})[
            "registration_id"
        ]
        == sibling[0]
    )
    assert (
        claim(p, "route", expected=A, models=[A], routes={A: "deepinfra/fp8"})[
            "registration_id"
        ]
        == sibling[0]
    )
    assert claim(
        p, "mixed", expected=None, models=[A, B], routes={A: ROUTES[A], B: ROUTES[A]}
    ) == {"model": B}
    independent = register(p, 3, 0, 300_000, proof("separate", 300_000))
    assert (
        claim(p, "healthy", expected=A, models=[A], routes={A: ROUTES[A]})[
            "registration_id"
        ]
        == independent[0]
    )
    # Releasing a verified zero is sufficient to drop the distinct failure
    # count below three. The original reward and execution outcomes stay final.
    j, tk = cases[0]
    out = p.rpc(
        "settle_generation",
        j["job_id"],
        "generate-1",
        "gen-0",
        digest("generate-1response"),
        digest("real-zero"),
        0,
    )
    assert out == {"status": "settled", "cost_microusd": 0}
    assert claim(p, "restored", expected=A, models=[A], routes={A: ROUTES[A]})[
        "registration_id"
    ] in (first[0], sibling[0])
    assert (
        p.sql(
            "select price_microusd from collection_jobs where job_id=%s",
            (j["job_id"],),
            owner=True,
        )
        == 0
    )


def test_pending_priced_wrong_status_and_old_evidence_cannot_trigger_paid_hold(scoped):
    p, first = scoped
    rows = [
        ("old", None, 200, 301, True),
        ("new", None, 200, 2, True),
        ("positive", 10, 200, 60, True),
        ("zero", 0, 200, 60, True),
        ("other-http", None, 502, 60, True),
        ("in-flight", None, 200, 60, False),
        ("no-id", None, 200, 60, True),
    ]
    for label, cost, http, w, t in rows:
        evidence(
            p,
            A,
            ROUTES[A],
            label,
            None if label == "no-id" else "gen-" + label,
            cost=cost,
            http=http,
            wait=w,
            terminal=t,
        )
    install(p, 793)
    assert (
        claim(p, "control", expected=A, models=[A], routes={A: ROUTES[A]})[
            "registration_id"
        ]
        == first[0]
    )
    assert not p.sql(
        "select has_function_privilege('lab_arena_service','public.collection_unpriced_route_funds_v1(jsonb)','execute')",
        owner=True,
    )


def test_ranked_spare_intersection_and_cooldown_expiry(scoped):
    p, first = scoped
    cases = [
        evidence(p, A, ROUTES[A], "source-" + str(i), "gen-original-" + str(i))
        for i in range(3)
    ]
    install(p, 793)
    select(p, "priority", 0, 0, 200)
    select(p, "later", 0, 1, 40)
    select(p, "later", 1, 1, 45)
    assert claim(p, "priority", expected=None, cost=200, models=[A]) is None
    # A preview registered the high-priority pack. Its model is held for this
    # wallet; lower-ranked work must still not consume the protected grant.
    scoped_small = register(p, 4, 1, 46, proof("common", 200000, key_room=46))
    healthy_small = register(p, 5, 0, 48, proof("different", 48))
    # Existing normal keys take precedence where usable for this specific model.
    assert claim(
        p,
        "later",
        expected=None,
        models=[A, B],
        cost={A: 40, B: 45},
        routes={A: ROUTES[A], B: ROUTES[A]},
    ) == {"model": B}
    assert (
        claim(
            p,
            "later",
            expected=B,
            models=[A, B],
            cost={A: 40, B: 45},
            routes={A: ROUTES[A], B: ROUTES[A]},
        )["registration_id"]
        == scoped_small[0]
    )
    assert (
        claim(
            p,
            "later",
            expected=A,
            models=[A, B],
            cost={A: 40, B: 45},
            routes={A: ROUTES[A], B: ROUTES[A]},
        )["registration_id"]
        == healthy_small[0]
    )
    with p.driver.connect(**p.dsn) as conn, conn.cursor() as c:
        c.execute("set local session_replication_role=replica")
        c.execute(
            "update public.collection_jobs set finished_at=clock_timestamp()-interval '6 minutes' where job_id=any(%s::uuid[])",
            ([j["job_id"] for j, _ in cases],),
        )
    recovered = claim(p, "priority", expected=A, cost=200, models=[A])
    assert recovered["registration_id"] == first[0]
