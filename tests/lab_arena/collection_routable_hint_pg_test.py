"""A cooling provider must not keep every idle lane polling a multi-model pack."""
from psycopg2.extras import Json

from tests.lab_arena.collection_ordered_fallback_pg_test import install, ordered, select
from tests.lab_arena.collection_provider_credit_pg_test import funded, proof, register
from tests.lab_arena.collection_v3_governor_pg_test import A, B, ROUTES, claim, db, digest, gov, pool


def test_only_runnable_remaining_model_keeps_a_registered_pack_visible(ordered):
    p = ordered
    install(p, 790)
    install(p, 804)
    install(p, 804)
    register(p, 1, 1, 10_000, proof("wallet", 10_000))
    for name in ("both", "remaining", "unknown"):
        select(p, name, 0, 0, 100)
        select(p, name, 1, 0, 100)
    assert claim(p, "both", expected=None) == {"model": A}
    token = "sha256:" + digest("paid-slot")
    issued = claim(p, "remaining", expected=A, token=token)
    assert issued["slot"] == 0
    p.rpc("finish", issued["job_id"], token, "failed", Json({}), None, 201)

    legacy = p.rpc("selected_packs")
    assert len(legacy) == 3
    assert p.rpc("routable_packs", Json({B: ROUTES[B]})) == legacy
    p.rpc("route_backoff", B, ROUTES[B], 60)
    assert p.rpc("selected_packs") == legacy
    # The earlier A slot is spent. B is held. Another pack still offers A.
    visible = set(p.rpc("routable_packs", Json({B: ROUTES[B]})))
    assert visible == {"pool-" + digest("both"), "pool-" + digest("unknown")}
    # The caller has no unique route for this model, or it uses another route.
    assert p.rpc("routable_packs", Json({})) == legacy
    assert p.rpc("routable_packs", Json({B: "other/route"})) == legacy
    p.sql("update public.collection_route_backoff set unavailable_until=now()-interval '1 second' where model=%s", (B,), owner=True)
    assert p.rpc("routable_packs", Json({B: ROUTES[B]})) == legacy


def test_funding_and_route_must_be_available_on_the_same_slot(ordered):
    p = ordered
    for n in (790, 804, 809):
        install(p, n)
    register(p, 1, 1, 10_000, proof("wallet", 10_000))
    select(p, "crossed", 0, 0, 100)
    select(p, "crossed", 1, 1, 100)
    assert claim(p, "crossed", expected=None) == {"model": A}
    p.rpc("route_backoff", A, ROUTES[A], 120)
    assert p.rpc("selected_packs") == ["pool-" + digest("crossed")]
    assert p.rpc("routable_packs", Json({A: ROUTES[A]})) == []
    # Explicitly moving the original second slot makes that same batch eligible again.
    p.sql("update collection_selected_slots set work_rank=0 where slot=1", owner=True)
    assert p.rpc("routable_packs", Json({A: ROUTES[A]})) == ["pool-" + digest("crossed")]
