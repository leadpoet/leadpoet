"""The read-only scheduling hint must skip packs with no affordable unclaimed draw."""

from psycopg2.extras import Json
from tests.lab_arena.collection_ordered_fallback_pg_test import ordered, install, select
from tests.lab_arena.collection_provider_credit_pg_test import funded, proof, register
from tests.lab_arena.collection_v3_governor_pg_test import (
    A,
    B,
    claim,
    db,
    gov,
    pool,
    digest,
)


def test_known_higher_draws_wait_for_real_headroom_without_launching_idle_lanes(
    ordered,
):
    p = ordered
    install(p, 790)
    # A never-previewed higher pack must remain visible for its native cap read.
    select(p, "unknown-origin", 0, 0, 2_000_000)
    assert "pool-" + digest("unknown-origin") in p.rpc("selected_packs")
    assert claim(p, "unknown-origin", expected=None, cost=2_000_000) is None
    # An already claimed cheap slot must not keep an expensive sibling visible.
    select(p, "top", 0, 0, 20)
    select(p, "top", 1, 0, 2_000_000)
    select(p, "spare", 0, 1, 45)
    token = "sha256:" + digest("cheap draw")
    cheap = claim(p, "top", cost={A: 20, B: 2_000_000}, expected=A, token=token)
    assert cheap["slot"] == 0
    p.rpc("finish", cheap["job_id"], token, "failed", Json({}), None, 201)
    assert p.rpc("selected_packs") == []
    low = register(p, 1, 1, 48, proof("spare", 48))
    assert p.rpc("selected_packs") == ["pool-" + digest("spare")]
    assert claim(p, "spare", cost=45, expected=A)["registration_id"] == low[0]
    assert p.rpc("selected_packs") == []
    big = register(p, 2, 1, 3_000_000, proof("restored", 3_000_000))
    assert set(p.rpc("selected_packs")) == {
        "pool-" + digest("top"),
        "pool-" + digest("unknown-origin"),
    }
    # The epoch budget still applies at claim. A hint cannot authorize spending.
    assert claim(p, "top", cost={A: 20, B: 2_000_000}, expected=None) in (
        None,
        {"model": B},
    )
