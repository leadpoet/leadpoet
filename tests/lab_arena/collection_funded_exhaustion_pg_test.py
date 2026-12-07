"""Losing a selected slot between preview and claim cannot reserve any funds."""

from concurrent.futures import ThreadPoolExecutor

import pytest

from tests.lab_arena.collection_exhausted_pack_preview_pg_test import measured
from tests.lab_arena.collection_ordered_fallback_pg_test import install, select
from tests.lab_arena.collection_v3_governor_pg_test import A, B, ROUTES, claim
from tests.lab_arena.ranked_evaluation_vault_postgres_test import (
    current, db, digest, pool, ranked_pool,  # noqa: F401
)


@pytest.mark.parametrize("teacher_first", [False, True])
def test_exhausted_priced_claim_avoids_funding_without_bypassing_replay(ranked_pool, teacher_first):
    p = ranked_pool
    for version in (865, 868, 870):
        install(p, version)
    if teacher_first:
        for version in (871, 872):
            install(p, version)

    p.sql("DELETE FROM public.collection_selected_slots", owner=True)
    name = "funded-tail"
    select(p, name, 0, 0, 100)
    token = "sha256:" + digest("funded-lease")

    def draw(expected=A, **kw):
        return measured(p, name, expected=expected, epoch=205, **kw)

    def commit(expected, **kw):
        return claim(p, name, expected=expected, models=(A, B) * 12, epoch=205, **kw)

    assert draw(None)[0] == {"model": A}
    original = commit(A, token=token)
    assert original["slot"] == 0 and original["reward_rate_bps"] == 13000
    assert draw() == (None, 1)  # A stale priced request still reads payer room before 873.
    liability = p.rpc("epoch_liability", 205)
    install(p, 873)
    install(p, 873)
    if not teacher_first:
        for version in (871, 872, 873):
            install(p, version)

    assert draw() == (None, 0)
    assert draw(None) == (None, 0)
    assert draw("*") == (None, 1)
    assert draw(job=original["job_id"], token=token) == (original, 0)
    assert draw(job=original["job_id"], token="sha256:" + digest("wrong")) == (
        {"error": "claim_conflict"}, 0,
    )
    assert draw(routes={A: "other/valid", B: ROUTES[B]})[0] == {"error": "batch_routes_changed"}
    assert p.rpc("epoch_liability", 205) == liability

    # A new selection in the same pack must be visible immediately. Exactly
    # one competing claimant can lease it, at the original signed rate.
    select(p, name, 1, 0, 100)
    assert draw(None)[0] == {"model": B}
    with ThreadPoolExecutor(2) as workers:
        outcomes = list(workers.map(commit, [B, B]))
    winner, = [job for job in outcomes if job]
    assert winner["slot"] == 1 and winner["reward_rate_bps"] == 13000
    assert None in outcomes
    assert draw(B) == (None, 0)
