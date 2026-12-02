from scripts.collection_student_priority import make_groups, choose, CAP, CELLS, scope
import pytest
from collections import Counter


def test_selection_stays_in_approved_scopes_and_has_weighted_group_coverage():
    g = {}
    for f, v in set(CELLS):
        for n in range(40):
            g[f, v, f"{f}-{v}-{n}", n] = [
                dict(b=f"{f}-{v}-{n}", i=i, cap=CAP, prior=1) for i in range(8)
            ]
    out = choose(g, 96)
    freq = Counter(x["b"].split("-")[0] for x in out)
    assert (
        freq == {"P10": 48, "P9": 32, "P8": 16}
        and len({(x["b"], x["i"]) for x in out}) == 96
    )
    assert not choose(g, 7)


def test_spent_transferred_and_already_front_rank_never_promoted():
    data = {"b": ("P8", "brief", [412])}

    def r(i, rank, issued=False, succ=False, cap=CAP):
        return (
            "b",
            i,
            rank,
            cap,
            "thinkingmachines/inkling-2-mini",
            "P8-s20000412",
            issued,
            succ,
        )

    g, pending = make_groups(
        [r(0, 0), r(1, 1), r(2, 1, True), r(3, 2, False, True), r(4, 3)], data
    )
    assert pending == {("P8", "brief"): 1} and [x["i"] for x in choose(g, 8)] == [1]
    with pytest.raises(ValueError):
        make_groups([r(1, 1, cap=60000)], data)


def test_frozen_portfolio_and_heldout_ordinal(tmp_path):
    import json
    from hashlib import sha256

    d = {
        "gates": {
            "C3|P10|brief|thinkingmachines/inkling-2-mini|primeintellect/fp4": "verified-canary"
        },
        "packs": {
            "batch": [
                "C3",
                "P10",
                "brief",
                [["thinkingmachines/inkling-2-mini", "primeintellect/fp4", CAP]],
                [401],
            ]
        },
    }
    p = tmp_path / "portfolio.json"
    p.write_text(json.dumps(d))
    digest = sha256(p.read_bytes()).hexdigest()
    assert scope(p, digest)[0]["batch"][2] == [401]
    d["packs"]["batch"][4] = [201]
    p.write_text(json.dumps(d))
    with pytest.raises(ValueError):
        scope(p, digest)
    with pytest.raises(ValueError):
        scope(p, sha256(p.read_bytes()).hexdigest())


def test_small_refill_prioritizes_underrepresented_variant():
    groups = {
        (f, v, f + "-" + v, 11): [
            dict(b=f + "-" + v, i=i, cap=CAP, prior=1) for i in range(8)
        ]
        for f, v in set(CELLS)
    }
    pending = {cell: 24 for cell in CELLS}
    pending["P10", "review"] = 0
    assert {r["b"] for r in choose(groups, 8, 7, pending)} == {"P10-review"}


def test_faster_funded_draws_leave_work_ready_across_two_operator_visits():
    from scripts.collection_student_priority import refill_room

    # A full 120-draw buffer was consumed in one normal five-minute visit at 40 lanes.
    assert refill_room(40, 10_000_000, 15000, 120) == 120
    # Pending draws already use the epoch's remaining reward headroom.
    assert refill_room(40, 125_000, 15000, 3) == 2
    assert refill_room(40, 125_000, 15000, 6) == 0
    assert refill_room(40, 19_500, 13000, 0) == 1


def test_stale_empty_queue_uses_one_native_refresh_before_a_fresh_transaction(
    monkeypatch,
):
    from scripts import collection_student_priority as priority

    events = []
    stale = {
        "gate": "epoch valuation expired",
        "needs_epoch_refresh": True,
        "promoted": 0,
    }
    fresh = {"promoted": 8}

    def attempt(*args, **kwargs):
        events.append("read")
        return fresh.copy() if "refresh" in events else stale.copy()

    monkeypatch.setattr(priority, "_visit", attempt)
    result = priority.visit(
        None, None, None, apply=True, refresh_epoch=lambda: events.append("refresh")
    )
    assert events == ["read", "refresh", "read"]
    assert result["promoted"] == 8


def test_no_refresh_for_preview_or_a_funding_refusal(monkeypatch):
    from scripts import collection_student_priority as priority

    def unexpected():
        pytest.fail("unrequested chain valuation")

    for apply, result in (
        (False, {"needs_epoch_refresh": True}),
        (True, {"promoted": 0}),
    ):
        monkeypatch.setattr(priority, "_visit", lambda *args, **kwargs: result)
        assert (
            priority.visit(None, None, None, apply=apply, refresh_epoch=unexpected)
            == result
        )
