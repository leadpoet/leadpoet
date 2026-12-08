from scripts.collection_student_priority import make_groups, choose, CAP, CELLS, MODEL, ROUTE, scope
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


def test_only_complete_matched_presentations_promote_base_groups():
    from scripts.collection_student_priority import matched_base_groups

    batches = {
        "brief": ("P10", "brief", [412, 413]),
        "review": ("P10", "review", [412, 413]),
        "base": ("P10", "base", [412, 413]),
        "other": ("P9", "review", [413]),
    }
    groups = {("P10", "base", "base", number): [{"i": i}] for i, number in enumerate((412, 413))}
    # Each row below represents eight distinct verified repeats in the same original pack.
    controls = [("brief", "P10-s20000412", 0, 7), ("review", "P10-s30000412", 0, 7),
                ("brief", "P10-s20000413", 8, 15), ("other", "P9-s30000413", 0, 7)]
    assert set(matched_base_groups(groups, batches, controls)) == {("P10", "base", "base", 412)}
    assert not matched_base_groups(groups, batches, controls[:1])
    with pytest.raises(ValueError):
        matched_base_groups(groups, batches, [("review", "P10-s30000413", 0, 7)])
    with pytest.raises(ValueError):
        matched_base_groups(groups, batches, [("review", "P10-s30000412", 1, 8)])


def test_base_controls_require_their_own_canary(tmp_path):
    import json
    from hashlib import sha256

    data = {
        "packs": {"base": ["C3", "P10", "base", [[MODEL, ROUTE, CAP]], [412]]},
        "gates": {},
    }
    path = tmp_path / "portfolio.json"
    path.write_text(json.dumps(data))
    assert scope(path, sha256(path.read_bytes()).hexdigest(), include_base=True) == ({}, {})
    data["gates"][f"C3|P10|base|{MODEL}|{ROUTE}"] = "base-canary"
    path.write_text(json.dumps(data))
    digest = sha256(path.read_bytes()).hexdigest()
    assert scope(path, digest) == ({}, {})
    assert scope(path, digest, include_base=True)[1] == {("P10", "base"): "base-canary"}


def test_secondary_wording_requires_eight_unused_draws_and_a_mixed_original_control():
    from scripts.collection_student_priority import matched_base_groups

    batches = {
        "b": ("P10", "base", [412, 413, 414]),
        "br": ("P10", "brief", [412, 413, 414]),
        "rv": ("P10", "review", [414]),
    }
    keys = [("P10", "base", "b", n) for n in (412, 413, 414)]
    groups = {k: [{"b": "b", "i": 8 * i + j} for j in range(size)]
              for i, (k, size) in enumerate(zip(keys, [8, 7, 8]))}
    brief = [("br", f"P10-s20000{n}", 8 * i, 8 * i + 7) for i, n in enumerate((412, 413, 414))]
    mixed = {("br", "P10-s20000412"), ("br", "P10-s20000413")}
    assert not matched_base_groups(groups, batches, brief)
    assert matched_base_groups(groups, batches, brief, mixed_controls=mixed) == {keys[0]: groups[keys[0]]}
    # A full three-wording case takes precedence, even without mixed results.
    strict = brief + [("rv", "P10-s30000414", 0, 7)]
    assert matched_base_groups(groups, batches, strict, mixed_controls=mixed) == {keys[2]: groups[keys[2]]}


def test_queue_reserves_for_the_highest_rate_a_funding_grant_can_earn():
    from scripts.collection_student_priority import queue_reservation_rate
    from lab_arena.collection_pool import POOL_TERMS_BY_RATE, POOL_TERMS_PUBLISHED_RATE_HASH

    class Cursor:
        def __init__(self, terms):
            self.terms, self.queries = terms, 0
        def execute(self, *_):
            self.queries += 1
        def fetchall(self):
            return [(t,) for t in self.terms]

    legacy = Cursor([POOL_TERMS_BY_RATE[13000][1], POOL_TERMS_BY_RATE[15000][1]])
    assert queue_reservation_rate(legacy, 13000) == 15000
    assert queue_reservation_rate(Cursor([POOL_TERMS_PUBLISHED_RATE_HASH]), 12000) == 12000
    assert queue_reservation_rate(Cursor([POOL_TERMS_BY_RATE[13000][1]]), 12000) == 13000
    top = Cursor([])
    assert queue_reservation_rate(top, 15000) == 15000 and top.queries == 0
    with pytest.raises(ValueError):
        queue_reservation_rate(Cursor([]), 13050)
