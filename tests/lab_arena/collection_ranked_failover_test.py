from pathlib import Path

import pytest

from scripts.collection_ranked_failover import TARGETS, next_draw, receipt


def test_switch_only_after_kimi_throttle_and_never_repeat_completed_targets():
    rows = {(2, s): "throttled" for s in TARGETS}
    assert next_draw(rows) == (3, 0)
    rows.update({(3, 0): "accepted", (3, 1): "waiting"})
    assert next_draw(rows) == "waiting"
    rows[3, 1] = "accepted"
    assert next_draw(rows) == (3, 34)
    rows[3, 34] = "accepted"
    assert next_draw(rows) == (3, 36)
    rows[3, 36] = "throttled"
    assert next_draw(rows) == (4, 0)
    rows.update({(4, 0): "accepted", (4, 1): "accepted"})
    assert next_draw(rows) == (4, 36)
    rows.update({(4, s): "accepted" for s in TARGETS[1:]})
    assert next_draw(rows) == "complete"


def test_no_failover_on_unknown_or_partial_outcome():
    rows = {(2, s): "throttled" for s in TARGETS}
    rows[3, 0], rows[3, 1] = "throttled", "accepted"
    assert next_draw(rows) == (4, 0)
    rows[4, 0], rows[4, 1] = "throttled", "accepted"
    assert next_draw(rows) == "exhausted"
    for key in [(2, 34), (3, 1), (4, 0)]:
        with pytest.raises(ValueError):
            next_draw({**rows, key: "unknown"})
    with pytest.raises(ValueError):
        next_draw({})


def test_approved_failover_scopes_are_bounded():
    sql = next(Path("scripts").glob("985-ranked*.sql")).read_text()
    total = 0
    for version in (3, 4):
        for slot in (0, *TARGETS):
            doc, meta = receipt(version, slot)
            assert meta["scope_sha256"] in sql
            assert [row[1] for row in doc["slots"]] == ([0, 1] if not slot else [slot])
            total += meta["max_spend_microusd"]
    assert total == 37_780_000
    with pytest.raises(ValueError):
        receipt(3, 32)
