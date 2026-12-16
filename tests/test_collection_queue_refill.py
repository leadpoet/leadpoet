import hashlib
from unittest.mock import MagicMock

import pytest

from scripts import collection_queue_refill as q

RAW = '{"slots":[1,2]}'
SHA = hashlib.sha256(RAW.encode()).hexdigest()
ROW = (SHA, RAW, 2)


def run(*, starts=375, leased=False, ready=0, rate=13000, enabled=True, funds=True, locked=True,
        rows=(ROW,), apply=True, actions=None, starts_10m=None, starts_5m=0):
    db = MagicMock()
    c = db.cursor.return_value.__enter__.return_value
    recent = starts if starts_10m is None else starts_10m
    c.fetchone.side_effect = [(locked,), (256, rate, starts, ready, enabled, funds, leased, recent, starts_5m)]
    c.fetchall.return_value = rows
    calls = []

    def priority(raw, write):
        assert raw == RAW
        calls.append(write)
        return dict(scope_sha256=SHA, applied=write, slot_count=2,
                    action_counts=actions or {"add": 2}, changed_count=2 if write else 0)

    return q.visit(db, priority, apply=apply), calls


def test_watch_can_import_the_target_without_operator_database_tools(monkeypatch):
    import runpy
    import sys

    for name in ("psycopg2", "scripts.arena_rds_migration", "scripts.queue_priority"):
        monkeypatch.setitem(sys.modules, name, None)
    assert runpy.run_path(q.__file__)["target"](256, 375, 375) == 2250


def test_velocity_floor_rounding_and_boundary():
    assert q.target(256, 0) == 256
    assert q.target(1, 1) == 5
    assert q.target(256, 375, 375) == 2250
    burst, calls = run(ready=1800, starts_5m=375, apply=False)
    assert burst["status"] == "preview" and calls == [False]
    result, calls = run(ready=1800)
    assert result["status"] == "covered" and not calls
    result, calls = run(ready=1799)
    assert result["added"] == 2 and calls == [False, True]


@pytest.mark.parametrize("options", [dict(rate=9900), dict(rate=20100), dict(rate=13050), dict(rate=None),
                                     dict(enabled=False),
                                     dict(funds=False), dict(locked=False), dict(rows=())])
def test_no_action(options):
    result, calls = run(**options)
    assert result["status"] in {"paused_or_unfunded", "other_visit", "reserve_needed"}
    assert not calls


@pytest.mark.parametrize("action", ["provider_hold", "promote", "already_first", "issued"])
def test_partial_window_never_applied(action):
    result, calls = run(actions={"add": 1, action: 1})
    assert calls == [False] and result["status"] == "reserve_needed"


@pytest.mark.parametrize("starts,leased,status", [
    (0, False, "stalled"), (0, True, "covered"), (1, False, "covered"),
])
def test_covered_inventory_requires_recent_work(starts, leased, status):
    result, calls = run(ready=6495, starts=starts, leased=leased)
    assert result["status"] == status and not calls


@pytest.mark.parametrize("recent,leased,status", [
    (0, False, "stalled"), (1, False, "covered"), (0, True, "covered"),
])
def test_burst_before_routing_outage(recent, leased, status):
    result, calls = run(ready=29083, starts=68, starts_10m=recent, leased=leased)
    assert result["status"] == status and not calls
    assert result["starts_30m"] == 68 and result["starts_10m"] == recent
    assert result["target"] == 327


def test_liveness_never_changes_refill_or_pause_decisions():
    for recent in (0, 1):
        result, calls = run(ready=326, starts=68, starts_10m=recent)
        assert result["status"] == "refilled" and calls == [False, True]
        result, calls = run(ready=29083, starts=68, starts_10m=recent, enabled=False)
        assert result["status"] == "paused_or_unfunded" and not calls


def test_preview_and_identity():
    result, calls = run(apply=False)
    assert calls == [False] and result["status"] == "preview"
    with pytest.raises(ValueError, match="identity"):
        run(rows=[(SHA, RAW + " ", 2)])
