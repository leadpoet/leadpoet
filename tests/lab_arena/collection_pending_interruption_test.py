from datetime import datetime, timedelta, timezone
from json import dumps as json_dumps, loads as json_loads
from uuid import UUID

import pytest

from scripts import reconcile_cooldown_reimbursements as cli


def test_open_epoch_deferral_and_late_charge_are_revisited(tmp_path, monkeypatch):
    since = datetime(2026, 12, 4, 17, tzinfo=timezone.utc)
    until = since + timedelta(days=1)
    rows = [(since + timedelta(seconds=n), str(UUID(int=n)), "batch", "sha256:" + "a" * 64)
            for n in (1, 2, 3)]
    funded = set(row[1] for row in rows[1:])
    posted, room = set(), []
    def page(db, low, high, cursor, limit, pending, settled=()):
        assert pending and high - low <= cli.MAX_WINDOW
        return [row for row in rows if low <= row[0] < high and
                (cursor is None or row[:2] > tuple(cursor)) and row[1] in funded - posted][:limit]
    def record(db, proofs, *, apply):
        issued = len(proofs) if room and apply else 0
        if issued:
            posted.update(r["job"] for r in proofs)
        return issued, {"recorded": issued, "deferred_jobs": 0 if room else len(proofs)}
    monkeypatch.setattr(cli, "candidate_page", page, raising=False)
    monkeypatch.setattr(cli, "verify", lambda obj, jobs, workers, settled=None: [{"job": r[1]} for r in jobs])
    monkeypatch.setattr(cli, "record_reimbursements", record)
    state = tmp_path / "pending.json"
    def visit(apply=True):
        return cli.pending_visit(None, None, since, until, state, apply=apply, workers=1, limit=1)
    assert visit(False)["recorded"] == 0 and not state.exists()
    assert visit()["database"]["deferred_jobs"] == 1
    first = state.read_bytes()
    assert visit(False)["candidates"] == 1 and state.read_bytes() == first
    room.append(True)
    funded.add(rows[0][1])  # A provider bill for an older job arrived behind the scan.
    assert visit()["recorded"] == 1
    for _ in range(5):
        visit()
    assert posted == funded
    assert visit()["recorded"] == 0
    prior = state.read_bytes()
    with pytest.raises(ValueError):
        cli.pending_visit(None, None, since + timedelta(seconds=1), until, state, apply=True, workers=1)
    assert state.read_bytes() == prior


def test_failed_original_read_cannot_advance_a_pending_visit(tmp_path, monkeypatch):
    start = datetime(2026, 12, 4, tzinfo=timezone.utc)
    state = tmp_path / "pending.json"
    row = (start, str(UUID(int=1)), "b", "sha256:" + "b" * 64)
    monkeypatch.setattr(cli, "candidate_page", lambda *a: [row], raising=False)
    def unavailable(*args):
        raise OSError("original archive unavailable")
    monkeypatch.setattr(cli, "verify", unavailable)
    with pytest.raises(OSError):
        cli.pending_visit(None, None, start, start + timedelta(hours=1), state, apply=True, workers=1)
    assert not state.exists()


def test_pending_scans_never_widen_one_query_and_revisit_after_a_full_sweep(tmp_path, monkeypatch):
    start = datetime(2026, 12, 4, tzinfo=timezone.utc)
    stop = start + timedelta(days=10)
    observed = []

    def page(db, left, right, cursor, limit, pending, settled=()):
        observed.append((left, right))
        return []

    monkeypatch.setattr(cli, "candidate_page", page)
    state = tmp_path / "sweep.json"
    assert not cli.pending_visit(None, None, start, stop, state, apply=True, workers=1)["sweep_complete"]
    assert cli.pending_visit(None, None, start, stop + timedelta(days=1), state, apply=True, workers=1)["sweep_complete"]
    cli.pending_visit(None, None, start, stop + timedelta(days=1), state, apply=True, workers=1)
    assert observed == [(start, start + cli.MAX_WINDOW), (start + cli.MAX_WINDOW, stop),
                        (start, start + cli.MAX_WINDOW)]


def test_a_malformed_settled_list_stops_the_visit(tmp_path, monkeypatch):
    start = datetime(2026, 12, 4, tzinfo=timezone.utc)
    state = tmp_path / "pending.json"
    monkeypatch.setattr(cli, "candidate_page", lambda *a: [])
    for settled in (["not-a-job"], "x", [str(UUID(int=1)) + "/sha256:" + "a" * 63]):
        state.write_text(json_dumps({"since": start.isoformat(), "settled": settled}))
        with pytest.raises(ValueError):
            cli.pending_visit(None, None, start, start + timedelta(hours=1), state, apply=True, workers=1)
    good = [str(UUID(int=1)) + "/sha256:" + "a" * 64]
    seen = []
    monkeypatch.setattr(cli, "candidate_page", lambda *a: seen.append(a[-1]) or [])
    state.write_text(json_dumps({"since": start.isoformat(), "settled": good}))
    cli.pending_visit(None, None, start, start + timedelta(hours=1), state, apply=True, workers=1)
    assert seen == [set(good)]
    # A finished sweep keeps the settled list for the next one.
    assert json_loads(state.read_text()) == {"since": start.isoformat(), "settled": good}
