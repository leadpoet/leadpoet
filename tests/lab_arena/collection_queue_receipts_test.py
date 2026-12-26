"""Check exact private receipt identity across the planning and operator interfaces."""
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
import os

import pytest

from scripts import collection_p_panel, collection_queue_receipts as receipts, collection_ranked_prospecting


@pytest.mark.parametrize("planner", ["ranked", "panel"])
def test_private_receipt_does_not_depend_on_operator_umask(tmp_path, capsys, planner):
    path = tmp_path / "private" / "canary.json"
    command, flags = (collection_ranked_prospecting.cli, []) if planner == "ranked" else (collection_p_panel.cli, ["--stage", "price_check"])
    old = os.umask(0o022)
    try:
        assert command(["plan", *flags, "--scope", "canary", "--receipt", str(path)]) == 0
    finally:
        os.umask(old)
    assert path.stat().st_mode & 0o077 == 0
    assert sha256(path.read_bytes()).hexdigest() == json.loads(capsys.readouterr().out)["scope_sha256"]


def test_review_reads_exact_bytes_and_exposes_only_totals_and_hashes(tmp_path, capsys):
    files = [tmp_path / "first", tmp_path / "rest"]
    for path, scope in zip(files, ("canary", "remainder")):
        collection_ranked_prospecting.preview(scope, path=path)
    # Reformatting a file changes its reviewed digest even if its slots are identical.
    files[1].write_bytes(files[1].read_bytes().rstrip())
    receipts.main(list(map(str, files)))
    assert json.loads(capsys.readouterr().out) == {
        "slot_count": 72, "max_spend_microusd": 419_760_000,
        "scopes": [{"scope_sha256": sha256(path.read_bytes()).hexdigest(), "slot_count": size,
                    "max_spend_microusd": cap}
                   for path, size, cap in zip(files, (2, 70), (11_660_000, 408_100_000))],
    }


def test_overlap_rejected_across_scopes_without_printing_private_data(tmp_path, capsys):
    files = [tmp_path / "private-canary", tmp_path / "private-full"]
    for path, scope in zip(files, ("canary", None)):
        collection_p_panel.preview("price_check", scope, path=path)
    with pytest.raises(SystemExit) as stopped:
        receipts.main(list(map(str, files)))
    output = capsys.readouterr()
    assert stopped.value.code == 2 and not output.out
    assert "overlapping" in output.err and "private-canary" not in output.err and "pool-" not in output.err


@pytest.mark.parametrize("index, value", [
    (0, ""), (1, True), (1, -1), (1, 4096), (2, None), (3, "bad\x00model"),
    (4, -1), (5, False), (5, 1.5), (5, 0), (5, 1 << 63),
])
def test_invalid_slot_never_published(tmp_path, index, value):
    row = ["batch", 0, "scenario", "model", 1, 5]
    row[index] = value
    with pytest.raises(ValueError):
        receipts.prepare("scope", [row], tmp_path / "out")
    assert not (tmp_path / "out").exists()


def test_two_planners_cannot_replace_or_mix_receipts(tmp_path):
    path = tmp_path / "scope"

    def publish(scope):
        try:
            return collection_ranked_prospecting.preview(scope, path=path)[1]["scope_sha256"]
        except ValueError as exc:
            assert "overwrite" in str(exc)
            return None

    with ThreadPoolExecutor(max_workers=2) as planners:
        results = list(planners.map(publish, ["canary", "remainder"]))
    assert results.count(None) == 1 and sha256(path.read_bytes()).hexdigest() in results
    assert list(tmp_path.iterdir()) == [path]


def test_refuse_ambiguous_or_nonprivate_receipts(tmp_path):
    path = tmp_path / "scope"
    collection_ranked_prospecting.preview("canary", path=path)
    path.chmod(0o644)
    with pytest.raises(ValueError):
        receipts.review([path])
    path.chmod(0o600)
    path.write_bytes(b'{"scope":"other",' + path.read_bytes()[1:])
    with pytest.raises(ValueError, match="ambiguous"):
        receipts.review([path])


def test_progress_isolated_windows_and_no_false_completion():
    from datetime import datetime, timedelta, timezone
    from scripts.collection_window_progress import summary

    start = datetime(2026, 12, 25, tzinfo=timezone.utc)
    finish = start + timedelta(seconds=20)
    job = dict(status="accepted", enabled=True, registered_batch=True, queued=True, cooling=False,
               selected=start, registered=start, started=start, first_reservation=start,
               last_usage=start+timedelta(seconds=9), finished=finish, captured=True,
               calls=1, bills=1, cost=7, held=0, throttles=0)
    complete = summary([job], finish)
    assert complete["state"] == "verify_export"
    assert complete["p95_post_usage_s"] == 11
    assert complete["provider_microusd"] == 7 and complete["unpriced_calls"] == 0
    # A normal active provider call has a reservation before its receipt exists.
    live = dict(job, status="running", finished=None, captured=False, bills=0, cost=0,
                last_usage=None, held=40, pending=1, expires=finish+timedelta(seconds=1))
    running = summary([live], finish)
    assert running["state"] == "in_progress" and running["checks"] == []
    assert running["pending_calls"] == running["unpriced_calls"] == 1
    assert running["median_job_s"] is None and running["registration_to_terminal_s"] is None
    staggered = summary([job, dict(job, finished=finish + timedelta(seconds=32))], finish+timedelta(seconds=32))
    assert staggered["median_job_s"] == 36
    assert staggered["p99_job_s"] == staggered["p95_job_s"] == staggered["registration_to_terminal_s"] == 52
    assert staggered["p95_reservation_to_usage_s"] == 9
    assert running["unsettled_cap_microusd"] == 40
    assert summary([dict(live, pending=0)], finish)["state"] == "inspect"
    assert summary([dict(live, expires=finish)], finish)["state"] == "inspect"
    assert summary([dict(live, expires=None)], finish)["state"] == "inspect"
    assert summary([dict(live, status="failed", finished=finish)], finish)["state"] == "inspect"
    assert summary([dict(live, bills=1, pending=0, cost=7, held=0, expires=start)], finish)["state"] == "inspect"
    pending = dict(job, status="failed", captured=False, bills=0, cost=0, held=40, throttles=1)
    partial = summary([job, pending], finish)
    assert partial["state"] == "inspect" and partial["receipted_accepted"] == 1
    assert partial["unpriced_calls"] == 1 and partial["unsettled_cap_microusd"] == 40
    assert partial["provider_microusd"] == 7 and partial["throttles"] == 1
    assert summary([dict(job, captured=False)], finish)["state"] == "inspect"
    assert summary([dict(job, selected=None)], finish)["state"] == "inspect"
    new = dict(job, status=None, started=None, finished=None, calls=0, bills=0, cost=0)
    assert summary([new], finish)["waiting_for_first_s"] == 20
    assert summary([new], finish)["state"] == "awaiting_claim"
    for update, reason in ((dict(enabled=None), "unregistered_scope"), (dict(enabled=False), "disabled_scope"),
                           (dict(queued=False), "not_selected"), (dict(cooling=True), "route_backoff"),
                           (dict(registered_batch=False), "batch_unavailable")):
        state = summary([dict(new, **update)], finish)
        assert state["state"] == "inspect" and reason in state["checks"]


def test_progress_needs_explicit_operator_and_never_reports_private_input(tmp_path, capsys, monkeypatch):
    from scripts import collection_window_progress as progress

    calls = []
    def report(scopes, slots, port, ca):
        calls.append(port)
        assert len(slots) == 1 and slots[0]["digest"] == scopes[0]["scope_sha256"]
        assert "sensitive" not in json.dumps(slots)
        return {"windows": [{"state": "inspect"}]}

    monkeypatch.setattr(progress, "observe", report)
    receipt = tmp_path/"request"
    receipts.prepare("sensitive", [["batch", 1, "sensitive", "model", 0, 40]], receipt)
    args = [str(receipt), "--local-port", "5433", "--ca-file", str(tmp_path/"ca")]
    with pytest.raises(SystemExit):
        receipts.main(args)
    with pytest.raises(SystemExit):
        receipts.main([str(receipt), "--progress"])
    with pytest.raises(SystemExit):
        receipts.main(args + ["--progress", str(receipt)])
    assert calls == []
    receipts.main(args + ["--progress"])
    lines = capsys.readouterr().out
    assert "sensitive" not in lines and "batch" not in lines and calls == [5433]
    assert json.loads(lines)["progress"]["windows"] == [{"state":"inspect"}]
