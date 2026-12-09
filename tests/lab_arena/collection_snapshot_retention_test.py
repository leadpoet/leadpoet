"""Export snapshot retention removes only unpinned, long-superseded indexes."""

from hashlib import sha256
import gzip
import json
import os
from pathlib import Path
import time

import pytest

from lab_arena.service import LocalObjectStore
from scripts import collection_snapshot_retention as retention

HOUR = 3600


def index(snapshots, label, age_hours):
    data = json.dumps({"schema": "collection.private-export-index.v1", "label": label}).encode()
    digest = sha256(data).hexdigest()
    path = snapshots / (digest + ".json")
    path.write_bytes(data)
    stamp = time.time() - age_hours * HOUR
    os.utime(path, (stamp, stamp))
    return digest


@pytest.fixture
def lab(tmp_path):
    root = tmp_path / "collection"
    exports = root / "watch" / "exports"
    snapshots = exports / "snapshots"
    snapshots.mkdir(parents=True)
    digests = {
        "current": index(snapshots, "current", 30),
        "recent": index(snapshots, "recent", 1),
        "proof": index(snapshots, "proof", 40),
        "freeze": index(snapshots, "freeze", 50),
        "stale": index(snapshots, "stale", 20),
        "state_only": index(snapshots, "state_only", 20),
    }
    (exports / "current.json").write_text(json.dumps({"snapshot": digests["current"]}))
    inputs = root / "pilot" / "paid" / "experiment-inputs"
    inputs.mkdir(parents=True)
    (inputs / "proof.json").write_text(json.dumps(
        {"schema": "collection.pass-rate-selection.v1", "snapshot": digests["proof"]}))
    freezes = root / "poet-training" / "run"
    freezes.mkdir(parents=True)
    (freezes / "manifest.json").write_text(json.dumps({"snapshot": "sha256:" + digests["freeze"]}))
    # A non-JSON file and the retention state itself never pin an index.
    (inputs / "notes.txt").write_text(digests["stale"])
    (exports / retention.STATE_FILE).write_text(json.dumps({"archived": [digests["state_only"]]}))
    return root, exports, snapshots, digests


def present(snapshots):
    return {p.name[:-5] for p in snapshots.iterdir()}


def test_preview_changes_nothing_and_apply_keeps_current_recent_and_pinned(lab, tmp_path):
    root, exports, snapshots, d = lab
    state_before = (exports / retention.STATE_FILE).read_text()
    objects = LocalObjectStore(tmp_path / "objects")

    preview = retention.prune(exports, root, lambda: objects, dry_run=True)
    assert preview["removed"] == 2 and preview["kept_pinned"] == 2 and preview["kept_recent"] == 2
    assert present(snapshots) == set(d.values())
    assert (exports / retention.STATE_FILE).read_text() == state_before
    assert not (tmp_path / "objects" / "collection").exists()

    summary = retention.prune(exports, root, lambda: objects)
    assert present(snapshots) == {d["current"], d["recent"], d["proof"], d["freeze"]}
    assert summary["removed"] == 2 and summary["archived_now"] == 2 and summary["archive_errors"] == 0
    assert summary["freed_bytes"] > 0
    for name in ("proof", "freeze"):
        packed = objects.get(retention.ARCHIVE_PREFIX + d[name] + ".json.gz")
        assert gzip.decompress(packed) == (snapshots / (d[name] + ".json")).read_bytes()
    state = json.loads((exports / retention.STATE_FILE).read_text())
    assert state["archived"] == sorted([d["proof"], d["freeze"]]) and state["last_run"] > 0

    # Archived pins are not uploaded again, and the state file keeps no removed digest alive.
    again = retention.prune(exports, root, lambda: pytest.fail("no archive work is left"))
    assert again["removed"] == 0 and again["archived_now"] == 0
    assert present(snapshots) == {d["current"], d["recent"], d["proof"], d["freeze"]}


def test_republishing_an_unchanged_index_refreshes_its_time(tmp_path):
    from scripts import collection_export_snapshots as snapshots

    directory = tmp_path / "exports"
    directory.mkdir()
    digest = snapshots._save(directory, {"schema": "collection.private-export-index.v1", "groups": []})
    path = directory / "snapshots" / (digest + ".json")
    old = time.time() - 30 * HOUR
    os.utime(path, (old, old))
    assert snapshots._save(directory, {"schema": "collection.private-export-index.v1", "groups": []}) == digest
    assert time.time() - path.stat().st_mtime < HOUR


def test_unreadable_pin_source_removes_nothing(lab, monkeypatch):
    root, exports, snapshots, d = lab
    real = retention._tokens

    def tokens(path):
        if path.name == "manifest.json":
            raise PermissionError("denied")
        return real(path)

    monkeypatch.setattr(retention, "_tokens", tokens)
    with pytest.raises(retention.RetentionError):
        retention.prune(exports, root)
    assert present(snapshots) == set(d.values())


def test_digest_split_across_read_chunks_still_pins(lab, monkeypatch):
    root, exports, snapshots, d = lab
    monkeypatch.setattr(retention, "_CHUNK", 7)
    retention.prune(exports, root)
    assert {d["proof"], d["freeze"]} <= present(snapshots)


def test_failed_archive_keeps_the_pin_and_retries(lab, tmp_path):
    root, exports, snapshots, d = lab
    objects = LocalObjectStore(tmp_path / "objects")
    # A different object already holds one pin's key; the bucket never overwrites it.
    objects.put(retention.ARCHIVE_PREFIX + d["proof"] + ".json.gz", gzip.compress(b"other"))
    summary = retention.prune(exports, root, lambda: objects)
    assert summary["archive_errors"] == 1 and summary["archived_now"] == 1
    assert d["proof"] in present(snapshots)
    assert json.loads((exports / retention.STATE_FILE).read_text())["archived"] == [d["freeze"]]


def test_watch_alerts_when_cleanup_stops(tmp_path):
    from scripts import collection_participation_watch as watch

    exports = tmp_path / "exports"
    exports.mkdir()
    assert watch.retention_snapshot(tmp_path) is None
    state = exports / retention.STATE_FILE
    state.write_text(json.dumps({"last_run": time.time() - HOUR, "summary": {"indexes": 50}}))
    assert watch.RETENTION_ALERT not in watch.notices({"retention": watch.retention_snapshot(tmp_path)})
    state.write_text(json.dumps({"last_run": time.time() - 7 * HOUR, "summary": {}}))
    assert watch.notices({"retention": watch.retention_snapshot(tmp_path)})[watch.RETENTION_ALERT] is True
    state.write_text(json.dumps({"last_run": True}))
    with pytest.raises(ValueError, match="invalid snapshot retention state"):
        watch.retention_snapshot(tmp_path)


def test_retention_units_share_the_release_lock_and_run_hourly():
    units = Path(__file__).resolve().parents[2] / "deploy"
    service = (units / "leadpoet-collection-snapshot-retention.service").read_text()
    assert "scripts.collection_snapshot_retention" in service and "--apply" in service
    assert "--shared" in service and "gateway-restart.lock" in service and "SuccessExitStatus=75" in service
    assert "OnUnitInactiveSec=1h" in (units / "leadpoet-collection-snapshot-retention.timer").read_text()
