"""Export snapshot retention removes only unpinned, long-superseded indexes."""

from hashlib import sha256
import gzip
from io import BytesIO
import json
import os
from pathlib import Path
import tarfile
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


@pytest.mark.parametrize("target_kind", ["missing", "directory", "symlink"])
def test_invalid_current_target_fails_closed_before_deleting_history(lab, target_kind):
    root, exports, snapshots, d = lab
    target = snapshots / (d["current"] + ".json")
    target.unlink()
    if target_kind == "directory":
        target.mkdir()
    elif target_kind == "symlink":
        target.symlink_to(snapshots / (d["recent"] + ".json"))
    (exports / "current.json").write_text(json.dumps({"snapshot": d["current"]}))

    with pytest.raises(retention.RetentionError, match="current export snapshot"):
        retention.prune(exports, root)
    assert d["proof"] in present(snapshots) and d["stale"] in present(snapshots)


def test_empty_current_snapshot_fails_closed_before_deleting_history(lab):
    root, exports, snapshots, d = lab
    (snapshots / (d["current"] + ".json")).write_bytes(b"")

    with pytest.raises(retention.RetentionError, match="current export snapshot is empty"):
        retention.prune(exports, root)
    assert present(snapshots) == set(d.values())


@pytest.mark.parametrize("during_scan", [False, True])
def test_nonempty_corruption_keeps_fallbacks(lab, monkeypatch, during_scan):
    root, exports, snapshots, d = lab
    target = snapshots / (d["current"] + ".json")
    damaged = b"x" * target.stat().st_size
    if during_scan:
        real = retention._publication_lock

        def lock(directory):
            target.write_bytes(damaged)
            return real(directory)

        monkeypatch.setattr(retention, "_publication_lock", lock)
    else:
        target.write_bytes(damaged)
    with pytest.raises(retention.RetentionError, match="current export snapshot"):
        retention.prune(exports, root)
    assert present(snapshots) == set(d.values())


def test_truncated_current_pointer_fails_closed_before_deleting_history(lab):
    root, exports, snapshots, _ = lab
    (exports / "current.json").write_bytes(b"")

    with pytest.raises(retention.RetentionError, match="invalid current export pointer"):
        retention.prune(exports, root)
    assert len(present(snapshots)) == 6


def test_missing_current_target_at_locked_delete_boundary_fails_closed(lab, monkeypatch):
    root, exports, snapshots, d = lab
    real = retention._publication_lock

    def lock(directory):
        (directory / "current.json").write_text(json.dumps({"snapshot": "b" * 64}))
        return real(directory)

    monkeypatch.setattr(retention, "_publication_lock", lock)
    with pytest.raises(retention.RetentionError, match="current export snapshot is missing"):
        retention.prune(exports, root)
    assert present(snapshots) == set(d.values())


def test_current_lost_while_reading_late_pins_keeps_history(lab, monkeypatch):
    root, exports, snapshots, d = lab
    real = retention.referenced

    def scan(*args, **kwargs):
        result = real(*args, **kwargs)
        if "since" in kwargs:
            (snapshots / (d["current"] + ".json")).unlink()
        return result

    monkeypatch.setattr(retention, "referenced", scan)
    with pytest.raises(retention.RetentionError, match="current export snapshot"):
        retention.prune(exports, root)
    assert present(snapshots) == set(d.values()) - {d["current"]}


def test_new_current_target_at_locked_delete_boundary_is_allowed(lab, monkeypatch):
    from contextlib import contextmanager

    root, exports, snapshots, d = lab
    real = retention._publication_lock

    @contextmanager
    def lock(directory):
        with real(directory):
            monkeypatch.setattr(retention, "_publication_lock", real)
            digest = index(snapshots, "published-during-pass", 0)
            (directory / "current.json").write_text(json.dumps({"snapshot": digest}))
            yield

    monkeypatch.setattr(retention, "_publication_lock", lambda directory: lock(directory))
    summary = retention.prune(exports, root)
    assert summary["removed"] == 2
    assert len(present(snapshots)) == 5 and d["stale"] not in present(snapshots)


@pytest.mark.parametrize("change", [-1, 1])
def test_current_read_is_bounded_by_its_open_size(lab, monkeypatch, change):
    from contextlib import contextmanager

    root, exports, snapshots, d = lab
    real = retention.open_bounded_file

    @contextmanager
    def resized(path, **kwargs):
        with real(path, **kwargs) as (stream, size):
            yield stream, size + change if path.parent == snapshots else size

    monkeypatch.setattr(retention, "open_bounded_file", resized)
    with pytest.raises(retention.RetentionError):
        retention.prune(exports, root)
    assert present(snapshots) == set(d.values())


def test_private_reads_allocate_for_the_observed_size_and_reject_growth(tmp_path, monkeypatch):
    from contextlib import contextmanager
    from io import BytesIO
    from scripts import collection_review as review

    requested = []

    class Observed(BytesIO):
        def read(self, size=-1):
            requested.append(size)
            return super().read(size)

    @contextmanager
    def opened(path, **kwargs):
        yield Observed(path.read_bytes()), 3

    path = tmp_path / "private.json"
    monkeypatch.setattr(review, "open_bounded_file", opened)
    path.write_bytes(b"123")
    assert review.read_file(path) == b"123"
    assert requested == [4]
    path.write_bytes(b"1234")
    with pytest.raises(ValueError, match="grew during read"):
        review.read_file(path)


def test_restore_round_trip_is_private_and_does_not_publish_or_prune(lab, tmp_path, monkeypatch, capsys):
    from scripts.freeze_sales_sandbox import read_export_index

    _, exports, snapshots, d = lab
    objects = LocalObjectStore(tmp_path / "objects")
    digest = d["proof"]
    target = snapshots / (digest + ".json")
    original = target.read_bytes()
    pointer = (exports / "current.json").read_bytes()
    state = (exports / retention.STATE_FILE).read_bytes()
    retention.archive(objects, target, digest)
    target.unlink()
    env = tmp_path / "gateway.env"
    env.write_text("LAB_ARENA_BUCKET=offline\n")
    monkeypatch.setattr(retention, "object_store_factory", lambda env: lambda: objects)
    monkeypatch.setattr(retention, "prune", lambda *a, **kw: pytest.fail("restore ran cleanup"))
    args = ["--state-directory", str(exports.parent), "--environment-file", str(env), "--restore", digest]
    old_mask = os.umask(0o077)
    try:
        assert retention.main(args) == 0
        assert json.loads(capsys.readouterr().out)["restored"] is True
        assert target.read_bytes() == original
        assert target.stat().st_mode & 0o777 == 0o600
        assert read_export_index(exports, digest) == json.loads(original)
        before = target.stat()
        assert retention.main(args) == 0
        assert json.loads(capsys.readouterr().out)["restored"] is False
        assert target.stat().st_ino == before.st_ino and target.stat().st_mtime_ns == before.st_mtime_ns
        with pytest.raises(SystemExit) as error:
            retention.main(args + ["--apply"])
        assert error.value.code == 2
    finally:
        os.umask(old_mask)
    assert (exports / "current.json").read_bytes() == pointer
    assert (exports / retention.STATE_FILE).read_bytes() == state
    assert present(snapshots) == set(d.values())


@pytest.mark.parametrize("damage", ["missing", "truncated", "wrong", "oversized", "empty"])
def test_restore_never_exposes_invalid_bytes(lab, tmp_path, monkeypatch, damage):
    _, exports, snapshots, d = lab
    objects = LocalObjectStore(tmp_path / "objects")
    digest = d["current"]
    target = snapshots / (digest + ".json")
    original = target.read_bytes()
    monkeypatch.setattr(retention.export_index, "MAX_INDEX_BYTES", len(original))
    monkeypatch.setattr(retention.export_index, "CHUNK_BYTES", 7)
    packed = {
        "truncated": gzip.compress(original)[:-1],
        "wrong": gzip.compress(b"{}"),
        "oversized": gzip.compress(original + b"!"),
        "empty": gzip.compress(b""),
    }
    if damage != "missing":
        objects.put(retention.ARCHIVE_PREFIX + digest + ".json.gz", packed[damage])
    with pytest.raises(retention.RetentionError):
        retention.restore(objects, exports, digest)
    assert target.read_bytes() == original
    target.unlink()
    with pytest.raises(retention.RetentionError):
        retention.restore(objects, exports, digest)
    assert present(snapshots) == set(d.values()) - {digest}


@pytest.mark.parametrize("conflict", ["other", "symlink", "nonprivate"])
def test_restore_refuses_conflict_at_publication_and_invalid_paths(lab, tmp_path, monkeypatch, conflict):
    _, exports, snapshots, d = lab
    objects = LocalObjectStore(tmp_path / "objects")
    digest = d["proof"]
    target = snapshots / (digest + ".json")
    original = target.read_bytes()
    retention.archive(objects, target, digest)
    target.unlink()
    real = retention._publication_lock

    def concurrent_writer(directory):
        assert not target.exists()
        if conflict == "symlink":
            existing = tmp_path / "evidence"
            existing.write_bytes(original)
            existing.chmod(0o600)
            target.symlink_to(existing)
        else:
            target.write_bytes(original if conflict == "nonprivate" else b"existing evidence")
            target.chmod(0o644 if conflict == "nonprivate" else 0o600)
        return real(directory)

    monkeypatch.setattr(retention, "_publication_lock", concurrent_writer)
    with pytest.raises(retention.RetentionError, match="existing"):
        retention.restore(objects, exports, digest)
    assert target.is_symlink() == (conflict == "symlink")
    assert target.read_bytes() == (b"existing evidence" if conflict == "other" else original)
    with pytest.raises(retention.RetentionError, match="digest"):
        retention.restore(None, exports, "../" + digest)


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


def test_pins_in_separate_cache_shards_are_read_concurrently(lab, monkeypatch):
    from threading import Barrier

    root, exports, snapshots, d = lab
    cache = root / "watch" / "export-object-cache" / "2026-12-13"
    for name in ("stale", "state_only"):
        path = cache / d[name][:2] / (d[name] + ".json")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({"snapshot": d[name]}))

    both = Barrier(2)
    original = retention._tokens

    def tokens(path):
        if cache in path.parents:
            both.wait(timeout=2)
        return original(path)

    monkeypatch.setattr(retention, "_tokens", tokens)
    result = retention.prune(exports, root)
    assert result["kept_pinned"] == 4 and result["removed"] == 0
    assert result["scanned_files"] == 5
    assert present(snapshots) == set(d.values())


def test_pin_scan_counts_every_batch_and_fails_closed_on_late_read_error(lab, monkeypatch):
    root, exports, snapshots, d = lab
    monkeypatch.setattr(retention, "_SCAN_BATCH", 2)
    monkeypatch.setattr(retention, "_SCAN_READERS", 2)
    inputs = root / "pilot" / "paid" / "experiment-inputs"
    for i in range(17):
        (inputs / f"part-{i}.json").write_text(json.dumps({"hash": d["proof"]}))
    files = [p for p in root.rglob("*.json") if p.parent != snapshots and p.name != retention.STATE_FILE]
    counts = retention.prune(exports, root, dry_run=True)
    assert counts["scanned_files"] == len(files)
    assert counts["scanned_bytes"] == sum(p.stat().st_size for p in files)

    state = (exports / retention.STATE_FILE).read_bytes()
    original = retention._tokens

    def fail(path):
        if path.name == "part-16.json":
            raise OSError("read failed")
        return original(path)

    monkeypatch.setattr(retention, "_tokens", fail)
    with pytest.raises(retention.RetentionError, match="could not read"):
        retention.prune(exports, root)
    assert present(snapshots) == set(d.values())
    assert (exports / retention.STATE_FILE).read_bytes() == state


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


@pytest.mark.parametrize("failure", ["outage", "interrupt", "lost_ack"])
def test_unfinished_archive_survives_superseded_proof(lab, tmp_path, failure):
    root, exports, snapshots, d = lab
    digest = d["proof"]
    objects = LocalObjectStore(tmp_path / "objects")
    path = snapshots / (digest + ".json")
    original = path.read_bytes()
    key = retention.ARCHIVE_PREFIX + digest + ".json.gz"

    class Offline:
        def get_optional_bounded(self, ref, limit):
            if ref == key:
                if failure == "interrupt":
                    raise KeyboardInterrupt()
                if failure == "outage":
                    raise OSError("private details")
            return objects.get_optional_bounded(ref, limit)

        def put(self, ref, data):
            objects.put(ref, data)
            if ref == key:
                raise TimeoutError("lost acknowledgement")

        get_bounded = objects.get_bounded

    if failure == "interrupt":
        with pytest.raises(KeyboardInterrupt):
            retention.prune(exports, root, Offline)
    else:
        assert retention.prune(exports, root, Offline)["archive_errors"] == 1
    proof = root / "pilot/paid/experiment-inputs/proof.json"
    proof.write_text(json.dumps({"snapshot": d["current"]}))
    state = exports / retention.STATE_FILE
    before = state.read_bytes()
    preview = retention.prune(exports, root, dry_run=True)
    assert preview["removed"] == 0 and state.read_bytes() == before
    result = retention.prune(exports, root, lambda: objects)
    assert result["archive_errors"] == 0 and path.read_bytes() == original
    assert gzip.decompress(objects.get(key)) == original
    assert json.loads(state.read_bytes())["pending_archives"] == []
    # A later pass can reclaim the superseded local copy after verified storage.
    assert retention.prune(exports, root, lambda: objects)["removed"] == 1
    assert not path.exists() and gzip.decompress(objects.get(key)) == original


def test_checkpoint_failure_stops_deletion_and_overlapping_cleanup(lab, monkeypatch, tmp_path):
    root, exports, snapshots, d = lab
    objects = LocalObjectStore(tmp_path / "objects")

    def fail(directory, state):
        with pytest.raises(retention.RetentionError, match="running"):
            retention.prune(exports, root, lambda: objects)
        raise OSError("disk full")

    monkeypatch.setattr(retention, "_write_state", fail)
    with pytest.raises(OSError, match="disk full"):
        retention.prune(exports, root, lambda: objects)
    assert present(snapshots) == set(d.values())


@pytest.mark.parametrize("state", [
    b"{", b"{}", b'{"pending_archives": "bad"}', b'{"pending_archives": ["../bad"]}',
    b'{"archived": [], "summary": {"archive_errors": 1, "pending_archives": 1}}',
])
def test_unreadable_retry_state_blocks_deletion(lab, state):
    root, exports, snapshots, d = lab
    (exports / retention.STATE_FILE).write_bytes(state)
    with pytest.raises(retention.RetentionError):
        retention.prune(exports, root)
    assert present(snapshots) == set(d.values())
    assert (exports / retention.STATE_FILE).read_bytes() == state


def test_watch_rechecks_a_backup_that_finished_during_observation(lab, tmp_path, monkeypatch):
    root, exports, _, _ = lab

    def interrupt():
        raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        retention.prune(exports, root, interrupt)
    read = retention._read_state

    def finish(directory):
        checkpoint = read(directory)
        monkeypatch.setattr(retention, "_read_state", read)
        retention.prune(exports, root, lambda: LocalObjectStore(tmp_path / "objects"))
        return checkpoint

    monkeypatch.setattr(retention, "_read_state", finish)
    assert retention.archive_status(exports) == {"pending": 0, "errors": 0}


@pytest.mark.parametrize("prior_success", [False, True])
def test_interrupted_checkpoint_alerts_only_after_the_worker_stops(lab, tmp_path, prior_success):
    from scripts import collection_participation_watch as watch

    root, exports, snapshots, d = lab
    state = exports / retention.STATE_FILE
    if prior_success:
        state.write_text(json.dumps({"archived": [], "summary": {"archive_errors": 0}}))
    else:
        state.unlink()
    alert = "private export indexes awaiting successful backup"

    def observe():
        data = {"read_errors": {}}
        watch.observe_retention(exports.parent, data)
        watch.save(exports.parent, data)
        status = json.loads((exports.parent / "status.json").read_bytes())
        return status["signals"].get(alert, 0)

    def interrupt():
        assert observe() == 0  # New uploads are still running.
        raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        retention.prune(exports, root, interrupt)
    assert observe() == 2

    def retry():
        assert observe() == 2  # Starting a retry is not evidence of recovery.
        return LocalObjectStore(tmp_path / "objects")

    assert retention.prune(exports, root, retry)["archived_now"] == 2
    assert observe() == 0


def test_backup_notice_survives_unreadable_state_and_clears_after_retry(lab, tmp_path, request):
    from scripts import collection_participation_watch as watch
    from scripts.collection_watch_desktop import deliver

    root, exports, _, d = lab
    directory = exports.parent
    objects = LocalObjectStore(tmp_path / "objects")
    previous_mask = os.umask(0o077)
    request.addfinalizer(lambda: os.umask(previous_mask))
    messages = []
    alert = "private export indexes awaiting successful backup"

    def observe():
        data = {"read_errors": {}}
        watch.observe_retention(directory, data)
        watch.save(directory, data)
        status = json.loads((directory / "status.json").read_bytes())
        deliver(tmp_path / "desktop", lambda: status, messages.append)
        return status

    def outage():
        raise OSError("private details")

    observe()
    retention.prune(exports, root, outage)
    status = observe()
    assert status["signals"][alert] == 2 and alert in messages[-1]
    assert d["proof"] not in str(status) and "private details" not in str(messages)
    assert observe()["event"] == status["event"] and len(messages) == 2
    state = exports / retention.STATE_FILE
    saved = state.read_bytes()
    state.write_bytes(b"{")
    unavailable = observe()
    assert unavailable["signals"][alert] == 2
    assert unavailable["signals"]["snapshot_archives read unavailable"] == 1
    assert unavailable["retention"]["bytes"] > 0
    state.write_text(json.dumps({"archived": [], "summary": {}}))
    assert observe()["signals"][alert] == 2
    state.write_bytes(saved)
    retention.prune(exports, root)  # No store is available to establish recovery.
    assert observe()["signals"][alert] == 2
    retention.prune(exports, root, lambda: objects)
    recovered = observe()
    assert alert not in recovered["signals"] and recovered["event"]["changes"][alert] == 0
    assert "snapshot_archives read unavailable" not in recovered["signals"]


def publish_download(root, student, digest, *, name="delivery.json"):
    current = root / "poet-training" / "current"
    current.mkdir(mode=0o700, exist_ok=True)
    path = current / (student + "-training.tar.gz")
    staged = current / "ready.tar.gz"
    data = json.dumps({"inputs": {"snapshot": digest}}).encode()
    with tarfile.open(staged, "w:gz") as archive:
        member = tarfile.TarInfo(name)
        member.size = len(data)
        archive.addfile(member, BytesIO(data))
    staged.chmod(0o600)
    staged.replace(path)
    return path


def test_current_training_downloads_pin_independent_snapshots_until_replaced(lab, tmp_path):
    root, exports, snapshots, d = lab
    objects = LocalObjectStore(tmp_path / "objects")
    # The daily map advanced but the two last successful builds are older.
    publish_download(root, "qwen", d["stale"])
    publish_download(root, "inkling", d["state_only"])
    preview = retention.prune(exports, root, dry_run=True)
    assert preview["removed"] == 0 and preview["kept_pinned"] == 4
    result = retention.prune(exports, root, lambda: objects)
    assert result["removed"] == 0 and result["kept_pinned"] == 4
    packed = objects.get(retention.ARCHIVE_PREFIX + d["stale"] + ".json.gz")
    assert sha256(gzip.decompress(packed)).hexdigest() == d["stale"]

    # Only one rebuild succeeds. The other student still needs the earlier input.
    publish_download(root, "qwen", d["recent"])
    result = retention.prune(exports, root, lambda: objects)
    assert result["removed"] == 1
    assert present(snapshots) == set(d.values()) - {d["stale"]}


def test_cleanup_waits_for_an_inflight_download_before_locking_exports(lab, monkeypatch, tmp_path):
    from concurrent.futures import ThreadPoolExecutor
    import fcntl
    import threading
    from scripts import collection_training_delivery as delivery

    root, exports, snapshots, d = lab
    objects = LocalObjectStore(tmp_path / "objects")
    outputs = root / "poet-training/current"
    outputs.mkdir()
    started = threading.Event()
    finish = threading.Event()
    real = fcntl.flock

    def build(*args):
        started.set()
        assert finish.wait(10)
        assert d["stale"] in present(snapshots)
        publish_download(root, "qwen", d["stale"])
        return True

    def lock(stream, operation):
        if Path(stream.name).name == ".training-refresh.lock" and started.is_set():
            # A slow build must leave the exporter free to advance.
            with (exports / ".lock").open("a") as writer:
                real(writer, fcntl.LOCK_EX | fcntl.LOCK_NB)
            finish.set()
        return real(stream, operation)

    monkeypatch.setattr(delivery, "_write_download", build)
    monkeypatch.setattr(fcntl, "flock", lock)
    with ThreadPoolExecutor(1) as pool:
        run = pool.submit(delivery.refresh, root, outputs / "qwen-training.tar.gz")
        try:
            assert started.wait(10)
            result = retention.prune(exports, root, lambda: objects)
        finally:
            finish.set()
        assert run.result()
    assert result["late_pins"] == 1 and d["stale"] in present(snapshots)
    assert gzip.decompress(objects.get(retention.ARCHIVE_PREFIX + d["stale"] + ".json.gz")) == (
        snapshots / (d["stale"] + ".json")).read_bytes()


def test_late_download_survives_an_interrupted_pass_and_replacement(lab, monkeypatch, tmp_path):
    root, exports, snapshots, d = lab
    objects = LocalObjectStore(tmp_path / "objects")
    real = retention._publication_lock

    def lock(directory):
        publish_download(root, "inkling", d["stale"])
        return real(directory)

    def interrupt():
        raise KeyboardInterrupt

    with monkeypatch.context() as m:
        m.setattr(retention, "_publication_lock", lock)
        with pytest.raises(KeyboardInterrupt):
            retention.prune(exports, root, interrupt)
    publish_download(root, "inkling", d["current"])
    result = retention.prune(exports, root, lambda: objects)
    assert result["removed"] == result["archive_errors"] == 0
    packed = objects.get(retention.ARCHIVE_PREFIX + d["stale"] + ".json.gz")
    assert gzip.decompress(packed) == (snapshots / (d["stale"] + ".json")).read_bytes()


def test_download_replaced_during_pin_scan_protects_new_snapshot(lab, monkeypatch):
    root, exports, snapshots, d = lab
    publish_download(root, "inkling", d["current"])
    real = retention._publication_lock

    def lock(directory):
        publish_download(root, "inkling", d["stale"])
        return real(directory)

    monkeypatch.setattr(retention, "_publication_lock", lock)
    result = retention.prune(exports, root)
    assert result["late_pins"] == 1 and result["removed"] == 1
    assert d["stale"] in present(snapshots)


@pytest.mark.parametrize("damage", ["gzip", "filename", "digest", "link", "short", "oversized"])
def test_invalid_published_download_keeps_fallback_indexes(lab, damage):
    root, exports, snapshots, d = lab
    path = publish_download(root, "qwen", None if damage == "digest" else d["stale"],
                            name="other.json" if damage == "filename" else "delivery.json")
    if damage == "gzip":
        path.write_bytes(b"broken")
    if damage == "link":
        target = path.rename(path.with_name("other.tar.gz"))
        path.symlink_to(target)
    if damage in ("short", "oversized"):
        # Valid JSON alone must not override a malformed tar size.
        member = tarfile.TarInfo("delivery.json")
        data = json.dumps({"inputs": {"snapshot": d["stale"]}}).encode()
        if damage == "oversized":
            data = data.ljust((4 << 20) + 1, b" ")
        member.size = len(data) + (damage == "short")
        path.write_bytes(gzip.compress(member.tobuf() + data))
    before = (exports / retention.STATE_FILE).read_bytes()
    with pytest.raises(retention.RetentionError, match="training download"):
        retention.prune(exports, root)
    assert present(snapshots) == set(d.values())
    assert (exports / retention.STATE_FILE).read_bytes() == before


def test_pin_written_after_the_scan_keeps_its_index(lab, monkeypatch):
    root, exports, snapshots, d = lab
    real = retention._publication_lock

    def lock(directory):
        # An operator publishes a proof naming an old index while the pass is running.
        (root / "pilot" / "paid" / "experiment-inputs" / "late.json").write_text(
            json.dumps({"snapshot": d["stale"]}))
        return real(directory)

    monkeypatch.setattr(retention, "_publication_lock", lock)
    summary = retention.prune(exports, root)
    assert summary["late_pins"] == 1 and summary["removed"] == 1
    assert d["stale"] in present(snapshots) and d["state_only"] not in present(snapshots)


def test_links_are_scanned_at_their_targets_and_never_lead_outside(lab, tmp_path):
    root, exports, snapshots, d = lab
    packet = root / "canary-packet" / "correction-inputs"
    packet.mkdir(parents=True)
    (packet / "proof.json").write_text(json.dumps({"snapshot": d["stale"]}))
    (root / "pilot" / "correction-inputs").symlink_to(packet)
    (root / "pilot" / "dangling").symlink_to(root / "missing")
    retention.prune(exports, root, dry_run=True)
    outside = tmp_path / "outside"
    outside.mkdir()
    (root / "pilot" / "elsewhere").symlink_to(outside)
    with pytest.raises(retention.RetentionError, match="outside the collection"):
        retention.prune(exports, root)
    assert present(snapshots) == set(d.values())
    (root / "pilot" / "elsewhere").unlink()
    retention.prune(exports, root)
    assert d["stale"] in present(snapshots) and d["state_only"] not in present(snapshots)


def test_watch_checks_distinct_download_sources_until_verified_restore(lab, tmp_path):
    from scripts import collection_participation_watch as watch

    root, exports, snapshots, d = lab
    objects = LocalObjectStore(tmp_path / "objects")
    digest = d["stale"]
    target = snapshots / (digest + ".json")
    target.chmod(0o600)
    for student in ("inkling", "qwen"):
        publish_download(root, student, digest)
    alert = "unverified training download sources"

    def observe():
        data = {"read_errors": {}}
        watch.observe_retention(exports.parent, data)
        watch.save(exports.parent, data)
        status = json.loads((exports.parent / "status.json").read_bytes())
        assert digest not in str(status)
        return status

    retention.archive(objects, target, digest)
    assert observe()["training_sources"] == {"checked": 1, "invalid": 0}
    target.unlink()
    assert observe()["signals"][alert] == 1
    broken = publish_download(root, "qwen", digest)
    broken.write_bytes(b"truncated")
    unreadable = observe()
    assert unreadable["signals"][alert] == unreadable["signals"]["training_sources read unavailable"] == 1
    publish_download(root, "qwen", digest)
    target.write_bytes(b"wrong bytes")
    target.chmod(0o600)
    assert observe()["signals"][alert] == 1
    target.unlink()
    assert retention.restore(objects, exports, digest)
    assert observe()["event"]["changes"][alert] == 0


def test_watch_alerts_when_snapshots_outgrow_the_bound(tmp_path, monkeypatch):
    from scripts import collection_participation_watch as watch

    assert watch.retention_snapshot(tmp_path) is None
    snapshots = tmp_path / "exports" / "snapshots"
    snapshots.mkdir(parents=True)
    (snapshots / ("a" * 64 + ".json")).write_bytes(b"x" * 100)
    observed = watch.retention_snapshot(tmp_path)
    assert observed == {"indexes": 1, "bytes": 100, "largest_index_bytes": 100}
    assert watch.RETENTION_ALERT not in watch.notices({"retention": observed})
    assert watch.INDEX_SIZE_ALERT not in watch.notices({"retention": observed})
    monkeypatch.setattr(watch.export_index, "MAX_INDEX_BYTES", 132)
    assert watch.notices({"retention": observed})[watch.INDEX_SIZE_ALERT] is True
    monkeypatch.setattr(watch, "RETENTION_BYTES", 99)
    assert watch.notices({"retention": observed})[watch.RETENTION_ALERT] is True


def test_retention_units_share_the_release_lock_and_run_hourly():
    units = Path(__file__).resolve().parents[2] / "deploy"
    service = (units / "leadpoet-collection-snapshot-retention.service").read_text()
    assert "scripts.collection_snapshot_retention" in service and "--apply" in service
    assert "--shared" in service and "gateway-restart.lock" in service and "SuccessExitStatus=75" in service
    assert "OnUnitInactiveSec=1h" in (units / "leadpoet-collection-snapshot-retention.timer").read_text()

def test_archived_export_verification_bounds_expansion_and_requires_complete_stream(monkeypatch):
    import gzip
    import hashlib

    source = b"good" * 256
    packed = gzip.compress(source)
    monkeypatch.setattr(retention.export_index, "CHUNK_BYTES", 37)
    monkeypatch.setattr(retention.export_index, "MAX_INDEX_BYTES", len(source))
    assert retention._archived_digest(packed) == hashlib.sha256(source).hexdigest()
    for bad in (packed[:-4], gzip.compress(source + b"!")):
        with pytest.raises(retention.RetentionError, match="incomplete or too large"):
            retention._archived_digest(bad)
