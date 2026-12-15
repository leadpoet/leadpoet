r"""Keep the private export index directory bounded.

The exporter publishes a complete, content-addressed index on every tick (about 150 MB
every few minutes) and never removed the older ones. Readers use the current pointer,
and a few private inputs pin an older index by digest: pass-rate selection and
frontier-effort proofs, training freezes, published training downloads and daily case maps.

Each pass keeps the current index, every index that was current within KEEP_SECONDS and
every index whose digest appears in any private JSON file under the collection root. The
exporter refreshes the current index's time on every tick, so an index's time is when it
was last current. Before each delete batch the pass rescans files changed since its scan
began, under the exporter's lock. It then archives each pinned index once, gzipped, to the
versioned, delete-denied Arena bucket at collection/export-snapshots/<digest>.json.gz.
Pinned indexes also stay on disk, because workers verify selection proofs against them.

To restore a missing archived index from the watch runner, add --restore SHA256 to
the preview command below. Use the 64 lowercase hex digits from the original proof.
Restore verifies the complete archive before installing the private file. It never
replaces an existing index, changes current.json or runs cleanup.

``leadpoet-collection-snapshot-retention.timer`` starts one hour after the previous pass finishes. Preview a pass
from the watch runner (the default changes nothing):

    python -m scripts.collection_snapshot_retention \
        --environment-file ~/.config/leadpoet/gateway.env \
        --state-directory ~/.local/share/leadpoet/collection/watch
"""
from __future__ import annotations

import argparse
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from contextlib import contextmanager, nullcontext
import fcntl
import gzip
import io
import hashlib
from itertools import islice
import json
import os
from pathlib import Path
import re
import stat
import tempfile
import time
import zlib

from scripts import collection_export_index as export_index
from scripts.collection_review import open_bounded_file, read_file
from scripts import collection_training_delivery as delivery

ARCHIVE_PREFIX = "collection/export-snapshots/"
# Pins are written within minutes of reading the current pointer, and a training freeze
# rereads its index while it runs. Three hours covers both with a wide margin.
KEEP_SECONDS = 3 * 3600
# DEFLATE headers can make incompressible data slightly larger than the original.
_GZIP_OVERHEAD = 1 << 20
# Release the exporter's lock between batches so a long first pass never stalls a tick.
DELETE_BATCH = 256
# Overlap cold file reads without queuing millions of paths or individual futures.
_SCAN_READERS = 8
_SCAN_BATCH = 512
STATE_FILE = "snapshot-retention.json"
_RETENTION_LOCK = ".retention.lock"
_CHUNK = 16 << 20
# File change times use a coarse kernel clock; rescan anything this close to the scan start.
_CLOCK_MARGIN = 2.0
_DIGEST = re.compile(r"[0-9a-f]{64}")
_TOKEN = re.compile(rb"[0-9a-f]{64}")


class RetentionError(Exception):
    """Retention could not verify the current index or the pins for a batch."""


def _snapshots(snapshots):
    found = {}
    with os.scandir(snapshots) as entries:
        for entry in entries:
            name = entry.name
            if name.endswith(".json") and _DIGEST.fullmatch(name[:-5]) and entry.is_file(follow_symlinks=False):
                found[name[:-5]] = entry.stat(follow_symlinks=False)
    return found


def _walk_error(error):
    raise RetentionError("could not list a private directory") from error


def _check_link(root, path):
    # The walk does not follow links. A link inside the root is scanned at its target.
    target = os.path.realpath(path)
    if os.path.exists(target) and os.path.commonpath([root, target]) != root:
        raise RetentionError("a private link leads outside the collection directory")


def _tokens(path):
    tail = b""
    with path.open("rb") as stream:
        while block := stream.read(_CHUNK):
            data = tail + block
            yield from _TOKEN.findall(data)
            tail = data[-63:]


def _file_batches(root, skip):
    for top, dirs, names in os.walk(root, onerror=_walk_error):
        kept = []
        for d in dirs:
            path = os.path.join(top, d)
            if path in skip:
                continue
            if os.path.islink(path):
                _check_link(root, path)
                continue
            kept.append(d)
        dirs[:] = kept
        files = (name for name in names if name.endswith(".json"))
        while batch := list(islice(files, _SCAN_BATCH)):
            yield top, batch


def _scan_files(root, candidates, skip, since, top, names):
    hits = set()
    counts = {"scanned_files": 0, "scanned_bytes": 0}
    for name in names:
        path = os.path.join(top, name)
        if path in skip:
            continue
        try:
            info = os.lstat(path)
            if stat.S_ISLNK(info.st_mode):
                _check_link(root, path)
                continue
            if not stat.S_ISREG(info.st_mode) or (since is not None and info.st_ctime < since):
                continue
            for token in _tokens(Path(path)):
                digest = token.decode()
                if digest in candidates:
                    hits.add(digest)
        except FileNotFoundError:
            continue
        except OSError as exc:
            raise RetentionError("could not read a private JSON file") from exc
        counts["scanned_files"] += 1
        counts["scanned_bytes"] += info.st_size
    return hits, counts


def referenced(root, candidates, skip, *, since=None):
    """Read every private JSON file except skip, optionally limiting reads by ctime.

    Readers have no side effects. Every result must succeed before the caller
    can remove an index. A late pass still runs under the publication lock.
    """
    root = os.path.realpath(root)
    skip = {os.path.realpath(path) for path in skip}
    hits = set()
    counts = {"scanned_files": 0, "scanned_bytes": 0}

    def collect(result):
        found, scanned = result
        hits.update(found)
        for key in counts:
            counts[key] += scanned[key]

    batches = _file_batches(root, skip)
    if since is not None:
        # The locked rescan mostly stats warm files. Dispatching those reads
        # to multiple threads takes longer and delays the export writer.
        for top, names in batches:
            collect(_scan_files(root, candidates, skip, since, top, names))
    else:
        with ThreadPoolExecutor(max_workers=_SCAN_READERS) as pool:
            pending = set()
            for top, names in batches:
                pending.add(pool.submit(_scan_files, root, candidates, skip, since, top, names))
                if len(pending) == _SCAN_READERS:
                    done, pending = wait(pending, return_when=FIRST_COMPLETED)
                    for future in done:
                        collect(future.result())
            for future in pending:
                collect(future.result())
    # Check both headers last, even in the locked rescan. Each student can keep
    # its previous download after the daily case map has moved on.
    try:
        hits.update(candidates.intersection(delivery.published_snapshots(root)))
    except ValueError as exc:
        raise RetentionError("could not verify a published training download") from exc
    return hits, counts


def _archived_digest(packed, output=None):
    """Verify the complete gzip stream, optionally staging the bounded plaintext."""
    checksum = hashlib.sha256()
    total = 0
    with gzip.GzipFile(fileobj=io.BytesIO(packed)) as stream:
        while True:
            try:
                chunk = stream.read(min(export_index.CHUNK_BYTES, export_index.MAX_INDEX_BYTES - total + 1))
            except (EOFError, OSError, zlib.error) as exc:
                raise RetentionError("archived export index is incomplete or too large") from exc
            if not chunk:
                break
            total += len(chunk)
            if total > export_index.MAX_INDEX_BYTES:
                raise RetentionError("archived export index is incomplete or too large")
            checksum.update(chunk)
            if output is not None:
                output.write(chunk)
    if not total:
        raise RetentionError("archived export index is empty")
    return checksum.hexdigest()


def _index_digest(path, output=None, *, private=False):
    """Stream at most the size at open plus one byte, optionally into an archive."""
    checksum = hashlib.sha256()
    with open_bounded_file(path, maximum=export_index.MAX_INDEX_BYTES, private=private) as (stream, remaining):
        while chunk := stream.read(min(export_index.CHUNK_BYTES, remaining + 1)):
            remaining -= len(chunk)
            if remaining < 0:
                raise RetentionError("private export index changed on disk")
            checksum.update(chunk)
            if output is not None:
                output.write(chunk)
        if remaining:
            raise RetentionError("private export index changed on disk")
    return checksum.hexdigest()


def training_source_status(directory):
    """Check each distinct source once, even when both students share it."""
    sources = delivery.published_snapshots(directory.parent)
    if not sources:
        return None
    invalid = 0
    for digest in sources:
        path = directory / "exports" / "snapshots" / (digest + ".json")
        try:
            invalid += _index_digest(path, private=True) != digest
        except (OSError, ValueError, RetentionError):
            invalid += 1
    return {"checked": len(sources), "invalid": invalid}


def _read_archive(objects, digest):
    if not isinstance(digest, str) or not _DIGEST.fullmatch(digest):
        raise RetentionError("invalid export index digest")
    key = ARCHIVE_PREFIX + digest + ".json.gz"
    return key, objects.get_optional_bounded(key, export_index.MAX_INDEX_BYTES + _GZIP_OVERHEAD)


def archive(objects, path, digest):
    """Store one pinned index once under its digest; return its object key."""
    key, existing = _read_archive(objects, digest)
    if existing is not None:
        if _archived_digest(existing) != digest:
            raise RetentionError("archived export index differs from its digest")
        return key
    packed_stream = io.BytesIO()
    with gzip.GzipFile(fileobj=packed_stream, mode="wb", compresslevel=6, mtime=0) as output:
        if _index_digest(path, output) != digest:
            raise RetentionError("private export index changed on disk")
    packed = packed_stream.getvalue()
    objects.put(key, packed)
    if objects.get_bounded(key, len(packed)) != packed:
        raise RetentionError("archived export index could not be read back")
    return key


def _read_state(directory):
    """Legacy state contains only the archive cache. An unreadable file may hide retries."""
    try:
        state = json.loads(read_file(directory / STATE_FILE, private=False))
    except FileNotFoundError:
        return {}
    except (OSError, ValueError) as exc:
        raise RetentionError("could not read snapshot retention state") from exc
    if not isinstance(state, dict) or not {"archived", "pending_archives"}.intersection(state):
        raise RetentionError("invalid snapshot retention state")
    for field in ("archived", "pending_archives"):
        values = state.get(field, [])
        if not isinstance(values, list) or any(not isinstance(v, str) or not _DIGEST.fullmatch(v) for v in values):
            raise RetentionError("invalid snapshot retention digests")
    if "summary" in state:
        summary = state["summary"]
        if (not isinstance(summary, dict) or type(summary.get("archive_errors")) is not int
                or summary["archive_errors"] < 0):
            raise RetentionError("invalid snapshot retention summary")
        # A checkpoint can add obligations to the last completed pass, never drop them.
        count = summary.get("pending_archives", 0)
        if type(count) is not int or not 0 <= count <= len(set(state.get("pending_archives", ()))):
            raise RetentionError("incomplete snapshot retention state")
    return state


def archive_status(directory):
    """Return counts only. A checkpoint left by a stopped writer needs attention."""
    state = _read_state(directory)
    pending = len(state.get("pending_archives", ()))
    if not pending and "summary" not in state:
        return None
    errors = state.get("summary", {}).get("archive_errors", 0)
    if pending > errors:
        with (directory / _RETENTION_LOCK).open("rb") as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_SH | fcntl.LOCK_NB)
            except BlockingIOError:
                return {"pending": pending, "errors": errors, "in_progress": True}
            # The writer may have finished between the first read and the lock.
            state = _read_state(directory)
            pending = len(state["pending_archives"])
            errors = max(pending, state.get("summary", {}).get("archive_errors", 0))
    return {"pending": pending, "errors": errors}


def _sync_directory(directory):
    fd = os.open(directory, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _write_state(directory, state):
    with tempfile.NamedTemporaryFile("w", dir=directory, delete=False) as stream:
        try:
            json.dump(state, stream, sort_keys=True)
            stream.flush()
            os.fsync(stream.fileno())
            os.replace(stream.name, directory / STATE_FILE)
        finally:
            Path(stream.name).unlink(missing_ok=True)
    _sync_directory(directory)


def _current(directory):
    """Identify the pointer and its exact target without following symbolic links."""
    try:
        with open_bounded_file(directory / "current.json", maximum=1024, private=False) as (stream, size):
            digest = json.loads(stream.read(size + 1))["snapshot"]
    except (OSError, TypeError, ValueError, KeyError) as exc:
        raise RetentionError("invalid current export pointer") from exc
    if not isinstance(digest, str) or not _DIGEST.fullmatch(digest):
        raise RetentionError("invalid current export pointer")
    try:
        info = (directory / "snapshots" / (digest + ".json")).lstat()
    except FileNotFoundError as exc:
        raise RetentionError("current export snapshot is missing") from exc
    except OSError as exc:
        raise RetentionError("could not stat current export snapshot") from exc
    if not stat.S_ISREG(info.st_mode):
        raise RetentionError("current export snapshot is not a regular file")
    if not info.st_size:
        raise RetentionError("current export snapshot is empty")
    return digest, (info.st_dev, info.st_ino, info.st_size, info.st_ctime_ns)


@contextmanager
def _verified_publication(directory, dry_run, verified):
    """Hash once outside the lock. If publication raced the read, verify its replacement."""
    for _ in range(3):
        target = _current(directory)
        if target != verified:
            digest, _ = target
            path = directory / "snapshots" / (digest + ".json")
            try:
                if _index_digest(path) != digest:
                    raise RetentionError("current export snapshot differs from its digest")
            except (ValueError, OSError) as exc:
                raise RetentionError("could not verify current export snapshot") from exc
        with nullcontext() if dry_run else _publication_lock(directory):
            if _current(directory) == target:
                yield target
                return
    raise RetentionError("current export snapshot kept changing")


@contextmanager
def _publication_lock(directory):
    # observe() holds this lock while it reads the current index and publishes the next.
    with (directory / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        yield


def restore(objects, directory, digest):
    """Install a verified missing index without replacing files or moving current.json."""
    _, packed = _read_archive(objects, digest)
    if packed is None:
        raise RetentionError("export index archive not found")
    snapshots = directory / "snapshots"
    if directory.is_symlink() or snapshots.is_symlink():
        raise RetentionError("invalid export snapshot directory")
    snapshots.mkdir(mode=0o700, parents=True, exist_ok=True)
    target = snapshots / (digest + ".json")
    with tempfile.NamedTemporaryFile(dir=snapshots) as staged:
        if _archived_digest(packed, staged) != digest:
            raise RetentionError("archived export index differs from its digest")
        staged.flush()
        os.fsync(staged.fileno())
        # Keep the network read and decompression outside the exporter's lock.
        with _publication_lock(directory):
            try:
                os.link(staged.name, target)
            except FileExistsError:
                try:
                    matches = export_index.matches_index_file(target, staged)
                except (OSError, ValueError) as exc:
                    raise RetentionError("could not verify existing export index") from exc
                if not matches:
                    raise RetentionError("existing export index differs from archive")
                return False
            # Persist the new name as well as the staged file's contents.
            _sync_directory(snapshots)
    return True


def prune(directory, scan_root, archive_store=None, *, now=None, dry_run=False, keep_seconds=KEEP_SECONDS):
    """One retention pass over directory/snapshots. archive_store is a zero-argument factory."""
    directory = Path(directory)
    if not (directory / "current.json").is_file():
        return {"skipped": "no_current_index"}
    # Serialize state writers without holding the exporter's lock during scans or uploads.
    with nullcontext() if dry_run else (directory / _RETENTION_LOCK).open("a") as lock:
        if lock is not None:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as exc:
                raise RetentionError("snapshot retention already running") from exc
        return _prune(directory, scan_root, archive_store, now, dry_run, keep_seconds)


def _prune(directory, scan_root, archive_store, now, dry_run, keep_seconds):
    started = time.monotonic()
    snapshots = directory / "snapshots"
    state = _read_state(directory)
    now = time.time() if now is None else now
    skip = (snapshots, directory / STATE_FILE)
    current, _ = _current(directory)
    listing = _snapshots(snapshots)
    old = {d for d, info in listing.items() if d != current and now - info.st_mtime >= keep_seconds}
    scan_started = time.time() - _CLOCK_MARGIN
    pins, counts = referenced(scan_root, old, skip)
    pending = set(state.get("pending_archives", ()))
    archived = (set(state.get("archived", ())) & listing.keys()) - pending
    pins.update(pending & old)

    def checkpoint(found):
        # A later report or download can supersede the sole reference while
        # storage is unavailable. Record the obligation before any delete or PUT.
        if not dry_run and found - archived - pending:
            pending.update(found - archived)
            _write_state(directory, dict(state, pending_archives=sorted(pending)))

    checkpoint(pins)
    summary = dict(counts, dry_run=dry_run, indexes=len(listing), kept_recent=len(listing) - len(old),
                   kept_pinned=len(pins), late_pins=0, removed=0, freed_bytes=0, archived_now=0,
                   archive_errors=0)
    doomed = sorted(old - pins)
    removed = set()
    verified = None
    for start in range(0, len(doomed), DELETE_BATCH):
        batch = set(doomed[start:start + DELETE_BATCH])
        # Let a refresh finish first, without holding the exporter lock. Its
        # header can pin an old source that had no reference during the scan.
        downloads = nullcontext() if dry_run else delivery.publication_lock(delivery.current_directory(scan_root))
        with downloads, _verified_publication(directory, dry_run, verified) as verified:
            current, _ = verified
            # A pin written since the scan began keeps its index.
            late, _ = referenced(scan_root, batch, skip, since=scan_started)
            checkpoint(late)
            pins |= late
            summary["late_pins"] += len(late)
            if _current(directory) != verified:
                raise RetentionError("current export snapshot changed during the pin scan")
            for digest in sorted(batch - late):
                path = snapshots / (digest + ".json")
                try:
                    info = path.lstat()
                except FileNotFoundError:
                    continue
                # An index current again since the listing has a fresh time.
                if digest == current or now - info.st_mtime < keep_seconds:
                    continue
                if not dry_run:
                    path.unlink()
                removed.add(digest)
                summary["removed"] += 1
                summary["freed_bytes"] += info.st_size
    summary["kept_pinned"] = len(pins)
    archived -= removed
    store = None
    for digest in sorted(pending):
        if dry_run or archive_store is None:
            break
        try:
            store = store or archive_store()
            archive(store, snapshots / (digest + ".json"), digest)
        except Exception as exc:  # The pinned index stays on disk; the next pass retries.
            summary["last_archive_error"] = type(exc).__name__
            continue
        archived.add(digest)
        pending.remove(digest)
        summary["archived_now"] += 1
    if not dry_run:
        summary["archive_errors"] = len(pending)
    summary["pending_archives"] = len(pending)
    summary["archived_total"] = len(archived)
    summary["seconds"] = round(time.monotonic() - started, 1)
    if not dry_run:
        _write_state(directory, {"archived": sorted(archived), "pending_archives": sorted(pending),
                                 "last_run": now, "summary": summary})
    return summary


def object_store_factory(env):
    def build():
        from lab_arena.service import S3ObjectStore

        return S3ObjectStore(env["LAB_ARENA_BUCKET"], prefix=env.get("LAB_ARENA_OBJECT_PREFIX", ""))
    return build


def main(argv=None):
    from scripts.lab_arena_restart_claim_guard import _read_scoped_environment

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--environment-file", type=Path, required=True)
    parser.add_argument("--state-directory", type=Path, required=True)
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--apply", action="store_true", help="remove unpinned indexes and archive pinned ones")
    action.add_argument("--restore", metavar="SHA256", help="verify and restore one archived index without pruning")
    args = parser.parse_args(argv)
    os.umask(0o077)
    env = _read_scoped_environment(args.environment_file)
    state = args.state_directory
    store = object_store_factory(env)
    if args.restore is not None:
        restored = restore(store(), state / "exports", args.restore)
        print(json.dumps({"snapshot": args.restore, "restored": restored}), flush=True)
        return 0
    summary = prune(state / "exports", state.parent, store, dry_run=not args.apply)
    print(json.dumps({"snapshot_retention": summary}, sort_keys=True), flush=True)
    return 1 if summary.get("archive_errors") else 0


if __name__ == "__main__":
    raise SystemExit(main())
