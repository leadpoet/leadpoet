"""Optional post-call audits for validated synthetic Mini offers on a single worker host."""
from __future__ import annotations

from contextlib import contextmanager
from functools import lru_cache
from hashlib import sha256
import json
import logging
import os
from pathlib import Path
import re
import secrets
import sqlite3
import time
import threading

SETTING = "LAB_ARENA_SYNTHETIC_AUDIT_REVISION"
ALLOW = "LAB_ARENA_SYNTHETIC_AUDIT_SETTINGS"
WARMUP = 20
WINDOW = 3600
_LOG = logging.getLogger(__name__)


def synthetic_policy(offers, experiment):
    """Called only after load_experiment verified the program, route and training partition."""
    from lab_arena.collection_programs import INKLING_STUDENT

    revision = os.environ.get(SETTING, "")
    if not re.fullmatch("[0-9a-f]{64}", revision):
        return None
    allowed = os.environ.get(ALLOW, "").split(",")
    if (not all(re.fullmatch("sha256:[0-9a-f]{64}", item) for item in allowed)
            or experiment.settings_hash not in allowed or not hasattr(os, "geteuid")):
        return None
    raw = experiment.raw
    program = raw.get("program") or {}
    if (raw.get("mode") != "live" or program.get("collection") != "C3"
            or program.get("sandbox") not in ("P7", "P8", "P9", "P10")
            or "route_parent" in raw or "provenance_sha256" in raw
            or [a.get("model") for a in raw.get("arms", [])] != [INKLING_STUDENT]):
        return None
    return Policy(offers.parent / ".synthetic-audits", experiment.batch_id, revision, experiment.settings_hash)


class Policy:
    def __init__(self, directory, batch, revision, settings):
        self.settings = settings
        self.directory = Path(directory)
        self.batch = batch
        self.revision = revision

    def bind(self, job, envelope, route):
        from lab_arena.collection_programs import INKLING_STUDENT

        if (not job.get("job_id") or job.get("batch_id") != self.batch or job.get("mode") != "live"
                or job.get("model") != INKLING_STUDENT
                or not envelope.startswith("lov1.") or not route or not all(route)):
            return None
        # No request IDs, credentials, payloads or raw generation IDs on disk.
        key = sha256(envelope.encode()).hexdigest()
        config = sha256(json.dumps([self.revision, route]).encode()).hexdigest()
        return KeyAudit(self.directory, key, config, self.settings, self.revision, job["job_id"])


_LOCAL_WRITER = threading.Lock()


@lru_cache(maxsize=1)
def _database(path, pid, inode):
    # Retain the WAL across calls on one host. All use is serialized by _LOCAL_WRITER.
    db = sqlite3.connect(path, timeout=0.1, check_same_thread=False)
    db.execute("PRAGMA journal_mode=WAL")
    db.execute("PRAGMA synchronous=FULL")
    return db


@contextmanager
def _writer(directory):
    # Serialize local writers before SQLite opens its journal. No network work here.
    import fcntl

    fd = os.open(directory / "writer.lock", os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o600)
    try:
        stop = time.monotonic() + 0.5
        while True:
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except BlockingIOError:
                if time.monotonic() >= stop:
                    raise TimeoutError("audit writer busy")
                time.sleep(0.002)
        yield
    finally:
        os.close(fd)


class KeyAudit:
    """Serialize short state updates only. A reset invalidates all outstanding clean replies."""
    def __init__(self, directory, key, config, settings, revision, job_id):
        self.job_id = job_id
        self.settings, self.revision = settings, revision
        self.directory, self.key, self.config = directory, key, config

    def _state(self, event, ticket=None, generation=None):
        try:
            self.directory.mkdir(mode=0o700, exist_ok=True)
            info = self.directory.lstat()
            if (self.directory.is_symlink() or info.st_uid != os.geteuid()
                    or info.st_mode & 0o077):
                return None
            if (self.directory / "force-full").exists():
                return None
            path = self.directory / "coverage.sqlite3"
            if path.is_symlink():
                return None
            if not path.exists():
                path.touch(mode=0o600)
            info = path.lstat()
            if not path.is_file() or info.st_uid != os.geteuid() or info.st_mode & 0o077:
                return None
            with _LOCAL_WRITER, _writer(self.directory), _database(path, os.getpid(), info.st_ino) as db:
                db.execute("BEGIN IMMEDIATE")
                if (self.directory / "force-full").exists():
                    return None
                db.execute("CREATE TABLE IF NOT EXISTS coverage (key TEXT PRIMARY KEY, "
                           "config TEXT, token TEXT, expires INTEGER, clean TEXT)")
                row = db.execute("SELECT config,token,expires,clean FROM coverage WHERE key=?",
                                 (self.key,)).fetchone()
                now = int(time.time())
                if event == "clean" and (not row or row[1] != ticket):
                    return None
                if (event == "reset" or not row or row[0] != self.config
                        or not now < row[2] <= now + WINDOW):
                    token, expires, clean = secrets.token_hex(16), now + WINDOW, []
                else:
                    _, token, expires, encoded = row
                    clean = json.loads(encoded)
                    if (not isinstance(clean, list) or len(clean) > WARMUP
                            or not all(isinstance(v, str) and re.fullmatch("[a-f0-9]{64}", v) for v in clean)
                            or len(set(clean)) != len(clean)):
                        raise ValueError("invalid audit state")
                    if event == "select":
                        selected = len(clean) < WARMUP or secrets.randbelow(20) == 0
                        return self._record(db, token, selected)
                    if len(clean) == WARMUP:
                        return None
                    fingerprint = sha256(generation.encode()).hexdigest()
                    if fingerprint in clean:
                        return None
                    clean.append(fingerprint)
                db.execute("INSERT OR REPLACE INTO coverage VALUES (?,?,?,?,?)",
                           (self.key, self.config, token, expires, json.dumps(clean)))
                return self._record(db, token, True) if event == "select" else None
        except (OSError, sqlite3.Error, ValueError, TypeError, AttributeError) as exc:
            # A failed reset must not silently leave a warm key active after recovery.
            if event == "clean" or (event == "select" and isinstance(exc, TimeoutError)):
                return None  # Losing a proof or checking an extra call cannot increase coverage.
            try:
                (self.directory / "force-full").touch(mode=0o600)
            except OSError:
                _LOG.error("unable to persist full-check override")
            _LOG.warning("synthetic audit state unavailable (%s), using full checks", type(exc).__name__)
            return None

    def _record(self, db, token, selected):
        # Never skip a read unless its decision commits with the coverage counters.
        db.execute("CREATE TABLE IF NOT EXISTS decisions (job TEXT, settings TEXT, revision TEXT, "
                   "selected INTEGER, sampled_out INTEGER, PRIMARY KEY(job, settings, revision))")
        db.execute("INSERT INTO decisions VALUES (?,?,?,?,?) ON CONFLICT(job,settings,revision) "
                   "DO UPDATE SET selected=selected+excluded.selected, "
                   "sampled_out=sampled_out+excluded.sampled_out",
                   (self.job_id, self.settings, self.revision, int(selected), int(not selected)))
        return selected, token

    def select(self):
        return self._state("select") or (True, None)

    def clean(self, token, generation):
        if token is not None:
            self._state("clean", token, generation)

    def reset(self):
        self._state("reset")
