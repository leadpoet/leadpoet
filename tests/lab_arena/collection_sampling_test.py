"""Opt-in synthetic coverage and receipt-bound enforcement."""
from concurrent.futures import ThreadPoolExecutor
import os
import sqlite3
from types import SimpleNamespace

import pytest

from lab_arena import collection_logging as checks, collection_sampling as sampling
from lab_arena import collection_programs as programs
from lab_arena.collection_broker import CollectionBroker
from lead_order_vault import privacy
from scripts.collection_program_schedule import _pack
from tests.lab_arena.collection_logging_test import watch

pytestmark = pytest.mark.skipif(not hasattr(os, "geteuid"), reason="Linux worker state")
MODEL = programs.INKLING_STUDENT
REV = "a" * 64
SETTINGS = "sha256:" + "b" * 64
JOB = dict(job_id="job", batch_id="pool-test", mode="live", model=MODEL)
ROUTE = ("route", "version", "provider")


@pytest.fixture
def key(tmp_path, monkeypatch):
    monkeypatch.setattr(sampling.secrets, "randbelow", lambda n: n - 1)
    return sampling.Policy(tmp_path / "state", "pool-test", REV, SETTINGS).bind(
        JOB, "lov1.test", ROUTE)


def warm(key, start=0):
    for i in range(start, 20):
        selected, ticket = key.select()
        assert selected and ticket
        key.clean(ticket, str(i))


def test_exact_settings_and_scope(monkeypatch, tmp_path):
    raw = _pack(programs.program("C3", "P8", "base"), [{"scenario_id": f"P8-s{programs.BAND}"}],
                (MODEL,), {MODEL: 15000})
    spec = SimpleNamespace(raw=raw, batch_id="pool-test", settings_hash=SETTINGS)
    policy = lambda: sampling.synthetic_policy(tmp_path / "offers", spec)
    monkeypatch.delenv(sampling.SETTING, raising=False)
    assert policy() is None
    monkeypatch.setenv(sampling.SETTING, REV)
    for bad in ("", "sha256:" + "c" * 64, SETTINGS + ",*"):
        monkeypatch.setenv(sampling.ALLOW, bad)
        assert policy() is None
    monkeypatch.setenv(sampling.ALLOW, SETTINGS)
    assert policy().bind(JOB, "lov1.key", ROUTE)
    assert not policy().bind(JOB, "plain", ROUTE)
    for field in ("batch_id", "mode", "model"):
        assert not policy().bind({**JOB, field: "other"}, "lov1.key", ROUTE)
    for change in (dict(mode="pilot"), dict(program={}), dict(provenance_sha256="x"),
                   dict(arms=[dict(model="teacher")])):
        spec.raw = {**raw, **change}
        assert policy() is None


def test_shared_unique_proofs_rotation_and_expiry(key, monkeypatch):
    other = sampling.Policy(key.directory, "pool-test", REV, SETTINGS)
    peer = other.bind(JOB, "lov1.test", ROUTE)
    ticket = key.select()[1]
    with ThreadPoolExecutor(4) as pool:
        list(pool.map(lambda i: peer.clean(ticket, str(i % 19)), range(38)))
    assert key.select()[0]
    key.clean(ticket, "19")
    assert not peer.select()[0]
    assert other.bind(JOB, "lov1.new", ROUTE).select()[0]
    assert other.bind(JOB, "lov1.test", ("new",)).select()[0]
    assert key.select()[0]
    warm(key)
    now = sampling.time.time()
    monkeypatch.setattr(sampling.time, "time", lambda: now + sampling.WINDOW + 1)
    assert peer.select()[0]


def test_broker_selection_and_persistent_counts(key, monkeypatch):
    reads = []
    def read(*args, **kwargs):
        reads.append(args[2])
        return privacy.CLEAN
    monkeypatch.setattr(checks, "stored_content", read)
    draws = iter(range(20))
    monkeypatch.setattr(sampling.secrets, "randbelow", lambda n: next(draws))
    w, _, _ = watch()
    for i in range(40):
        CollectionBroker._queue_logging_read(w, "r", str(i), None, "lov1.test", object(),
                                             audit=key, eligible=True)
        w.settle()
    assert reads == list(map(str, range(21)))
    assert (w.audited, w.sampled_out, w.unchecked) == (21, 19, 0)
    with sqlite3.connect(key.directory / "coverage.sqlite3") as db:
        assert db.execute("SELECT * FROM decisions").fetchall() == [("job", SETTINGS, REV, 21, 19)]


@pytest.mark.parametrize("verdict", [privacy.UNKNOWN, privacy.PENDING, checks._BUSY, privacy.STORED])
def test_anomaly_invalidates_outstanding_tickets(key, monkeypatch, verdict):
    warm(key)
    _, old = key.select()
    monkeypatch.setattr(sampling.secrets, "randbelow", lambda n: 0)
    w, _, findings = watch()
    w.add("r", "g", lambda: verdict, audit=key, eligible=True)
    if verdict == privacy.STORED:
        with pytest.raises(checks.PromptStored):
            w.settle()
        assert findings == [("r", "g")]
    else:
        w.settle()
        assert w.unchecked == 1
    monkeypatch.setattr(sampling.secrets, "randbelow", lambda n: 19)
    for i in range(20):
        key.clean(old, str(i))
    assert key.select()[0] and key.select()[1] != old


def test_strict_and_unattributed(key):
    warm(key)
    w, _, _ = watch(strict=True)
    w.add("r", "g", lambda: privacy.STORED, audit=key, eligible=True)
    with pytest.raises(checks.PromptStored):
        w.settle()
    assert w.sampled_out == 0
    warm(key)
    w, _, _ = watch()
    w.add("r", None, None, audit=key)
    assert w.unchecked == 1 and key.select()[0]


def test_failed_reset_latches_full_checks(key):
    warm(key)
    with sqlite3.connect(key.directory / "coverage.sqlite3") as db:
        db.execute("BEGIN IMMEDIATE")
        key.reset()
    assert key.select() == (True, None)


def test_unsafe_state(key, tmp_path):
    key.directory.mkdir(mode=0o700)
    path = key.directory / "coverage.sqlite3"
    path.symlink_to(tmp_path / "foreign")
    assert key.select() == (True, None)
    assert not path.exists()
