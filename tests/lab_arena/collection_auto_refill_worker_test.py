"""Gateway shards ask the database for an owner-approved refill at most once a minute."""

from concurrent.futures import ThreadPoolExecutor
import json
import time
from types import SimpleNamespace

from lab_arena.store import ArenaStoreError
from scripts import run_locked_collection as worker


def database(answer, calls, *, delay=0.0):
    def rpc(name, args):
        assert (name, args) == ("collection_auto_refill_v1", {})
        calls.append(name)
        time.sleep(delay)
        if isinstance(answer, Exception):
            raise answer
        return answer

    return SimpleNamespace(rpc=rpc)


def test_one_visit_per_minute_across_shards(tmp_path, capsys):
    calls = []
    db = database({"status": "refilled", "scope_sha256": "a" * 64, "added": 2800,
                   "ready": 40, "target": 256}, calls, delay=0.05)
    with ThreadPoolExecutor(max_workers=8) as pool:
        results = list(pool.map(lambda _: worker._auto_refill(tmp_path, db), range(8)))
    assert calls == ["collection_auto_refill_v1"]
    assert sum(result is not None for result in results) == 1
    assert json.loads(capsys.readouterr().out) == {
        "status": "auto_refill_refilled", "added": 2800, "ready": 40, "target": 256}
    assert worker._auto_refill(tmp_path, db) is None and len(calls) == 1
    later = time.time() + worker.AUTO_REFILL_SECONDS
    assert worker._auto_refill(tmp_path, db, clock=lambda: later)["status"] == "refilled"
    assert len(calls) == 2


def test_quiet_when_covered_and_never_raises(tmp_path, capsys):
    calls = []
    assert worker._auto_refill(tmp_path, database({"status": "covered"}, calls)) == {"status": "covered"}
    assert capsys.readouterr().out == ""
    later = time.time() + worker.AUTO_REFILL_SECONDS
    failed = database(ArenaStoreError("store unavailable"), calls)
    assert worker._auto_refill(tmp_path, failed, clock=lambda: later) is None
    assert json.loads(capsys.readouterr().err)["status"] == "auto_refill_unavailable"
    # A failed visit still waits a minute before the next one.
    assert worker._auto_refill(tmp_path, failed, clock=lambda: later) is None and len(calls) == 2


def test_refill_hook_runs_before_the_shared_hint(tmp_path, monkeypatch):
    order = []
    pack = "pool-" + "e" * 64
    monkeypatch.setattr(worker, "_pool_poll", lambda _: order.append("hint") or (35, {pack}))
    poll = worker._finite_refill_poll(None, directory=tmp_path, before=lambda: order.append("refill"))
    assert poll() == (35, {pack})
    assert order == ["refill", "hint"]
    assert poll() == (35, {pack}) and order == ["refill", "hint", "refill"]
