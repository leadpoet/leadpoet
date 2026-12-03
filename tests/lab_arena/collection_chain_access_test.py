from types import SimpleNamespace

import pytest

from lab_arena import chain, collection_chain_access as access
from scripts import run_locked_collection as worker
from scripts.prepare_collection_experiment import store_private_json
from tests.lab_arena.collection_pool_worker_test import pool_raw, PROMPT
from lab_arena.collection_experiment import load_experiment


def test_one_shared_429_cooldown_and_reuse_after_retry(tmp_path, monkeypatch):
    access.close_lane_chain()
    now = [1000]
    monkeypatch.setattr(access.time, "time", lambda: now[0])
    attempts, closed = [], []

    class Limited(Exception):
        response = SimpleNamespace(status_code=429, headers={"Retry-After": "90"})

    def connect(_):
        attempts.append(now[0])
        if len(attempts) == 1:
            raise chain.ArenaChainError("could not connect") from Limited()
        return SimpleNamespace(close=lambda: closed.append(True))

    monkeypatch.setattr(chain, "connect_substrate", connect)
    monkeypatch.setattr(chain, "ArenaChain", lambda config, conn: conn)
    with pytest.raises(chain.ArenaChainError, match="connect"):
        with access.lane_chain(None, tmp_path):
            pytest.fail("lease before finality")
    with pytest.raises(chain.ArenaChainError, match="cooling"):
        with access.lane_chain(None, tmp_path):
            pytest.fail("second handshake during throttling")
    assert attempts == [1000]
    now[0] = 1091
    try:
        with access.lane_chain(None, tmp_path) as first:
            pass
        with access.lane_chain(None, tmp_path) as second:
            assert first is second
        assert attempts == [1000, 1091] and not closed
    finally:
        access.close_lane_chain()
    assert closed == [True]


def test_chain_outage_stops_program_rotation_before_lease(tmp_path):
    for name in ("one", "two"):
        raw = pool_raw(repeats=1)
        raw["id"] = name
        spec = load_experiment(raw, PROMPT)
        store_private_json(tmp_path / (spec.batch_id + ".json"), raw)
    db = SimpleNamespace(rpc=lambda *_: "open")
    seen = []

    def run(raw, *, before_claim):
        seen.append(raw["id"])
        raise chain.ArenaChainError("shared endpoint down")

    with pytest.raises(chain.ArenaChainError):
        worker.poll_pool_experiments(PROMPT, tmp_path, db, run, lane=0, fundable=100000)
    assert len(seen) == 1


def test_throttled_handshake_yields_until_next_normal_refill_but_postclaim_error_stops(tmp_path, monkeypatch):
    raw = pool_raw(repeats=1)
    spec = load_experiment(raw, PROMPT)
    store_private_json(tmp_path / (spec.batch_id + ".json"), raw)
    db = SimpleNamespace(rpc=lambda *_: "open")
    calls = []
    access.close_lane_chain()

    class RateLimit(Exception):
        response = SimpleNamespace(status_code=429, headers={"Retry-After": "60"})

    def limited(_):
        calls.append(1)
        raise chain.ArenaChainError("could not connect") from RateLimit()
    monkeypatch.setattr(chain, "connect_substrate", limited)
    def before_lease(raw, *, before_claim):
        with access.lane_chain(None, tmp_path):
            pytest.fail("a throttled handshake cannot reach a lease")

    for _ in range(2):
        assert worker.poll_pool_experiments(PROMPT, tmp_path, db, before_lease, lane=2) == 0
    assert calls == [1]

    def after_lease(raw, *, before_claim):
        before_claim()
        raise chain.ArenaChainError("unknown paid outcome")
    with pytest.raises(chain.ArenaChainError, match="unknown paid outcome"):
        worker.poll_pool_experiments(PROMPT, tmp_path, db, after_lease, lane=2)


def test_wide_shards_can_open_a_second_connection_while_the_first_opens(tmp_path, monkeypatch):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Event
    from scripts.prepare_collection_experiment import lock_pool_directory

    # A real exclusive flock stands in for another independent process's handshake.
    # The client under test is local to the caller, just as it is in production.
    access.close_lane_chain()
    opened = Event()

    def connect(_):
        opened.set()
        return SimpleNamespace(close=lambda: None)

    monkeypatch.setattr(chain, "connect_substrate", connect)
    monkeypatch.setattr(chain, "ArenaChain", lambda config, client: client)

    def open_odd_shard():
        try:
            with access.lane_chain(None, tmp_path, True):
                pass
        finally:
            access.close_lane_chain()

    with ThreadPoolExecutor(max_workers=1) as pool:
        with lock_pool_directory(tmp_path / ".chain-admission"):
            attempt = pool.submit(open_odd_shard)
            assert opened.wait(1), "a wide shard waited for the other socket slot"
        attempt.result(timeout=3)


def test_wide_shard_429_closes_both_opening_slots(tmp_path, monkeypatch):
    access.close_lane_chain()

    class RateLimit(Exception):
        response = SimpleNamespace(status_code=429, headers={"Retry-After": "90"})

    attempts = []

    def connect(_):
        attempts.append(True)
        raise chain.ArenaChainError("socket rejected") from RateLimit()

    monkeypatch.setattr(chain, "connect_substrate", connect)
    with pytest.raises(access.ChainHandshakeThrottled, match="rate limited"):
        with access.lane_chain(None, tmp_path, True):
            pytest.fail("a rejected handshake cannot reach a lease")
    for second in (False, True):
        with pytest.raises(access.ChainHandshakeThrottled, match="cooling"):
            with access.lane_chain(None, tmp_path, second):
                pytest.fail("the affected endpoint cannot admit either slot")
    assert attempts == [True]


def test_late_live_error_protects_both_slots_and_reuses_the_original_retry_time(tmp_path, monkeypatch):
    access.close_lane_chain()
    now = [1000]
    monkeypatch.setattr(access.time, "time", lambda: now[0])
    closed = []
    monkeypatch.setattr(chain, "connect_substrate", lambda _: SimpleNamespace(close=lambda: closed.append(1)))
    monkeypatch.setattr(chain, "ArenaChain", lambda config, client: client)

    class Limited(Exception):
        response = SimpleNamespace(status_code=429, headers={"Retry-After": "120"})

    with pytest.raises(chain.ArenaChainError, match="lost"):
        with access.lane_chain(None, tmp_path, True):
            raise chain.ArenaChainError("lost") from Limited()
    assert closed == [1]
    now[0] = 1119
    for second in (False, True):
        with pytest.raises(access.ChainHandshakeThrottled, match="cooling"):
            with access.lane_chain(None, tmp_path, second):
                pytest.fail("shared Retry-After still applies")
    now[0] = 1120
    try:
        with access.lane_chain(None, tmp_path) as first:
            assert first is not None
        with access.lane_chain(None, tmp_path, True) as second:
            assert second is first
    finally:
        access.close_lane_chain()
