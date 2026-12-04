from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from types import SimpleNamespace
from threading import Event
import time

import pytest

from lab_arena.collection_vault import StandingRequest
from lab_arena.lead_orders.vault_client import VaultUnavailable
from scripts.prepare_collection_experiment import lock_pool_vault_request


def test_busy_slot_preserves_an_independent_lane_and_never_sends_an_expired_call(tmp_path):
    sent = []
    def exchange(doc, scope, timeout):
        sent.append((doc, scope, timeout))
        return {"receipt": {"document": {}}}

    def request(lane, timeout):
        gate = lambda seconds: lock_pool_vault_request(tmp_path, lane, seconds)
        client = StandingRequest(SimpleNamespace(standing_call=exchange), "job", "lease", "generate-2", gate=gate)
        return client.call({"method": "POST", "timeout_seconds": timeout}, timeout)

    assert request(1, 2)["receipt"]
    with ExitStack() as full:
        for lane in range(112):
            full.enter_context(lock_pool_vault_request(tmp_path, lane, 5))
        with ThreadPoolExecutor(1) as pool:
            expired = pool.submit(request, 112, 0.15)
            with pytest.raises(VaultUnavailable) as failure:
                expired.result(timeout=2)
            assert failure.value.forwarded is False
        assert len(sent) == 1
    assert request(112, 2)["receipt"]
    assert len(sent) == 2 and 0 < sent[-1][2] <= 2
    assert sent[-1][0]["timeout_seconds"] == sent[-1][2]
    assert sent[-1][1]["request"] == "generate-2"


def test_waiting_sealed_call_keeps_only_its_remaining_time(tmp_path):
    entered = Event()
    def send(doc, scope, timeout):
        assert doc["timeout_seconds"] == timeout
        return {"receipt": {"document": {}}, "remaining": timeout}
    def gate(seconds):
        entered.set()
        return lock_pool_vault_request(tmp_path, 113, seconds)
    client = StandingRequest(SimpleNamespace(standing_call=send), "job", "lease", "next", gate=gate)
    with ThreadPoolExecutor(1) as executor:
        with ExitStack() as full:
            for lane in range(112):
                full.enter_context(lock_pool_vault_request(tmp_path, lane, 2))
            f = executor.submit(client.call, {"method": "POST", "timeout_seconds": 2.0}, 2.0)
            assert entered.wait(1)
            time.sleep(0.12)
        assert 0 < f.result(2)["remaining"] < 1.95


def test_collision_uses_existing_free_vault_slot_within_original_deadline(tmp_path):
    sent = []

    def send(document, scope, timeout):
        assert scope["request"] == "generate-3" and timeout == document["timeout_seconds"]
        sent.append(timeout)
        return {"receipt": {"document": {}}}

    request = StandingRequest(SimpleNamespace(standing_call=send), "j", "lease", "generate-3",
                              gate=lambda budget: lock_pool_vault_request(tmp_path, 112, budget))
    with ExitStack() as busy_lanes:
        for lane in range(16):
            busy_lanes.enter_context(lock_pool_vault_request(tmp_path, lane, 2))
        assert request.call({"method": "POST", "timeout_seconds": 0.5}, 0.5)["receipt"]
    assert len(sent) == 1 and 0 < sent[0] < 0.5
