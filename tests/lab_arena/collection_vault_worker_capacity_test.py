from concurrent.futures import ThreadPoolExecutor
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

    with lock_pool_vault_request(tmp_path, 0, 5):
        with ThreadPoolExecutor(2) as pool:
            expired = pool.submit(request, 112, 0.15)
            assert pool.submit(request, 1, 3).result(timeout=1)["receipt"]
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
        with lock_pool_vault_request(tmp_path, 1, 2):
            f = executor.submit(client.call, {"method": "POST", "timeout_seconds": 2.0}, 2.0)
            assert entered.wait(1)
            time.sleep(0.12)
        assert 0 < f.result(2)["remaining"] < 1.95
