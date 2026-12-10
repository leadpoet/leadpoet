"""A slow delayed-billing batch yields the store to live traffic."""
import threading
from types import SimpleNamespace

from lab_arena import service as service_module
from lab_arena.service import ArenaService


class _Clock:
    """A clock the test moves on, including while a batch is running."""

    def __init__(self):
        self.now = 1000.0
        self.cost_per_batch = 0.0

    def __call__(self):
        return self.now


def _service(clock, calls):
    service = ArenaService.__new__(ArenaService)
    service._lock = threading.RLock()
    service._active_deepline_reconciliations = set()
    service._abandoned_billing_run_after = {}
    service._store = SimpleNamespace(list_abandoned_billing_runs=lambda round_id: [])

    def candidates(round_id, **kwargs):
        calls.append(("lookup", round_id))
        return [{"call_identity": "charge-1"}]

    def reconcile(candidate):
        calls.append(("check", candidate["call_identity"]))
        clock.now += clock.cost_per_batch
        return {"status": "pending"}

    service._deepline_cost_candidates = candidates
    service._broker_for = lambda round_id: SimpleNamespace(
        reconcile_deepline_cost=reconcile
    )
    return service


def test_a_fast_batch_never_yields(monkeypatch):
    clock = _Clock()
    monkeypatch.setattr(service_module, "_closed_cost_clock", clock)
    calls = []
    service = _service(clock, calls)
    clock.cost_per_batch = 0.2

    for _ in range(3):
        calls.clear()
        assert service._reconcile_active_deepline_cost("round-1")["checked"] == 1
    assert service._active_deepline_yield_state() == {}


def test_a_batch_over_the_read_budget_holds_the_next_one_back(monkeypatch):
    clock = _Clock()
    monkeypatch.setattr(service_module, "_closed_cost_clock", clock)
    calls = []
    service = _service(clock, calls)
    clock.cost_per_batch = service_module._ACTIVE_DEEPLINE_SLOW_BATCH_SECONDS + 1

    assert service._reconcile_active_deepline_cost("round-1")["checked"] == 1

    calls.clear()
    assert service._reconcile_active_deepline_cost("round-1") == {"status": "yielded"}
    assert calls == []

    clock.now += service_module._ACTIVE_DEEPLINE_YIELD_BASE_SECONDS + 1
    service._reconcile_active_deepline_cost("round-1")
    assert ("lookup", "round-1") in calls


def test_the_wait_doubles_while_the_store_stays_slow_and_is_capped(monkeypatch):
    clock = _Clock()
    monkeypatch.setattr(service_module, "_closed_cost_clock", clock)
    service = _service(clock, [])
    clock.cost_per_batch = service_module._ACTIVE_DEEPLINE_SLOW_BATCH_SECONDS + 1

    waits = []
    for _ in range(8):
        service._reconcile_active_deepline_cost("round-1")
        state = service._active_deepline_yield_state()["round-1"]
        waits.append(state["until"] - clock.now)
        clock.now = state["until"]

    assert waits[0] == service_module._ACTIVE_DEEPLINE_YIELD_BASE_SECONDS
    assert waits[1] == waits[0] * 2
    assert max(waits) == service_module._ACTIVE_DEEPLINE_YIELD_MAX_SECONDS


def test_a_batch_back_inside_the_budget_clears_the_wait(monkeypatch):
    clock = _Clock()
    monkeypatch.setattr(service_module, "_closed_cost_clock", clock)
    service = _service(clock, [])
    clock.cost_per_batch = service_module._ACTIVE_DEEPLINE_SLOW_BATCH_SECONDS + 1
    service._reconcile_active_deepline_cost("round-1")

    clock.now = service._active_deepline_yield_state()["round-1"]["until"] + 1
    clock.cost_per_batch = 0.1
    service._reconcile_active_deepline_cost("round-1")
    assert service._active_deepline_yield_state() == {}
