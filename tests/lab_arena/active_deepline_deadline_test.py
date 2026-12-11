"""A delayed billing batch stops handing out checks once it is over budget."""
import threading
from types import SimpleNamespace

from lab_arena import service as service_module
from lab_arena.service import ArenaService


class _Clock:
    """A clock the test moves on as each charge check is served."""

    def __init__(self):
        self.now = 1000.0
        self.cost_per_check = 0.0

    def __call__(self):
        return self.now


def _cursor_service(clock, checked, entry_ids):
    """A service whose candidates come from a real lane cursor."""
    service = ArenaService.__new__(ArenaService)
    service._lock = threading.RLock()
    service._active_deepline_reconciliations = set()
    service._abandoned_billing_run_after = {}
    service._deepline_reconciliation_after = {}
    service._deepline_priority_reconciliation_after = {}
    service._deepline_score_reconciliation_after = {}
    service._store = SimpleNamespace(
        list_abandoned_billing_runs=lambda round_id: [],
        list_deepline_cost_reconciliations=lambda round_id, **kwargs: [] if (
            kwargs.get("successful_execute_only") or kwargs.get("score_only")
        ) else [
            {"call_identity": "charge-%d" % entry_id,
             "uncertain_entry_id": entry_id}
            for entry_id in entry_ids
            if entry_id > int(kwargs.get("after_entry_id") or 0)
        ][:kwargs.get("limit") or 1],
    )
    guard = threading.Lock()

    def reconcile(candidate):
        with guard:
            checked.append(candidate["call_identity"])
            clock.now += clock.cost_per_check
        return {"status": "pending"}

    service._broker_for = lambda round_id: SimpleNamespace(
        reconcile_deepline_cost=reconcile
    )
    return service


def _service(clock, checked, candidate_count):
    service = ArenaService.__new__(ArenaService)
    service._lock = threading.RLock()
    service._active_deepline_reconciliations = set()
    service._abandoned_billing_run_after = {}
    service._store = SimpleNamespace(list_abandoned_billing_runs=lambda round_id: [])
    guard = threading.Lock()

    def candidates(round_id, **kwargs):
        return [{"call_identity": "charge-%d" % index}
                for index in range(candidate_count)]

    def reconcile(candidate):
        with guard:
            checked.append(candidate["call_identity"])
            clock.now += clock.cost_per_check
        return {"status": "pending"}

    service._deepline_cost_candidates = candidates
    service._broker_for = lambda round_id: SimpleNamespace(
        reconcile_deepline_cost=reconcile
    )
    return service


def test_a_fast_batch_checks_every_candidate(monkeypatch):
    clock = _Clock()
    monkeypatch.setattr(service_module, "_closed_cost_clock", clock)
    checked = []
    service = _service(clock, checked, 12)
    clock.cost_per_check = 0.0

    result = service._reconcile_active_deepline_cost("round-1")

    assert result["checked"] == 12
    assert len(set(checked)) == 12


def test_a_batch_over_budget_stops_handing_out_checks(monkeypatch):
    clock = _Clock()
    monkeypatch.setattr(service_module, "_closed_cost_clock", clock)
    checked = []
    service = _service(clock, checked, 60)
    # Each check costs a second of the six-second budget.
    clock.cost_per_check = 1.0

    result = service._reconcile_active_deepline_cost("round-1")

    assert result["checked"] < 60, "the batch ran the whole candidate list"
    assert len(checked) == result["checked"]
    # The deadline is enforced before new work is handed out, so the batch
    # cannot outrun the budget by more than the checks already in flight.
    elapsed = clock.now - 1000.0
    assert elapsed <= (
        service_module._ACTIVE_DEEPLINE_BATCH_DEADLINE_SECONDS
        + service_module._DEEPLINE_BILLING_WORKERS
    )


def test_nothing_is_dropped_when_the_store_is_already_over_budget(monkeypatch):
    clock = _Clock()
    monkeypatch.setattr(service_module, "_closed_cost_clock", clock)
    checked = []
    service = _service(clock, checked, 60)

    def slow_candidates(round_id, **kwargs):
        clock.now += service_module._ACTIVE_DEEPLINE_BATCH_DEADLINE_SECONDS + 1
        return [{"call_identity": "charge-%d" % index} for index in range(60)]

    service._deepline_cost_candidates = slow_candidates

    result = service._reconcile_active_deepline_cost("round-1")

    assert result == {"status": "deferred", "checked": 0, "settled": 0}
    assert checked == []
    assert result["status"] in service_module._CLOSED_COST_NON_ATTEMPT_STATUSES


def test_the_cursor_goes_back_to_the_first_charge_the_budget_cut_off(monkeypatch):
    clock = _Clock()
    monkeypatch.setattr(service_module, "_closed_cost_clock", clock)
    checked = []
    entry_ids = list(range(1, 41))
    service = _cursor_service(clock, checked, entry_ids)
    clock.cost_per_check = 1.0

    service._reconcile_active_deepline_cost("round-1")

    first_pass = list(checked)
    assert first_pass, "the first batch read nothing"
    assert len(first_pass) < len(entry_ids), "the budget never stopped the batch"
    # The general lane's cursor sits on the last charge actually read, so the
    # next batch is offered the first one this batch never reached.
    read_count = len(first_pass)
    assert service._deepline_reconciliation_after[("round-1", "")] == read_count

    checked.clear()
    clock.now += 60.0
    service._reconcile_active_deepline_cost("round-1")

    assert checked, "the second batch read nothing"
    assert checked[0] == "charge-%d" % (read_count + 1)
    assert not set(checked) & set(first_pass)


def test_a_deferred_batch_reports_what_it_handed_back(monkeypatch):
    clock = _Clock()
    monkeypatch.setattr(service_module, "_closed_cost_clock", clock)
    recorded = []
    monkeypatch.setattr(
        service_module.telemetry, "record",
        lambda stage, outcome, **kwargs: recorded.append(
            (stage, outcome, kwargs.get("count"), kwargs.get("duration_ms"))))
    checked = []
    service = _service(clock, checked, 60)
    clock.cost_per_check = 1.0

    result = service._reconcile_active_deepline_cost("round-1")

    deferrals = [row for row in recorded
                 if row[0] == "reconcile_active_deepline_deferred"]
    assert len(deferrals) == 1, recorded
    _, outcome, count, duration_ms = deferrals[0]
    assert outcome == "ok"
    assert count == 60 - result["checked"]
    assert duration_ms >= (
        service_module._ACTIVE_DEEPLINE_BATCH_DEADLINE_SECONDS * 1000.0)


def test_a_complete_batch_reports_no_deferral(monkeypatch):
    clock = _Clock()
    monkeypatch.setattr(service_module, "_closed_cost_clock", clock)
    recorded = []
    monkeypatch.setattr(
        service_module.telemetry, "record",
        lambda stage, outcome, **kwargs: recorded.append(stage))
    checked = []
    service = _service(clock, checked, 12)
    clock.cost_per_check = 0.0

    service._reconcile_active_deepline_cost("round-1")

    assert "reconcile_active_deepline_deferred" not in recorded


def test_the_deferred_stage_name_can_leave_the_service():
    from gateway.observability import otel_bootstrap

    assert ("reconcile_active_deepline_deferred"
            in otel_bootstrap.ARENA_TASK_STAGES)
