"""Delayed judge billing cannot gate scoring, publication, or reward work."""
from types import SimpleNamespace

import pytest

from lab_arena.driver import drive_once
from lab_arena.service import ArenaService
from lab_arena.store import ArenaStoreUnavailable


def test_closed_billing_failure_runs_after_live_round_and_rewards():
    events = []

    def billing():
        events.append("billing")
        raise TimeoutError("provider pending")

    service = SimpleNamespace(
        promote_pending_baselines=lambda: {"promoted": 0},
        active_rounds=lambda: [{"round_id": "active", "status": "open"}],
        advance_round=lambda round_id: events.append("advance:" + round_id),
        ensure_daily_round=lambda: {"status": "existing"},
        activate_pending_rewards=lambda: events.append("rewards") or {"activated": 1},
        reconcile_closed_provider_costs=billing,
    )
    result = drive_once(service)
    assert events == ["advance:active", "rewards", "billing"]
    assert "activated rewards 1" in result
    assert "failed closed_provider_costs: TimeoutError" in result


@pytest.mark.parametrize("pinned", [None, "arena-pinned"])
@pytest.mark.parametrize("provider", ["deepline", "openrouter"])
def test_closed_billing_is_scoped_bounded_and_advances_cursor_on_missing_receipt(pinned, provider):
    requests = []
    calls = []

    def candidate(**kwargs):
        requests.append(kwargs)
        return {"status": "ok", "provider": provider, "uncertain_entry_id": 321,
                "round_id": pinned or "arena-closed", "run_id": "failed-score"}

    service = ArenaService.__new__(ArenaService)
    service._config = SimpleNamespace(mode="live", network_name="finney", netuid=71,
                                      pinned_round_id=pinned)
    service._store = SimpleNamespace(next_closed_provider_reconciliation=candidate)
    service._closed_provider_reconciliation_after = 123
    service._reconcile_active_deepline_cost = (
        lambda round_id: calls.append((round_id, {})) or {"status": "pending"}
    )
    service._reconcile_openrouter_cost = (
        lambda round_id, **kwargs: calls.append((round_id, kwargs)) or {"status": "pending"}
    )
    assert service.reconcile_closed_provider_costs() == {"status": "pending"}
    assert requests == [{"mode": "live", "network_name": "finney", "netuid": 71,
                         "round_id": pinned or "", "after_entry_id": 123}]
    assert calls == [(pinned or "arena-closed",
                      {} if provider == "deepline" else {"run_id": "failed-score"})]
    assert service._closed_provider_reconciliation_after == 321


def test_no_closed_candidate_performs_no_billing_read():
    service = ArenaService.__new__(ArenaService)
    service._config = SimpleNamespace(mode="live", network_name="finney", netuid=71)
    service._store = SimpleNamespace(
        next_closed_provider_reconciliation=lambda **kwargs: {"status": "none"},
    )
    service._closed_provider_reconciliation_after = 0
    assert service.reconcile_closed_provider_costs() == {"status": "none"}


@pytest.mark.parametrize("failure", ["transport", "55P03", "40P01"])
def test_failed_closed_candidate_keeps_cursor_and_next_driver_tick_recovers(failure):
    import httpx
    from lab_arena.store import PostgrestTransport
    requests = []

    def candidate(**kwargs):
        requests.append(kwargs)
        if len(requests) == 1:
            if failure != "transport":
                with httpx.Client(transport=httpx.MockTransport(lambda request:
                    httpx.Response(500, json={"code": failure, "message": "private SQL detail"}))) as client:
                    database = PostgrestTransport("https://db.example", service_key="sb_secret_test", http_client=client)
                    database.rpc("lab_arena_next_closed_provider_reconciliation_v1", {})
            raise ArenaStoreUnavailable("synthetic read timeout")
        return {"status": "ok", "provider": "openrouter", "uncertain_entry_id": 321,
                "round_id": "arena-closed", "run_id": "failed-score"}

    service = ArenaService.__new__(ArenaService)
    service._config = SimpleNamespace(mode="live", network_name="finney", netuid=71)
    service._store = SimpleNamespace(next_closed_provider_reconciliation=candidate)
    service._closed_provider_reconciliation_after = 123
    service.promote_pending_baselines = lambda: {"promoted": 0}
    service.active_rounds = lambda: [{"round_id": "arena-open", "status": "open"}]
    service.advance_round = lambda _round_id: None
    service.ensure_daily_round = lambda: {"status": "existing"}
    service.activate_pending_rewards = lambda: {"activated": 0}
    service._reconcile_openrouter_cost = lambda _round_id, **_kwargs: {"status": "settled"}

    assert "failed closed_provider_costs: ArenaStoreUnavailable" in drive_once(service)
    assert service._closed_provider_reconciliation_after == 123
    assert "reconciled closed provider cost" in drive_once(service)
    assert service._closed_provider_reconciliation_after == 321
    assert [request["after_entry_id"] for request in requests] == [123, 123]


def _closed_backoff_service(monkeypatch, entries, outcomes):
    import lab_arena.service as service_module

    clock = {"now": 1000.0}
    monkeypatch.setattr(service_module, "_closed_cost_clock", lambda: clock["now"])
    picks = iter(entries)
    reads = []
    writes = []

    def candidate(**kwargs):
        entry_id = next(picks)
        return {"status": "ok", "provider": "openrouter", "uncertain_entry_id": entry_id,
                "round_id": "arena-closed", "run_id": "run-%d" % entry_id}

    def reconcile(round_id, **kwargs):
        reads.append(kwargs["run_id"])
        status = outcomes.pop(0) if outcomes else "pending"
        if status == "settled":
            writes.append(kwargs["run_id"])
        return {"status": status}

    service = ArenaService.__new__(ArenaService)
    service._config = SimpleNamespace(mode="live", network_name="finney", netuid=71)
    service._store = SimpleNamespace(next_closed_provider_reconciliation=candidate)
    service._closed_provider_reconciliation_after = 0
    service._reconcile_openrouter_cost = reconcile
    service._reconcile_active_deepline_cost = lambda _round_id: pytest.fail("no deepline read")
    return service, clock, reads, writes


def test_closed_charge_backs_off_exponentially_without_reads_or_writes(monkeypatch):
    service, clock, reads, writes = _closed_backoff_service(monkeypatch, [7] * 10, [])
    assert service.reconcile_closed_provider_costs() == {"status": "pending"}
    # Skipped ticks still move the cursor but never read or write the charge.
    clock["now"] += 59
    assert service.reconcile_closed_provider_costs() == {"status": "backoff"}
    assert service._closed_provider_reconciliation_after == 7
    clock["now"] += 1
    assert service.reconcile_closed_provider_costs() == {"status": "pending"}
    clock["now"] += 119
    assert service.reconcile_closed_provider_costs() == {"status": "backoff"}
    clock["now"] += 1
    assert service.reconcile_closed_provider_costs() == {"status": "pending"}
    assert reads == ["run-7"] * 3
    assert writes == []


def test_closed_charge_backoff_caps_at_one_hour(monkeypatch):
    service, clock, reads, _ = _closed_backoff_service(monkeypatch, [7] * 8, [])
    delays = []
    for _ in range(8):
        assert service.reconcile_closed_provider_costs() == {"status": "pending"}
        delays.append(service._closed_cost_retry[("openrouter-entry", 7)]["next_at"] - clock["now"])
        clock["now"] = service._closed_cost_retry[("openrouter-entry", 7)]["next_at"]
    assert delays == [60, 120, 240, 480, 960, 1920, 3600, 3600]
    assert len(reads) == 8


def test_closed_charge_parked_after_attempt_cap_and_warned_once(monkeypatch, caplog):
    import lab_arena.service as service_module

    cap = service_module._CLOSED_COST_MAX_ATTEMPTS
    service, clock, reads, writes = _closed_backoff_service(monkeypatch, [7] * (cap + 5), [])
    with caplog.at_level("WARNING", logger="lab_arena.service"):
        for _ in range(cap):
            assert service.reconcile_closed_provider_costs()["status"] == "pending"
            clock["now"] += service_module._CLOSED_COST_BACKOFF_MAX_SECONDS
        for _ in range(5):
            clock["now"] += service_module._CLOSED_COST_REARM_SECONDS / 10
            assert service.reconcile_closed_provider_costs() == {"status": "backoff"}
    assert len(reads) == cap
    assert writes == []
    warnings = [r for r in caplog.records if "parked for" in r.getMessage()]
    assert len(warnings) == 1


def test_parked_closed_charge_is_retried_after_the_rearm_window(monkeypatch):
    """The cap must not be permanent: no restart should be needed to retry."""
    import lab_arena.service as service_module

    cap = service_module._CLOSED_COST_MAX_ATTEMPTS
    service, clock, reads, writes = _closed_backoff_service(monkeypatch, [7] * (cap + 2), [])
    for _ in range(cap):
        assert service.reconcile_closed_provider_costs()["status"] == "pending"
        clock["now"] += service_module._CLOSED_COST_BACKOFF_MAX_SECONDS
    assert service.reconcile_closed_provider_costs() == {"status": "backoff"}
    assert len(reads) == cap
    clock["now"] += service_module._CLOSED_COST_REARM_SECONDS
    # Same process, no restart — the charge is read again and the cap rebuilds.
    assert service.reconcile_closed_provider_costs()["status"] == "pending"
    assert len(reads) == cap + 1
    assert service._closed_cost_retry[("openrouter-entry", 7)]["attempts"] == 1
    assert writes == []


def test_backing_off_charge_yields_to_next_and_success_clears_state(monkeypatch):
    service, clock, reads, writes = _closed_backoff_service(
        monkeypatch, [7, 7, 9, 7], ["pending", "settled", "settled"],
    )
    assert service.reconcile_closed_provider_costs() == {"status": "pending"}
    assert service.reconcile_closed_provider_costs() == {"status": "backoff"}
    assert service.reconcile_closed_provider_costs() == {"status": "settled"}
    assert ("openrouter-entry", 9) not in service._closed_cost_retry
    clock["now"] += 60
    assert service.reconcile_closed_provider_costs() == {"status": "settled"}
    assert service._closed_cost_retry == {}
    assert reads == ["run-7", "run-9", "run-7"]
    assert writes == ["run-9", "run-7"]


def test_closed_charge_read_failure_counts_as_attempt(monkeypatch):
    service, clock, reads, _ = _closed_backoff_service(monkeypatch, [7, 7], [])

    def boom(_round_id, **_kwargs):
        reads.append("boom")
        raise TimeoutError("provider")

    service._reconcile_openrouter_cost = boom
    with pytest.raises(TimeoutError):
        service.reconcile_closed_provider_costs()
    assert service.reconcile_closed_provider_costs() == {"status": "backoff"}
    assert reads == ["boom"]


def _deepline_backoff_service(monkeypatch, entries, outcomes):
    """The Deepline branch reads a whole-round batch, not the picked entry."""
    import lab_arena.service as service_module

    clock = {"now": 1000.0}
    monkeypatch.setattr(service_module, "_closed_cost_clock", lambda: clock["now"])
    picks = iter(entries)
    batches = []

    def candidate(**kwargs):
        entry_id = next(picks)
        return {"status": "ok", "provider": "deepline", "uncertain_entry_id": entry_id,
                "round_id": "arena-closed", "run_id": ""}

    def reconcile_round(round_id):
        batches.append(round_id)
        outcome = outcomes.pop(0) if outcomes else "unavailable"
        # The real batch reports how much of itself it settled.
        if isinstance(outcome, tuple):
            checked, settled = outcome
            return {"status": "settled" if settled else "unavailable",
                    "checked": checked, "settled": settled}
        return {"status": outcome}

    def state(service):
        return service._closed_cost_retry[("deepline-round", "arena-closed")]

    service = ArenaService.__new__(ArenaService)
    service._config = SimpleNamespace(mode="live", network_name="finney", netuid=71)
    service._store = SimpleNamespace(next_closed_provider_reconciliation=candidate)
    service._closed_provider_reconciliation_after = 0
    service._reconcile_active_deepline_cost = reconcile_round
    service._reconcile_openrouter_cost = lambda *a, **k: pytest.fail("no openrouter read")
    service.backoff_state = lambda: state(service)
    return service, clock, batches


def test_deepline_batch_backs_off_even_though_the_cursor_advances(monkeypatch):
    # Every tick names a different charge; the work is the same round batch,
    # so the backoff has to hold it. Keyed on the entry it never engaged.
    service, clock, batches = _deepline_backoff_service(monkeypatch, [7, 8, 9, 10], [])
    assert service.reconcile_closed_provider_costs() == {"status": "unavailable"}
    clock["now"] += 59
    assert service.reconcile_closed_provider_costs() == {"status": "backoff"}
    assert service._closed_provider_reconciliation_after == 8
    clock["now"] += 1
    assert service.reconcile_closed_provider_costs() == {"status": "unavailable"}
    clock["now"] += 59
    assert service.reconcile_closed_provider_costs() == {"status": "backoff"}
    assert batches == ["arena-closed"] * 2


def test_deepline_batch_that_settles_every_charge_clears_its_backoff(monkeypatch):
    service, clock, batches = _deepline_backoff_service(
        monkeypatch, [7, 8, 9], ["unavailable", (96, 96)],
    )
    assert service.reconcile_closed_provider_costs() == {"status": "unavailable"}
    clock["now"] += 60
    assert service.reconcile_closed_provider_costs()["status"] == "settled"
    assert service._closed_cost_retry == {}
    assert service.reconcile_closed_provider_costs() == {"status": "unavailable"}
    assert batches == ["arena-closed"] * 3


def test_one_settled_charge_does_not_release_the_rest_of_the_batch(monkeypatch):
    # A busy round always settles something, so a bare "settled" status would
    # clear the backoff on every tick and the round would run all ninety-six
    # of its checks again immediately.
    service, clock, batches = _deepline_backoff_service(
        monkeypatch, [7, 8, 9], [(96, 1), (95, 1)],
    )
    assert service.reconcile_closed_provider_costs()["status"] == "settled"
    clock["now"] += 59
    assert service.reconcile_closed_provider_costs() == {"status": "backoff"}
    clock["now"] += 1
    assert service.reconcile_closed_provider_costs()["status"] == "settled"
    assert batches == ["arena-closed"] * 2


def test_a_partly_settled_batch_keeps_doubling_its_wait(monkeypatch):
    # The 60s base equals the driver tick, so a wait reset to the base is no
    # wait at all: the round would run all ninety-six checks again next tick.
    service, clock, _ = _deepline_backoff_service(
        monkeypatch, list(range(1, 6)), [(96, 1)] * 5,
    )
    for expected_wait in (60.0, 120.0, 240.0):
        started = clock["now"]
        assert service.reconcile_closed_provider_costs()["status"] == "settled"
        assert service.backoff_state()["next_at"] == started + expected_wait
        clock["now"] = started + expected_wait


def test_partial_progress_does_not_count_toward_the_give_up_cap(monkeypatch):
    # Settling one charge a pass is slow, not stuck: a round that is still
    # clearing liability must never be skipped until restart.
    import lab_arena.service as service_module

    passes = service_module._CLOSED_COST_MAX_ATTEMPTS + 2
    service, clock, batches = _deepline_backoff_service(
        monkeypatch, list(range(1, passes + 1)), [(96 - n, 1) for n in range(passes)],
    )
    for _ in range(passes):
        assert service.reconcile_closed_provider_costs()["status"] == "settled"
        assert service.backoff_state()["attempts"] == 0
        clock["now"] = service.backoff_state()["next_at"]
    assert len(batches) == passes


def test_a_yielded_batch_is_a_wait_not_a_failed_attempt(monkeypatch):
    # #1820 stands a slow batch down to give live traffic the store. Nothing
    # was asked of the provider, so it must not burn the give-up cap.
    import lab_arena.service as service_module

    passes = service_module._CLOSED_COST_MAX_ATTEMPTS + 2
    service, clock, batches = _deepline_backoff_service(
        monkeypatch, list(range(1, passes + 1)), ["yielded"] * passes,
    )
    for _ in range(passes):
        assert service.reconcile_closed_provider_costs() == {"status": "yielded"}
        assert service.backoff_state()["attempts"] == 0
        clock["now"] = service.backoff_state()["next_at"]
    assert len(batches) == passes


def test_deepline_and_openrouter_backoffs_do_not_share_a_key(monkeypatch):
    import lab_arena.service as service_module

    clock = {"now": 1000.0}
    monkeypatch.setattr(service_module, "_closed_cost_clock", lambda: clock["now"])
    picks = iter([("deepline", 7), ("openrouter", 7)])
    seen = []

    def candidate(**kwargs):
        provider, entry_id = next(picks)
        return {"status": "ok", "provider": provider, "uncertain_entry_id": entry_id,
                "round_id": "arena-closed", "run_id": "run-%d" % entry_id}

    service = ArenaService.__new__(ArenaService)
    service._config = SimpleNamespace(mode="live", network_name="finney", netuid=71)
    service._store = SimpleNamespace(next_closed_provider_reconciliation=candidate)
    service._closed_provider_reconciliation_after = 0
    service._reconcile_active_deepline_cost = lambda r: seen.append("deepline") or {"status": "pending"}
    service._reconcile_openrouter_cost = lambda r, **k: seen.append("openrouter") or {"status": "pending"}

    assert service.reconcile_closed_provider_costs() == {"status": "pending"}
    # Same entry id, different provider: the OpenRouter charge is not held by
    # the Deepline round's backoff.
    assert service.reconcile_closed_provider_costs() == {"status": "pending"}
    assert seen == ["deepline", "openrouter"]
