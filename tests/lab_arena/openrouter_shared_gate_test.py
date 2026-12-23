"""Shared OpenRouter admission across concurrent Arena rounds and judges."""

from __future__ import annotations

import json
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace

import pytest

from lab_arena import broker as br
from lab_arena import operations
from lab_arena import runner as rn
from lab_arena.service import ServiceError
from lab_arena.wiring import _openrouter_shared_concurrency_from_environment
from tests.lab_arena.codex_runtime_test import response
from tests.lab_arena.test_lab_arena_broker import (
    CHAT,
    CONTEXT,
    FakeLedgerStore,
    FakeTransport,
    HOST_KEYS,
    make_broker,
)
from tests.lab_arena.test_lab_arena_runner import lease


PARAMETERS = {"model": "openai/gpt-4o-mini", "input": "research"}


def fingerprint(secret: str = HOST_KEYS["openrouter"]) -> str:
    return br._credential_fingerprint(secret)


def context(number: int):
    return replace(
        CONTEXT,
        run_id="run-gate-%d" % number,
        assignment_id="assignment-gate-%d" % number,
        round_id="arena-gate-%d" % number,
    )


def wait_for(predicate, timeout: float = 2.0) -> None:
    deadline = time.monotonic() + timeout
    while not predicate():
        if time.monotonic() >= deadline:
            raise AssertionError("condition was not reached")
        time.sleep(0.002)


def queued(gate: br.OpenRouterSharedGate, key: str) -> int:
    with gate._condition:
        state = gate._states.get(key)
        return 0 if state is None else len(state.waiters)


def test_ten_callers_are_bounded_and_fifo_without_starvation():
    gate = br.OpenRouterSharedGate(max_concurrency=2)
    key = fingerprint()
    first = gate.acquire(key, deadline=time.monotonic() + 2)
    second = gate.acquire(key, deadline=time.monotonic() + 2)
    assert first is not None and second is not None

    leases = {}
    active = 0
    maximum_active = 0
    lock = threading.Lock()
    release = [threading.Event() for _ in range(8)]

    def caller(index: int) -> None:
        nonlocal active, maximum_active
        lease = gate.acquire(key, deadline=time.monotonic() + 2)
        assert lease is not None
        with lock:
            leases[index] = lease
            active += 1
            maximum_active = max(maximum_active, active)
        assert release[index].wait(2)
        with lock:
            active -= 1
        lease.release()

    threads = []
    for index in range(8):
        thread = threading.Thread(target=caller, args=(index,))
        thread.start()
        threads.append(thread)
        wait_for(lambda index=index: queued(gate, key) == index + 1)

    first.release()
    second.release()
    for index in range(8):
        wait_for(lambda index=index: index in leases)
        release[index].set()
    for thread in threads:
        thread.join(2)
        assert not thread.is_alive()

    assert [leases[index].ticket for index in range(8)] == sorted(
        lease.ticket for lease in leases.values()
    )
    assert maximum_active <= 2


def test_capacity_wait_blocks_on_condition_instead_of_spinning():
    class RecordingCondition(threading.Condition):
        def __init__(self):
            super().__init__()
            self.first_wait = threading.Event()
            self.timeouts = []

        def wait(self, timeout=None):
            self.timeouts.append(timeout)
            self.first_wait.set()
            return super().wait(timeout)

    gate = br.OpenRouterSharedGate(max_concurrency=1)
    condition = RecordingCondition()
    gate._condition = condition
    held = gate.acquire(fingerprint(), deadline=time.monotonic() + 2)
    assert held is not None
    acquired = []
    waiter = threading.Thread(
        target=lambda: acquired.append(
            gate.acquire(fingerprint(), deadline=time.monotonic() + 1)
        )
    )
    waiter.start()
    assert condition.first_wait.wait(1)
    assert condition.timeouts[0] > 0.5
    held.release()
    waiter.join(2)
    assert acquired[0] is not None
    acquired[0].release()


class FirstCallBlockingTransport:
    def __init__(self) -> None:
        self.entered = threading.Event()
        self.release = threading.Event()
        self.lock = threading.Lock()
        self.calls = 0
        self.sent = []

    def send(self, *, method, url, headers, body, timeout_seconds, **_kwargs):
        with self.lock:
            self.calls += 1
            call = self.calls
            self.sent.append((call, timeout_seconds))
        if call == 1:
            self.entered.set()
            assert self.release.wait(2)
        return br.ProviderResponse(
            200,
            {"content-type": "application/json"},
            json.dumps(response(id="gen-%d" % call)).encode(),
        )


@pytest.mark.parametrize("first_operation,second_operation", [
    ("openrouter.responses", "openrouter.responses"),
    ("openrouter.responses", "openrouter.chat"),
    ("openrouter.chat", "openrouter.responses"),
    ("openrouter.chat", "openrouter.chat"),
])
def test_one_gate_is_shared_across_round_brokers_before_any_reservation(
    first_operation, second_operation
):
    gate = br.OpenRouterSharedGate(max_concurrency=1)
    transport = FirstCallBlockingTransport()
    first, first_store, _ = make_broker(
        store=FakeLedgerStore(), transport=transport, openrouter_shared_gate=gate,
        judge_models=(CHAT["model"],),
    )
    second, second_store, _ = make_broker(
        store=FakeLedgerStore(), transport=transport, openrouter_shared_gate=gate,
        judge_models=(CHAT["model"],),
    )
    results = {}

    thread1 = threading.Thread(
        target=lambda: results.setdefault(
            1,
            first.execute(
                replace(context(1), kind="score"), operation_id=first_operation,
                parameters=CHAT if first_operation == "openrouter.chat" else PARAMETERS,
                action_sequence=1, timeout_ms=30_000,
            ),
        )
    )
    thread2 = threading.Thread(
        target=lambda: results.setdefault(
            2,
            second.execute(
                replace(context(2), kind="score"), operation_id=second_operation,
                parameters=CHAT if second_operation == "openrouter.chat" else PARAMETERS,
                action_sequence=1, timeout_ms=120_000 if second_operation == "openrouter.responses" else 30_000,
            ),
        )
    )
    thread1.start()
    assert transport.entered.wait(2)
    thread2.start()
    wait_for(lambda: queued(gate, fingerprint()) == 1)
    assert second_store.log == []
    transport.release.set()
    thread1.join(2)
    thread2.join(2)

    assert not thread1.is_alive() and not thread2.is_alive()
    assert results[1].status == results[2].status == 200
    assert first_store.log == second_store.log == ["reserve", "dispatch", "settle"]


def test_four_slots_serve_ten_icps_without_reserving_queued_calls():
    gate = br.OpenRouterSharedGate(max_concurrency=4)
    release = threading.Event()
    lock = threading.Lock()

    class BlockingTransport:
        active = 0
        maximum = 0
        calls = 0

        def send(self, **_kwargs):
            with lock:
                self.active += 1
                self.calls += 1
                number = self.calls
                self.maximum = max(self.maximum, self.active)
            try:
                assert release.wait(5)
                return br.ProviderResponse(200, {"content-type": "application/json"},
                                           json.dumps(response(id="gen-%d" % number)).encode())
            finally:
                with lock:
                    self.active -= 1

    transport = BlockingTransport()
    brokers = [make_broker(store=FakeLedgerStore(), transport=transport,
                           openrouter_shared_gate=gate) for _ in range(10)]
    with ThreadPoolExecutor(max_workers=10) as pool:
        futures = [pool.submit(broker.execute, context(index), operation_id="openrouter.responses",
                               parameters=PARAMETERS, action_sequence=1, timeout_ms=120_000)
                   for index, (broker, _, _) in enumerate(brokers)]
        try:
            wait_for(lambda: transport.active == 4 and queued(gate, fingerprint()) == 6)
            assert sum(store.log == ["reserve", "dispatch"] for _, store, _ in brokers) == 4
            assert sum(store.log == [] for _, store, _ in brokers) == 6
        finally:
            release.set()
        results = [future.result(timeout=3) for future in futures]
    assert transport.maximum == 4 and transport.calls == 10 and transport.active == 0
    assert all(result.status == 200 for result in results)
    assert all(store.log == ["reserve", "dispatch", "settle"] for _, store, _ in brokers)
    assert queued(gate, fingerprint()) == 0


def test_default_gate_dispatches_twenty_same_credential_responses_concurrently():
    gate = br.OpenRouterSharedGate()
    assert gate.max_concurrency == 200
    release = threading.Event()
    lock = threading.Lock()

    class BlockingTransport:
        active = 0
        maximum = 0
        calls = 0

        def send(self, **_kwargs):
            with lock:
                self.active += 1
                self.calls += 1
                number = self.calls
                self.maximum = max(self.maximum, self.active)
            try:
                assert release.wait(10)
                return br.ProviderResponse(
                    200, {"content-type": "application/json"},
                    json.dumps(response(id="gen-default-%d" % number)).encode(),
                )
            finally:
                with lock:
                    self.active -= 1

    transport = BlockingTransport()
    brokers = [make_broker(
        store=FakeLedgerStore(), transport=transport, openrouter_shared_gate=gate,
    ) for _ in range(20)]
    with ThreadPoolExecutor(max_workers=20) as pool:
        futures = [pool.submit(
            broker.execute, context(index + 100),
            operation_id="openrouter.responses", parameters=PARAMETERS,
            action_sequence=1, timeout_ms=120_000,
        ) for index, (broker, _, _) in enumerate(brokers)]
        try:
            wait_for(lambda: transport.active == 20, timeout=5)
            assert queued(gate, fingerprint()) == 0
            assert all(store.log == ["reserve", "dispatch"] for _, store, _ in brokers)
        finally:
            release.set()
        results = [future.result(timeout=5) for future in futures]

    assert transport.maximum == 20 and transport.calls == 20 and transport.active == 0
    assert all(result.status == 200 and result.call["actual_microusd"] == 12
               for result in results)
    assert all(store.log == ["reserve", "dispatch", "settle"]
               for _, store, _ in brokers)
    with gate._condition:
        assert gate._states[fingerprint()].active == 0


def test_two_hundredth_gate_slot_admits_and_next_waits_for_release():
    gate = br.OpenRouterSharedGate()
    key = fingerprint()
    leases = [gate.acquire(key, deadline=time.monotonic() + 2) for _ in range(200)]
    assert all(lease is not None for lease in leases)
    with gate._condition:
        assert gate._states[key].active == 200

    assert gate.acquire(key, deadline=time.monotonic() + 0.01) is None
    acquired = []
    waiter = threading.Thread(target=lambda: acquired.append(
        gate.acquire(key, deadline=time.monotonic() + 2)
    ))
    waiter.start()
    try:
        wait_for(lambda: queued(gate, key) == 1)
        leases[0].release()
        waiter.join(2)
        assert not waiter.is_alive() and acquired[0] is not None
    finally:
        for lease in leases:
            lease.release()
        waiter.join(2)
        if acquired and acquired[0] is not None:
            acquired[0].release()
    with gate._condition:
        assert gate._states[key].active == 0


@pytest.mark.parametrize("operation_id", ["openrouter.responses", "openrouter.chat"])
def test_queued_cancellation_removes_waiter_without_ledger_or_provider_call(operation_id):
    gate = br.OpenRouterSharedGate(max_concurrency=1)
    held = gate.acquire(fingerprint(), deadline=time.monotonic() + 2)
    assert held is not None
    cancelled = threading.Event()
    broker, store, transport = make_broker(openrouter_shared_gate=gate,
                                         judge_models=(CHAT["model"],))
    result = []
    thread = threading.Thread(
        target=lambda: result.append(
            broker.execute(
                replace(context(3), kind="score"), operation_id=operation_id,
                parameters=CHAT if operation_id == "openrouter.chat" else PARAMETERS,
                action_sequence=1, timeout_ms=30_000 if operation_id == "openrouter.chat" else 120_000,
                cancel_requested=cancelled.is_set,
            )
        )
    )
    thread.start()
    wait_for(lambda: queued(gate, fingerprint()) == 1)
    cancelled.set()
    thread.join(2)
    held.release()

    assert not thread.is_alive()
    assert result[0].call["outcome"] == "not_dispatched"
    assert result[0].call["reason"] == "provider_admission_cancelled"
    assert "provider_status" not in result[0].call
    assert store.log == [] and transport.sent == []
    assert queued(gate, fingerprint()) == 0


def test_miner_key_uses_its_credential_gate_and_missing_key_never_retries():
    miner_key = "sk-or-v1-" + "m" * 40
    miner_fingerprint = fingerprint(miner_key)
    gate = br.OpenRouterSharedGate(max_concurrency=1)
    held = gate.acquire(miner_fingerprint, deadline=time.monotonic() + 2)
    assert held is not None
    cancelled = threading.Event()
    broker, store, transport = make_broker(
        openrouter_shared_gate=gate,
        credential_for=lambda _context, _provider: miner_key,
        provider_funding_source_for=lambda _context, _provider: "miner_key",
    )
    results = []
    thread = threading.Thread(
        target=lambda: results.append(
            broker.execute(
                context(31), operation_id="openrouter.responses",
                parameters=PARAMETERS, action_sequence=1, timeout_ms=120_000,
                cancel_requested=cancelled.is_set,
            )
        )
    )
    thread.start()
    wait_for(lambda: queued(gate, miner_fingerprint) == 1)
    cancelled.set()
    thread.join(2)
    held.release()
    assert results[0].call["funding_source"] == "miner_key"
    assert store.log == [] and transport.sent == []

    def unavailable(_context, _provider):
        raise br.BrokerError("miner_credentials_unavailable")

    missing, missing_store, missing_transport = make_broker(
        openrouter_shared_gate=br.OpenRouterSharedGate(1),
        credential_for=unavailable,
        provider_funding_source_for=lambda _context, _provider: "miner_key",
    )
    refused = missing.execute(
        context(32), operation_id="openrouter.responses", parameters=PARAMETERS,
        action_sequence=1, timeout_ms=120_000,
    )
    assert refused.call["error_code"] == "miner_credentials_unavailable"
    assert missing_store.log == [] and missing_transport.sent == []


def test_different_credentials_are_independent_and_idle_state_is_bounded():
    gate = br.OpenRouterSharedGate(
        max_concurrency=1, idle_seconds=0, max_idle_states=1, max_states=2
    )
    key1 = fingerprint("sk-or-v1-" + "a" * 40)
    key2 = fingerprint("sk-or-v1-" + "b" * 40)
    key3 = fingerprint("sk-or-v1-" + "c" * 40)
    lease1 = gate.acquire(key1, deadline=time.monotonic() + 1)
    lease2 = gate.acquire(key2, deadline=time.monotonic() + 1)
    assert lease1 is not None and lease2 is not None
    assert gate.acquire(key3, deadline=time.monotonic() + 0.01) is None
    lease1.release()
    lease2.release()
    lease3 = gate.acquire(key3, deadline=time.monotonic() + 1)
    assert lease3 is not None
    lease3.release()
    assert len(gate._states) <= 2


def test_cooldown_uses_strict_settled_zero_429_and_stale_success_cannot_reset_it():
    gate = br.OpenRouterSharedGate(
        max_concurrency=2, fallback_seconds=(0.04, 0.08)
    )
    key = fingerprint()
    stale_success = gate.acquire(key, deadline=time.monotonic() + 1)
    throttle = gate.acquire(key, deadline=time.monotonic() + 1)
    assert stale_success is not None and throttle is not None
    assert gate.observe_throttle(throttle, br._RETRY_AFTER_ABSENT)
    gate.observe_success(stale_success)
    with gate._condition:
        state = gate._states[key]
        assert state.cooldown_generation == 1
        assert state.throttle_count == 1
        remaining = state.cooldown_until - time.monotonic()
    stale_success.release()
    throttle.release()
    started = time.monotonic()
    admitted = gate.acquire(key, deadline=time.monotonic() + 1)
    assert admitted is not None
    assert time.monotonic() - started >= max(0.0, remaining - 0.015)
    admitted.release()

    invalid = gate.acquire(key, deadline=time.monotonic() + 1)
    assert invalid is not None
    assert not gate.observe_throttle(invalid, None)
    invalid.release()


def test_default_gate_cooldown_isolates_credential():
    gate = br.OpenRouterSharedGate(fallback_seconds=(0.05, 0.1))
    throttled_key = fingerprint("sk-or-v1-" + "a" * 40)
    other_key = fingerprint("sk-or-v1-" + "b" * 40)
    throttled = gate.acquire(throttled_key, deadline=time.monotonic() + 1)
    assert throttled is not None
    assert gate.observe_throttle(throttled, br._RETRY_AFTER_ABSENT)
    throttled.release()
    with gate._condition:
        remaining = gate._states[throttled_key].cooldown_until - time.monotonic()

    other = gate.acquire(other_key, deadline=time.monotonic() + 1)
    assert other is not None
    other.release()
    started = time.monotonic()
    same_key = gate.acquire(throttled_key, deadline=time.monotonic() + 1)
    assert same_key is not None
    assert time.monotonic() - started >= max(0.0, remaining - 0.02)
    same_key.release()


def test_strict_openrouter_429_cools_other_round_but_invalid_hint_does_not():
    rate_limit = {"error": {"code": "rate_limit_exceeded", "message": "limited"}}
    gate = br.OpenRouterSharedGate(
        max_concurrency=1, fallback_seconds=(0.04, 0.08)
    )
    first, _, _ = make_broker(
        transport=FakeTransport([(200, rate_limit)]),
        openrouter_shared_gate=gate,
    )
    before_first = time.monotonic()
    limited = first.execute(
        context(4), operation_id="openrouter.responses", parameters=PARAMETERS,
        action_sequence=1, timeout_ms=120_000,
    )
    assert limited.status == 502
    assert limited.call["provider"] == "openrouter"
    assert limited.call["provider_status"] == 429
    assert limited.call["outcome"] == "settled"
    assert limited.call["actual_microusd"] == 0
    assert limited.call.get("idempotent", False) is False

    # Setup can consume the entire cooldown on a busy worker. Verify the
    # stored deadline and actual dispatch, not time spent in the second call.
    with gate._condition:
        state = gate._states[fingerprint()]
        assert state.cooldown_generation == 1
        until = state.cooldown_until
    assert until >= before_first + 0.04
    sent_at = []

    class TimedTransport(FakeTransport):
        def send(self, **kwargs):
            sent_at.append(time.monotonic())
            return super().send(**kwargs)

    second, _, _ = make_broker(
        transport=TimedTransport([(200, response(id="gen-after-cooldown"))]),
        openrouter_shared_gate=gate,
    )
    assert second.execute(
        context(5), operation_id="openrouter.responses", parameters=PARAMETERS,
        action_sequence=1, timeout_ms=120_000,
    ).status == 200
    assert len(sent_at) == 1 and sent_at[0] >= until

    invalid_gate = br.OpenRouterSharedGate(
        max_concurrency=1, fallback_seconds=(1.0, 1.0)
    )
    invalid, _, _ = make_broker(
        transport=FakeTransport([(200, rate_limit, {"retry-after": "invalid"})]),
        openrouter_shared_gate=invalid_gate,
    )
    result = invalid.execute(
        context(6), operation_id="openrouter.responses", parameters=PARAMETERS,
        action_sequence=1, timeout_ms=120_000,
    )
    assert result.call["retry_after_seconds"] is None
    with invalid_gate._condition:
        assert invalid_gate._states[fingerprint()].cooldown_generation == 0


@pytest.mark.parametrize(
    "error_type,native_code,effective_status",
    [
        ("context_length_exceeded", "invalid_prompt", 400),
        ("max_tokens_exceeded", "server_error", 400),
        ("token_limit_exceeded", "server_error", 400),
        ("string_too_long", "server_error", 400),
        ("invalid_request", "invalid_prompt", 400),
        ("invalid_prompt", "server_error", 400),
        ("authentication", "server_error", 401),
        ("permission_denied", "server_error", 403),
        ("payment_required", "server_error", 402),
        ("rate_limit_exceeded", "rate_limit_exceeded", 429),
        ("refusal", "invalid_prompt", 403),
        ("content_policy_violation", "image_content_policy_violation", 403),
        ("provider_unavailable", "server_error", 502),
        ("provider_overloaded", "server_error", 503),
        ("not_found", "server_error", 404),
        ("precondition_failed", "server_error", 412),
        ("payload_too_large", "server_error", 413),
        ("unprocessable", "server_error", 422),
        ("invalid_image", "server_error", 400),
        ("image_too_large", "server_error", 400),
        ("image_too_small", "server_error", 400),
        ("unsupported_image_format", "server_error", 400),
        ("image_not_found", "server_error", 404),
        ("image_download_failed", "server_error", 400),
        ("timeout", "server_error", 504),
        ("server", "server_error", 500),
        ("unmapped", "server_error", 500),
    ],
)
def test_responses_canonical_error_type_restores_precise_status(
    error_type, native_code, effective_status
):
    document = {
        "id": "resp-documented-error",
        "status": "failed",
        "error": {"code": native_code, "message": "documented provider error"},
        "error_type": error_type,
    }
    response = br.ProviderResponse(
        200, {"content-type": "application/json"}, json.dumps(document).encode()
    )

    effective = br._openrouter_effective_response(response)

    assert effective.status == effective_status
    assert effective.body == response.body


@pytest.mark.parametrize(
    "mutate",
    [
        lambda document: document.update(error_type="future_error"),
        lambda document: document["error"].update(code="invalid_prompt"),
        lambda document: document.update(status="completed"),
        lambda document: document["error"].update(
            metadata={"error_type": "server"}
        ),
        lambda document: document["error"].pop("message"),
        lambda document: document["error"].update(message=""),
        lambda document: document.update(
            choices=[
                {
                    "finish_reason": "error",
                    "error": {"code": 502, "message": "conflict"},
                }
            ]
        ),
    ],
    ids=(
        "unknown-canonical-type",
        "native-code-conflict",
        "nonfailed-status",
        "metadata-type-conflict",
        "missing-message",
        "empty-message",
        "multiple-error-locations",
    ),
)
def test_responses_canonical_error_envelope_fails_closed(mutate):
    document = {
        "id": "resp-malformed-error",
        "status": "failed",
        "error": {"code": "server_error", "message": "provider unavailable"},
        "error_type": "provider_unavailable",
    }
    mutate(document)
    response = br.ProviderResponse(
        200, {"content-type": "application/json"}, json.dumps(document).encode()
    )

    with pytest.raises(operations.OperationResponseError, match="invalid_response"):
        br._openrouter_effective_response(response)


@pytest.mark.parametrize(
    "error_type,native_code,effective_status",
    [
        ("invalid_request", "invalid_prompt", 400),
        ("provider_unavailable", "server_error", 502),
    ],
)
def test_unknown_canonical_failure_cost_stays_uncertain_and_reconcilable(
    monkeypatch, error_type, native_code, effective_status
):
    generation_id = "resp-unknown-cost-" + error_type
    document = {
        "id": generation_id,
        "status": "failed",
        "error": {"code": native_code, "message": "bounded failure"},
        "error_type": error_type,
    }
    monkeypatch.setattr(br, "_openrouter_generation_readback", lambda **_kwargs: None)
    broker, store, transport = make_broker(
        transport=FakeTransport([(200, document)])
    )

    result = broker.execute(
        context(45), operation_id="openrouter.responses", parameters=PARAMETERS,
        action_sequence=1, timeout_ms=120_000,
    )

    call = next(iter(store.calls.values()))
    assert result.call["outcome"] == "uncertain"
    assert result.call["provider_status"] == effective_status
    assert result.call["openrouter_original_http_status"] == 200
    assert result.call["openrouter_effective_error_status"] == effective_status
    assert result.call["openrouter_error_type"] == error_type
    assert call["kind"] == "uncertain"
    assert call["uncertain_doc"]["reason"] == "missing_provider_cost"
    assert call["uncertain_doc"]["call_succeeded"] is False
    assert call["uncertain_doc"]["openrouter_generation_id"] == generation_id
    assert call["uncertain_doc"]["credential_fingerprint"] == fingerprint()
    assert store.log == ["reserve", "dispatch", "uncertain"]
    assert len(transport.sent) == 1


def test_known_canonical_failure_charge_is_settled_without_resend():
    document = {
        "id": "resp-known-cost-error",
        "status": "failed",
        "error": {"code": "server_error", "message": "provider unavailable"},
        "error_type": "provider_unavailable",
        "usage": {"cost": "0.000123"},
    }
    broker, store, transport = make_broker(
        transport=FakeTransport([(200, document)])
    )

    result = broker.execute(
        context(46), operation_id="openrouter.responses", parameters=PARAMETERS,
        action_sequence=1, timeout_ms=120_000,
    )

    call = next(iter(store.calls.values()))
    assert result.call["outcome"] == "settled"
    assert result.call["provider_status"] == 502
    assert result.call["actual_microusd"] == 123
    assert call["kind"] == "settlement"
    assert call["terminal"]["call_succeeded"] is False
    assert store.log == ["reserve", "dispatch", "settle"]
    assert len(transport.sent) == 1


def test_failure_releases_small_override_slot_without_changing_cost():
    gate = br.OpenRouterSharedGate(max_concurrency=1)
    failed = {
        "id": "resp-slot-failure", "status": "failed",
        "error": {"code": "server_error", "message": "provider unavailable"},
        "error_type": "provider_unavailable", "usage": {"cost": "0.000123"},
    }
    broker, store, transport = make_broker(
        transport=FakeTransport([(200, failed), (200, response(id="gen-after-failure"))]),
        openrouter_shared_gate=gate,
    )

    first = broker.execute(
        context(70), operation_id="openrouter.responses", parameters=PARAMETERS,
        action_sequence=1, timeout_ms=120_000,
    )
    with gate._condition:
        assert gate._states[fingerprint()].active == 0
    second = broker.execute(
        context(71), operation_id="openrouter.responses", parameters=PARAMETERS,
        action_sequence=1, timeout_ms=120_000,
    )

    assert first.status == 502 and first.call["actual_microusd"] == 123
    assert second.status == 200 and second.call["actual_microusd"] == 12
    assert store.log == ["reserve", "dispatch", "settle"] * 2
    assert len(transport.sent) == 2
    with gate._condition:
        assert gate._states[fingerprint()].active == 0


def test_canonical_refusal_keeps_policy_classification_with_unknown_cost(
    monkeypatch,
):
    document = {
        "id": "resp-policy-refusal",
        "status": "failed",
        "error": {"code": "invalid_prompt", "message": "request refused"},
        "error_type": "refusal",
    }
    monkeypatch.setattr(br, "_openrouter_generation_readback", lambda **_kwargs: None)
    broker, store, transport = make_broker(
        transport=FakeTransport([(200, document)])
    )

    result = broker.execute(
        context(49), operation_id="openrouter.responses", parameters=PARAMETERS,
        action_sequence=1, timeout_ms=120_000,
    )

    call = next(iter(store.calls.values()))
    assert result.status == 403
    assert result.call["error_code"] == "provider_request_refused"
    assert result.call["provider_status"] == 403
    assert call["kind"] == "uncertain"
    assert call["uncertain_doc"]["call_succeeded"] is False
    assert len(transport.sent) == 1


def test_canonical_authentication_keeps_miner_credential_classification(
    monkeypatch,
):
    miner_key = "sk-or-v1-" + "m" * 40
    document = {
        "id": "resp-miner-authentication",
        "status": "failed",
        "error": {"code": "server_error", "message": "invalid credentials"},
        "error_type": "authentication",
    }
    monkeypatch.setattr(br, "_openrouter_generation_readback", lambda **_kwargs: None)
    broker, store, transport = make_broker(
        transport=FakeTransport([(200, document)]),
        credential_for=lambda _context, _provider: miner_key,
        provider_funding_source_for=lambda _context, _provider: "miner_key",
    )

    result = broker.execute(
        context(50), operation_id="openrouter.responses", parameters=PARAMETERS,
        action_sequence=1, timeout_ms=120_000,
    )

    call = next(iter(store.calls.values()))
    assert result.status == 402
    assert result.call["error_code"] == "miner_credentials_unavailable"
    assert result.call["provider_status"] == 401
    assert call["kind"] == "uncertain"
    assert call["uncertain_doc"]["call_succeeded"] is False
    assert call["uncertain_doc"]["credential_fingerprint"] == fingerprint(miner_key)
    assert miner_key not in json.dumps(call, sort_keys=True)
    assert len(transport.sent) == 1


def test_malformed_response_adaptation_keeps_safe_reconciliation_identity(
    monkeypatch,
):
    generation_id = "resp-malformed-reconcilable"
    document = {
        "id": generation_id,
        "status": "failed",
        "error": {"code": "server_error", "message": "unrecognized failure"},
        "error_type": "future_error",
    }
    monkeypatch.setattr(br, "_openrouter_generation_readback", lambda **_kwargs: None)
    broker, store, transport = make_broker(
        transport=FakeTransport([(200, document)])
    )

    result = broker.execute(
        context(47), operation_id="openrouter.responses", parameters=PARAMETERS,
        action_sequence=1, timeout_ms=120_000,
    )

    call = next(iter(store.calls.values()))
    diagnostics = call["uncertain_doc"]
    assert result.call["outcome"] == "uncertain"
    assert call["kind"] == "uncertain"
    assert diagnostics["reason"] == "missing_provider_cost"
    assert diagnostics["failure_stage"] == "response_adaptation"
    assert diagnostics["error_class"] == "OperationResponseError"
    assert diagnostics["provider_status"] == 200
    assert diagnostics["call_succeeded"] is False
    assert diagnostics["openrouter_generation_id"] == generation_id
    assert diagnostics["credential_fingerprint"] == fingerprint()
    assert HOST_KEYS["openrouter"] not in json.dumps(diagnostics, sort_keys=True)
    assert store.log == ["reserve", "dispatch", "uncertain"]
    assert len(transport.sent) == 1


def test_provider_credential_echo_never_enters_error_diagnostics(monkeypatch):
    document = {
        "id": "resp-credential-echo",
        "status": "failed",
        "error": {
            "code": "server_error",
            "message": "echo " + HOST_KEYS["openrouter"],
        },
        "error_type": "server",
    }
    monkeypatch.setattr(br, "_openrouter_generation_readback", lambda **_kwargs: None)
    broker, store, transport = make_broker(
        transport=FakeTransport([(200, document)])
    )

    result = broker.execute(
        context(48), operation_id="openrouter.responses", parameters=PARAMETERS,
        action_sequence=1, timeout_ms=120_000,
    )

    call = next(iter(store.calls.values()))
    assert result.call["outcome"] == "uncertain"
    assert "openrouter_error_type" not in result.call
    assert "openrouter_original_http_status" not in result.call
    assert call["kind"] == "uncertain"
    assert call["uncertain_doc"]["response_provenance"] == "credential_echo"
    assert HOST_KEYS["openrouter"] not in json.dumps(call, sort_keys=True)
    assert len(transport.sent) == 1


def test_retained_responses_429_pauses_gate_before_billing_readback(
    monkeypatch,
):
    retained_failure = {
        "id": "resp-retained-rate-limit",
        "object": "response",
        "status": "failed",
        "error": {
            "code": "rate_limit_exceeded",
            "message": "sanitized upstream throttle",
        },
        "output": [],
        "usage": None,
    }
    gate = br.OpenRouterSharedGate(
        max_concurrency=2, fallback_seconds=(1.0, 1.0)
    )
    held = gate.acquire(fingerprint(), deadline=time.monotonic() + 2)
    assert held is not None
    readback_entered = threading.Event()
    release_readback = threading.Event()

    def blocked_readback(**_kwargs):
        readback_entered.set()
        assert release_readback.wait(2)
        return None

    monkeypatch.setattr(br, "_openrouter_generation_readback", blocked_readback)
    limited, limited_store, limited_transport = make_broker(
        store=FakeLedgerStore(),
        transport=FakeTransport([(200, retained_failure)]),
        openrouter_shared_gate=gate,
    )
    following, following_store, following_transport = make_broker(
        store=FakeLedgerStore(),
        transport=FakeTransport([(200, response(id="gen-after-readback"))]),
        openrouter_shared_gate=gate,
    )
    results = {}
    limited_thread = threading.Thread(
        target=lambda: results.setdefault(
            "limited",
            limited.execute(
                context(41), operation_id="openrouter.responses",
                parameters=PARAMETERS, action_sequence=1, timeout_ms=120_000,
            ),
        )
    )
    limited_thread.start()
    assert readback_entered.wait(2)
    with gate._condition:
        state = gate._states[fingerprint()]
        assert state.cooldown_generation == 1
        assert state.throttle_count == 1

    cancelled = threading.Event()
    following_thread = threading.Thread(
        target=lambda: results.setdefault(
            "following",
            following.execute(
                context(42), operation_id="openrouter.responses",
                parameters=PARAMETERS, action_sequence=1, timeout_ms=120_000,
                cancel_requested=cancelled.is_set,
            ),
        )
    )
    following_thread.start()
    wait_for(lambda: queued(gate, fingerprint()) == 1)
    held.release()
    time.sleep(0.02)
    assert queued(gate, fingerprint()) == 1
    assert following_store.log == [] and following_transport.sent == []

    cancelled.set()
    following_thread.join(2)
    release_readback.set()
    limited_thread.join(2)

    assert not limited_thread.is_alive() and not following_thread.is_alive()
    assert results["following"].call["outcome"] == "not_dispatched"
    assert results["following"].call["reason"] == "provider_admission_cancelled"
    assert results["limited"].status == 502
    assert results["limited"].call["provider_status"] == 429
    # No usage or billing record proves that the retained generation was free.
    assert results["limited"].call["outcome"] == "uncertain"
    assert "actual_microusd" not in results["limited"].call
    assert limited_store.log == ["reserve", "dispatch", "uncertain"]
    retained = limited_store.calls[results["limited"].call["call_identity"]]
    assert retained["kind"] == "uncertain"
    assert retained["uncertain_doc"]["openrouter_generation_present"] is True
    assert len(limited_transport.sent) == 1
    with gate._condition:
        state = gate._states[fingerprint()]
        assert state.cooldown_generation == 1
        assert state.throttle_count == 1


def test_early_429_pause_does_not_authorize_billed_worker_retry():
    billed_failure = {
        "object": "response",
        "status": "failed",
        "error": {"code": "rate_limit_exceeded", "message": "limited"},
        "output": [],
        "usage": {"cost": "0.000001"},
    }
    gate = br.OpenRouterSharedGate(
        max_concurrency=2, fallback_seconds=(0.01, 0.02)
    )
    broker, store, transport = make_broker(
        transport=FakeTransport([(200, billed_failure)]),
        openrouter_shared_gate=gate,
    )

    result = broker.execute(
        context(43), operation_id="openrouter.responses",
        parameters=PARAMETERS, action_sequence=1, timeout_ms=120_000,
    )

    assert result.call["provider_status"] == 429
    assert result.call["outcome"] == "settled"
    assert result.call["actual_microusd"] == 1
    assert rn.WorkerSocketServer._responses_rate_limit_delay(result.call, 0) is None
    assert store.log == ["reserve", "dispatch", "settle"]
    assert len(transport.sent) == 1
    with gate._condition:
        state = gate._states[fingerprint()]
        assert state.cooldown_generation == 1
        assert state.throttle_count == 1


def test_early_429_pause_does_not_authorize_uncertain_worker_retry():
    free_failure = {
        "object": "response",
        "status": "failed",
        "error": {"code": "rate_limit_exceeded", "message": "limited"},
        "output": [],
        "usage": None,
    }
    gate = br.OpenRouterSharedGate(
        max_concurrency=2, fallback_seconds=(0.01, 0.02)
    )
    store = FakeLedgerStore()

    def fail_settlement(**_kwargs):
        store.log.append("settle")
        raise br.ArenaStoreError("synthetic settlement failure")

    store.settle_call = fail_settlement
    broker, _, transport = make_broker(
        store=store,
        transport=FakeTransport([(200, free_failure)]),
        openrouter_shared_gate=gate,
    )

    result = broker.execute(
        context(44), operation_id="openrouter.responses",
        parameters=PARAMETERS, action_sequence=1, timeout_ms=120_000,
    )

    assert result.call["outcome"] == "uncertain"
    assert rn.WorkerSocketServer._responses_rate_limit_delay(result.call, 0) is None
    assert store.log[:2] == ["reserve", "dispatch"]
    assert store.log[-1] == "uncertain"
    assert len(transport.sent) == 1
    assert next(iter(store.calls.values()))["kind"] == "uncertain"
    with gate._condition:
        state = gate._states[fingerprint()]
        assert state.cooldown_generation == 1
        assert state.throttle_count == 1


class _UndispatchedRecoveryStore(FakeLedgerStore):
    """Model only the exact current-call recovery contract used below."""

    def release_undispatched_call(self, *, run_id, lease_token_hash,
                                 call_identity, call_doc, reason, dispatch_entry_id=None):
        with self.lock:
            call = self.calls[call_identity]
            assert call["run_id"] == run_id
            assert call["provider"] == "openrouter"
            assert call["call_doc"] == call_doc
            assert reason in {"provider_admission_cancelled", "provider_admission_deadline"}
            if dispatch_entry_id is None:
                assert call["kind"] == "reservation"
            else:
                assert call["kind"] == "dispatch"
                assert type(dispatch_entry_id) is int
                assert self.dispatch_result["idempotent"] is False
                assert dispatch_entry_id == self.dispatch_result["dispatch_entry_id"]
            self.release_arguments = {
                "run_id": run_id, "lease_token_hash": lease_token_hash,
                "call_identity": call_identity, "call_doc": dict(call_doc),
                "reason": reason, "dispatch_entry_id": dispatch_entry_id,
            }
            self.log.append("release")
            self.openrouter_capacity += call["amount"]
            call.update(kind="recovery", recovery_doc={
                "reason": reason, "reserved_microusd": call["amount"],
                **({"transport_not_started": True,
                    "undispatched_dispatch_entry_id": dispatch_entry_id}
                   if dispatch_entry_id is not None else {}),
            })
            return {"status": "recovered", "idempotent": False,
                    "call_identity": call_identity, "amount_microusd": 0}


def test_reservation_boundary_oversleep_recovers_without_transport(monkeypatch):
    class SlowStore(_UndispatchedRecoveryStore):
        def reserve_call(self, **kwargs):
            result = super().reserve_call(**kwargs)
            time.sleep(0.06)
            return result

    monkeypatch.setattr(operations, "BUDGET_ADMISSION_MAX_SECONDS", 0.01)
    monkeypatch.setattr(operations, "PROVIDER_BILLING_RECONCILIATION_SECONDS", 0.01)
    monkeypatch.setattr(operations, "PROVIDER_API_TIMEOUT_GRACE_SECONDS", 0.01)
    monkeypatch.setattr(br, "OPENROUTER_SHARED_GATE_MIN_PROVIDER_SECONDS", 0.01)
    broker, store, transport = make_broker(
        store=SlowStore(),
        transport=FakeTransport([(200, response(id="gen-slow-reserve"))]),
        openrouter_shared_gate=br.OpenRouterSharedGate(1),
    )

    result = broker.execute(
        context(7), operation_id="openrouter.responses", parameters=PARAMETERS,
        action_sequence=1, timeout_ms=50,
    )

    assert result.status == 502
    assert result.call["outcome"] == "not_dispatched"
    assert result.call["reason"] == "provider_admission_deadline"
    assert "actual_microusd" not in result.call and "provider_status" not in result.call
    assert store.log == ["reserve", "release"] and transport.sent == []
    call = store.calls[result.call["call_identity"]]
    assert call["kind"] == "recovery" and "actual" not in call and "terminal" not in call
    assert call["recovery_doc"] == {
        "reason": "provider_admission_deadline", "reserved_microusd": call["amount"],
    }
    assert store.release_arguments["lease_token_hash"] == context(7).lease_token_hash
    assert store.release_arguments["dispatch_entry_id"] is None
    assert store.openrouter_capacity == 10_000_000


def test_disconnect_during_reserve_recovers_without_transport():
    cancelled = threading.Event()

    class CancellingStore(_UndispatchedRecoveryStore):
        def reserve_call(self, **kwargs):
            result = super().reserve_call(**kwargs)
            cancelled.set()
            return result

    broker, store, transport = make_broker(
        store=CancellingStore(),
        transport=FakeTransport([(200, response(id="gen-cancel-boundary"))]),
        openrouter_shared_gate=br.OpenRouterSharedGate(1),
    )
    result = broker.execute(
        context(9), operation_id="openrouter.responses", parameters=PARAMETERS,
        action_sequence=1, timeout_ms=120_000,
        cancel_requested=cancelled.is_set,
    )

    assert result.status == 502
    assert result.call["outcome"] == "not_dispatched"
    assert result.call["reason"] == "provider_admission_cancelled"
    assert "actual_microusd" not in result.call and "provider_status" not in result.call
    assert store.log == ["reserve", "release"] and transport.sent == []
    call = store.calls[result.call["call_identity"]]
    assert call["kind"] == "recovery" and "actual" not in call and "terminal" not in call
    assert call["recovery_doc"] == {
        "reason": "provider_admission_cancelled", "reserved_microusd": call["amount"],
    }
    assert store.release_arguments["lease_token_hash"] == context(9).lease_token_hash
    assert store.release_arguments["dispatch_entry_id"] is None
    assert store.openrouter_capacity == 10_000_000


def test_slow_dispatch_marker_recovers_only_owned_unsent_call(monkeypatch):
    class SlowDispatchStore(_UndispatchedRecoveryStore):
        def mark_dispatched(self, **kwargs):
            result = super().mark_dispatched(**kwargs)
            self.dispatch_result = dict(result)
            time.sleep(0.06)
            return result

    monkeypatch.setattr(operations, "BUDGET_ADMISSION_MAX_SECONDS", 0.01)
    monkeypatch.setattr(operations, "PROVIDER_BILLING_RECONCILIATION_SECONDS", 0.01)
    monkeypatch.setattr(operations, "PROVIDER_API_TIMEOUT_GRACE_SECONDS", 0.01)
    monkeypatch.setattr(br, "OPENROUTER_SHARED_GATE_MIN_PROVIDER_SECONDS", 0.01)
    broker, store, transport = make_broker(
        store=SlowDispatchStore(),
        transport=FakeTransport([(200, response(id="gen-slow-dispatch"))]),
        openrouter_shared_gate=br.OpenRouterSharedGate(1),
    )

    result = broker.execute(
        context(8), operation_id="openrouter.responses", parameters=PARAMETERS,
        action_sequence=1, timeout_ms=50,
    )

    assert result.status == 502
    assert result.call["outcome"] == "not_dispatched"
    assert result.call["reason"] == "provider_admission_deadline"
    assert "actual_microusd" not in result.call and "provider_status" not in result.call
    assert store.log == ["reserve", "dispatch", "release"] and transport.sent == []
    call = store.calls[result.call["call_identity"]]
    assert call["kind"] == "recovery" and "actual" not in call and "terminal" not in call
    assert store.dispatch_result["idempotent"] is False
    assert call["recovery_doc"] == {
        "reason": "provider_admission_deadline", "reserved_microusd": call["amount"],
        "transport_not_started": True,
        "undispatched_dispatch_entry_id": store.dispatch_result["dispatch_entry_id"],
    }
    assert store.release_arguments["lease_token_hash"] == context(8).lease_token_hash
    assert store.release_arguments["dispatch_entry_id"] == store.dispatch_result["dispatch_entry_id"]
    assert store.openrouter_capacity == 10_000_000


def test_idle_gate_preserves_short_responses_timeout():
    broker, store, transport = make_broker(
        transport=FakeTransport([(200, response(id="gen-short-timeout"))]),
        openrouter_shared_gate=br.OpenRouterSharedGate(1)
    )

    result = broker.execute(
        context(10), operation_id="openrouter.responses", parameters=PARAMETERS,
        action_sequence=1, timeout_ms=25,
    )

    assert result.status == 200
    assert result.call["outcome"] == "settled"
    assert store.log == ["reserve", "dispatch", "settle"]
    assert len(transport.sent) == 1
    assert 0 < transport.sent[0]["timeout"] <= 0.025


def test_gated_chat_keeps_existing_absolute_provider_deadline(monkeypatch):
    elapsed = time.monotonic()
    monkeypatch.setattr(time, "monotonic", lambda: elapsed)

    class SlowStore(FakeLedgerStore):
        def reserve_call(self, **kwargs):
            nonlocal elapsed
            result = super().reserve_call(**kwargs)
            elapsed += 0.03
            return result

    monkeypatch.setattr(operations, "BUDGET_ADMISSION_MAX_SECONDS", 0.01)
    monkeypatch.setattr(operations, "PROVIDER_BILLING_RECONCILIATION_SECONDS", 0.01)
    monkeypatch.setattr(operations, "PROVIDER_API_TIMEOUT_GRACE_SECONDS", 0.01)
    payload = {
        "id": "gen-chat-timeout",
        "model": "openai/gpt-4o-mini",
        "choices": [],
        "usage": {"cost": "0.000012"},
    }
    broker, store, transport = make_broker(
        store=SlowStore(), transport=FakeTransport([(200, payload)]),
        openrouter_shared_gate=br.OpenRouterSharedGate(1),
    )

    result = broker.execute(
        context(11), operation_id="openrouter.chat", parameters=CHAT,
        action_sequence=1, timeout_ms=50,
    )

    assert result.status == 200
    assert store.log == ["reserve", "dispatch", "settle"]
    assert 0 < transport.sent[0]["timeout"] <= 0.035


@pytest.mark.parametrize("native_status,retry_after,expected_generation", [
    (429, None, 1),
    (429, "2", 1),
    (429, "invalid", 0),
    (502, None, 0),
])
def test_score_chat_native_throttle_controls_same_credential_only(
    native_status, retry_after, expected_generation
):
    gate = br.OpenRouterSharedGate(1, fallback_seconds=(0.02, 0.04))
    headers = {} if retry_after is None else {"retry-after": retry_after}
    payload = {"error": {"code": native_status, "message": "synthetic failure"},
               "usage": {"cost": "0"}}
    broker, store, transport = make_broker(
        transport=FakeTransport([(native_status, payload, headers)]),
        openrouter_shared_gate=gate, judge_models=(CHAT["model"],),
    )
    result = broker.execute(
        replace(context(16), kind="score"), operation_id="openrouter.chat",
        parameters=CHAT, action_sequence=1, timeout_ms=30_000,
    )
    assert result.status == 502
    assert result.call["provider_status"] == native_status
    assert result.call["actual_microusd"] == 0
    assert result.call["outcome"] == "settled"
    assert store.log == ["reserve", "dispatch", "settle"]
    assert len(transport.sent) == 1
    with gate._condition:
        state = gate._states[fingerprint()]
        assert state.active == 0 and not state.waiters
        assert state.cooldown_generation == expected_generation
        if retry_after == "2":
            assert state.cooldown_until - time.monotonic() > 1.8

    # The same host's second credential does not inherit this cooldown.
    other, other_store, other_transport = make_broker(
        transport=FakeTransport([(200, response(id="gen-other-key"))]),
        openrouter_shared_gate=gate,
        credential_for=lambda _context, _provider: "synthetic-other-credential",
    )
    assert other.execute(
        context(17), operation_id="openrouter.responses", parameters=PARAMETERS,
        action_sequence=1, timeout_ms=25,
    ).status == 200
    assert other_store.log == ["reserve", "dispatch", "settle"]
    assert len(other_transport.sent) == 1


@pytest.mark.parametrize("operation_id", ["openrouter.chat", "openrouter.responses"])
def test_score_chat_429_delays_next_broker_then_preserves_successful_cost(operation_id):
    gate = br.OpenRouterSharedGate(1, fallback_seconds=(0.04, 0.08))
    limited, _, _ = make_broker(
        transport=FakeTransport([(429, {"error": {"code": 429}, "usage": {"cost": "0"}})]),
        openrouter_shared_gate=gate, judge_models=(CHAT["model"],),
    )
    assert limited.execute(
        replace(context(18), kind="score"), operation_id="openrouter.chat",
        parameters=CHAT, action_sequence=1, timeout_ms=30_000,
    ).call["provider_status"] == 429
    payload = {"id": "gen-paid-chat", "choices": [], "usage": {"cost": "0.000012"}}
    succeeding, store, transport = make_broker(
        transport=FakeTransport([(200, payload)]), openrouter_shared_gate=gate,
        judge_models=(CHAT["model"],),
    )
    started = time.monotonic()
    result = succeeding.execute(
        replace(context(19), kind="score"), operation_id=operation_id,
        parameters=CHAT if operation_id == "openrouter.chat" else PARAMETERS,
        action_sequence=1, timeout_ms=30_000 if operation_id == "openrouter.chat" else 120_000,
    )
    assert time.monotonic() - started >= 0.025
    assert result.status == 200 and result.call["actual_microusd"] == 12
    assert store.log == ["reserve", "dispatch", "settle"] and len(transport.sent) == 1
    with gate._condition:
        assert gate._states[fingerprint()].active == 0
        assert gate._states[fingerprint()].throttle_count == 0


def test_chat_gate_and_reservation_share_existing_admission_allowance(monkeypatch):
    class BusyStore(FakeLedgerStore):
        def reserve_call(self, **_kwargs):
            self.log.append("reserve")
            return {"status": "budget_busy"}

    now = [100.0]
    gate = br.OpenRouterSharedGate(1)
    acquire = gate.acquire

    def slow_acquire(*args, **kwargs):
        lease = acquire(*args, **kwargs)
        now[0] = 118.0
        return lease

    monkeypatch.setattr(gate, "acquire", slow_acquire)
    monkeypatch.setattr(br.time, "monotonic", lambda: now[0])
    monkeypatch.setattr(br.time, "sleep", lambda _delay: now.__setitem__(0, now[0] + 1.0))
    broker, store, transport = make_broker(
        store=BusyStore(), openrouter_shared_gate=gate,
    )
    result = broker.execute(
        context(20), operation_id="openrouter.chat", parameters=CHAT,
        action_sequence=1, timeout_ms=30_000,
    )
    assert now[0] == 120.0
    assert result.call["outcome"] == "not_dispatched"
    assert store.log == ["reserve"] * 3 and transport.sent == []
    with gate._condition:
        assert gate._states[fingerprint()].active == 0


def test_chat_gate_wait_preserves_full_thirty_second_provider_window(monkeypatch):
    now = [100.0]
    gate = br.OpenRouterSharedGate(1)
    acquire = gate.acquire

    def slow_acquire(*args, **kwargs):
        lease = acquire(*args, **kwargs)
        now[0] = 120.0
        return lease

    monkeypatch.setattr(gate, "acquire", slow_acquire)
    monkeypatch.setattr(br.time, "monotonic", lambda: now[0])
    broker, store, transport = make_broker(
        transport=FakeTransport([(200, {"choices": [], "usage": {"cost": "0.000012"}})]),
        openrouter_shared_gate=gate, judge_models=(CHAT["model"],),
    )
    result = broker.execute(
        replace(context(21), kind="score"), operation_id="openrouter.chat",
        parameters=CHAT, action_sequence=1, timeout_ms=30_000,
    )
    assert result.status == 200 and result.call["actual_microusd"] == 12
    assert transport.sent[0]["timeout"] == 30.0
    assert store.log == ["reserve", "dispatch", "settle"]


def test_invalid_operation_and_action_precede_bad_timeout_conversion():
    broker, store, transport = make_broker(
        openrouter_shared_gate=br.OpenRouterSharedGate(1)
    )
    invalid_operation = broker.execute(
        context(12), operation_id="missing.operation", parameters={},
        action_sequence=0, timeout_ms="bad",
    )
    invalid_action = broker.execute(
        context(13), operation_id="openrouter.responses", parameters=PARAMETERS,
        action_sequence=-1, timeout_ms="bad",
    )

    assert invalid_operation.call["error_code"] == "invalid_request"
    assert invalid_action.call["error_code"] == "invalid_request"
    assert store.log == [] and transport.sent == []


@pytest.mark.parametrize("operation_id,timeout_ms,queue_seconds,total_seconds", [
    ("openrouter.responses", 120_000, 90.0, 185.0),
    ("openrouter.chat", 30_000, 20.0, 95.0),
])
def test_existing_api_budget_bounds_queue(
    monkeypatch, operation_id, timeout_ms, queue_seconds, total_seconds
):
    class DeadlineGate:
        def __init__(self):
            self.deadline = None

        def acquire(self, _fingerprint, *, deadline, cancel_requested=None):
            self.deadline = deadline
            return None

    gate = DeadlineGate()
    monkeypatch.setattr(br.time, "monotonic", lambda: 100.0)
    broker, store, transport = make_broker(openrouter_shared_gate=gate)

    result = broker.execute(
        context(14), operation_id=operation_id,
        parameters=CHAT if operation_id == "openrouter.chat" else PARAMETERS,
        action_sequence=1, timeout_ms=timeout_ms,
    )

    assert gate.deadline == 100.0 + queue_seconds
    assert 20.0 + timeout_ms / 1000.0 + 30.0 + 15.0 == total_seconds
    assert result.call["reason"] == "provider_admission_deadline"
    assert store.log == [] and transport.sent == []


@pytest.mark.parametrize("operation_id", ["openrouter.responses", "openrouter.chat"])
def test_expired_api_deadline_rejects_even_when_gate_is_idle(monkeypatch, operation_id):
    clock = iter((100.0, 100.0, 286.0))
    monkeypatch.setattr(br.time, "monotonic", lambda: next(clock))
    gate = br.OpenRouterSharedGate(1)
    broker, store, transport = make_broker(openrouter_shared_gate=gate)

    result = broker.execute(
        context(15), operation_id=operation_id,
        parameters=CHAT if operation_id == "openrouter.chat" else PARAMETERS,
        action_sequence=1, timeout_ms=120_000,
    )

    assert result.status == 502
    assert result.call["outcome"] == "not_dispatched"
    assert result.call["reason"] == "provider_admission_deadline"
    assert store.log == [] and transport.sent == []
    assert gate._states == {}


def test_one_worker_exhausts_free_429_retries_while_other_nine_complete(
    monkeypatch, tmp_path
):
    rate_limit = {"error": {"code": "rate_limit_exceeded", "message": "limited"}}
    gate = br.OpenRouterSharedGate(
        max_concurrency=2, fallback_seconds=(0.001, 0.001)
    )
    monkeypatch.setattr(rn, "RESPONSES_RATE_LIMIT_BACKOFF_SECONDS", (0.0, 0.0))
    monkeypatch.setattr(rn.secrets, "randbelow", lambda _bound: 0)
    brokers = []
    stores = []
    transports = []
    workers = []

    class Api:
        def __init__(self, broker, run_context):
            self.broker = broker
            self.run_context = run_context

        def provider(self, _run_id, _lease_token, frame):
            return self.broker.execute(self.run_context, **frame).to_document()

    for index in range(10):
        replies = (
            [(200, rate_limit), (200, rate_limit), (200, rate_limit)]
            if index == 0
            else [(200, response(id="gen-batch-%d" % index))]
        )
        broker, store, transport = make_broker(
            store=FakeLedgerStore(),
            transport=FakeTransport(replies),
            openrouter_shared_gate=gate,
        )
        current = lease("shared-gate-%d" % index)
        current.update(
            {
                "run_id": context(index + 20).run_id,
                "assignment_id": context(index + 20).assignment_id,
                "kind": "execute",
            }
        )
        brokers.append(broker)
        stores.append(store)
        transports.append(transport)
        workers.append(
            rn.WorkerSocketServer(
                tmp_path / ("worker-%d.sock" % index),
                Api(broker, context(index + 20)),
                rn.RunState(lease=current, lease_token="token-%d" % index),
            )
        )

    results = [None] * 10

    def run(index: int) -> None:
        results[index] = workers[index]._dispatch(
            "openrouter.responses", PARAMETERS, 120_000
        )

    threads = [threading.Thread(target=run, args=(index,)) for index in range(10)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(5)
        assert not thread.is_alive()

    failed_error, failed_document = results[0]
    assert failed_error is None and failed_document["status"] == 502
    assert len(transports[0].sent) == 3
    assert [call["action_sequence"] for call in workers[0]._state.calls] == [0, 1, 2]
    assert sum(call["actual_microusd"] for call in workers[0]._state.calls) == 0
    assert all(call["outcome"] == "settled" for call in workers[0]._state.calls)

    for index in range(1, 10):
        error, document = results[index]
        assert error is None and document["status"] == 200
        assert len(transports[index].sent) == 1
        assert workers[index]._state.calls[0]["action_sequence"] == 0
        assert workers[index]._state.calls[0]["actual_microusd"] == 12
        assert stores[index].log == ["reserve", "dispatch", "settle"]


@pytest.mark.parametrize("value", ["0", "201", "x", "1.5"])
def test_shared_concurrency_environment_is_strict(monkeypatch, value):
    monkeypatch.setenv("LAB_ARENA_OPENROUTER_MAX_CONCURRENCY", value)
    with pytest.raises(ServiceError):
        _openrouter_shared_concurrency_from_environment()


def test_shared_concurrency_default_needs_no_environment_update(monkeypatch):
    monkeypatch.delenv("LAB_ARENA_OPENROUTER_MAX_CONCURRENCY", raising=False)
    assert _openrouter_shared_concurrency_from_environment() == 200
    monkeypatch.setenv("LAB_ARENA_OPENROUTER_MAX_CONCURRENCY", "4")
    assert _openrouter_shared_concurrency_from_environment() == 4
    monkeypatch.setenv("LAB_ARENA_OPENROUTER_MAX_CONCURRENCY", "200")
    assert _openrouter_shared_concurrency_from_environment() == 200
