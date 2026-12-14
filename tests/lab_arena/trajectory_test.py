"""Bounded Arena trajectory validation and provider projections."""

from __future__ import annotations

import base64
import json
import math
from types import SimpleNamespace

import pytest

from lab_arena import contracts, telemetry, trajectory
from lab_arena.broker import BrokerResult
from lab_arena.service import ArenaService, ServiceError
from lab_arena.store import ArenaStoreError, hash_lease_token


def test_event_redacts_credentials_nul_nonfinite_and_hidden_reasoning():
    document = trajectory.event(
        "runtime.stderr",
        {
            "text": "before\x00 authorization=Bearer-secret after",
            "api_key": "should-not-survive",
            "prompt_tokens": 42,
            "run_id": "spoofed-run",
            "ratio": math.inf,
            "nested": {"reasoning": "private chain", "ok": True},
        },
        occurred_at="2026-09-25T12:00:00-07:00",
    )

    assert document["occurred_at"] == "2026-09-25T19:00:00.000Z"
    assert document["content"]["api_key"] == "[REDACTED]"
    assert document["content"]["nested"]["reasoning"] == "[REDACTED]"
    assert document["content"]["prompt_tokens"] == 42
    assert document["content"]["run_id"] == "[DERIVED_BY_GATEWAY]"
    assert document["content"]["ratio"] is None
    assert "\x00" not in document["content"]["text"]
    assert "Bearer-secret" not in document["content"]["text"]
    json.dumps(document, allow_nan=False)


def test_redact_text_replaces_exact_secret_before_chunking():
    secret = "lease-secret-crossing-a-future-chunk-boundary"
    redacted = trajectory.redact_text("prefix " + secret + " suffix", (secret,))
    assert secret not in redacted
    assert redacted == "prefix [REDACTED] suffix"


def test_redact_text_skips_credential_regexes_for_plain_large_text(monkeypatch):
    def unexpected_scan(_text):
        raise AssertionError("plain text should use the marker fast path")

    monkeypatch.setattr(trajectory, "_redact_quoted_sensitive_values", unexpected_scan)
    text = "Public company history. " * 740

    assert trajectory.redact_text(text) == text


@pytest.mark.parametrize("text,expected", [
    ('{"passwd":"example"}', '{"passwd":"[REDACTED]"}'),
    ("basıc dTpw", "[REDACTED]"),
    ("apı-key=example", "apı-key=[REDACTED]"),
])
def test_redact_text_preserves_ambiguous_credential_redaction(text, expected):
    assert trajectory.redact_text(text) == expected


def test_redact_text_materializes_exact_secret_iterable_once():
    secret = "ordinary-value-1234"
    source = "prefix " + secret + " suffix"
    assert trajectory.redact_text(source, (item for item in (secret,))) == (
        "prefix [REDACTED] suffix"
    )


def test_redact_text_scrubs_structured_and_url_credentials_but_keeps_models():
    text = (
        'json={"api_key":"actual-secret-value","Authorization":'
        '"Bearer bearer-secret-value"} '
        'url=https://example.test/path?api_key=url-secret-value&mode=one '
        'keys=sk-or-v1-abcdefghijklmnopqrst sk-abcdefghijklmnopqrst '
        'model=openai/gpt-6-luna'
    )
    redacted = trajectory.redact_text(text)
    for secret in (
        "actual-secret-value",
        "bearer-secret-value",
        "url-secret-value",
        "sk-or-v1-abcdefghijklmnopqrst",
        "sk-abcdefghijklmnopqrst",
    ):
        assert secret not in redacted
    assert "openai/gpt-6-luna" in redacted


@pytest.mark.parametrize(
    "mutation",
    [
        {"run_id": "spoof"},
        {"lease_token": "spoof"},
        {"runner_hotkey": "5" * 48},
    ],
)
def test_validate_event_rejects_caller_identity(mutation):
    document = trajectory.event("runtime.started", {})
    document.update(mutation)
    with pytest.raises(trajectory.TrajectoryError, match="caller identity"):
        trajectory.validate_event(document)


def test_batch_and_event_caps_are_enforced():
    events = [trajectory.event("runtime.stdout", {"sequence": index}) for index in range(33)]
    with pytest.raises(trajectory.TrajectoryError, match="count"):
        trajectory.validate_batch({"events": events})
    with pytest.raises(trajectory.TrajectoryError, match="too large"):
        trajectory.event(
            "runtime.stdout",
            {"text": "x" * 9000, "other": "y" * 9000},
        )


def test_provider_projection_keeps_useful_shape_without_large_or_hidden_content():
    request = trajectory.provider_request_content(
        {
            "operation_id": "openrouter.responses",
            "action_sequence": 7,
            "timeout_ms": 300_000,
            "parameters": {
                "model": "openai/gpt-6-luna",
                "input": [{"role": "user", "content": "a" * 20_000}],
                "reasoning": "secret",
            },
        }
    )
    assert request["model"] == "openai/gpt-6-luna"
    assert request["parameters"]["reasoning"] == "[REDACTED]"
    assert request["parameters"]["input"]["count"] == 1
    assert "[TRUNCATED]" in request["parameters"]["input"]["latest"][0]["content"]

    response_body = json.dumps(
        {"output": [{"content": "answer"}], "reasoning": "private"}
    ).encode()
    response = trajectory.provider_response_content(
        {
            "status": 200,
            "headers": {"authorization": "never-project"},
            "body_b64": base64.b64encode(response_body).decode(),
            "call": {
                "call_identity": "sha256:" + "a" * 64,
                "provider": "openrouter",
                "provider_status": 200,
                "provider_attempt": 1,
            },
        },
        elapsed_ms=123,
    )
    assert response["response"]["output"]["latest"][0]["content"] == "answer"
    assert "reasoning" not in response["response"]
    assert "headers" not in response
    assert len(json.dumps(response)) < trajectory.MAX_EVENT_BYTES


def test_provider_projection_keeps_latest_action_and_survives_unicode_bounds():
    messages = [
        {"role": "user", "content": "old-%d" % index}
        for index in range(20)
    ]
    messages[-1]["content"] = "latest-ICP-action " + "\U0001f642" * 4000
    content = trajectory.provider_request_content(
        {
            "operation_id": "openrouter.chat",
            "action_sequence": 20,
            "timeout_ms": 120_000,
            "parameters": {
                "model": "openai/gpt-6-luna",
                "messages": messages,
                ("\U0001f642" * 80): "value",
            },
        }
    )
    event = trajectory.event("provider.request", content)
    assert content["parameters"]["messages"]["count"] == 20
    assert "latest-ICP-action" in json.dumps(
        content["parameters"]["messages"]["latest"]
    )
    assert len(json.dumps(event)) < trajectory.MAX_EVENT_BYTES


def test_large_provider_response_keeps_latest_output_and_usage_metadata():
    body = {
        "id": "response-1",
        "status": "completed",
        "model": "openai/gpt-6-luna",
        "usage": {"input_tokens": 100, "output_tokens": 50},
        "output": [
            {"type": "message", "content": "old"},
            {"type": "message", "content": "latest " + "x" * 20_000},
        ],
        "padding": "z" * 20_000,
        "reasoning": "must not appear",
    }
    response = trajectory.provider_response_content(
        {
            "status": 200,
            "body_b64": base64.b64encode(json.dumps(body).encode()).decode(),
            "call": {"provider": "openrouter", "provider_status": 200},
        },
        elapsed_ms=99,
    )
    assert response["response"]["usage"]["input_tokens"] == 100
    assert response["response"]["output"]["count"] == 2
    assert "latest" in json.dumps(response["response"]["output"]["latest"])
    assert "must not appear" not in json.dumps(response)
    trajectory.event("provider.response", response)


def test_provider_projection_retains_compact_error_and_job_metadata():
    body = {
        "job_id": "job-123", "requestId": "search-123", "status": "failed",
        "code": "invalid_request", "message": "No matching page",
        "detail": "api_key=never-retain-this", "success": False,
        "data": {"progress": 2, "secret": "never-retain-this-either"},
        "results": [{"url": str(index)} for index in range(9)],
    }
    content = trajectory.provider_response_content(
        {"status": 400, "body_b64": base64.b64encode(json.dumps(body).encode()).decode()},
        elapsed_ms=10,
    )
    projected = content["response"]
    assert projected["job_id"] == "job-123"
    assert projected["requestId"] == "search-123"
    assert projected["code"] == "invalid_request"
    assert projected["message"] == "No matching page"
    assert projected["success"] is False
    assert projected["data"]["progress"] == 2
    assert projected["results"]["omitted_items"] == 6
    assert "never-retain" not in json.dumps(content)
    trajectory.event("provider.response", content)


def test_provider_projection_marks_omissions_and_metadata_fallback():
    request = trajectory.provider_request_content({
        "operation_id": "openrouter.chat", "parameters": {
            "messages": [{"role": "user", "content": "text"}] * 12,
        },
    })
    assert request["parameters"]["messages"]["omitted_items"] == 9
    for raw, expected in ((b"<html>page</html>", "non_json_or_invalid_encoding"),
                          (b"x" * 300_000, "body_limit")):
        content = trajectory.provider_response_content(
            {"status": 200, "body_b64": base64.b64encode(raw).decode()},
            elapsed_ms=1,
        )
        assert content["response_omitted"] == expected
    assert trajectory._fit_content(
        {"one": "x" * 4096, "two": "y" * 4096}, {"http_status": 200}
    ) == {"http_status": 200, "projection_fallback": True}


def _service_for_trajectory(store, broker=None):
    service = object.__new__(ArenaService)
    service._store = store
    service._require_round_ownership = lambda round_id: None
    if broker is not None:
        service._broker_for = lambda round_id: broker
        service._hot_round = lambda round_id: {"round_id": round_id, "configuration_doc": {}}
    return service


def _run():
    return {
        "run_id": "run-1",
        "assignment_id": "assignment-1",
        "round_id": "round-1",
        "submission_id": "submission-1",
        "miner_hotkey": "5" * 48,
        "runner_hotkey": "6" * 48,
        "stage": 1,
        "icp_position": 2,
        "attempt": 1,
        "kind": "execute",
    }


def test_service_trajectory_passes_only_lease_hash_and_sanitized_events():
    calls = []

    class Store:
        get_run = staticmethod(lambda run_id: _run() if run_id == "run-1" else None)

        @staticmethod
        def append_trajectory_events(run_id, lease_hash, events):
            calls.append((run_id, lease_hash, events))
            return {
                "status": "accepted", "accepted": len(events),
                "inserted": len(events), "existing": 0,
            }

    service = _service_for_trajectory(Store())
    document = {"events": [trajectory.event("runtime.started", {"ok": True})]}
    result = service.handle_trajectory("run-1", "lease-token", document)
    assert result["accepted"] == 1
    assert calls[0][0:2] == ("run-1", hash_lease_token("lease-token"))
    assert "run_id" not in calls[0][2][0]

    with_secret = {
        "events": [
            trajectory.event(
                "runtime.stderr", {"text": "leaked lease-token value"}
            )
        ]
    }
    service.handle_trajectory("run-1", "lease-token", with_secret)
    assert "lease-token" not in calls[-1][2][0]["content"]["text"]

    Store.append_trajectory_events = staticmethod(
        lambda *_args: {"status": "stale"}
    )
    with pytest.raises(ServiceError, match="lease_stale"):
        service.handle_trajectory("run-1", "wrong-token", document)
    with pytest.raises(ServiceError, match="runtime events required"):
        service.handle_trajectory(
            "run-1",
            "lease-token",
            {"events": [trajectory.event("provider.request", {})]},
        )


@pytest.mark.parametrize(
    ("kinds", "finish_status", "inserted", "existing", "status", "expected_flags"),
    [
        (["runtime.started"], None, 1, 0, "accepted", (True, False, False)),
        (["runtime.finished"], None, 1, 0, "accepted", (False, True, False)),
        (["runtime.finished"], "accepted", 1, 0, "accepted", (False, True, False)),
        *[
            (["runtime.finished"], cause, 1, 0, "accepted", (False, True, True))
            for cause in contracts.TERMINAL_CAUSES if cause != "accepted"
        ],
        (["runtime.finished"], "unknown", 1, 0, "accepted", (False, True, False)),
        (["runtime.finished"], ["model_error"], 1, 0, "accepted", (False, True, False)),
        (["runtime.provider_error", "runtime.started"], None, 2, 0, "accepted", (True, False, False)),
        (["runtime.error"], None, 1, 0, "accepted", (False, False, True)),
        (["runtime.error", "runtime.stdout"], None, 1, 1, "accepted", (False, False, True)),
        (["runtime.finished", "runtime.stdout"], "model_error", 1, 1, "accepted", (False, True, True)),
        (["runtime.finished"], "model_error", 0, 1, "accepted", None),
        (["runtime.error"], None, 0, 1, "accepted", None),
        (["runtime.stdout"], None, 1, 0, "accepted", None),
        (["runtime.error"], None, 0, 0, "stale", None),
    ],
)
def test_runtime_upload_telemetry_only_after_new_accepted_lifecycle_batch(
    monkeypatch, kinds, finish_status, inserted, existing, status, expected_flags,
):
    run = dict(_run(),
        run_id="run-2026-10-04-1",
        round_id="arena-2026-10-04",
        submission_id="baseline-2026-10-04",
        runner_hotkey="5FNVgRnrxMibhcBGEAaajGrYjsaCn441a5HuGUBUNnxEBLo9",
        lease_token_hash=hash_lease_token("lease-token"),
    )

    class Store:
        get_run = staticmethod(lambda _run_id: run)

        @staticmethod
        def append_trajectory_events(_run_id, lease_hash, events):
            assert lease_hash == hash_lease_token("lease-token")
            return {
                "status": status, "accepted": len(events),
                "inserted": inserted, "existing": existing,
            }

    service = _service_for_trajectory(Store())
    observed = []
    monkeypatch.setattr(
        telemetry, "record_runtime_upload", lambda **kwargs: observed.append(kwargs),
    )
    document = {"events": [
        trajectory.event(kind, {
            "run_id": "forged-run", "runner_hotkey": "forged-validator",
            "message": "private-runtime-content",
            **({"status": finish_status} if kind == "runtime.finished" and finish_status is not None else {}),
        }) for kind in kinds
    ]}

    if status == "stale":
        with pytest.raises(ServiceError, match="lease_stale"):
            service.handle_trajectory(run["run_id"], "lease-token", document)
    else:
        service.handle_trajectory(run["run_id"], "lease-token", document)
    if expected_flags is None:
        assert observed == []
    else:
        assert observed == [{
            "inserted_count": inserted,
            "replayed_count": existing,
            "has_started": expected_flags[0],
            "has_finished": expected_flags[1],
            "has_error": expected_flags[2],
            "run_identity": {
                "arena.run_id": run["run_id"],
                "arena.round_id": run["round_id"],
                "arena.submission_id": run["submission_id"],
                "arena.runner_hotkey": run["runner_hotkey"],
                "arena.stage": run["stage"],
                "arena.icp_position": run["icp_position"],
                "arena.attempt": run["attempt"],
            },
        }]


def test_runtime_upload_telemetry_excludes_wrong_lease_and_invalid_batch(monkeypatch):
    run = dict(_run(), lease_token_hash=hash_lease_token("lease-token"))
    calls = []

    class Store:
        get_run = staticmethod(lambda _run_id: run)

        @staticmethod
        def append_trajectory_events(_run_id, lease_hash, events):
            calls.append(lease_hash)
            return {"status": "stale"}

    service = _service_for_trajectory(Store())
    observed = []
    monkeypatch.setattr(
        telemetry, "record_runtime_upload", lambda **kwargs: observed.append(kwargs),
    )
    document = {"events": [trajectory.event("runtime.error", {"message": "private"})]}

    with pytest.raises(ServiceError, match="lease_stale"):
        service.handle_trajectory(run["run_id"], "wrong-token", document)
    with pytest.raises(ServiceError, match="trajectory_invalid"):
        service.handle_trajectory(run["run_id"], "lease-token", {"events": []})
    assert calls == [hash_lease_token("wrong-token")]
    assert observed == []


def test_provider_trajectory_failures_never_change_provider_result():
    class Store:
        get_run = staticmethod(lambda run_id: _run())

        @staticmethod
        def append_trajectory_events(*_args):
            raise ArenaStoreError("diagnostics unavailable")

    expected = BrokerResult(
        200,
        {"content-type": "application/json"},
        b'{"answer":"ok"}',
        {
            "call_identity": "sha256:" + "a" * 64,
            "provider": "openrouter",
            "provider_status": 200,
            "provider_attempt": 1,
        },
    )
    broker = SimpleNamespace(execute=lambda *_args, **_kwargs: expected)
    service = _service_for_trajectory(Store(), broker)
    frame = {
        "operation_id": "openrouter.chat",
        "parameters": {
            "model": "openai/gpt-4o-mini",
            "messages": [{"role": "user", "content": "hello"}],
        },
        "timeout_ms": 120_000,
        "action_sequence": 3,
    }

    assert service.handle_provider("run-1", "lease-token", frame) == expected.to_document()


@pytest.mark.parametrize("http_status", [200, 403, 502])
def test_provider_trajectory_records_request_and_bounded_terminal_status(http_status):
    persisted = []

    class Store:
        get_run = staticmethod(lambda run_id: _run())

        @staticmethod
        def append_trajectory_events(_run_id, _lease_hash, events):
            persisted.extend(events)
            return {
                "status": "accepted", "accepted": len(events),
                "inserted": len(events), "existing": 0,
            }

    result = BrokerResult(
        http_status,
        {},
        json.dumps({"answer": "ok"}).encode(),
        {
            "call_identity": "sha256:" + "a" * 64,
            "operation_id": "openrouter.chat",
            "provider": "openrouter",
            "provider_status": http_status,
            "provider_attempt": 2,
            "error_code": None if http_status == 200 else "provider_unavailable",
        },
    )
    service = _service_for_trajectory(
        Store(), SimpleNamespace(execute=lambda *_args, **_kwargs: result)
    )
    frame = {
        "operation_id": "openrouter.chat",
        "parameters": {
            "model": "openai/gpt-4o-mini",
            "messages": [{"role": "user", "content": "private prompt"}],
        },
        "timeout_ms": 120_000,
        "action_sequence": 9,
    }

    returned = service.handle_provider("run-1", "lease-token", frame)
    assert returned == result.to_document()
    assert [item["kind"] for item in persisted] == [
        "provider.request", "provider.response"
    ]
    assert persisted[0]["content"]["model"] == "openai/gpt-4o-mini"
    assert persisted[1]["content"]["call"]["call_identity"].startswith("sha256:")
    assert persisted[1]["content"]["call"]["provider_status"] == http_status
