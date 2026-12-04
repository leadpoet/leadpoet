import json
from contextlib import contextmanager
from types import SimpleNamespace

import pytest

from lab_arena import broker, collection_vault
from lab_arena.collection_broker import CollectionCallError
from scripts.summarize_collection_throttles import summarize
from tests.lab_arena.collection_provider_capture_before_receipt_test import Database, MODEL, call, make_broker


@pytest.mark.parametrize("status,metadata,expected", [
    (429, {"limit_source": "upstream_provider_shared_pool", "provider_code": "rate_limited"},
     {"limit_source": "upstream_provider_shared_pool", "provider_code": "rate_limited"}),
    (429, {"limit_source": "openrouter_free_tier_per_minute", "headers": {
        "X-RateLimit-Remaining": "0", "X-RateLimit-Reset": "1792448640000", "Retry-After": "11"}},
     {"limit_source": "openrouter_free_tier_per_minute", "remaining": 0, "reset_unix_ms": 1792448640000}),
    (402, {"limit_source": "openrouter_in_flight_budget"}, {"limit_source": "openrouter_in_flight_budget"}),
    (402, {"reason": "in_flight_budget_exhausted"}, {"limit_source": "unknown", "reason": "in_flight_budget_exhausted"}),
    (429, {"headers": {"X-RateLimit-Limit": "private-detail"}, "limit_source": ["private-detail"]},
     {"limit_source": "unknown"}),
])
def test_refusals_record_one_safe_terminal_event_before_receipt(status, metadata, expected, capsys):
    meter = make_broker(Database(fail_receipt=True), events=[])
    body = {"error": {"code": status, "metadata": metadata, "message": "private-detail"}}
    meter.transport.response = broker.ProviderResponse(status, {"Retry-After": "3", "X-Private": "private-detail"},
                                                       json.dumps(body).encode())
    with pytest.raises(RuntimeError, match="receipt database outage"):
        call(meter)
    raw = capsys.readouterr().err
    event = json.loads(raw)
    assert "private-detail" not in raw and "test-key" not in raw
    assert event == {
        "event": "collection_openrouter_post", "outcome": "response", "payer": "miner", "model": MODEL,
        "route": meter.routes[MODEL], "started_ms": event["started_ms"], "ended_ms": event["ended_ms"],
        "status": status, "retry_after_seconds": 3, **expected,
    }
    assert 0 < event["started_ms"] <= event["ended_ms"]


@pytest.mark.parametrize("body,provenance,outcome", [
    (b"bad-json", None, "response"), (b'{"error":"test-key"}', None, "withheld"),
    (b"{}", "response_too_large", "withheld"),
])
def test_unverified_responses_never_attribute_a_reason(body, provenance, outcome, capsys):
    meter = make_broker(Database(), events=[])
    meter.transport.response = broker.ProviderResponse(429, {}, body, internal_provenance=provenance)
    with pytest.raises(CollectionCallError):
        call(meter)
    event = json.loads(capsys.readouterr().err)
    assert event["outcome"] == outcome
    assert event.get("limit_source") == ("unknown" if outcome == "response" else None)


def test_sealed_post_timing_excludes_local_gate_wait(monkeypatch):
    clock = [1_000_000]
    monkeypatch.setattr(collection_vault.time, "time_ns", lambda: clock[0])

    @contextmanager
    def gate(timeout):
        clock[0] += 50_000_000
        yield timeout

    seen = []
    def send(document, scope, timeout):
        seen.append(request.post_started_ms)
        return {"receipt": {}}

    request = collection_vault.StandingRequest(SimpleNamespace(standing_call=send), "job", "lease", "generate-1", gate=gate)
    request.call({"method": "POST"}, 60)
    request.call({"method": "GET"}, 60)
    assert seen == [51, 51]


def test_transport_interruption_records_observed_status_once_without_retry(capsys):
    meter = make_broker(Database(), events=[])
    sent = []
    def send(**kwargs):
        sent.append(kwargs["method"])
        raise broker.ProviderTransportError("private-detail", observed_status=429)
    meter.transport = SimpleNamespace(send=send)
    with pytest.raises(CollectionCallError, match="reservation retained"):
        call(meter)
    raw = capsys.readouterr().err
    event = json.loads(raw)
    assert sent == ["POST"] and event["outcome"] == "transport_error" and event["status"] == 429
    assert "limit_source" not in event and "private-detail" not in raw


def test_broken_journal_preserves_successful_paid_receipt(monkeypatch):
    from lab_arena import collection_openrouter_log
    events = []
    meter = make_broker(Database(events=events), events=events)
    def broken_write(_line):
        raise BrokenPipeError()
    monkeypatch.setattr(collection_openrouter_log, "sys", SimpleNamespace(stderr=SimpleNamespace(write=broken_write)))
    assert call(meter)["model"] == MODEL
    assert events == ["reserve", "receipt", "usage"]


def test_overlap_counts_cross_worker_responses_and_preserves_unknown_outcomes():
    def row(start, end, status, outcome="response", reason=None, route="a"):
        return json.dumps(dict(event="collection_openrouter_post", model="model", route=route,
                               started_ms=start, ended_ms=end, status=status, outcome=outcome,
                               limit_source=reason), separators=(",", ":"))

    rows = list(summarize([
        row(3, 4, 429, reason="unknown"), row(1, 5, 200), row(4, 7, 402, reason="openrouter_in_flight_budget"),
        row(8, 9, 429, "transport_error"), row(None, 4, None, "not_forwarded"), row(2, 10, 200, route="b"),
        "unrelated worker output",
    ]))
    assert [(r["route"], r["overlap"], r["calls"], r["responses"], r["pct_429"]) for r in rows] == [
        ("a", "1", 2, 1, 0.0), ("a", "2-4", 2, 2, 50.0), ("b", "1", 1, 1, 0.0),
    ]
    assert rows[1]["reasons_429"] == {"unknown": 1} and rows[1]["in_flight_budget_402"] == 1
