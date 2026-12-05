"""Content-free worker journal events for measuring OpenRouter throttling across lanes."""

import hashlib
import json
import re
import sys
import time

from lab_arena import broker, code_review_policy


_SOURCES = code_review_policy.OPENROUTER_LIMIT_SOURCES | {
    "upstream_provider_shared_pool", "openrouter_free_tier_per_minute",
}


# Only these labels can cross the worker journal boundary. A vault's HTTP
# error body can contain arbitrary strings even on a pinned connection.
_VAULT_STAGES = {
    "standing_vault_queue_timeout": "local_gate",
    "standing_readback_has_no_receipt": "receipt",
    "vault_unverified": "verification",
    "vault_unreachable": "vault_transport",
    "vault_standing_reservation_unavailable": "authorization",
    "vault_standing_readback_unavailable": "authorization",
    "vault_standing_readback_invalid": "authorization",
    "vault_standing_scope_mismatch": "authorization",
    "vault_caller_unauthorized": "authorization",
    "standing_vault_receipt_missing": "receipt",
    "standing_vault_receipt_invalid": "receipt",
}
_TRANSPORT_REASONS = {"connect_timeout", "pool_timeout", "connect_error", "read_timeout",
                      "write_timeout", "transport_error", "provider_transport_error", "identity_or_boot", "base_owner"}


def vault_attempt(operation, scope, timing, *, error=None, result=None):
    """One standing exchange, including local admission. No keys, URLs or provider text."""
    ended = time.monotonic_ns()
    try:
        started = timing["started"]
        admitted = timing.get("admitted")
        job = scope["job"].encode()
        request = scope["request"].encode()
        event = {
            "event": "collection_vault_attempt", "operation": operation,
            "job_tag": hashlib.sha256(job).hexdigest()[:24],
            "call_tag": hashlib.sha256(job + b"\0" + request).hexdigest()[:24],
            "elapsed_ms": (ended - started) // 1_000_000,
        }
        if admitted is not None or (error is not None and error.code == "standing_vault_queue_timeout"):
            event["gate_ms"] = ((admitted if admitted is not None else ended) - started) // 1_000_000
        if error is not None:
            reason = error.code if error.code in _VAULT_STAGES else "other_vault_error"
            event.update(stage=_VAULT_STAGES.get(reason, "vault"), reason=reason,
                         forwarded=error.forwarded)
            if error.reason in _TRANSPORT_REASONS:
                event["reason"] = error.reason
                if error.reason == "provider_transport_error":
                    event["stage"] = "provider"
            if type(error.status) is int and 100 <= error.status <= 599:
                event["vault_http_status"] = error.status
            phases = error.timings_ms
        else:
            event["stage"] = "provider"
            event["reason"] = "provider_transport_error" if "transport_error" in result else "response"
            phases = result.get("timings_ms")
            if type(result.get("status")) is int and 100 <= result["status"] <= 599:
                event["provider_http_status"] = result["status"]
        if isinstance(phases, dict):
            for phase in ("authorization", "provider"):
                value = phases.get(phase)
                if type(value) is int and 0 <= value <= 3_600_000:
                    event[phase + "_ms"] = value
        sys.stderr.write(json.dumps(event, separators=(",", ":")) + "\n")
    except (OSError, ValueError, TypeError, AttributeError, KeyError, OverflowError):
        pass  # Diagnostics must never change the disposition of a paid call.


def _limit_fields(body, status, headers):
    observation = code_review_policy.provider_response_observation(
        body, raw_http_status=status, known_sources=_SOURCES,
    )
    fields = {"limit_source": observation["provider_limit_source"]}
    error = body.get("error")
    metadata = {}
    if isinstance(error, dict) and type(error.get("code")) is int and error["code"] == status:
        if isinstance(error.get("metadata"), dict):
            metadata = error["metadata"]
    if status == 402 and metadata.get("reason") == "in_flight_budget_exhausted":
        fields["reason"] = "in_flight_budget_exhausted"
    error_type = metadata.get("error_type", body.get("error_type"))
    if error_type in ("rate_limit_exceeded", "provider_overloaded"):
        fields["error_type"] = error_type
    code = metadata.get("provider_code")
    if code in ("rate_limited", "rate_limit_exceeded", "insufficient_quota",
                "tokens_per_minute", "requests_per_minute", "too_many_requests"):
        fields["provider_code"] = code
    # OpenRouter may put rate-limit headers inside error.metadata.headers.
    # Only numeric limits and a parsed duration may enter the log.
    embedded = metadata.get("headers")
    limits = {k.lower(): v for k, v in embedded.items()} if isinstance(embedded, dict) else {}
    limits.update((k.lower(), v) for k, v in headers.items())
    retry_header = limits.get("retry-after")
    if isinstance(retry_header, str) and len(retry_header) <= 128:
        retry = broker._retry_after_seconds(limits)
        if type(retry) is int:
            fields["retry_after_seconds"] = retry
    for header, name in (("x-ratelimit-limit", "limit"), ("x-ratelimit-remaining", "remaining"),
                         ("x-ratelimit-reset", "reset_unix_ms")):
        value = limits.get(header)
        if isinstance(value, str) and re.fullmatch(r"[0-9]{1,13}", value):
            fields[name] = int(value)
    return fields


def record(*, model, route, payer, started_ms, ended_ms, status, outcome, body=None, headers=None):
    """Emit one terminal record per POST, before receipt writes or generation lookups."""
    event = dict(event="collection_openrouter_post", model=model, route=route, payer=payer,
                 started_ms=started_ms, ended_ms=ended_ms, status=status, outcome=outcome)
    try:
        if outcome == "response" and status in (402, 429):
            event.update(_limit_fields(body, status, headers))
        sys.stderr.write(json.dumps(event, separators=(",", ":")) + "\n")
    except (OSError, ValueError, OverflowError):
        pass  # Diagnostic parsing or a closed journal must never affect a paid call.
