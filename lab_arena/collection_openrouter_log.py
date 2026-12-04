"""Content-free worker journal events for measuring OpenRouter throttling across lanes."""

import json
import re
import sys

from lab_arena import broker, code_review_policy


_SOURCES = code_review_policy.OPENROUTER_LIMIT_SOURCES | {
    "upstream_provider_shared_pool", "openrouter_free_tier_per_minute",
}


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
