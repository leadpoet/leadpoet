"""Pinned OpenRouter routes and wire format for the matched December 4 evaluations."""
from decimal import Decimal, InvalidOperation
from hashlib import sha256
import json

from lab_arena import ranked_cases


SONNET = "anthropic/claude-sonnet-5.5"
OPUS = "anthropic/claude-opus-5.5"
MODELS = (SONNET, OPUS)
ROUTES = dict.fromkeys(MODELS, "google-vertex/global")
REVISIONS = {SONNET: SONNET + "-20260928", OPUS: OPUS + "-20260921"}
CAPS_MICROUSD = {SONNET: 3_890_000, OPUS: 7_770_000}
MAX_TURNS = 64
MAX_OUTPUT_TOKENS = 4096
SECONDS_PER_EPISODE = 300
# OpenRouter's request prices are dollars per million tokens and per request.
PRICE_LIMITS = {SONNET: (2, 10), OPUS: (4, 20)}
REQUIRED_PARAMETERS = {"response_format", "structured_outputs", "max_tokens"}


def provider_policy(model):
    prompt, completion = PRICE_LIMITS[model]
    return {"only": [ROUTES[model]], "zdr": True, "data_collection": "deny", "allow_fallbacks": False,
            "require_parameters": True, "max_price": {"prompt": prompt, "completion": completion, "request": 0}}


def validate_catalog(model, endpoint):
    """Called after the public catalog reader matched the revision and strict ZDR inventory."""
    if not REQUIRED_PARAMETERS.issubset(endpoint.get("supported_parameters") or ()):
        raise ValueError("ranked endpoint is missing structured output or token limits")
    prices = endpoint.get("pricing")
    if not isinstance(prices, dict) or prices.get("overrides"):
        raise ValueError("ranked endpoint has unknown or tiered pricing")
    # No typed content, search, cache controls or server-side tools can be requested.
    # Reject a charge for any new component that could apply to ordinary text.
    limits = provider_policy(model)["max_price"]
    try:
        for key in ("prompt", "completion", "request", "internal_reasoning", "input_cache_read"):
            rate = Decimal(str(prices[key] if key in ("prompt", "completion") else prices.get(key, 0)))
            ceiling = limits["prompt"] if key == "input_cache_read" else limits.get(key, 0)
            if not rate.is_finite() or not 0 <= rate <= Decimal(ceiling) / (1 if key == "request" else 1_000_000):
                raise ValueError("ranked endpoint exceeds its reviewed tariff")
    except (InvalidOperation, KeyError, TypeError) as exc:
        raise ValueError("ranked endpoint price is invalid") from exc


def digest(value):
    return sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False,
                             allow_nan=False).encode("utf-8")).hexdigest()


def build_request(fixture, model, messages, response_format):
    case = fixture.case
    if case not in ranked_cases.cases() or model not in ROUTES:
        raise ValueError("unregistered ranked case or model")
    if (len(messages) % 2 or not 2 <= len(messages) <= 2 * MAX_TURNS
            or digest(messages[:2]) != case.ranked_initial_messages_sha256
            or digest(response_format) != ranked_cases.ACTION_SCHEMA_SHA256):
        raise ValueError("ranked request differs from the pinned input or schema")
    for index, message in enumerate(messages[2:]):
        if (message.get("role") != ("user" if index % 2 else "assistant")
                or set(message) != {"role", "content"} or not isinstance(message["content"], str)):
            raise ValueError("invalid ranked campaign turn")
    # Vertex does not advertise temperature. Keep this difference visible in the manifest.
    return {"model": model, "messages": messages, "response_format": response_format,
            "max_tokens": MAX_OUTPUT_TOKENS, "provider": provider_policy(model), "usage": {"include": True}}
