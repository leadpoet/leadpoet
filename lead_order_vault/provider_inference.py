"""The narrowly scoped provider-inference operation for the measured vault.

This is intentionally not a general HTTP proxy.  A caller supplies a
provider-scoped, miner-opted-in grant and a sealed key; the measured image
selects the provider, method and path from this table.  The gateway still
authorizes the exact request before the key is opened.  A grant can change
the model, workflow and output shape without changing this module, but it
cannot change the egress authority.
"""

from __future__ import annotations

import base64
import hashlib
import json
import math
import re
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation, ROUND_CEILING
from typing import Any, Mapping

from . import envelope as env
from .tools import TOOLS


NAMESPACE = "provider_inference"
PURPOSE = "provider_inference_v1"
TRAINING_CHAT = "provider_inference.training_chat.v1"
_TRAINING_REQUEST = re.compile(r"generate-[1-9][0-9]{0,8}")
METHOD = "POST"
MAX_BODY_BYTES = 1024 * 1024
# The longest one provider call may take. Slow routes and long reasoning need
# minutes; docker-compose.yml's stop grace covers this plus the request read.
MAX_TIMEOUT_SECONDS = 900.0
MAX_RESPONSE_BYTES = 16 * 1024 * 1024
# The most output tokens any chat call may ask for: above nearly every model's
# own output limit, so a longer answer needs no release. The consent grant's
# max charge (training) or the evaluation call cap bounds what max_price
# names. A separately priced reasoning rate, which max_price cannot name, is
# bounded only by this ceiling; the gateway's tariff checks refuse such routes.
MAX_OPENROUTER_TOKENS = 131_072
MAX_AUTHORIZED_CALL_MICROUSD = 10_000_000_000
_SHA256 = re.compile(r"^sha256:[0-9a-f]{64}$")
_TEXT = re.compile(r"^[^\x00\r\n]{1,160}$")
_HOTKEY = re.compile(r"^[123456789ABCDEFGHJKLMNPQRSTUVWXYZabcdefghijkmnopqrstuvwxyz]{40,64}$")
_REGIONS = frozenset({"eu", "global"})
_MODEL = re.compile(r"(?:\*|[A-Za-z0-9][A-Za-z0-9._/-]{0,159})")
_TOOL_NAME = re.compile(r"^[A-Za-z_][A-Za-z0-9_-]{0,63}$")
_TOOL_ID = re.compile(r"^[^\x00\r\n]{1,128}$")
_TOOL_TEXT = re.compile(r"^[^\x00\r\n]{1,1024}$")
_CONSENT_SCOPES = {
    "openrouter": "leadpoet.provider_inference.v1",
    "decisionmodels": "leadpoet.decisionmodels_key.v1",
}
_PERMIT_SCHEMA = "leadpoet.provider_cost_permit.v1"
_OPENROUTER_PRICE_COMPONENTS = frozenset(("prompt", "completion", "request"))
_OPENROUTER_MAX_TOKEN_PRICE = Decimal("1000")
_OPENROUTER_REQUEST_PRICE = Decimal("0")


@dataclass(frozen=True)
class ProviderPolicy:
    provider: str
    host: str
    path: str
    envelope_kind: str


# Only operations already reviewed for the provider's inference endpoint are
# admitted.  OpenRouter's Responses route is deliberately absent until the
# existing client and privacy checks support it. Decision Models requests are
# validated against their consent-bound enrollment and then refused: see
# DECISIONMODELS_REFUSAL.
POLICIES = {
    "openrouter": ProviderPolicy(
        "openrouter", TOOLS["openrouter"].host, "/api/v1/chat/completions", "standing-paid"
    ),
    "decisionmodels": ProviderPolicy(
        "decisionmodels", "api.decisionmodels.io", "/v1/systemone", "decisionmodels-enrollment"
    ),
}


# This build cannot bound a Decision Models key's spend by itself.  The
# provider takes no per-request price ceiling, the vault pins no tariff, and
# the vault keeps no ledger of the miner's signed total. A gateway permit
# would therefore be the only limit, so even a fully validated request is
# refused before the gateway is asked, the key is opened or anything is sent.
# Enrollment and revocation are unaffected. A measured release that enforces
# the total and the per-call charge inside the vault must replace this refusal
# before Decision Models enrollments can be funded.
DECISIONMODELS_REFUSAL = "decisionmodels_vault_spend_cap_required"


class InferenceError(ValueError):
    """Safe request validation failure; never includes a key or prompt."""


def _sha256(value: bytes) -> str:
    return "sha256:" + hashlib.sha256(value).hexdigest()


def _text(value: Any, field: str) -> str:
    if not isinstance(value, str) or not _TEXT.fullmatch(value):
        raise InferenceError(field + "_invalid")
    return value


def _hash(value: Any, field: str) -> str:
    if not isinstance(value, str) or not _SHA256.fullmatch(value):
        raise InferenceError(field + "_invalid")
    return value


def consent_document(*, provider: str, model: str, region: str, task_scope: str,
                     miner_hotkey: str, spend_limit_microusd: int) -> dict[str, Any]:
    """Build the non-secret opt-in recorded in a normal collection registration."""

    if provider not in _CONSENT_SCOPES or not isinstance(model, str) or not _MODEL.fullmatch(model):
        raise InferenceError("consent_invalid")
    if region not in _REGIONS or not _TEXT.fullmatch(task_scope):
        raise InferenceError("consent_invalid")
    if not _HOTKEY.fullmatch(miner_hotkey):
        raise InferenceError("consent_invalid")
    if type(spend_limit_microusd) is not int or not 1 <= spend_limit_microusd <= MAX_AUTHORIZED_CALL_MICROUSD:
        raise InferenceError("consent_invalid")
    return {
        "scope": _CONSENT_SCOPES[provider],
        "miner_hotkey": miner_hotkey,
        "provider": provider,
        "model": model,
        "region": region,
        "task_scope": task_scope,
        "opt_in": True,
        "spend_limit_microusd": spend_limit_microusd,
    }


def consent_sha256(consent: Mapping[str, Any]) -> str:
    return _sha256(env.canonical(consent))


def _decimal(value: Any, field: str) -> Decimal:
    if isinstance(value, bool) or not isinstance(value, (int, float, str)):
        raise InferenceError(field + "_invalid")
    try:
        result = Decimal(str(value))
    except (InvalidOperation, ValueError):
        raise InferenceError(field + "_invalid") from None
    if not result.is_finite() or result < 0:
        raise InferenceError(field + "_invalid")
    return result


def _micro_ceiling(value: Decimal) -> int:
    return int(value.to_integral_value(rounding=ROUND_CEILING))


def call_liability_microusd(prices: Mapping[str, Any], prompt_bytes: int, max_tokens: int) -> int:
    """Worst-case micro-USD for one OpenRouter call at its ``max_price`` ceilings.

    Prices are USD per million tokens and USD per request. Every UTF-8 byte of
    the wire counts as one prompt token: an overestimate that needs no
    tokenizer and no provider-side fallback price.
    """
    return (_micro_ceiling(_decimal(prices["prompt"], "provider_prompt_price") * prompt_bytes)
            + _micro_ceiling(_decimal(prices["completion"], "provider_completion_price") * max_tokens)
            + _micro_ceiling(_decimal(prices["request"], "provider_request_price") * 1_000_000))


# Chat options any OpenRouter chat path may set, each with its check. They
# change how the model writes, not what a call may bill: max_tokens, the
# max_price ceilings and the call's spend limit still bound it. OpenRouter
# bills reasoning as output inside max_tokens on most providers and derives
# each effort level from max_tokens; a request that turns reasoning on for a
# route whose provider bills it separately takes that risk with its route
# choice. Every other field is refused, including fields OpenRouter adds
# later: new fields have brought paid work (plugins, web search, fallback
# models, service tiers, predicted outputs, a second token limit) that
# max_tokens and max_price do not bound.
CHAT_REASONING_EFFORTS = frozenset({"none", "minimal", "low", "medium", "high", "xhigh", "max"})
MAX_CHAT_STOP_SEQUENCES = 4
MAX_CHAT_STOP_CHARS = 256
_INT32_LIMIT = 2**31  # a type bound on counts, not a limit on use


def _chat_number(value: Any, low: float, high: float) -> bool:
    # Compare ints exactly: math.isfinite overflows on a huge int.
    return (not isinstance(value, bool)
            and (isinstance(value, int) or isinstance(value, float) and math.isfinite(value))
            and low <= value <= high)


def _chat_range(low: float, high: float):
    return lambda value, max_tokens: _chat_number(value, low, high)


def _chat_choice(*choices: str):
    return lambda value, max_tokens: isinstance(value, str) and value in choices


def _chat_stop(value: Any, max_tokens: int) -> bool:
    stops = [value] if isinstance(value, str) else value
    return (isinstance(stops, list) and 1 <= len(stops) <= MAX_CHAT_STOP_SEQUENCES
            and all(isinstance(stop, str) and 1 <= len(stop) <= MAX_CHAT_STOP_CHARS for stop in stops))


def chat_reasoning(value: Any, max_tokens: int) -> bool:
    """A reasoning setting whose own budget, if any, stays below the request's max_tokens."""

    if not isinstance(value, dict) or not value or set(value) - {"enabled", "effort", "max_tokens", "exclude"}:
        return False
    if any(key in value and type(value[key]) is not bool for key in ("enabled", "exclude")):
        return False
    if "effort" in value and (not isinstance(value["effort"], str) or value["effort"] not in CHAT_REASONING_EFFORTS):
        return False
    if "max_tokens" in value and ("effort" in value or type(value["max_tokens"]) is not int
                                  or not 0 <= value["max_tokens"] < max_tokens):
        return False
    # Off means off: no budget or effort rides along with it.
    return value.get("enabled") is not False or not {"effort", "max_tokens"} & set(value)


CHAT_OPTIONS = {
    "temperature": _chat_range(0.0, 2.0),
    "top_p": _chat_range(0.0, 1.0),
    "top_k": lambda value, max_tokens: type(value) is int and 0 <= value < _INT32_LIMIT,
    "frequency_penalty": _chat_range(-2.0, 2.0),
    "presence_penalty": _chat_range(-2.0, 2.0),
    "repetition_penalty": _chat_range(0.0, 2.0),
    "min_p": _chat_range(0.0, 1.0),
    "top_a": _chat_range(0.0, 1.0),
    "seed": lambda value, max_tokens: type(value) is int and -(2**63) <= value < 2**63,
    "stop": _chat_stop,
    "verbosity": _chat_choice("low", "medium", "high", "xhigh", "max"),
    "reasoning": chat_reasoning,
}


# Models that bill each web search they run, a charge max_price does not name:
# Perplexity Sonar, OpenAI's search-preview and deep-research models, and
# legacy "-online" ids. Matched by name, the only signal in the wire.
_SEARCH_BILLED_MODEL = re.compile(r"^perplexity/|search|deep-research|online", re.IGNORECASE)


def chat_model(value: Any) -> bool:
    """One exact model id. No ':' variant suffix (':online' adds billed web
    search), no wildcard, no auto router (it picks the model itself) and no
    model that bills its own searches."""
    return (isinstance(value, str) and bool(_MODEL.fullmatch(value))
            and value.lower() not in {"*", "auto", "openrouter/auto"}
            and not _SEARCH_BILLED_MODEL.search(value))


_REASONING_DETAIL_TYPES = frozenset({"reasoning.text", "reasoning.summary", "reasoning.encrypted"})
_REASONING_DETAIL_KEYS = frozenset({"type", "text", "summary", "data", "signature", "id", "format", "index"})


def _reasoning_details(value: Any) -> bool:
    # The reasoning blocks a model returned, passed back unchanged on its own
    # assistant turn so a reasoning model can continue a tool call. OpenRouter's
    # documented flat items only; their bytes count toward the prompt.
    return (isinstance(value, list) and 1 <= len(value) <= 64
            and all(isinstance(item, dict) and item.get("type") in _REASONING_DETAIL_TYPES
                    and not set(item) - _REASONING_DETAIL_KEYS
                    and all(item[key] is None or type(item[key]) in (str, int) for key in item)
                    for item in value))


def strict_response_format(value: Any) -> bool:
    if value is None:
        return True
    if not isinstance(value, dict) or set(value) != {"type", "json_schema"} or value["type"] != "json_schema":
        return False
    schema = value["json_schema"]
    return (
        isinstance(schema, dict)
        and set(schema) == {"name", "strict", "schema"}
        and isinstance(schema["name"], str)
        and 1 <= len(schema["name"]) <= 64
        and schema["strict"] is True
        and isinstance(schema["schema"], dict)
    )


def _decode_body(value: Any) -> bytes:
    if not isinstance(value, str):
        raise InferenceError("body_invalid")
    try:
        body = base64.b64decode(value, validate=True)
    except (ValueError, TypeError):
        raise InferenceError("body_invalid") from None
    if not 1 <= len(body) <= MAX_BODY_BYTES:
        raise InferenceError("body_invalid")
    return body


def _parse_json(body: bytes) -> dict[str, Any]:
    try:
        document = json.loads(body)
    except (ValueError, UnicodeError, RecursionError):
        raise InferenceError("body_json_invalid") from None
    if not isinstance(document, dict) or not isinstance(document.get("model"), str):
        raise InferenceError("body_shape_invalid")
    _text(document["model"], "model")
    if document.get("provider") is not None:
        policy = document["provider"]
        if not isinstance(policy, dict) or set(policy) - {
            "only", "zdr", "allow_fallbacks", "data_collection", "require_parameters", "max_price",
            "enforce_distillable_text",
        }:
            raise InferenceError("provider_policy_invalid")
        if (
            not isinstance(policy.get("only"), list)
            or len(policy["only"]) != 1
            or not isinstance(policy["only"][0], str)
            or not policy["only"][0]
            or policy.get("zdr") is not True
            or policy.get("allow_fallbacks") is not False
            or policy.get("data_collection") != "deny"
            or policy.get("require_parameters") is not True
            or policy.get("enforce_distillable_text", True) is not True
        ):
            raise InferenceError("provider_policy_invalid")
        prices = policy.get("max_price")
        if not isinstance(prices, dict) or set(prices) != _OPENROUTER_PRICE_COMPONENTS:
            raise InferenceError("provider_price_invalid")
        prompt = _decimal(prices["prompt"], "provider_prompt_price")
        completion = _decimal(prices["completion"], "provider_completion_price")
        request = _decimal(prices["request"], "provider_request_price")
        if (prompt > _OPENROUTER_MAX_TOKEN_PRICE
                or completion > _OPENROUTER_MAX_TOKEN_PRICE
                or request != _OPENROUTER_REQUEST_PRICE):
            raise InferenceError("provider_price_invalid")
    return document


def _validate_openrouter_tool(tool: Any) -> str:
    """Validate a declaration for a client-executed function, never a plugin."""

    if not isinstance(tool, dict) or set(tool) != {"type", "function"} or tool["type"] != "function":
        raise InferenceError("openrouter_tools_invalid")
    function = tool["function"]
    if not isinstance(function, dict) or set(function) - {"name", "description", "parameters"}:
        raise InferenceError("openrouter_tools_invalid")
    name = function.get("name")
    if not isinstance(name, str) or not _TOOL_NAME.fullmatch(name):
        raise InferenceError("openrouter_tools_invalid")
    description = function.get("description")
    if description is not None and (not isinstance(description, str) or not _TOOL_TEXT.fullmatch(description)):
        raise InferenceError("openrouter_tools_invalid")
    parameters = function.get("parameters")
    if not isinstance(parameters, dict) or parameters.get("type") != "object":
        raise InferenceError("openrouter_tools_invalid")
    if set(parameters) - {"type", "properties", "required", "additionalProperties", "description"}:
        raise InferenceError("openrouter_tools_invalid")
    properties = parameters.get("properties", {})
    if not isinstance(properties, dict) or len(properties) > 64:
        raise InferenceError("openrouter_tools_invalid")
    required = parameters.get("required", [])
    if not isinstance(required, list) or len(required) > len(properties) or any(
        not isinstance(item, str) or item not in properties for item in required
    ):
        raise InferenceError("openrouter_tools_invalid")
    if "additionalProperties" in parameters and not isinstance(parameters["additionalProperties"], bool):
        raise InferenceError("openrouter_tools_invalid")
    if "description" in parameters and (
        not isinstance(parameters["description"], str) or not _TOOL_TEXT.fullmatch(parameters["description"])
    ):
        raise InferenceError("openrouter_tools_invalid")
    return name


def _validate_openrouter_messages(messages: Any, tool_names: set[str], *, training=False) -> None:
    if not isinstance(messages, list) or not 1 <= len(messages) <= 128:
        raise InferenceError("messages_invalid")
    declared_calls: set[str] = set()
    for message in messages:
        if not isinstance(message, dict) or "role" not in message:
            raise InferenceError("messages_invalid")
        role = message["role"]
        if role in {"system", "user"}:
            if set(message) != {"role", "content"} or not isinstance(message["content"], str) or not message["content"]:
                raise InferenceError("messages_invalid")
            continue
        if role == "assistant":
            fields = {"role", "content", "tool_calls"} | ({"reasoning_details"} if training else set())
            if set(message) - fields or "content" not in message:
                raise InferenceError("messages_invalid")
            if "reasoning_details" in message and not _reasoning_details(message["reasoning_details"]):
                raise InferenceError("messages_invalid")
            content = message["content"]
            calls = message.get("tool_calls")
            # The frozen sales runner normalizes null content to "" on tool turns.
            if content is not None and (
                not isinstance(content, str) or (not content and not (training and calls))
            ):
                raise InferenceError("messages_invalid")
            if calls is None:
                if content is None:
                    raise InferenceError("messages_invalid")
                continue
            if not isinstance(calls, list) or not 1 <= len(calls) <= (32 if training else 16):
                raise InferenceError("messages_invalid")
            for call in calls:
                if not isinstance(call, dict) or set(call) != {"id", "type", "function"} or call["type"] != "function":
                    raise InferenceError("messages_invalid")
                call_id = call["id"]
                function = call["function"]
                if not isinstance(call_id, str) or not _TOOL_ID.fullmatch(call_id) or call_id in declared_calls:
                    raise InferenceError("messages_invalid")
                if not isinstance(function, dict) or set(function) != {"name", "arguments"}:
                    raise InferenceError("messages_invalid")
                if function["name"] not in tool_names or not isinstance(function["arguments"], str):
                    raise InferenceError("messages_invalid")
                if len(function["arguments"].encode("utf-8")) > 64 * 1024:
                    raise InferenceError("messages_invalid")
                declared_calls.add(call_id)
            continue
        if role == "tool":
            if set(message) != {"role", "tool_call_id", "content"}:
                raise InferenceError("messages_invalid")
            if (
                not isinstance(message["tool_call_id"], str)
                or message["tool_call_id"] not in declared_calls
                or not isinstance(message["content"], str)
                or not message["content"]
            ):
                raise InferenceError("messages_invalid")
            continue
        raise InferenceError("messages_invalid")


def training_chat(body: bytes, request: str) -> dict[str, Any]:
    """Run the same closed wire contract before reservation and inside the vault."""
    if not isinstance(request, str) or not _TRAINING_REQUEST.fullmatch(request):
        raise InferenceError("training_request_invalid")
    if not body or len(body) > MAX_BODY_BYTES:
        raise InferenceError("body_invalid")
    return _validate_openrouter_body(body, _parse_json(body), training=True)


def _validate_openrouter_body(body: bytes, document: Mapping[str, Any], *, training=False) -> dict[str, Any]:
    """Return the bounded tariff and liability for one client-tool chat call."""

    allowed = {
        "model", "messages", "max_tokens", "provider", "response_format", "temperature", "top_p", "seed", "tools"
    }
    if training:
        # The worker freezes each request's settings in its replayable experiment
        # and the gateway decides which it accepts. Any shared chat option may
        # ride along; no plugins, URLs, remote tools or other billing knobs. The
        # claim reports the effort, so reasoning keeps this exact, visible shape.
        allowed |= {"usage", "tool_choice", "parallel_tool_calls"} | set(CHAT_OPTIONS)
        effort = document.get("reasoning")
        if (not isinstance(effort, dict) or set(effort) != {"effort", "exclude"}
                or effort["effort"] not in CHAT_REASONING_EFFORTS or effort["exclude"] is not False
                or document.get("usage") != {"include": True} or document["usage"]["include"] is not True
                or type(document.get("parallel_tool_calls", False)) is not bool):
            raise InferenceError("training_settings_invalid")
    elif "enforce_distillable_text" in (document.get("provider") or {}):
        raise InferenceError("provider_policy_invalid")
    if set(document) - allowed or not {"model", "messages", "max_tokens", "provider"} <= set(document):
        raise InferenceError("openrouter_wire_invalid")
    if not chat_model(document["model"]):
        raise InferenceError("openrouter_model_invalid")
    max_tokens = document["max_tokens"]
    if isinstance(max_tokens, bool) or not isinstance(max_tokens, int) or not 1 <= max_tokens <= MAX_OPENROUTER_TOKENS:
        raise InferenceError("max_tokens_invalid")
    for key in sorted(set(document) & set(CHAT_OPTIONS)):
        if not CHAT_OPTIONS[key](document[key], max_tokens):
            raise InferenceError(key + "_invalid")
    tools = document.get("tools")
    tool_names: set[str] = set()
    if tools is not None:
        if not isinstance(tools, list) or not 1 <= len(tools) <= 16:
            raise InferenceError("openrouter_tools_invalid")
        for tool in tools:
            name = _validate_openrouter_tool(tool)
            if name in tool_names:
                raise InferenceError("openrouter_tools_invalid")
            tool_names.add(name)
    choice = document.get("tool_choice", "auto")
    if choice not in ("auto", "none", "required") and not (
        isinstance(choice, dict) and set(choice) == {"type", "function"} and choice["type"] == "function"
        and isinstance(choice["function"], dict) and set(choice["function"]) == {"name"}
        and isinstance(choice["function"]["name"], str) and choice["function"]["name"] in tool_names
    ):
        raise InferenceError("tool_choice_invalid")
    _validate_openrouter_messages(document["messages"], tool_names, training=training)
    if not strict_response_format(document.get("response_format")):
        raise InferenceError("response_format_invalid")
    policy = document["provider"]
    if not isinstance(policy, dict):
        raise InferenceError("provider_policy_invalid")
    # The request price is zero here (_parse_json), so this is prompt plus completion.
    liability = max(1, call_liability_microusd(policy["max_price"], len(body), max_tokens))
    return {
        "liability_microusd": liability,
        "provider_route": policy["only"][0],
    }


def _validate_decisionmodels_body(document: Mapping[str, Any]) -> None:
    """Keep the dormant provider permit limited to the reviewed SystemOne shape."""

    if set(document) != {"model", "state", "questions"}:
        raise InferenceError("decisionmodels_wire_invalid")
    if not isinstance(document["state"], (str, dict)) or not document["state"]:
        raise InferenceError("decisionmodels_state_invalid")
    if not isinstance(document["questions"], dict) or not document["questions"]:
        raise InferenceError("decisionmodels_questions_invalid")


def _validate_permit(permit: Any, provider: str, model: str, region: str, total: int) -> tuple[int, str]:
    if not isinstance(permit, dict) or set(permit) != {
        "schema", "provider", "model", "region", "max_call_microusd", "proof_sha256"
    }:
        raise InferenceError("provider_permit_invalid")
    if permit["schema"] != _PERMIT_SCHEMA or permit["provider"] != provider or permit["region"] != region:
        raise InferenceError("provider_permit_invalid")
    if permit["model"] not in {"*", model}:
        raise InferenceError("provider_permit_invalid")
    max_call = permit["max_call_microusd"]
    if isinstance(max_call, bool) or not isinstance(max_call, int) or not 1 <= max_call <= min(total, MAX_AUTHORIZED_CALL_MICROUSD):
        raise InferenceError("provider_permit_invalid")
    _hash(permit["proof_sha256"], "provider_permit_proof")
    # The gateway must independently verify this proof.  The vault binds its
    # exact permit and hash into the admission MAC, but never invents proof.
    return max_call, _sha256(env.canonical(permit))


def parse_document(document: Mapping[str, Any]) -> tuple[
    str, dict[str, Any], dict[str, Any], bytes, dict[str, Any], float, int
]:
    """Validate the transport-independent inference request.

    The outer request has no URL or caller headers.  This keeps the measured
    operation from becoming a user-controlled proxy.
    """

    if not isinstance(document, Mapping) or set(document) - {
        "envelope", "consent", "grant", "registration", "body_b64", "timeout_seconds", "max_response_bytes"
    } or not {"envelope", "consent", "grant", "body_b64"} <= set(document):
        raise InferenceError("request_invalid")
    envelope = document["envelope"]
    grant = document["grant"]
    consent = document["consent"]
    if not isinstance(envelope, str) or not envelope.startswith(env.PREFIX):
        raise InferenceError("envelope_invalid")
    if not isinstance(consent, dict):
        raise InferenceError("consent_invalid")
    if not isinstance(grant, dict):
        raise InferenceError("grant_invalid")
    if "registration" in document and not isinstance(document["registration"], dict):
        raise InferenceError("registration_invalid")
    body = _decode_body(document["body_b64"])
    parsed = _parse_json(body)
    if "timeout_seconds" not in document or "max_response_bytes" not in document:
        raise InferenceError("explicit_limits_required")
    timeout = document["timeout_seconds"]
    if isinstance(timeout, bool) or not isinstance(timeout, (int, float)) or not 0 < timeout <= MAX_TIMEOUT_SECONDS:
        raise InferenceError("timeout_invalid")
    max_bytes = document["max_response_bytes"]
    if isinstance(max_bytes, bool) or not isinstance(max_bytes, int) or not 0 < max_bytes <= MAX_RESPONSE_BYTES:
        raise InferenceError("max_response_bytes_invalid")
    return envelope, consent, grant, body, parsed, float(timeout), max_bytes


def _validate_openrouter_registration(
    registration: Mapping[str, Any] | None,
    *,
    registration_hash: str,
    consent: Mapping[str, Any],
    consent_hash: str,
    miner_hotkey: str,
    grant: Mapping[str, Any],
) -> None:
    """Require the exact signed live registration behind a standing-paid seal."""

    if not isinstance(registration, Mapping) or set(registration) != {
        "schema_version", "scope", "round_id", "hotkey", "timestamp", "request_id", "body", "signature"
    }:
        raise InferenceError("registration_invalid")
    if (
        registration["schema_version"] != "leadpoet.lab_arena.signed_request.v1"
        or registration["scope"] != "lab_arena.collection.register.v1"
        or registration["hotkey"] != miner_hotkey
        or not isinstance(registration["body"], Mapping)
    ):
        raise InferenceError("registration_scope_invalid")
    if registration_hash != _sha256(env.canonical(registration)):
        raise InferenceError("registration_hash_mismatch")
    body = registration["body"]
    consent_in_body = body.get("provider_inference_consent")
    if (
        body.get("task_scope") != grant["task_scope"]
        or body.get("task_scope") != "sales_sandbox"
        or body.get("spend_limit_microusd") != consent.get("spend_limit_microusd")
        or body.get("provider_inference_consent_sha256") != consent_hash
        or consent_in_body != dict(consent)
        or not isinstance(body.get("credentials_sha256"), str)
        or not _SHA256.fullmatch(body["credentials_sha256"])
        or not isinstance(body.get("terms_sha256"), str)
        or not _SHA256.fullmatch(body["terms_sha256"])
    ):
        raise InferenceError("registration_scope_invalid")
    if set(consent) != {
        "scope", "miner_hotkey", "provider", "model", "region", "task_scope",
        "opt_in", "spend_limit_microusd",
    } or consent.get("provider") != "openrouter" or consent.get("region") != "global":
        raise InferenceError("consent_scope_invalid")


def validate_grant(
    grant: Mapping[str, Any],
    *,
    envelope: str,
    consent: Mapping[str, Any],
    header: Any,
    body: bytes,
    parsed: Mapping[str, Any],
    boot_id: str,
    registration: Mapping[str, Any] | None = None,
) -> tuple[ProviderPolicy, dict[str, Any]]:
    """Bind the gateway decision inputs to this exact sealed key/wire."""

    fields = {
        "namespace", "purpose", "job", "lease", "request", "provider", "route",
        "model", "workflow", "task_scope", "region", "consent_sha256", "envelope_hash",
        "request_hash", "miner_hotkey", "opt_in", "liability", "registration_hash",
    }
    if not isinstance(grant, Mapping) or set(grant) != fields:
        raise InferenceError("grant_invalid")
    if grant["namespace"] != NAMESPACE or grant["purpose"] != PURPOSE:
        raise InferenceError("grant_scope_invalid")
    provider = grant["provider"]
    policy = POLICIES.get(provider)
    if policy is None or grant["route"] != policy.path:
        raise InferenceError("provider_route_invalid")
    for field in ("job", "lease", "request", "model", "workflow", "task_scope"):
        _text(grant[field], field)
    if grant["region"] not in _REGIONS:
        raise InferenceError("region_invalid")
    if grant["opt_in"] is not True:
        raise InferenceError("explicit_opt_in_required")
    consent_hash = _hash(grant["consent_sha256"], "consent_hash")
    registration_hash = grant["registration_hash"]
    if provider == "openrouter":
        registration_hash = _hash(registration_hash, "registration_hash")
    elif registration_hash is not None:
        raise InferenceError("registration_hash_invalid")
    envelope_hash = _hash(grant["envelope_hash"], "envelope_hash")
    request_hash = _hash(grant["request_hash"], "request_hash")
    digest = _sha256(body)
    if request_hash != digest or envelope_hash != _sha256(envelope.encode("utf-8")):
        raise InferenceError("request_binding_invalid")
    total = consent.get("spend_limit_microusd") if isinstance(consent, Mapping) else None
    if isinstance(total, bool) or not isinstance(total, int) or not 1 <= total <= MAX_AUTHORIZED_CALL_MICROUSD:
        raise InferenceError("consent_budget_invalid")
    liability = grant["liability"]
    if not isinstance(liability, dict) or "max_charge_microusd" not in liability:
        raise InferenceError("liability_invalid")
    max_call = liability["max_charge_microusd"]
    if isinstance(max_call, bool) or not isinstance(max_call, int) or not 1 <= max_call <= min(total, MAX_AUTHORIZED_CALL_MICROUSD):
        raise InferenceError("max_call_invalid")
    miner_hotkey = grant["miner_hotkey"]
    if not isinstance(miner_hotkey, str) or not _HOTKEY.fullmatch(miner_hotkey):
        raise InferenceError("miner_hotkey_invalid")
    consent_fields = {
        "scope", "miner_hotkey", "provider", "model", "region", "task_scope",
        "opt_in", "spend_limit_microusd",
    }
    if provider == "decisionmodels":
        consent_fields.add("submission_id")
    if set(consent) != consent_fields or consent.get("opt_in") is not True:
        raise InferenceError("consent_invalid")
    if consent_hash != consent_sha256(consent):
        raise InferenceError("consent_hash_mismatch")
    if (
        consent.get("provider") != provider
        or consent.get("miner_hotkey") != miner_hotkey
        or consent.get("region") != grant["region"]
        or consent.get("task_scope") != grant["task_scope"]
        or provider == "decisionmodels" and not isinstance(consent.get("submission_id"), str)
        or type(consent.get("spend_limit_microusd")) is not int
        or consent["spend_limit_microusd"] <= 0
    ):
        raise InferenceError("consent_scope_invalid")
    if consent.get("scope") != _CONSENT_SCOPES[provider]:
        raise InferenceError("consent_scope_invalid")
    consent_model = consent.get("model")
    if not isinstance(consent_model, str) or (consent_model != "*" and consent_model != grant["model"]):
        raise InferenceError("consent_model_invalid")
    if provider == "decisionmodels" and (
        grant["region"] != "eu" or grant["task_scope"] != "live_gtm_research"
    ):
        raise InferenceError("decisionmodels_scope_invalid")
    if getattr(header, "provider", None) != provider or getattr(header, "miner_hotkey", None) != miner_hotkey:
        raise InferenceError("envelope_mismatch")
    purpose = getattr(header, "purpose", None)
    if not isinstance(purpose, str) or not purpose.startswith(policy.envelope_kind + ":"):
        raise InferenceError("envelope_purpose_invalid")
    suffix = purpose.split(":", 1)[1]
    if provider == "decisionmodels":
        if grant.get("registration_hash") is not None or consent_hash != "sha256:" + suffix:
            raise InferenceError("consent_envelope_mismatch")
    elif registration_hash != "sha256:" + suffix:
        raise InferenceError("registration_envelope_mismatch")
    if parsed.get("model") != grant["model"]:
        raise InferenceError("model_mismatch")
    if provider == "openrouter":
        _validate_openrouter_registration(
            registration,
            registration_hash=registration_hash,
            consent=consent,
            consent_hash=consent_hash,
            miner_hotkey=miner_hotkey,
            grant=grant,
        )
        training = bool(_TRAINING_REQUEST.fullmatch(grant["request"]))
        wire = _validate_openrouter_body(body, parsed, training=training)
        if max_call < wire["liability_microusd"]:
            raise InferenceError("max_call_below_liability")
        if (
            set(liability) != {"max_charge_microusd", "provider_route"}
            or liability["provider_route"] != wire["provider_route"]
        ):
            raise InferenceError("provider_permit_invalid")
    else:
        _validate_decisionmodels_body(parsed)
        if set(liability) != {"max_charge_microusd", "provider_permit"}:
            raise InferenceError("provider_permit_invalid")
        permit_max, _ = _validate_permit(
            liability["provider_permit"], provider, grant["model"], grant["region"], total
        )
        if max_call != permit_max:
            raise InferenceError("provider_permit_liability_mismatch")
        raise InferenceError(DECISIONMODELS_REFUSAL)
    claim = dict(grant)
    if provider == "openrouter" and training:
        # Derive this from the exact request. Never accept a caller's attestation.
        claim["training"] = {
            "schema": TRAINING_CHAT,
            "catalog": parsed["provider"].get("enforce_distillable_text", False),
            "limits": parsed["provider"]["max_price"],
            "effort": parsed["reasoning"]["effort"],
            "tokens": parsed["max_tokens"],
            "wire_bytes": len(body),
        }
    claim.update({
        "method": METHOD,
        "boot": boot_id,
        "consent": dict(consent),
    })
    return policy, claim


def forwarded_headers(policy: ProviderPolicy, secret: str, region: str) -> dict[str, str]:
    """Construct only provider authentication and fixed protocol headers."""

    headers = {
        "authorization": "Bearer " + secret,
        "content-type": "application/json",
        "accept": "application/json",
        "user-agent": "leadpoet-lead-order-vault/1",
    }
    if policy.provider == "decisionmodels":
        headers["s1-region"] = region
    return headers


def receipt_fields(claim: Mapping[str, Any]) -> dict[str, Any]:
    """Return non-secret liability facts that the vault must sign in its receipt."""

    liability = claim.get("liability")
    provider = claim.get("provider")
    if not isinstance(liability, Mapping) or provider not in POLICIES:
        raise InferenceError("liability_invalid")
    maximum = liability.get("max_charge_microusd")
    if isinstance(maximum, bool) or not isinstance(maximum, int) or not 1 <= maximum <= MAX_AUTHORIZED_CALL_MICROUSD:
        raise InferenceError("liability_invalid")
    if provider == "openrouter":
        if set(liability) != {"max_charge_microusd", "provider_route"}:
            raise InferenceError("liability_invalid")
        route = _text(liability["provider_route"], "provider_route")
        return {"inference_liability": {"max_charge_microusd": maximum, "provider_route": route}}
    if provider == "decisionmodels":
        if set(liability) != {"max_charge_microusd", "provider_permit"}:
            raise InferenceError("liability_invalid")
        consent = claim.get("consent")
        if not isinstance(consent, Mapping) or not isinstance(claim.get("model"), str) or not isinstance(claim.get("region"), str):
            raise InferenceError("provider_permit_invalid")
        total = consent.get("spend_limit_microusd")
        if isinstance(total, bool) or not isinstance(total, int) or total <= 0:
            raise InferenceError("provider_permit_invalid")
        permit_max, permit_hash = _validate_permit(
            liability["provider_permit"], provider, claim["model"], claim["region"],
            total,
        )
        if permit_max != maximum:
            raise InferenceError("provider_permit_liability_mismatch")
        return {
            "inference_liability": {"max_charge_microusd": maximum},
            "inference_provider_permit_sha256": permit_hash,
        }
    raise InferenceError("liability_invalid")


__all__ = [
    "DECISIONMODELS_REFUSAL", "InferenceError", "MAX_AUTHORIZED_CALL_MICROUSD", "MAX_BODY_BYTES", "MAX_OPENROUTER_TOKENS",
    "MAX_RESPONSE_BYTES", "MAX_TIMEOUT_SECONDS", "METHOD", "NAMESPACE", "POLICIES", "PURPOSE",
    "ProviderPolicy", "consent_document", "consent_sha256", "forwarded_headers", "parse_document",
    "receipt_fields", "validate_grant",
]
