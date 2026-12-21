"""One signed, content-hashed job spec per lab study: the generic SN71 job lane (phase 1).

A study names models, routes, settings, repeats and a content-addressed case pack in one
document. The Arena authority key signs it (``lab_arena.signing``, document hash field
``spec_sha256``). Every slot, job id, batch id and request is derived from hashes, so the
same spec and pack always expand to the same work and a changed byte is a new spec.

This module is pure: schema checks, canonical hashes, slot expansion, the Path E / Path T
request mapping and the policy gates. It dispatches nothing, registers nothing and holds no
key. SQL (later phases) owns registration, the spend caps and pay; the gateway and worker
(later phases) call ``build_wire`` and ``check_wire`` so both sides rebuild the same bytes.

Paths (vault validators are the authority; ``check_wire`` runs them on every built wire):

* Path E, ``evaluation``: ``lead_order_vault.vault.check_evaluation_body``. Request ids are
  ``eval-<turn>``; role/content messages only, no tools; ``response_format`` required;
  ``reasoning`` optional (absent means the provider default). Not a training namespace,
  so a training-eligible spec may not use it.
* Path T, ``provider_inference`` training chat: ``provider_inference.training_chat``.
  Request ids are ``generate-<turn + 1>``; ``reasoning`` is mandatory as
  ``{"effort", "exclude": false}``; up to 16 native tools. Every Path T wire states
  ``enforce_distillable_text: true`` explicitly instead of relying on the vault default.
  Production needs migrations 871/872 and a vault release before Path T can dispatch.
"""

from __future__ import annotations

import copy
import datetime
import hashlib
import re
import uuid
from decimal import Decimal, InvalidOperation
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

from lab_arena import signing
from lab_arena.contracts import ArenaContractError, canonical_json, document_hash
from lead_order_vault import provider_inference
from lead_order_vault.vault import (
    EVALUATION_BODY_ERRORS,
    MAX_EVALUATION_TURNS,
    check_evaluation_body,
)

SCHEMA = "leadpoet.lab_job_spec.v1"
PACK_SCHEMA = "leadpoet.lab_case_pack.v1"
HASH_FIELD = "spec_sha256"
BATCH_PREFIX = "pool-"
# Job ids are uuid5 under this fixed namespace, so registering a spec twice is idempotent.
JOB_NAMESPACE = uuid.UUID("6c1f3a52-2f4e-5b0e-9d43-0d7a6f1c8b21")

PURPOSES = ("evaluation", "training_generation")
USES = ("evaluation_only", "training_eligible")
PATHS = ("E", "T")
PROVIDERS = ("openrouter",)  # Deepline arms arrive with their own phase (design PR 6).
SOURCE_CLASSES = ("synthetic_authored", "public_seed", "licensed_open")
REASONING_EFFORTS = tuple(sorted(provider_inference.CHAT_REASONING_EFFORTS))
TOOL_CHOICES = ("auto", "none", "required")

# Mirrors of the SQL caps (approval 2, Dec 18 2026): $100 of subnet emissions per spec and
# $500 a day for all specs together. SQL is authoritative and only a migration raises them;
# this copy only refuses an over-cap spec before anything is signed.
PER_SPEC_CAP_MICROUSD = 100_000_000
DAILY_CAP_MICROUSD = 500_000_000
MAX_REPEATS = 32
MAX_TURNS = MAX_EVALUATION_TURNS
MAX_ARMS = 16
MAX_CASES = 4096
MAX_CASE_MESSAGES = 128
MAX_LEASES_PER_SLOT = 3
# The evaluation roster CHECK (migration 863) fixes the canary to slots 0 and 1.
CANARY = {"slots": [0, 1], "require": "accepted_no_429"}
FAILURE_POLICY_BOUNDS = {
    "window": (1, 100),
    "same_issue": (1, 100),
    "cooldown_s": (30, 86_400),
    "max_cooldown_s": (30, 604_800),
    "failed_probes_to_review": (1, 20),
    "retry_uncharged": (0, 5),
    "max_leases_per_slot": (1, MAX_LEASES_PER_SLOT),
}
MAX_ROUTE_CONCURRENCY = 64
MAX_SLOT_CAP_MICROUSD = PER_SPEC_CAP_MICROUSD

_SHA256 = re.compile(r"^sha256:[0-9a-f]{64}$")
_LABEL = re.compile(r"^[A-Za-z0-9_.:-]{1,128}$")
_ROUTE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._/-]{0,127}$")
_REVISION = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._/:-]{0,159}$")
_TIME = re.compile(r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z$")
_EMAIL = re.compile(r"[A-Za-z0-9._%+-]+@([A-Za-z0-9-]+\.)+[A-Za-z]{2,63}")
_DOMAIN = re.compile(r"\b(?:[A-Za-z0-9](?:[A-Za-z0-9-]{0,61}[A-Za-z0-9])?\.)+[A-Za-z]{2,63}\b")

_SPEC_FIELDS = {
    "schema", "purpose", "use", "experiment", "case_pack_sha256", "arms", "repeats", "max_turns",
    "canary", "failure_policy", "route_max_concurrent", "max_spend_microusd", "expires_at",
    "content_sources",
}
# Optional. Absent and empty are the same spec, so specs without pins keep their hashes.
_OPTIONAL_SPEC_FIELDS = {"pins"}
PIN_KINDS = ("content", "wire")
MAX_PINS = 4096
_ARM_FIELDS = {"provider", "model", "route", "revision", "path", "settings", "max_price", "slot_cap_microusd"}
_SETTING_FIELDS = {
    "max_tokens", "reasoning", "temperature", "top_p", "seed", "tool_mode", "response_format",
    "tool_choice", "parallel_tool_calls",
}
_CASE_FIELDS = {"case_id", "messages", "tools", "response_format", "env", "sources"}

# Review of source inputs confers no rights to use replies or miner funds.
# Poet-26B #2057, deepseek-contact-2026-12-20. The reviewed specs bind the two
# synthetic P10 packs, model, settings, cost bounds and expiry. Pilot replies stay excluded.
REVIEWED_SOURCES: Mapping[str, Mapping[str, Any]] = {
    "deepseek-contact-v1": {
        "class": "synthetic_authored", "licence": "leadpoet-authored", "training_permitted": True,
        "spec_hashes": (
            "sha256:dc74e71c4965e487c7a2c07ac4e169369d54abe7f3cef015f33a653d9a804715",
            "sha256:5cc0c39a5bbc4153af12f9c6afba5f3c3602a77d7f450d4bd2109795f724bf7b",
        ),
    },
}
# Signed miner opt-ins a spec may draw on, by terms hash: {provider, task_scope, training}.
# Empty until the reviewed lab-research opt-in wording ships (approval 4), so no grant
# covers a spec by default.
SPEC_CONSENT_TERMS: Mapping[str, Mapping[str, Any]] = {}


class LabJobSpecError(ArenaContractError):
    """A spec, pack, wire or gate refusal. Never carries a prompt or key."""


def _fail(reason: str) -> None:
    raise LabJobSpecError(reason)


def _int(value: Any, low: int, high: int, field: str) -> int:
    if type(value) is not int or not low <= value <= high:
        _fail(field + "_invalid")
    return value


def decimal_text(value: Any, field: str, low: Decimal, high: Decimal) -> str:
    """A number as its canonical decimal string, so hashes never depend on float formatting."""

    if isinstance(value, bool) or not isinstance(value, (int, float, str)):
        _fail(field + "_invalid")
    try:
        number = Decimal(str(value))
    except (InvalidOperation, ValueError):
        _fail(field + "_invalid")
    if not number.is_finite() or not low <= number <= high:
        _fail(field + "_invalid")
    text = format(number.normalize(), "f")
    text = "0" if text in ("-0", "") else text
    # The vault binds the JSON number, not this string: refuse values a float cannot carry exactly
    # as written (more than 12 decimals or 15 significant digits), so signed and sent never differ.
    if (-number.normalize().as_tuple().exponent > 12 or len(number.normalize().as_tuple().digits) > 15
            or Decimal(repr(float(text))) != Decimal(text)):
        _fail(field + "_too_precise")
    return text


def wire_number(text: str) -> Any:
    """The JSON number the vault sees for a canonical decimal string."""

    number = Decimal(text)
    return int(number) if number == number.to_integral_value() else float(number)


def _sha(value: Any, field: str) -> str:
    if not isinstance(value, str) or not _SHA256.fullmatch(value):
        _fail(field + "_invalid")
    return value


def _normalize_settings(path: str, settings: Any) -> Dict[str, Any]:
    if not isinstance(settings, Mapping) or set(settings) - _SETTING_FIELDS:
        _fail("settings_invalid")
    out: Dict[str, Any] = {
        "max_tokens": _int(settings.get("max_tokens"), 1, provider_inference.MAX_OPENROUTER_TOKENS, "max_tokens"),
    }
    reasoning = settings.get("reasoning")
    if reasoning is None:
        if path == "T":
            # The training chat refuses the provider default; the effort must be explicit.
            _fail("reasoning_required_on_path_t")
        out["reasoning"] = None
    else:
        if (not isinstance(reasoning, Mapping) or set(reasoning) != {"effort", "exclude"}
                or reasoning["effort"] not in REASONING_EFFORTS or reasoning["exclude"] is not False):
            # Capture keeps full reasoning, so exclude is always false.
            _fail("reasoning_invalid")
        out["reasoning"] = {"effort": reasoning["effort"], "exclude": False}
    for name, high in (("temperature", Decimal(2)), ("top_p", Decimal(1))):
        value = settings.get(name)
        out[name] = None if value is None else decimal_text(value, name, Decimal(0), high)
    seed = settings.get("seed")
    if seed is not None and (type(seed) is not int or not -(2**63) <= seed < 2**63):
        _fail("seed_invalid")
    out["seed"] = seed
    tool_mode = settings.get("tool_mode")
    if tool_mode != ("json_action" if path == "E" else "native"):
        _fail("tool_mode_invalid_for_path")
    out["tool_mode"] = tool_mode
    response_format = settings.get("response_format")
    if response_format is None:
        if path == "E":
            _fail("response_format_required_on_path_e")
    elif not provider_inference.strict_response_format(response_format):
        _fail("response_format_invalid")
    out["response_format"] = copy.deepcopy(response_format)
    for name in ("tool_choice", "parallel_tool_calls"):
        if name in settings and path == "E":
            _fail(name + "_not_allowed_on_path_e")
    if "tool_choice" in settings:
        if settings["tool_choice"] not in TOOL_CHOICES:
            _fail("tool_choice_invalid")
        out["tool_choice"] = settings["tool_choice"]
    if "parallel_tool_calls" in settings:
        if type(settings["parallel_tool_calls"]) is not bool:
            _fail("parallel_tool_calls_invalid")
        out["parallel_tool_calls"] = settings["parallel_tool_calls"]
    return out


def _normalize_arm(arm: Any, purpose: str) -> Dict[str, Any]:
    if not isinstance(arm, Mapping) or set(arm) != _ARM_FIELDS:
        _fail("arm_invalid")
    if arm["provider"] not in PROVIDERS:
        _fail("provider_unsupported")
    if not provider_inference.chat_model(arm["model"]):
        _fail("model_invalid")
    if not isinstance(arm["route"], str) or not _ROUTE.fullmatch(arm["route"]):
        _fail("route_invalid")
    if not isinstance(arm["revision"], str) or not _REVISION.fullmatch(arm["revision"]):
        _fail("revision_invalid")
    path = arm["path"]
    if path not in PATHS:
        _fail("path_invalid")
    # Path E is the vault's non-training evaluation namespace; Path T is the training chat.
    if (path == "E") != (purpose == "evaluation"):
        _fail("path_does_not_fit_purpose")
    prices = arm["max_price"]
    if not isinstance(prices, Mapping) or set(prices) != {"prompt", "completion", "request"}:
        _fail("max_price_invalid")
    limit = Decimal(1000)
    max_price = {
        "prompt": decimal_text(prices["prompt"], "max_price", Decimal(0), limit),
        "completion": decimal_text(prices["completion"], "max_price", Decimal(0), limit),
        "request": decimal_text(prices["request"], "max_price", Decimal(0), Decimal(0)),
    }
    return {
        "provider": arm["provider"],
        "model": arm["model"],
        "route": arm["route"],
        "revision": arm["revision"],
        "path": path,
        "settings": _normalize_settings(path, arm["settings"]),
        "max_price": max_price,
        "slot_cap_microusd": _int(arm["slot_cap_microusd"], 1, MAX_SLOT_CAP_MICROUSD, "slot_cap_microusd"),
    }


def route_key(arm: Mapping[str, Any]) -> str:
    return arm["model"] + "@" + arm["route"]


def _parse_time(value: Any) -> datetime.datetime:
    if not isinstance(value, str) or not _TIME.fullmatch(value):
        _fail("expires_at_invalid")
    try:
        return datetime.datetime.strptime(value, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=datetime.timezone.utc)
    except ValueError:
        _fail("expires_at_invalid")
    raise AssertionError  # pragma: no cover


def normalize_spec(spec: Any) -> Dict[str, Any]:
    """Check a spec body (no hash, no signature) and return its canonical form."""

    if not isinstance(spec, Mapping) or not _SPEC_FIELDS <= set(spec) <= _SPEC_FIELDS | _OPTIONAL_SPEC_FIELDS:
        _fail("spec_fields_invalid")
    if spec["schema"] != SCHEMA:
        _fail("schema_invalid")
    purpose, use = spec["purpose"], spec["use"]
    if purpose not in PURPOSES or use not in USES:
        _fail("purpose_or_use_invalid")
    if use == "training_eligible" and purpose != "training_generation":
        _fail("training_use_needs_training_purpose")
    if purpose == "training_generation" and use != "training_eligible":
        # Path T is the training chat: its captures are always held to the training-rights gates.
        _fail("training_purpose_needs_training_use")
    experiment = spec["experiment"]
    if not isinstance(experiment, str) or not 1 <= len(experiment) <= 200 or any(c in experiment for c in "\x00\r\n"):
        _fail("experiment_invalid")
    arms = spec["arms"]
    if not isinstance(arms, list) or not 1 <= len(arms) <= MAX_ARMS:
        _fail("arms_invalid")
    normalized_arms = [_normalize_arm(arm, purpose) for arm in arms]
    keys = [route_key(arm) + "#" + canonical_json(arm["settings"]) for arm in normalized_arms]
    if len(set(keys)) != len(keys):
        _fail("duplicate_arm")
    canary = spec["canary"]
    if canary != CANARY:
        _fail("canary_invalid")
    policy = spec["failure_policy"]
    if not isinstance(policy, Mapping) or set(policy) != set(FAILURE_POLICY_BOUNDS):
        _fail("failure_policy_invalid")
    failure_policy = {name: _int(policy[name], low, high, "failure_policy_" + name)
                      for name, (low, high) in FAILURE_POLICY_BOUNDS.items()}
    if failure_policy["same_issue"] > failure_policy["window"]:
        _fail("failure_policy_same_issue_invalid")
    if failure_policy["max_cooldown_s"] < failure_policy["cooldown_s"]:
        _fail("failure_policy_cooldown_invalid")
    concurrency = spec["route_max_concurrent"]
    if not isinstance(concurrency, Mapping) or set(concurrency) != {route_key(arm) for arm in normalized_arms}:
        _fail("route_max_concurrent_invalid")
    route_max_concurrent = {key: _int(value, 1, MAX_ROUTE_CONCURRENCY, "route_max_concurrent")
                            for key, value in concurrency.items()}
    sources = spec["content_sources"]
    if not isinstance(sources, list) or not sources:
        _fail("content_sources_invalid")
    content_sources = []
    for source in sources:
        if (not isinstance(source, Mapping) or set(source) != {"id", "class", "licence", "training_permitted"}
                or not isinstance(source["id"], str) or not _LABEL.fullmatch(source["id"])
                or source["class"] not in SOURCE_CLASSES
                or not isinstance(source["licence"], str) or not 1 <= len(source["licence"]) <= 200
                or type(source["training_permitted"]) is not bool):
            _fail("content_source_invalid")
        content_sources.append(dict(source))
    if len({source["id"] for source in content_sources}) != len(content_sources):
        _fail("content_source_duplicate")
    _parse_time(spec["expires_at"])
    return {
        "schema": SCHEMA,
        "purpose": purpose,
        "use": use,
        "experiment": experiment,
        "case_pack_sha256": _sha(spec["case_pack_sha256"], "case_pack_sha256"),
        "arms": normalized_arms,
        "repeats": _int(spec["repeats"], 1, MAX_REPEATS, "repeats"),
        "max_turns": _int(spec["max_turns"], 1, MAX_TURNS, "max_turns"),
        "canary": copy.deepcopy(CANARY),
        "failure_policy": failure_policy,
        "route_max_concurrent": route_max_concurrent,
        "max_spend_microusd": _int(spec["max_spend_microusd"], 1, PER_SPEC_CAP_MICROUSD, "max_spend_microusd"),
        "expires_at": spec["expires_at"],
        "content_sources": sorted(content_sources, key=lambda source: source["id"]),
    } | _normalize_pins(spec.get("pins"), len(normalized_arms))


def _normalize_pins(pins: Any, arm_count: int) -> Dict[str, Any]:
    """Digests a study pins its opening requests to, so parity with an earlier run is checked, not assumed.

    ``content`` pins ``content_sha256`` (messages and tools only); ``wire`` pins the whole opening wire.
    """

    if pins is None or pins == []:
        return {}
    if not isinstance(pins, list) or len(pins) > MAX_PINS:
        _fail("pins_invalid")
    out = []
    for pin in pins:
        if (not isinstance(pin, Mapping) or set(pin) != {"case_sha256", "arm", "kind", "sha256"}
                or pin["kind"] not in PIN_KINDS or type(pin["arm"]) is not int or not 0 <= pin["arm"] < arm_count):
            _fail("pin_invalid")
        out.append({"case_sha256": _sha(pin["case_sha256"], "pin_case_sha256"), "arm": pin["arm"],
                    "kind": pin["kind"], "sha256": _sha(pin["sha256"], "pin_sha256")})
    keys = [(pin["case_sha256"], pin["arm"], pin["kind"]) for pin in out]
    if len(set(keys)) != len(keys):
        _fail("pin_duplicate")
    return {"pins": sorted(out, key=lambda pin: (pin["case_sha256"], pin["arm"], pin["kind"]))}


def spec_sha256(spec: Mapping[str, Any]) -> str:
    """The hash of a spec body without its hash field or signature."""

    body = {k: v for k, v in spec.items() if k not in (HASH_FIELD, signing.SIGNATURE_FIELD)}
    return document_hash(normalize_spec(body))


def batch_id(spec_hash: str) -> str:
    return BATCH_PREFIX + _sha(spec_hash, "spec_sha256").removeprefix("sha256:")


def sign_spec(signer: signing.ArenaSigner, spec: Mapping[str, Any]) -> Dict[str, Any]:
    """Normalize, hash and sign a spec with the Arena authority key."""

    body = normalize_spec({k: v for k, v in spec.items() if k not in (HASH_FIELD, signing.SIGNATURE_FIELD)})
    document = dict(body)
    document[HASH_FIELD] = document_hash(body)
    return signing.sign_document(signer, document, hash_field=HASH_FIELD)


def verify_spec(document: Mapping[str, Any], *, public_key_der: bytes, expected_public_key_hash: str,
                now: Optional[datetime.datetime] = None) -> Dict[str, Any]:
    """Verify the signature, that the body is already canonical, and that it has not expired."""

    signing.verify_document_signature(document, hash_field=HASH_FIELD, public_key_der=public_key_der,
                                      expected_public_key_hash=expected_public_key_hash)
    body = {k: v for k, v in document.items() if k not in (HASH_FIELD, signing.SIGNATURE_FIELD)}
    if normalize_spec(body) != body:
        _fail("spec_not_canonical")
    moment = now or datetime.datetime.now(datetime.timezone.utc)
    if _parse_time(body["expires_at"]) <= moment:
        _fail("spec_expired")
    return body


# Case packs -------------------------------------------------------------------------------


def _normalize_case(case: Any, source_ids: Iterable[str]) -> Dict[str, Any]:
    if not isinstance(case, Mapping) or set(case) - _CASE_FIELDS or not {"case_id", "messages", "sources"} <= set(case):
        _fail("case_invalid")
    if not isinstance(case["case_id"], str) or not _LABEL.fullmatch(case["case_id"]):
        _fail("case_id_invalid")
    messages = case["messages"]
    if (not isinstance(messages, list) or not 1 <= len(messages) <= MAX_CASE_MESSAGES
            or any(not isinstance(m, Mapping) or set(m) != {"role", "content"}
                   or m["role"] not in ("system", "user") or not isinstance(m["content"], str)
                   for m in messages)):
        # A case only opens a conversation; model and tool turns come from the slot's own history.
        _fail("case_messages_invalid")
    sources = case["sources"]
    if (not isinstance(sources, list) or not sources or len(set(sources)) != len(sources)
            or not set(sources) <= set(source_ids)):
        # Every case cites the spec's declared content sources.
        _fail("case_sources_invalid")
    if "tools" in case and (not isinstance(case["tools"], list) or not 1 <= len(case["tools"]) <= 16):
        _fail("case_tools_invalid")
    if "response_format" in case and not provider_inference.strict_response_format(case["response_format"]):
        _fail("case_response_format_invalid")
    if "env" in case:
        env = case["env"]
        if (not isinstance(env, Mapping) or set(env) != {"engine", "engine_rev", "world_sha256"}
                or not isinstance(env["engine"], str) or not _LABEL.fullmatch(env["engine"])
                or not isinstance(env["engine_rev"], str) or not _LABEL.fullmatch(env["engine_rev"])):
            _fail("case_env_invalid")
        _sha(env["world_sha256"], "case_env_world_sha256")
    out = copy.deepcopy(dict(case))
    out["sources"] = sorted(sources)
    return out


def case_sha256(case: Mapping[str, Any]) -> str:
    """The hash of a case's content; ``case_id`` is only a label."""

    return document_hash({k: v for k, v in case.items() if k != "case_id"})


def normalize_pack(pack: Any, spec: Mapping[str, Any]) -> Dict[str, Any]:
    """Check a case pack against its spec; return it with cases in canonical order."""

    if not isinstance(pack, Mapping) or set(pack) != {"schema", "cases"} or pack["schema"] != PACK_SCHEMA:
        _fail("pack_invalid")
    cases = pack["cases"]
    if not isinstance(cases, list) or not 1 <= len(cases) <= MAX_CASES:
        _fail("pack_cases_invalid")
    source_ids = [source["id"] for source in spec["content_sources"]]
    normalized = [_normalize_case(case, source_ids) for case in cases]
    labels = [case["case_id"] for case in normalized]
    hashes = [case_sha256(case) for case in normalized]
    if len(set(labels)) != len(labels):
        _fail("pack_duplicate_case_id")
    if len(set(hashes)) != len(hashes):
        # Two labels on the same content would double-count one case.
        _fail("pack_duplicate_case_content")
    order = sorted(range(len(normalized)), key=lambda index: hashes[index])
    return {"schema": PACK_SCHEMA, "cases": [normalized[index] for index in order]}


def pack_sha256(pack: Mapping[str, Any]) -> str:
    return document_hash(sorted(case_sha256(case) for case in pack["cases"]))


def check_pack(spec: Mapping[str, Any], pack: Mapping[str, Any]) -> Dict[str, Any]:
    """Normalize the pack, bind it to the spec's pack hash and fit every case to every arm."""

    normalized = normalize_pack(pack, spec)
    if pack_sha256(normalized) != spec["case_pack_sha256"]:
        _fail("pack_hash_mismatch")
    known = {case_sha256(case) for case in normalized["cases"]}
    pins = spec.get("pins", ())
    if any(pin["case_sha256"] not in known for pin in pins):
        _fail("pin_case_unknown")
    # Parity is per study: an (arm, kind) that pins any case pins every case, or nothing is proven.
    for arm, kind in {(pin["arm"], pin["kind"]) for pin in pins}:
        if {pin["case_sha256"] for pin in pins if (pin["arm"], pin["kind"]) == (arm, kind)} != known:
            _fail("pins_do_not_cover_every_case")
    for case in normalized["cases"]:
        for index in range(len(spec["arms"])):
            # The opening wire of every (case, arm) must pass the vault's own validator.
            check_wire(spec, index, case, [], build_wire(spec, index, case, []))
    return normalized


# Slots and wires ---------------------------------------------------------------------------


def slots(spec: Mapping[str, Any], pack: Mapping[str, Any]) -> List[Dict[str, Any]]:
    """Every (case, arm, repeat) job in canonical order, with its deterministic job id."""

    digest = spec_sha256(spec)
    ordered = sorted(
        (case_sha256(case), arm, repeat)
        for case in pack["cases"]
        for arm in range(len(spec["arms"]))
        for repeat in range(spec["repeats"])
    )
    out = []
    for slot, (case_hash, arm, repeat) in enumerate(ordered):
        out.append({
            "slot": slot,
            "case_sha256": case_hash,
            "arm": arm,
            "repeat": repeat,
            "job_id": str(job_id(digest, slot)),
            "draw_cap_microusd": spec["arms"][arm]["slot_cap_microusd"],
        })
    return out


def job_id(spec_hash: str, slot: int) -> uuid.UUID:
    _sha(spec_hash, "spec_sha256")
    if type(slot) is not int or slot < 0:
        _fail("slot_invalid")
    return uuid.uuid5(JOB_NAMESPACE, spec_hash + ":" + str(slot))


def request_id(path: str, turn: int) -> str:
    if type(turn) is not int or not 0 <= turn < MAX_TURNS:
        _fail("turn_invalid")
    return "eval-%d" % turn if path == "E" else "generate-%d" % (turn + 1)


def wire_turn(path: str, messages: Sequence[Mapping[str, Any]]) -> int:
    """The turn a full message list opens; build_wire and check_wire both count this way."""
    if path == "E":
        # Path E cases open with exactly system and user; each later turn adds assistant and user.
        if len(messages) < 2 or len(messages) % 2:
            _fail("history_invalid")
        return (len(messages) - 2) // 2
    # Path T: each assistant message opens a later turn; tool results ride between them.
    return sum(1 for message in messages if isinstance(message, Mapping) and message.get("role") == "assistant")


def build_wire(spec: Mapping[str, Any], arm_index: int, case: Mapping[str, Any],
               history: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    """The exact request for (spec, arm, case, history). The worker sends it; the gateway rebuilds it."""

    if type(arm_index) is not int or not 0 <= arm_index < len(spec["arms"]):
        _fail("arm_index_invalid")
    arm = spec["arms"][arm_index]
    settings = arm["settings"]
    path = arm["path"]
    if not isinstance(history, (list, tuple)):
        _fail("history_invalid")
    if path == "E" and "tools" in case:
        _fail("tools_need_path_t")
    if path == "E" and len(case["messages"]) != 2:
        _fail("path_e_case_needs_system_and_user")
    messages = copy.deepcopy(list(case["messages"])) + copy.deepcopy(list(history))
    if wire_turn(path, messages) >= spec["max_turns"]:
        _fail("turn_limit_reached")
    response_format = case.get("response_format", settings["response_format"])
    provider = {
        "only": [arm["route"]],
        "zdr": True,
        "allow_fallbacks": False,
        "data_collection": "deny",
        "require_parameters": True,
        "max_price": {key: wire_number(value) for key, value in arm["max_price"].items()},
    }
    if path == "T":
        provider["enforce_distillable_text"] = True
    wire: Dict[str, Any] = {
        "model": arm["model"],
        "messages": messages,
        "max_tokens": settings["max_tokens"],
        "provider": provider,
        "usage": {"include": True},
    }
    if response_format is not None:
        wire["response_format"] = copy.deepcopy(response_format)
    if settings["reasoning"] is not None:
        wire["reasoning"] = dict(settings["reasoning"])
    for name in ("temperature", "top_p"):
        if settings[name] is not None:
            wire[name] = wire_number(settings[name])
    if settings["seed"] is not None:
        wire["seed"] = settings["seed"]
    if path == "T":
        if "tools" in case:
            wire["tools"] = copy.deepcopy(case["tools"])
        for name in ("tool_choice", "parallel_tool_calls"):
            if name in settings:
                wire[name] = settings[name]
    return wire


def wire_bytes(wire: Mapping[str, Any]) -> bytes:
    return canonical_json(wire).encode("utf-8")


def wire_sha256(wire: Mapping[str, Any]) -> str:
    return "sha256:" + hashlib.sha256(wire_bytes(wire)).hexdigest()


def content_sha256(request: Mapping[str, Any]) -> str:
    """The digest of what a request asks, independent of routing and billing fields.

    Exactly: ``"sha256:" + sha256(json.dumps(content, sort_keys=True, separators=(",", ":"),
    ensure_ascii=False, allow_nan=False).encode("utf-8")).hexdigest()`` where ``content`` is
    ``{"messages": request["messages"]}`` plus ``"tools": request["tools"]`` only when tools is a
    non-empty list (a missing, null or empty ``tools`` is the same request). Not covered: the provider
    block, usage flag, model, settings and ``response_format``; a ``wire`` pin covers those. Run this
    same function over a stored request from an earlier run to get the digest a ``content`` pin names.
    """

    if (not isinstance(request, Mapping) or not isinstance(request.get("messages"), list)
            or not isinstance(request.get("tools") or [], list)):
        _fail("content_request_invalid")
    content = {"messages": request["messages"]}
    if request.get("tools"):
        content["tools"] = request["tools"]
    try:
        return "sha256:" + hashlib.sha256(canonical_json(content).encode("utf-8")).hexdigest()
    except ArenaContractError as exc:
        raise LabJobSpecError("content_request_invalid") from exc


def check_wire(spec: Mapping[str, Any], arm_index: int, case: Mapping[str, Any],
               history: Sequence[Mapping[str, Any]], wire: Mapping[str, Any]) -> str:
    """Refuse any wire that is not exactly the one (spec, arm, case, history) builds, then run the
    vault's own validator for the arm's path and the slot cap; return the request id the vault expects."""

    expected = build_wire(spec, arm_index, case, history)
    try:
        received = wire_sha256(wire)
    except (ArenaContractError, TypeError, ValueError) as exc:
        raise LabJobSpecError("wire_invalid") from exc
    if received != wire_sha256(expected):
        _fail("wire_differs_from_spec")
    if not history:
        # Opening requests must match every digest the spec pinned for this (case, arm); one
        # mismatch refuses the request, and at registration the whole spec.
        digest = case_sha256(case)
        for pin in spec.get("pins", ()):
            if pin["case_sha256"] == digest and pin["arm"] == arm_index:
                actual = content_sha256(wire) if pin["kind"] == "content" else wire_sha256(wire)
                if actual != pin["sha256"]:
                    _fail("pinned_" + pin["kind"] + "_mismatch")
    arm = spec["arms"][arm_index]
    body = wire_bytes(wire)
    liability = provider_inference.call_liability_microusd(
        wire["provider"]["max_price"], len(body), wire["max_tokens"])
    if liability > arm["slot_cap_microusd"]:
        # One call's worst case must fit the slot. Registration checks the opening wire; a later
        # turn's longer wire can still exceed the cap, and then the slot ends there (SQL reserves).
        _fail("call_liability_above_slot_cap")
    turn = wire_turn(arm["path"], wire.get("messages") or ())
    if arm["path"] == "E":
        try:
            check_evaluation_body(dict(wire), len(body))
        except EVALUATION_BODY_ERRORS as exc:
            raise LabJobSpecError("wire_refused_by_path_e") from exc
    else:
        try:
            provider_inference.training_chat(body, request_id("T", turn))
        except provider_inference.InferenceError as exc:
            raise LabJobSpecError("wire_refused_by_path_t") from exc
    return request_id(arm["path"], turn)


# Policy gates -------------------------------------------------------------------------------


def required_parameters(arm: Mapping[str, Any], cases: Iterable[Mapping[str, Any]] = ()) -> set:
    """Parameters the pinned endpoint must support for the wire's require_parameters to hold."""

    settings = arm["settings"]
    needed = {"max_tokens"}
    if settings["response_format"] is not None or any("response_format" in case for case in cases):
        needed.add("response_format")
    if settings["reasoning"] is not None:
        needed.add("reasoning")
    if any("tools" in case for case in cases):
        needed.add("tools")
    for name in ("temperature", "top_p", "seed", "tool_choice", "parallel_tool_calls"):
        if settings.get(name) is not None:
            needed.add(name)
    return needed


def check_routes(spec: Mapping[str, Any], *, open_url: Optional[Callable] = None,
                 cases: Iterable[Mapping[str, Any]] = ()) -> Dict[str, Dict[str, Any]]:
    """ZDR, pinned endpoint and (for training) distillable checks against OpenRouter's catalogs.

    Runs at registration and again at every lease: a route or model can change in between.
    Safety-retention routes are refused; no allowance applies to specs.
    """

    from lab_arena import broker, collection_prices

    open_url = open_url or broker._DIRECT_URLOPEN
    cases = list(cases)
    strict = collection_prices._true_zdr_routes(open_url)
    endpoints = {}
    for arm in spec["arms"]:
        endpoint = collection_prices._pinned_endpoint(arm["model"], arm["route"], arm["revision"], strict, open_url)
        missing = required_parameters(arm, cases) - set(endpoint.get("supported_parameters") or ())
        if missing:
            raise collection_prices.CatalogError("configured_endpoint_unavailable",
                                                 "route lacks " + ",".join(sorted(missing)))
        if spec["use"] == "training_eligible" and not collection_prices._distillable_revision(
                arm["model"], arm["revision"], open_url):
            raise collection_prices.CatalogError("training_permission_unavailable",
                                                 "revision missing from distillable catalog")
        endpoints[route_key(arm)] = endpoint
    return endpoints


def check_sources(spec: Mapping[str, Any], registry: Mapping[str, Mapping[str, Any]] = REVIEWED_SOURCES) -> None:
    """Training rights are checked against reviewed sources, not declared by the spec."""

    for source in spec["content_sources"]:
        reviewed = registry.get(source["id"])
        if spec["use"] != "training_eligible":
            continue
        if reviewed is None or ("spec_hashes" in reviewed and spec_sha256(spec) not in reviewed["spec_hashes"]):
            _fail("content_source_unreviewed")
        if (reviewed.get("class") != source["class"] or reviewed.get("licence") != source["licence"]
                or reviewed.get("training_permitted") is not True or source["training_permitted"] is not True):
            _fail("content_source_training_not_permitted")


def consent_covers(spec: Mapping[str, Any], consent: Mapping[str, Any], terms_sha256: str,
                   terms: Mapping[str, Mapping[str, Any]] = SPEC_CONSENT_TERMS) -> bool:
    """Whether one miner's signed opt-in covers every arm and the use of this spec.

    The caller verifies the miner's signature and passes the terms hash bound in that same signed
    registration; this only decides coverage.
    """
    reviewed = terms.get(terms_sha256)
    if reviewed is None or not isinstance(consent, Mapping):
        return False
    scope = reviewed.get("task_scope")
    if (not isinstance(scope, str) or not scope or consent.get("opt_in") is not True
            or consent.get("task_scope") != scope):
        return False
    if any(arm["provider"] != reviewed.get("provider") or consent.get("provider") != arm["provider"]
           or consent.get("model") not in ("*", arm["model"]) for arm in spec["arms"]):
        return False
    return spec["use"] != "training_eligible" or reviewed.get("training") is True


def identifier_fingerprint(identifier: str) -> str:
    """How the private-identifier set is exported: a hash, never the identifier itself."""

    return "sha256:" + hashlib.sha256(identifier.strip().lower().encode("utf-8")).hexdigest()


def _strings(value: Any) -> Iterable[str]:
    if isinstance(value, str):
        yield value
    elif isinstance(value, Mapping):
        for key, item in value.items():
            yield str(key)
            yield from _strings(item)
    elif isinstance(value, (list, tuple)):
        for item in value:
            yield from _strings(item)


def scan_pack(pack: Mapping[str, Any], fingerprints: Iterable[str]) -> None:
    """Refuse the whole pack if any email or domain in it is a private identifier."""

    blocked = frozenset(fingerprints)
    if not blocked:
        _fail("private_fingerprints_missing")
    for text in _strings(pack["cases"]):
        candidates = set()
        for match in _EMAIL.finditer(text):
            candidates.add(match.group(0))
            candidates.add(match.group(0).rsplit("@", 1)[1])
        candidates.update(match.group(0) for match in _DOMAIN.finditer(text))
        # A blocked domain also blocks every subdomain of it (mail.acme.com, www.acme.com).
        for candidate in list(candidates):
            host = candidate.rsplit("@", 1)[-1].split(".")
            candidates.update(".".join(host[index:]) for index in range(1, len(host) - 1))
        if any(identifier_fingerprint(candidate) in blocked for candidate in candidates):
            _fail("private_identifier_in_pack")


def check_registration(spec_document: Mapping[str, Any], pack: Mapping[str, Any], *,
                       public_key_der: bytes, expected_public_key_hash: str,
                       fingerprints: Iterable[str], open_url: Optional[Callable] = None,
                       registry: Mapping[str, Mapping[str, Any]] = REVIEWED_SOURCES,
                       now: Optional[datetime.datetime] = None) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Every pure gate in order; returns the verified spec body and the canonical pack."""

    spec = verify_spec(spec_document, public_key_der=public_key_der,
                       expected_public_key_hash=expected_public_key_hash, now=now)
    normalized = check_pack(spec, pack)
    scan_pack(normalized, fingerprints)
    check_sources(spec, registry)
    check_routes(spec, open_url=open_url, cases=normalized["cases"])
    return spec, normalized
