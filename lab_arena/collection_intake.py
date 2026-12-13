"""Miner consent, key enrollment and trusted job leases for locked collection.

Only the gateway/collection worker can construct this object. The public routes
expose terms, authenticated enrollment, revocation and the signer's statement.
"""

from __future__ import annotations

import logging
import os
import re
import threading
import uuid
from collections.abc import Mapping, Sequence
from functools import partial
from typing import NamedTuple

from lab_arena.collection_pool import (
    LIVE_RESEARCH_GRANT_HASHES,
    LIVE_RESEARCH_POOL_SCOPE,
    LIVE_RESEARCH_POOL_TERMS_BY_RATE,
    LIVE_RESEARCH_PROVIDER_TERMS, LIVE_RESEARCH_PROVIDER_TERMS_HASH, PUBLIC_SCRAPE_SCOPE, PUBLIC_SCRAPE_TERMS, PUBLIC_SCRAPE_TERMS_HASH,
    LIVE_RESEARCH_POOL_TERMS_HASH,
    research_publication_rate,
    POOL_GRANT_HASHES,
    POOL_PAYMENT_RULE,
    POOL_SCOPE,
    POOL_TERMS,
    POOL_TERMS_BY_RATE,
    POOL_TERMS_HASH,
    STANDING_POOL_SCOPES,
    require_reward_rate,
    raisable_terms, standing_terms_for_scope, research_terms_by_rate,
)
from lab_arena import collection_logging, contracts, store
from lab_arena.credentials import OPENROUTER_FUNDING_FIELDS


class GeneratorRoute(NamedTuple):
    revision: str
    tag: str


# Slot order is part of the batch. Evidence for both APIs is in docs/locked-collection.md.
GENERATOR_ROUTES = {
    "moonshotai/kimi-k3.1-pro": GeneratorRoute(
        "moonshotai/kimi-k3.1-pro-20261023", "deepinfra/bf16"
    ),
    "deepseek/deepseek-v4-pro-0813": GeneratorRoute(
        "deepseek/deepseek-v4-pro-20260813", "deepinfra/fp8"
    ),
    "mistralai/mistral-large-4-0": GeneratorRoute(
        "mistralai/mistral-large-4-0-20261006", "mistral/zdr"
    ),
    "qwen/qwen3.8-27b": GeneratorRoute(
        "qwen/qwen3.8-27b-20260814", "deepinfra/fp8"
    ),
    "nvidia/nemotron-3.5-super-vl": GeneratorRoute(
        "nvidia/nemotron-3.5-super-vl-20261015", "deepinfra/fp4"
    ),
    "deepseek/deepseek-v4.1-flash-1017": GeneratorRoute(
        "deepseek/deepseek-v4.1-flash-20261017", "particle-ai/us/flex"
    ),
}
MODELS = tuple(GENERATOR_ROUTES)
# Strict zero-retention hosted student routes for subnet C3 failure-state mining.
# Hosted student routes serve quantized weights (fp4) and must remain quarantined
# out of positive bf16 SFT and on-policy RLOO arms during dataset freezing.
HOSTED_STUDENT_ROUTES = {
    "thinkingmachines/inkling-2-mini": GeneratorRoute(
        "thinkingmachines/inkling-2-mini-20261120", "primeintellect/fp4"
    ),
}
# Pinned hosted student routes whose upstream model license (Apache-2.0) directly
# authorizes downstream training under OpenRouter's passthrough terms without
# relying on OpenRouter's optional catalog distillable=true filter.
DIRECT_LICENSE_HOSTED_STUDENTS = {
    "thinkingmachines/inkling-2-mini": "apache-2.0",
}


class CorrectionTeacher(NamedTuple):
    pin: GeneratorRoute
    control: str
    publisher: str
    provider: str
    precision: str
    training_basis: str


# Direct licenses are scoped to selected P8 corrections. See registered-sales-programs.md.
INKLING_SMALL = "thinkingmachines/inkling-2-small"
CORRECTION_TEACHERS = {
    INKLING_SMALL: CorrectionTeacher(
        GeneratorRoute("thinkingmachines/inkling-2-small-20261107", "deepinfra/fp4"),
        "deepseek/deepseek-v4.1-flash-1017", "thinkingmachines/Inkling-2-Small",
        "DeepInfra", "fp4", "owner_reviewed_apache_2_0",
    ),
}
INKLING_SMALL_ROUTE = CORRECTION_TEACHERS[INKLING_SMALL].pin
CORRECTION_PAIRS = frozenset((m, entry.control) for m, entry in CORRECTION_TEACHERS.items())
STANDING_ROUTES = {
    **GENERATOR_ROUTES, **HOSTED_STUDENT_ROUTES,
    **{m: entry.pin for m, entry in CORRECTION_TEACHERS.items()},
}
# New standing packs send these models to a successor route. The original pins above
# drop an optional nested array from tool arguments (P7's registrations list, Dec 12
# canary), so their posts arrive without it. Registered packs keep the route they were
# signed with, their batch IDs and their claims. Correction-pair packs keep the pair's
# registered route (migration 872). Migration 947 lets the Flash claim accept both.
STANDING_SUCCESSOR_TAGS = {
    "moonshotai/kimi-k3.1-pro": "baseten/fp8",
    "deepseek/deepseek-v4.1-flash-1017": "cohere/fp8",
}


def standing_tag(model, models=()):
    """The route a newly built standing pack pins for ``model``."""
    if CORRECTION_TEACHERS.keys() & set(models):
        return STANDING_ROUTES[model].tag
    return STANDING_SUCCESSOR_TAGS.get(model, STANDING_ROUTES[model].tag)


def standing_tag_approved(model, tag):
    """A standing pack may pin a model's original route or its reviewed successor."""
    return model in STANDING_ROUTES and tag in (STANDING_ROUTES[model].tag, STANDING_SUCCESSOR_TAGS.get(model))


def correction_pair(routes):
    """Expanded route maps include all baseline models, even on student jobs."""
    from lab_arena import ranked_campaign
    if routes in ranked_campaign.EVALUATION_ROUTE_SETS:
        return None
    extra = CORRECTION_TEACHERS.keys() & routes.keys()
    if not extra:
        return None
    teacher, = extra
    pair = teacher, CORRECTION_TEACHERS[teacher].control
    if any(routes.get(m) != STANDING_ROUTES[m].tag for m in pair):
        raise ValueError("unreviewed correction pair")
    return pair


PROVIDERS = ("openrouter",)
RESEARCH_PROVIDERS = ("openrouter", "deepline")
RESEARCH_SCENARIO = re.compile(r"research-[A-Za-z0-9_-]{1,96}")
TASK_SCOPE = "synthetic_workflows"
SYNTHETIC_SCENARIO = re.compile(
    r"(?:C[0-9]{2}|K[0-9]{2}|B[1-8]|E[1-7]|P[1-7])-s[1-9][0-9]{0,7}"
)
SCOPE = {
    op: "lab_arena.collection." + op + ".v1"
    for op in (
        "register", "revoke", "increase", "statement", "receipts",
        "decisionmodels_register", "decisionmodels_revoke", "decisionmodels_statement",
    )
}
CORRECTION_SCOPE = "synthetic_corrections"
# Keep historical consent identifiable without upgrading its permissions.
LEGACY_COMPARISON_TERMS_HASH = "sha256:df00d01897792eca6eb2aa88eab4a16dcba253ef3c8998581a124dead92686ca"
LEGACY_CORRECTION_TERMS_HASHES = {
    "pilot": "sha256:41588b51710c8218e5dce56ef12386709e4ebd2409ca76fe4427251425cc6119",
    "live": "sha256:88d5b6886024e7aa5960c3d76586e2831d96650c071a348b145d19a7e155ba6c",
}

PILOT_AND_PANEL_PAY = (
    "Pilot work pays no emissions. In live mode an authentic completed assignment earns its approved "
    "fixed quote, regardless of spend or model performance. "
)
VERIFIED_WORKFLOW_PAY = (
    "I earn the published fixed quote for a completed assignment under the offer I sign if its sales "
    "task passes the native checks and Leadpoet verifies the complete authorized trace, original "
    "reasoning and settled provider charges. Failed, partial and unverifiable work earns no quote. "
    "The price is set in advance at 1.25 times the measured reference cost for that model and task. "
)
PAID_OFFER_ID = re.compile(r"dv-[0-9a-f]{64}")
VERIFIED_PRICE_SCHEMA = "leadpoet.collection.verified_p7_prices.v1"
VERIFIED_TASK_PRICE_SCHEMA = "leadpoet.collection.verified_task_prices.v1"
PAID_TASK_FAMILIES = {"verified_p7_v1": "P", "verified_sales_evidence_v1": "P8"}

SYNTHETIC_TRAINING_TERMS = (
    "I authorize Leadpoet to charge my dedicated OpenRouter key up to my signed rolling 24-hour limit "
    "for the synthetic sales tasks, scope and payment mode in this enrollment. The subnet assigns the "
    "agent and model. Tasks may include model comparisons, repeat runs or continuations from a saved state. "
    "Failed and partial attempts can incur charges. " + PILOT_AND_PANEL_PAY +
    "If quotes exceed the epoch's available emissions, each quote is scaled proportionally. Unpaid "
    "differences do not carry forward. Leadpoet pays for private verification. "
    "Leadpoet may record messages, original reasoning exposed by the provider, tools, results, evidence, "
    "task states, costs, checks and outcomes from successful, failed and partial runs. I assign to Leadpoet "
    "any rights I hold in those outputs. Where assignment is unavailable, I grant Leadpoet a perpetual, "
    "worldwide, royalty-free, transferable and sublicensable license to store, evaluate, train on, publish "
    "and license them, including as complete trajectories or chosen/rejected pairs. Other rights holders' "
    "licenses and privacy protections still apply. I will keep private run data confidential, keep no "
    "copies beyond my funding statements, and disable input/output logging, sharing and external trace "
    "broadcast on the enrolled key. The management key is used only to verify the runtime key. I may "
    "revoke access at any time. Revocation blocks new calls. Already dispatched calls may still be billed. "
    "This authorization covers only synthetic tasks using OpenRouter and local tools. Live research, hosted "
    "search and Deepline charges require separate authorization. Changing mode or scope requires a new signature."
)
PAID_WORKFLOW_TERMS = SYNTHETIC_TRAINING_TERMS.replace(PILOT_AND_PANEL_PAY, VERIFIED_WORKFLOW_PAY)
PAID_WORKFLOW_TERMS_HASH = contracts.hash_bytes(PAID_WORKFLOW_TERMS.encode())
SYNTHETIC_TRAINING_TERMS_HASH = contracts.hash_bytes(SYNTHETIC_TRAINING_TERMS.encode())
# These public names are used by existing miners and configuration tooling.
TERMS = CORRECTION_TERMS = LIVE_CORRECTION_TERMS = SYNTHETIC_TRAINING_TERMS
TERMS_HASH = SYNTHETIC_TRAINING_TERMS_HASH


LABEL = re.compile(r"[A-Za-z0-9_.:-]{1,128}")
SHA = re.compile(r"sha256:[0-9a-f]{64}")
MAX_MICROUSD = 10_000_000_000
RECEIPT_PAGE_SIZE = 200
_SIGNATURES = {
    "research_credit_due": (),
    "research_price": (("job", "uuid"), ("lease", "text"), ("tariff","text")),
    "research_credit_observed": (("key", "uuid"), ("checked", "timestamptz"), ("proof", "jsonb")),
    "register": (
        ("id", "uuid"),
        ("hotkey", "text"),
        ("owner", "text"),
        ("mode", "text"),
        ("consent", "jsonb"),
        ("cap", "bigint"),
        ("openrouter", "jsonb"),
        ("deepline", "jsonb"),
    ),
    "revoke": (("id", "uuid"), ("hotkey", "text"), ("mode", "text")),
    "increase_cap": (
        ("id", "uuid"),
        ("registration", "uuid"),
        ("hotkey", "text"),
        ("owner", "text"),
        ("mode", "text"),
        ("from", "bigint"),
        ("to", "bigint"),
        ("request", "jsonb"),
        ("terms", "text[]"),
    ),
    "claim": (
        ("job", "uuid"),
        ("token_hash", "text"),
        ("batch", "text"),
        ("mode", "text"),
        ("commit", "text"),
        ("scenarios", "jsonb"),
        ("models", "jsonb"),
        ("prices", "jsonb"),
        ("budgets", "jsonb"),
        ("terms_hash", "text"),
    ),
    "credential": (("job", "uuid"), ("token_hash", "text"), ("provider", "text")),
    "finish": (
        ("job", "uuid"),
        ("token_hash", "text"),
        ("status", "text"),
        ("quality", "jsonb"),
        ("artifact", "text"),
        ("epoch", "bigint"),
    ),
    "prepare_launch": (
        ("job", "uuid"), ("token_hash", "text"), ("quality", "jsonb"), ("artifact", "text"),
    ),
    "launch_finish": (("job", "uuid"), ("anchor", "jsonb")),
    "report_logging": (("job", "uuid"), ("lease", "text"), ("request", "text"), ("generation", "text")),
    "logging_barred": (("hotkey", "text"), ("owner", "text"), ("fingerprint", "text")),
    "statement": (("hotkey", "text"), ("mode", "text")),
    "vault_receipts": (
        ("hotkey", "text"),
        ("mode", "text"),
        ("since", "bigint"),
        ("job", "uuid"),
        ("request", "text"),
        ("limit", "integer"),
    ),
}


_VAULT_PRIVACY_REFUSALS = frozenset({
    "openrouter_logging_enabled", "openrouter_data_sharing_enabled", "openrouter_trace_destination_present",
})


class IntakeError(ValueError):
    def __init__(self, code, status=400):
        self.code, self.status = code, status
        super().__init__(code)


def live_finney_arena():
    # Match the production gateway defaults in lab_arena.wiring.
    return (
        os.environ.get("LAB_ARENA_MODE") == "live"
        and os.environ.get("LAB_ARENA_NETWORK", "finney") == "finney"
        and os.environ.get("LAB_ARENA_NETUID", "71") == "71"
    )


def mode_from_environment():
    mode = os.environ.get("LAB_ARENA_COLLECTION_MODE", "off")
    if mode not in {"off", "pilot", "live"}:
        raise IntakeError("collection_mode_invalid", 503)
    return mode


def correction_terms_hash(mode="pilot"):
    if mode not in ("pilot", "live"):
        raise IntakeError("collection_scope_unavailable", 422)
    setting = "LAB_ARENA_CORRECTION_TERMS_SHA256" if mode == "pilot" else "LAB_ARENA_LIVE_CORRECTION_TERMS_SHA256"
    digest = SYNTHETIC_TRAINING_TERMS_HASH
    if os.getenv(setting, digest) != digest:
        raise IntakeError("collection_correction_terms_unavailable", 503)
    return digest


def require_correction_grant(mode, digest):
    """Keep signed legacy work valid within its original mode and task scope."""
    current = correction_terms_hash(mode)
    if digest not in (current, LEGACY_CORRECTION_TERMS_HASHES[mode]):
        raise IntakeError("collection_correction_terms_changed")
    return digest


def active_pool_reward_rate(transport):
    try:
        rate = transport.rpc("collection_pool_reward_rate_bps_v1", {})
    except store.ArenaStoreError as exc:
        error = getattr(exc, "store_error", {}) or {}
        if (error.get("operation") == "rpc"
                and error.get("resource") == "collection_pool_reward_rate_bps_v1"
                and error.get("code") in ("42883", "PGRST202")):
            return 12500  # The pre-migration database supports only the original rate.
        raise
    try:
        return require_reward_rate(rate)
    except ValueError as exc:
        raise IntakeError("collection_pool_rate_unavailable", 503) from exc


def logging_policy_notice():
    """Public enforcement notice; the signed spending terms have their original digest."""
    return {
        "effective_at": collection_logging.ENFORCE_FROM,
        "message": (
            "Disable input/output logging and data sharing in your SN71 OpenRouter workspace. "
            "Remove external trace destinations. For calls reserved from the effective "
            "time, verified storage of private input or output from your specific funded call revokes "
            "your hotkey's active collection grants and bars it from new Arena rounds and from "
            "supplying the tool market. While a finding is open, all of the "
            "hotkey's unsigned collection reward targets are withheld and are forfeited when the "
            "epoch weights are signed. Previously signed weights are unaffected. You can review your "
            "statement or revoke funding before the deadline."
        ),
    }


def terms(mode, task_scope=TASK_SCOPE, *, reward_rate_bps=None, funded_provider=None, source_profile=None):
    if source_profile is not None and (source_profile != PUBLIC_SCRAPE_SCOPE or funded_provider != "deepline"):
        raise IntakeError("collection_scope_unavailable", 422)
    if funded_provider is not None and (mode != "live" or task_scope != LIVE_RESEARCH_POOL_SCOPE or funded_provider not in RESEARCH_PROVIDERS):
        raise IntakeError("collection_scope_unavailable", 422)
    if mode == "live" and task_scope in STANDING_POOL_SCOPES:
        default_rate = 12500 if task_scope == POOL_SCOPE else 15000
        rate = default_rate if reward_rate_bps is None else reward_rate_bps
        try:
            text, digest = standing_terms_for_scope(task_scope, rate)
        except ValueError:
            if task_scope == POOL_SCOPE:
                raise
            raise IntakeError("collection_scope_unavailable", 422) from None
        doc = {
            "mode": mode,
            "task_scope": task_scope,
            "terms": text,
            "terms_sha256": digest,
            "network": "finney",
            "netuid": 71,
            "cap_type": "lifetime",
            "reward_multiplier": f"{rate / 10000:.2f}",
            "logging_policy_notice": logging_policy_notice(),
        }
        if task_scope == LIVE_RESEARCH_POOL_SCOPE:
            doc["providers"] = list(RESEARCH_PROVIDERS)
            if funded_provider is not None:
                text, digest = research_terms_by_rate(funded_provider, source_profile)[rate]
                doc.update(funded_provider=funded_provider, providers=[funded_provider], terms=text, terms_sha256=digest)
                if source_profile:
                    doc["source_profile"] = source_profile
        return doc
    if task_scope not in (TASK_SCOPE, CORRECTION_SCOPE) or mode not in ("pilot", "live"):
        raise IntakeError("collection_scope_unavailable", 422)
    if task_scope == CORRECTION_SCOPE:
        correction_terms_hash(mode)
    return {
        "mode": mode,
        "task_scope": task_scope,
        **({"logging_policy_notice": logging_policy_notice()} if mode == "live" else {}),
        "max_selectable_slots_per_utc_day": MAX_DAILY_SLOTS,
        "terms": SYNTHETIC_TRAINING_TERMS,
        "terms_sha256": SYNTHETIC_TRAINING_TERMS_HASH,
        "network": "finney",
        "netuid": 71,
    }


def comparison_offer(transport, offer_id=None):
    """Expose only the public offer and its prices from the immutable schedule."""
    try:
        if offer_id is not None and (not isinstance(offer_id, str) or not PAID_OFFER_ID.fullmatch(offer_id)):
            raise IntakeError("collection_offer_unknown", 404)
        if offer_id is None:
            schedule = transport.rpc("collection_reward_schedule_v1", {})
            if (schedule.get("pilot_evidence", {}).get("schema") == VERIFIED_PRICE_SCHEMA
                    and not schedule.get("staged")):
                schedule = transport.rpc("collection_offer_schedule_v1", {"p_offer": None})
        else:
            schedule = transport.rpc("collection_offer_schedule_v1", {"p_offer": offer_id})
            if schedule.get("pilot_evidence", {}).get("live_batch_id") != offer_id:
                raise IntakeError("collection_offer_unknown", 404)
        if schedule == {}:
            return {"fixed_quotes": []}
        evidence = schedule["pilot_evidence"]
        prices, budgets = evidence["prices"], evidence["budgets"]
        if not isinstance(prices, dict) or not isinstance(budgets, dict) or not prices:
            raise ValueError("invalid price schedule")
        quotes = []
        offer = {"fixed_quotes": quotes}
        if evidence.get("schema") in (VERIFIED_PRICE_SCHEMA, VERIFIED_TASK_PRICE_SCHEMA):
            family = PAID_TASK_FAMILIES[evidence["payment_rule"]] if evidence.get("schema") == VERIFIED_TASK_PRICE_SCHEMA else "P"
            offer_id = evidence["live_batch_id"]
            if (not isinstance(offer_id, str) or not PAID_OFFER_ID.fullmatch(offer_id)
                    or set(prices) != {family} or set(budgets) != {family}
                    or not prices[family] or set(prices[family]) != set(budgets[family])
                    or not set(prices[family]).issubset(MODELS)):
                raise ValueError("invalid priced workflow offer")
            offer.update(offer_id=offer_id, terms=PAID_WORKFLOW_TERMS, terms_sha256=PAID_WORKFLOW_TERMS_HASH)
            if evidence.get("schema") == VERIFIED_TASK_PRICE_SCHEMA:
                offer["reference_runs"] = evidence["job_count"]
                if "historical_realization" in evidence:
                    offer["historical_realization"] = evidence["historical_realization"]
            if schedule.get("available_offers"):
                offer["available_offers"] = schedule["available_offers"]
        for family in ("B", "C", "E", "K", "P", "P8"):
            if family not in prices:
                continue
            for model in MODELS:
                if "offer_id" in offer and model not in prices[family]:
                    continue
                quotes.append({
                    "task_class": family,
                    "model": model,
                    "quote_microusd": _micros(prices[family][model], 1),
                    "cap_microusd": _micros(budgets[family][model], 1),
                })
        return offer
    except IntakeError:
        raise
    except (KeyError, TypeError, ValueError, store.ArenaStoreError) as exc:
        raise IntakeError("collection_comparison_prices_unavailable", 503) from exc


def approved_comparison_quotes(transport):
    return comparison_offer(transport)["fixed_quotes"]


def open_correction_quotes(transport):
    register_signatures()
    try:
        quotes = transport.rpc("collection_open_correction_quotes_v1", {})
    except store.ArenaStoreError as exc:
        raise IntakeError("collection_compensated_corrections_unavailable", 503) from exc
    if not isinstance(quotes, list):
        raise IntakeError("collection_compensated_corrections_unavailable", 503)
    return quotes


def scope_id(mode):
    return f"finney:71:locked-collection:{mode}"


MAX_DAILY_SLOTS = 6
REGISTRATION_FIELDS = {"credentials_sha256", "terms_sha256", "daily_cap_microusd", "task_scope"}


def signed_daily_slots(body):
    if set(body) - {"offer_id", "max_slots_per_utc_day"} != REGISTRATION_FIELDS:
        raise IntakeError("collection_consent_invalid")
    if body["terms_sha256"] == PAID_WORKFLOW_TERMS_HASH:
        if (body["task_scope"] != TASK_SCOPE or not isinstance(body.get("offer_id"), str)
                or not PAID_OFFER_ID.fullmatch(body["offer_id"])):
            raise IntakeError("collection_consent_invalid")
    elif "offer_id" in body:
        raise IntakeError("collection_consent_invalid")
    slots = body.get("max_slots_per_utc_day", 1)
    if type(slots) is not int or not 1 <= slots <= MAX_DAILY_SLOTS:
        raise IntakeError("collection_consent_invalid")
    if "max_slots_per_utc_day" in body and body["terms_sha256"] not in (SYNTHETIC_TRAINING_TERMS_HASH, PAID_WORKFLOW_TERMS_HASH):
        raise IntakeError("collection_consent_invalid")
    return slots


def standing_limit(body):
    allowed_hashes = (
        LIVE_RESEARCH_GRANT_HASHES
        if body.get("task_scope") == LIVE_RESEARCH_POOL_SCOPE
        else POOL_GRANT_HASHES
    )
    optional = {"replaces_registration_id"}
    inference_opt_in = "provider_inference_consent" in body or "provider_inference_consent_sha256" in body
    if inference_opt_in:
        if not {
            "provider_inference_consent", "provider_inference_consent_sha256"
        } <= set(body):
            raise IntakeError("collection_consent_invalid")
        optional.update({"provider_inference_consent", "provider_inference_consent_sha256"})
    if "funded_provider" in body:
        if body.get("task_scope") != LIVE_RESEARCH_POOL_SCOPE or body["funded_provider"] not in RESEARCH_PROVIDERS:
            raise IntakeError("collection_consent_invalid")
        optional.add("funded_provider")
        if "source_profile" in body:
            if body["funded_provider"] != "deepline" or body["source_profile"] != PUBLIC_SCRAPE_SCOPE:
                raise IntakeError("collection_consent_invalid")
            optional.add("source_profile")
        allowed_hashes = {digest for _, digest in research_terms_by_rate(body["funded_provider"], body.get("source_profile")).values()}
    if (set(body) - optional != {"credentials_sha256", "terms_sha256", "task_scope", "spend_limit_microusd", "priority"}
            or body["task_scope"] not in STANDING_POOL_SCOPES or not isinstance(body["terms_sha256"], str)
            or body["terms_sha256"] not in allowed_hashes
            or type(body["priority"]) is not int or body["priority"] not in (0, 1)):
        raise IntakeError("collection_consent_invalid")
    if "replaces_registration_id" in body:
        _uuid(body["replaces_registration_id"])
    if inference_opt_in:
        from lead_order_vault import provider_inference

        consent = body["provider_inference_consent"]
        if not isinstance(consent, dict) or body["task_scope"] != POOL_SCOPE:
            raise IntakeError("collection_consent_invalid")
        try:
            contracts.require_hotkey(consent["miner_hotkey"], "provider_inference_consent.miner_hotkey")
            expected = provider_inference.consent_document(
                provider="openrouter", model=consent["model"], region="global", task_scope=POOL_SCOPE,
                miner_hotkey=consent["miner_hotkey"], spend_limit_microusd=body["spend_limit_microusd"],
            )
        except (contracts.ArenaContractError, provider_inference.InferenceError, KeyError, TypeError):
            raise IntakeError("collection_consent_invalid") from None
        consent_hash = provider_inference.consent_sha256(expected)
        if (provider_inference.consent_sha256(consent) != consent_hash
                or body["provider_inference_consent_sha256"] != consent_hash):
            raise IntakeError("collection_consent_invalid")
    return _micros(body["spend_limit_microusd"], 1)


CAP_INCREASE_FIELDS = {"registration_id", "spend_limit_microusd", "increase_microusd", "new_spend_limit_microusd"}
MIN_CAP_INCREASE_MICROUSD = 10_000  # one cent


def cap_increase(body):
    """The signed raise: the limit the miner saw, the amount added and the new limit."""
    if not isinstance(body, Mapping) or set(body) != CAP_INCREASE_FIELDS:
        raise IntakeError("collection_request_invalid", 400)
    current = _micros(body["spend_limit_microusd"], 1)
    added = _micros(body["increase_microusd"], MIN_CAP_INCREASE_MICROUSD)
    if body["new_spend_limit_microusd"] != current + added:
        raise IntakeError("collection_request_invalid", 400)
    return _uuid(body["registration_id"]), current, _micros(current + added, 1)


def _micros(value, minimum):
    if type(value) is not int or not minimum <= value <= MAX_MICROUSD:
        raise IntakeError("collection_money_invalid")
    return value


def _uuid(value):
    try:
        parsed = uuid.UUID(value)
        if str(parsed) == value:
            return value
    except (ValueError, TypeError, AttributeError):
        pass
    raise IntakeError("collection_id_invalid")


def register_signatures():
    store.FUNCTION_SIGNATURES.setdefault(
        "collection_priced_claim_v1",
        tuple(("p_" + name, kind) for name, kind in _SIGNATURES["claim"]) + (("p_expected_model", "text"),),
    )
    store.FUNCTION_SIGNATURES.setdefault("collection_governed_claim_v1",
        store.FUNCTION_SIGNATURES["collection_priced_claim_v1"] + (("p_epoch","bigint"),("p_routes","jsonb")))
    store.FUNCTION_SIGNATURES.setdefault("collection_interrupted_pilot_judges_v1", (("p_batch", "text"),))
    store.FUNCTION_SIGNATURES.setdefault("collection_cap_increases_v1", (("p_registrations", "uuid[]"),))
    store.FUNCTION_SIGNATURES.setdefault("collection_training_consents_v1", (("p_batch", "text"),))
    store.FUNCTION_SIGNATURES.setdefault("collection_export_rosters_v1", (("p_batches", "text[]"),))
    store.FUNCTION_SIGNATURES.setdefault("collection_export_rosters_v2", (("p_batches", "text[]"), ("p_known", "text[]")))
    store.FUNCTION_SIGNATURES.setdefault("collection_open_correction_quotes_v1", ())
    store.FUNCTION_SIGNATURES.setdefault("collection_correction_tariff_v1", (("p_batch", "text"),))
    store.FUNCTION_SIGNATURES.setdefault("collection_experiment_costs_v1", (("p_batch", "text"),))
    store.FUNCTION_SIGNATURES.setdefault("collection_correction_measurement_v1", (("p_batch", "text"),))
    store.FUNCTION_SIGNATURES.setdefault(
        "collection_reward_statement_v1", (("p_hotkey", "text"),)
    )
    for name, fields in _SIGNATURES.items():
        signature = tuple(("p_" + k, t) for k, t in fields)
        existing = store.FUNCTION_SIGNATURES.setdefault(
            "collection_" + name + "_v1", signature
        )
        if tuple(existing) != signature:
            raise RuntimeError("collection RPC signature conflict")


class CollectionIntake:
    _credential_reader = "credential"

    def __init__(self, transport, credential_manager, mode):
        if mode not in ("pilot", "live"):
            raise IntakeError("collection_inactive", 404)
        register_signatures()
        self._last_credit_attempt = None
        self._logging_watches = {}
        self._logging_lock = threading.Lock()
        self.transport, self.credential_manager, self.mode = (
            transport,
            credential_manager,
            mode,
        )

    def _rpc(self, name, **params):
        result = self.transport.rpc(
            f"collection_{name}_v1", {"p_" + k: v for k, v in params.items()}
        )
        if isinstance(result, Mapping) and "error" in result:
            status = 403 if result["error"] == "collection_logging_barred" else 409
            raise IntakeError(result["error"], status)
        return result

    def register(self, signed, owner, credentials, *, published=None):
        """Caller authenticates the scoped signed envelope. Only that envelope is retained."""
        body, hk = signed["body"], signed["hotkey"]
        task_scope = body.get("task_scope")
        if task_scope in STANDING_POOL_SCOPES:
            if self.mode != "live":
                raise IntakeError("collection_consent_invalid")
            cap = standing_limit(body)
        else:
            signed_daily_slots(body)
            cap = _micros(body["daily_cap_microusd"], 1)
        if published is None:
            if body["task_scope"] == POOL_SCOPE:
                published = terms(self.mode, POOL_SCOPE, reward_rate_bps=active_pool_reward_rate(self.transport))
            elif body["task_scope"] == LIVE_RESEARCH_POOL_SCOPE:
                published = terms(self.mode, LIVE_RESEARCH_POOL_SCOPE, reward_rate_bps=research_publication_rate(active_pool_reward_rate(self.transport)), funded_provider=body.get("funded_provider"), source_profile=body.get("source_profile"))
            else:
                published = terms(self.mode, body["task_scope"])
            if self.mode == "live" and body["task_scope"] == TASK_SCOPE and "offer_id" in body:
                published.update(comparison_offer(self.transport, body["offer_id"]))
        # A miner may retry an enrolled request after its original HTTP response
        # was lost across the uplift. A keyless register RPC can only acknowledge
        # an existing identical signed envelope (including its credential digest).
        replay_only = (
            self.mode == "live" and body["task_scope"] in STANDING_POOL_SCOPES
            and body["terms_sha256"] != published["terms_sha256"]
        )
        research = task_scope == LIVE_RESEARCH_POOL_SCOPE
        funded = body.get("funded_provider") if research else None
        if funded:
            allowed_offers = research_terms_by_rate(funded, body.get("source_profile")).values()
            if ((published.get("terms"), published.get("terms_sha256")) not in allowed_offers or published.get("source_profile") != body.get("source_profile")
                    or published.get("funded_provider") != funded or published.get("providers") != [funded]):
                raise IntakeError("collection_consent_invalid")
        sealed_fields = {"provider", "envelope", "management_envelope"}
        if research and not funded:
            sealed_fields.add("deepline_envelope")
        elif funded == "deepline":
            sealed_fields.remove("management_envelope")
        sealed = (
            task_scope in STANDING_POOL_SCOPES
            and isinstance(credentials, dict)
            and set(credentials) == sealed_fields
            and credentials.get("provider") == ("deepline" if funded == "deepline" else "openrouter")
        )
        if "provider_inference_consent" in body and (
            not sealed
            or body["provider_inference_consent"].get("miner_hotkey") != hk
            or body["provider_inference_consent"].get("provider") != "openrouter"
        ):
            raise IntakeError("collection_attested_research_credentials_required", 422)
        if research and not sealed:
            raise IntakeError("collection_attested_research_credentials_required", 422)
        if (
            (body["terms_sha256"] != published["terms_sha256"] and not replay_only)
            or body.get("offer_id") != published.get("offer_id")
            or signed["round_id"] != scope_id(self.mode)
            or not isinstance(credentials, dict)
            or (not sealed and set(credentials) != set(OPENROUTER_FUNDING_FIELDS))
            or not all(isinstance(v, str) for v in credentials.values())
            or (not sealed and body["credentials_sha256"] != contracts.document_hash(credentials))
        ):
            raise IntakeError("collection_consent_invalid")
        if self.mode == "live":
            if body["task_scope"] == CORRECTION_SCOPE:
                quotes = published.get("fixed_quotes")
                if "fixed_quotes" not in published:
                    quotes = open_correction_quotes(self.transport)
                if not quotes:
                    raise IntakeError("collection_compensated_corrections_unavailable", 503)
            elif "fixed_quotes" in published and not published["fixed_quotes"]:
                raise IntakeError("collection_comparison_prices_unavailable", 503)
        if research:
            required = ((funded, "envelope"),) if funded else (("openrouter", "envelope"), ("deepline", "deepline_envelope"))
            for provider, field in required:
                self._verify_research_envelope(provider, credentials[field], signed)
        registration = str(uuid.UUID(hex=signed["request_id"]))
        prefix = "collection:" + registration
        key = None
        deepline = None
        if not replay_only:
            if sealed:
                from lab_arena import collection_vault
                from lab_arena.lead_orders.vault_client import VaultUnavailable
                from lead_order_vault import trust

                try:
                    if (
                        not collection_vault.enabled()
                        or self.transport.rpc("collection_vault_protocol_v1", {}) != "native-reservation-v1"
                    ):
                        raise ValueError("standing_vault_unavailable")
                    check = collection_vault.client().check(
                        **credentials, standing_consent=signed, standing_paid=True
                    )
                except (ValueError, trust.TrustError, VaultUnavailable):
                    raise IntakeError("collection_vault_unverified", 503) from None
                fingerprint = check.get("standing_fingerprint")
                if check.get("status") == "invalid" and check.get("reason") in _VAULT_PRIVACY_REFUSALS:
                    raise IntakeError(check["reason"], 422)
                if (
                    check.get("standing_protocol") != "native-reservation-v1"
                    or check.get("status") != "valid"
                    or check.get("miner_hotkey") != hk
                    or not isinstance(fingerprint, str)
                    or not contracts.SHA256_RE.fullmatch(fingerprint)
                ):
                    raise IntakeError("collection_vault_key_unverified", 422)
                encrypted = credentials["envelope"]
                if "deepline_envelope" in credentials:
                    dl_fp = check.get("deepline_fingerprint")
                    if not isinstance(dl_fp, str) or not contracts.SHA256_RE.fullmatch(dl_fp):
                        raise IntakeError("collection_vault_key_unverified", 422)
                    deepline = {
                        "key_id": str(uuid.uuid5(uuid.UUID(registration), "deepline")),
                        "fingerprint": dl_fp,
                        "ciphertext_b64": credentials["deepline_envelope"],
                    }
            else:
                encrypted = self.credential_manager.validate_openrouter_funding(
                    credentials, submission_id=prefix, miner_hotkey=hk
                )
                fingerprint = contracts.hash_bytes(credentials["openrouter_api_key"].encode())
            verified_provider = funded or "openrouter"
            key = {
                "key_id": str(uuid.uuid5(uuid.UUID(registration), verified_provider)),
                "fingerprint": fingerprint,
                "ciphertext_b64": encrypted,
            }
            if funded and check.get("provider_credit") is None:
                raise IntakeError("collection_vault_key_unverified", 422)
            if funded == "deepline":
                key["provider_credit"] = collection_vault.research_credit_proof(check, signed)
                deepline, key = key, None
            elif funded == "openrouter":
                key["management_envelope"] = credentials["management_envelope"]
                key["provider_credit"] = check["provider_credit"]
            elif body["task_scope"] in STANDING_POOL_SCOPES:
                proof = (
                    check.get("provider_credit")
                    if sealed
                    else self.credential_manager.standing_credit(
                        credentials["openrouter_api_key"],
                        management_key=credentials["openrouter_management_key"],
                    )
                )
                if proof is not None:
                    key["provider_credit"] = proof
        return self._rpc(
            "register",
            id=registration,
            hotkey=hk,
            owner=owner,
            mode=self.mode,
            consent=signed,
            cap=cap,
            openrouter=key,
            deepline=deepline,
        )

    def logging_watch(self, job, *, reservation_active=None):
        """Check paid calls only after the published notice period."""
        if reservation_active is None:
            reservation_active = collection_logging.call_checks_active()
        if not reservation_active:
            return None
        with self._logging_lock:
            watch = self._logging_watches.get(job["job_id"])
            if watch is None:
                check = collection_logging.mode()
                if check == collection_logging.OFF:
                    return None
                watch = self._logging_watches[job["job_id"]] = collection_logging.Watch(
                    partial(self._report_logging, job["job_id"], job["lease_token"]),
                    strict=check == collection_logging.STRICT,
                )
            return watch

    def sampled_coverage(self, job_id):
        """Snapshot selection after generation, before settlement. No verdict is implied."""
        with self._logging_lock:
            watch = self._logging_watches.get(job_id)
            if watch is None or not watch.sampled_out:
                return {}
            return {"sampled_privacy": {
                "revision": self.synthetic_audit.revision,
                "selected": watch.audited,
                "sampled_out": watch.sampled_out,
            }}

    def _report_logging(self, job_id, lease_token, request_id, generation_id):
        # Records the receipt-bound finding and revokes active grants in one transaction.
        result = self._rpc("report_logging", job=_uuid(job_id), lease=store.hash_lease_token(lease_token),
                           request=request_id, generation=generation_id)
        if not isinstance(result, Mapping) or result.get("status") not in ("revoked", "cleared"):
            raise IntakeError("collection_finding_unconfirmed", 503)
        return result["status"]

    def revoke(self, hotkey, registration_id):
        return self._rpc(
            "revoke", id=_uuid(registration_id), hotkey=hotkey, mode=self.mode
        )

    def increase(self, signed, owner):
        """Raise one active standing grant's lifetime limit. Its sealed keys and consent stay as signed."""
        if self.mode != "live":
            raise IntakeError("collection_consent_invalid")
        registration, current, new_limit = cap_increase(signed["body"])
        return self._rpc(
            "increase_cap",
            id=str(uuid.UUID(hex=signed["request_id"])),
            registration=registration,
            hotkey=signed["hotkey"],
            owner=owner,
            mode=self.mode,
            to=new_limit,
            request=signed,
            terms=raisable_terms(active_pool_reward_rate(self.transport)),
            **{"from": current},
        )

    def statement(self, hotkey):
        statement = self._rpc("statement", hotkey=hotkey, mode=self.mode)
        if self.mode == "live":
            statement["logging_policy_notice"] = logging_policy_notice()
            from pathlib import Path
            from lab_arena.collection_contributors import statement_payments

            targets = self.transport.rpc(
                "collection_reward_statement_v1", {"p_hotkey": hotkey}
            )
            statement["weight_targets"] = statement_payments(targets, hotkey, Path.home() / ".local/share/leadpoet/collection/watch")
        return statement

    def vault_receipts(self, hotkey, body):
        """One page of the vault's signed receipts for this miner's own lab calls.

        Oldest job first. ``after_job`` and ``after_request`` name the last row
        of the previous page. A call with no receipt yet has a null receipt.
        """
        since, job, request = (body.get(k) for k in ("since", "after_job", "after_request"))
        if (
            not set(body) <= {"since", "after_job", "after_request"}
            or type(since) is not int
            or not 0 <= since <= 4_102_444_800
            or (job is None) != (request is None)
            or (request is not None and (not isinstance(request, str) or not 0 < len(request) <= 160))
        ):
            raise IntakeError("collection_receipts_request_invalid")
        rows = self._rpc(
            "vault_receipts",
            hotkey=hotkey,
            mode=self.mode,
            since=since,
            job=None if job is None else _uuid(job),
            request=request,
            limit=RECEIPT_PAGE_SIZE,
        )
        return {"receipts": rows, "more": len(rows) == RECEIPT_PAGE_SIZE}

    def claim(
        self,
        batch_id,
        scenario_ids,
        harness_commit,
        prices_microusd,
        budgets_microusd,
        *,
        terms_hash=TERMS_HASH,
        expected_model="*",
        job_id=None,
        lease_token=None,
    ):
        if not isinstance(batch_id, str) or not LABEL.fullmatch(batch_id):
            raise IntakeError("collection_batch_invalid")
        paid_offer = bool(PAID_OFFER_ID.fullmatch(batch_id))
        if paid_offer:
            if self.mode != "live" or terms_hash != PAID_WORKFLOW_TERMS_HASH:
                raise IntakeError("collection_terms_changed")
        elif terms_hash not in (LEGACY_COMPARISON_TERMS_HASH, SYNTHETIC_TRAINING_TERMS_HASH):
            raise IntakeError("collection_terms_changed")
        if not isinstance(harness_commit, str) or not re.fullmatch(
            r"[0-9a-f]{40}", harness_commit
        ):
            raise IntakeError("collection_harness_unpinned")
        if (
            not isinstance(scenario_ids, Sequence)
            or isinstance(scenario_ids, (str, bytes))
            or not 1 <= len(scenario_ids) <= 4096
            or any(
                not isinstance(s, str) or not LABEL.fullmatch(s) for s in scenario_ids
            )
            or len(set(scenario_ids)) != len(scenario_ids)
        ):
            raise IntakeError("collection_scenarios_invalid")
        if not all(SYNTHETIC_SCENARIO.fullmatch(s) or (paid_offer and re.fullmatch(r"P8-s[1-9][0-9]{0,7}", s)) for s in scenario_ids):
            raise IntakeError("collection_synthetic_scope_required")
        roster = MODELS
        if paid_offer:
            if len({s.split("-", 1)[0] for s in scenario_ids}) != 1 or not scenario_ids[0].startswith(("P7-", "P8-")):
                raise IntakeError("collection_scenarios_invalid")
            if not isinstance(prices_microusd, Mapping) or not prices_microusd:
                raise IntakeError("collection_price_coverage_invalid")
            roster = tuple(model for model in MODELS if model in prices_microusd)
        for values, minimum in (
            (prices_microusd, 1 if self.mode == "live" else 0),
            (budgets_microusd, 1),
        ):
            if not isinstance(values, Mapping) or set(values) != set(roster):
                raise IntakeError("collection_price_coverage_invalid")
            for amount in values.values():
                _micros(amount, minimum)
        if (job_id is None) != (lease_token is None):
            raise IntakeError("collection_claim_identity_invalid")
        token = lease_token if lease_token is not None else store.new_lease_token()
        if not isinstance(token, str) or not re.fullmatch(r"[0-9a-f]{64}", token):
            raise IntakeError("collection_lease_invalid")
        return self._lease(token, expected_model,
            job=_uuid(job_id) if job_id else str(uuid.uuid4()),
            token_hash=store.hash_lease_token(token),
            batch=batch_id,
            mode=self.mode,
            commit=harness_commit,
            scenarios=list(scenario_ids),
            models=list(roster),
            prices=dict(prices_microusd),
            budgets=dict(budgets_microusd),
            terms_hash=terms_hash,
        )

    def _lease(self, token, expected_model, *, registry_settings=None, route_parent=None, **arguments):
        if registry_settings is not None or route_parent is not None:
            raise IntakeError("registered_work_requires_governed_claim")
        if expected_model == "*":
            job = self._rpc("claim", **arguments)
        else:
            job = self._rpc("priced_claim", expected_model=expected_model, **arguments)
            if expected_model is None:
                return job
        return dict(job, lease_token=token) if job else None

    def claim_experiment(self, experiment, harness_commit, *, fixed_quote=0, expected_model="*"):
        """Claim exactly one frozen slot under its own mode and signed consent."""
        if self.mode != experiment.raw["mode"] or not re.fullmatch(r"xp-[0-9a-f]{64}", experiment.batch_id):
            raise IntakeError("collection_correction_pilot_required")
        terms_hash = require_correction_grant(self.mode, experiment.raw["terms_sha256"])
        _micros(fixed_quote, 0 if self.mode == "pilot" else 1)
        if self.mode == "pilot" and fixed_quote:
            raise IntakeError("pilot_quote_must_be_zero")
        return self._claim_slots(experiment, harness_commit, terms_hash, fixed_quote, expected_model)

    def claim_research_pool(self, experiment, harness_commit, *, expected_model="*"):
        if (
            self.mode != "live"
            or experiment.raw.get("mode") != "live"
            or experiment.raw.get("task_scope") != LIVE_RESEARCH_POOL_SCOPE
            or experiment.raw.get("terms_sha256") not in LIVE_RESEARCH_GRANT_HASHES
            or experiment.raw.get("payment_rule") != POOL_PAYMENT_RULE
            or not re.fullmatch(r"pool-[0-9a-f]{64}", experiment.batch_id)
            or not experiment.slots
        ):
            raise IntakeError("collection_consent_invalid")
        if not all(
            isinstance(case.get("scenario_id"), str)
            and RESEARCH_SCENARIO.fullmatch(case["scenario_id"])
            for case, _, _ in experiment.slots
        ):
            raise IntakeError("collection_scenarios_invalid")
        return self._claim_slots(
            experiment, harness_commit, experiment.raw["terms_sha256"], 0, expected_model
        )

    def claim_pool(self, experiment, harness_commit, *, expected_model="*"):
        if experiment.raw.get("task_scope") == LIVE_RESEARCH_POOL_SCOPE:
            return self.claim_research_pool(
                experiment, harness_commit, expected_model=expected_model
            )
        if (self.mode != "live" or experiment.raw["mode"] != "live"
                or experiment.raw.get("terms_sha256") != POOL_TERMS_HASH
                or experiment.raw.get("payment_rule") != POOL_PAYMENT_RULE
                or not re.fullmatch(r"pool-[0-9a-f]{64}", experiment.batch_id)):
            raise IntakeError("collection_consent_invalid")
        return self._claim_slots(experiment, harness_commit, POOL_TERMS_HASH, 0, expected_model)

    def _claim_slots(self, experiment, harness_commit, terms_hash, fixed_quote, expected_model):
        if not re.fullmatch("[0-9a-f]{40}", harness_commit):
            raise IntakeError("collection_harness_unpinned")
        token = store.new_lease_token()
        from lab_arena.collection_programs import is_retired_program, revision_scoped_program
        doc = experiment.raw.get("program")
        if is_retired_program(doc):
            raise IntakeError("retired_sandbox_registration")
        models = [arm["model"] for _, arm, _ in experiment.slots]
        return self._lease(token, expected_model,
            registry_settings=experiment.settings_hash if revision_scoped_program(doc) else None,
            **({"route_parent":experiment.raw["route_parent"]} if "route_parent" in experiment.raw else {}),
            job=str(uuid.uuid4()), token_hash=store.hash_lease_token(token),
            batch=experiment.batch_id, mode=self.mode, commit=harness_commit,
            scenarios=[case["scenario_id"] for case, _, _ in experiment.slots], models=models,
            prices=dict.fromkeys(models, fixed_quote),
            budgets={arm["model"]:arm["budget_microusd"] for _, arm, _ in experiment.slots},
            terms_hash=terms_hash,
        )

    @staticmethod
    def _verify_research_envelope(provider, sealed, signed):
        from lead_order_vault import envelope

        expected = envelope.standing_purpose("paid", contracts.hash_bytes(envelope.canonical(signed)))
        try:
            header, _ = envelope.read_header(sealed)
        except (ValueError, TypeError):
            raise IntakeError("collection_vault_key_mismatch", 403) from None
        if (header.provider != provider or header.miner_hotkey != signed.get("hotkey")
                or header.purpose != expected or signed.get("body", {}).get("task_scope") != LIVE_RESEARCH_POOL_SCOPE):
            raise IntakeError("collection_vault_key_mismatch", 403)

    def training_credential(self, job_id, lease_token):
        """A selected lease must have a signed opt-in. No runtime-key fallback."""
        row = self._rpc(self._credential_reader, job=_uuid(job_id),
                        token_hash=store.hash_lease_token(lease_token), provider="training") or {}
        sealed = row.get("ciphertext_b64")
        registration = row.get("inference_registration")
        if not isinstance(sealed, str) or not sealed.startswith("lov1.") or not isinstance(registration, dict):
            raise IntakeError("collection_training_consent_required", 403)
        return sealed, registration

    def credential(self, job_id, lease_token, provider):
        allowed_providers = RESEARCH_PROVIDERS if self.mode == "live" else PROVIDERS
        if provider not in allowed_providers:
            raise IntakeError("collection_provider_invalid")
        row = self._rpc(
            self._credential_reader,
            job=_uuid(job_id),
            token_hash=store.hash_lease_token(lease_token),
            provider=provider,
        )
        if not row:
            raise IntakeError("collection_key_unavailable", 403)
        sealed = row.get("ciphertext_b64") or ""
        original_consent = row.get("standing_consent")
        if original_consent is not None or provider == "deepline":
            if not isinstance(original_consent, dict) or original_consent.get("hotkey") != row.get("miner_hotkey"):
                raise IntakeError("collection_vault_key_mismatch", 403)
            self._verify_research_envelope(provider, sealed, original_consent)
            return sealed
        if sealed.startswith("lov1."):
            from lead_order_vault import envelope

            header, _ = envelope.read_header(sealed)
            if (
                header.provider != provider
                or header.miner_hotkey != row.get("miner_hotkey")
                or provider != "openrouter" or not header.purpose.startswith("standing-paid:")
            ):
                raise IntakeError("collection_vault_key_mismatch", 403)
            return sealed
        runtime = self.credential_manager.runtime_key(row, provider)
        if row.get("credit_due") is True and provider == "openrouter" and self._last_credit_attempt != job_id:
            self._last_credit_attempt = job_id
            proof = self.credential_manager.standing_credit(runtime)
            try:
                self._rpc("observe_job_credit", job=job_id, token_hash=store.hash_lease_token(lease_token), proof=proof)
            except store.ArenaStoreError:
                # The signed lease still governs paid calls if a free observation cannot be saved.
                logging.getLogger(__name__).warning("standing provider credit observation unavailable")
        return runtime

    def complete(self, job_id, lease_token, status, quality, artifact_sha256, epoch, *, prepare_launch=False):
        if (
            status not in ("accepted", "rejected", "failed")
            or type(epoch) is not int
            or epoch < 0
        ):
            raise IntakeError("collection_outcome_invalid")
        if (artifact_sha256 is not None or status != "failed") and not SHA.fullmatch(
            str(artifact_sha256)
        ):
            raise IntakeError("collection_artifact_invalid")
        _validate_quality(quality, status=status)
        with self._logging_lock:
            watch = self._logging_watches.get(job_id)
        if watch is not None:
            # Settle every selected read before the run ends. A stored prompt
            # is reported either way; only an accepted run is stopped by it. The
            # watch stays until then, so a retried acceptance is refused again.
            try:
                watch.settle()
            except (collection_logging.PromptStored, collection_logging.PromptCheckUnavailable):
                if status == "accepted":
                    raise
            finally:
                if watch.audited or watch.sampled_out:
                    logging.getLogger(__name__).warning(
                        "synthetic privacy audit job=%s selected=%d sampled_out=%d unchecked=%d",
                        job_id, watch.audited, watch.sampled_out, watch.unchecked)
                if watch.unchecked:
                    logging.getLogger(__name__).warning(
                        "collection job %s: %d miner calls were not checked for stored prompts reasons=%s",
                        job_id, watch.unchecked, dict(watch.unchecked_reasons))
            with self._logging_lock:
                self._logging_watches.pop(job_id, None)
        if prepare_launch:
            if status != "accepted" or self.mode != "live":
                raise IntakeError("collection_launch_invalid")
            return self._rpc(
                "prepare_launch", job=_uuid(job_id), token_hash=store.hash_lease_token(lease_token),
                quality=quality, artifact=artifact_sha256,
            )
        return self._rpc(
            "finish",
            job=_uuid(job_id),
            token_hash=store.hash_lease_token(lease_token),
            status=status,
            quality=quality,
            artifact=artifact_sha256,
            epoch=epoch,
        )


OPENROUTER_BUDGET_LIMITS = ("openrouter_guardrail_budget", "openrouter_workspace_budget", "openrouter_key_limit")


def _validate_quality(summary, *, status=None):
    if summary == {"payment_rule": POOL_PAYMENT_RULE, "training_status": "evaluation_only"} and status == "accepted":
        return  # The DB restricts this verdict to the exact ICP batch and original paid receipt.
    if isinstance(summary, dict) and "incomplete_generator_sha256" in summary:
        if (status != "failed" or not SHA.fullmatch(str(summary["incomplete_generator_sha256"]))
                or set(summary) - {"incomplete_generator_sha256", "funding_refusal"}):
            raise IntakeError("collection_quality_invalid")
        # The finish RPC writes the proof on the governed job and preserves the
        # normal quality payload, including the existing funding refusal.
        summary = {k: v for k, v in summary.items() if k != "incomplete_generator_sha256"}
    if isinstance(summary, dict) and summary.get("training_status") == "incomplete":
        reasons = ("step_limit", "output_limit", "completion_unverified") if status == "rejected" else ()
        if status == "failed":
            reasons = ("research_evidence_unverified",)
        if set(summary) != {"training_status", "completion_reason"} or summary["completion_reason"] not in reasons:
            raise IntakeError("collection_quality_invalid")
        return
    if isinstance(summary, dict) and "funding_refusal" in summary:
        refusal = summary["funding_refusal"]
        if (status != "failed" or set(summary) != {"funding_refusal"}
                or not isinstance(refusal, dict) or set(refusal) != {"request_id", "response_hash", "limit_source"}
                or not isinstance(refusal["request_id"], str)
                or not re.fullmatch(r"[A-Za-z0-9._:-]{1,160}", refusal["request_id"])
                or not isinstance(refusal["response_hash"], str)
                or not re.fullmatch(r"[0-9a-f]{64}", refusal["response_hash"])
                or refusal["limit_source"] not in OPENROUTER_BUDGET_LIMITS):
            raise IntakeError("collection_quality_invalid")
        return

    if not isinstance(summary, dict) or set(summary) - {
        "scores",
        "failure_tags",
        "training_status",
        "payment_rule",
    }:
        raise IntakeError("collection_quality_invalid")
    if "payment_rule" in summary:
        rule = summary["payment_rule"]
        if rule == POOL_PAYMENT_RULE:
            allowed_statuses = {"accepted", "code_rejected"}
        elif rule in PAID_TASK_FAMILIES:
            allowed_statuses = {"needs_review"}
        else:
            raise IntakeError("collection_quality_invalid")
        if set(summary) != {"payment_rule", "training_status"} or summary["training_status"] not in allowed_statuses:
            raise IntakeError("collection_quality_invalid")
    if "training_status" in summary and summary["training_status"] not in {
        "code_rejected",
        "claim_rejected",
        "rejected",
        "salvaged",
        "needs_review",
        "cannot_judge",
        "accepted",
    }:
        raise IntakeError("collection_training_status_invalid")
    if "scores" in summary:
        scores = summary["scores"]
        if (
            not isinstance(scores, dict)
            or set(scores)
            != {"truth", "decision", "completeness", "efficiency", "safety"}
            or any(type(v) is not int or not 0 <= v <= 3 for v in scores.values())
        ):
            raise IntakeError("collection_scores_invalid")
    if "failure_tags" in summary:
        tags = summary["failure_tags"]
        from lab_arena.collection_judge import TAGS

        if (
            not isinstance(tags, list)
            or len(tags) > 5
            or any(type(tag) is not str or tag not in TAGS for tag in tags)
        ):
            raise IntakeError("collection_tags_invalid")
