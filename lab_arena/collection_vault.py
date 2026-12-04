"""Authorized OpenRouter funding on the existing standing collection ledger."""

from __future__ import annotations

from decimal import Decimal
from functools import lru_cache
import hmac
import logging
import os
import time

from lab_arena import broker, contracts, store
from lab_arena.collection_intake import (
    GENERATOR_ROUTES,
    HOSTED_STUDENT_ROUTES,
    MAX_MICROUSD,
    STANDING_ROUTES,
)
from lab_arena.collection_prices import endpoint_prices
from lab_arena.lead_orders.vault_client import (
    VaultClient,
    VaultTransport,
    VaultUnavailable,
)
from lead_order_vault import envelope, trust


def enabled():
    return os.environ.get("LAB_ARENA_STANDING_VAULT") == "1"


@lru_cache(maxsize=1)
def client():
    if not enabled() or not os.environ.get("LEAD_ORDER_VAULT_CALLER_TOKEN"):
        raise ValueError("standing_vault_unavailable")
    return VaultClient(
        trust.load_deployment(), os.environ["LEAD_ORDER_VAULT_CALLER_TOKEN"]
    )


@lru_cache(maxsize=48)
def route_prices(model, route, minute):
    # Only a bounded roster of approved models may reach this public catalog lookup.
    from lab_arena.collection_broker import VERSIONS
    from lab_arena.collection_judge import QUALIFICATION_JUDGES

    if model in HOSTED_STUDENT_ROUTES:
        routes = {
            **{m: r.tag for m, r in GENERATOR_ROUTES.items()},
            **{m: j.route for m, j in QUALIFICATION_JUDGES.items()},
            model: route,
        }
    else:
        routes = dict.fromkeys(VERSIONS, "")
        routes[model] = route
    return endpoint_prices(routes, models=[model])["models"][model]


def research_credit_proof(checked, consent):
    """An older attested build verifies funding but does not read tool metadata.
    The gateway may verify its own account in that case. Other miners' sealed
    keys remain in the enclave.
    """
    import json
    from lead_order_vault import standing_credit
    from lead_order_vault.vault import UpstreamError, https_upstream

    proof = checked.get("provider_credit")
    body = consent["body"]
    if not proof or body.get("source_profile") != "public-company-html-v1":
        return proof
    if (checked.get("provider") != "deepline" or checked.get("miner_hotkey") != consent["hotkey"]
            or checked.get("status") != "valid" or checked.get("standing_protocol") != "native-reservation-v1"):
        return proof
    prices = checked.get("research_tool_prices")
    if prices is None:
        owned = os.environ.get("LAB_ARENA_DEEPLINE_API_KEY")
        if (not owned or contracts.hash_bytes(owned.encode()) != checked.get("standing_fingerprint")
                or contracts.document_hash({"deepline_api_key": owned}) != body.get("credentials_sha256")):
            return proof

        def read(path, *, metadata_only=False):
            headers = {"authorization": "Bearer " + owned, "accept": "application/json"}
            if metadata_only:
                headers["x-deepline-tool-meta-only"] = "1"
            result = https_upstream("GET", "code.deepline.com", path, headers, b"", 3, 65536)
            return json.loads(result.body) if result.status == 200 else None

        try:
            prices = standing_credit.authenticated_plain_html_tariff(
                read(standing_credit.FIRECRAWL_TERMS_PATH, metadata_only=True), read(standing_credit.BILLING_PLAN_PATH)
            )
        except (UpstreamError, ValueError, RecursionError):
            return proof
    expected = {standing_credit.PLAIN_HTML_TARIFF: standing_credit.FIRECRAWL_BASE_MICROUSD}
    if prices != expected or type(prices[standing_credit.PLAIN_HTML_TARIFF]) is not int:
        return proof
    return {**proof, "research_tool_prices": expected}


# Every refusal from consume() answers the caller with one fixed 403. These are the
# codes behind it, recorded on the span so an episode can be told apart from the
# next one without changing what the caller is told.
DENIAL_CODES = frozenset({
    "standing_vault_unauthorized",
    "standing_vault_invalid_readback",
    "standing_vault_readback_unavailable",
    "standing_vault_invalid_research",
    "standing_vault_invalid",
    "standing_vault_invalid_policy",
    "standing_vault_invalid_route",
    "standing_vault_missing_price",
    "standing_vault_invalid_price",
    "standing_vault_charge_exceeds_maximum",
    "standing_vault_reservation_unavailable",
    "research funding holder differs",
    "research request outside approved grant",
    "research model differs",
})
_DENIAL_LABELS = {
    "research funding holder differs": "standing_vault_research_holder_differs",
    "research request outside approved grant": "standing_vault_research_outside_grant",
    "research model differs": "standing_vault_research_model_differs",
}


def denial_code(error):
    """Name one consume() refusal for telemetry, from a closed vocabulary."""
    message = str(error) if isinstance(error, ValueError) else ""
    if message not in DENIAL_CODES:
        return "standing_vault_refused"
    return _DENIAL_LABELS.get(message, message)


def consume(database, document, caller):
    token = os.environ.get("LEAD_ORDER_VAULT_CALLER_TOKEN", "")
    if (
        not enabled()
        or len(token) < 32
        or not isinstance(caller, str)
        or not hmac.compare_digest(
            envelope.reservation_mac(token.encode(), document), caller
        )
    ):
        raise ValueError("standing_vault_unauthorized")
    if document.get("readback") is True:
        if set(document) != {
            "readback",
            "job",
            "request",
            "boot",
            "request_hash",
            "envelope_hash",
        }:
            raise ValueError("standing_vault_invalid_readback")
        ok = database.rpc(
            "collection_vault_readback_v1",
            {
                "p_job": document["job"],
                "p_request": document["request"],
                "p_envelope_hash": document["envelope_hash"],
                "p_boot": document["boot"],
                "p_hash": document["request_hash"],
            },
        )
        if ok is not True:
            raise ValueError("standing_vault_readback_unavailable")
        return {"authorized": True}
    research_responses = document.get("research_responses") is True
    if "tool" in document or research_responses:
        from lab_arena.collection_research_capture import ResearchGrant

        grant = ResearchGrant.deployed()
        grant.active()
        approved = grant.document
        grant_binding = dict(p_registration=approved["registration_id"], p_batch=approved["batch_id"],
                             p_scenario=approved["scenario_id"], p_model=approved["model"])
        if not grant.independent and document["hotkey"] != approved["miner_hotkey"]:
            raise ValueError("research funding holder differs")
    if "tool" in document:
        from lab_arena.collection_research_capture import PASSIVE

        if set(document) != {"job", "lease", "request", "boot", "envelope_hash", "hotkey",
                             "request_hash", "tool", "parameters_hash"}:
            raise ValueError("standing_vault_invalid_research")
        if (document["tool"] not in PASSIVE
                or document["parameters_hash"] not in approved["deepline_requests"]):
            raise ValueError("research request outside approved grant")
        args = {"p_" + k: document[k] for k in ("job", "lease", "request", "boot", "envelope_hash", "hotkey")}
        result = database.rpc("collection_consume_research_request_v1", dict(args, **grant_binding,
            p_hash=document["request_hash"], p_route=None, p_minimum=1))
        if not result or result.get("authorized") is not True:
            raise ValueError("standing_vault_reservation_unavailable")
        return result
    if set(document) - ({"research_responses"} if research_responses else set()) != {
        "job",
        "lease",
        "request",
        "boot",
        "envelope_hash",
        "hotkey",
        "request_hash",
        "model",
        "route",
        "limits",
        "tokens",
        "wire_bytes",
    }:
        raise ValueError("standing_vault_invalid")
    model, route = document["model"], document["route"]
    if (
        model not in STANDING_ROUTES
        or not isinstance(route, str)
        or type(document["tokens"]) is not int
        or not 1 <= document["tokens"] <= (32768 if research_responses else 16384)
        or type(document["wire_bytes"]) is not int
        or not 0 < document["wire_bytes"] <= 1048576
    ):
        raise ValueError("standing_vault_invalid_policy")
    # The claim binds the exact route; restrict the catalog lookup to the approved production routes too.
    if route != STANDING_ROUTES[model].tag:
        from lab_arena.collection_broker import REFERENCE_MODEL, REFERENCE_ROUTE

        if model != REFERENCE_MODEL or route != REFERENCE_ROUTE:
            raise ValueError("standing_vault_invalid_route")
    price = route_prices(model, route, int(time.time() // 60)).copy()
    limits = document["limits"]
    if not isinstance(limits, dict) or set(limits) != {
        "prompt",
        "completion",
        "request",
    }:
        raise ValueError("standing_vault_missing_price")
    for k in limits:
        if (
            type(limits[k]) not in (int, float)
            or not Decimal(str(limits[k])).is_finite()
            or limits[k] < 0
        ):
            raise ValueError("standing_vault_invalid_price")
        # The upstream price ceilings in the frozen request also bound price increases.
        wire = Decimal(str(limits[k])) / (1 if k == "request" else 1_000_000)
        price[k] = str(wire)
    inputs = (
        broker.REQUEST_TOKEN_OVERHEAD
        + broker.TOKENS_PER_CHAR_BOUND * document["wire_bytes"]
    )
    minimum = max(
        1,
        broker._microusd_ceiling(
            broker.openrouter_text_cost_usd(price, inputs, document["tokens"])
        ),
    )
    if minimum > MAX_MICROUSD:
        raise ValueError("standing_vault_charge_exceeds_maximum")
    if research_responses and model != approved["model"]:
        raise ValueError("research model differs")
    result = database.rpc(
        "collection_consume_research_request_v1" if research_responses else "collection_consume_vault_call_v1",
        {
            **(grant_binding if research_responses else {}),
            "p_job": document["job"],
            "p_lease": document["lease"],
            "p_request": document["request"],
            "p_hash": document["request_hash"],
            "p_envelope_hash": document["envelope_hash"],
            "p_hotkey": document["hotkey"],
            "p_model": model,
            "p_route": route,
            "p_minimum": minimum,
            "p_boot": document["boot"],
        },
    )
    if not result or result.get("authorized") is not True:
        raise ValueError("standing_vault_reservation_unavailable")
    return result


store.FUNCTION_SIGNATURES.update(
    {
        "collection_vault_protocol_v1": (),
        "collection_consume_research_request_v1": (
            ("p_job","uuid"), ("p_lease","text"), ("p_request","text"), ("p_boot","uuid"),
            ("p_envelope_hash","text"), ("p_hotkey","text"), ("p_hash","text"),
            ("p_registration","uuid"), ("p_batch","text"), ("p_scenario","text"), ("p_model","text"), ("p_route","text"), ("p_minimum","bigint"),
        ),
        "collection_vault_billing_receipt_v1": (
            ("p_job", "uuid"),
            ("p_request", "text"),
        ),
        "collection_vault_readback_v1": (
            ("p_job", "uuid"),
            ("p_request", "text"),
            ("p_envelope_hash", "text"),
            ("p_boot", "uuid"),
            ("p_hash", "text"),
        ),
        "collection_consume_vault_call_v1": tuple(
            (f"p_{name}", kind)
            for name, kind in (
                ("job", "uuid"),
                ("lease", "text"),
                ("request", "text"),
                ("hash", "text"),
                ("envelope_hash", "text"),
                ("hotkey", "text"),
                ("model", "text"),
                ("route", "text"),
                ("minimum", "bigint"),
                ("boot", "uuid"),
            )
        ),
        "collection_record_vault_call_v1": tuple(
            (f"p_{name}", kind)
            for name, kind in (
                ("job", "uuid"),
                ("lease", "text"),
                ("request", "text"),
                ("hash", "text"),
                ("provider_id", "text"),
                ("cost", "bigint"),
                ("status", "integer"),
                ("receipt", "jsonb"),
            )
        ),
    }
)


class StandingRequest:
    """A single paid request and its optional, receipt-bound free generation lookup."""

    def __init__(self, vault, job, lease_hash, request):
        self.vault = vault
        self.scope = {"job": job, "lease": lease_hash, "request": request}
        self.receipt = None
        self.credit = None

    def call(self, document, timeout):
        if document["method"] == "GET":
            if self.receipt is None:
                raise VaultUnavailable(
                    "standing_readback_has_no_receipt", forwarded=False
                )
            scope = {
                "job": self.scope["job"],
                "request": self.scope["request"],
                "original_receipt": self.receipt,
            }
        else:
            scope = self.scope
        result = self.vault.standing_call(document, scope, timeout)
        if document["method"] == "POST":
            self.receipt = result["receipt"]
            self.credit = result.get("standing_credit")
        return result

    def record_credit(self, database):
        if (
            self.receipt is None
            or "standing_credit_sha256" not in self.receipt["document"]
        ):
            return
        try:
            database.rpc(
                "collection_observe_job_credit_v1",
                {
                    "p_job": self.scope["job"],
                    "p_token_hash": self.scope["lease"],
                    "p_proof": self.credit,
                },
            )
        except store.ArenaStoreError:
            logging.getLogger(__name__).warning(
                "standing provider credit observation unavailable"
            )
