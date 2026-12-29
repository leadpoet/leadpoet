"""Meter calls from the pinned collection worker using the job owner's credentials."""

from __future__ import annotations

import base64
import hashlib
import json
import re
import time
from functools import partial
from urllib.parse import urlencode
from decimal import Decimal

from lab_arena import broker, collection_logging, collection_openrouter_log, contracts, operations, provider_costs, store
from lab_arena.collection_judge import QUALIFICATION_JUDGES, JudgeUnavailable, model_family
from lab_arena.collection_intake import (
    DIRECT_LICENSE_HOSTED_STUDENTS,
    GENERATOR_ROUTES,
    HOSTED_STUDENT_ROUTES,
    IntakeError,
    CORRECTION_PAIRS,
    CORRECTION_TEACHERS,
    correction_pair,
    OPENROUTER_BUDGET_LIMITS,
    STANDING_ROUTES,
    standing_tag_approved,
    VERIFIED_PRICE_SCHEMA,
    VERIFIED_TASK_PRICE_SCHEMA,
)
from lab_arena.lead_orders.broker import deepline_cost_microusd

store.FUNCTION_SIGNATURES.update(
    {
        "collection_record_throttle_hold_v1": (
            ("p_job", "uuid"),
            ("p_lease", "text"),
            ("p_request", "text"),
            ("p_original_request", "text"),
            ("p_original_response", "text"),
            ("p_proof", "text"),
        ),
        "collection_job_usage_v1": (("p_job", "uuid"), ("p_lease", "text")),
        "collection_reserve_call_v1": (
            ("p_job", "uuid"),
            ("p_lease", "text"),
            ("p_request", "text"),
            ("p_provider", "text"),
            ("p_hash", "text"),
            ("p_amount", "bigint"),
        ),
        "collection_record_call_v1": (
            ("p_job", "uuid"),
            ("p_lease", "text"),
            ("p_request", "text"),
            ("p_hash", "text"),
            ("p_provider_id", "text"),
            ("p_cost", "bigint"),
            ("p_status", "integer"),
        ),
        "collection_record_call_usage_v1": (
            ("p_job", "uuid"),
            ("p_lease", "text"),
            ("p_request", "text"),
            ("p_completion_tokens", "integer"),
            ("p_reasoning_tokens", "integer"),
        ),
    }
)


VERSIONS = {
    **{model: route.revision for model, route in GENERATOR_ROUTES.items()},
    "anthropic/claude-fable-5.2": "anthropic/claude-fable-5.2-20261109",
    "openai/gpt-6.2-astra": "openai/gpt-6.2-astra-20261117",
}


# Each additional route requires a witnessed, independently frozen private reference batch.
REFERENCE_MODEL = "deepseek/deepseek-v4-pro-0813"
REFERENCE_ROUTE = "coreweave/fp8"


def approved_reference_route(model, tag, batch, mode):
    return (
        model == REFERENCE_MODEL
        and tag == REFERENCE_ROUTE
        and mode == "pilot"
        and isinstance(batch, str)
        and re.fullmatch(r"r[sq]-[0-9a-f]{64}", batch) is not None
    )


def batch_versions(routes):
    from lead_order_vault import icp_fit
    if routes == icp_fit.ROUTES:
        return dict(icp_fit.REVISIONS)
    from lab_arena import ranked_campaign
    if routes in ranked_campaign.EVALUATION_ROUTE_SETS:
        return {model: ranked_campaign.REVISIONS[model] for model in routes}
    if set(routes) == set(VERSIONS):
        return VERSIONS
    base = set(GENERATOR_ROUTES) | QUALIFICATION_JUDGES.keys()
    extra = set(routes) - base
    if base <= set(routes) and (extra <= set(HOSTED_STUDENT_ROUTES) or (len(extra) == 1 and extra <= CORRECTION_TEACHERS.keys())):
        if any(routes[m] != j.route for m, j in QUALIFICATION_JUDGES.items()):
            raise ValueError("unverified qualification judge route")
        if any(routes[m] != STANDING_ROUTES[m].tag for m in extra):
            if extra & CORRECTION_TEACHERS.keys():
                raise ValueError("unverified correction teacher route")
            raise ValueError("unverified hosted student route")
        return {
            **{m: v.revision for m, v in GENERATOR_ROUTES.items()},
            **{m: j.revision for m, j in QUALIFICATION_JUDGES.items()},
            **{m: STANDING_ROUTES[m].revision for m in extra},
        }
    raise ValueError("incomplete collection route set")


class CollectionCallError(RuntimeError):
    pass


class RawCaptureError(CollectionCallError):
    """The receipt was recorded, but the private provider reply could not be verified."""


class OpenRouterBudgetRefusal(CollectionCallError):
    """OpenRouter identified a budget limit in its structured 403 response."""

    def __init__(self, request_id, response_hash, limit_source):
        super().__init__("provider reply unavailable or unverified")
        self.funding_refusal = {
            "request_id": request_id, "response_hash": response_hash, "limit_source": limit_source,
        }


class BudgetRefusalCaptureError(OpenRouterBudgetRefusal, RawCaptureError):
    """Capture failed, but the funding stop must still reach pool settlement."""


class OpenRouterPolicyRefusal(CollectionCallError):
    """OpenRouter identified moderation or a guardrail in its structured 403 response."""


def _forbidden_response_type(body):
    error = body.get("error")
    if not isinstance(error, dict) or error.get("code") != 403:
        return CollectionCallError
    metadata = error.get("metadata")
    if not isinstance(metadata, dict):
        return CollectionCallError
    if metadata.get("limit_source") in OPENROUTER_BUDGET_LIMITS:
        return OpenRouterBudgetRefusal
    if ((isinstance(metadata.get("reasons"), list) and isinstance(metadata.get("flagged_input"), str))
            or isinstance(metadata.get("patterns"), list) and metadata["patterns"]):
        return OpenRouterPolicyRefusal
    return CollectionCallError


class CollectionRouteBackoff(CollectionCallError):
    """A shared provider hold outlasted the existing call window before dispatch."""


class ReservationExceedsBudget(CollectionCallError):
    """The ledger refused the maximum charge before any provider dispatch.

    collection_reserve_call_v1 returns one status, budget_exhausted, both when the job's own budget cannot cover the
    charge and when the funding key's room or daily cap cannot. amount is the refused charge, so a caller can tell
    the two apart from the job's usage."""

    def __init__(self, status, amount=None):
        super().__init__(status)
        self.amount = amount


def _response_document(raw, openrouter_post):
    try:
        body = provider_costs.parse_openrouter_bill(raw, parse_float=float) if openrouter_post else json.loads(raw)
    except (ValueError, UnicodeError, RecursionError):
        return {}
    return body if isinstance(body, dict) else {}


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def provider_price_limits(price):
    """OpenRouter quotes token prices per million and request fees per call."""
    return {
        k: float(Decimal(price[k]) * (1 if k == "request" else 1_000_000))
        for k in ("prompt", "completion", "request")
    }


def _verified_opus_endpoint(body, selected, model, *, allow_missing_tag=False):
    """Require the served endpoint. The requested route is not proof of service."""
    # The caller checks revision and unique selection. Per-attempt details are
    # optional. Missing tags require the separately verified prospective path.
    route = "google-vertex/global"
    metadata = body["openrouter_metadata"]
    if (body.get("provider") != "Google" or selected.get("provider") != "Google"
            or (selected.get("tag") != route and not (allow_missing_tag and "tag" not in selected))
            or type(metadata.get("attempt")) is not int or metadata["attempt"] != 1
            or any(not isinstance(r, dict) or type(r.get("selected")) is not bool
                   for r in metadata["endpoints"]["available"])):
        return False
    if "attempts" not in metadata:
        return True
    attempts = metadata["attempts"]
    if not isinstance(attempts, list) or len(attempts) != 1 or not isinstance(attempts[0], dict):
        return False
    attempt = attempts[0]
    return (attempt.get("provider") == "Google" and attempt.get("status") == 200
            and attempt.get("model") in (model, selected["model"])
            and ("tag" not in attempt or attempt["tag"] == route))


def prospective_opus_location(wire, raw, signed, identity, job, request_id, cost, reserve, generation):
    """Verify a fresh signed exchange against its pinned identity and registered job.

    Returns served_tag_verified or served_location_unverified. The caller must
    supply a verified vault identity and independently reconcile the native bill
    before grading. The signed response binds its usage field, not the ledger.
    No signed data is modified and this function cannot authorize a dispatch.
    """
    from lab_arena import collection_sales_studies as studies, collection_sales_workflows as sales
    from lab_arena import ranked_campaign as ranked
    from lead_order_vault import trust, vault
    from lead_order_vault.envelope import RECEIPT_SCHEMA

    try:
        if not studies.prospective_opus_request(job, request_id):
            return None
        doc = trust.verify_signed(identity, signed)
        request = sales._parse(wire)
        vault.check_evaluation_body(request, len(wire))
        model = job["model"]
        if (ranked.wire_bytes(request) != wire or request["model"] != model
                or request["provider"] != sales.policy(model)
                or request["provider"].get("only") != ["google-vertex/global"]
                or request["provider"].get("zdr") is not False
                or request.get("reasoning") != sales.OPUS_MEDIUM or request["max_tokens"] != 8192
                or set(request) != ({"model", "provider", "reasoning", "usage", "max_tokens", "messages"}
                    | (set() if studies.OPUS_RETENTION_BATCHES.get(job["batch_id"]) == sales.CONFIRM
                       else {"response_format"}))
                or doc["schema"] != RECEIPT_SCHEMA or not identity["boot_id"]
                or doc["boot_id"] != identity["boot_id"] or doc["provider"] != "openrouter"
                or doc["method"] != "POST" or doc["host"] != "openrouter.ai"
                or doc["path"] != "/api/v1/chat/completions"
                or doc["target_sha256"] != digest(b"/api/v1/chat/completions")
                or doc["outcome"] != "response" or type(doc["response_status"]) is not int
                or doc["response_status"] != 200
                or doc["standing_job"] != job["job_id"] or doc["miner_hotkey"] != job["miner_hotkey"]
                or doc["standing_request"] != request_id or doc["request_sha256"] != digest(wire)
                or doc["response_sha256"] != digest(raw)):
            return None
        reply = provider_costs.parse_openrouter_bill(raw)
        bill = provider_costs.openrouter_cost(reply)
        if (not isinstance(generation, str) or not generation or reply.get("id") != generation
                or doc.get("generation_id") != generation or bill is None
                or type(cost) is not int or type(reserve) is not int
                or not 0 < cost == bill.microusd <= reserve):
            return None
        # A cut has no signed visible transcript. Retain the failed response and
        # its charge through the normal capture path without continuing it.
        binding = vault._evaluation_response_binding(request["messages"], raw)
        if not binding or any(doc.get(k) != v for k, v in binding.items()):
            return None
        (pick,) = reply["choices"]
        message = pick["message"]
        if (reply.get("error") or pick.get("error") or pick.get("finish_reason") != "stop"
                or pick.get("native_finish_reason") in ("length", "max_tokens", "content_filter")
                or any(message.get(k) for k in ("refusal", "tool_calls", "function_call"))):
            return None
        meta = reply["openrouter_metadata"]
        available = meta["endpoints"]["available"]
        if not isinstance(available, list):
            return None
        selected = [r for r in available if isinstance(r, dict) and r.get("selected") is True]
        if (reply.get("model") not in (model, ranked.REVISIONS[model]) or len(selected) != 1
                or selected[0].get("model") != ranked.REVISIONS[model]
                or not _verified_opus_endpoint(reply, selected[0], model, allow_missing_tag=True)):
            return None

        route = "google-vertex/global"
        rows = [reply, meta, meta["endpoints"], selected[0]]
        if "attempts" in meta:
            attempt = meta["attempts"][0]
            if (type(attempt.get("status")) is not int or attempt["status"] != 200
                    or ("selected" in attempt and attempt["selected"] is not True)):
                return None
            rows.append(attempt)
        for row in rows:
            if (("model" in row and row["model"] not in (model, ranked.REVISIONS[model]))
                    or any(type(row[k]) is not int or row[k] != 1
                           for k in ("attempt", "attempt_number") if k in row)
                    or any(type(row[k]) is not int or row[k] != 0
                           for k in ("fallback_count",) if k in row)
                    or any(row[k] != route for k in ("tag", "route", "provider_route", "endpoint_tag",
                                               "requested_route") if k in row)
                    or any(row[k] != "Google" for k in ("provider", "provider_name",
                                                        "requested_provider") if k in row)
                    or any(row[k] != model for k in ("requested", "requested_model") if k in row)
                    or any(row[k] is not False for k in ("fallback", "used_fallback", "fallback_used",
                                                         "is_fallback", "allow_fallbacks", "is_byok") if k in row)
                    or ("strategy" in row and row["strategy"] != "direct")
                    or any(row[k] != "global" for k in ("selected_region", "selected_location") if k in row)):
                return None
        # Root metadata.region identifies the router edge. Only a selected
        # endpoint or attempt can make an explicit serving-location claim.
        for row in [selected[0], *([meta["attempts"][0]] if "attempts" in meta else [])]:
            if any(row[k] != "global" for k in ("region", "location", "provider_region",
                                                "serving_region", "served_region",
                                                "serving_location", "served_location") if k in row):
                return None
        # Validate the observed summary format if supplied. Unknown formats
        # cannot establish consistent evidence and fail closed.
        if "summary" in meta and meta["summary"] != f"available={len(available)}, selected=Google":
            return None
        if "total" in meta["endpoints"]:
            total = meta["endpoints"]["total"]
            if type(total) is not int or total < len(available):
                return None
        return "served_tag_verified" if "tag" in selected[0] else "served_location_unverified"
    except (trust.TrustError, ValueError, TypeError, KeyError, UnicodeError, RecursionError, OverflowError):
        return None


def _direct_license_route(model, tag):
    return (
        (model in DIRECT_LICENSE_HOSTED_STUDENTS or model in CORRECTION_TEACHERS)
        and tag == STANDING_ROUTES[model].tag
    )


def model_only_rejection(request, response, *, batch=None, mode=None):
    """Recognise the provider's pre-generation policy, independently of delayed billing.

    https://openrouter.ai/docs/api/reference/errors-and-debugging
    https://openrouter.ai/pricing (failed model attempts and auxiliary charges)
    """
    if (
        response.status != 429
        or response.internal_provenance is not None
        or not isinstance(request, dict)
        or set(request)
        - {"model", "messages", "tools", "max_tokens", "reasoning", "usage", "provider"}
    ):
        return None
    model = request.get("model")
    is_pool = mode == "live" and isinstance(batch, str) and re.fullmatch(r"pool-[0-9a-f]{64}", batch) is not None
    route_table = STANDING_ROUTES if is_pool else GENERATOR_ROUTES
    route = route_table.get(model) if isinstance(model, str) else None
    if route is None:
        return None
    policy = request.get("provider")
    # A standing pack may pin a rerouted model's original route or its successor.
    only = policy.get("only") if isinstance(policy, dict) else None
    pinned_tag = (only[0] if is_pool and isinstance(only, list) and len(only) == 1
                  and isinstance(only[0], str) and standing_tag_approved(model, only[0]) else route.tag)
    direct_license = (
        is_pool
        and _direct_license_route(model, route.tag)
        and isinstance(policy, dict)
        and policy.get("only") == [route.tag]
    )
    if (
        not isinstance(policy, dict)
        or set(policy)
        - {
            "only",
            "zdr",
            "enforce_distillable_text",
            "require_parameters",
            "allow_fallbacks",
            "data_collection",
            "max_price",
        }
        or (
            policy.get("only") != [pinned_tag]
            and not (
                policy.get("only") == [REFERENCE_ROUTE]
                and approved_reference_route(model, REFERENCE_ROUTE, batch, mode)
            )
        )
        or policy.get("allow_fallbacks") is not False
        or ("require_parameters" in policy and (
            not is_pool or not any(model in pair for pair in CORRECTION_PAIRS)
            or policy["require_parameters"] is not True
        ))
        or policy.get("zdr") is not True
        or (
            policy.get("enforce_distillable_text") is not True
            if not direct_license
            else policy.get("enforce_distillable_text", True) is not True
        )
        or policy.get("data_collection") != "deny"
    ):
        return None
    price = policy.get("max_price")
    if (
        not isinstance(price, dict)
        or set(price) != {"prompt", "completion", "request"}
        or type(price.get("request")) not in (int, float)
        or price["request"] != 0
    ):
        return None
    messages, tools = request.get("messages"), request.get("tools")
    if (
        not isinstance(messages, list)
        or not messages
        or not isinstance(tools, list)
        or not all(
            isinstance(t, dict)
            and set(t) == {"type", "function"}
            and t["type"] == "function"
            for t in tools
        )
        or not all(
            isinstance(m, dict)
            and m.get("role") in ("system", "user", "assistant", "tool")
            and isinstance(m.get("content"), str)
            and not set(m) - {"role", "content", "tool_calls", "tool_call_id"}
            for m in messages
        )
    ):
        return None
    try:
        doc = json.loads(response.body)
    except (UnicodeError, ValueError):
        return None
    if not isinstance(doc, dict) or set(doc) - {
        "error",
        "id",
        "openrouter_metadata",
        "user_id",
    }:
        return None
    error = doc.get("error")
    if (
        not isinstance(error, dict)
        or type(error.get("code")) is not int
        or error["code"] != 429
        or not isinstance(error.get("message"), str)
        or not error["message"].strip()
    ):
        return None
    metadata = error.get("metadata", {})
    if not isinstance(metadata, dict) or metadata.get(
        "error_type", "rate_limit_exceeded"
    ) not in ("rate_limit_exceeded", "provider_overloaded"):
        return None
    return {
        "schema": "collection.openrouter-model-only-refusal.v1",
        "policy": "openrouter.failed-model-tokens",
        "http_status": 429,
        "error_code": 429,
        "no_delivered_output": True,
        "request_fee_ceiling": 0,
        "model": model,
        "allowed_route": policy["only"][0],
        "policy_sources": {
            "https://openrouter.ai/pricing": "sha256:4f3d58a68dea4d8668d3aaf472d71e955462e56aa822dfffb7e71c9ebd72510f",
            "https://openrouter.ai/docs/api/reference/errors-and-debugging": "sha256:7dc5b229ece76de22d8842e2009743cffd999cbcd00c3a738797c71e104537d0",
        },
        "response_sha256": digest(response.body),
        "request_sha256": digest(contracts.canonical_json(request).encode()),
    }


class CollectionBroker:
    def __init__(
        self,
        intake,
        database,
        transport,
        job,
        pricing,
        *,
        routes,
        objects,
        catalog=None,
        judge_key=None,
    ):
        self.intake = intake
        self.database = database
        self.transport = transport
        self.job = job
        self.objects = objects
        self.pricing = pricing
        self.routes = routes
        self.versions = batch_versions(routes)
        self.catalog = catalog
        self.judge_key = judge_key
        self.pricing_pilot = None
        self.panel_qualification = None
        self.record_generation = None
        self.record_exchange = None
        # Off by default. Company evidence lookups keep every raw Deepline reply privately.
        self.raw_response_sink = None

    def _approved_generator_route(self, model, route):
        batch, mode = self.job.get("batch_id"), self.job.get("mode")
        if mode == "live" and re.fullmatch(r"pool-[0-9a-f]{64}", str(batch)):
            if model not in STANDING_ROUTES:
                return False
            return standing_tag_approved(model, route) or (model, route) == (REFERENCE_MODEL, REFERENCE_ROUTE)
        if model not in GENERATOR_ROUTES:
            return False
        if mode == "live" and re.fullmatch(r"dv-[0-9a-f]{64}", str(batch)):
            approved = (self.database.rpc("collection_offer_schedule_v1", {"p_offer": batch}) or {}).get("pilot_evidence", {})
            return (
                approved.get("schema") in (VERIFIED_PRICE_SCHEMA, VERIFIED_TASK_PRICE_SCHEMA)
                and approved.get("live_batch_id") == batch
                and approved.get("routes", {}).get(model) == route
                and (route == GENERATOR_ROUTES[model].tag or (model, route) == (REFERENCE_MODEL, REFERENCE_ROUTE))
            )
        witnessed_live = mode == "live" and re.fullmatch(r"lq-[0-9a-f]{64}", str(batch))
        if model != REFERENCE_MODEL or not witnessed_live:
            return route == GENERATOR_ROUTES[model].tag or approved_reference_route(model, route, batch, mode)
        if (route != REFERENCE_ROUTE or not self.panel_qualification
                or not re.fullmatch(r"rq-[0-9a-f]{64}", str(self.pricing_pilot))):
            return False
        from lab_arena.collection_route_witness import WITNESS
        approved = (self.database.rpc("collection_reward_schedule_v1", {}) or {}).get("pilot_evidence", {})
        return (approved.get("batch_id") == self.pricing_pilot
                and approved.get("panel_qualification_sha256") == self.panel_qualification
                and approved.get("route_witness_sha256") == WITNESS)

    def _rpc(self, name, request_id, **params):
        return self.database.rpc(
            name,
            {
                "p_job": self.job["job_id"],
                "p_lease": store.hash_lease_token(self.job["lease_token"]),
                "p_request": request_id,
                **params,
            },
        )

    def usage(self):
        return self.database.rpc(
            "collection_job_usage_v1",
            {
                "p_job": self.job["job_id"],
                "p_lease": store.hash_lease_token(self.job["lease_token"]),
            },
        )

    def _credential(self, provider):
        if provider == "judge":
            return self.judge_key
        return self.intake.credential(self.job["job_id"], self.job["lease_token"], provider)

    def _deepline_readback(self, receipt_id, entry, secret, transport):
        if not receipt_id or not entry or secret in receipt_id:
            return None
        _, cost = broker._deepline_exact_readback(
            transport=transport, secret=secret, request_id=receipt_id, execution_key=None,
            operation=entry["tool_id"], provider=entry["provider"], operation_aliases=entry["operation_aliases"],
            reconciliation_deadline=time.monotonic() + broker.DEEPLINE_DELAYED_RECONCILIATION_TIMEOUT_SECONDS,
            poll=False,
        )
        return None if cost is None else cost.microusd

    def _record_call(self, request_id, scoped, **fields):
        def record():
            if scoped is None:
                return self._rpc("collection_record_call_v1", request_id, **fields)
            result = self._rpc(
                "collection_record_vault_call_v1",
                request_id,
                p_receipt=scoped.receipt,
                **fields,
            )
            scoped.record_credit(self.database)
            return result

        try:
            return record()
        except store.ArenaStoreUnavailable as exc:
            # The receipt functions are idempotent. Retry one receipt write only
            # when PostgreSQL proved the failed transaction rolled back. Never
            # repeat the paid provider request or an ambiguous database write.
            if not exc.transaction_rolled_back:
                raise
            return record()

    def _record_usage(self, request_id, body):
        """Record the reply's reported completion and reasoning tokens for the capture summary.

        A reply without usage records nothing, so its reasoning stays unknown. The record is
        bookkeeping only: if it fails, including before script 801 is applied, the paid call
        and its receipt stand and that call's reasoning stays unknown.
        """
        usage = body.get("usage") if isinstance(body.get("usage"), dict) else {}
        # Chat completions report completion_tokens; the Responses API reports output_tokens.
        prefix = "completion" if "completion_tokens" in usage or "completion_tokens_details" in usage else "output"
        details = usage.get(prefix + "_tokens_details")
        reasoning = details.get("reasoning_tokens") if isinstance(details, dict) else None
        completion = usage.get(prefix + "_tokens")
        reasoning = reasoning if type(reasoning) is int and 0 <= reasoning < 2**31 else None
        completion = completion if type(completion) is int and 0 <= completion < 2**31 else None
        if reasoning is None and completion is None:
            return
        try:
            self._rpc(
                "collection_record_call_usage_v1",
                request_id,
                p_completion_tokens=completion,
                p_reasoning_tokens=reasoning,
            )
        except Exception:  # noqa: BLE001 - see docstring: never fail a settled call over bookkeeping.
            pass

    def _reserve_for_call(self, request_id, provider, amount, body_hash, timeout):
        # A route hold precedes the INSERT. Only this explicit refusal proves
        # that neither a reservation nor a provider request exists.
        until = time.monotonic() + timeout
        arguments = dict(p_provider=provider, p_amount=amount, p_hash=body_hash)
        rpc = "collection_reserve_call_v1"
        result = self._rpc(rpc, request_id, **arguments)
        if result["status"] != "route_backoff" or provider != "openrouter":
            return result, timeout
        later_standing_turn = (
            re.fullmatch(r"(?:generate-(?:[2-9]|[1-9][0-9]+)|eval-[1-9][0-9]*)", request_id) is not None
            and self.job.get("mode") == "live"
            and re.fullmatch(r"pool-[0-9a-f]{64}", str(self.job.get("batch_id"))) is not None
        )
        remaining = timeout
        while result["status"] == "route_backoff":
            wait = result.get("retry_after_seconds")
            available = until - time.monotonic()
            if type(wait) is not int or not 0 < wait < available:
                break
            time.sleep(wait)
            remaining = until - time.monotonic()
            if remaining < 1:
                break
            # A sibling may extend the hold while this original turn sleeps.
            # A hold has no reservation. An ambiguous or admitted result exits here.
            result = self._rpc(rpc, request_id, **arguments)
            if not later_standing_turn:
                break
        return result, remaining

    def _audit_for(self, provider, model, scoped, watch, secret):
        policy = getattr(self.intake, "synthetic_audit", None)
        if (policy is not None and provider == "openrouter" and scoped is not None
                and watch is not None and model == self.job.get("model")):
            return policy.bind(self.job, secret, (self.routes.get(model), self.versions.get(model),
                                                   self.pricing.get("endpoint_providers", {}).get(model)))
        return None

    @staticmethod
    def _queue_logging_read(watch, request_id, generation_id, transport, secret, scoped,
                            *, audit=None, eligible=False):
        # Queue only after the ledger has recorded this exact call. No generation
        # identity means no attributable finding, even if the charge is known.
        if watch is not None:
            read = partial(collection_logging.stored_content, transport, secret, generation_id,
                           sealed=scoped is not None)
            if audit is None:
                watch.add(request_id, generation_id, read)
            else:
                watch.add(request_id, generation_id, read, audit=audit, eligible=eligible)

    def _ledger_request_id(self, request_id):
        return request_id

    def _save_call_evidence(
        self, request_id, provider, content, reply, generation, secret, started_ms, ended_ms, outcome, cost,
        *, vault_receipt=None,
    ):
        """Private evidence only. Never publish a verdict or a replay input."""
        from lab_arena.collection_journal import WorkflowJournal

        def contains_key(raw):
            if broker._response_contains_credential(broker.ProviderResponse(0, {}, raw), secret):
                return True
            # An interrupted JSON string may never reach a closing quote. Inspect
            # escaped ASCII even when a parser cannot walk the complete document.
            if b"\\u" in raw:
                unescaped = re.sub(rb"\\u00([0-9a-fA-F]{2})", lambda m: bytes([int(m[1], 16)]), raw)
                return broker._response_contains_credential(broker.ProviderResponse(0, {}, unescaped), secret)
            return False

        interrupted = isinstance(reply, broker.ProviderTransportError)
        body = reply.observed_body if interrupted else reply.body
        status = reply.observed_status if interrupted else reply.status
        receipt = vault_receipt if vault_receipt is not None else getattr(reply, "vault_receipt", None)
        if body is None:
            state = "unavailable"
        elif interrupted and len(body) > broker._UPSTREAM_RESPONSE_CAPTURE_MAX_BYTES:
            state = "over_limit"  # Transport sentinel, never an original body.
        elif not interrupted and (reply.internal_provenance is not None or (
                receipt is not None and receipt["document"]["outcome"] != "response")):
            state = "synthetic"  # Includes a vault refusal in place of a key echo.
        elif contains_key(body):
            state = "credential_withheld"
        else:
            state = "partial" if interrupted else "received"
        complete = state == "received" and (
            outcome == "research_response"
            or (outcome == "judge_response" and type(cost) is int and cost >= 0)
        )
        run = self.job["job_id"]
        request = self._ledger_request_id(request_id)
        journal = WorkflowJournal(self.objects, self.job["batch_id"], run)
        journal.save_provider_call({
            "outcome": "unverified_response" if outcome in ("judge_response", "research_response") and not complete else outcome,
            "vault_receipt": receipt,
            "run_id": run, "request_id": request, "provider": provider,
            "started_ms": started_ms, "ended_ms": ended_ms,
            "request_sha256": digest(content), "response_sha256": digest(body or b""),
            "provider_generation_id": generation, "observed_status": status,
            "complete": complete, "body_state": state,
            # HTTP completeness never attests to model identity, price or eligibility.
            **({"verified": False} if outcome == "research_response" else {}),
            **({"cost_microusd": cost} if complete else {}),
            "request_b64": None if contains_key(content) else base64.b64encode(content).decode(),
            "body_b64": base64.b64encode(body).decode() if state in ("partial", "received") else None,
        })
        if outcome == "judge_response" and not complete:
            raise RawCaptureError("judge response withheld")

    def _capture_raw(self, provider, request_id, status, body):
        """Hand a raw Deepline reply to the optional private sink. True means the capture failed."""
        if self.raw_response_sink is None or provider != "deepline":
            return False
        try:
            self.raw_response_sink(request_id, status, bytes(body))
        except Exception:
            return True
        return False

    def _call(
        self, request_id, provider, url, content, reserve, *, model=None, timeout=120, deepline_entry=None, with_cost=False
    ):
        from lab_arena import collection_sales_studies as studies

        batch = self.job.get("batch_id")
        original_opus = isinstance(batch, str) and batch in studies.OPUS_RETENTION_BATCHES
        if original_opus:
            name = studies.OPUS_RETENTION_BATCHES[batch]
            if (not studies.approved_opus_batch(batch, model)
                    or model != self.job.get("model") or self.routes.get(model) != "google-vertex/global"
                    or provider != "openrouter" or url != "https://openrouter.ai/api/v1/chat/completions"
                    or request_id not in {f"eval-{i}" for i in range(len(studies.opus_caps(name)))}):
                raise CollectionCallError("unregistered original-panel call")
        pair = correction_pair(self.routes) if provider == "openrouter" else None
        if pair:
            if model not in pair or self.job["model"] != model:
                raise CollectionCallError("unregistered correction teacher")
            secret, registration = self.intake.training_credential(self.job["job_id"], self.job["lease_token"])
            if not isinstance(secret, str) or not secret.startswith("lov1."):
                raise CollectionCallError("training requires an attested miner key")
        else:
            secret = self._credential(provider)
        if request_id.startswith("icp-") and (not secret or not secret.startswith("lov1.")):
            raise CollectionCallError("synthetic ICP measurement requires an attested miner key")
        if request_id.startswith("eval-") and (provider != "openrouter" or not secret or not secret.startswith("lov1.")):
            raise CollectionCallError("evaluation requires an attested miner key")
        if not secret or secret.encode() in content:
            raise CollectionCallError("invalid provider credential binding")
        transport = self.transport
        scoped = None
        if provider in ("openrouter", "deepline") and secret.startswith("lov1."):
            from lab_arena import collection_vault

            scoped = collection_vault.StandingRequest(
                collection_vault.client(),
                self.job["job_id"],
                store.hash_lease_token(self.job["lease_token"]),
                request_id,
                gate=getattr(self.intake, "vault_gate", None),
            )
            if pair:
                reserve = scoped.prepare_training(self.job, registration, secret, content, reserve, timeout)
            transport = collection_vault.VaultTransport(scoped)
        # Before paying for another call, read whether the miner's workspace
        # stored an earlier one. A stored prompt ends the run here.
        watch = self.intake.logging_watch(self.job) if hasattr(self.intake, "logging_watch") else None
        if watch is not None:
            watch.sweep()
        amount = max(1, reserve)
        admitted, timeout = self._reserve_for_call(
            request_id, provider, amount, digest(content), timeout
        )
        if admitted["status"] != "reserved":
            if provider == "judge" and admitted["status"] in (
                "budget_exhausted",
                "already_reserved",
            ):
                raise JudgeUnavailable(model, request_id, admitted["status"])
            if admitted["status"] == "budget_exhausted":
                raise ReservationExceedsBudget(admitted["status"], amount)
            if admitted["status"] == "route_backoff":
                raise CollectionRouteBackoff(admitted["status"])
            raise CollectionCallError(admitted["status"])
        if provider == "openrouter" and "logging_enforced" in admitted:
            if admitted["logging_enforced"] is False:
                watch = None
            elif admitted["logging_enforced"] is True and watch is None and hasattr(self.intake, "logging_watch"):
                # A route wait or an in-progress reservation can span the cutoff.
                watch = self.intake.logging_watch(self.job, reservation_active=True)
        audit = self._audit_for(provider, model, scoped, watch, secret)
        openrouter_post = provider in {"openrouter", "judge"}
        # RemoteResearch assigns these IDs before dispatch. Both providers need
        # an original even if the subsequent price lookup or receipt write fails.
        research = provider in ("openrouter", "deepline") and request_id.startswith("generate-research-")
        started_ms = time.time_ns() // 1_000_000 if openrouter_post or research else None

        def record_post(ended_ms, status, outcome, **fields):
            collection_openrouter_log.record(
                model=model or "unknown", route=getattr(self, "routes", {}).get(model) or "unknown",
                payer="judge" if provider == "judge" else "miner",
                started_ms=started_ms if scoped is None else scoped.post_started_ms,
                ended_ms=ended_ms, status=status, outcome=outcome, **fields,
            )

        def capture_failed(reply, generation, outcome, ended_ms, cost=None):
            try:
                self._save_call_evidence(
                    request_id, provider, content, reply, generation, secret,
                    started_ms if scoped is None else scoped.post_started_ms, ended_ms, outcome, cost,
                    vault_receipt=getattr(scoped, "receipt", None),
                )
            except Exception:
                # A storage outage must still allow the original receipt and privacy checks.
                return True
            return False

        try:
            response = transport.send(
                method="POST",
                url=url,
                headers={
                    "authorization": "Bearer " + secret,
                    "content-type": "application/json",
                    **({"X-OpenRouter-Metadata": "enabled"} if model else {}),
                },
                body=content,
                timeout_seconds=timeout,
            )
        except broker.ProviderTransportError as exc:
            # Keep the header ID for exact billing, never infer it from a partial body.
            receipt_id = exc.deepline_job_id if provider == "deepline" else exc.openrouter_generation_id
            provider_id = receipt_id if receipt_id and secret not in receipt_id else None
            if openrouter_post or research:
                ended_ms = time.time_ns() // 1_000_000
                outcome = "not_forwarded" if getattr(exc, "forwarded", None) is False else "transport_error"
                raw_capture_failed = capture_failed(exc, provider_id, outcome, ended_ms)
                if openrouter_post:
                    record_post(ended_ms, exc.observed_status, outcome)
            else:
                raw_capture_failed = self._capture_raw(
                    provider, request_id, exc.observed_status or 0, exc.observed_body or b""
                )
            cost = self._deepline_readback(receipt_id, deepline_entry, secret, transport) if provider == "deepline" else None
            self._record_call(
                request_id,
                scoped,
                p_cost=cost,
                p_status=0,
                p_provider_id=provider_id,
                p_hash=digest(exc.observed_body or b""),
            )
            if provider == "openrouter":
                trusted = exc.observed_status == 200 and secret.encode() not in (exc.observed_body or b"")
                generation = provider_id if trusted else None
                self._queue_logging_read(watch, request_id, generation, transport, secret, scoped, audit=audit)
            if raw_capture_failed:
                raise RawCaptureError("interrupted provider response capture failed after receipt") from None
            if provider == "judge":
                raise JudgeUnavailable(model, request_id, "transport_error") from None
            raise CollectionCallError(
                "provider transport failed; reservation retained" if cost is None else "provider transport failed after billing"
            ) from None
        # Keep the private Deepline reply even if the receipt write fails.
        # A storage outage must still allow the original charge to be recorded.
        raw_capture_failed = self._capture_raw(provider, request_id, response.status, response.body)
        ended_ms = time.time_ns() // 1_000_000 if openrouter_post or research else None
        upstream_id = cost = None
        parsed = False
        try:
            body = _response_document(response.body, openrouter_post)
            if openrouter_post:
                _, upstream_id = broker._openrouter_generation_identity(body, dict(response.headers))
                if upstream_id and secret in upstream_id:
                    upstream_id = None
                bill = provider_costs.openrouter_cost(body)
                cost = None if bill is None else bill.microusd
            else:
                upstream_id = broker.deepline_response_receipt_id(body, response.headers)
                cost = deepline_cost_microusd(response.body, response_status=response.status)
            parsed = True
        finally:
            # Even a bill that fails to parse has an original. Preserve it before
            # diagnostics, identity checks, network readback or receipt I/O.
            if research or (openrouter_post and (response.status != 200 or not parsed)):
                generation = upstream_id if upstream_id and secret not in upstream_id else None
                outcome = "research_response" if research else "unverified_response"
                if response.status != 200:
                    outcome = "http_error"
                raw_capture_failed = capture_failed(response, generation, outcome, ended_ms, cost) or raw_capture_failed
        contains_credential = broker._response_contains_credential(response, secret)
        awaiting_cost = False
        if openrouter_post:
            outcome = "withheld" if contains_credential or response.internal_provenance is not None else "response"
            record_post(ended_ms, response.status, outcome, body=body, headers=response.headers)
            if cost is None and upstream_id is not None:
                if not research and response.status == 200:
                    # A readback can be interrupted. Research and HTTP errors
                    # already have a private original before this point.
                    awaiting_cost = True
                    # Preserve the existing private outcome names for each reader.
                    pending = "awaiting_cost" if provider == "judge" else "unverified_response"
                    raw_capture_failed = capture_failed(response, upstream_id, pending, ended_ms)
                # Read back the exact original generation through the same account. No second paid POST.
                try:
                    lookup = transport.send(
                        method="GET",
                        url="https://openrouter.ai/api/v1/generation?" + urlencode({"id": upstream_id}),
                        headers={"authorization": "Bearer " + secret},
                        body=b"",
                        timeout_seconds=8,
                    )
                    known = (
                        provider_costs.openrouter_generation_bill(
                            lookup.body, generation_id=upstream_id
                        )
                        if lookup.status == 200
                        else None
                    )
                    if known:
                        cost = known.microusd
                except (broker.ProviderTransportError, UnicodeError, ValueError, RecursionError):
                    pass  # NULL receipt below retains the full hold.

        elif cost is None:
            cost = self._deepline_readback(upstream_id, deepline_entry, secret, transport)
        if (
            not isinstance(upstream_id, str)
            or len(upstream_id) > 256
            or secret in upstream_id
        ):
            upstream_id = None
        identity_mismatch = False
        if response.status == 200 and not contains_credential and model:
            metadata = body.get("openrouter_metadata")
            endpoints = metadata.get("endpoints") if isinstance(metadata, dict) else None
            available = endpoints.get("available") if isinstance(endpoints, dict) else None
            selected = [
                row for row in (available if isinstance(available, list) else ())
                if isinstance(row, dict) and row.get("selected") is True
            ]
            response_models = (model, self.versions[model]) if request_id.startswith("eval-") else (model,)
            identity_mismatch = (
                body.get("model") not in response_models
                or len(selected) != 1
                or selected[0].get("model") != self.versions[model]
                or not selected[0].get("provider")
                or selected[0]["provider"] != self.pricing["endpoint_providers"][model]
                or body.get("provider") not in (None, selected[0]["provider"])
            )
            if (request_id.startswith("eval-") or pair) and not identity_mismatch:
                if original_opus:
                    if studies.prospective_opus_batch(batch, model):
                        # Both tagged and untagged responses must pass the same
                        # authenticated check. Never amend the signed response.
                        location = None
                        if (response.internal_provenance is None and scoped is not None
                                and scoped.receipt is not None):
                            location = prospective_opus_location(
                                content, response.body, scoped.receipt, getattr(scoped.vault, "_identity", {}),
                                self.job, request_id, cost, reserve, upstream_id)
                        identity_mismatch = location not in ("served_tag_verified", "served_location_unverified")
                    else:
                        identity_mismatch = (response.internal_provenance is not None
                                             or not _verified_opus_endpoint(body, selected[0], model))
                else:
                    identity_mismatch = selected[0].get("tag", self.routes[model]) != self.routes[model]
            if url == "https://openrouter.ai/api/alpha/decisions" and scoped is not None:
                from lead_order_vault import icp_fit
                # Decisions returns a dated model plus provider in the signed original.
                # The vault accepted only the exact no-fallback, single-endpoint request.
                identity_mismatch = (
                    self.job["batch_id"] != icp_fit.batch_id() or model != icp_fit.JEV
                    or body.get("model") != icp_fit.REVISIONS[model]
                    or body.get("provider") != self.pricing["endpoint_providers"][model]
                    or (metadata is not None and (len(selected) != 1
                        or selected[0].get("model") != self.versions[model]
                        or selected[0].get("provider") != body["provider"]
                        or selected[0].get("tag", icp_fit.ROUTES[model]) != icp_fit.ROUTES[model]))
                )
        exchange_saved = False
        exchange_error = False
        if (provider == "openrouter" and response.status == 200
                and not contains_credential and not identity_mismatch and self.record_exchange):
            try:
                # The standing POST receipt is already verified. A failed ledger write
                # would otherwise lose its signature even when the body survives.
                receipt = getattr(scoped, "receipt", None)
                self.record_exchange(
                    request_id, digest(content), digest(response.body), response.status,
                    cost, upstream_id, content, response.body,
                    **({"vault_receipt": receipt} if receipt is not None else {}),
                )
                exchange_saved = True
            except Exception:
                # Record the charge even if private response storage is unavailable.
                exchange_error = True
        if (openrouter_post and not research and response.status == 200 and not exchange_saved
                and (identity_mismatch or contains_credential or cost is None or exchange_error)):
            if not awaiting_cost:
                raw_capture_failed = capture_failed(response, upstream_id, "unverified_response", ended_ms)
        elif provider == "judge" and response.status == 200:
            # A billed reply can still be truncated or fail verdict parsing. Keep
            # the original before either a receipt outage or retry can lose it.
            raw_capture_failed = capture_failed(response, upstream_id, "judge_response", ended_ms, cost) or raw_capture_failed
        self._record_call(
            request_id, scoped, p_hash=digest(response.body), p_cost=cost,
            p_status=response.status, p_provider_id=upstream_id,
        )
        if provider == "openrouter":
            if response.status == 200:
                trusted = response.internal_provenance is None and not identity_mismatch and not contains_credential
                self._queue_logging_read(
                    watch, request_id, upstream_id if trusted else None, transport, secret, scoped,
                    audit=audit, eligible=trusted and not exchange_error and cost is not None and cost > 0,
                )
            elif watch is not None and upstream_id and cost is not None and cost > 0:
                # A charged failed generation may include provider moderation/error
                # evidence. Its receipt alone cannot attribute retention to the miner.
                if audit is not None:
                    audit.reset()
                watch.add(request_id, None, None)
        if provider == "openrouter" and response.status == 200 and not contains_credential and not identity_mismatch:
            self._record_usage(request_id, body)
        if provider == "openrouter" and response.status == 429 and hasattr(self.intake, "respect_retry_after"):
            # The receipt trigger already applied the default cooldown. Honor a
            # longer provider delay without touching the unresolved cost.
            header = next((v for k, v in response.headers.items() if k.lower() == "retry-after"), None)
            self.intake.respect_retry_after(model, header)
        # Never convert missing evidence into an ordinary judge abstention or
        # a training-eligible refusal. A typed funding stop still applies.
        failure = CollectionCallError
        if (provider == "openrouter" and response.status == 403
                and response.internal_provenance is None and not contains_credential):
            failure = _forbidden_response_type(body)
        if raw_capture_failed:
            if failure is OpenRouterBudgetRefusal:
                raise BudgetRefusalCaptureError(
                    request_id, digest(response.body), body["error"]["metadata"]["limit_source"]
                )
            raise RawCaptureError("provider response capture failed after billing was recorded") from None
        if exchange_error:
            raise CollectionCallError("provider response capture failed after billing was recorded") from None
        # A vendor usage/generation cost, including a nonzero one, always wins.
        # Only attest an authenticated pre-generation HTTP
        # refusal with a proved zero auxiliary-service ceiling. A failed lookup
        # alone or a generic 429 can never release a reservation. Keep the entire
        # original hold until its actual cost becomes independently available.
        policy_proof = None
        if (
            provider == "openrouter"
            and url == "https://openrouter.ai/api/v1/chat/completions"
            and response.status == 429
            and cost is None
            and self.record_generation
            and not broker._response_contains_credential(response, secret)
        ):
            policy_proof = model_only_rejection(
                json.loads(content),
                response,
                batch=self.job.get("batch_id"),
                mode=self.job.get("mode"),
            )
            if policy_proof:
                policy_ref = self.record_generation(
                    request_id,
                    digest(content),
                    digest(response.body),
                    response.status,
                    None,
                    upstream_id,
                    None,
                    policy_attestation=policy_proof,
                )
        if policy_proof and policy_ref and self.job["mode"] == "pilot" and self.job.get("attempt", 1) == 1:
            self._rpc(
                "collection_record_throttle_hold_v1",
                request_id,
                p_original_request=digest(content),
                p_original_response=digest(response.body),
                p_proof=policy_ref["sha256"],
            )
        if provider == "judge" and response.status != 200:
            raise JudgeUnavailable(model, request_id, "http_error")
        if (
            response.status != 200
            or cost is None
            or broker._response_contains_credential(response, secret)
        ):
            if provider == "judge":
                raise JudgeUnavailable(model, request_id, "unverified_receipt")
            if provider == "openrouter" and self.record_generation and not policy_proof:
                self.record_generation(
                    request_id,
                    digest(content),
                    digest(response.body),
                    response.status,
                    cost,
                    upstream_id,
                    None,
                )
            if failure is OpenRouterBudgetRefusal:
                raise OpenRouterBudgetRefusal(request_id, digest(response.body), body["error"]["metadata"]["limit_source"])
            raise failure("provider reply unavailable or unverified")
        if model:
            if identity_mismatch:
                if provider == "judge":
                    raise JudgeUnavailable(model, request_id, "identity_mismatch")
                if provider == "openrouter" and self.record_generation:
                    self.record_generation(
                        request_id,
                        digest(content),
                        digest(response.body),
                        response.status,
                        cost,
                        upstream_id,
                        None,
                    )
                raise CollectionCallError(
                    "assigned model revision did not serve the response"
                )
        if provider == "openrouter" and self.record_generation and not exchange_saved:
            # No headers, secrets, or output from an unverified route leave this method.
            self.record_generation(
                request_id,
                digest(content),
                digest(response.body),
                response.status,
                cost,
                upstream_id,
                response.body,
            )
        return (body, cost) if with_cost else body

    def icp_decision(self):
        from lead_order_vault import icp_fit
        job = self.job
        if job.get("batch_id") != icp_fit.batch_id() or job.get("mode") != "live" or self.routes != icp_fit.ROUTES:
            raise CollectionCallError("wrong ICP assignment")
        model, cid = job["model"], job["scenario_id"]
        body = icp_fit.request(model, cid)
        path = icp_fit.DECISIONS if model == icp_fit.JEV else icp_fit.CHAT
        reserve = broker.max_openrouter_cost_microusd(self.pricing, model, body, max_output_tokens=icp_fit.TOKENS[model])
        if reserve > icp_fit.CAP:
            raise CollectionCallError("ICP reservation exceeds the frozen job cap")
        return self._call("icp-" + cid, "openrouter", "https://openrouter.ai" + path,
                          icp_fit.encoded(body), reserve, model=model)

    def icp_frontier_decision(self):
        from lab_arena import collection_icp_fit, ranked_campaign
        job = self.job
        try:
            roster = collection_icp_fit.frontier_roster_for_batch(str(job.get("batch_id") or ""))
        except ValueError as exc:
            raise CollectionCallError("wrong frontier ICP assignment") from exc
        _, _, expected_routes, expected_cap = collection_icp_fit.frontier_roster_config(roster)
        if (job.get("mode") != "live"
                or self.routes != expected_routes
                or job.get("budget_microusd") != expected_cap):
            raise CollectionCallError("wrong frontier ICP assignment")
        model, cid = job["model"], job["scenario_id"]
        body = collection_icp_fit.frontier_request(model, cid)
        wire = ranked_campaign.wire_bytes(body)
        reserve = broker.max_openrouter_cost_microusd(self.pricing, model, body, max_output_tokens=body["max_tokens"])
        if reserve > expected_cap:
            raise CollectionCallError("frontier ICP reservation exceeds the frozen job cap")
        return self._call("eval-0", "openrouter", "https://openrouter.ai/api/v1/chat/completions",
                          wire, reserve, model=model)

    def gtm_workflow_decision(self):
        from lab_arena import collection_gtm_workflows, ranked_campaign
        job = self.job
        try:
            roster = collection_gtm_workflows.roster_for_batch(str(job.get("batch_id") or ""))
        except ValueError as exc:
            raise CollectionCallError("wrong GTM workflow assignment") from exc
        _, _, expected_routes = collection_gtm_workflows.roster_config(roster)
        if (job.get("mode") != "live" or self.routes != expected_routes
                or job.get("budget_microusd") != ranked_campaign.GTM_WORKFLOW_CAP_MICROUSD):
            raise CollectionCallError("wrong GTM workflow assignment")
        model, cid = job["model"], job["scenario_id"]
        body = collection_gtm_workflows.request_for(model, cid, roster)
        wire = ranked_campaign.wire_bytes(body)
        reserve = broker.max_openrouter_cost_microusd(self.pricing, model, body, max_output_tokens=body["max_tokens"])
        if reserve > ranked_campaign.GTM_WORKFLOW_CAP_MICROUSD:
            raise CollectionCallError("GTM workflow reservation exceeds the frozen job cap")
        return self._call("eval-0", "openrouter", "https://openrouter.ai/api/v1/chat/completions",
                          wire, reserve, model=model)

    def email_rl_draft(self, body):
        from lab_arena import collection_email_rl, ranked_campaign
        job = self.job
        try:
            cell = collection_email_rl.roster_for_batch(str(job.get("batch_id") or ""))
        except ValueError as exc:
            raise CollectionCallError("wrong email RL assignment") from exc
        slot = job.get("slot")
        if (job.get("mode") != "live" or self.routes != collection_email_rl.routes(cell)
                or job.get("budget_microusd") != collection_email_rl.CAP_MICROUSD
                or type(slot) is not int or not 0 <= slot < len(collection_email_rl.slot_hashes(cell))):
            raise CollectionCallError("wrong email RL assignment")
        wire = ranked_campaign.wire_bytes(body)
        if hashlib.sha256(wire).hexdigest() != collection_email_rl.slot_hashes(cell)[slot]:
            raise CollectionCallError("request differs from the email RL lease")
        model = job["model"]
        reserve = broker.max_openrouter_cost_microusd(self.pricing, model, body, max_output_tokens=body["max_tokens"])
        if reserve > collection_email_rl.CAP_MICROUSD:
            raise CollectionCallError("email RL reservation exceeds the frozen job cap")
        return self._call("eval-0", "openrouter", "https://openrouter.ai/api/v1/chat/completions",
                          wire, reserve, model=model)

    def scorecard_decision(self, body):
        from lab_arena import collection_scorecard, ranked_campaign
        job = self.job
        try:
            roster = collection_scorecard.roster_for(job.get("batch_id"))
        except ValueError as exc:
            raise CollectionCallError("wrong scorecard assignment") from exc
        if (job.get("mode") != "live" or job.get("model") != roster.MODEL
                or self.routes != roster.ROUTES or job.get("budget_microusd") != roster.CAP_MICROUSD):
            raise CollectionCallError("wrong scorecard assignment")
        slot = job.get("slot")
        if type(slot) is not int or not 0 <= slot < len(roster.slot_hashes()):
            raise CollectionCallError("wrong scorecard assignment")
        wire = ranked_campaign.wire_bytes(body)
        if hashlib.sha256(wire).hexdigest() != roster.slot_hashes()[slot]:
            raise CollectionCallError("request differs from the scorecard lease")
        model = job["model"]
        reserve = broker.max_openrouter_cost_microusd(self.pricing, model, body, max_output_tokens=body["max_tokens"])
        if reserve > roster.CAP_MICROUSD:
            raise CollectionCallError("scorecard reservation exceeds the frozen job cap")
        # The shared vault queue and provider share one deadline. Two original
        # leases timed out in that queue at 120s without forwarding a request.
        return self._call("eval-0", "openrouter", "https://openrouter.ai/api/v1/chat/completions",
                          wire, reserve, model=model, timeout=600)

    def ranked_evaluation_call(self, turn, body, timeout):
        from lab_arena import ranked_campaign, collection_ranked_spec
        model = self.job["model"]
        gate0_batch = collection_ranked_spec.batch_id(gate0=True)
        sol_sonnet_batch = collection_ranked_spec.batch_id(sol_sonnet=True)
        sonnet_kimi_recovery_batches = {
            collection_ranked_spec.batch_id(sonnet_kimi_recovery=True, cohort=cohort): routes
            for cohort, routes in ranked_campaign.RANKED_SONNET_KIMI_RECOVERY_ROUTES_BY_COHORT.items()
        }
        checks_batch = collection_ranked_spec.batch_id(submit_checks=True)
        checks_v1_batch = collection_ranked_spec.plan(submit_checks=True, cohort="mini_submit_checks_v1")[1]
        checks_v2_batch = collection_ranked_spec.plan(submit_checks=True, cohort="mini_submit_checks_v2")[1]
        open27b_batch = collection_ranked_spec.batch_id(open27b=True)
        qwen_sol_batch = collection_ranked_spec.batch_id(qwen_sol=True)
        mini_qwen_batch = collection_ranked_spec.batch_id(mini_qwen=True)
        mini_qwen_v1_batch = collection_ranked_spec.plan(mini_qwen=True, cohort="mini_qwen_v1")[1]
        mini_qwen_v2_batch = collection_ranked_spec.plan(mini_qwen=True, cohort="mini_qwen_v2")[1]
        mini_qwen_v3_batch = collection_ranked_spec.plan(mini_qwen=True, cohort="mini_qwen_v3")[1]
        mini_qwen_v4_batch = collection_ranked_spec.plan(mini_qwen=True, cohort="mini_qwen_v4")[1]
        kimi_flash_batch = collection_ranked_spec.batch_id(kimi_flash=True)
        kimi_flash_v1_batch = collection_ranked_spec.plan(kimi_flash=True, cohort="kimi_flash_v1")[1]
        kimi_flash_v2_batch = collection_ranked_spec.plan(kimi_flash=True, cohort="kimi_flash_v2")[1]
        small_nemotron_batch = collection_ranked_spec.batch_id(small_nemotron=True)
        small_nemotron_v1_batch = collection_ranked_spec.plan(small_nemotron=True, cohort="small_nemotron_v1")[1]
        small_nemotron_v2_batch = collection_ranked_spec.plan(small_nemotron=True, cohort="small_nemotron_v2")[1]
        small_nemotron_recovery_batch = collection_ranked_spec.batch_id(small_nemotron_recovery=True)
        mini_luna_batch = collection_ranked_spec.batch_id(mini_luna=True)
        qwen_checks_batch = collection_ranked_spec.batch_id(qwen_submit_checks=True)
        batch = self.job.get("batch_id")
        if batch == gate0_batch:
            expected_routes = ranked_campaign.GATE0_ROUTES
        elif batch in sonnet_kimi_recovery_batches:
            expected_routes = sonnet_kimi_recovery_batches[batch]
        elif batch == sol_sonnet_batch:
            expected_routes = ranked_campaign.RANKED_SOL_SONNET_ROUTES
        elif batch in (checks_batch, checks_v1_batch, checks_v2_batch):
            expected_routes = ranked_campaign.SUBMIT_CHECKS_ROUTES
        elif batch == qwen_checks_batch:
            expected_routes = ranked_campaign.QWEN_SUBMIT_CHECKS_ROUTES
        elif batch == open27b_batch:
            expected_routes = ranked_campaign.RANKED_OPEN27B_ROUTES
        elif batch == qwen_sol_batch:
            expected_routes = ranked_campaign.RANKED_QWEN_SOL_ROUTES
        elif batch in (mini_qwen_batch, mini_qwen_v1_batch, mini_qwen_v2_batch, mini_qwen_v3_batch, mini_qwen_v4_batch):
            expected_routes = ranked_campaign.RANKED_MINI_QWEN_ROUTES
        elif batch in (kimi_flash_batch, kimi_flash_v1_batch, kimi_flash_v2_batch):
            expected_routes = ranked_campaign.RANKED_KIMI_FLASH_ROUTES
        elif batch in (small_nemotron_batch, small_nemotron_v1_batch, small_nemotron_v2_batch, small_nemotron_recovery_batch):
            expected_routes = ranked_campaign.RANKED_SMALL_NEMOTRON_ROUTES
        elif batch == mini_luna_batch:
            expected_routes = ranked_campaign.RANKED_MINI_LUNA_ROUTES
        else:
            expected_routes = ranked_campaign.ROUTES
        if (self.job.get("mode") != "live" or batch not in (
                collection_ranked_spec.batch_id(), collection_ranked_spec.batch_id(True),
                collection_ranked_spec.batch_id(bounded_actions=True), gate0_batch, sol_sonnet_batch,
                checks_batch, checks_v1_batch, checks_v2_batch, qwen_checks_batch, open27b_batch, qwen_sol_batch,
                *sonnet_kimi_recovery_batches,
                mini_qwen_batch, mini_qwen_v1_batch, mini_qwen_v2_batch, mini_qwen_v3_batch, mini_qwen_v4_batch,
                kimi_flash_batch, kimi_flash_v1_batch, kimi_flash_v2_batch,
                small_nemotron_batch, small_nemotron_v1_batch, small_nemotron_v2_batch,
                small_nemotron_recovery_batch, mini_luna_batch)
                or self.routes != expected_routes or type(turn) is not int or not 0 <= turn < ranked_campaign.MAX_TURNS
                or body.get("model") != model or body.get("provider") != ranked_campaign.provider_policy(
                    model, expected_routes.get(model)
                )
                or self.job["budget_microusd"] != ranked_campaign.CAPS_MICROUSD[model]
                or body.get("max_tokens") != ranked_campaign.ranked_max_output_tokens(model)):
            raise CollectionCallError("request differs from the ranked evaluation lease")
        wire = ranked_campaign.wire_bytes(body)
        reserve = broker.max_openrouter_cost_microusd(self.pricing, model, body,
                                                       max_output_tokens=body["max_tokens"])
        return self._call(f"eval-{turn}", "openrouter", "https://openrouter.ai/api/v1/chat/completions",
                          wire, reserve, model=model, timeout=timeout)

    def p_panel_evaluation_call(self, turn, body, timeout):
        """One paid turn of a P-panel unit. The gateway still checks the full request before paying."""
        from lab_arena import collection_p_panel_spec, p_panel_campaign, p_panel_cases, ranked_campaign
        model = self.job["model"]
        # Each roster shares its route map with a GTM roster, so the batch names the family and its two arms.
        stage = {collection_p_panel_spec.batch_id(name): name
                 for name in collection_p_panel_spec.ALL_STAGES}.get(self.job.get("batch_id"))
        arms = collection_p_panel_spec.stage_models(stage) if stage else ()
        off = collection_p_panel_spec.stage_reasoning_off(stage) if stage else False
        if (self.job.get("mode") != "live" or model not in arms
                or self.routes != collection_p_panel_spec.stage_routes(stage)
                or type(turn) is not int or not 0 <= turn < p_panel_cases.MAX_TURNS
                or not isinstance(body, dict)
                or stage in collection_p_panel_spec.RETIRED_STAGES
                or self.routes.get(model) not in p_panel_campaign.live_routes(model, off)
                or body.get("model") != model
                or body.get("provider") != p_panel_campaign.provider_policy(model, off, self.routes.get(model))
                or ("reasoning" in body) != off
                or body.get("max_tokens") != p_panel_campaign.MAX_OUTPUT_TOKENS
                or self.job["budget_microusd"] != collection_p_panel_spec.slot_cap(stage, self.job.get("slot"), model)):
            raise CollectionCallError("request differs from the P-panel evaluation lease")
        wire = ranked_campaign.wire_bytes(body)
        reserve = broker.max_openrouter_cost_microusd(self.pricing, model, body,
                                                       max_output_tokens=body["max_tokens"])
        return self._call(f"eval-{turn}", "openrouter", "https://openrouter.ai/api/v1/chat/completions",
                          wire, reserve, model=model, timeout=timeout)

    def model_call(self, request_id, parameters, *, judge=None, api="chat", with_cost=False):
        model = self.job["model"] if judge is None else judge
        candidate = QUALIFICATION_JUDGES.get(judge)
        if judge is not None and not candidate and judge not in {
            "anthropic/claude-fable-5.2",
            "openai/gpt-6.2-astra",
        }:
            raise CollectionCallError("unknown collection judge")
        if judge and model_family(model) == model_family(self.job["model"]):
            raise CollectionCallError("unapproved qualification judge assignment: same generator family")
        if candidate and self.routes.get(model) != candidate.route:
            raise CollectionCallError("unapproved qualification judge assignment")
        if candidate and self.job.get("mode") != "pilot":
            if self.job.get("mode") != "live" or not self.panel_qualification:
                raise CollectionCallError("unapproved qualification judge assignment")
            schedule = self.database.rpc("collection_reward_schedule_v1", {}) or {}
            if schedule.get("pilot_evidence", {}).get("panel_qualification_sha256") != self.panel_qualification:
                raise CollectionCallError("unapproved qualification judge assignment")

        if parameters.get("model") != model or api not in {"chat", "responses"}:
            raise CollectionCallError("wrong collection assignment")
        if judge is None and correction_pair(self.routes) and api != "chat":
            raise CollectionCallError("Paired corrections require chat completions")
        token_field = "max_tokens" if api == "chat" else "max_output_tokens"
        tokens = parameters.get(token_field)
        maximum = candidate.max_tokens if candidate else (400 if judge else 32768)
        if type(tokens) is not int or not 1 <= tokens <= maximum:
            raise CollectionCallError("invalid output allowance")
        if api == "responses" and not judge:
            # Reuse the canonical stateless Responses validator for the pinned
            # Codex harness. Its one hosted search has an explicit max-use and
            # price reservation; other paid tools are refused.
            parameters = operations.validate_operation_request(
                "openrouter.responses", parameters, allow_full_thinking=True
            )
            if "provider" in parameters:
                raise CollectionCallError("provider is chosen by the batch")
            hosted = [
                t
                for t in parameters.get("tools", [])
                if t.get("type") == "openrouter:web_search"
            ]
            if hosted and self.job.get("deepline_key_id") is None:
                raise CollectionCallError("hosted web search is outside synthetic funding scope")
            if hosted and (
                len(hosted) != 1
                or parameters.get("max_tool_calls") != 1
                or hosted[0].get("parameters", {}).get("max_uses") != 1
            ):
                raise CollectionCallError("unbounded search tool")
        else:
            allowed = {
                "model",
                token_field,
                "reasoning",
                "tools",
                "tool_choice",
                "parallel_tool_calls",
            }
            allowed |= (
                {"messages", "response_format"}
                if api == "chat"
                else {"input", "instructions", "text", "include"}
            )
            if set(parameters) - allowed or any(
                t.get("type") != "function" for t in parameters.get("tools", [])
            ):
                raise CollectionCallError("unsupported model request fields")
        route = self.routes[model]
        if judge is None and not self._approved_generator_route(model, route):
            raise CollectionCallError("unverified generator route")
        price = self.pricing["models"][model]
        policy = {
            "only": [route],
            "zdr": True,
            "data_collection": "deny",
            "allow_fallbacks": False,
            "max_price": provider_price_limits(price),
        }
        # Both generated actions and private judgments select training examples.
        # Omit the optional catalog filter only on reviewed standing routes.
        if not (
            judge is None
            and self.job.get("mode") == "live"
            and re.fullmatch(r"pool-[0-9a-f]{64}", str(self.job.get("batch_id")))
            and _direct_license_route(model, route)
        ):
            policy["enforce_distillable_text"] = True
        if candidate or (judge is None and correction_pair(self.routes)):
            policy["require_parameters"] = True
        body = dict(parameters, provider=policy)
        if api == "responses" and re.fullmatch(r"pool-[0-9a-f]{64}", str(self.job.get("batch_id"))) and self.job.get("deepline_key_id"):
            body.update(store=False, stream=False)
        if api == "chat" and judge is None:
            body.setdefault("reasoning", {"effort": "low", "exclude": False})
        if api == "chat":
            body["usage"] = {"include": True}
        reserve = broker.max_openrouter_cost_microusd(
            self.pricing, model, body, max_output_tokens=tokens
        )
        path = "chat/completions" if api == "chat" else "responses"
        standing_generator = (
            judge is None and self.job.get("mode") == "live"
            and re.fullmatch(r"pool-[0-9a-f]{64}", str(self.job.get("batch_id")))
        )
        timeout = 120
        if standing_generator:
            # Long Qwen reasoning calls can still be producing billed tokens at 240s.
            # Give the original request the vault's existing five-minute window.
            timeout = 300 if (model, route) == ("qwen/qwen3.8-27b", "deepinfra/fp8") else 240
        result = self._call(
            request_id,
            "judge" if judge else "openrouter",
            "https://openrouter.ai/api/v1/" + path,
            contracts.canonical_json(body).encode(),
            reserve,
            model=model,
            timeout=timeout,
            with_cost=with_cost,
        )
        if with_cost:
            result, settled_cost = result

        if api == "chat" and judge is None:
            for choice in result.get("choices", []):
                message = choice.get("message", {})
                if message.get("reasoning") or message.get("reasoning_content"):
                    continue
                details = message.get("reasoning_details") or []
                text = "\n".join(
                    part["text"] for part in details
                    if isinstance(part, dict) and part.get("type") == "reasoning.text"
                    and isinstance(part.get("text"), str) and part["text"].strip()
                )
                if text:
                    message["reasoning"] = text
        return (result, settled_cost) if with_cost else result

    def judge(self, *, request_id, model, messages, max_tokens, reasoning_effort=None):
        options = {}
        if reasoning_effort is not None:
            if model != "moonshotai/kimi-k3" or reasoning_effort not in ("none", "low"):
                raise CollectionCallError("unapproved judge reasoning setting")
            options["reasoning"] = {"effort": reasoning_effort}
        response = self.model_call(
            request_id,
            {
                "model": model,
                "messages": messages,
                "max_tokens": max_tokens,
                "response_format": {"type": "json_object"},
                **options,
            },
            judge=model,
        )
        choices = response.get("choices")
        if (
            not isinstance(choices, list)
            or len(choices) != 1
            or not isinstance(choices[0], dict)
        ):
            return ""
        choice = choices[0]
        if choice.get("finish_reason") != "stop" or not isinstance(
            choice.get("message"), dict
        ):
            return ""  # Missing/truncated output uses the single invalid-verdict retry.
        return choice["message"].get("content")

    def _refresh_research_credit(self):
        """Keep the Deepline payer's signed reading current during a long research run.

        Pricing and the per-call reservation accept only a reading under 15 minutes
        old, and claims are the only other refresh. The governor's check is a free
        vault metadata read and skips keys checked in the last five minutes. If it
        fails, the reading stays as it was and the price check below decides.
        """
        refresh = getattr(self.intake, "refresh_research_provider_room", None)
        if refresh is None:
            return
        try:
            refresh()
        except (IntakeError, store.ArenaStoreError):
            pass

    def deepline(self, request_id, parameters, *, with_cost=False):
        if self.job.get("deepline_key_id") is None:
            raise CollectionCallError("Deepline is outside synthetic funding scope")
        if self.catalog is None:
            raise CollectionCallError("missing frozen Deepline catalog")
        from lab_arena import deepline_catalog

        if deepline_catalog.is_direct_inference_tool(self.catalog, parameters["tool"]):
            raise CollectionCallError("alternate inference is ineligible")
        if self.job.get("deepline_funder"):
            self._refresh_research_credit()
        outbound = operations.build_outbound_request(
            "deepline.execute", parameters, deepline_catalog=self.catalog,
            public_company_html=self.job.get("required_research_tariff") == "firecrawl-basic-html-markdown-v1"
        )
        entry = deepline_catalog.tool_entry(self.catalog, parameters["tool"])
        price = provider_costs.deepline_reservation_cost(parameters, catalog_entry=entry)
        if self.job.get("required_research_tariff") == "firecrawl-basic-html-markdown-v1":
            from lab_arena.public_pages import plain_html_request
            from lead_order_vault import standing_credit as tariff

            if (parameters["tool"] != "firecrawl_scrape" or not plain_html_request(parameters["payload"])
                    or not tariff.matches_plain_html_tariff(entry.get("pricing"))
                    or price is not None and price.microusd != tariff.FIRECRAWL_BASE_MICROUSD):
                raise CollectionCallError("public scrape differs from the frozen tariff")
            ceiling = self.database.rpc("collection_research_price_v1", {
                "p_job": self.job["job_id"], "p_lease": store.hash_lease_token(self.job["lease_token"]),
                "p_tariff": tariff.PLAIN_HTML_TARIFF,
            })
            if type(ceiling) is not int or ceiling != tariff.FIRECRAWL_BASE_MICROUSD:
                raise CollectionCallError("public scrape price unavailable for this payer")
            price = provider_costs.ProviderCost(ceiling, Decimal("0.02"), "credits", "verified_payer_basic_html")
        elif price is None:
            price = provider_costs.deepline_reservation_cost(parameters)
        if price is None:
            raise CollectionCallError("unpriced Deepline operation")
        return self._call(
            request_id,
            "deepline",
            outbound.url,
            outbound.body,
            price.microusd,
            timeout=240,
            deepline_entry=entry,
            with_cost=with_cost,
        )
