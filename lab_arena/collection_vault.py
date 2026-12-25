"""Authorized OpenRouter funding on the existing standing collection ledger."""

from __future__ import annotations

from contextlib import ExitStack
from decimal import Decimal
from functools import lru_cache
import hmac
import logging
import os
import random
import re
import threading
import time

from lab_arena import broker, contracts, store
from lab_arena.collection_intake import (
    GENERATOR_ROUTES,
    HOSTED_STUDENT_ROUTES,
    CORRECTION_PAIRS,
    CORRECTION_TEACHERS,
    MAX_MICROUSD,
    STANDING_ROUTES,
    standing_tag_approved,
)
from lab_arena.collection_prices import endpoint_prices, sales_safety_routes
from lab_arena.lead_orders.vault_client import (
    VaultClient,
    VaultTransport,
    VaultUnavailable,
)
from lead_order_vault import envelope, trust


def enabled():
    return os.environ.get("LAB_ARENA_STANDING_VAULT") == "1"


_EVALUATION_HASH_RE = re.compile(r"^sha256:[0-9a-f]{64}$")
_RANKED_IMPORT_LOCK = threading.Lock()


@lru_cache(maxsize=1)
def _ranked_harness(path):
    from lab_arena import collection_ranked_campaign as native
    return native.load_harness(path)


def _ranked_wire_hash(case, model, history, checks=None, *, strict_schema=False, provider_route=None):
    from lab_arena import collection_ranked_campaign as native, ranked_campaign
    path = os.getenv("LAB_ARENA_RANKED_HARNESS")
    if not path:
        raise ValueError("ranked_gateway_fixture_unavailable")
    with _RANKED_IMPORT_LOCK:
        harness = _ranked_harness(path)
    fixture = native.load_case(
        harness,
        case.market,
        case.seed,
        bounded_actions=case in native.ranked_cases.cases(True),
        strict_schema=strict_schema,
    )
    actions = iter(history)

    class AtRequestedTurn(Exception):
        pass

    def replay(body):
        content = next(actions, None)
        if content is None:
            raise AtRequestedTurn(ranked_campaign.digest(body))
        return {"model": model, "choices": [{"finish_reason": "stop", "message": {
            "role": "assistant", "content": content}}], "usage": {"prompt_tokens": 0, "completion_tokens": 0}}

    try:
        native.run_case(
            fixture, model, replay,
            provider_routes={model: provider_route} if provider_route else None,
            **({"checks": checks} if checks else {}),
        )
    except AtRequestedTurn as result:
        return result.args[0]
    raise ValueError("ranked_evaluation_already_terminal")


def _p_panel_schema(schema):
    """Whether an evaluation request claims one of the P-panel action schemas, under either protocol.

    The two ranked schemas never load the P-panel manifest, so a ranked request is decided as before.
    """
    from lab_arena import p_panel_cases, ranked_cases
    if (not isinstance(schema, str) or not schema.startswith("sha256:")
            or schema[7:] in (ranked_cases.ACTION_SCHEMA_SHA256, ranked_cases.STRICT_ACTION_SCHEMA_SHA256)):
        return False
    try:
        return schema[7:] in p_panel_cases.action_schema_hashes()
    except p_panel_cases.PPanelError:
        raise ValueError("p_panel_manifest_unavailable") from None


@lru_cache(maxsize=1)
def client():
    if not enabled() or not os.environ.get("LEAD_ORDER_VAULT_CALLER_TOKEN"):
        raise ValueError("standing_vault_unavailable")
    return VaultClient(
        trust.load_deployment(), os.environ["LEAD_ORDER_VAULT_CALLER_TOKEN"], batch_owner_reads=True
    )


@lru_cache(maxsize=48)
def route_prices(model, route, minute, *, correction=False, standing=False, roster=None, scorecard=False):
    # Only a bounded roster of approved models may reach this public catalog lookup.
    # A standing (or research) call is priced as standing collection even when an
    # evaluation roster pins the same model on the same route: the evaluation
    # tariff and structured-output checks apply to evaluation requests only.
    from lab_arena.collection_broker import VERSIONS
    from lab_arena.collection_judge import QUALIFICATION_JUDGES
    from lead_order_vault import icp_fit
    if roster is not None:
        from lab_arena import collection_base_skills, collection_email_rl, collection_p_panel_spec
        priced_skills = (collection_base_skills.ASTRA_ROSTERS + collection_base_skills.SALES_BASETEN_ROSTERS
                         + collection_base_skills.SALES_PANEL_ROSTERS + collection_base_skills.SALES_REVISED_ROSTERS + collection_base_skills.SALES_COUNTED_ROSTERS + collection_base_skills.SALES_COMPLETE_ROSTERS + collection_base_skills.SALES_PRIMARY_ROSTERS + collection_base_skills.SALES_POLICY_ROSTERS
                         + collection_base_skills.SALES_SOURCE_ROSTERS)
        base_skill = next((item for item in priced_skills if item.ID == roster), None)
        sales = sales_safety_routes(roster)
        routes = (sales if sales is not None else collection_email_rl.routes("sol") if roster == collection_email_rl.SOL_SAFETY_BATCH
                  else base_skill.ROUTES if base_skill is not None
                  else collection_p_panel_spec.stage_routes(roster))
        if correction or standing or routes.get(model) != route:
            raise ValueError("standing_vault_invalid_route")
        return endpoint_prices(routes, models=[model], roster=roster)["models"][model]
    # Mini also serves ICP measurements. Its signed scorecard calls need ranked tariff and schema checks.
    if not correction and not standing and not scorecard and icp_fit.ROUTES.get(model) == route:
        return endpoint_prices(icp_fit.ROUTES, models=[model])["models"][model]
    from lab_arena import ranked_campaign
    if (not correction and not standing and model not in CORRECTION_TEACHERS
            and ranked_campaign.ALL_ROUTES.get(model) == route):
        return endpoint_prices(ranked_campaign.ALL_ROUTES, models=[model])["models"][model]
    if not correction and not standing:
        # A dedicated scorecard route may also serve ordinary correction chat.
        # Derive this flag only after the exact evaluation wire and batch matched.
        routes = ({**ranked_campaign.SCORECARD_ROUTES, **ranked_campaign.SALES_GLM53_FLASH_ROUTES} if scorecard
                  else ranked_campaign.SKILL_ROUTES)
        if model in routes and routes[model] == route:
            return endpoint_prices({model: route})["models"][model]
        for recovery_routes in ranked_campaign.RANKED_SONNET_KIMI_RECOVERY_ROUTE_SETS[1:]:
            if model in recovery_routes and recovery_routes[model] == route:
                return endpoint_prices(recovery_routes, models=[model])["models"][model]

    if model in HOSTED_STUDENT_ROUTES or model in CORRECTION_TEACHERS:
        routes = {
            **{m: r.tag for m, r in GENERATOR_ROUTES.items()},
            **{m: j.route for m, j in QUALIFICATION_JUDGES.items()},
            model: route,
        }
    else:
        routes = dict.fromkeys(VERSIONS, "")
        routes[model] = route
    return endpoint_prices(routes, models=[model], correction=correction)["models"][model]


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


def _minimum_text_charge(price, wire_bytes, tokens):
    inputs = broker.REQUEST_TOKEN_OVERHEAD + broker.TOKENS_PER_CHAR_BOUND * wire_bytes
    minimum = max(1, broker._microusd_ceiling(broker.openrouter_text_cost_usd(price, inputs, tokens)))
    if minimum > MAX_MICROUSD:
        raise ValueError("standing_vault_charge_exceeds_maximum")
    return minimum


def _check_training_claim(document):
    """The vault derives settings from the wire. The gateway decides training eligibility."""
    from lead_order_vault.provider_inference import MAX_BODY_BYTES, MAX_OPENROUTER_TOKENS, TRAINING_CHAT

    model = document["model"]
    training = document.get("training")
    if (not isinstance(training, dict) or training.get("schema") != TRAINING_CHAT
            or not re.fullmatch(r"generate-[1-9][0-9]{0,8}", document["request"])
            or training.get("effort") != "low"
            or type(training.get("wire_bytes")) is not int or not 0 < training["wire_bytes"] <= MAX_BODY_BYTES
            or type(training.get("tokens")) is not int or not 0 < training["tokens"] <= MAX_OPENROUTER_TOKENS
            or not any(model in pair for pair in CORRECTION_PAIRS)
            or training.get("catalog") is not (model not in CORRECTION_TEACHERS)
            or document["liability"]["provider_route"] != STANDING_ROUTES[model].tag):
        raise ValueError("unreviewed_training_request")
    # A route can disappear or change price after a job starts. Refuse it before dispatch.
    from lab_arena.collection_broker import provider_price_limits

    price = route_prices(model, STANDING_ROUTES[model].tag, int(time.time() // 60), correction=True)
    if training.get("limits") != provider_price_limits(price):
        raise ValueError("training_tariff_changed")
    # The wire price ceilings omit the separately billed reasoning rate. Recompute
    # the standing bound here, including that rate and the fixed prompt overhead.
    minimum = _minimum_text_charge(price, training["wire_bytes"], training["tokens"])
    authorized = document["liability"].get("max_charge_microusd")
    if type(authorized) is not int or authorized < minimum:
        raise ValueError("training_liability_too_low")


def _evidence_grant_deployed():
    """Whether the deployed research grant file is a company evidence grant. Any doubt: no."""
    import json
    from scripts.collection_review import read_file

    path = os.environ.get("LAB_ARENA_COLLECTION_RESEARCH_GRANT_FILE")
    try:
        document = json.loads(read_file(path, maximum=1024 * 1024)) if path else None
    except Exception:  # The original research loader then reports its own refusal.
        return False
    return isinstance(document, dict) and document.get("schema") == "collection.company-evidence-grant.v1"


def _base_skill_request(rosters, model, request_hash):
    """Find a native slot by its immutable wire digest, never by caller labels."""
    matches = []
    for roster in tuple(rosters):
        index = roster.request_index()
        row = index.get((model, request_hash))
        if row is not None:
            matches.append((roster, row))
    if not matches:
        return None
    if len(matches) != 1:
        raise ValueError("standing_vault_ambiguous_base_skill_wire")
    return matches[0]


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
    if document.get("namespace") == "provider_inference":
        from lead_order_vault import provider_inference
        provider = document.get("provider")
        if provider == "decisionmodels":
            raise ValueError("decisionmodels_provider_proof_required")
        if (provider != "openrouter" or document.get("purpose") != provider_inference.PURPOSE
                or document.get("opt_in") is not True or document.get("method") != "POST"
                or document.get("route") != provider_inference.POLICIES["openrouter"].path
                or not isinstance(document.get("request_hash"), str)
                or not _EVALUATION_HASH_RE.fullmatch(document["request_hash"])):
            raise ValueError("provider_inference_scope_invalid")
        if "training" in document or str(document.get("request", "")).startswith("generate-"):
            _check_training_claim(document)
        result = database.rpc("collection_consume_provider_inference_v1", {"p_claim": document})
        if (not isinstance(result, dict) or result.get("authorized") is not True
                or result.get("request_hash") != document["request_hash"][7:]
                or result.get("boot") != document.get("boot")):
            raise ValueError("provider_inference_reservation_unavailable")
        if "training" in document:
            return {**document, "authorized": True, "observe_credit": result.get("observe_credit") is True}
        return {**document, "authorized": True}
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
    from lead_order_vault.vault import EVALUATION_NAMESPACE, EVALUATION_PURPOSE
    extended_scorecard = False
    evaluation = document.get("namespace") == EVALUATION_NAMESPACE
    eval_request = re.fullmatch(r"eval-(?:[0-9]|[1-5][0-9]|6[0-3])", str(document.get("request")))
    if evaluation != bool(eval_request):
        raise ValueError("standing_vault_invalid_evaluation_scope")
    research_responses = document.get("research_responses") is True
    evidence_grant = False
    if "tool" in document or research_responses:
        from lab_arena.collection_research_capture import ResearchGrant

        evidence_grant = _evidence_grant_deployed()
        if evidence_grant:
            # Imported only for a deployed company evidence grant; ordinary research never loads it.
            from lab_arena.collection_evidence_grant import EvidenceGrant

            grant = EvidenceGrant.deployed()
        else:
            grant = ResearchGrant.deployed()
        grant.active()
        approved = grant.document
        if evidence_grant:
            # Company evidence lookups call no model and make only their four fixed tool requests.
            if research_responses or "tool" not in document:
                raise ValueError("research request outside approved grant")
        else:
            grant_binding = dict(p_registration=approved["registration_id"], p_batch=approved["batch_id"],
                                 p_scenario=approved["scenario_id"], p_model=approved["model"])
            if not grant.independent and document["hotkey"] != approved["miner_hotkey"]:
                raise ValueError("research funding holder differs")
    if "tool" in document:
        from lab_arena.collection_research_capture import PASSIVE

        if set(document) != {"job", "lease", "request", "boot", "envelope_hash", "hotkey",
                             "request_hash", "tool", "parameters_hash"}:
            raise ValueError("standing_vault_invalid_research")
        if evidence_grant:
            # Bind the reservation to the one slot that approved this exact request. The
            # consume function refuses a job whose own batch, scenario or model differs.
            grant_binding = dict(p_registration=None, p_batch=approved["batch_id"], p_model=approved["model"],
                                 p_scenario=grant.scenario_for_request(document["tool"], document["parameters_hash"]))
        elif (document["tool"] not in PASSIVE
                or document["parameters_hash"] not in approved["deepline_requests"]):
            raise ValueError("research request outside approved grant")
        args = {"p_" + k: document[k] for k in ("job", "lease", "request", "boot", "envelope_hash", "hotkey")}
        result = database.rpc("collection_consume_research_request_v1", dict(args, **grant_binding,
            p_hash=document["request_hash"], p_route=None, p_minimum=1))
        if not result or result.get("authorized") is not True:
            raise ValueError("standing_vault_reservation_unavailable")
        return result
    extra = (
        {
            "namespace",
            "purpose",
            "response_schema_sha256",
            "initial_messages_sha256",
            "assistant_history",
            "zero_retention",
            "previous_transcript_prefix_sha256",
            "previous_assistant_content_sha256",
        }
        if evaluation
        else set()
    )
    if research_responses:
        extra.add("research_responses")
    if set(document) - extra != {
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
    # Derived from frozen evaluation requests, never from caller-supplied roster names.
    priced_roster = None
    if evaluation:
        from lab_arena import collection_gtm_workflows, collection_icp_fit, ranked_campaign, ranked_cases
        turn = int(document["request"][5:])
        previous_fields = (
            "previous_transcript_prefix_sha256",
            "previous_assistant_content_sha256",
        )
        if turn == 0:
            if any(field in document for field in previous_fields):
                raise ValueError("standing_vault_invalid_evaluation_prefix")
        elif any(
            not isinstance(document.get(field), str)
            or _EVALUATION_HASH_RE.fullmatch(document[field]) is None
            for field in previous_fields
        ):
            raise ValueError("standing_vault_invalid_evaluation_prefix")
        history = document.get("assistant_history")
        submit_checks = False
        gtm_reasoning_off_batch = None
        email_rl_batch = None
        scorecard_batch = None
        p_panel_batch = None
        icp_frontier = (
            document.get("response_schema_sha256") == "sha256:" + collection_icp_fit.FRONTIER_ACTION_SCHEMA_SHA256
        )
        gtm_workflow = (
            document.get("response_schema_sha256") == "sha256:" + collection_gtm_workflows.RESPONSE_SCHEMA_SHA256
        )
        from lab_arena import collection_email_rl
        email_rl = document.get("response_schema_sha256") == "sha256:" + collection_email_rl.RESPONSE_SCHEMA_SHA256
        from lab_arena import collection_qualification, collection_scorecard
        scorecard_schema = document.get("response_schema_sha256")
        scorecard = next((r for r in (collection_scorecard, collection_qualification)
                          if isinstance(scorecard_schema, str) and scorecard_schema.startswith("sha256:")
                          and scorecard_schema[7:] in r.RESPONSE_SCHEMA_HASHES), None)
        from lab_arena import collection_base_skills
        base_skill = _base_skill_request(
            collection_base_skills.ROSTERS, model, document["request_hash"]
        )
        if base_skill:
            # Use the existing scorecard admission below. Its exact request-index,
            # schema, route, token, price, turn and empty-history checks apply to
            # both native rosters. This also prevents Q6c's historical GTM schema
            # from falling through to the legacy GTM prompt-hash admission.
            scorecard = base_skill[0]
        from lab_arena.collection_sales_workflows import gateway_claim
        sales = gateway_claim(document)
        # The vault asks before it lets a provider keep a request. Only a registered request whose own
        # frozen provider block says so is approved; gateway_claim has just rebuilt and compared it.
        if "zero_retention" in document and (document["zero_retention"] is not False or sales is None):
            raise ValueError("standing_vault_retention_not_approved")
        if sales is not None:
            if research_responses or base_skill:
                raise ValueError("standing_vault_invalid_evaluation_policy")
            scenario, scorecard_batch = sales["scenario_id"], sales["batch_id"]
            if model in (ranked_campaign.ASTRA, ranked_campaign.SOL,
                         ranked_campaign.OPUS_56, ranked_campaign.FABLE):
                # The allowance follows the batch that owns this exact wire, never a caller's label.
                priced_roster = scorecard_batch
            matched = []
            strict_ranked = False
        elif scorecard:
            scenario, expected_schema = scorecard.request_index().get(
                (model, document["request_hash"]), (None, None)
            )
            if (research_responses or document.get("purpose") != EVALUATION_PURPOSE
                    or scenario is None or not isinstance(expected_schema, str)
                    or "sha256:" + expected_schema != scorecard_schema or turn != 0
                    or scorecard.ROUTES.get(model) != route
                    or document["tokens"] != scorecard.MAX_TOKENS
                    or document["limits"] != ranked_campaign.provider_policy(model)["max_price"]):
                raise ValueError("standing_vault_invalid_evaluation_policy")
            if not isinstance(history, list) or history:
                raise ValueError("standing_vault_invalid_evaluation_wire")
            scorecard_batch = scorecard.batch_id()
            if base_skill and scorecard in collection_base_skills.ASTRA_ROSTERS:
                # Pricing and the ZDR allowance follow the exact roster matched
                # by request hash, never a caller-supplied roster label.
                size = document.get("wire_bytes")
                if (type(size) is not int or size <= 0
                        or broker.REQUEST_TOKEN_OVERHEAD + broker.TOKENS_PER_CHAR_BOUND * size
                        >= ranked_campaign.ASTRA_LONG_CONTEXT):
                    raise ValueError("standing_vault_invalid_evaluation_wire")
                priced_roster = scorecard.ID
            elif base_skill and scorecard in (collection_base_skills.SALES_PANEL_ROSTERS
                                              + collection_base_skills.SALES_REVISED_ROSTERS + collection_base_skills.SALES_COUNTED_ROSTERS + collection_base_skills.SALES_COMPLETE_ROSTERS + collection_base_skills.SALES_PRIMARY_ROSTERS + collection_base_skills.SALES_POLICY_ROSTERS
                                              + collection_base_skills.SALES_SOURCE_ROSTERS):
                size = document.get("wire_bytes")
                if (type(size) is not int or size <= 0
                        or broker.REQUEST_TOKEN_OVERHEAD + broker.TOKENS_PER_CHAR_BOUND * size
                        > 6144):
                    raise ValueError("standing_vault_invalid_evaluation_wire")
                priced_roster = scorecard.ID
            elif base_skill and scorecard in collection_base_skills.SALES_BASETEN_ROSTERS:
                priced_roster = scorecard.ID
            # Only exact extended-output rosters on their already verified wires.
            if base_skill and scorecard.MAX_TOKENS == 32768:
                if model == ranked_campaign.INTELLECT_4:
                    extended_scorecard = scorecard in (
                        collection_base_skills.INTELLECT_ROSTERS + collection_base_skills.INTELLECT_I15_ROSTERS)
                elif model == ranked_campaign.MUSE_GLIMMER:
                    extended_scorecard = scorecard in (
                        collection_base_skills.GLIMMER_ROSTERS + collection_base_skills.GLIMMER_TASK_ROSTERS)
                elif model == ranked_campaign.MISTRAL_5_FLASH:
                    extended_scorecard = scorecard in collection_base_skills.FLASH5_ROSTERS
                elif model == ranked_campaign.MISTRAL_5_NANO:
                    extended_scorecard = scorecard in collection_base_skills.NANO5_ROSTERS
                elif model == ranked_campaign.ASTRA:
                    extended_scorecard = scorecard in collection_base_skills.ASTRA_ROSTERS
                elif model in (ranked_campaign.MINI, ranked_campaign.INKLING_SMALL):
                    extended_scorecard = scorecard in (
                        collection_base_skills.MINI_OUTPUT_ROSTERS + collection_base_skills.MINI_REASONING_ROSTERS
                        + collection_base_skills.MINI_REPAIR_ROSTERS + collection_base_skills.FIELD_ROSTERS
                        + collection_base_skills.JOURNEY_ROSTERS + collection_base_skills.APPROVAL_ROSTERS
                        + collection_base_skills.ADDITION_ROSTERS + collection_base_skills.WITHHELD_ROSTERS
                    )
            matched = []
            strict_ranked = False
        elif email_rl:
            # The exact frozen request names its cell and brief; the database then
            # binds the lease to that cell's roster and the scenario to the leased slot.
            # One model may run in two cells (reasoning on in 911, off in 923), so the
            # roster comes from the request, never from the job row.
            cell, scenario = collection_email_rl.request_index().get((model, document["request_hash"]), (None, None))
            if research_responses or document.get("purpose") != EVALUATION_PURPOSE or turn != 0:
                raise ValueError("standing_vault_invalid_evaluation_policy")
            if not isinstance(history, list) or history or cell is None:
                raise ValueError("standing_vault_invalid_evaluation_wire")
            if (collection_email_rl.routes(cell) != {model: route}
                    or document["tokens"] != collection_email_rl.max_tokens(cell)
                    or document["limits"] != ranked_campaign.provider_policy(model)["max_price"]):
                raise ValueError("standing_vault_invalid_evaluation_policy")
            email_rl_batch = collection_email_rl.batch_id(cell)
            if email_rl_batch == collection_email_rl.SOL_SAFETY_BATCH:
                priced_roster = email_rl_batch
            matched = []
            strict_ranked = False
        elif icp_frontier:
            initial_digest = str(document.get("initial_messages_sha256", "")).removeprefix("sha256:")
            scenario = collection_icp_fit.frontier_initial_hashes().get(initial_digest)
            allowed_icp = collection_icp_fit.all_frontier_routes()
            if (research_responses or document.get("purpose") != EVALUATION_PURPOSE
                    or scenario is None or turn != 0
                    or model not in allowed_icp
                    or allowed_icp[model] != route
                    or document["tokens"] != ranked_campaign.icp_frontier_max_tokens(model)
                    or document["limits"] != ranked_campaign.provider_policy(model)["max_price"]):
                raise ValueError("standing_vault_invalid_evaluation_policy")
            if (not isinstance(history, list) or history
                    or collection_icp_fit.frontier_request_hashes().get((model, scenario)) != document["request_hash"]):
                raise ValueError("standing_vault_invalid_evaluation_wire")
            matched = []
            strict_ranked = False
        elif gtm_workflow:
            initial_digest = str(document.get("initial_messages_sha256", "")).removeprefix("sha256:")
            scenario = collection_gtm_workflows.initial_hashes().get(initial_digest)
            allowed_gtm = {
                **ranked_campaign.GATE0_ROUTES,
                **ranked_campaign.GTM_SONNET_ROUTES,
                **ranked_campaign.GTM_SOL_SONNET_ROUTES,
                **ranked_campaign.GTM_OPUS_SOL_ROUTES,
                **ranked_campaign.GTM_OPEN27B_ROUTES,
                **ranked_campaign.GTM_KIMI_MISTRAL_ROUTES,
                **ranked_campaign.GTM_NEMOTRON_FLASH_ROUTES,
                **ranked_campaign.GTM_SMALL_MINI_ROUTES,
                **ranked_campaign.GTM_MINI_LUNA_ROUTES,
            }
            if (research_responses or document.get("purpose") != EVALUATION_PURPOSE
                    or scenario is None or turn != 0
                    or model not in allowed_gtm
                    or allowed_gtm[model] != route
                    or document["tokens"] != ranked_campaign.gtm_workflow_max_tokens(model)
                    or document["limits"] != ranked_campaign.provider_policy(model)["max_price"]):
                raise ValueError("standing_vault_invalid_evaluation_policy")
            if not isinstance(history, list) or history:
                raise ValueError("standing_vault_invalid_evaluation_wire")
            if collection_gtm_workflows.request_hashes().get((model, scenario)) != document["request_hash"]:
                # A frozen reasoning-off request is valid only for its own roster's jobs.
                gtm_reasoning_off_batch = collection_gtm_workflows.reasoning_off_batch(
                    model, scenario, document["request_hash"]
                )
                if gtm_reasoning_off_batch is None:
                    raise ValueError("standing_vault_invalid_evaluation_wire")
            matched = []
            strict_ranked = False
        elif _p_panel_schema(document.get("response_schema_sha256")):
            from lab_arena import collection_p_panel_spec, p_panel_campaign, p_panel_cases
            initial = document.get("initial_messages_sha256")
            # The opening names the unit and its action protocol; the schema must be that protocol's,
            # and the engine of that protocol rebuilds the request. Neither protocol verifies the other's.
            unit, protocol = (p_panel_cases.by_initial_hash().get(initial[7:], (None, None))
                              if isinstance(initial, str) and initial.startswith("sha256:") else (None, None))
            # A v2 request runs only on the v2 stage, with its arms and its units.
            # A frontier-arm request (Opus) likewise runs only on its own panel's stage.
            # Flash 1214's candidate stages (Poet PR 724) share their units, so the route names the stage too.
            stage = (collection_p_panel_spec.protocol_stage(protocol, model, unit, route)
                     if unit is not None else None)
            # A request may instead be a reasoning-off stage's: that stage alone runs this model on this
            # unit under this protocol, on its own route. It is tried only when the default request
            # does not match. Only Flash 1214's heldout-P8 stage runs reasoning off under v2.
            off_stage = (collection_p_panel_spec.reasoning_off_stage(model, unit, protocol, route)
                         if unit is not None else None)
            policies = []
            if model in p_panel_campaign.DEFAULT_ROUTES and route in p_panel_campaign.live_routes(model):
                policies.append(False)
            if off_stage is not None and route in p_panel_campaign.live_routes(model, True):
                policies.append(True)
            if (research_responses or document.get("purpose") != EVALUATION_PURPOSE
                    or unit is None
                    or (protocol != "v1" and stage is None)
                    or (model in p_panel_campaign.FRONTIER_MODELS + p_panel_campaign.SOL_MODELS
                        + p_panel_campaign.FLASH_1214_MODELS + p_panel_campaign.SERVING_MODELS
                        and stage is None and off_stage is None)
                    # A request on a route other than the model's own (a candidate route) runs only on the stage
                    # that froze it, never on the job-row path.
                    or (route != p_panel_campaign.DEFAULT_ROUTES.get(model) and stage is None and off_stage is None)
                    or "sha256:" + p_panel_cases.case(unit, protocol)["action_schema_sha256"]
                    != document["response_schema_sha256"]
                    or (stage is not None and (model not in collection_p_panel_spec.stage_models(stage)
                                               or unit not in collection_p_panel_spec.stage_units(stage)))
                    or not policies
                    or document["tokens"] != p_panel_campaign.MAX_OUTPUT_TOKENS
                    or any(document["limits"] != p_panel_campaign.provider_policy(model, off, route)["max_price"]
                           for off in policies)):
                raise ValueError("standing_vault_invalid_evaluation_policy")
            if (not isinstance(history, list) or len(history) != turn
                    or any(not isinstance(content, str) for content in history)):
                raise ValueError("standing_vault_invalid_evaluation_wire")
            # The pinned engine rebuilds the only request allowed after this history. A unit that has
            # already ended raises ValueError("p_panel_evaluation_already_terminal") and is refused.
            matched_off = None
            try:
                for off in policies:
                    expected = p_panel_campaign.wire_hash(p_panel_cases.harness_root(), unit, model, history,
                                                          protocol=protocol, frozen_route=route,
                                                          **({"reasoning_off": True} if off else {}))
                    if expected == document["request_hash"]:
                        matched_off = off
                        break
            except (p_panel_cases.PPanelError, p_panel_campaign.PPanelCampaignError) as exc:
                raise ValueError(str(exc)) from None
            if matched_off is None:
                raise ValueError("standing_vault_invalid_evaluation_wire")
            scenario = p_panel_cases.scenario_id(unit)
            # The database binds a v2 request, and a reasoning-off request, to its stage's batch (v1
            # consume with p_batch). The job-row path (v2 consume) lists neither kind of batch, so a
            # default v1 request is never paid on one of their jobs.
            if matched_off:
                stage = off_stage
            p_panel_batch = collection_p_panel_spec.batch_id(stage) if stage is not None else None
            if p_panel_batch is None and model in (p_panel_campaign.FRONTIER_MODELS + p_panel_campaign.SOL_MODELS
                                                   + p_panel_campaign.FLASH_1214_MODELS
                                                   + p_panel_campaign.SERVING_MODELS):
                # These models run only on their own named stages, never on the job-row path.
                raise ValueError("standing_vault_invalid_evaluation_policy")
            # Sol is priced only through its own roster's named safety-retention allowance. A model off
            # its ranked route (Flash 1214 on any of its routes) is priced on its own roster's routes, under
            # the strict zero-retention filter (no allowance names those rosters).
            if (stage in collection_p_panel_spec.SOL_STAGES
                    or (stage in collection_p_panel_spec.SOLO_STAGES
                        and ranked_campaign.ALL_ROUTES.get(model) != route)):
                priced_roster = stage
            matched = []
            strict_ranked = False
        else:
            matched = [case for case in ranked_cases.cases() + ranked_cases.cases(True) if
                       document.get("initial_messages_sha256") == "sha256:" + case.ranked_initial_messages_sha256]
            strict_ranked = (
                document.get("response_schema_sha256") == "sha256:" + ranked_cases.STRICT_ACTION_SCHEMA_SHA256
            )
            allowed_ranked_schemas = (
                "sha256:" + ranked_cases.ACTION_SCHEMA_SHA256,
                "sha256:" + ranked_cases.STRICT_ACTION_SCHEMA_SHA256,
            )
            ranked_routes = {
                route_name for route_name in (
                    ranked_campaign.ALL_ROUTES.get(model),
                    *[recovery_routes.get(model)
                      for recovery_routes in ranked_campaign.RANKED_SONNET_KIMI_RECOVERY_ROUTE_SETS[1:]],
                ) if route_name is not None
            }
            if (research_responses or document.get("purpose") != EVALUATION_PURPOSE
                    or len(matched) != 1
                    or model not in ranked_campaign.ALL_ROUTES or route not in ranked_routes
                    or document.get("response_schema_sha256") not in allowed_ranked_schemas
                    or document["tokens"] != ranked_campaign.ranked_max_output_tokens(model)
                    or document["limits"] != ranked_campaign.provider_policy(model)["max_price"]):
                raise ValueError("standing_vault_invalid_evaluation_policy")
            scenario = f"RP-s{matched[0].ordinal}"
            wire_kwargs = {"strict_schema": True} if strict_ranked else {}
            if (not isinstance(history, list) or len(history) != turn
                    or any(not isinstance(content, str) for content in history)):
                raise ValueError("standing_vault_invalid_evaluation_wire")
            terminal = None
            route_kw = {"provider_route": route} if ranked_campaign.ALL_ROUTES.get(model) != route else {}
            try:
                plain = _ranked_wire_hash(matched[0], model, history, **route_kw, **wire_kwargs)
            except ValueError as exc:
                if exc.args != ("ranked_evaluation_already_terminal",):
                    raise
                plain, terminal = None, exc
            if plain != document["request_hash"]:
                # Once the reviewed checks send a list back, that arm's campaign is still open and its next
                # request differs from the original loop's. Accept only that exact request, and bind it to
                # the checks roster below.
                submit_checks = (strict_ranked and model in (ranked_campaign.MINI, ranked_campaign.QWEN27B)
                                 and matched[0] in ranked_cases.cases(True)
                                 and _ranked_wire_hash(matched[0], model, history, "block",
                                                       **route_kw, **wire_kwargs)
                                 == document["request_hash"])
                if not submit_checks:
                    raise terminal or ValueError("standing_vault_invalid_evaluation_wire")
    from lead_order_vault import icp_fit
    measurement = isinstance(document["request"], str) and document["request"].startswith("icp-")
    if measurement:
        cid = document["request"].removeprefix("icp-")
        if (research_responses or cid not in icp_fit.cases() or model not in icp_fit.ROUTES or route != icp_fit.ROUTES[model]
                or icp_fit.request_hashes().get((model, cid)) != document["request_hash"]
                or document["tokens"] != icp_fit.TOKENS[model] or document["limits"] != icp_fit.LIMITS[model]
                or document["wire_bytes"] != len(icp_fit.encoded(icp_fit.request(model, cid)))):
            raise ValueError("standing_vault_invalid_icp_request")
    if (
        (not measurement and not evaluation and model not in STANDING_ROUTES)
        or (not evaluation and model in CORRECTION_TEACHERS)
        or not isinstance(route, str)
        or type(document["tokens"]) is not int
        or not 1 <= document["tokens"] <= (32768 if research_responses or extended_scorecard else 16384)
        or type(document["wire_bytes"]) is not int
        or not 0 < document["wire_bytes"] <= 1048576
    ):
        raise ValueError("standing_vault_invalid_policy")
    # The claim binds the exact route; restrict the catalog lookup to the approved production routes too.
    if not measurement and not evaluation and not standing_tag_approved(model, route):
        from lab_arena.collection_broker import REFERENCE_MODEL, REFERENCE_ROUTE

        if model != REFERENCE_MODEL or route != REFERENCE_ROUTE:
            raise ValueError("standing_vault_invalid_route")
    price = route_prices(model, route, int(time.time() // 60), standing=not (measurement or evaluation),
                         **({"scorecard": True} if evaluation and scorecard_batch else {}),
                         **({"roster": priced_roster} if priced_roster else {})).copy()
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
    minimum = _minimum_text_charge(price, document["wire_bytes"], document["tokens"])
    if research_responses and model != approved["model"]:
        raise ValueError("research model differs")
    rpc = "collection_consume_vault_call_v1"
    if research_responses:
        rpc = "collection_consume_research_request_v1"
    elif evaluation:
        # Old prompt variants and multi-batch rosters resolve their immutable
        # batch from the job row; keep the pinned bounded Claude canary on v1.
        rpc = "collection_consume_evaluation_request_v2"
        if matched and not strict_ranked and matched[0] in ranked_cases.cases(True) and model in ranked_campaign.MODELS:
            from lab_arena.collection_ranked_spec import batch_id
            rpc = "collection_consume_evaluation_request_v1"
            grant_binding = {"p_batch": batch_id(bounded_actions=True)}
        elif submit_checks:
            from lab_arena.collection_ranked_spec import batch_id
            rpc = "collection_consume_evaluation_request_v1"
            grant_binding = {
                "p_batch": (
                    batch_id(qwen_submit_checks=True)
                    if model == ranked_campaign.QWEN27B
                    else batch_id(submit_checks=True)
                )
            }
        elif gtm_reasoning_off_batch:
            rpc = "collection_consume_evaluation_request_v1"
            grant_binding = {"p_batch": gtm_reasoning_off_batch}
        elif email_rl_batch:
            rpc = "collection_consume_evaluation_request_v1"
            grant_binding = {"p_batch": email_rl_batch}
        elif scorecard_batch:
            rpc = "collection_consume_evaluation_request_v1"
            grant_binding = {"p_batch": scorecard_batch}
        elif p_panel_batch:
            rpc = "collection_consume_evaluation_request_v1"
            grant_binding = {"p_batch": p_panel_batch}
    result = database.rpc(
        rpc,
        {
            **(grant_binding if research_responses or rpc == "collection_consume_evaluation_request_v1" else {}),
            **(
                {
                    "p_scenario": scenario,
                    "p_previous_transcript_prefix_sha256": document.get(
                        "previous_transcript_prefix_sha256"
                    ),
                    "p_previous_assistant_content_sha256": document.get(
                        "previous_assistant_content_sha256"
                    ),
                }
                if evaluation
                else {}
            ),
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
    if evaluation:
        if (result.get("request_hash") != document["request_hash"] or result.get("boot") != document["boot"]):
            raise ValueError("standing_vault_invalid_evaluation_receipt")
        return {
            **result,
            **{
                field: document[field]
                for field in (
                    "namespace", "purpose", "job", "lease", "request", "model", "route", "limits",
                    "tokens", "response_schema_sha256", "initial_messages_sha256",
                    "previous_transcript_prefix_sha256", "previous_assistant_content_sha256",
                    "zero_retention",
                )
                if field in document
            },
        }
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


store.FUNCTION_SIGNATURES["collection_consume_evaluation_request_v1"] = (
    *store.FUNCTION_SIGNATURES["collection_consume_vault_call_v1"],
    ("p_batch", "text"),
    ("p_scenario", "text"),
    ("p_previous_transcript_prefix_sha256", "text"),
    ("p_previous_assistant_content_sha256", "text"),
)
store.FUNCTION_SIGNATURES["collection_consume_evaluation_request_v2"] = tuple(
    field for field in store.FUNCTION_SIGNATURES["collection_consume_evaluation_request_v1"] if field[0] != "p_batch"
)
store.FUNCTION_SIGNATURES["collection_consume_provider_inference_v1"] = (("p_claim", "jsonb"),)


# A free privacy read waits this long at most for a read permit. The logging
# watch reads again later, so a busy vault delays the check, not a paid call.
READ_GATE_SECONDS = 1.0
# Pauses before sending again a paid request the vault never received.
_UNSENT_RETRY_DELAYS = (1.0, 3.0)
_UNSENT_RETRY_MIN_SECONDS = 10.0


class StandingRequest:
    """A single paid request and its optional, receipt-bound free generation lookup."""

    def __init__(self, vault, job, lease_hash, request, *, gate=None):
        self.gate = gate
        self.post_started_ms = None
        self.vault = vault
        self.scope = {"job": job, "lease": lease_hash, "request": request}
        if request.startswith("eval-"):
            from lead_order_vault.vault import EVALUATION_NAMESPACE, EVALUATION_PURPOSE
            self.scope.update(namespace=EVALUATION_NAMESPACE, purpose=EVALUATION_PURPOSE)
        self.receipt = None
        self.credit = None
        self.training = None

    def prepare_training(self, job, registration, sealed, wire, reserve, timeout):
        """Verify the exact miner registration and bytes before reserving a cent."""
        from lab_arena.lead_orders.vault_client import prepare_provider_inference
        from lead_order_vault import provider_inference as inference

        self.vault.require_training_chat()
        consent = registration["body"]["provider_inference_consent"]
        bound = inference.training_chat(wire, self.scope["request"])
        amount = max(reserve, bound["liability_microusd"])
        document = prepare_provider_inference(
            job, self.scope["lease"], self.scope["request"], sealed, consent, wire,
            {"max_charge_microusd": amount, "provider_route": bound["provider_route"]},
            registration=registration, timeout_seconds=timeout, max_response_bytes=inference.MAX_RESPONSE_BYTES,
        )
        _, _, grant, _, parsed, _, _ = inference.parse_document(document)
        header, _ = envelope.read_header(sealed)
        _, claim = inference.validate_grant(
            grant, envelope=sealed, consent=consent, header=header, body=wire, parsed=parsed,
            boot_id="preflight", registration=registration,
        )
        _check_training_claim(claim)
        self.training = document
        return amount

    def call(self, document, timeout):
        from lab_arena import collection_openrouter_log
        from lead_order_vault import privacy

        operation = privacy.standing_openrouter_operation(document)
        deadline = time.monotonic() + timeout
        # Only a paid request is sent again here. The logging watch reads again on its own.
        retries = iter(_UNSENT_RETRY_DELAYS if document["method"] == "POST" else ())
        remaining = timeout
        while True:
            timing = None if operation is None else {"started": time.monotonic_ns()}
            try:
                result = self._exchange(document, remaining, timing)
            except VaultUnavailable as exc:
                if operation is not None:
                    collection_openrouter_log.vault_attempt(operation, self.scope, timing, error=exc)
                # No status and forwarded False: the vault never received this
                # request, so it consumed no reservation and sent nothing.
                delay = next(retries, None) if exc.forwarded is False and exc.status is None else None
                if delay is None:
                    raise
                pause = delay * random.uniform(0.5, 1.5)
                remaining = deadline - time.monotonic() - pause
                # Retry only within the original deadline and while enough of it
                # remains for the provider to answer.
                if remaining < max(_UNSENT_RETRY_MIN_SECONDS, timeout / 2):
                    raise
                time.sleep(pause)
                continue
            if operation is not None and (
                "transport_error" in result or os.environ.get("LAB_ARENA_VAULT_DIAGNOSTICS") == "1"
            ):
                collection_openrouter_log.vault_attempt(operation, self.scope, timing, result=result)
            return result

    def _exchange(self, document, timeout, timing):
        from lead_order_vault import privacy

        read = privacy.standing_openrouter_operation(document) == "privacy_read"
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
        with ExitStack() as stack:
            if self.gate is not None:
                try:
                    if read:
                        # A short wait in the read band. An admitted read keeps
                        # its whole budget, so the vault never works on after it.
                        stack.enter_context(self.gate(min(timeout, READ_GATE_SECONDS), read=True))
                    else:
                        timeout = stack.enter_context(self.gate(timeout))
                except TimeoutError:
                    # The queue was never entered. A timeout from actual I/O
                    # below must retain the original, possibly dispatched status.
                    raise VaultUnavailable("standing_vault_queue_timeout", forwarded=False) from None
            # The vault times the provider by this. A repeated request carries
            # only what remains of its original deadline.
            document = dict(document, timeout_seconds=timeout)
            if timing is not None:
                timing["admitted"] = time.monotonic_ns()
            if document["method"] == "POST":
                self.post_started_ms = time.time_ns() // 1_000_000
            if self.training is not None and document["method"] == "POST":
                if document["body_b64"] != self.training["body_b64"]:
                    raise VaultUnavailable("training_payload_changed", forwarded=False)
                result = self.vault.provider_inference(dict(self.training, timeout_seconds=timeout))
            else:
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
