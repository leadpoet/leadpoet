"""Get the actual selected endpoint's cap inputs for each collection model."""

from datetime import datetime, timezone
from decimal import Decimal, InvalidOperation
import json
from urllib.request import Request
from urllib.error import HTTPError, URLError

from lab_arena import broker
from lab_arena.collection_broker import batch_versions
from lab_arena.collection_intake import (
    DIRECT_LICENSE_HOSTED_STUDENTS,
    HOSTED_STUDENT_ROUTES,
    CORRECTION_TEACHERS,
)


class CatalogError(ValueError):
    """A bounded operator reason with the usual descriptive validation error."""

    def __init__(self, code, message, *, retry_after=None):
        self.code = code
        self.retry_after = retry_after
        super().__init__(message)


def _catalog(url, open_url):
    try:
        with open_url(
            Request(url, headers={"Accept": "application/json"}), timeout=12
        ) as response:
            raw = response.read(4 * 1024 * 1024 + 1)
    except HTTPError as exc:
        code = (
            "provider_catalog_throttled"
            if exc.code == 429
            else "provider_catalog_http_error"
        )
        raise CatalogError(code, "catalog HTTP request failed", retry_after=(exc.headers or {}).get("Retry-After")) from exc
    except (URLError, TimeoutError, ConnectionError) as exc:
        raise CatalogError(
            "provider_catalog_unreachable", "catalog unavailable"
        ) from exc
    if len(raw) > 4 * 1024 * 1024:
        raise CatalogError("provider_catalog_invalid", "oversized endpoint catalog")
    try:
        return json.loads(raw)["data"]
    except (KeyError, ValueError, TypeError) as exc:
        raise CatalogError(
            "provider_catalog_invalid", "malformed endpoint catalog"
        ) from exc


# Strict retention by default. Only named, approved synthetic evaluation
# rosters can accept an explicit safety-retention tier. The P-panel names below
# and the email batch digest (Dec 15) are independently bound to their frozen routes.
# Every new exemption needs its own named decision and its own test; never widen this mapping in place.
# Gavin approved it on December 14 ("Yes, allow Sol", azure rosters sol_p<n>) and extended it to Sol's
# openai route for the same three panels on December 15 ("Yes, allow openai", rosters sol_openai_p<n>).
# Each roster is still tied to Sol and to the one route its manifest froze (safety_retention_allowed).
SAFETY_RETENTION_ROSTERS = {
    "sol_p10": "openai/gpt-6.2-sol",
    "sol_p9": "openai/gpt-6.2-sol",
    "sol_p8": "openai/gpt-6.2-sol",
    "sol_openai_p10": "openai/gpt-6.2-sol",
    "sol_openai_p9": "openai/gpt-6.2-sol",
    "sol_openai_p8": "openai/gpt-6.2-sol",
}
# Card 205, approved December 21 for these fictional evaluation requests only.
ASTRA_SAFETY_RETENTION_ROSTERS = frozenset({
    "base-skills-astra-g00-a330",
    "base-skills-astra-g01-a330",
    "base-skills-astra-g02-a330",
    "base-skills-astra-g03-a330",
})


SALES_ASTRA_ROUTES = {"openai/gpt-6.3-astra": "openai"}
# A separate approval from Astra's, given later the same day for the same fictional cases.
SALES_SOL_ROUTES = {"openai/gpt-6.2-sol": "openai"}


def sales_safety_routes(roster):
    """The one-model route map of a sales batch with its own retention approval, or None.

    The December 25 approvals cover only the named fictional sales cases. Original Opus comparisons
    require their own batch authorization on Google Vertex Global. Neither approval allows training.
    Each digest commits to the exact cases, model, route and output limit.
    """
    from lab_arena.collection_sales_index import LATER_ARMS
    from lab_arena.collection_sales_studies import approved_opus_batch
    from lab_arena.ranked_campaign import OPUS_56, SALES_RETAINED_ROUTES
    if approved_opus_batch(roster, OPUS_56):
        return {OPUS_56: "google-vertex/global"}
    return next((routes for routes in (SALES_ASTRA_ROUTES, SALES_SOL_ROUTES, *SALES_RETAINED_ROUTES)
                 if any(roster in LATER_ARMS.get(model, {}) for model in routes)), None)


def safety_retention_allowed(roster, routes, model, *, correction=False):
    """Whether `model` on `routes` falls under the named allowance for `roster`; False for anything else."""
    if correction or not isinstance(roster, str):
        return False
    from lab_arena import collection_email_rl as email
    if roster == email.SOL_SAFETY_BATCH:
        return (email.batch_id("sol") == roster and email.routes("sol") == dict(routes)
                and model in routes)
    from lab_arena import collection_base_skills, ranked_campaign
    astra = (next((item for item in collection_base_skills.ASTRA_ROSTERS if item.ID == roster), None)
             if roster in ASTRA_SAFETY_RETENTION_ROSTERS else None)
    if astra is not None:
        # Keep the allowance on the four frozen evaluation blocks and their one
        # pinned wire. The long-context tier starts at 272k prompt tokens; the
        # roster requests are bounded at or below 11,446 input tokens.
        return (model == ranked_campaign.ASTRA and astra.MODEL == model
                and astra.MODEL in astra.ROUTES and dict(routes) == astra.ROUTES
                and astra.MAX_TOKENS == 32768 and astra.manifest().get("mode") == "live")
    sales = sales_safety_routes(roster)
    if sales is not None:
        # At most 38,912 input tokens on the fifth turn, far below the 272k long-context tier.
        return model in sales and dict(routes) == sales
    if SAFETY_RETENTION_ROSTERS.get(roster) != model:
        return False
    from lab_arena import collection_p_panel_spec as p_spec
    manifest = p_spec.plan(roster)[0]
    fields = {key: manifest.get(key) for key in p_spec.SOL_MANIFEST_FIELDS}
    return (roster in p_spec.SOL_STAGES and p_spec.stage_models(roster) == (model,)
            and dict(routes) == p_spec.stage_routes(roster) and manifest.get("use") == "evaluation_only"
            and manifest.get("mode") == "live" and fields == p_spec.SOL_MANIFEST_FIELDS)


def _true_zdr_routes(open_url, allowed=()):
    data = _catalog("https://openrouter.ai/api/v1/endpoints/zdr", open_url)
    # Request-level zdr also honors a payer's optional safety-retention setting.
    # Distinguish that tier using the public inventory before leasing a funded job.
    matches = {}
    for row in data:
        key = (row.get("model_id"), row.get("tag"), row.get("name"))
        strict = row.get("safety_retention") is False and row.get("status") == 0
        # Only a (model, route) the named roster allowance already admitted may use an explicit
        # safety-retention tier.
        allowance = key[:2] in allowed and row.get("safety_retention") is True and row.get("status") == 0
        matches[key] = matches.get(key, True) and (strict or allowance)
    return matches


def _distillable_revision(model, revision, open_url):
    permitted = _catalog("https://openrouter.ai/api/v1/models?distillable=true", open_url)
    if not isinstance(permitted, list):
        raise CatalogError("provider_catalog_invalid", "malformed training-permission catalog")
    return any(isinstance(row, dict) and row.get("id") == model
               and row.get("canonical_slug") == revision for row in permitted)


def _pinned_endpoint(model, route, revision, strict, open_url, *, unlisted=False):
    data = _catalog("https://openrouter.ai/api/v1/models/" + model + "/endpoints", open_url)
    if not isinstance(data, dict) or data.get("id") != model or not isinstance(data.get("endpoints"), list):
        raise CatalogError("provider_catalog_invalid", "wrong endpoint catalog model")
    candidates = [
        row for row in data["endpoints"]
        if isinstance(row, dict) and row.get("tag") == route and row.get("status") == 0
        and row.get("model_id") == model and isinstance(row.get("name"), str)
        and row["name"].endswith(" | " + revision)
    ]
    if len(candidates) != 1:
        raise CatalogError("configured_endpoint_unavailable", "configured endpoint unavailable for " + model)
    endpoint = candidates[0]
    if not unlisted and not strict.get((model, route, endpoint["name"]), False):
        raise CatalogError("strict_retention_unavailable", "strict zero-retention endpoint unavailable for " + model)
    return endpoint


def evaluation_endpoint(model, route, revision, *, open_url=None):
    """Resolve an exact tool-using reasoning endpoint in the strict ZDR inventory."""
    open_url = open_url or broker._DIRECT_URLOPEN
    endpoint = _pinned_endpoint(model, route, revision, _true_zdr_routes(open_url), open_url)
    if not {"tools", "reasoning"} <= set(endpoint.get("supported_parameters") or ()):
        raise CatalogError("configured_endpoint_unavailable", "teacher route lacks tools or reasoning")
    return endpoint


def _direct_revision(model, revision, open_url, *, publisher_id=None):
    catalog = _catalog("https://openrouter.ai/api/v1/models", open_url)
    if not isinstance(catalog, list):
        raise CatalogError("provider_catalog_invalid", "malformed model catalog")
    entries = [r for r in catalog if isinstance(r, dict) and r.get("id") == model]
    if (len(entries) != 1 or entries[0].get("canonical_slug") != revision
            or (publisher_id is not None and entries[0].get("hugging_face_id") != publisher_id)):
        reason = "correction teacher identity changed" if publisher_id else "hosted student canonical revision changed"
        raise CatalogError("configured_endpoint_unavailable", reason)


def _teacher_permission(model, route, revision, endpoint, open_url):
    if not {"tools", "reasoning"} <= set(endpoint.get("supported_parameters") or ()):
        raise CatalogError("configured_endpoint_unavailable", "teacher route lacks tools or reasoning")
    if model in CORRECTION_TEACHERS:
        approval = CORRECTION_TEACHERS[model]
        if ((revision, route) != approval.pin
                or endpoint.get("quantization") != approval.precision or endpoint.get("provider_name") != approval.provider
                or endpoint["name"] != approval.provider + " | " + revision):
            raise CatalogError("configured_endpoint_unavailable", "correction teacher endpoint changed")
        _direct_revision(model, revision, open_url, publisher_id=approval.publisher)
        return
    if not _distillable_revision(model, revision, open_url):
        raise CatalogError("training_permission_unavailable", "teacher revision missing from distillable catalog")


def check_teacher_catalog(model, route, revision, *, open_url=None):
    """Read public training-route evidence without granting admission or contacting inference."""
    open_url = open_url or broker._DIRECT_URLOPEN
    endpoint = _pinned_endpoint(model, route, revision, _true_zdr_routes(open_url), open_url)
    _teacher_permission(model, route, revision, endpoint, open_url)


def ranked_reservation_rates(model, route):
    """Convert the frozen per-million token limits to the broker's per-token units."""
    from lab_arena import ranked_campaign

    return {k: str(Decimal(str(v)) / (1 if k == "request" else 1_000_000))
            for k, v in ranked_campaign.max_price(model, route).items()}


def endpoint_prices(routes, *, open_url=None, models=None, correction=False, roster=None):
    from lead_order_vault import icp_fit
    from lab_arena import ranked_campaign
    open_url = open_url or broker._DIRECT_URLOPEN
    rows = []
    providers = {}
    revisions = batch_versions(routes)
    selected = dict(routes) if models is None else {m: routes[m] for m in models}
    if not selected:
        raise ValueError("no collection endpoint selected")
    ranked_eval_routes = routes in ranked_campaign.EVALUATION_ROUTE_SETS
    allowed = tuple(model for model in selected
                    if safety_retention_allowed(roster, routes, model, correction=correction))
    strict = _true_zdr_routes(open_url, tuple((model, routes[model]) for model in allowed))
    for model, route in selected.items():
        # Opus 5.6 and Fable 5.2 are in no zero-retention list. Their approved batches say so on the wire.
        endpoint = _pinned_endpoint(model, route, revisions[model], strict, open_url,
                                    unlisted=model in allowed and {model: route} in ranked_campaign.SALES_RETAINED_ROUTES)
        if model == ranked_campaign.OPUS_56 and model in allowed:
            from lab_arena.collection_sales_studies import approved_opus_batch
            if approved_opus_batch(roster, model):
                limit = endpoint.get("max_completion_tokens")
                if (type(limit) is not int or limit < 8192
                        or not {"reasoning", "reasoning_effort"} <= set(endpoint.get("supported_parameters") or ())):
                    raise CatalogError("configured_endpoint_unavailable", "Opus comparison settings unsupported")
        if not ranked_eval_routes and (correction or model in CORRECTION_TEACHERS):
            _teacher_permission(model, route, revisions[model], endpoint, open_url)
        if ranked_eval_routes:
            # _pinned_endpoint joined this exact endpoint to the separate strict ZDR inventory, except for the
            # SALES_RETAINED_ROUTES pairs, which no provider lists there.
            try:
                ranked_campaign.validate_catalog(model, endpoint, route)
            except ValueError as exc:
                raise CatalogError("configured_endpoint_unavailable", str(exc)) from exc
        student_training = model in HOSTED_STUDENT_ROUTES and routes != icp_fit.ROUTES and not ranked_eval_routes
        if student_training and (
            endpoint.get("quantization") != "fp4"
            or "tools" not in (endpoint.get("supported_parameters") or [])
        ):
            raise CatalogError("configured_endpoint_unavailable", "hosted student precision or tool support changed")
        if student_training:
            if model in DIRECT_LICENSE_HOSTED_STUDENTS:
                _direct_revision(model, revisions[model], open_url)
            else:
                if not _distillable_revision(model, revisions[model], open_url):
                    raise CatalogError("training_permission_unavailable", "hosted student revision unavailable for distillation")
        provider = endpoint.get("provider_name")
        if not isinstance(provider, str) or not provider.strip():
            raise CatalogError(
                "provider_identity_missing", "missing provider identity for " + model
            )
        providers[model] = provider
        pricing = endpoint["pricing"]
        if ranked_eval_routes:
            # Reserve the frozen wire ceilings even when a provider reduces its tariff.
            pricing = {**pricing, **ranked_reservation_rates(model, route)}
            if model == ranked_campaign.TERRA_61 and routes in ranked_campaign.SALES_227_ROUTE_SETS:
                # Sales 227 sends at most 6,144 input tokens. The exact 272k public tier is unreachable;
                # keep the native reserve at the approved base/cache-write ceiling for this route only.
                pricing.pop("overrides", None)
            if model == ranked_campaign.ASTRA and model in allowed:
                # Astra's only override starts above every input in its
                # frozen rosters. The native reserve therefore uses the base
                # $8/$40 per-million ceiling for these exact, hash-bound slots.
                pricing.pop("overrides", None)
        if routes == icp_fit.ROUTES:
            # The vault reserves the exact wire ceiling, even when a public price drops.
            limits = icp_fit.LIMITS[model]
            ceilings = {k: Decimal(str(v)) / (1 if k == "request" else 1_000_000) for k, v in limits.items()}
            try:
                if not isinstance(pricing, dict) or pricing.get("overrides") or not {"prompt", "completion"} <= pricing.keys():
                    raise ValueError
                for key, value in pricing.items():
                    if key == "overrides":
                        continue
                    price = Decimal(str(value))
                    ceiling = ceilings["prompt"] if key == "input_cache_read" else ceilings.get(key, 0)
                    if not price.is_finite() or not 0 <= price <= ceiling:
                        raise ValueError
            except (InvalidOperation, ValueError):
                raise CatalogError("configured_price_changed", "ICP route differs from its frozen tariff") from None
            pricing = {k: str(v) for k, v in ceilings.items()}
        if not {"prompt", "completion"} <= set(pricing):
            raise CatalogError(
                "provider_prices_incomplete", "incomplete endpoint prices"
            )
        tiers = [pricing, *pricing.get("overrides", [])]
        prices = {
            k: str(max(Decimal(str(tier.get(k, 0))) for tier in tiers))
            for k in broker.PRICED_COMPONENTS
        }
        rows.append({"id": model, "pricing": prices})
    table = broker.price_table_from_models_response(
        {"data": rows},
        tuple(selected),
        fetched_at=datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    )
    table["endpoint_providers"] = providers
    if allowed:
        # Reported, never hidden: the named allowance was in effect for these models.
        table["safety_retention"] = {"roster": roster, "models": sorted(allowed)}
    return table


def prices_for_assignment(routes, policy):
    """Fetch the exact generator and the panel that may grade its claims or rank the pack."""
    judges = {policy.version(role) for role in policy.roles}
    return lambda model: endpoint_prices(routes, models=sorted(judges | {model}))


def claim_at_current_price(claim, pricing, *, before_claim=None):
    """Read eligibility before contacting providers, then bind any actual lease to its priced model."""
    if callable(pricing):
        preview = claim(expected_model=None)
        if not preview:
            return None, None
        model = preview["model"]
        prices = pricing(model)
        if before_claim:
            before_claim()
        return claim(expected_model=model), prices
    # Injected callers and older tools can supply an already validated full price table.
    if before_claim:
        before_claim()
    return claim(), pricing
