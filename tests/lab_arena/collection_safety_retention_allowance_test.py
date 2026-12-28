"""Named safety-retention allowances for frozen synthetic evaluation rosters.

Gavin approved Sol's azure rosters (sol_p10, sol_p9, sol_p8) on December 14 and extended the allowance to
Sol's openai route for the same three panels on December 15 (sol_openai_p10, sol_openai_p9, sol_openai_p8).
Each roster is tied to Sol and to the one route its manifest froze; no other route or model passes.

Strict zero-data-retention stays the default. These three evaluation-only P-panel rosters, whose
inputs are made-up cases and which are quarantined from training, may price Sol's endpoint whose tier
reports safety retention. The email batch has a separate digest check. Every other roster (funding, training, correction, other evaluation
rosters, anything with real or customer inputs) and every unknown tier still refuses it.
collection_price_test.test_safety_retention_or_unknown_tier_cannot_admit_a_funding_job is unchanged.
"""

import io
import json
from types import SimpleNamespace

import pytest

from lab_arena import broker, collection_base_skills, collection_p_panel_spec as spec
from lab_arena import collection_p_panel_worker as worker
from lab_arena import collection_prices as prices
from lab_arena import collection_vault
from lab_arena import ranked_campaign
from lab_arena.collection_broker import VERSIONS
from lab_arena.collection_prices import CatalogError, endpoint_prices
from lab_arena.ranked_campaign import OPUS, SOL

SOL_ROUTES = {SOL: ranked_campaign.ALL_ROUTES[SOL]}
OPENAI_ROUTES = {SOL: "openai"}
AZURE_STAGES = ("sol_p10", "sol_p9", "sol_p8")
OPENAI_STAGES = ("sol_openai_p10", "sol_openai_p9", "sol_openai_p8")


def _catalog(safety, *, models=None):
    """A public catalog in which every endpoint of `models` reports the given safety-retention tier."""
    def read(request, timeout):
        if request.full_url.endswith("/endpoints/zdr"):
            rows = [{"model_id": m, "tag": r, "name": "Provider | " + ranked_campaign.REVISIONS.get(m, VERSIONS.get(m, m)),
                     "status": 0, "safety_retention": safety}
                    for m, r in (models or SOL_ROUTES).items()]
            return io.BytesIO(json.dumps({"data": rows}).encode())
        model = request.full_url.split("/models/")[1].removesuffix("/endpoints")
        route = (models or SOL_ROUTES)[model]
        revision = ranked_campaign.REVISIONS.get(model, VERSIONS.get(model, model))
        limits = ranked_campaign.provider_policy(model)["max_price"]
        row = {"model_id": model, "tag": route, "name": "Provider | " + revision, "status": 0,
               "provider_name": "Provider",
               "supported_parameters": ["response_format", "structured_outputs", "max_tokens", "tools", "reasoning",
                                        "reasoning_effort"],
               "pricing": {"prompt": str(limits["prompt"] / 2_000_000), "completion": str(limits["completion"] / 2_000_000)}}
        if model == ranked_campaign.ASTRA:
            row["max_completion_tokens"] = 32768
            row["pricing"]["overrides"] = [{
                "min_prompt_tokens": 272000, "prompt": "0.000016", "completion": "0.00006",
                "input_cache_read": "0.0000008", "input_cache_write": "0.00002",
            }]
        return io.BytesIO(json.dumps({"data": {"id": model, "endpoints": [row]}}).encode())
    return read


def test_only_frozen_synthetic_email_sol_may_use_safety_retention():
    from lab_arena import collection_email_rl as email
    bid = email.batch_id("sol")
    def quote(roster, tier=True, routes=SOL_ROUTES, **kwargs):
        return endpoint_prices(routes, roster=roster, open_url=_catalog(tier, models=routes), **kwargs)
    assert quote(bid)["safety_retention"] == {"roster": bid, "models": [SOL]}
    for other in (None, "sol", email.batch_id("luna"), bid + "x"):
        with pytest.raises(CatalogError, match="strict zero-retention"):
            quote(other)
    for kwargs in (dict(tier=None), dict(routes=OPENAI_ROUTES), dict(correction=True)):
        with pytest.raises(CatalogError, match="strict zero-retention"):
            quote(bid, **kwargs)


def test_the_allowlist_names_sol_on_three_panels_on_azure_and_openai_only():
    assert prices.SAFETY_RETENTION_ROSTERS == dict.fromkeys(AZURE_STAGES + OPENAI_STAGES, SOL)
    assert tuple(prices.SAFETY_RETENTION_ROSTERS) == spec.SOL_STAGES == AZURE_STAGES + OPENAI_STAGES
    # Three panels, each on exactly two routes: azure (954) and openai (December 15).
    assert {spec.SOL_PANELS[roster] for roster in spec.SOL_STAGES} == {
        ("contact-P10", "v1"), ("contact-P9", "v1"), ("heldout-P8", "v2")}
    for roster in prices.SAFETY_RETENTION_ROSTERS:
        manifest = spec.plan(roster)[0]
        assert (manifest["use"], manifest["inputs"], manifest["training"], manifest["endpoint_retention"]) == (
            "evaluation_only", "synthetic", "quarantined", "safety_retention")
        routes = OPENAI_ROUTES if roster in OPENAI_STAGES else SOL_ROUTES
        assert spec.stage_models(roster) == (SOL,) and spec.stage_routes(roster) == routes
        assert [arm["route"] for arm in manifest["arms"]] == list(routes.values())
        assert [arm["budget_microusd"] for arm in manifest["arms"]] == [300_000]
        panel = roster.removeprefix("sol_").removeprefix("openai_")
        assert spec.stage_units(roster) == spec.stage_units("opus_" + panel)
        if roster in OPENAI_STAGES:
            # The same frozen plan as the azure roster of its panel, but for the stage name and the route.
            azure = spec.plan("sol_" + panel)[0]
            assert {**manifest, "stage": None, "arms": None} == {**azure, "stage": None, "arms": None}
            assert spec.batch_id(roster) != spec.batch_id("sol_" + panel)
    # The azure rosters keep their 954 batches.
    assert [spec.batch_id(roster) for roster in AZURE_STAGES] == [
        "pool-103d44ceb5164db9907715929798a3783192fc56c56188a345607fda3ca887c3",
        "pool-f00e2fa7009f4cad753c9c3bf0b885f7c0e5ee04e537ae59bbb92e81387ccab8",
        "pool-ccaa8ebf8a38a0b23f05eb02a6022f79de987bb033693da35bbd75ee5ddf8ca8"]
    # No other stage declares itself quarantined, synthetic or safety-retained.
    for stage in spec.ALL_STAGES:
        if stage not in spec.SOL_STAGES:
            assert not set(spec.SOL_MANIFEST_FIELDS) & set(spec.plan(stage)[0])


def test_only_the_four_frozen_astra_rosters_may_use_the_named_tier(monkeypatch):
    from lab_arena import collection_base_skills
    from lab_arena.collection_governor import GovernedIntake

    assert len(collection_base_skills.ASTRA_ROSTERS) == 4
    assert {r.ID for r in collection_base_skills.ASTRA_ROSTERS} == prices.ASTRA_SAFETY_RETENTION_ROSTERS
    assert all(r.MODEL == ranked_campaign.ASTRA and r.MAX_TOKENS == 32768 for r in collection_base_skills.ASTRA_ROSTERS)
    for roster in collection_base_skills.ASTRA_ROSTERS:
        assert prices.safety_retention_allowed(roster.ID, roster.ROUTES, ranked_campaign.ASTRA)
        assert not prices.safety_retention_allowed(roster.ID, {ranked_campaign.ASTRA: "other/openai"}, ranked_campaign.ASTRA)
        assert not prices.safety_retention_allowed(roster.ID, roster.ROUTES, ranked_campaign.ASTRA, correction=True)
        table = endpoint_prices(roster.ROUTES, models=[ranked_campaign.ASTRA], roster=roster.ID,
                                open_url=_catalog(True, models=roster.ROUTES))
        assert table["safety_retention"] == {"roster": roster.ID, "models": [ranked_campaign.ASTRA]}
        expected = dict.fromkeys(broker.PRICED_COMPONENTS, "0")
        expected.update(prompt="0.000008", completion="0.00004")
        assert table["models"][ranked_campaign.ASTRA] == expected

        seen = []
        def quote(routes, *, models, roster=None, **kwargs):
            seen.append((routes, models, roster, kwargs))
            return {"models": {ranked_campaign.ASTRA: {"prompt": "0"}}}

        monkeypatch.setattr("lab_arena.collection_governor.endpoint_prices", quote)
        intake = GovernedIntake(None, None, 1, roster.ROUTES, lambda: 1)
        assert intake.prices(ranked_campaign.ASTRA, roster=roster.ID)["models"][ranked_campaign.ASTRA]["prompt"] == "0"
        assert seen == [(roster.ROUTES, [ranked_campaign.ASTRA], roster.ID, {})]

    for invalid in ("base-skills-astra-g00-a330x", "sol_p10", None):
        assert not prices.safety_retention_allowed(invalid, collection_base_skills.ASTRA_ROSTERS[0].ROUTES,
                                                   ranked_campaign.ASTRA)


def test_only_registered_sales_astra_batches_may_use_the_named_tier(monkeypatch):
    """Approved December 25 for the fictional Sales 1000 cases on OpenAI only."""
    from lab_arena.collection_sales_index import BATCHES, LATER_ARMS

    astra = ranked_campaign.ASTRA
    routes = {astra: "openai"}
    pins = LATER_ARMS[astra]
    assert prices.SALES_ASTRA_ROUTES == routes and len(pins) == 15
    assert {b for b in BATCHES if prices.sales_safety_routes(b) == routes} == pins.keys()
    for roster in pins:
        assert prices.safety_retention_allowed(roster, routes, astra)
        assert not prices.safety_retention_allowed(roster, routes, astra, correction=True)
        for other in ({astra: "azure"}, {astra: "openai/fast"}, {**routes, SOL: "openai"}):
            assert not prices.safety_retention_allowed(roster, other, astra)
        assert not prices.safety_retention_allowed(roster, OPENAI_ROUTES, SOL)
    roster = next(iter(pins))
    luna = next(iter(LATER_ARMS[ranked_campaign.LUNA]))
    table = endpoint_prices(routes, models=[astra], roster=roster, open_url=_catalog(True, models=routes))
    assert table["safety_retention"] == {"roster": roster, "models": [astra]}
    assert table["models"][astra]["completion"] == "0.00004"
    for other in (None, luna, roster + "x"):
        with pytest.raises(CatalogError, match="strict zero-retention"):
            endpoint_prices(routes, models=[astra], roster=other, open_url=_catalog(True, models=routes))
    with pytest.raises(CatalogError, match="strict zero-retention"):
        endpoint_prices(routes, models=[astra], roster=roster, open_url=_catalog(None, models=routes))

    seen = []
    monkeypatch.setattr(collection_vault, "endpoint_prices",
                        lambda r, **kw: seen.append((r, kw)) or {"models": {astra: {"prompt": "0"}}})
    collection_vault.route_prices.cache_clear()
    assert collection_vault.route_prices(astra, "openai", 1, roster=roster, scorecard=True) == {"prompt": "0"}
    assert seen == [(routes, {"models": [astra], "roster": roster})]
    for args, kwargs in (((astra, "azure", 1), {}), ((SOL, "openai", 1), {}), ((astra, "openai", 1), {"standing": True})):
        with pytest.raises(ValueError, match="invalid_route"):
            collection_vault.route_prices(*args, roster=roster, **kwargs)
    collection_vault.route_prices.cache_clear()


# December 28, independent of all Sales 1000 approvals and the implementation registry.
DECISION_1252 = "pool-0b62f29ac5bbbd32e514cec6d1f20b0433a73e140898891f9d4207a8f29d450a"


def test_only_registered_sales_sol_batches_may_use_the_named_tier(monkeypatch):
    """Approved December 25, separately from Astra, for the fictional Sales 1000 cases on OpenAI only."""
    from lab_arena.collection_sales_index import BATCHES, LATER_ARMS

    astra = ranked_campaign.ASTRA
    pins = LATER_ARMS[SOL]
    assert prices.SALES_SOL_ROUTES == OPENAI_ROUTES == {SOL: "openai"} and len(pins) == 15
    assert {b for b in BATCHES if prices.sales_safety_routes(b) == OPENAI_ROUTES} == pins.keys()
    # Only the original four arms and the separately approved 1252 batch may use this tier.
    named = (SOL, astra, ranked_campaign.OPUS_56, ranked_campaign.FABLE)
    legacy = {b for m in named for b in LATER_ARMS[m]}
    assert DECISION_1252 not in legacy
    assert {b for b in BATCHES if prices.sales_safety_routes(b)} == legacy | {DECISION_1252}
    for roster in pins:
        assert prices.safety_retention_allowed(roster, OPENAI_ROUTES, SOL)
        assert not prices.safety_retention_allowed(roster, OPENAI_ROUTES, SOL, correction=True)
        for other in (SOL_ROUTES, {SOL: "openai/fast"}, {**OPENAI_ROUTES, astra: "openai"}):
            assert not prices.safety_retention_allowed(roster, other, SOL)
        assert not prices.safety_retention_allowed(roster, {astra: "openai"}, astra)
    roster = next(iter(pins))
    table = endpoint_prices(OPENAI_ROUTES, models=[SOL], roster=roster, open_url=_catalog(True, models=OPENAI_ROUTES))
    assert table["safety_retention"] == {"roster": roster, "models": [SOL]}
    for other in (None, next(iter(LATER_ARMS[astra])), next(iter(LATER_ARMS[ranked_campaign.LUNA])), roster + "x"):
        with pytest.raises(CatalogError, match="strict zero-retention"):
            endpoint_prices(OPENAI_ROUTES, models=[SOL], roster=other, open_url=_catalog(True, models=OPENAI_ROUTES))
    with pytest.raises(CatalogError, match="strict zero-retention"):
        endpoint_prices(OPENAI_ROUTES, models=[SOL], roster=roster, open_url=_catalog(None, models=OPENAI_ROUTES))

    seen = []
    monkeypatch.setattr(collection_vault, "endpoint_prices",
                        lambda r, **kw: seen.append((r, kw)) or {"models": {SOL: {"prompt": "0"}}})
    collection_vault.route_prices.cache_clear()
    assert collection_vault.route_prices(SOL, "openai", 1, roster=roster, scorecard=True) == {"prompt": "0"}
    assert seen == [(OPENAI_ROUTES, {"models": [SOL], "roster": roster})]
    for args, kwargs in (((SOL, "azure", 1), {}), ((astra, "openai", 1), {}), ((SOL, "openai", 1), {"standing": True})):
        with pytest.raises(ValueError, match="invalid_route"):
            collection_vault.route_prices(*args, roster=roster, **kwargs)
    collection_vault.route_prices.cache_clear()


@pytest.mark.parametrize("model", [ranked_campaign.OPUS_56, ranked_campaign.FABLE])
def test_only_registered_sales_batches_may_use_a_model_no_provider_lists_as_zero_retention(monkeypatch, model):
    """Keep the December 25 arms intact and require a distinct December 28 Opus batch."""
    from lab_arena.collection_sales_index import BATCHES, LATER_ARMS

    google = "google-vertex/global"
    routes = {model: google}
    other_model, = {ranked_campaign.OPUS_56, ranked_campaign.FABLE} - {model}
    # The vault names no model, so this list is the whole approval. Extend it only with a new approval.
    assert ranked_campaign.SALES_RETAINED_ROUTES == (
        {ranked_campaign.OPUS_56: google}, {ranked_campaign.FABLE: google})
    pins = LATER_ARMS[model]
    assert len(pins) == 15
    approved = set(pins) | ({DECISION_1252} if model == ranked_campaign.OPUS_56 else set())
    assert {b for b in BATCHES if prices.sales_safety_routes(b) == routes} == approved
    for roster in approved:
        assert prices.safety_retention_allowed(roster, routes, model)
        assert not prices.safety_retention_allowed(roster, routes, model, correction=True)
        for wrong in ({model: "anthropic"}, {model: "azure"}, {**routes, other_model: google}):
            assert not prices.safety_retention_allowed(roster, wrong, model)
        assert not prices.safety_retention_allowed(roster, {other_model: google}, other_model)
    roster = next(iter(pins))

    prompt, completion, day = {ranked_campaign.OPUS_56: (4, 20, "20261221"), ranked_campaign.FABLE: (8, 40, "20261109")}[model]
    assert ranked_campaign.max_price(model) == {"prompt": prompt, "completion": completion, "request": 0}

    def unlisted(tag=google, revision=f"{model}-{day}", effort=("reasoning", "reasoning_effort"), **pricing):
        """Today's public catalog: the endpoint is live, and the zero-retention list does not name it."""
        row = {"tag": tag, "status": 0, "model_id": model, "name": "Google | " + revision, "provider_name": "Google",
               "max_completion_tokens": 128000,
               "supported_parameters": [*effort, "max_tokens", "response_format", "structured_outputs"],
               "pricing": {"prompt": str(prompt / 1e6), "completion": str(completion / 1e6), **pricing}}

        def read(request, timeout):
            data = [] if request.full_url.endswith("/endpoints/zdr") else {"id": model, "endpoints": [row]}
            return io.BytesIO(json.dumps({"data": data}).encode())
        return read

    table = endpoint_prices(routes, models=[model], roster=roster, open_url=unlisted())
    assert table["safety_retention"] == {"roster": roster, "models": [model]}
    if model == ranked_campaign.OPUS_56:
        result = endpoint_prices(routes, models=[model], roster=DECISION_1252, open_url=unlisted())
        assert result["safety_retention"] == {"roster": DECISION_1252, "models": [model]}
        for wrong in (unlisted(tag="google-vertex"), unlisted(revision=model + "-20270101"),
                      unlisted(effort=("reasoning",)), unlisted(completion="0.001")):
            with pytest.raises(CatalogError):
                endpoint_prices(routes, models=[model], roster=DECISION_1252, open_url=wrong)
    for wrong in (None, next(iter(LATER_ARMS[other_model])), next(iter(LATER_ARMS[SOL])), roster + "x"):
        with pytest.raises(CatalogError, match="strict zero-retention"):
            endpoint_prices(routes, models=[model], roster=wrong, open_url=unlisted())
    for wrong in (unlisted(tag="anthropic"), unlisted(revision=model + "-20270101"), unlisted(prompt="0.001")):
        with pytest.raises(CatalogError):
            endpoint_prices(routes, models=[model], roster=roster, open_url=wrong)
    if model == ranked_campaign.FABLE:
        with pytest.raises(CatalogError):  # Fable asks for low effort, so the route must accept it.
            endpoint_prices(routes, models=[model], roster=roster, open_url=unlisted(effort=("reasoning",)))
    # Sol and Astra still need their route listed: the missing-row rule covers only these two models.
    with pytest.raises(CatalogError, match="strict zero-retention"):
        prices._pinned_endpoint(model, google, ranked_campaign.REVISIONS[model], {}, unlisted())
    with pytest.raises(KeyError):
        ranked_campaign.provider_policy(model)

    seen = []
    monkeypatch.setattr(collection_vault, "endpoint_prices",
                        lambda r, **kw: seen.append((r, kw)) or {"models": {model: {"prompt": "0"}}})
    collection_vault.route_prices.cache_clear()
    assert collection_vault.route_prices(model, google, 1, roster=roster, scorecard=True) == {"prompt": "0"}
    assert seen == [(routes, {"models": [model], "roster": roster})]
    for args, kwargs in (((model, "anthropic", 1), {}), ((other_model, google, 1), {}), ((model, google, 1), {"standing": True})):
        with pytest.raises(ValueError, match="invalid_route"):
            collection_vault.route_prices(*args, roster=roster, **kwargs)
    collection_vault.route_prices.cache_clear()


@pytest.mark.parametrize("roster", spec.SOL_STAGES)
def test_the_allowance_admits_sols_safety_retention_endpoint_on_its_rosters(roster):
    routes = spec.stage_routes(roster)
    table = endpoint_prices(routes, models=[SOL], roster=roster, open_url=_catalog(True, models=routes))
    assert SOL in table["models"] and table["safety_retention"] == {"roster": roster, "models": [SOL]}
    # A strict endpoint still prices too, and still reports the allowance.
    assert SOL in endpoint_prices(routes, models=[SOL], roster=roster,
                                  open_url=_catalog(False, models=routes))["models"]


OTHER_ROSTERS = sorted(set(spec.ALL_STAGES) - set(spec.SOL_STAGES)) + [
    None, "", "sol_p7", "sol_p11", "SOL_P10", "sol_p10 ", "sol_openai_p7", "sol_openai_p11", "sol_openai",
    "openai_p10", "sol_openai_p10 ", "funding", "training", "correction", "standing",
    "customer", "email_sol", "gtm_opus_sol", "ranked_sol_sonnet", ("sol_p10",), ("sol_openai_p10",), 10]


@pytest.mark.parametrize("routes", [SOL_ROUTES, OPENAI_ROUTES], ids=["azure", "openai"])
@pytest.mark.parametrize("roster", OTHER_ROSTERS, ids=repr)
def test_every_other_roster_still_refuses_sols_safety_retention_endpoint(roster, routes):
    with pytest.raises(CatalogError, match="strict zero-retention") as error:
        endpoint_prices(routes, models=[SOL], roster=roster, open_url=_catalog(True, models=routes))
    assert error.value.code == "strict_retention_unavailable"
    assert prices.safety_retention_allowed(roster, routes, SOL) is False


@pytest.mark.parametrize("roster", spec.SOL_STAGES)
@pytest.mark.parametrize("safety", [None, "true", "false", 1, "unknown"])
def test_an_unknown_tier_still_refuses_even_on_an_allowed_roster(roster, safety):
    routes = spec.stage_routes(roster)
    with pytest.raises(CatalogError, match="strict zero-retention") as error:
        endpoint_prices(routes, models=[SOL], roster=roster, open_url=_catalog(safety, models=routes))
    assert error.value.code == "strict_retention_unavailable"


@pytest.mark.parametrize("roster", spec.SOL_STAGES)
def test_the_allowance_needs_its_own_routes_model_and_no_correction(roster):
    opus = {OPUS: ranked_campaign.ALL_ROUTES[OPUS]}
    own = spec.stage_routes(roster)
    other = OPENAI_ROUTES if own == SOL_ROUTES else SOL_ROUTES
    for routes, model, kwargs in (
            ({**own, **opus}, SOL, {}),                    # a roster's routes plus another model's
            (other, SOL, {}),                              # the other allowed Sol route, on the wrong roster
            ({SOL: "openai/fast"}, SOL, {}),               # any other Sol route
            ({SOL: "openai/ultrafast"}, SOL, {}),
            ({SOL: "google-vertex/global"}, SOL, {}),
            ({SOL: "amazon-bedrock/global"}, SOL, {}),
            (ranked_campaign.GTM_OPUS_SOL_ROUTES, SOL, {}),
            (own, SOL, {"correction": True}),              # a training (correction) price
            (opus, OPUS, {})):                             # another model on an allowed name
        assert prices.safety_retention_allowed(roster, routes, model, **kwargs) is False
        # A route set outside the frozen evaluation sets fails before pricing; the rest fail strict retention.
        with pytest.raises((CatalogError, ValueError)):
            endpoint_prices(routes, models=[model], roster=roster, open_url=_catalog(True, models=routes), **kwargs)


@pytest.mark.parametrize("field,value", [("use", "training"), ("inputs", "customer"), ("inputs", "real"),
                                         ("training", "allowed"), ("endpoint_retention", None), ("mode", "dry")])
def test_a_roster_whose_manifest_is_not_evaluation_only_synthetic_and_quarantined_refuses(monkeypatch, field, value):
    real_plan = spec.plan

    def plan(stage="price_check"):
        manifest, batch, slots = real_plan(stage)
        return {**manifest, field: value}, batch, slots

    monkeypatch.setattr(spec, "plan", plan)
    assert prices.safety_retention_allowed("sol_p10", SOL_ROUTES, SOL) is False
    with pytest.raises(CatalogError, match="strict zero-retention"):
        endpoint_prices(SOL_ROUTES, models=[SOL], roster="sol_p10", open_url=_catalog(True))


def test_sols_openai_route_without_an_allowed_roster_stays_strict():
    # The openai route set is a frozen evaluation route set now, but pricing it with no roster (any Sol
    # lane outside the three panels) still needs a strict zero-retention endpoint.
    assert OPENAI_ROUTES in ranked_campaign.EVALUATION_ROUTE_SETS
    assert ranked_campaign.ALL_ROUTES[SOL] == "azure"
    for kwargs in ({}, {"correction": True}):
        with pytest.raises(CatalogError, match="strict zero-retention"):
            endpoint_prices(OPENAI_ROUTES, models=[SOL], open_url=_catalog(True, models=OPENAI_ROUTES), **kwargs)


def test_only_sols_p_panel_requests_name_openai():
    from lab_arena import p_panel_campaign as campaign
    assert campaign.DEFAULT_ROUTE_OVERRIDES == {SOL: "openai"}
    assert campaign.route(SOL) == "openai" and campaign.provider_policy(SOL)["only"] == ["openai"]
    for model in campaign.DEFAULT_MODELS:
        if model != SOL:
            assert campaign.provider_policy(model) == ranked_campaign.provider_policy(model)
    # The azure rosters' stored rows still replay on azure; no other route replays.
    assert campaign.provider_policy(SOL, frozen_route="azure")["only"] == ["azure"]
    with pytest.raises(campaign.PPanelCampaignError):
        campaign.provider_policy(SOL, frozen_route="openai/fast")
    # The gateway binds a Sol request to its panel's openai roster only; the azure rosters are retired.
    for panel, protocol, unit_of in (("p10", "v1", "contact-P10"), ("p9", "v1", "contact-P9"),
                                     ("p8", "v2", "heldout-P8")):
        unit = spec.stage_units("sol_openai_" + panel)[5]
        assert spec.protocol_stage(protocol, SOL, unit) == "sol_openai_" + panel
        assert "sol_" + panel in spec.RETIRED_STAGES and "sol_" + panel not in spec.NAMED_STAGES
        assert not worker.stage_runnable("sol_" + panel) and worker.stage_runnable("sol_openai_" + panel)


def test_the_vault_prices_a_roster_only_on_its_own_route_and_never_standing(monkeypatch):
    seen = []
    monkeypatch.setattr(collection_vault, "endpoint_prices",
                        lambda routes, **kw: seen.append((routes, kw)) or {"models": {SOL: {"prompt": "0"}}})
    collection_vault.route_prices.cache_clear()
    assert collection_vault.route_prices(SOL, "azure", 1, roster="sol_p9") == {"prompt": "0"}
    assert seen == [(SOL_ROUTES, {"models": [SOL], "roster": "sol_p9"})]
    for kwargs in ({"roster": "sol_p9", "standing": True}, {"roster": "sol_p9", "correction": True}):
        with pytest.raises(ValueError, match="invalid_route"):
            collection_vault.route_prices(SOL, "azure", 2, **kwargs)
    with pytest.raises(ValueError, match="invalid_route"):
        collection_vault.route_prices(SOL, "openai", 3, roster="sol_p9")
    seen.clear()
    assert collection_vault.route_prices(SOL, "openai", 4, roster="sol_openai_p9") == {"prompt": "0"}
    assert seen == [(OPENAI_ROUTES, {"models": [SOL], "roster": "sol_openai_p9"})]
    for route in ("azure", "openai/fast"):
        with pytest.raises(ValueError, match="invalid_route"):
            collection_vault.route_prices(SOL, route, 5, roster="sol_openai_p9")
    collection_vault.route_prices.cache_clear()


@pytest.mark.parametrize("roster", collection_base_skills.ASTRA_ROSTERS)
def test_the_vault_prices_astra_only_on_its_frozen_roster_route(monkeypatch, roster):
    seen = []
    monkeypatch.setattr(collection_vault, "endpoint_prices",
                        lambda routes, **kw: seen.append((routes, kw)) or {"models": {ranked_campaign.ASTRA: {"prompt": "0"}}})
    collection_vault.route_prices.cache_clear()
    try:
        assert collection_vault.route_prices(ranked_campaign.ASTRA, "openai", 1, roster=roster.ID) == {"prompt": "0"}
        assert seen == [(roster.ROUTES, {"models": [ranked_campaign.ASTRA], "roster": roster.ID})]
        with pytest.raises(ValueError, match="invalid_route"):
            collection_vault.route_prices(ranked_campaign.ASTRA, "other/openai", 2, roster=roster.ID)
    finally:
        collection_vault.route_prices.cache_clear()


def test_the_worker_prices_only_a_sol_roster_under_its_name():
    # A retired azure roster is never claimed, so it is never priced.
    for stage, expected in (("sol_openai_p8", [{"roster": "sol_openai_p8"}]), ("opus_p8", [{}]), ("sol_p8", [])):
        calls = []

        class Intake:
            @staticmethod
            def claim_pool(experiment, commit, *, expected_model="*"):
                return {"model": spec.stage_models(stage)[0]} if expected_model is None else None

        def pricing(model, **kwargs):
            calls.append(kwargs)
            return {}

        experiment = SimpleNamespace(raw={"stage": stage})
        assert worker.execute(experiment, None, Intake, None, None, None, pricing, None, None) == 0
        assert calls == expected


@pytest.mark.parametrize("stage", ["sol_p10", "sol_openai_p10", "opus_p10"])
def test_sol_report_rows_say_safety_retention_was_in_effect(stage):
    report = worker.report_jobs(None, [], None, stage)
    sol = stage in spec.SOL_STAGES
    assert len(report["rows"]) == 200 and report["use"] == "evaluation_only"
    assert all((row.get("safety_retention") == "in_effect") == sol for row in report["rows"])
    # Each Sol row names the route its roster ran on.
    assert all(row.get("route") == (spec.stage_routes(stage)[SOL] if sol else None) for row in report["rows"])
    assert ("safety_retention" in report) == sol and ("safety_retention" in worker.blinded_summary(report)) == sol
    if sol:
        assert report["safety_retention"] == {"in_effect": True, "inputs": "synthetic", "training": "quarantined"}


@pytest.mark.parametrize("stage", spec.SOL_STAGES)
def test_no_sol_roster_can_be_exported_to_a_training_store(stage):
    from lab_arena.collection_experiment_export import write_dataset
    manifest = spec.plan(stage)[0]
    for raw in (manifest, {**manifest, "use": "anything"}):
        with pytest.raises(ValueError, match="training dataset"):
            write_dataset(SimpleNamespace(raw=raw, batch_id=spec.batch_id(stage)), None, None, None)


def _sol_openai_migration():
    from pathlib import Path
    found = sorted(Path(__file__).resolve().parents[2].glob("scripts/[0-9]*-p-panel-sol-openai-safety-retention-route.sql"))
    assert len(found) == 1
    return found[0].read_text(encoding="utf-8")


def test_the_openai_migration_registers_only_the_three_sol_openai_rosters_and_disables_every_azure_approval():
    import re
    from scripts.collection_p_panel import preview

    sql = _sol_openai_migration()
    names = dict(re.findall(r"^ (\w+) constant text:='([^']*)';$", sql, re.M))
    for stage in OPENAI_STAGES:
        assert names["pp_" + stage] == spec.batch_id(stage)
        units = re.search(rf"^ u_{stage} constant jsonb:='(.*?)'::jsonb;$", sql, re.M | re.S)[1]
        assert json.loads(units) == [slot[2] for slot in spec.plan(stage)[2]]
        assert re.search(rf"^  \(pp_{stage},u_{stage},pp_sol_{stage[11:]},'[^']+'\)", sql, re.M)
    # Sol alone, on openai, at the azure rosters' 300,000 micro-USD cap; nothing else is registered.
    assert names["sol"] == SOL and sql.count("INSERT INTO public.collection_evaluation_rosters") == 1
    assert "pp_routes:=jsonb_build_object(sol,'openai');" in sql and "pp_caps:=jsonb_build_object(sol,300000);" in sql
    assert re.findall(r"^  \(pp_(\w+),u_", sql, re.M) == list(OPENAI_STAGES)
    assert "CREATE OR REPLACE FUNCTION" not in sql and "DELETE FROM" not in sql.upper() and "TRUNCATE" not in sql.upper()
    # One canary per panel (slots 0 and 1, which the canary gate fixes), each saying safety retention.
    approvals = sql.split("INSERT INTO arena_ops.approved_scopes", 1)[1].split("ON CONFLICT", 1)[0]
    assert approvals.count("SN71 P-panel GPT-6.2-Sol openai route") == 3 == approvals.count("safety retention in effect")
    for stage in OPENAI_STAGES:
        _, summary = preview(stage, "canary")
        assert (summary["selected_slots"], summary["maximum_inference_microusd"]) == (2, 600_000)
        assert f"('{summary['scope_sha256']}',2,600000::bigint)" in sql
    # Every azure Sol approval is disabled by exact digest, never deleted, and only those.
    update = sql.split("UPDATE arena_ops.approved_scopes SET enabled=false", 1)[1].split(";", 1)[0]
    assert sql.count("UPDATE ") == 1
    digests = re.findall(r"'([0-9a-f]{64})'", update)
    expected = [preview(stage, scope)[1]["scope_sha256"] for stage in AZURE_STAGES
                for scope in ("canary", "slots:2-52", "slots:52-102", "slots:102-152", "slots:152-200")]
    assert digests == expected and len(set(digests)) == 15


def test_the_openai_migration_chains_onto_the_previous_roster_migration():
    import re
    from pathlib import Path

    sql = _sol_openai_migration()
    scripts = Path(__file__).resolve().parents[2] / "scripts"
    number = int(re.search(r"'migration (\d+) requires migration (\d+)'", sql)[2])
    (pred,) = scripts.glob(f"{number}-*.sql")
    pred = pred.read_text(encoding="utf-8")

    def names(text, which):
        return re.findall(r"quote_literal\(pp_(\w+)\)", re.search(rf"^ {which} text:=(.*);$", text, re.M)[1])

    def multi(text, var):
        found = re.search(rf"^ {var}:=format\('CASE WHEN total IN \(96,160,200,600\) AND b\.batch_id NOT IN "
                          rf"\(((?:%L,?)+)\) THEN 1',\s*([^;]+)\);", text, re.M)
        listed = [n.strip() for n in found[2].replace("\n", "").split(",")]
        assert found[1].count("%L") == len(listed)
        return listed

    # 972's marker is its predecessor's extended list; it appends exactly the three openai rosters.
    assert names(sql, "marker") == names(pred, "extended")
    assert names(sql, "extended") == names(pred, "extended") + list(OPENAI_STAGES)
    assert multi(sql, f"multi_turn_{number}") == multi(pred, "multi_turn")
    assert multi(sql, "multi_turn") == multi(pred, "multi_turn") + ["pp_" + stage for stage in OPENAI_STAGES]
