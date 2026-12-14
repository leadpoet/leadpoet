"""The named safety-retention allowance: GPT-6.2 Sol on sol_p10, sol_p9 and sol_p8 only.

Strict zero-data-retention stays the default. These three evaluation-only P-panel rosters, whose
inputs are made-up cases and which are quarantined from training, may price Sol's endpoint whose tier
reports safety retention. Every other roster (funding, training, correction, other evaluation
rosters, anything with real or customer inputs) and every unknown tier still refuses it.
collection_price_test.test_safety_retention_or_unknown_tier_cannot_admit_a_funding_job is unchanged.
"""

import io
import json
from types import SimpleNamespace

import pytest

from lab_arena import collection_p_panel_spec as spec
from lab_arena import collection_p_panel_worker as worker
from lab_arena import collection_prices as prices
from lab_arena import collection_vault
from lab_arena import ranked_campaign
from lab_arena.collection_broker import VERSIONS
from lab_arena.collection_prices import CatalogError, endpoint_prices
from lab_arena.ranked_campaign import OPUS, SOL

SOL_ROUTES = {SOL: ranked_campaign.ALL_ROUTES[SOL]}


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
               "supported_parameters": ["response_format", "structured_outputs", "max_tokens", "tools", "reasoning"],
               "pricing": {"prompt": str(limits["prompt"] / 2_000_000), "completion": str(limits["completion"] / 2_000_000)}}
        return io.BytesIO(json.dumps({"data": {"id": model, "endpoints": [row]}}).encode())
    return read


def test_the_allowlist_names_exactly_three_evaluation_only_synthetic_quarantined_rosters():
    assert prices.SAFETY_RETENTION_ROSTERS == {"sol_p10": SOL, "sol_p9": SOL, "sol_p8": SOL}
    assert tuple(prices.SAFETY_RETENTION_ROSTERS) == spec.SOL_STAGES
    for roster in prices.SAFETY_RETENTION_ROSTERS:
        manifest = spec.plan(roster)[0]
        assert (manifest["use"], manifest["inputs"], manifest["training"], manifest["endpoint_retention"]) == (
            "evaluation_only", "synthetic", "quarantined", "safety_retention")
        assert spec.stage_models(roster) == (SOL,) and spec.stage_routes(roster) == SOL_ROUTES
        assert [arm["budget_microusd"] for arm in manifest["arms"]] == [300_000]
        assert spec.stage_units(roster) == spec.stage_units("opus_" + roster.removeprefix("sol_"))
    # No other stage declares itself quarantined, synthetic or safety-retained.
    for stage in spec.ALL_STAGES:
        if stage not in spec.SOL_STAGES:
            assert not set(spec.SOL_MANIFEST_FIELDS) & set(spec.plan(stage)[0])


@pytest.mark.parametrize("roster", spec.SOL_STAGES)
def test_the_allowance_admits_sols_safety_retention_endpoint_on_its_three_rosters(roster):
    table = endpoint_prices(SOL_ROUTES, models=[SOL], roster=roster, open_url=_catalog(True))
    assert SOL in table["models"] and table["safety_retention"] == {"roster": roster, "models": [SOL]}
    # A strict endpoint still prices too, and still reports the allowance.
    assert SOL in endpoint_prices(SOL_ROUTES, models=[SOL], roster=roster, open_url=_catalog(False))["models"]


OTHER_ROSTERS = sorted(set(spec.ALL_STAGES) - set(spec.SOL_STAGES)) + [
    None, "", "sol_p7", "sol_p11", "SOL_P10", "sol_p10 ", "funding", "training", "correction", "standing",
    "customer", "email_sol", "gtm_opus_sol", "ranked_sol_sonnet", ("sol_p10",), 10]


@pytest.mark.parametrize("roster", OTHER_ROSTERS, ids=repr)
def test_every_other_roster_still_refuses_sols_safety_retention_endpoint(roster):
    with pytest.raises(CatalogError, match="strict zero-retention") as error:
        endpoint_prices(SOL_ROUTES, models=[SOL], roster=roster, open_url=_catalog(True))
    assert error.value.code == "strict_retention_unavailable"
    assert prices.safety_retention_allowed(roster, SOL_ROUTES, SOL) is False


@pytest.mark.parametrize("roster", spec.SOL_STAGES)
@pytest.mark.parametrize("safety", [None, "true", "false", 1, "unknown"])
def test_an_unknown_tier_still_refuses_even_on_an_allowed_roster(roster, safety):
    with pytest.raises(CatalogError, match="strict zero-retention") as error:
        endpoint_prices(SOL_ROUTES, models=[SOL], roster=roster, open_url=_catalog(safety))
    assert error.value.code == "strict_retention_unavailable"


@pytest.mark.parametrize("roster", spec.SOL_STAGES)
def test_the_allowance_needs_its_own_routes_model_and_no_correction(roster):
    opus = {OPUS: ranked_campaign.ALL_ROUTES[OPUS]}
    for routes, model, kwargs in (
            ({**SOL_ROUTES, **opus}, SOL, {}),             # a roster's routes plus another model's
            ({SOL: "openai"}, SOL, {}),                    # another Sol route
            (ranked_campaign.GTM_OPUS_SOL_ROUTES, SOL, {}),
            (SOL_ROUTES, SOL, {"correction": True}),       # a training (correction) price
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
    collection_vault.route_prices.cache_clear()


def test_the_worker_prices_only_a_sol_roster_under_its_name():
    for stage, expected in (("sol_p8", {"roster": "sol_p8"}), ("opus_p8", {})):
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
        assert calls == [expected]


@pytest.mark.parametrize("stage", ["sol_p10", "opus_p10"])
def test_sol_report_rows_say_safety_retention_was_in_effect(stage):
    report = worker.report_jobs(None, [], None, stage)
    sol = stage in spec.SOL_STAGES
    assert len(report["rows"]) == 200 and report["use"] == "evaluation_only"
    assert all((row.get("safety_retention") == "in_effect") == sol for row in report["rows"])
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
