"""Standing collection keeps its own catalog checks when an evaluation roster pins the same route.

Evaluation rosters pin several standing generators on their standing routes. The
vault then priced ordinary standing calls through the evaluation path, so a
structured-output or tariff change on that route would have refused every
ordinary call for the model. Evaluation and ICP calls keep their stricter path.
"""

from decimal import Decimal
import io
import json

import pytest

from lab_arena import collection_prices, collection_vault, ranked_campaign
from lab_arena.collection_intake import GENERATOR_ROUTES

# Every standing generator whose standing route is also an evaluation route.
SHARED = sorted(m for m, pin in GENERATOR_ROUTES.items() if ranked_campaign.ALL_ROUTES.get(m) == pin.tag)


def catalog(model, *, structured, factor):
    """The public catalog for one endpoint; factor scales its tariff against the evaluation ceiling."""
    pin = GENERATOR_ROUTES[model]
    limits = ranked_campaign.provider_policy(model)["max_price"]
    supported = ["max_tokens", "reasoning", "tools"]
    if structured:
        supported = sorted(set(supported) | ranked_campaign.REQUIRED_PARAMETERS)
    row = dict(model_id=model, tag=pin.tag, name="Provider | " + pin.revision, status=0,
               safety_retention=False, quantization="fp8", provider_name="Provider " + pin.tag,
               supported_parameters=supported,
               pricing={"prompt": str(limits["prompt"] * factor / 1e6),
                        "completion": str(limits["completion"] * factor / 1e6)})

    def open_url(request, timeout):
        url = request.full_url
        if url.endswith("/endpoints/zdr"):
            return io.BytesIO(json.dumps({"data": [row]}).encode())
        assert url.endswith("/models/" + model + "/endpoints"), url
        return io.BytesIO(json.dumps({"data": {"id": model, "endpoints": [row]}}).encode())

    return open_url


def test_the_shared_routes_are_the_standing_generators():
    # When this list changes, the separation below still has to hold for each model.
    assert SHARED and set(SHARED) <= set(GENERATOR_ROUTES)


@pytest.mark.parametrize("model", SHARED)
@pytest.mark.parametrize("change", ["no_structured_output", "tariff_above_evaluation_ceiling"])
def test_evaluation_only_catalog_change_does_not_refuse_standing_calls(monkeypatch, model, change):
    structured, factor = (False, 0.5) if change == "no_structured_output" else (True, 1.5)
    monkeypatch.setattr(collection_prices.broker, "_DIRECT_URLOPEN", catalog(model, structured=structured, factor=factor))
    collection_vault.route_prices.cache_clear()
    tag = GENERATOR_ROUTES[model].tag
    limits = ranked_campaign.provider_policy(model)["max_price"]
    try:
        # A standing call reads the endpoint's published tariff, as before the rosters shared its route.
        standing = collection_vault.route_prices(model, tag, 1, standing=True)
        assert Decimal(standing["prompt"]) == Decimal(str(limits["prompt"] * factor / 1e6))
        # The evaluation path still refuses the same endpoint.
        with pytest.raises(collection_prices.CatalogError) as refused:
            collection_vault.route_prices(model, tag, 1)
        assert refused.value.code == "configured_endpoint_unavailable"
    finally:
        collection_vault.route_prices.cache_clear()


@pytest.mark.parametrize("model", SHARED)
def test_evaluation_calls_still_reserve_the_frozen_ceiling(monkeypatch, model):
    monkeypatch.setattr(collection_prices.broker, "_DIRECT_URLOPEN", catalog(model, structured=True, factor=0.5))
    collection_vault.route_prices.cache_clear()
    tag = GENERATOR_ROUTES[model].tag
    limits = ranked_campaign.provider_policy(model)["max_price"]
    try:
        evaluation = collection_vault.route_prices(model, tag, 1)
        assert Decimal(evaluation["prompt"]) == Decimal(str(limits["prompt"])) / 1_000_000
        standing = collection_vault.route_prices(model, tag, 1, standing=True)
        assert Decimal(standing["prompt"]) == Decimal(str(limits["prompt"] * 0.5 / 1e6))
    finally:
        collection_vault.route_prices.cache_clear()
