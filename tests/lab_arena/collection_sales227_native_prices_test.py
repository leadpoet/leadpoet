"""Pinned native routes and price reservations for the synthetic Sales 1000 #227 panel."""

import io
import json

import pytest

from lab_arena import collection_prices, ranked_campaign as ranked


TERRA = ranked.TERRA_61
GLM52 = ranked.GLM_52
ROUTES = (ranked.SALES_227_TERRA_ROUTES, ranked.SALES_227_GLM52_ROUTES)
PARAMETERS = ["response_format", "structured_outputs", "max_tokens"]


def endpoint_for(model):
    if model == TERRA:
        return {
            "model_id": model,
            "tag": "azure",
            "name": "Azure | openai/gpt-6.1-terra-20261026",
            "provider_name": "Azure",
            "status": 0,
            "service_tier": None,
            "max_completion_tokens": 128_000,
            "supported_parameters": [
                "reasoning", "max_completion_tokens", "response_format", "structured_outputs", "tools",
            ],
            "native_tools": {"openrouter:web_search": {"type": "web_search"}},
            "pricing": {
                "prompt": "0.000001",
                "completion": "0.000005",
                "web_search": "0.01",
                "input_cache_read": "0.00000005",
                "input_cache_write": "0.00000125",
                "discount": 0,
                "overrides": ranked.SALES_227_TERRA_CONTEXT_TIER,
            },
        }
    return {
        "model_id": model,
        "tag": "baseten/fp8",
        "name": "BaseTen | z-ai/glm-5.2-20260616",
        "provider_name": "BaseTen",
        "status": 0,
        "service_tier": None,
        "quantization": "fp8",
        "max_completion_tokens": 262_144,
        "supported_parameters": ["max_tokens", "response_format", "structured_outputs", "tools"],
        "native_tools": {},
        "pricing": {
            "prompt": "0.0000014",
            "completion": "0.0000044",
            "input_cache_read": "0.00000014",
            "discount": 0,
        },
    }


def public_catalog(endpoints, *, safety_retention=False, status=0):
    def open_url(request, timeout):
        url = request.full_url
        if url.endswith("/endpoints/zdr"):
            rows = [
                {
                    "model_id": model,
                    "tag": endpoint["tag"],
                    "name": endpoint["name"],
                    "status": status,
                    "safety_retention": safety_retention,
                }
                for model, endpoint in endpoints.items()
            ]
            return io.BytesIO(json.dumps({"data": rows}).encode())
        model = url.removeprefix("https://openrouter.ai/api/v1/models/").removesuffix("/endpoints")
        endpoint = endpoints[model]
        return io.BytesIO(json.dumps({"data": {"id": model, "endpoints": [endpoint]}}).encode())

    return open_url


def test_panel_routes_are_singleton_only_and_provider_policies_are_locked():
    assert ROUTES == (ranked.SALES_227_TERRA_ROUTES, ranked.SALES_227_GLM52_ROUTES)
    assert all(route in ranked.EVALUATION_ROUTE_SETS for route in ROUTES)
    assert ranked.SALES_227_ROUTES not in ranked.EVALUATION_ROUTE_SETS
    assert ranked.REVISIONS[TERRA] == "openai/gpt-6.1-terra-20261026"
    assert ranked.REVISIONS[GLM52] == "z-ai/glm-5.2-20260616"
    assert ranked.SALES_227_MAX_INPUT_TOKENS == {TERRA: 6_144, GLM52: 6_144}
    assert ranked.SALES_227_MAX_OUTPUT_TOKENS == {TERRA: 3_584, GLM52: 4_096}
    assert ranked.SALES_227_CAPS_MICROUSD == {TERRA: 27_000, GLM52: 27_000}
    assert 6_144 * 1.25 + 3_584 * 5.0 <= ranked.SALES_227_CAPS_MICROUSD[TERRA]
    assert 6_144 * 1.4 + 4_096 * 4.4 <= ranked.SALES_227_CAPS_MICROUSD[GLM52]

    terra = ranked.provider_policy(TERRA)
    glm = ranked.provider_policy(GLM52)
    assert terra == {
        "only": ["azure"], "zdr": True, "data_collection": "deny", "allow_fallbacks": False,
        "require_parameters": True, "max_price": {"prompt": 1.25, "completion": 5.0, "request": 0},
    }
    assert glm == {
        "only": ["baseten/fp8"], "zdr": True, "data_collection": "deny", "allow_fallbacks": False,
        "require_parameters": True, "max_price": {"prompt": 1.4, "completion": 4.4, "request": 0},
    }
    assert all("tools" not in policy and "service_tier" not in policy for policy in (terra, glm))
    with pytest.raises(ValueError, match="unregistered ranked provider route"):
        ranked.provider_policy(TERRA, "openai")


def test_catalog_validation_pins_precision_tier_and_effective_input_ceiling():
    terra = endpoint_for(TERRA)
    glm = endpoint_for(GLM52)
    ranked.validate_catalog(TERRA, terra, "azure")
    ranked.validate_catalog(GLM52, glm, "baseten/fp8")

    changed_cache_write = json.loads(json.dumps(terra))
    changed_cache_write["pricing"]["input_cache_write"] = "0.000001251"
    with pytest.raises(ValueError, match="cache-write tariff"):
        ranked.validate_catalog(TERRA, changed_cache_write, "azure")

    changed_tier = json.loads(json.dumps(terra))
    changed_tier["pricing"]["overrides"][0]["completion"] = "0.0075"
    with pytest.raises(ValueError, match="pricing tier changed"):
        ranked.validate_catalog(TERRA, changed_tier, "azure")

    with pytest.raises(ValueError, match="route, precision"):
        ranked.validate_catalog(GLM52, {**glm, "quantization": "fp4"}, "baseten/fp8")


@pytest.mark.parametrize("model,route", [(TERRA, "azure"), (GLM52, "baseten/fp8")])
def test_native_price_table_uses_only_the_pinned_strict_zdr_base_tariff(model, route):
    endpoint = endpoint_for(model)
    result = collection_prices.endpoint_prices({model: route}, open_url=public_catalog({model: endpoint}))

    expected_prompt = "0.00000125" if model == TERRA else "0.0000014"
    expected_completion = "0.000005" if model == TERRA else "0.0000044"
    assert result["endpoint_providers"] == {model: endpoint["provider_name"]}
    assert result["models"][model]["prompt"] == expected_prompt
    assert result["models"][model]["completion"] == expected_completion
    # Terra's cache-write rate is represented conservatively by its prompt reserve; its unreachable 272k tier
    # never enters the native table for this bounded route.
    if model == TERRA:
        assert result["models"][model]["prompt"] == "0.00000125"


@pytest.mark.parametrize("safety_retention,status", [(True, 0), (False, 1), (None, 0)])
def test_panel_routes_fail_closed_without_exact_strict_zdr(safety_retention, status):
    model = TERRA
    endpoint = endpoint_for(model)
    with pytest.raises(collection_prices.CatalogError):
        collection_prices.endpoint_prices(
            {model: "azure"},
            open_url=public_catalog({model: endpoint}, safety_retention=safety_retention, status=status),
        )
