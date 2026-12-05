import io
import json

import pytest

from lab_arena.collection_broker import VERSIONS
from lab_arena.collection_prices import CatalogError, endpoint_prices


def test_prices_use_exact_provider_revision_and_highest_context_tier():
    routes = dict.fromkeys(VERSIONS, "approved")

    def quote(request, timeout):
        if request.full_url.endswith("/endpoints/zdr"):
            return io.BytesIO(
                json.dumps(
                    {
                        "data": [
                            {
                                "model_id": m,
                                "tag": "approved",
                                "name": "Provider | " + v,
                                "status": 0,
                                "safety_retention": False,
                            }
                            for m, v in VERSIONS.items()
                        ]
                    }
                ).encode()
            )
        model = request.full_url.removeprefix(
            "https://openrouter.ai/api/v1/models/"
        ).removesuffix("/endpoints")
        row = {
            "tag": "approved",
            "provider_name": "Provider",
            "name": "Provider | " + VERSIONS[model],
            "model_id": model,
            "status": 0,
            "pricing": {
                "prompt": "0.000001",
                "completion": "0.000002",
                "overrides": [{"prompt": "0.000004"}],
            },
        }
        return io.BytesIO(
            json.dumps(
                {"data": {"id": model, "endpoints": [row, dict(row, tag="other")]}}
            ).encode()
        )

    result = endpoint_prices(routes, open_url=quote)
    assert all(p["prompt"] == "0.000004" for p in result["models"].values())
    routes[next(iter(routes))] = "unknown"
    with pytest.raises(CatalogError, match="unavailable") as error:
        endpoint_prices(routes, open_url=quote)
    assert error.value.code == "configured_endpoint_unavailable"


@pytest.mark.parametrize("safety", [True, None, "false"])
def test_safety_retention_or_unknown_tier_cannot_admit_a_funding_job(safety):
    def catalog(request, timeout):
        if request.full_url.endswith("/endpoints/zdr"):
            body = {
                "data": [
                    {
                        "model_id": m,
                        "name": "Provider | " + v,
                        "tag": "p",
                        "status": 0,
                        "safety_retention": safety,
                    }
                    for m, v in VERSIONS.items()
                ]
            }
        else:
            m = request.full_url.split("/models/")[1].removesuffix("/endpoints")
            body = {
                "data": {
                    "id": m,
                    "endpoints": [
                        {
                            "model_id": m,
                            "name": "Provider | " + VERSIONS[m],
                            "tag": "p",
                            "status": 0,
                        }
                    ],
                }
            }
        return io.BytesIO(json.dumps(body).encode())

    with pytest.raises(CatalogError, match="strict zero-retention") as error:
        endpoint_prices(dict.fromkeys(VERSIONS, "p"), open_url=catalog)
    assert error.value.code == "strict_retention_unavailable"


@pytest.mark.parametrize("quantization,parameters,permission,direct_license,expected", [
    ("fp4", ["tools", "reasoning"], "approved", True, True),
    # Apache-2.0 direct-licensed Inkling succeeds even when OpenRouter's /models?distillable=true omits it,
    # provided /api/v1/models still carries the pinned canonical_slug:
    ("fp4", ["tools", "reasoning"], "unlisted_distillable", True, True),
    ("bf16", ["tools", "reasoning"], "approved", True, False),
    ("fp4", ["reasoning"], "approved", True, False),
    ("fp4", ["tools", "reasoning"], "unlisted_all", True, False),
    ("fp4", ["tools", "reasoning"], "other_revision", True, False),
    # Any hosted student NOT in DIRECT_LICENSE_HOSTED_STUDENTS still requires /models?distillable=true:
    ("fp4", ["tools", "reasoning"], "unlisted_distillable", False, False),
])
def test_hosted_inkling_endpoint_matches_training_format_and_supports_tools(
    monkeypatch, quantization, parameters, permission, direct_license, expected
):
    from lab_arena import collection_prices as prices_mod
    from lab_arena.collection_intake import GENERATOR_ROUTES, HOSTED_STUDENT_ROUTES
    from lab_arena.collection_judge import QUALIFICATION_JUDGES

    model, pin = next(iter(HOSTED_STUDENT_ROUTES.items()))
    monkeypatch.setattr(
        prices_mod,
        "DIRECT_LICENSE_HOSTED_STUDENTS",
        {model: "apache-2.0"} if direct_license else {},
    )
    routes = {m: r.tag for m, r in GENERATOR_ROUTES.items()}
    routes.update({m: r.route for m, r in QUALIFICATION_JUDGES.items()})
    routes[model] = pin.tag
    row = dict(model_id=model, tag=pin.tag, name="PrimeIntellect | " + pin.revision,
               status=0, safety_retention=False, quantization=quantization,
               supported_parameters=parameters, provider_name="PrimeIntellect",
               pricing={"prompt": "0.00000006", "completion": "0.00000024"})

    def catalog(req, timeout):
        data = [row] if req.full_url.endswith("/zdr") else {"id": model, "endpoints": [row]}
        slug_entry = [{"id": model, "canonical_slug": pin.revision if permission in ("approved", "unlisted_distillable") else "other-revision"}]
        if req.full_url.endswith("/models?distillable=true"):
            data = [] if permission in ("unlisted_distillable", "unlisted_all") else slug_entry
        elif req.full_url.endswith("/api/v1/models"):
            data = [] if permission == "unlisted_all" else slug_entry
        return io.BytesIO(json.dumps({"data": data}).encode())

    from lab_arena.collection_prices import claim_at_current_price

    phases = []
    def claim(*, expected_model):
        phases.append(expected_model)
        return {"model": model}

    def price(selected):
        return endpoint_prices(routes, models=[selected], open_url=catalog)

    if expected:
        _, prices = claim_at_current_price(claim, price)
        assert prices["endpoint_providers"] == {model: "PrimeIntellect"}
        assert phases == [None, model]
    else:
        with pytest.raises(CatalogError, match="hosted student"):
            claim_at_current_price(claim, price)
        assert phases == [None]


@pytest.mark.parametrize("mandatory", [True, False])
def test_ranked_no_reasoning_contract_checks_before_actual_lease(mandatory):
    from lab_arena import ranked_campaign as campaign
    from lab_arena.collection_prices import claim_at_current_price

    model = campaign.SONNET
    revision, tag = campaign.REVISIONS[model], campaign.ROUTES[model]
    endpoint = {"name": "Vertex | " + revision, "tag": tag, "model_id": model, "status": 0,
                "safety_retention": False, "provider_name": "Google",
                "pricing": {"prompt": "0.000002", "completion": "0.000010", "request": "0"},
                "supported_parameters": ["structured_outputs", "response_format", "max_tokens", "reasoning"]}

    def read(request, timeout):
        assert request.get_method() == "GET"
        if request.full_url.endswith("/endpoints/zdr"):
            data = [endpoint]
        elif request.full_url.endswith("/models"):
            data = [{"id": model, "canonical_slug": revision, "reasoning": {"mandatory": mandatory}}]
        elif request.full_url.endswith(model + "/endpoints"):
            data = {"id": model, "endpoints": [endpoint]}
        else:
            pytest.fail("unknown catalog read")
        return io.BytesIO(json.dumps({"data": data}).encode())

    claims = []

    def claim(*, expected_model):
        claims.append(expected_model)
        return {"model": model}

    def price(m):
        return endpoint_prices(campaign.ROUTES, models=[m], open_url=read)

    if mandatory:
        with pytest.raises(CatalogError, match="mandatory reasoning"):
            claim_at_current_price(claim, price)
        assert claims == [None]
    else:
        job, values = claim_at_current_price(claim, price)
        assert claims == [None, model] and job["model"] == model and model in values["models"]
