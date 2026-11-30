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


@pytest.mark.parametrize("quantization,parameters,expected", [
    ("fp4", ["tools", "reasoning"], True),
    ("bf16", ["tools", "reasoning"], False),
    ("fp4", ["reasoning"], False),
])
def test_hosted_inkling_endpoint_matches_training_format_and_supports_tools(quantization, parameters, expected):
    from lab_arena.collection_intake import GENERATOR_ROUTES, HOSTED_STUDENT_ROUTES
    from lab_arena.collection_judge import QUALIFICATION_JUDGES

    model, pin = next(iter(HOSTED_STUDENT_ROUTES.items()))
    routes = {m: r.tag for m, r in GENERATOR_ROUTES.items()}
    routes.update({m: r.route for m, r in QUALIFICATION_JUDGES.items()})
    routes[model] = pin.tag
    row = dict(model_id=model, tag=pin.tag, name="PrimeIntellect | " + pin.revision,
               status=0, safety_retention=False, quantization=quantization,
               supported_parameters=parameters, provider_name="PrimeIntellect",
               pricing={"prompt": "0.00000006", "completion": "0.00000024"})

    def catalog(req, timeout):
        if "/models?" in req.full_url:
            return io.BytesIO(json.dumps({"data": [{"id": model, "canonical_slug": pin.revision}]}).encode())
        data = [row] if req.full_url.endswith("/zdr") else {"id": model, "endpoints": [row]}
        return io.BytesIO(json.dumps({"data": data}).encode())

    if expected:
        assert endpoint_prices(routes, models=[model], open_url=catalog)["endpoint_providers"] == {model: "PrimeIntellect"}
    else:
        with pytest.raises(CatalogError, match="hosted student"):
            endpoint_prices(routes, models=[model], open_url=catalog)


def test_hosted_student_missing_distillation_permission_holds_before_funding():
    from lab_arena.collection_intake import GENERATOR_ROUTES, HOSTED_STUDENT_ROUTES
    from lab_arena.collection_judge import QUALIFICATION_JUDGES

    model, pin = next(iter(HOSTED_STUDENT_ROUTES.items()))
    routes = {**{m:r.tag for m,r in GENERATOR_ROUTES.items()},
              **{m:j.route for m,j in QUALIFICATION_JUDGES.items()},model:pin.tag}
    def no_permission(request, timeout):
        from urllib.parse import urlsplit, parse_qs
        parts = urlsplit(request.full_url)
        if parts.path == "/api/v1/models":
            assert parse_qs(parts.query) == {"q":[model], "distillable":["true"]}
            return io.BytesIO(b'{"data":[]}')
        row = dict(model_id=model, tag=pin.tag, name="PrimeIntellect | " + pin.revision,
                   status=0,safety_retention=False,quantization="fp4",supported_parameters=["tools"],
                   provider_name="PrimeIntellect",pricing={"prompt":"0.00000006","completion":"0.00000024"})
        data = [row] if parts.path.endswith("/zdr") else {"id":model,"endpoints":[row]}
        return io.BytesIO(json.dumps({"data":data}).encode())
    with pytest.raises(CatalogError, match="distillable") as error:
        endpoint_prices(routes,models=[model],open_url=no_permission)
    assert error.value.code == "distillation_unavailable"
