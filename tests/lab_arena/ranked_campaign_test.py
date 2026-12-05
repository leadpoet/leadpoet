from types import SimpleNamespace

import pytest

from lab_arena import ranked_campaign as policy
from lab_arena import ranked_cases


@pytest.mark.parametrize("model", policy.MODELS)
def test_catalog_price_and_capabilities(model):
    limits = policy.provider_policy(model)["max_price"]
    prices = {"prompt": limits["prompt"] / 1e6, "completion": limits["completion"] / 1e6}
    endpoint = {"supported_parameters": sorted(policy.REQUIRED_PARAMETERS), "pricing": prices}
    policy.validate_catalog(model, endpoint)
    for changed in ({"prompt": 1}, {"request": 0.1}, {"overrides": [{"completion": 1}]}):
        with pytest.raises(ValueError):
            policy.validate_catalog(model, dict(endpoint, pricing={**prices, **changed}))
    with pytest.raises(ValueError):
        policy.validate_catalog(model, dict(endpoint, supported_parameters=[]))


@pytest.mark.parametrize("bounded", [False, True])
def test_multiple_native_turns_require_exact_case_and_schema(monkeypatch, bounded):
    messages = [{"role": "system", "content": "s"}, {"role": "user", "content": "u"}]
    schema = {"type": "json_schema"}
    case = ranked_cases.RankedCase(1, "Example", 1, 500, "b" * 64, policy.digest(messages))
    monkeypatch.setattr(ranked_cases, "cases", lambda bounded_actions=False: (case,) if bounded_actions == bounded else ())
    monkeypatch.setattr(ranked_cases, "ACTION_SCHEMA_SHA256", policy.digest(schema))
    messages += [{"role": "assistant", "content": "{}"}, {"role": "user", "content": "result"}]
    request = policy.build_request(SimpleNamespace(case=case), policy.SONNET, messages, schema)
    assert set(request) == {"model", "messages", "response_format", "max_tokens", "provider", "usage"}
    assert request["provider"]["only"] == ["google-vertex/global"]
    assert request["usage"] == {"include": True}
    with pytest.raises(ValueError):
        policy.build_request(SimpleNamespace(case=case), policy.SONNET, messages[:-1], schema)
    messages[1]["content"] = "other"
    with pytest.raises(ValueError):
        policy.build_request(SimpleNamespace(case=case), policy.SONNET, messages, schema)
