from decimal import Decimal
from hashlib import sha256
import json

import pytest

from lead_order_vault import icp_fit
from scripts import decisionmodels_icp_pilot as pilot


VERSION = "reax-1.3-operator-fixture"


def _catalog():
    return {"data": [{
        "id": pilot.MODEL,
        "kind": "pinned",
        "status": "available",
        "tier_availability": {"eu": True},
        "max_input_tokens": pilot.MAX_TOKENS,
        "prices": {
            "unit": "per_million_input_tokens",
            "output_tokens": "free",
            "USD": {"eu": "0.4"},
            "EUR": {"eu": "0.4"},
            "price_version": "operator-fixture-v1",
        },
    }]}


def _decision(action="submit", request_id="dm-request-1", *, charge="1000", currency="EUR"):
    payload = {
        "id": request_id,
        "model": pilot.MODEL,
        "tier": "eu",
        "model_version": VERSION,
        "answers": {"action": {
            "type": "choice", "choice": action, "confidence": 0.9,
            "probabilities": {key: (0.9 if key == action else 0.1 / 3)
                              for key in icp_fit.CHOICES},
        }},
        "usage": {"input_tokens": 123, "output_tokens": 0, "decisions": 1},
    }
    headers = {
        "s1-model-version": VERSION,
        "s1-region": "eu",
        "s1-model": pilot.MODEL,
        "s1-request-id": request_id,
    }
    if charge is not None:
        headers["s1-charge-nanos"] = charge
    if currency is not None:
        headers["s1-currency"] = currency
    return json.dumps(payload, sort_keys=True).encode(), headers


def _sender(calls, *, charge="1000", currency="EUR", post_status=200):
    def send(method, path, headers, body=None):
        calls.append((method, path, headers, body))
        if method == "GET":
            return 200, {}, json.dumps(_catalog()).encode()
        request = json.loads(body)
        assert path == "/v1/systemone"
        assert request["model"] == pilot.MODEL
        assert headers["S1-Region"] == "eu"
        assert headers["Idempotency-Key"] == sha256(body).hexdigest()
        cid = next(case_id for case_id, (state, *_rest) in icp_fit.cases().items()
                   if state == request["state"])
        raw, response_headers = _decision(action=icp_fit.cases()[cid][1],
                                           request_id=f"dm-request-{len(calls)}",
                                           charge=charge, currency=currency)
        return post_status, response_headers, raw
    return send


def test_preview_defaults_to_first_pair_without_network_or_key():
    calls = []

    result = pilot.run(send=_sender(calls), key=None)

    assert result == {
        "mode": "preview", "model": pilot.MODEL, "region": "eu", "cases": 2,
        "max_native_cost": "0.0229376", "account_currencies": ["USD", "EUR"],
    }
    assert calls == []


def test_all_preview_covers_the_frozen_48_cases():
    result = pilot.run(full=True, send=lambda *_args: pytest.fail("preview called provider"))

    assert result["mode"] == "preview"
    assert result["cases"] == 48
    assert result["max_native_cost"] == "0.5505024"
    assert len(icp_fit.cases()) == 48


def test_zero_charge_decisions_have_no_positive_spend(tmp_path):
    result = pilot.run(live=True, output=tmp_path / "free.jsonl", key="fixture",
                       send=_sender([], charge="0", currency="USD"))
    assert result["correct"] == 2 and result["verified"]
    assert result["reported_charge_nanos"] == {"USD": 0}
    assert result["positive_charge_calls"] == result["unknown_charges"] == 0


def test_live_pair_checks_catalog_sends_eu_idempotent_requests_and_journals(tmp_path):
    output = tmp_path / "pilot.jsonl"
    calls = []

    result = pilot.run(live=True, output=output, key="operator-secret",
                       max_cost=Decimal("0.03"), send=_sender(calls))

    assert result == {
        "selected": 2, "attempted": 2, "completed": 2, "correct": 2,
        "false_submits": 0, "missed_submits": 0,
        "reported_charge_nanos": {"EUR": 2000}, "unknown_charges": 0,
        "model_versions": [VERSION], "positive_charge_calls": 2, "verified": True,
    }
    assert [call[0] for call in calls] == ["GET", "POST", "POST"]
    post = calls[1]
    assert post[2]["Authorization"] == "Bearer operator-secret"
    assert post[2]["Content-Type"] == "application/json"
    assert post[2]["S1-Region"] == "eu"
    assert post[2]["Idempotency-Key"] == sha256(post[3]).hexdigest()
    request = json.loads(post[3])
    assert request["state"] == icp_fit.cases()["ICP-s1"][0]
    assert request["questions"]["action"]["instructions"] == icp_fit.INSTRUCTION
    assert request["questions"]["action"]["criteria"] == icp_fit.CHOICES
    assert "provider" not in request
    lines = [json.loads(line) for line in output.read_text().splitlines()]
    assert [line["event"] for line in lines] == [
        "plan", "attempt", "decision", "attempt", "decision", "summary"
    ]
    assert "operator-secret" not in output.read_text()
    with pytest.raises(FileExistsError):
        pilot.run(live=True, output=output, key="operator-secret",
                  max_cost=Decimal("0.03"), send=_sender([]))


def test_full_live_run_is_operator_cost_bounded(tmp_path):
    output = tmp_path / "all.jsonl"
    calls = []

    result = pilot.run(full=True, live=True, output=output, key="operator-secret",
                       max_cost=Decimal("0.56"), send=_sender(calls))

    assert result["selected"] == 48
    assert result["attempted"] == result["completed"] == 48
    assert result["reported_charge_nanos"] == {"EUR": 48_000}
    assert result["verified"] is True
    assert len(calls) == 49  # catalog plus one POST per frozen case


def test_live_requires_key_output_and_budget(tmp_path):
    with pytest.raises(ValueError, match="DECISIONMODELS_API_KEY"):
        pilot.run(live=True, output=tmp_path / "pilot.jsonl", send=lambda *_: None)
    with pytest.raises(ValueError, match="new --output"):
        pilot.run(live=True, key="operator-secret", send=lambda *_: None)
    with pytest.raises(ValueError, match="max-cost"):
        pilot.run(live=True, output=tmp_path / "pilot.jsonl", key="operator-secret",
                  max_cost=Decimal("0.02"), send=lambda *_: None)


def test_uncertain_provider_response_is_recorded_without_body_or_retry(tmp_path):
    output = tmp_path / "uncertain.jsonl"
    calls = []

    result = pilot.run(live=True, output=output, key="operator-secret",
                       max_cost=Decimal("0.03"),
                       send=_sender(calls, charge=None, currency=None, post_status=503))

    assert result["attempted"] == 1
    assert result["completed"] == 0
    assert result["unknown_charges"] == 1
    assert result["verified"] is False
    lines = [json.loads(line) for line in output.read_text().splitlines()]
    assert lines[-2]["event"] == "incomplete"
    assert lines[-2]["error"] == "ValueError"
    assert "provider" not in lines[-2]
    with pytest.raises(FileExistsError):
        pilot.run(live=True, output=output, key="operator-secret",
                  max_cost=Decimal("0.03"), send=_sender([]))


@pytest.mark.parametrize("headers", [
    {"s1-model-fallback": "requested=reax-1.3; served=s1-pro"},
    {"s1-model-version": "other"},
    {"s1-region": "global"},
    {"s1-model": "s1-pro"},
    {"s1-request-id": "other"},
])
def test_decision_provenance_conflicts_are_rejected(headers):
    raw, valid = _decision()
    valid.update(headers)

    with pytest.raises(ValueError):
        pilot.read_decision(raw, valid)


def test_missing_charge_is_unknown_and_does_not_verify():
    raw, headers = _decision(charge=None, currency=None)
    decision = pilot.read_decision(raw, headers)

    assert decision["action"] == "submit"
    assert pilot.read_charge(headers) is None
