"""Fail-closed tests for the generic provider-inference adapter."""

from __future__ import annotations

import base64
import hashlib
import json

import pytest
from cryptography.hazmat.primitives.asymmetric import ec
from cryptography.hazmat.primitives import serialization

from lead_order_vault import envelope as env
from lead_order_vault import provider_inference
from lead_order_vault.vault import UpstreamResponse, Vault, VaultError


HOTKEY = "5" + "F" * 47
TOKEN = "t" * 40
ENCRYPTION = ec.derive_private_key(0x1111, ec.SECP256K1())
RECEIPTS = ec.derive_private_key(0x2222, ec.SECP256K1())
VAULT_KEY = ENCRYPTION.public_key().public_bytes(
    serialization.Encoding.X962, serialization.PublicFormat.CompressedPoint
).hex()


class Provider:
    def __init__(self):
        self.requests = []

    def __call__(self, method, host, target, headers, body, timeout, max_bytes):
        self.requests.append((method, host, target, dict(headers), body))
        return UpstreamResponse(200, [("content-type", "application/json")], b'{"decision":"ok"}')


def _vault(provider):
    return Vault(
        encryption_key=ENCRYPTION,
        receipts_key=RECEIPTS,
        identity={"app_id": "ab" * 20},
        caller_token=TOKEN,
        tls_spki_sha256="0" * 64,
        upstream=provider,
        clock=lambda: 1_800_000_000,
    )


def _body(provider: str, model: str, shape: int) -> bytes:
    if provider == "decisionmodels":
        value = {
            "model": model,
            "state": {"lead": "a second prospect", "segment": "mid-market"} if shape == 2 else "a lead needs qualification",
            "questions": {
                "fit": {
                    "type": "choice",
                    "instructions": "choose the qualification result",
                    "criteria": {"qualified": None, "unqualified": None},
                },
                **({"priority": {"type": "score", "instructions": "score priority", "criteria": {}}} if shape == 2 else {}),
            },
        }
    else:
        value = {
            "model": model,
            "messages": [{"role": "user", "content": "qualify this lead" if shape == 1 else "research this account"}],
            "max_tokens": 256,
            "provider": {
                "only": ["openrouter/auto"],
                "zdr": True,
                "allow_fallbacks": False,
                "data_collection": "deny",
                "require_parameters": True,
                "max_price": {"prompt": 1.0, "completion": 2.0, "request": 0.0},
            },
        }
    return json.dumps(value, ensure_ascii=True, sort_keys=True, separators=(",", ":")).encode()


def _consent(provider: str, model: str = "*"):
    if provider == "decisionmodels":
        return {
            "scope": "leadpoet.decisionmodels_key.v1",
            "submission_id": "00000000-0000-0000-0000-000000000001",
            "miner_hotkey": HOTKEY,
            "provider": provider,
            "model": model,
            "region": "eu",
            "task_scope": "live_gtm_research",
            "opt_in": True,
            "spend_limit_microusd": 400_000,
        }
    return {
        "scope": "leadpoet.provider_inference.v1",
        "miner_hotkey": HOTKEY,
        "provider": provider,
        "model": model,
        "region": "global",
        "task_scope": "sales_sandbox",
        "opt_in": True,
        "spend_limit_microusd": 400_000,
    }


def _document(provider: str, model: str, workflow: str, shape: int, *, envelope=None, consent=None):
    consent = consent or _consent(provider)
    consent_hash = "sha256:" + hashlib.sha256(env.canonical(consent)).hexdigest()
    registration = None
    if provider == "openrouter":
        registration = {
            "schema_version": "leadpoet.lab_arena.signed_request.v1",
            "scope": "lab_arena.collection.register.v1",
            "round_id": "round-1",
            "hotkey": HOTKEY,
            "timestamp": 1_800_000_000,
            "request_id": "registration-1",
            "body": {
                "task_scope": "sales_sandbox",
                "spend_limit_microusd": 400_000,
                "provider_inference_consent_sha256": consent_hash,
                "provider_inference_consent": consent,
                "credentials_sha256": "sha256:" + "c" * 64,
                "terms_sha256": "sha256:" + "d" * 64,
            },
            "signature": "0x" + "e" * 128,
        }
        purpose = "standing-paid:" + hashlib.sha256(env.canonical(registration)).hexdigest()
    else:
        purpose = "decisionmodels-enrollment:" + consent_hash[7:]
    secret = "sk-or-v1-" + "a" * 64 if provider == "openrouter" else "dm_" + "b" * 48
    envelope = envelope or env.seal(secret, env.Header(provider, purpose, HOTKEY, VAULT_KEY))
    body = _body(provider, model, shape)
    digest = "sha256:" + hashlib.sha256(body).hexdigest()
    registration_hash = (
        "sha256:" + hashlib.sha256(env.canonical(registration)).hexdigest()
        if registration is not None else None
    )
    permit = None if provider == "openrouter" else {
        "schema": "leadpoet.provider_cost_permit.v1",
        "provider": "decisionmodels",
        "model": "*",
        "region": "eu",
        "max_call_microusd": 10_000,
        "proof_sha256": "sha256:" + "b" * 64,
    }
    grant = {
        "namespace": "provider_inference",
        "purpose": "provider_inference_v1",
        "job": "job-1",
        "lease": "lease-1",
        "request": "request-1",
        "provider": provider,
        "route": "/api/v1/chat/completions" if provider == "openrouter" else "/v1/systemone",
        "model": model,
        "workflow": workflow,
        "task_scope": "sales_sandbox" if provider == "openrouter" else "live_gtm_research",
        "region": "global" if provider == "openrouter" else "eu",
        "consent_sha256": consent_hash,
        "envelope_hash": "sha256:" + hashlib.sha256(envelope.encode()).hexdigest(),
        "request_hash": digest,
        "miner_hotkey": HOTKEY,
        "opt_in": True,
        "liability": (
            {"max_charge_microusd": 10_000, "provider_route": "openrouter/auto"}
            if provider == "openrouter"
            else {"max_charge_microusd": 10_000, "provider_permit": permit}
        ),
        "registration_hash": registration_hash,
    }
    result = {
        "envelope": envelope,
        "consent": consent,
        "grant": grant,
        "body_b64": base64.b64encode(body).decode(),
        "timeout_seconds": 5,
        "max_response_bytes": 65_536,
    }
    if registration is not None:
        result["registration"] = registration
    return result


@pytest.mark.parametrize("provider", ["openrouter"])
def test_two_provider_workflows_use_one_enrolled_seal_and_the_same_measured_build(provider):
    upstream = Provider()
    vault = _vault(upstream)
    claims = []

    def authorize(claim):
        claims.append(claim)
        return {"authorized": True, **claim}

    vault._standing_decision = authorize
    consent = _consent(provider)
    first = _document(provider, "anthropic/claude-sonnet" if provider == "openrouter" else "reax-1.3",
                      "lead_qualification", 1, consent=consent)
    second = _document(provider, "openai/gpt-4.1" if provider == "openrouter" else "s1-pro-2",
                       "account_research", 2, envelope=first["envelope"], consent=consent)
    for request in (first, second):
        result = vault.provider_inference_call(request)
        assert result["status"] == 200
        assert "standing_credit" not in result["receipt"]["document"]
        assert "activation" not in result["receipt"]["document"]
        expected_liability = {"max_charge_microusd": 10_000}
        if provider == "openrouter":
            expected_liability["provider_route"] = "openrouter/auto"
        else:
            assert result["receipt"]["document"]["inference_provider_permit_sha256"].startswith("sha256:")
        assert result["receipt"]["document"]["inference_liability"] == expected_liability
    assert len(claims[0]) <= 24
    assert "hotkey" not in claims[0]
    assert claims[0]["consent"] == consent == claims[1]["consent"]
    assert claims[0]["model"] != claims[1]["model"]
    method, host, target, headers, _ = upstream.requests[1]
    expected_path = "/api/v1/chat/completions" if provider == "openrouter" else "/v1/systemone"
    expected_host = "openrouter.ai" if provider == "openrouter" else "api.decisionmodels.io"
    assert (method, target, host) == ("POST", expected_path, expected_host)
    assert headers["authorization"].startswith("Bearer ")
    if provider == "decisionmodels":
        assert headers["s1-region"] == "eu"
    assert claims[0]["liability"]["max_charge_microusd"] == 10_000
    if provider == "openrouter":
        assert claims[0]["liability"]["provider_route"] == "openrouter/auto"
    else:
        assert "provider_route" not in claims[0]


def test_gateway_denial_stops_before_opening_or_forwarding():
    upstream = Provider()
    vault = _vault(upstream)
    vault._standing_decision = lambda claim: {"authorized": False, **claim}
    with pytest.raises(VaultError, match="inference_not_authorized"):
        vault.provider_inference_call(_document("openrouter", "model-a", "qualification", 1))
    assert upstream.requests == []


@pytest.mark.parametrize("model,workflow,shape", [
    ("reax-1.3", "lead_qualification", 1),
    ("s1-pro-2", "account_research", 2),
])
def test_vault_refuses_valid_decisionmodels_calls_even_when_the_gateway_authorizes(
    model, workflow, shape, monkeypatch
):
    """A gateway permit alone must never spend a Decision Models key."""

    upstream = Provider()
    vault = _vault(upstream)
    consulted = []

    def authorize(claim):
        consulted.append(claim)
        return {"authorized": True, **claim}

    vault._standing_decision = authorize
    opened = []
    real_open = env.open_envelope
    monkeypatch.setattr(env, "open_envelope", lambda *args: opened.append(args) or real_open(*args))
    with pytest.raises(VaultError, match=provider_inference.DECISIONMODELS_REFUSAL) as raised:
        vault.provider_inference_call(_document("decisionmodels", model, workflow, shape))
    assert raised.value.status == 403
    assert consulted == [] and opened == [] and upstream.requests == []


def test_decisionmodels_refusal_is_the_validated_outcome_not_a_shortcut():
    """Malformed Decision Models requests still fail on their own checks first."""

    request = _document("decisionmodels", "reax-1.3", "account_research", 1)
    header, _ = env.read_header(request["envelope"])
    body = base64.b64decode(request["body_b64"])
    with pytest.raises(provider_inference.InferenceError, match=provider_inference.DECISIONMODELS_REFUSAL):
        provider_inference.validate_grant(
            request["grant"], envelope=request["envelope"], consent=request["consent"], header=header,
            body=body, parsed=json.loads(body), boot_id="boot-1",
        )
    bad = dict(request["grant"], region="global")
    with pytest.raises(provider_inference.InferenceError, match="consent_scope_invalid"):
        provider_inference.validate_grant(
            bad, envelope=request["envelope"], consent=request["consent"], header=header,
            body=body, parsed=json.loads(body), boot_id="boot-1",
        )


def test_openrouter_provider_inference_is_unaffected_by_the_decisionmodels_refusal():
    upstream = Provider()
    vault = _vault(upstream)
    vault._standing_decision = lambda claim: {"authorized": True, **claim}
    result = vault.provider_inference_call(_document("openrouter", "anthropic/claude-sonnet", "qualification", 1))
    assert result["status"] == 200
    assert [request[1] for request in upstream.requests] == ["openrouter.ai"]


def test_decisionmodels_host_is_not_a_generic_raw_vault_call_target():
    vault = _vault(Provider())
    with pytest.raises(VaultError, match="host_not_allowed"):
        vault.call({
            "method": "POST",
            "url": "https://api.decisionmodels.io/v1/systemone",
            "headers": {},
            "body_b64": base64.b64encode(b'{"model":"reax-1.3"}').decode(),
        })


def test_decisionmodels_exact_model_consent_cannot_be_upgraded_by_the_grant():
    upstream = Provider()
    vault = _vault(upstream)
    consent = _consent("decisionmodels", model="reax-1.3")
    request = _document("decisionmodels", "s1-pro-2", "account_research", 1, consent=consent)
    with pytest.raises(VaultError, match="consent_model_invalid"):
        vault.provider_inference_call(request)
    assert upstream.requests == []


def test_exact_wire_hash_and_fixed_route_are_required():
    upstream = Provider()
    vault = _vault(upstream)
    vault._standing_decision = lambda claim: {"authorized": True, **claim}
    request = _document("openrouter", "model-a", "qualification", 1)
    request["body_b64"] = base64.b64encode(b'{"model":"model-b"}').decode()
    with pytest.raises(VaultError, match="request_binding_invalid"):
        vault.provider_inference_call(request)
    request = _document("openrouter", "model-a", "qualification", 1)
    request["grant"]["route"] = "/v1/balance"
    with pytest.raises(VaultError, match="provider_route_invalid"):
        vault.provider_inference_call(request)
    assert upstream.requests == []


def test_openrouter_requires_the_exact_signed_registration_not_only_consent():
    upstream = Provider()
    vault = _vault(upstream)
    vault._standing_decision = lambda claim: {"authorized": True, **claim}
    request = _document("openrouter", "model-a", "qualification", 1)
    request["registration"]["body"]["spend_limit_microusd"] = 1
    with pytest.raises(VaultError, match="registration_hash_mismatch"):
        vault.provider_inference_call(request)
    assert upstream.requests == []


def test_openrouter_artificial_provider_inference_envelope_is_retired():
    with pytest.raises(env.EnvelopeError, match="purpose_invalid"):
        env.seal(
            "sk-or-v1-" + "a" * 64,
            env.Header("openrouter", "provider-inference:" + "a" * 64, HOTKEY, VAULT_KEY),
        )


def _rebind(request, body):
    request["body_b64"] = base64.b64encode(body).decode()
    request["grant"]["request_hash"] = "sha256:" + hashlib.sha256(body).hexdigest()


def test_liability_is_positive_and_cannot_exceed_miner_total():
    upstream = Provider()
    vault = _vault(upstream)
    vault._standing_decision = lambda claim: {"authorized": True, **claim}
    request = _document("openrouter", "model-a", "qualification", 1)
    request["grant"]["liability"]["max_charge_microusd"] = 400_001
    with pytest.raises(VaultError, match="max_call_invalid"):
        vault.provider_inference_call(request)
    assert upstream.requests == []


def test_liability_must_cover_the_vetted_openrouter_tariff():
    upstream = Provider()
    vault = _vault(upstream)
    vault._standing_decision = lambda claim: {"authorized": True, **claim}
    request = _document("openrouter", "model-a", "qualification", 1)
    request["grant"]["liability"]["max_charge_microusd"] = 1
    with pytest.raises(VaultError, match="max_call_below_liability"):
        vault.provider_inference_call(request)
    assert upstream.requests == []


def test_openrouter_rejects_remote_billed_addons_and_ambiguous_limits():
    upstream = Provider()
    vault = _vault(upstream)
    vault._standing_decision = lambda claim: {"authorized": True, **claim}
    request = _document("openrouter", "model-a", "qualification", 1)
    body = json.loads(base64.b64decode(request["body_b64"]))
    body["plugins"] = [{"id": "web"}]
    _rebind(request, json.dumps(body, sort_keys=True, separators=(",", ":")).encode())
    with pytest.raises(VaultError, match="openrouter_wire_invalid"):
        vault.provider_inference_call(request)
    request = _document("openrouter", "model-a", "qualification", 1)
    del request["max_response_bytes"]
    with pytest.raises(VaultError, match="explicit_limits_required"):
        vault.provider_inference_call(request)
    assert upstream.requests == []


def test_openrouter_accepts_deterministic_client_function_turn_without_executing_it():
    upstream = Provider()
    vault = _vault(upstream)
    vault._standing_decision = lambda claim: {"authorized": True, **claim}
    request = _document("openrouter", "model-a", "qualification", 1)
    body = json.loads(base64.b64decode(request["body_b64"]))
    body.update({
        "temperature": 0,
        "top_p": 1,
        "seed": 7,
        "tools": [{
            "type": "function",
            "function": {
                "name": "lookup_account",
                "description": "Look up the account in the local campaign fixture.",
                "parameters": {
                    "type": "object",
                    "properties": {"account_id": {"type": "string"}},
                    "required": ["account_id"],
                    "additionalProperties": False,
                },
            },
        }],
        "messages": [
            {"role": "user", "content": "Find the account details."},
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [{
                    "id": "call_lookup_1",
                    "type": "function",
                    "function": {"name": "lookup_account", "arguments": '{"account_id":"acct-1"}'},
                }],
            },
            {"role": "tool", "tool_call_id": "call_lookup_1", "content": '{"industry":"software"}'},
        ],
    })
    _rebind(request, json.dumps(body, sort_keys=True, separators=(",", ":")).encode())
    result = vault.provider_inference_call(request)
    assert result["status"] == 200
    assert len(upstream.requests) == 1
    sent = json.loads(upstream.requests[0][4])
    assert sent["temperature"] == 0
    assert sent["tools"][0]["type"] == "function"
    assert sent["messages"][-1]["role"] == "tool"


def test_openrouter_rejects_remote_tools_and_model_shortcuts():
    upstream = Provider()
    vault = _vault(upstream)
    vault._standing_decision = lambda claim: {"authorized": True, **claim}

    request = _document("openrouter", "model-a", "qualification", 1)
    body = json.loads(base64.b64decode(request["body_b64"]))
    body["tools"] = [{"type": "openrouter:web_search", "parameters": {}}]
    _rebind(request, json.dumps(body, sort_keys=True, separators=(",", ":")).encode())
    with pytest.raises(VaultError, match="openrouter_tools_invalid"):
        vault.provider_inference_call(request)

    for shortcut in ("openai/gpt-4o:online", "@preset/sales-research"):
        request = _document("openrouter", shortcut, "qualification", 1)
        body = json.loads(base64.b64decode(request["body_b64"]))
        _rebind(request, json.dumps(body, sort_keys=True, separators=(",", ":")).encode())
        with pytest.raises(VaultError, match="openrouter_model_invalid"):
            vault.provider_inference_call(request)
    assert upstream.requests == []


def test_decisionmodels_requires_a_provider_cost_permit_and_matching_cap():
    upstream = Provider()
    vault = _vault(upstream)
    vault._standing_decision = lambda claim: {"authorized": True, **claim}
    request = _document("decisionmodels", "reax-1.3", "qualification", 1)
    request["grant"]["liability"]["provider_permit"] = None
    with pytest.raises(VaultError, match="provider_permit_invalid"):
        vault.provider_inference_call(request)
    request = _document("decisionmodels", "reax-1.3", "qualification", 1)
    request["grant"]["liability"]["max_charge_microusd"] = 9_999
    with pytest.raises(VaultError, match="provider_permit_liability_mismatch"):
        vault.provider_inference_call(request)
    assert upstream.requests == []


def test_receipt_fields_rejects_unbound_liability_components():
    request = _document("openrouter", "model-a", "qualification", 1)
    claim = dict(request["grant"], consent=request["consent"], boot="boot-1")
    claim["liability"] = {**claim["liability"], "unpriced_addon": 1}
    with pytest.raises(provider_inference.InferenceError, match="liability_invalid"):
        provider_inference.receipt_fields(claim)
