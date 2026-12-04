"""Exercise the actual miner-key vault, gateway HTTP callback and pinned client."""
import base64
from types import SimpleNamespace

from fastapi.testclient import TestClient
import pytest

from lab_arena.api import create_app
from lab_arena.lead_orders.vault_client import VaultClient, VaultUnavailable, prepare_provider_inference
from lab_arena.service import ArenaService
from lead_order_vault.vault import UpstreamResponse, VaultError
from tests.lead_order_vault.provider_inference_test import Provider, TOKEN, _document, _vault


def test_pending_decisionmodels_cannot_reach_egress_through_actual_gateway(monkeypatch):
    provider = Provider()
    vault = _vault(provider)
    service = object.__new__(ArenaService)
    service._store = SimpleNamespace(_transport=None)
    monkeypatch.setenv("LAB_ARENA_STANDING_VAULT", "1")
    monkeypatch.setenv("LEAD_ORDER_VAULT_CALLER_TOKEN", TOKEN)
    with TestClient(create_app(service)) as client:
        def send(method, host, path, headers, body, timeout, maximum):
            if host == "gateway.subnet71.com":
                response = client.request(method, path, headers=headers, content=body)
                assert response.status_code == 403
                return UpstreamResponse(403, [], response.content)
            return provider(method, host, path, headers, body, timeout, maximum)
        vault._upstream = send
        with pytest.raises(VaultError, match="authorization_unavailable|not_authorized"):
            vault.provider_inference_call(_document("decisionmodels", "reax-1.3", "qualification", 1))
    assert provider.requests == []


@pytest.mark.parametrize("valid_decision", [True, False])
def test_openrouter_only_forwards_the_gateway_reserved_request(monkeypatch, valid_decision):
    provider = Provider()
    vault = _vault(provider)
    observed = []
    def reserve(function, params):
        assert function == "collection_consume_provider_inference_v1"
        claim = params["p_claim"]
        observed.append(claim)
        return {"authorized": True, "boot": claim["boot"],
                "request_hash": claim["request_hash"][7:] if valid_decision else "0" * 64}
    service = object.__new__(ArenaService)
    service._store = SimpleNamespace(_transport=SimpleNamespace(rpc=reserve))
    monkeypatch.setenv("LAB_ARENA_STANDING_VAULT", "1")
    monkeypatch.setenv("LEAD_ORDER_VAULT_CALLER_TOKEN", TOKEN)
    with TestClient(create_app(service)) as client:
        def send(method, host, path, headers, body, timeout, maximum):
            if host == "gateway.subnet71.com":
                response = client.request(method, path, headers=headers, content=body)
                return UpstreamResponse(response.status_code, [], response.content)
            return provider(method, host, path, headers, body, timeout, maximum)
        vault._upstream = send
        fixture = _document("openrouter", "example/model", "qualification", 1)
        grant = fixture["grant"]
        document = prepare_provider_inference(
            {"job_id": grant["job"], "batch_id": grant["workflow"], "model": grant["model"],
             "miner_hotkey": grant["miner_hotkey"]}, grant["lease"], grant["request"], fixture["envelope"],
            fixture["consent"], base64.b64decode(fixture["body_b64"]), grant["liability"],
            registration=fixture["registration"], timeout_seconds=5, max_response_bytes=65536,
        )
        assert document["grant"] == grant
        if valid_decision:
            assert vault.provider_inference_call(document)["status"] == 200
        else:
            with pytest.raises(VaultError, match="authorization_unavailable|not_authorized"):
                vault.provider_inference_call(document)
    assert len(observed) == 1
    assert observed[0]["liability"] == document["grant"]["liability"]
    assert len(provider.requests) == int(valid_decision)


def test_pinned_client_verifies_provider_reply_and_rejects_tampering(monkeypatch):
    vault = _vault(Provider())
    vault._standing_decision = lambda claim: {**claim, "authorized": True}
    client = object.__new__(VaultClient)
    client._identity = {"boot_id": vault.boot_id, "receipts": {"public_key": vault.receipts_public_key}}
    request = _document("openrouter", "example/model", "qualification", 1)
    def dispatch(path, document, timeout):
        assert path == "/v1/provider-inference"
        return vault.provider_inference_call(document)
    monkeypatch.setattr(client, "_post", dispatch)
    result = client.provider_inference(request)
    assert result["status"] == 200
    changed = {**result, "body_b64": base64.b64encode(b"different reply").decode()}
    monkeypatch.setattr(client, "_post", lambda *args: changed)
    with pytest.raises(VaultUnavailable, match="receipt_invalid"):
        client.provider_inference(request)
