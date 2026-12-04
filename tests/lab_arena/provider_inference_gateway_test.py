"""Exercise the actual miner-key vault, gateway HTTP callback and pinned client."""
import base64
import json
from types import SimpleNamespace

from fastapi.testclient import TestClient
import pytest

from lab_arena.api import create_app
from lab_arena.lead_orders.vault_client import VaultClient, VaultUnavailable, prepare_provider_inference
from lab_arena.service import ArenaService
from lead_order_vault import envelope as env, provider_inference
from lead_order_vault.vault import UpstreamResponse, VaultError
from tests.lead_order_vault.provider_inference_test import Provider, TOKEN, _document, _vault
from tests.lab_arena.provider_inference_authority_postgres_test import provider_pool, current, db, pool  # noqa: F401


def test_pending_decisionmodels_cannot_reach_egress_through_actual_gateway(monkeypatch):
    provider = Provider()
    vault = _vault(provider)
    service = object.__new__(ArenaService)
    service._store = SimpleNamespace(_transport=None)
    monkeypatch.setenv("LAB_ARENA_STANDING_VAULT", "1")
    monkeypatch.setenv("LEAD_ORDER_VAULT_CALLER_TOKEN", TOKEN)
    with TestClient(create_app(service)) as client:
        gateway_calls = []

        def send(method, host, path, headers, body, timeout, maximum):
            if host == "gateway.subnet71.com":
                gateway_calls.append(path)
                response = client.request(method, path, headers=headers, content=body)
                return UpstreamResponse(response.status_code, [], response.content)
            return provider(method, host, path, headers, body, timeout, maximum)
        vault._upstream = send
        # The measured vault refuses before it asks the gateway.
        with pytest.raises(VaultError, match=provider_inference.DECISIONMODELS_REFUSAL):
            vault.provider_inference_call(_document("decisionmodels", "reax-1.3", "qualification", 1))
        assert gateway_calls == []
        # The actual gateway independently refuses the same claim.
        request = _document("decisionmodels", "reax-1.3", "qualification", 1)
        claim = dict(request["grant"], method="POST", boot=vault.boot_id, consent=request["consent"])
        response = client.post(
            "/arena/v1/collection/vault/consume",
            headers={
                "x-sn71-standing-reservation": env.reservation_mac(TOKEN.encode(), claim),
                "content-type": "application/json",
            },
            content=env.canonical(claim),
        )
        assert response.status_code == 403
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


def test_signed_standing_key_dispatches_once_on_native_lease_then_revokes(provider_pool, monkeypatch):
    from bittensor_wallet import Keypair
    from psycopg2.extras import Json
    from lab_arena import contracts, store
    from lab_arena.miner_submit import _signed_request
    from lab_arena.collection_pool import POOL_TERMS_BY_RATE
    from lead_order_vault import envelope, provider_inference
    from tests.lead_order_vault.provider_inference_test import VAULT_KEY
    from tests.lab_arena.provider_inference_authority_postgres_test import A, ROUTE, _job
    from tests.lab_arena.collection_provider_credit_pg_test import proof

    p = provider_pool
    signer = Keypair.create_from_uri("//ProviderInferenceSubnet")
    cap = 20_000_000
    grant = list(p.enrollment(10, 1, cap))
    grant[1] = grant[2] = signer.ss58_address
    credentials = {"openrouter_api_key": "sk-or-v1-" + "a" * 64,
                   "openrouter_management_key": "sk-or-v1-" + "b" * 64}
    consent = provider_inference.consent_document(provider="openrouter", model="*", region="global",
        task_scope="sales_sandbox", miner_hotkey=signer.ss58_address, spend_limit_microusd=cap)
    body = {**grant[4].adapted["body"], "credentials_sha256": contracts.document_hash(credentials),
            "terms_sha256": POOL_TERMS_BY_RATE[13000][1], "provider_inference_consent": consent,
            "provider_inference_consent_sha256": contracts.document_hash(consent)}
    signed = _signed_request(scope="lab_arena.collection.register.v1", round_id="finney:71:locked-collection:live",
                             body=body, keypair=signer, now=lambda: 1_800_000_000)
    sealed = envelope.seal_standing_keys(signed, {"encryption": {"public_key": VAULT_KEY}}, credentials, paid=True)["envelope"]
    grant[4] = Json(signed)
    grant[6] = Json({**grant[6].adapted, "ciphertext_b64": sealed, "provider_credit": proof("http-flow", cap)})
    p.sql("UPDATE collection_registrations SET revoked_at=clock_timestamp() WHERE revoked_at IS NULL", owner=True)
    enrollment = p.rpc("register", *grant)
    assert enrollment.get("status") == "enrolled", enrollment
    job, lease = _job(p, "inference-native-http", grant)
    sample = _document("openrouter", A, job["batch_id"], 1)
    payload = json.loads(base64.b64decode(sample["body_b64"]))
    payload["provider"]["only"] = [ROUTE]
    payload["provider"]["max_price"] = {"prompt": 0.01, "completion": 0.01, "request": 0}
    wire = envelope.canonical(payload)
    def request(name):
        doc = prepare_provider_inference(job, lease, name, sealed, consent, wire,
            {"max_charge_microusd": 50, "provider_route": ROUTE}, registration=signed,
            timeout_seconds=5, max_response_bytes=65536)
        assert p.rpc("reserve_call", job["job_id"], lease, name, "openrouter",
                     doc["grant"]["request_hash"][7:], 50)["status"] == "reserved"
        return doc
    first, second = request("inference-first"), request("inference-after-revoke")
    upstream = Provider()
    vault = _vault(upstream)
    monkeypatch.setenv("LAB_ARENA_STANDING_VAULT", "1")
    monkeypatch.setenv("LEAD_ORDER_VAULT_CALLER_TOKEN", TOKEN)
    def connect():
        conn = p.driver.connect(**p.dsn)
        conn.autocommit = True
        return conn
    transport = store.PsycopgTransport(connect)
    service = object.__new__(ArenaService)
    service._store = SimpleNamespace(_transport=transport)
    try:
        with TestClient(create_app(service)) as client:
            def send(method, host, path, headers, body, timeout, maximum):
                if host == "gateway.subnet71.com":
                    ack = client.request(method, path, headers=headers, content=body)
                    return UpstreamResponse(ack.status_code, [], ack.content)
                return upstream(method, host, path, headers, body, timeout, maximum)
            vault._upstream = send
            assert vault.provider_inference_call(first)["status"] == 200
            with pytest.raises(VaultError, match="authorization_unavailable"):
                vault.provider_inference_call(first)
            p.rpc("revoke", grant[0], signer.ss58_address, "live")
            with pytest.raises(VaultError, match="authorization_unavailable"):
                vault.provider_inference_call(second)
    finally:
        transport.close()
    assert len(upstream.requests) == 1
