"""Explicit endpoint-registry opt-in at tool-market key registration."""

from __future__ import annotations

import json

import pytest

from lab_arena.lead_orders.auth import BuyerIdentity
from lab_arena.tool_market.config import ToolMarketConfig
from lab_arena.tool_market.market import ATTESTATION, ToolMarket, ToolMarketError
from lab_arena.tool_market.miner import registration_body
from lead_order_vault import envelope as envelope_module
from lead_order_vault.endpoint_registry import purpose
from tests.lead_order_vault.safe_fixture import keys as safe_keys, owners


MINER = "5" + "F" * 47
VAULT_KEY = "0279be667ef9dcbbac55a06295ce870b07029bfcdb2dce28d959f2815b16f81798"
SAFE_KEYS = safe_keys()


class Store:
    def __init__(self):
        self.registered = None

    def register_key(self, **kwargs):
        self.registered = kwargs
        return {"status": "registered", "key_id": kwargs["key_id"]}


class Vault:
    def __init__(self, expected):
        self.expected = expected

    def check(self, *, provider, envelope: str, management_envelope):
        assert provider == self.expected
        header, _ = envelope_module.read_header(envelope)
        return {"status": "unchecked", "provider": provider, "miner_hotkey": header.miner_hotkey,
                "key_fingerprint": "sha256:" + "a" * 64}


def _market(store, vault):
    return ToolMarket(
        config=ToolMarketConfig(mode="live", tools=frozenset({"harvestapi"}), terms_version="v1"),
        store=store, vault=vault, transport=object(), gamma_reader=object(), current_epoch=lambda: 1,
        is_registered=lambda hotkey: hotkey == MINER,
    )


def _identity():
    return BuyerIdentity(hotkey=MINER, signed_at=1, host="gw.example",
                         signature="0x" + "ab" * 64, body_sha256="0" * 64)


def _scope():
    return {"provider": "harvestapi", "host": "api.harvestapi.io", "auth": "x-api-key",
            "signers": owners(SAFE_KEYS)}


def _body(scope, *, purpose_override=None):
    purpose_value = purpose_override or purpose(scope)
    sealed = envelope_module.seal("vendor-secret", envelope_module.Header("harvestapi", purpose_value, MINER, VAULT_KEY))
    return {"tool": "harvestapi", "envelope": sealed, "daily_cap_microusd": 1000,
            "attestation": ATTESTATION, "scope": scope}


def test_registry_scope_is_explicitly_validated_and_persisted():
    store = Store()
    body = _body(_scope())
    result = _market(store, Vault("harvestapi")).register_key(_identity(), body, json.dumps(body).encode())
    assert result["status"] == "registered"
    assert json.loads(store.registered["signed_body"])["scope"] == body["scope"]


@pytest.mark.parametrize("change", [
    {"host": "api.example.test"},
    {"auth": "bearer"},
    {"provider": "other_tool"},
])
def test_registry_scope_must_match_the_gateway_tool(change):
    scope = _scope()
    scope.update(change)
    body = _body(scope, purpose_override="registry-v1:" + "0" * 64)
    with pytest.raises(ToolMarketError, match="scope_invalid|envelope_mismatch"):
        _market(Store(), Vault("harvestapi")).register_key(_identity(), body, json.dumps(body).encode())


def test_null_scope_does_not_opt_out_of_registry_validation():
    scope = _scope()
    body = _body(scope)
    body["scope"] = None
    with pytest.raises(ToolMarketError, match="scope_invalid"):
        _market(Store(), Vault("harvestapi")).register_key(_identity(), body, json.dumps(body).encode())


def test_miner_cli_requires_scope_for_registry_envelopes():
    scope = _scope()
    body = _body(scope)
    assert registration_body(tool="harvestapi", sealed=body["envelope"], scope=scope,
                             daily_cap_microusd=1000)["scope"] == scope
    with pytest.raises(ValueError, match="scope_required"):
        registration_body(tool="harvestapi", sealed=body["envelope"], scope=None,
                          daily_cap_microusd=1000)
