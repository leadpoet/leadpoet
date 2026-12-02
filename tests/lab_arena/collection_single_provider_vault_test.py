"""An opt-in for one live research provider never exposes or probes another key."""
import hashlib
import json

import pytest

from lead_order_vault import envelope
from lead_order_vault.vault import UpstreamResponse, VaultError
from tests.lead_order_vault.vault_test import HOTKEY, VAULT_KEY, _vault


def consent(keys, provider="deepline"):
    return {"scope": "lab_arena.collection.register.v1",
            "round_id": "finney:71:locked-collection:live", "hotkey": HOTKEY,
            "body": {"task_scope": "live_gtm_research", "funded_provider": provider,
                     "credentials_sha256": "sha256:" + hashlib.sha256(envelope.canonical(keys)).hexdigest()}}


def test_standing_deepline_only_checks_its_own_key_and_exact_purpose():
    keys = {"deepline_api_key": "dl_unique_fixture"}
    doc = consent(keys)
    sealed = envelope.seal_standing_keys(doc, {"encryption": {"public_key": VAULT_KEY}}, keys, paid=True)
    assert set(sealed) == {"provider", "envelope"} and sealed["provider"] == "deepline"
    urls = []
    def provider(method, host, path, headers, body, timeout, max_bytes):
        urls.append((method, host, path))
        return UpstreamResponse(200, {"content-type": "application/json"}, json.dumps({"balance": 2}).encode())
    vault = _vault(provider)
    result = vault.check({**sealed, "standing_consent": doc, "standing_paid": True})
    assert result["status"] == "valid" and result["miner_hotkey"] == HOTKEY
    assert result["standing_fingerprint"] == "sha256:" + hashlib.sha256(keys["deepline_api_key"].encode()).hexdigest()
    assert result["standing_protocol"] == "native-reservation-v1"
    assert urls == [("GET", "code.deepline.com", "/api/v2/billing/balance")]
    for bad in (
        {**sealed, "standing_consent": consent(keys, "openrouter"), "standing_paid": True},
        {**sealed, "standing_consent": doc},
        {**sealed, "standing_consent": doc, "standing_paid": True, "management_envelope": sealed["envelope"]},
        {**sealed, "standing_consent": {**doc, "hotkey": "5"+"G"*47}, "standing_paid": True},
    ):
        with pytest.raises(VaultError):
            vault.check(bad)
    assert len(urls) == 1


def test_single_provider_scope_rejects_unfunded_keys_before_sealing():
    identity = {"encryption": {"public_key": VAULT_KEY}}
    keys = {"openrouter_api_key": "test-or", "openrouter_management_key": "test-management",
            "deepline_api_key": "test-dl"}
    for provider in ("deepline", "openrouter", "unknown"):
        with pytest.raises(ValueError):
            envelope.seal_standing_keys(consent(keys, provider), identity, keys, paid=True)
    for bad in ("sales_sandbox", "synthetic_workflows"):
        doc = consent({"deepline_api_key": "test-dl"})
        doc["body"]["task_scope"] = bad
        with pytest.raises(ValueError):
            envelope.seal_standing_keys(doc, identity, {"deepline_api_key": "test-dl"}, paid=True)
