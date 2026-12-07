from __future__ import annotations

import json
import os
import stat
import subprocess
import sys
from pathlib import Path

import pytest
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

from lead_order_vault.endpoint_registry import signing_bytes, verify


def _public(key: Ed25519PrivateKey) -> str:
    return key.public_key().public_bytes(serialization.Encoding.Raw, serialization.PublicFormat.Raw).hex()


def _policy(keys, *, routes=None, issued=1, expires=86401):
    return {
        "scope": {"provider": "harvestapi", "host": "api.harvestapi.io", "auth": "x-api-key", "signers": sorted(map(_public, keys))},
        "version": 1,
        "issued_at": issued,
        "expires_at": expires,
        "routes": routes if routes is not None else [{"method": "POST", "path": "/v2/search"}],
    }


def test_two_signatures_verify_and_return_scope():
    keys = [Ed25519PrivateKey.generate(), Ed25519PrivateKey.generate()]
    policy = _policy(keys)
    signed = {_public(key): key.sign(signing_bytes(policy)).hex() for key in keys}
    document = {"policy": policy, "signatures": [signed[signer] for signer in policy["scope"]["signers"]]}
    assert verify(document, now=2) == policy["scope"]
    assert signing_bytes(policy) == signing_bytes(json.loads(json.dumps(policy)))


def test_empty_routes_are_a_valid_revoke_policy():
    keys = [Ed25519PrivateKey.generate(), Ed25519PrivateKey.generate()]
    policy = _policy(keys, routes=[])
    signed = {_public(key): key.sign(signing_bytes(policy)).hex() for key in keys}
    document = {"policy": policy, "signatures": [signed[signer] for signer in policy["scope"]["signers"]]}
    assert verify(document, now=2)["host"] == "api.harvestapi.io"


def test_get_query_allowlist_is_optional_and_exact():
    keys = [Ed25519PrivateKey.generate(), Ed25519PrivateKey.generate()]
    policy = _policy(keys, routes=[{"method": "GET", "path": "/v2/search", "query": ["q", "region"]}])
    signing_bytes(policy)
    from lead_order_vault.endpoint_registry import tool_for
    tool_for(policy, "GET", "/v2/search", "q=hello&region=eu")
    with pytest.raises(ValueError):
        tool_for(policy, "GET", "/v2/search", "q=hello&limit=10")


@pytest.mark.parametrize("change", [
    {"expires_at": 365 * 24 * 60 * 60 + 2},
    {"scope": {"provider": "openrouter", "host": "api.harvestapi.io", "auth": "x-api-key", "signers": []}},
    {"routes": [{"method": "PUT", "path": "/v2/search"}]},
    {"routes": [{"method": "GET", "path": "/v2/search?x=1"}]},
])
def test_policy_bounds_are_fail_closed(change):
    keys = [Ed25519PrivateKey.generate(), Ed25519PrivateKey.generate()]
    policy = _policy(keys)
    policy.update(change)
    with pytest.raises(ValueError):
        signing_bytes(policy)


def test_signature_tamper_and_expiry_rejected():
    keys = [Ed25519PrivateKey.generate(), Ed25519PrivateKey.generate()]
    policy = _policy(keys)
    signed = {_public(key): key.sign(signing_bytes(policy)).hex() for key in keys}
    document = {"policy": policy, "signatures": [signed[signer] for signer in policy["scope"]["signers"]]}
    document["signatures"][0] = "0" * 128
    with pytest.raises(ValueError):
        verify(document, now=2)
    document["signatures"] = [signed[signer] for signer in policy["scope"]["signers"]]
    with pytest.raises(ValueError):
        verify(document, now=86401)


def test_cli_round_trip_requires_private_key_permissions(tmp_path: Path):
    keys = [Ed25519PrivateKey.generate(), Ed25519PrivateKey.generate()]
    policy = _policy(keys)
    policy_path = tmp_path / "policy.json"
    policy_path.write_text(json.dumps(policy), encoding="utf-8")
    if os.name != "nt":
        policy_path.chmod(stat.S_IRUSR | stat.S_IWUSR)
    key_paths = []
    for index, key in enumerate(keys):
        path = tmp_path / f"key{index}.pem"
        path.write_bytes(key.private_bytes(serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8, serialization.NoEncryption()))
        if os.name != "nt":
            path.chmod(stat.S_IRUSR | stat.S_IWUSR)
        key_paths.append(path)
    first = tmp_path / "first.json"
    final = tmp_path / "final.json"
    script = Path(__file__).parents[2] / "scripts" / "endpoint_registry.py"
    subprocess.run([sys.executable, str(script), "sign", "--input", str(policy_path), "--private-key", str(key_paths[0]), "--output", str(first)], check=True)
    subprocess.run([sys.executable, str(script), "sign", "--input", str(first), "--private-key", str(key_paths[1]), "--output", str(final)], check=True)
    assert verify(json.loads(final.read_text()), now=2)["provider"] == "harvestapi"


def test_cli_prepare_writes_query_allowlist(tmp_path: Path):
    keys = [Ed25519PrivateKey.generate(), Ed25519PrivateKey.generate()]
    output = tmp_path / "policy.json"
    script = Path(__file__).parents[2] / "scripts" / "endpoint_registry.py"
    args = [sys.executable, str(script), "prepare", "--provider", "harvestapi", "--host", "api.harvestapi.io",
            "--auth", "x-api-key", "--signer", _public(keys[0]), "--signer", _public(keys[1]),
            "--route", "GET", "/v2/search", "--query", "/v2/search", "q", "--output", str(output),
            "--issued-at", "1", "--expires-at", str(365 * 24 * 60 * 60 + 1)]
    subprocess.run(args, check=True)
    policy = json.loads(output.read_text(encoding="utf-8"))
    assert policy["routes"] == [{"method": "GET", "path": "/v2/search", "query": ["q"]}]


def test_sign_refuses_unknown_provider_before_reading_key(tmp_path):
    from argparse import Namespace
    from scripts.endpoint_registry import _cmd_sign

    policy = _policy([Ed25519PrivateKey.generate(), Ed25519PrivateKey.generate()])
    policy["scope"].update(provider="exampledata", host="api.example.com")
    path = tmp_path / "policy.json"
    path.write_text(json.dumps(policy))
    with pytest.raises(SystemExit, match="gateway tool catalog"):
        _cmd_sign(Namespace(input=path, private_key=tmp_path / "missing"))
