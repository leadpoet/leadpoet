from __future__ import annotations

import json
from pathlib import Path

import pytest

from lead_order_vault import endpoint_registry as reg
from lead_order_vault.endpoint_registry import signing_bytes, verify
from scripts import endpoint_registry as cli
from tests.lead_order_vault.safe_fixture import keys, owners, sign


def _normalize(signature: str) -> str:
    return signature.removeprefix("0x").lower()


@pytest.fixture(autouse=True)
def _fixture_safe_owners(monkeypatch):
    monkeypatch.setattr(reg, "SAFE_OWNERS", tuple(owners(keys())))


def _policy(safe_keys, *, routes=None, issued=1, expires=86401):
    return {
        "scope": {
            "provider": "harvestapi",
            "host": "api.harvestapi.io",
            "auth": "x-api-key",
            "signers": list(owners(safe_keys)),
        },
        "version": 1,
        "issued_at": issued,
        "expires_at": expires,
        "routes": routes if routes is not None else [{"method": "POST", "path": "/v2/search"}],
    }


def _signed(safe_keys, policy):
    return {"policy": policy, "signatures": [_normalize(value) for value in sign(safe_keys, policy)]}


def _script() -> Path:
    return Path(__file__).parents[2] / "scripts" / "endpoint_registry.py"


def test_two_safe_signatures_verify_and_return_scope():
    safe_keys = keys()
    policy = _policy(safe_keys)
    document = _signed(safe_keys, policy)
    assert verify(document, now=2) == policy["scope"]
    assert signing_bytes(policy) == signing_bytes(json.loads(json.dumps(policy)))
    assert all(not value.startswith("0x") and value == value.lower() for value in document["signatures"])


def test_empty_routes_are_a_valid_revoke_policy():
    safe_keys = keys()
    policy = _policy(safe_keys, routes=[])
    assert verify(_signed(safe_keys, policy), now=2)["host"] == "api.harvestapi.io"


def test_get_query_allowlist_is_optional_and_exact():
    safe_keys = keys()
    policy = _policy(safe_keys, routes=[{"method": "GET", "path": "/v2/search", "query": ["q", "region"]}])
    signing_bytes(policy)
    reg.tool_for(policy, "GET", "/v2/search", "q=hello&region=eu")
    with pytest.raises(ValueError):
        reg.tool_for(policy, "GET", "/v2/search", "q=hello&limit=10")


@pytest.mark.parametrize("change", [
    {"expires_at": 365 * 24 * 60 * 60 + 2},
    {"scope": {"provider": "openrouter", "host": "api.harvestapi.io", "auth": "x-api-key", "signers": []}},
    {"routes": [{"method": "PUT", "path": "/v2/search"}]},
    {"routes": [{"method": "GET", "path": "/v2/search?x=1"}]},
])
def test_policy_bounds_are_fail_closed(change):
    safe_keys = keys()
    policy = _policy(safe_keys)
    policy.update(change)
    with pytest.raises(ValueError):
        signing_bytes(policy)


def test_signature_tamper_and_expiry_rejected():
    safe_keys = keys()
    policy = _policy(safe_keys)
    document = _signed(safe_keys, policy)
    document["signatures"][0] = "0" * 130
    with pytest.raises(ValueError):
        verify(document, now=2)
    document = _signed(safe_keys, policy)
    with pytest.raises(ValueError):
        verify(document, now=86401)


def test_cli_message_and_combine_round_trip(tmp_path: Path, capsys):
    safe_keys = keys()
    policy = _policy(safe_keys)
    policy_path = tmp_path / "policy.json"
    policy_path.write_text(json.dumps(policy), encoding="utf-8")
    output = tmp_path / "signed.json"
    signatures = sign(safe_keys, policy)
    assert cli.main(["message", "--input", str(policy_path)]) == 0
    message = capsys.readouterr().out.encode()
    assert message == signing_bytes(policy)
    assert not message.endswith(b"\n")
    assert cli.main([
        "combine", "--policy", str(policy_path), "--signature", signatures[1],
        "--signature", signatures[0], "--now", "2", "--output", str(output),
    ]) == 0
    signed = json.loads(output.read_text(encoding="utf-8"))
    assert signed["policy"] == policy
    assert verify(signed, now=2) == policy["scope"]


def test_cli_prepare_uses_the_reviewed_safe_owners(tmp_path: Path):
    output = tmp_path / "policy.json"
    assert cli.main([
        "prepare", "--provider", "harvestapi",
        "--host", "api.harvestapi.io", "--auth", "x-api-key", "--route", "GET", "/v2/search",
        "--query", "/v2/search", "q", "--output", str(output), "--issued-at", "1",
        "--expires-at", str(365 * 24 * 60 * 60 + 1),
    ]) == 0
    policy = json.loads(output.read_text(encoding="utf-8"))
    assert policy["scope"]["signers"] == list(reg.SAFE_OWNERS)
    assert policy["routes"] == [{"method": "GET", "path": "/v2/search", "query": ["q"]}]


def test_cli_combine_accepts_one_concatenated_safe_signature_value(tmp_path: Path):
    safe_keys = keys()
    policy = _policy(safe_keys)
    policy_path = tmp_path / "policy.json"
    policy_path.write_text(json.dumps(policy), encoding="utf-8")
    output = tmp_path / "signed.json"
    signatures = [_normalize(value) for value in sign(safe_keys, policy)]
    assert cli.main([
        "combine", "--policy", str(policy_path),
        "--signature", "0x" + "".join(reversed(signatures)), "--now", "2",
        "--output", str(output),
    ]) == 0
    signed = json.loads(output.read_text(encoding="utf-8"))
    assert signed["policy"] == policy
    assert verify(signed, now=2) == policy["scope"]


def test_cli_rejects_unknown_tool_grants(tmp_path: Path):
    safe_keys = keys()
    policy = _policy(safe_keys)
    policy["scope"].update(provider="exampledata", host="api.example.com")
    path = tmp_path / "policy.json"
    path.write_text(json.dumps(policy), encoding="utf-8")
    with pytest.raises(SystemExit, match="gateway tool catalog"):
        cli.main(["message", "--input", str(path)])


def test_cli_verify_rejects_a_self_signed_unpinned_scope(tmp_path: Path):
    safe_keys = keys()
    policy = _policy(safe_keys)
    document = _signed(safe_keys, policy)
    document["policy"]["scope"]["signers"] = ["0x" + "00" * 20, "0x" + "11" * 20]
    path = tmp_path / "signed.json"
    path.write_text(json.dumps(document), encoding="utf-8")
    with pytest.raises(SystemExit, match="Safe owners are not pinned"):
        cli.main(["verify", "--input", str(path), "--now", "2"])
