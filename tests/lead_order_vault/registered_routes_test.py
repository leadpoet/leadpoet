"""Signed endpoint updates through the client, key vault and fake provider."""
import copy
import json
import socket
import time

import pytest

from lab_arena.lead_orders.vault_client import VaultClient, VaultUnavailable
from lead_order_vault import endpoint_registry as reg
from lead_order_vault.vault import Vault, VaultError
from tests.lead_order_vault.vault_test import (
    ENCRYPTION, RECEIPTS, TOKEN, FakeProvider, _call, _seal, _check_receipt,
)
from tests.lead_order_vault.safe_fixture import keys as safe_keys, owners, sign as safe_sign


@pytest.fixture
def lab(tmp_path, monkeypatch):
    now = int(time.time())
    keys = safe_keys()
    signers = owners(keys)
    scope = dict(provider="exa", host="api.exa.ai", auth="x-api-key", signers=signers)
    provider = FakeProvider()
    monkeypatch.setenv("LAB_ARENA_STANDING_VAULT", "1")
    monkeypatch.setattr("lab_arena.lead_orders.registry_authority.check_safe", lambda *args: None)
    monkeypatch.setenv("LEADPOET_TOOL_REGISTRY_DIR", str(tmp_path))

    monkeypatch.setenv("LEAD_ORDER_VAULT_CALLER_TOKEN", TOKEN)

    from fastapi.testclient import TestClient
    from lab_arena.api import create_app
    from lab_arena.service import ArenaService
    from lead_order_vault.vault import UpstreamResponse

    def upstream(method, host, path, headers, body, timeout, limit):
        if host != "gateway.subnet71.com":
            return provider(method, host, path, headers, body, timeout, limit)
        assert method == "POST" and path == "/arena/v1/collection/vault/registry"
        response = gateway.request(method, path, headers=headers, content=body)
        assert response.status_code in {200, 403}
        return UpstreamResponse(response.status_code, [], response.content)

    def boot(pins=signers):
        vault = Vault(encryption_key=ENCRYPTION, receipts_key=RECEIPTS, identity={},
                      caller_token=TOKEN, tls_spki_sha256="0"*64, upstream=upstream,
                      registry_signers=pins, registry_database=tmp_path / "versions.sqlite3")
        client = VaultClient({"url": "https://vault.example"}, TOKEN)
        client._identity = {"boot_id": vault.boot_id, "receipts": {"public_key": vault.receipts_public_key}}
        client._post = lambda path, doc, timeout: {
            "/v1/check": vault.check, "/v1/call": vault.call, "/v1/registry": vault.install_registry
        }[path](doc)
        return client, vault

    def policy(version=1, path="/v2/search", *, binding=scope, routes=None):
        data = dict(scope=binding, version=version, issued_at=now-60, expires_at=now+600,
                    routes=[dict(method="POST", path=path)] if routes is None else routes)
        sigs = safe_sign(keys, data)
        doc = dict(policy=data, signatures=sigs)
        (tmp_path / (reg.purpose(binding).split(":")[1]+".json")).write_text(json.dumps(doc))
        return doc

    with TestClient(create_app(object.__new__(ArenaService))) as gateway:
        yield scope, provider, boot, policy


def request(scope, path="/v2/search"):
    sealed = _seal("fixture-vendor-secret", scope["provider"], reg.purpose(scope))
    return _call("https://" + scope["host"] + path, sealed)


def test_reload_and_revocation_survive_restart(lab):
    scope, provider, boot, policy = lab
    client, vault = boot()
    doc = request(scope)
    sealed = doc["headers"]["authorization"][7:]
    with pytest.raises(VaultUnavailable):
        client.call(doc, 5)
    original = policy()
    assert client.check(provider="exa", envelope=sealed)["status"] == "unchecked"
    first = client.call(doc, 5)
    assert _check_receipt(first["receipt"])["registry_version"] == 1
    assert provider.requests[-1]["headers"]["x-api-key"] == "fixture-vendor-secret"
    assert "fixture-vendor-secret" not in json.dumps(first)
    policy(2, "/v3/search")
    with pytest.raises(VaultUnavailable):
        client.call(doc, 5)
    doc["url"] = "https://api.exa.ai/v3/search"
    assert client.call(doc, 5)["status"] == 200
    client.install_registry(policy(3, routes=[]))
    _, restarted = boot()
    for rejected in (original, policy(3), policy(2)):
        with pytest.raises(VaultError):
            restarted.install_registry(rejected)
    assert len(provider.requests) == 2


def test_registry_never_upgrades_old_keys_or_trusts_a_self_signed_scope(lab):
    scope, provider, boot, policy = lab
    _, vault = boot()
    doc = policy()
    with pytest.raises(VaultError):
        boot(())[1].install_registry(doc)
    with pytest.raises(VaultError):
        vault.call(dict(_call("https://api.exa.ai/v2/search", _seal("old", "exa")), registry=doc))
    assert vault.call(request(scope, "/search"))["status"] == 401
    for member in ("signatures", "policy"):
        changed = copy.deepcopy(doc)
        if member == "signatures":
            changed[member][1] = changed[member][0]
        else:
            changed[member]["version"] += 1
        with pytest.raises(VaultError):
            vault.install_registry(changed)
    with pytest.raises(ValueError):
        reg.verify(doc, now=doc["policy"]["expires_at"])
    assert not provider.requests


def test_new_provider_with_no_measured_tool_and_exact_query(lab):
    scope, provider, boot, policy = lab
    _, vault = boot()
    scope = dict(scope, provider="exampledata", host="api.example.com", auth="bearer")
    signed = policy(binding=scope, routes=[dict(method="GET", path="/v1/search", query=["q"])])
    req = dict(request(scope, "/v1/search?q=hello"), method="GET", registry=signed, body_b64=None)
    assert vault.call(req)["status"] == 200
    assert provider.requests[-1]["headers"]["authorization"] == "Bearer fixture-vendor-secret"
    for path in ("/v1/search?q=a&q=b", "/v1/search?redirect=x", "/v1/%73earch", "/v1/search#frag",
                 "/v1/../search", "/v1/search?Q=x", "/v1/search?%71=x"):
        with pytest.raises(VaultError):
            vault.call(dict(req, url="https://api.example.com"+path))
    with pytest.raises(VaultError):
        vault.call(dict(req, url="https://evil.example/v1/search"))
    assert len(provider.requests) == 1


@pytest.mark.parametrize("path", ["/v1/accounts", "/keys", "/management/api", "/v1/..", "/a%2fb", "//evil", "/billing"])
def test_forbidden_shapes(lab, path):
    with pytest.raises(ValueError):
        lab[3](path=path)


def test_no_private_socket(monkeypatch):
    monkeypatch.setattr(socket, "getaddrinfo", lambda *a: [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("169.254.169.254", 443))])
    with pytest.raises(OSError, match="registry_address_denied"):
        reg.public_connection(("api.example.com", 443), 1)


def test_wrong_receipt_refused(lab):
    scope, _, boot, policy = lab
    client, _ = boot()
    policy()
    first = client.call(request(scope), 5)
    client._post = lambda *args: first
    with pytest.raises(VaultUnavailable, match="receipt_invalid"):
        client.call(request(scope), 5)

def test_seal_requires_attested_signer_match_before_reading_key(lab):
    from lead_order_vault import cli, envelope
    scope, _, boot, _ = lab
    vault = boot()[1]
    identity = dict(vault.identity(), encryption={"public_key": envelope.compressed(ENCRYPTION.public_key()).hex()})
    args = dict(provider="exa", hotkey="5" + "F"*47, scope=scope, identity=identity)
    with pytest.raises(ValueError, match="registry_scope_or_boot_mismatch"):
        cli.seal_key(**dict(args, identity=dict(identity, tool_registry_v1=[])),
                     read_secret=lambda _: pytest.fail("untrusted boot requested a secret"))
    sealed = cli.seal_key(**args, read_secret=lambda _: "fixture")
    assert envelope.read_header(sealed["envelope"])[0].purpose == reg.purpose(scope)


def test_install_publishes_before_vault_confirmation(lab, monkeypatch, tmp_path):
    from scripts import endpoint_registry as operator
    from lead_order_vault import trust
    scope, _, boot, policy = lab
    client, _ = boot()
    monkeypatch.setenv("LEAD_ORDER_VAULT_CALLER_TOKEN", TOKEN)
    monkeypatch.setattr(trust, "load_deployment", lambda: {})
    monkeypatch.setattr("lab_arena.lead_orders.vault_client.VaultClient", lambda *a: client)
    source = tmp_path / "candidate.json"
    target = tmp_path / (reg.purpose(scope).split(":")[1]+".json")
    old = policy()
    newer = policy(2, routes=[])
    source.write_text(json.dumps(newer))
    target.write_text(json.dumps(old))
    with pytest.raises(SystemExit, match="owners are not pinned"):
        operator.main(["install", "--input", str(source)])
    assert json.loads(target.read_bytes()) == old
    monkeypatch.setattr(reg, "SAFE_OWNERS", tuple(scope["signers"]))
    assert operator.main(["install", "--input", str(source)]) == 0
    assert target.stat().st_mode & 0o777 == 0o640
    assert json.loads(target.read_bytes()) == newer
    source.write_text(json.dumps(old))
    with pytest.raises(SystemExit, match="registry_rollback"):
        operator.main(["install", "--input", str(source)])
    assert json.loads(target.read_bytes()) == newer


def test_fresh_vault_disk_cannot_replay_revoked_grant(lab, tmp_path, monkeypatch):
    scope, provider, boot, policy = lab
    original = policy()
    req = dict(request(scope), registry=original)
    _, vault = boot()
    assert vault.call(req)["status"] == 200
    policy(2, routes=[])
    _, restored = boot()
    restored._registry_database = tmp_path / "empty-disk.sqlite3"
    with pytest.raises(VaultError, match="registry_inactive"):
        restored.call(req)
    monkeypatch.setenv("LEAD_ORDER_VAULT_CALLER_TOKEN", "wrong" * 10)
    policy(3)
    with pytest.raises(VaultError, match="registry_inactive"):
        restored.call(dict(req, registry=policy(3)))
    assert len(provider.requests) == 1


def test_stale_gateway_ack_is_rejected(lab):
    scope, provider, boot, policy = lab
    _, vault = boot()
    req = dict(request(scope), registry=policy())
    real = vault._upstream
    replies = []

    def replay(*args):
        if args[1] != "gateway.subnet71.com":
            return real(*args)
        if not replies:
            replies.append(real(*args))
        return replies[0]

    vault._upstream = replay
    assert vault.call(req)["status"] == 200
    with pytest.raises(VaultError, match="registry_inactive"):
        vault.call(req)
    assert len(provider.requests) == 1


def test_unpublished_newer_grant_cannot_disable_current_policy(lab):
    scope, provider, boot, policy = lab
    _, vault = boot()
    future = policy(10)
    active = policy(1)
    with pytest.raises(VaultError, match="registry_inactive"):
        vault.call(dict(request(scope), registry=future))
    with pytest.raises(VaultError, match="registry_inactive"):
        vault.install_registry(future)
    assert vault.call(dict(request(scope), registry=active))["status"] == 200
    assert len(provider.requests) == 1


def test_standing_vault_off_blocks_registry_even_with_token(lab, monkeypatch):
    scope, provider, boot, policy = lab
    _, vault = boot()
    signed = policy()
    monkeypatch.setenv("LAB_ARENA_STANDING_VAULT", "0")
    with pytest.raises(VaultError, match="registry_inactive"):
        vault.call(dict(request(scope), registry=signed))
    assert not provider.requests


def test_gateway_refuses_rotated_safe_before_ack_or_first_use(lab, monkeypatch):
    from lab_arena.lead_orders import registry_authority as authority
    scope, provider, boot, policy = lab
    _, vault = boot()
    signed = policy(41)

    def rotated(*args):
        raise ValueError("registry_safe_changed")

    monkeypatch.setattr(authority, "check_safe", rotated)
    with pytest.raises(VaultError, match="registry_inactive"):
        vault.install_registry(signed)
    with pytest.raises(VaultError, match="registry_inactive"):
        vault.call(dict(request(scope), registry=signed))
    assert not provider.requests


def test_confirmed_owner_cache_expires_and_does_not_cache_failures(lab, monkeypatch):
    from types import SimpleNamespace
    from lab_arena.lead_orders import registry_authority as authority
    scope, provider, boot, policy = lab
    _, vault = boot()
    signed = policy(42)
    req = dict(request(scope), registry=signed)
    clock = SimpleNamespace(monotonic=lambda: 1200, time=time.time)
    monkeypatch.setattr(authority, "time", clock)
    checks = []

    def check(*args):
        checks.append(True)
        if len(checks) == 2:
            raise ValueError("unavailable")

    monkeypatch.setattr(authority, "check_safe", check)
    vault.call(req)
    vault.call(req)
    assert len(checks) == 1
    clock.monotonic = lambda: 1500
    with pytest.raises(VaultError, match="registry_inactive"):
        vault.call(req)
    vault.call(req)
    assert len(provider.requests) == len(checks) == 3
