"""The key vault opens a miner's key only for its own provider and host, and signs what it did."""

from __future__ import annotations

import base64
import contextlib
import hashlib
import http.client
import json
import socket
import ssl
import threading
import time
import urllib.error
import urllib.request

import pytest
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import ec, utils

from lead_order_vault import chain, cli, trust
from lead_order_vault import envelope as env
from lead_order_vault.vault import (
    CALLER_HEADER, ENCRYPTION_DOMAIN, IDENTITY_SCHEMA, RECEIPTS_DOMAIN, BoundedServer, UpstreamError, UpstreamResponse, Vault,
    VaultError, canonical, make_handler, tls_server_context,
)

HOTKEY = "5" + "F" * 47
OTHER_HOTKEY = "5" + "G" * 47
TOKEN = "t" * 40
OPENROUTER_KEY = "sk-or-v1-" + "a" * 64
MANAGEMENT_KEY = "sk-or-v1-" + "b" * 64
DEEPLINE_KEY = "dl_" + "c" * 40


def _key(seed: int) -> ec.EllipticCurvePrivateKey:
    return ec.derive_private_key(seed, ec.SECP256K1())


def _compressed(key) -> bytes:
    return key.public_key().public_bytes(serialization.Encoding.X962, serialization.PublicFormat.CompressedPoint)


ENCRYPTION = _key(0x1111)
RECEIPTS = _key(0x2222)
VAULT_KEY = _compressed(ENCRYPTION).hex()


class FakeProvider:
    def __init__(self, responses=None):
        self.requests = []
        self.responses = responses or {}

    def __call__(self, method, host, target, headers, body, timeout, max_bytes):
        self.requests.append({"method": method, "host": host, "target": target, "headers": dict(headers), "body": body})
        result = self.responses.get(target, UpstreamResponse(200, [("Content-Type", "application/json")], b'{"ok":true}'))
        if isinstance(result, Exception):
            raise result
        return result


def _vault(provider=None) -> Vault:
    return Vault(encryption_key=ENCRYPTION, receipts_key=RECEIPTS, identity={"app_id": "ab" * 20},
                 caller_token=TOKEN, tls_spki_sha256="0" * 64, upstream=provider or FakeProvider(),
                 clock=lambda: 1_800_000_000)


def _seal(secret, provider="openrouter", purpose="runtime", hotkey=HOTKEY, vault_key=VAULT_KEY):
    return env.seal(secret, env.Header(provider, purpose, hotkey, vault_key))


def _call(url="https://openrouter.ai/api/v1/chat/completions", sealed=None, **extra):
    request = {"method": "POST", "url": url,
               "headers": {"authorization": "Bearer " + (sealed or _seal(OPENROUTER_KEY)), "content-type": "application/json"},
               "body_b64": base64.b64encode(b'{"model":"x"}').decode(), "timeout_seconds": 120}
    request.update(extra)
    return request


def _check_receipt(receipt):
    public = ec.EllipticCurvePublicKey.from_encoded_point(ec.SECP256K1(), bytes.fromhex(receipt["public_key"]))
    public.verify(bytes.fromhex(receipt["signature"]), canonical(receipt["document"]), ec.ECDSA(hashes.SHA256()))
    assert receipt["public_key"] == _compressed(RECEIPTS).hex()
    return receipt["document"]


# -- envelope -------------------------------------------------------------------


def test_envelope_round_trip_and_header_binding():
    sealed = _seal(OPENROUTER_KEY)
    assert OPENROUTER_KEY not in sealed
    secret, header = env.open_envelope(sealed, ENCRYPTION)
    assert secret == OPENROUTER_KEY and header == env.Header("openrouter", "runtime", HOTKEY, VAULT_KEY)


@pytest.mark.parametrize("field,value", [("provider", "deepline"), ("miner_hotkey", OTHER_HOTKEY), ("purpose", "management")])
def test_editing_the_public_header_breaks_the_envelope(field, value):
    _, document = env.read_header(_seal(OPENROUTER_KEY))
    document[field] = value
    raw = json.dumps(document, sort_keys=True, separators=(",", ":")).encode()
    forged = env.PREFIX + base64.urlsafe_b64encode(raw).decode().rstrip("=")
    with pytest.raises(env.EnvelopeError, match="envelope_tampered"):
        env.open_envelope(forged, ENCRYPTION)


def test_an_encoded_key_after_a_stray_percent_or_encoded_twice_is_an_echo():
    from lead_order_vault.vault import echoes, header_echoes

    secret = "1ab+c/=Z"
    for body in (b"%41ab%2Bc%2F%3DZ", b'{"u":"%41ab%2Bc%2F%3DZ"}', b'{"u":"\\u0025%41ab%2Bc%2F%3DZ"}',
                 b'{"u":"1ab%252Bc%252F%253DZ"}', b'{"u":"\\u00311ab%252Bc%252F%253DZ"}'):  # encoded twice
        assert echoes(secret, body)
    assert header_echoes(secret, [("location", "/x?k=%41ab%2Bc%2F%3DZ")])


def test_an_envelope_opens_only_to_a_key_a_header_can_carry():
    for secret in ("sk-or\r\nx: y", "Bearer sk-or-v1-a", "kéy"):
        with pytest.raises(env.EnvelopeError, match="secret_invalid"):
            _seal(secret)
    nested = env.PREFIX + base64.urlsafe_b64encode(b"[" * 3000).decode().rstrip("=")
    with pytest.raises(env.EnvelopeError, match="envelope_invalid"):
        env.read_header(nested)


def test_envelope_for_another_vault_is_refused():
    with pytest.raises(env.EnvelopeError, match="sealed_to_another_vault"):
        env.open_envelope(_seal(OPENROUTER_KEY, vault_key=_compressed(_key(0x3333)).hex()), ENCRYPTION)


def test_deepline_cannot_have_a_management_envelope():
    with pytest.raises(env.EnvelopeError, match="purpose_invalid"):
        _seal(DEEPLINE_KEY, provider="deepline", purpose="management")


# -- chain ------------------------------------------------------------------------


def test_chain_matches_the_dstack_reference_vector():
    # From dstack's key-provenance spec: app root key 0x1a2b..., domain "storage-encryption".
    root = _key(0x1A2B3C4D5E6F7A8B9C0D1E2F3A4B5C6D7E8F9A0B1C2D3E4F5A6B7C8D9E0F1A2B)
    link0 = bytes.fromhex(
        "5b6193729ce7976ec67863f21692d4b98c69832698aae8e001a7d33a6f818b6e"
        "46ca950725b6e90e8ca9bcf394abd03ce264bf9b7eec1e91693247f9dd53c26901")
    public_key = bytes.fromhex("03d962450a41748021c8b02787ac36ce642ff0ae25f4c55019eb527e1112cfd764")
    assert chain.keccak256(b"").hex() == "c5d2460186f7233c927e7db2dcc703c0e500b653ca82273b7bfad8045d85a470"
    assert chain.app_root_key(algorithm="secp256k1", domain="storage-encryption",
                              public_key=public_key, link0=link0) == _compressed(root)


def _sign(key, digest: bytes) -> bytes:
    """A 65-byte r||s||v signature like dstack's, with v found by recovery."""

    r, s = utils.decode_dss_signature(key.sign(digest, ec.ECDSA(utils.Prehashed(hashes.SHA256()))))
    n = 0xFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFEBAAEDCE6AF48A03BBFD25E8CD0364141
    s = min(s, n - s)
    for v in range(4):
        candidate = r.to_bytes(32, "big") + s.to_bytes(32, "big") + bytes([v])
        try:
            if chain.recover(digest, candidate) == _compressed(key):
                return candidate
        except chain.ChainError:
            continue
    raise AssertionError("no recovery id")


KMS_ROOT = _key(0x4444)
APP_ROOT = _key(0x5555)
APP_ID = bytes.fromhex("ab" * 20)


def _issued(key, domain, app_root=APP_ROOT, kms_root=KMS_ROOT, app_id=APP_ID):
    public_key = _compressed(key)
    link0 = _sign(app_root, chain.keccak256(chain.claim_message("secp256k1", domain, public_key)))
    link1 = _sign(kms_root, chain.keccak256(chain.issued_message(app_id, _compressed(app_root))))
    return {"domain": domain, "algorithm": "secp256k1", "public_key": public_key.hex(),
            "signature_chain": [link0.hex(), link1.hex()]}


DEPLOYMENT = {"url": "https://vault.example", "app_id": APP_ID.hex(), "kms_root_public_key": _compressed(KMS_ROOT).hex(),
              "kms_contract": chain.BASE_KMS, "chain": "base"}


def _identity(**changes):
    identity = {"schema": IDENTITY_SCHEMA, "app_id": APP_ID.hex(), "encryption": _issued(ENCRYPTION, ENCRYPTION_DOMAIN),
                "receipts": _issued(RECEIPTS, RECEIPTS_DOMAIN)}
    identity.update(changes)
    return identity


def test_trust_accepts_keys_the_kms_issued_to_our_app():
    assert trust.verified_identity(DEPLOYMENT, _identity())["encryption"]["public_key"] == VAULT_KEY


@pytest.mark.parametrize("changes,message", [
    ({"encryption": None}, "not the expected kind"),
    ({"app_id": "cd" * 20}, "different app id"),
    ({"schema": "something.else"}, "not an identity document"),
])
def test_trust_refuses_a_wrong_identity(changes, message):
    identity = _identity(**changes)
    with pytest.raises(trust.TrustError, match=message):
        trust.verified_identity(DEPLOYMENT, identity)


@pytest.mark.parametrize("issued", [
    lambda: _issued(ENCRYPTION, ENCRYPTION_DOMAIN, kms_root=_key(0x6666)),  # someone else's KMS
    lambda: _issued(ENCRYPTION, ENCRYPTION_DOMAIN, app_id=bytes.fromhex("cd" * 20)),  # another app
    lambda: _issued(ENCRYPTION, "leadpoet/other"),  # another key domain, relabelled
    lambda: dict(_issued(ENCRYPTION, ENCRYPTION_DOMAIN), public_key=_compressed(_key(0x7777)).hex()),  # swapped key
])
def test_trust_refuses_a_key_the_kms_did_not_issue_to_our_app(issued):
    key = dict(issued(), domain=ENCRYPTION_DOMAIN)
    with pytest.raises(trust.TrustError, match="does not chain"):
        trust.verified_identity(DEPLOYMENT, _identity(encryption=key))


def test_trust_refuses_until_deployed(tmp_path):
    path = tmp_path / "deployment.json"
    path.write_text(json.dumps(dict(DEPLOYMENT, url=None)))
    with pytest.raises(trust.TrustError, match="not deployed"):
        trust.load_deployment(path)


COMPOSE_HASH = "cc" * 32


def _boot_deployment(url, spki):
    return dict(DEPLOYMENT, url=url, compose_hash=COMPOSE_HASH, os_image_hash=trust.PRODUCTION_OS,
                kms_ca_public_key="04" * 65, verified_tls_spki_sha256=spki)


def _base(monkeypatch, *, root=None, registered=True, approved=True, chain_id=8453, epoch=None,
          kms=None, compose_hash=None, implementation=chain._LEGACY_BASE_KMS_IMPLEMENTATION):
    """A fake Base RPC that answers what the KMS and app contracts would."""

    root = root if root is not None else bytes.fromhex(DEPLOYMENT["kms_root_public_key"])
    word = lambda flag: "0x" + (int(flag)).to_bytes(32, "big").hex()
    kms = kms or DEPLOYMENT["kms_contract"]
    # kmsInfo() returns four ABI-encoded dynamic byte strings.
    values = [root, bytes.fromhex("04" * 65), b"", b""]
    offsets, body = b"", b""
    for v in values:
        offsets += (128 + len(body)).to_bytes(32, "big")
        body += len(v).to_bytes(32, "big") + v + b"\0" * (-len(v) % 32)
    kms_info = (offsets + body).hex()
    selector = lambda signature: "0x" + chain.keccak256(signature.encode())[:4].hex()
    answers = {(kms, selector("kmsInfo()")): "0x" + kms_info,
               (kms, selector("registeredApps(address)") + "00" * 12 + APP_ID.hex()): word(registered),
               ("0x" + APP_ID.hex(), selector("allowedComposeHashes(bytes32)") + (compose_hash or COMPOSE_HASH)): word(approved),
               ("0x" + APP_ID.hex(), selector("owner()")): "0x" + "00" * 12 + "99" * 20}
    if epoch is not None:  # a KMS from before app epochs has no currentAppEpoch
        answers[(kms, selector("currentAppEpoch(address)") + "00" * 12 + APP_ID.hex())] = \
            "0x" + epoch.to_bytes(32, "big").hex()

    def rpc(url, method, params):
        if method == "eth_chainId":
            return hex(chain_id)
        if method == "eth_getStorageAt" and params == [kms, chain._IMPLEMENTATION_SLOT, "latest"]:
            return implementation
        answer = answers.get((params[0]["to"], params[0]["data"]))
        if answer is None:
            raise chain.ChainError("rpc_error")  # what _rpc raises when a call reverts
        return answer

    monkeypatch.setattr(chain, "_rpc", rpc)


@pytest.mark.parametrize("epoch", [None, 0])
def test_trust_reads_base_itself(monkeypatch, epoch):
    _base(monkeypatch, epoch=epoch)
    assert trust.on_chain(DEPLOYMENT, _identity(compose_hash=COMPOSE_HASH), "rpc") == "0x" + "99" * 20


@pytest.mark.parametrize("fault", [None, "duplicate", "missing", "wrong_network", "revoked", "epoch",
                                  "wrong_root", "wrong_build", "noninteger_id", "throttled_epoch", "legacy"])
def test_standing_owner_reads_one_complete_independent_base_batch(monkeypatch, fault):
    import io

    _base(monkeypatch, registered=fault != "revoked", approved=fault != "wrong_build",
          root=_compressed(_key(0x6666)) if fault == "wrong_root" else None,
          chain_id=1 if fault == "wrong_network" else 8453, epoch=1 if fault == "epoch" else 0)
    source = chain._rpc
    seen = []
    def respond(request, timeout):
        doc = json.loads(request.data)
        seen.append(doc)
        assert isinstance(doc, list) and len(doc) == 6
        replies = [{"id": x["id"], "jsonrpc": "2.0", "result": source("base", x["method"], x["params"])}
                   for x in reversed(doc)]
        if fault == "missing":
            replies.pop()
        elif fault == "duplicate":
            replies[-1] = replies[0]
        elif fault == "noninteger_id":
            replies[-1]["id"] = True
        elif fault in ("throttled_epoch", "legacy"):
            epoch_reply = next(r for r in replies if r["id"] == 4)
            del epoch_reply["result"]
            epoch_reply["error"] = ({"code": -32005, "message": "rate limited"} if fault == "throttled_epoch"
                                   else {"code": 3, "message": "execution reverted"})
        return io.BytesIO(json.dumps(replies).encode())

    monkeypatch.setattr(chain.urllib.request, "urlopen", respond)
    if fault not in (None, "legacy"):
        with pytest.raises(trust.TrustError):
            trust.on_chain(DEPLOYMENT, _identity(compose_hash=COMPOSE_HASH), "https://example.test", batch=True)
    else:
        assert trust.on_chain(DEPLOYMENT, _identity(compose_hash=COMPOSE_HASH), "https://example.test", batch=True) == "0x" + "99" * 20
    assert len(seen) == 1


@pytest.mark.parametrize("changes,reason", [
    ({"root": _compressed(_key(0x6666))}, "kms_root_mismatch"),  # deployment.json names another KMS root
    ({"registered": False}, "app_not_registered"),
    ({"approved": False}, "compose_hash_not_approved"),  # a build the owner never approved on Base
    ({"chain_id": 1}, "wrong_chain"),
    ({"epoch": 1}, "app_epoch_unsupported"),
    ({"implementation": "0x" + "99" * 32}, "app_epoch_unverified"),
])
def test_trust_refuses_what_base_does_not_confirm(monkeypatch, changes, reason):
    _base(monkeypatch, **changes)
    with pytest.raises(trust.TrustError, match=reason):
        trust.on_chain(DEPLOYMENT, _identity(compose_hash=COMPOSE_HASH), "rpc")


def test_cli_verify_reports_what_base_confirmed(monkeypatch, capsys):
    _base(monkeypatch)
    identity = _identity(compose_hash=COMPOSE_HASH, tls={"document": {"spki_sha256": "ab" * 32}})
    monkeypatch.setattr(trust, "load_deployment", lambda: DEPLOYMENT)
    monkeypatch.setattr(trust, "connect", lambda deployment: (identity, None))
    assert cli.main(["verify"]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["kms_contract"] == DEPLOYMENT["kms_contract"] and report["app_owner"] == "0x" + "99" * 20
    _base(monkeypatch, approved=False)
    assert cli.main(["verify"]) == 1


def test_cli_seals_both_openrouter_keys_to_the_verified_vault():
    secrets = iter([OPENROUTER_KEY, MANAGEMENT_KEY])
    sealed = cli.seal_key(provider="openrouter", hotkey=HOTKEY, identity=_identity(), read_secret=lambda _: next(secrets))
    assert env.open_envelope(sealed["envelope"], ENCRYPTION)[0] == OPENROUTER_KEY
    assert env.open_envelope(sealed["management_envelope"], ENCRYPTION)[1].purpose == "management"
    assert sealed["key_fingerprint"] == env.fingerprint("openrouter", OPENROUTER_KEY)


# -- call -------------------------------------------------------------------------


def test_call_swaps_the_envelope_for_the_key_and_signs_a_receipt():
    provider = FakeProvider()
    vault = _vault(provider)
    result = vault.call(_call())
    sent = provider.requests[0]
    assert sent["host"] == "openrouter.ai" and sent["target"] == "/api/v1/chat/completions"
    assert sent["headers"]["authorization"] == "Bearer " + OPENROUTER_KEY
    assert result["status"] == 200 and base64.b64decode(result["body_b64"]) == b'{"ok":true}'
    receipt = _check_receipt(result["receipt"])
    assert receipt["key_fingerprint"] == env.fingerprint("openrouter", OPENROUTER_KEY)
    assert receipt["miner_hotkey"] == HOTKEY and "sequence" not in receipt and receipt["key_sequence"] == 1
    assert receipt["request_sha256"] == hashlib.sha256(b'{"model":"x"}').hexdigest()
    assert receipt["response_sha256"] == hashlib.sha256(b'{"ok":true}').hexdigest()
    assert OPENROUTER_KEY not in json.dumps(result)


DEEPLINE_TOOL = "https://code.deepline.com/api/v2/integrations/harvestapi_get_profile/execute"


@pytest.mark.parametrize("method,url,provider,code", [
    ("POST", "https://evil.example/api/v1/chat/completions", "openrouter", "host_not_allowed"),
    ("POST", "http://openrouter.ai/api/v1/chat/completions", "openrouter", "host_not_allowed"),
    ("POST", "https://openrouter.ai:8443/api/v1/chat/completions", "openrouter", "host_not_allowed"),
    ("POST", "https://user@openrouter.ai/api/v1/chat/completions", "openrouter", "host_not_allowed"),
    ("POST", "https://openrouter.ai.evil.example/api/v1/chat", "openrouter", "host_not_allowed"),
    ("POST", "https://openrouter.ai/api/v1/keys", "openrouter", "path_not_allowed"),
    ("POST", "https://openrouter.ai/api/v1/Keys/abc", "openrouter", "path_not_allowed"),
    ("POST", "https://openrouter.ai/api/v1/credits/coinbase", "openrouter", "path_not_allowed"),
    ("POST", "https://openrouter.ai/api/v1/%6beys", "openrouter", "path_not_allowed"),
    ("POST", "https://openrouter.ai/api/v1/x/../keys", "openrouter", "path_not_allowed"),
    ("POST", "https://openrouter.ai/api/v1/chat/completions?x=1", "openrouter", "path_not_allowed"),
    ("POST", "https://openrouter.ai/api/v1/responses", "openrouter", "path_not_allowed"),
    ("POST", DEEPLINE_TOOL, "openrouter", "provider_mismatch"),  # a key works only on its own host
    ("POST", "https://code.deepline.com/api/v2/integrations/Bad-Tool/execute", "deepline", "path_not_allowed"),
    ("POST", "https://code.deepline.com/api/v2/billing/top-up", "deepline", "path_not_allowed"),
    ("GET", "https://code.deepline.com/api/v2/billing/balance", "deepline", "path_not_allowed"),
    ("POST", "https://code.deepline.com/api/v2/plays/run", "deepline", "path_not_allowed"),
    ("POST", DEEPLINE_TOOL + "/x", "deepline", "path_not_allowed"),
    ("GET", DEEPLINE_TOOL, "deepline", "path_not_allowed"),
])
def test_a_key_reaches_only_its_own_allowed_routes(method, url, provider, code):
    upstream = FakeProvider()
    key = OPENROUTER_KEY if provider == "openrouter" else DEEPLINE_KEY
    request = _call(url=url, sealed=_seal(key, provider=provider), method=method)
    if method == "GET":
        request.pop("body_b64")
    with pytest.raises(VaultError, match=code):
        _vault(upstream).call(request)
    assert upstream.requests == []


def test_the_management_key_never_makes_a_call():
    provider = FakeProvider()
    result = _vault(provider).call(_call(sealed=_seal(MANAGEMENT_KEY, purpose="management")))
    assert result["status"] == 401 and result["receipt"] is None and provider.requests == []


def test_an_unusable_envelope_answers_401_without_sending():
    provider = FakeProvider()
    other_vault = _compressed(_key(0x3333)).hex()
    result = _vault(provider).call(_call(sealed=_seal(OPENROUTER_KEY, vault_key=other_vault)))
    assert result["status"] == 401 and provider.requests == []


def test_a_plain_key_is_refused():
    request = _call()
    request["headers"]["authorization"] = "Bearer " + OPENROUTER_KEY
    with pytest.raises(VaultError, match="credential_missing"):
        _vault().call(request)


def test_only_allowed_headers_reach_the_provider():
    provider = FakeProvider()
    request = _call()
    request["headers"].update({"Host": "evil.example", "Cookie": "a=b", "Accept-Encoding": "gzip",
                               "X-HTTP-Method-Override": "DELETE", "X-Original-URL": "/api/v1/keys",
                               "Accept": "application/json"})
    _vault(provider).call(request)
    assert set(provider.requests[0]["headers"]) == {"authorization", "content-type", "accept"}
    request["headers"]["Authorization"] = "Bearer x"
    with pytest.raises(VaultError, match="headers_invalid"):
        _vault(provider).call(request)


def test_a_coded_provider_body_is_withheld_when_it_cannot_be_inspected():
    response = UpstreamResponse(200, [("Content-Encoding", "gzip")], b"opaque provider bytes")
    result = _vault(FakeProvider({"/api/v1/chat/completions": response})).call(_call())
    assert "body_b64" not in result
    assert result["transport_error"] == "response_encoding_unsupported"
    assert _check_receipt(result["receipt"])["response_status"] == 200


@pytest.mark.parametrize("headers,body", [
    ([], b'{"your_key":"' + OPENROUTER_KEY.encode() + b'"}'),
    ([], b'{"k":"' + "".join("\\u%04x" % ord(c) for c in OPENROUTER_KEY).encode() + b'"}'),
    ([], b"key=" + "".join("%%%02X" % ord(c) for c in OPENROUTER_KEY).encode()),
    ([("X-Echo", "%73" + OPENROUTER_KEY[1:])], b"{}"),
    # A streamed answer: one JSON document per data: line.
    ([], b'data: {"k":"' + "".join("\\u%04x" % ord(c) for c in OPENROUTER_KEY).encode() + b'"}\n\ndata: [DONE]\n'),
])
def test_a_response_that_echoes_the_key_is_withheld(headers, body):
    echo = UpstreamResponse(200, headers, body)
    result = _vault(FakeProvider({"/api/v1/chat/completions": echo})).call(_call())
    assert result["status"] == 502 and OPENROUTER_KEY not in json.dumps(result)
    assert _check_receipt(result["receipt"])["outcome"] == "key_echo_withheld"


@pytest.mark.parametrize("failure", [UpstreamError("upstream_unavailable", 200), AttributeError("surprise")])
def test_every_failed_call_still_gets_a_receipt(failure):
    result = _vault(FakeProvider({"/api/v1/chat/completions": failure})).call(_call())
    assert result["transport_error"] == "upstream_unavailable"
    assert _check_receipt(result["receipt"])["outcome"] == "transport_error"


def test_bad_caller_token_is_refused():
    vault = _vault()
    for token in (None, "", "t" * 39, "u" * 40):
        with pytest.raises(VaultError, match="caller_unauthorized"):
            vault.authorize(token)
    vault.authorize(TOKEN)


# -- check ------------------------------------------------------------------------


WORKSPACE = "11111111-2222-4333-8444-555555555555"


def _openrouter_provider(current=None, managed=None, status=200, workspace=None, destinations=None):
    runtime_hash = hashlib.sha256(OPENROUTER_KEY.encode()).hexdigest()
    current = current if current is not None else {"data": {
        "disabled": False, "is_management_key": False, "limit_remaining": 5, "workspace_id": WORKSPACE}}
    managed = managed if managed is not None else {"data": {
        "hash": runtime_hash, "disabled": False, "workspace_id": WORKSPACE}}
    # OpenRouter leaves the broadcast flag on after the last destination is deleted.
    kept = {"data": {"id": WORKSPACE, "is_observability_io_logging_enabled": False,
                     "is_observability_broadcast_enabled": True, "is_data_discount_logging_enabled": False,
                     **(workspace or {})}}
    destinations = destinations if destinations is not None else {"data": [], "total_count": 0}
    return FakeProvider({
        "/api/v1/key": UpstreamResponse(status, [], json.dumps(current).encode()),
        "/api/v1/keys/" + runtime_hash: UpstreamResponse(200, [], json.dumps(managed).encode()),
        "/api/v1/workspaces/" + WORKSPACE: UpstreamResponse(200, [], json.dumps(kept).encode()),
        "/api/v1/observability/destinations?workspace_id=" + WORKSPACE:
            UpstreamResponse(200, [], json.dumps(destinations).encode()),
    })


def _check_request(**changes):
    request = {"provider": "openrouter", "envelope": _seal(OPENROUTER_KEY),
               "management_envelope": _seal(MANAGEMENT_KEY, purpose="management")}
    request.update(changes)
    return request


def test_standing_preflight_binds_miner_consent_and_allows_only_free_ownership_reads(monkeypatch):
    from bittensor_wallet import Keypair
    from lab_arena import collection_intake as intake, contracts
    from lab_arena.lead_orders.vault_client import VaultClient, VaultTransport, VaultUnavailable
    from scripts import check_standing_vault as preflight

    miner = Keypair.create_from_uri("//StandingVaultTest")
    keys = {"openrouter_api_key": OPENROUTER_KEY, "openrouter_management_key": MANAGEMENT_KEY}

    def consent(payer, cap):
        signed = contracts.build_signed_request(
            scope=intake.SCOPE["register"], round_id=intake.scope_id("live"), hotkey=payer.ss58_address,
            body={"credentials_sha256": contracts.document_hash(keys), "terms_sha256": intake.POOL_TERMS_BY_RATE[15000][1],
                  "task_scope": intake.POOL_SCOPE, "spend_limit_microusd": cap, "priority": 1},
            timestamp=1234, sign_message=lambda m: payer.sign(m).hex(),
        )
        return preflight.registration(signed)

    intake.register_signatures()
    signed = consent(miner, 300000)
    tampered = dict(signed, body=dict(signed["body"], spend_limit_microusd=300001))
    with pytest.raises(contracts.ArenaSignatureError):
        preflight.registration(tampered)
    assert preflight.registration(signed) == signed
    with pytest.raises(ValueError, match="keys differ"):
        preflight.seal_funding(signed, _identity(), lambda prompt: "wrong key")

    upstream = _openrouter_provider()
    first, tls = _tls_vault(upstream)
    supplied = iter(keys.values())
    sealed = preflight.seal_funding(signed, first.identity(), lambda prompt: next(supplied))
    _base(monkeypatch)
    for vault, context in ((first, tls), _tls_vault(upstream)):
        with _serving(make_handler(vault), context) as (_, url):
            client = VaultClient(_boot_deployment(url, context[1]), TOKEN)
            start = len(upstream.requests)
            for other in (consent(miner, 300001), consent(Keypair.create_from_uri("//OtherStanding"), 300000)):
                with pytest.raises(VaultUnavailable):
                    client.check(**sealed, standing_consent=other)
            purpose = env.standing_purpose("runtime", contracts.document_hash(signed))
            wrong_miner = _seal(OPENROUTER_KEY, purpose=purpose, hotkey=OTHER_HOTKEY)
            with pytest.raises(VaultUnavailable):
                client.check(**dict(sealed, envelope=wrong_miner), standing_consent=signed)
            wrong_key = _seal(MANAGEMENT_KEY, purpose=purpose, hotkey=miner.ss58_address)
            with pytest.raises(VaultUnavailable):
                client.check(**dict(sealed, envelope=wrong_key), standing_consent=signed)
            with pytest.raises(VaultUnavailable):
                client.check(**sealed)
            with pytest.raises(VaultUnavailable):
                client.check(**_check_request(), standing_consent=signed)
            denied = _send(VaultTransport(client), sealed=sealed["envelope"])
            assert denied.status == 401 and denied.vault_receipt is None
            assert len(upstream.requests) == start
            verified = client.check(**sealed, standing_consent=signed)
            assert verified["status"] == "valid" and verified["miner_hotkey"] == miner.ss58_address
            assert len(upstream.requests) == start + 4
            assert all(r["method"] == "GET" for r in upstream.requests)


def test_check_validates_openrouter_ownership_with_the_management_key():
    provider = _openrouter_provider()
    result = _vault(provider).check(_check_request())
    assert result == {"status": "valid", "provider": "openrouter", "miner_hotkey": HOTKEY,
                      "key_fingerprint": env.fingerprint("openrouter", OPENROUTER_KEY)}
    # The runtime key answers for itself; ownership, the workspace's logging
    # switches and its trace destinations are read with the management key.
    assert [r["headers"]["authorization"] for r in provider.requests] == [
        "Bearer " + OPENROUTER_KEY] + ["Bearer " + MANAGEMENT_KEY] * 3
    assert [r["target"] for r in provider.requests][2:] == [
        "/api/v1/workspaces/" + WORKSPACE, "/api/v1/observability/destinations?workspace_id=" + WORKSPACE]


@pytest.mark.parametrize("provider,reason", [
    (lambda: _openrouter_provider(status=401), "openrouter_api_key_invalid"),
    (lambda: _openrouter_provider(current={"data": {"is_management_key": True}}), "openrouter_api_key_invalid"),
    (lambda: _openrouter_provider(current={"data": {"is_management_key": False, "limit_remaining": 0}}), "openrouter_api_key_no_credit"),
    (lambda: _openrouter_provider(managed={"data": {"hash": "0" * 64}}), "openrouter_management_key_invalid"),
    # A workspace that stores or forwards prompts may not fund work.
    (lambda: _openrouter_provider(workspace={"is_observability_io_logging_enabled": True}), "openrouter_logging_enabled"),
    (lambda: _openrouter_provider(workspace={"is_data_discount_logging_enabled": True}), "openrouter_data_sharing_enabled"),
    (lambda: _openrouter_provider(destinations={"data": [{"id": "dst_1", "enabled": False}], "total_count": 1}),
     "openrouter_trace_destination_present"),
])
def test_check_reports_invalid_keys(provider, reason):
    result = _vault(provider()).check(_check_request())
    assert result["status"] == "invalid" and result["reason"] == reason


@pytest.mark.parametrize("provider", [
    lambda: _openrouter_provider(workspace={"is_observability_io_logging_enabled": None}),
    lambda: _openrouter_provider(workspace={"id": "99999999-2222-4333-8444-555555555555"}),
    lambda: _openrouter_provider(destinations={"data": None}),
    lambda: _openrouter_provider(current={"data": {"disabled": False, "is_management_key": False, "limit_remaining": 5}}),
])
def test_check_never_passes_a_workspace_it_could_not_read(provider):
    with pytest.raises(VaultError, match="check_unavailable"):
        _vault(provider()).check(_check_request())


def test_check_refuses_envelopes_from_two_miners():
    with pytest.raises(VaultError, match="envelope_mismatch"):
        _vault(_openrouter_provider()).check(
            _check_request(management_envelope=_seal(MANAGEMENT_KEY, purpose="management", hotkey=OTHER_HOTKEY)))


def test_check_deepline_reads_the_balance():
    provider = FakeProvider()
    result = _vault(provider).check({"provider": "deepline", "envelope": _seal(DEEPLINE_KEY, provider="deepline")})
    assert result["status"] == "valid" and provider.requests[0]["target"] == "/api/v2/billing/balance"


# -- tool market tools ---------------------------------------------------------------

ZEROBOUNCE_KEY = "zb" + "a" * 30
TOOL_CALLS = {
    # ZeroBounce takes its key only as the ``api_key`` query parameter.
    "zerobounce": ("GET", "https://api.zerobounce.net/v2/validate?email=ada%40acme.com", None, ZEROBOUNCE_KEY),
    "prospeo": ("POST", "https://api.prospeo.io/enrich-person", "x-key", "pr_" + "b" * 30),
    "findymail": ("POST", "https://app.findymail.com/api/search/name", "authorization", "fm_" + "c" * 30),
    "hunter": ("GET", "https://api.hunter.io/v2/email-finder?domain=acme.com&full_name=Ada+Lovelace", "x-api-key",
               "hu_" + "d" * 30),
    "exa": ("POST", "https://api.exa.ai/search", "x-api-key", "exa_" + "e" * 30),
    "harvestapi": ("GET", "https://api.harvestapi.io/linkedin/profile?query=a", "x-api-key", "hv_" + "f" * 30),
}


def _tool_call(tool, **extra):
    method, url, _, key = TOOL_CALLS[tool]
    request = _call(url=url, sealed=_seal(key, provider=tool), method=method)
    if method == "GET":
        request.pop("body_b64")
    request.update(extra)
    return request


@pytest.mark.parametrize("tool", sorted(TOOL_CALLS))
def test_each_tool_gets_its_key_where_it_expects_it(tool):
    method, url, header, key = TOOL_CALLS[tool]
    provider = FakeProvider()
    result = _vault(provider).call(_tool_call(tool))
    sent = provider.requests[0]
    target = url[url.index("/", len("https://")):]
    if header is None:
        assert sent["target"] == target + "&api_key=" + key and set(sent["headers"]) == {"content-type"}
    else:
        expected = ("Bearer " if header == "authorization" else "") + key
        assert sent["target"] == target and sent["headers"][header] == expected
        assert set(sent["headers"]) == {header, "content-type"}
    receipt = _check_receipt(result["receipt"])
    assert receipt["provider"] == tool and receipt["key_fingerprint"] == env.fingerprint(tool, key)
    # The receipt names the request the caller made, not the one with the key in it.
    assert receipt["target_sha256"] == hashlib.sha256(target.encode()).hexdigest()
    assert key not in json.dumps(result)


@pytest.mark.parametrize("tool,method,url", [
    ("zerobounce", "GET", "https://api.zerobounce.net/v2/getcredits"),
    ("zerobounce", "GET", "https://api.zerobounce.net/v2/validate?email=a&api_key=someone-elses"),
    ("zerobounce", "GET", "https://api.zerobounce.net/v2/validate?email=a&API_KEY=someone-elses"),
    ("zerobounce", "GET", "https://api.zerobounce.net/v2/validatebatch?email=a"),
    ("zerobounce", "POST", "https://api.zerobounce.net/v2/validate"),
    ("prospeo", "GET", "https://api.prospeo.io/account-information"),
    ("prospeo", "POST", "https://api.prospeo.io/enrich-person?x=1"),
    ("prospeo", "POST", "https://api.prospeo.io/bulk-enrich-person"),
    ("findymail", "GET", "https://app.findymail.com/api/credits"),
    ("findymail", "POST", "https://app.findymail.com/api/verify"),
    ("hunter", "GET", "https://api.hunter.io/v2/account"),
    ("hunter", "GET", "https://api.hunter.io/v2/domain-search?domain=acme.com"),
    ("exa", "POST", "https://api.exa.ai/websets/v0/websets"),
    ("exa", "GET", "https://api.exa.ai/search"),
    ("harvestapi", "GET", "https://api.harvestapi.io/users/my-api-user"),
    ("harvestapi", "GET", "https://api.harvestapi.io/linkedin/profile?query=a b"),
    ("harvestapi", "POST", "https://api.harvestapi.io/linkedin/profile"),
])
def test_a_tool_key_reaches_only_data_endpoints(tool, method, url):
    upstream = FakeProvider()
    request = _tool_call(tool, url=url, method=method)
    if method == "GET":
        request.pop("body_b64", None)
    else:
        request.setdefault("body_b64", base64.b64encode(b"{}").decode())
    with pytest.raises(VaultError, match="path_not_allowed|host_not_allowed|url_invalid"):
        _vault(upstream).call(request)
    assert upstream.requests == []


def test_a_caller_cannot_set_the_header_the_key_goes_in():
    provider = FakeProvider()
    _vault(provider).call(_tool_call("exa", headers={"authorization": "Bearer " + _seal(TOOL_CALLS["exa"][3], provider="exa"),
                                                     "x-api-key": "someone-elses"}))
    assert provider.requests[0]["headers"]["x-api-key"] == TOOL_CALLS["exa"][3]


def test_a_query_key_is_url_encoded_and_its_echo_withheld():
    key = "zb+key/with=odd&chars"
    encoded = "zb%2Bkey%2Fwith%3Dodd%26chars"
    echo = UpstreamResponse(200, [], json.dumps({"url": "/v2/validate?api_key=" + encoded}).encode())
    provider = FakeProvider({"/v2/validate?email=ada%40acme.com&api_key=" + encoded: echo})
    result = _vault(provider).call(_tool_call("zerobounce", headers={
        "authorization": "Bearer " + _seal(key, provider="zerobounce")}))
    assert provider.requests[0]["target"].endswith("&api_key=" + encoded)
    assert result["status"] == 502 and encoded not in json.dumps(result) and key not in json.dumps(result)


def _balance(target, status, document):
    return FakeProvider({target: UpstreamResponse(status, [], json.dumps(document).encode())})


ZB_CREDITS = "/v2/getcredits?api_key=" + ZEROBOUNCE_KEY


@pytest.mark.parametrize("tool,provider,expected", [
    # ZeroBounce sends its credits as text, and -1 for a key it does not know.
    ("zerobounce", lambda: _balance(ZB_CREDITS, 200, {"Credits": "2500"}), {"status": "valid", "balance": 2500}),
    ("zerobounce", lambda: _balance(ZB_CREDITS, 200, {"Credits": "-1"}),
     {"status": "invalid", "reason": "zerobounce_api_key_invalid"}),
    ("zerobounce", lambda: _balance(ZB_CREDITS, 200, {"Credits": "0"}),
     {"status": "invalid", "reason": "zerobounce_api_key_no_credit"}),
    ("prospeo", lambda: _balance("/account-information", 200, {"error": False, "response": {"remaining_credits": 99}}),
     {"status": "valid", "balance": 99}),
    # Prospeo answers 400 to a key it does not know.
    ("prospeo", lambda: _balance("/account-information", 400, {"error": True, "error_code": "INVALID_API_KEY"}),
     {"status": "invalid", "reason": "prospeo_api_key_invalid"}),
    ("prospeo", lambda: _balance("/account-information", 400, {"error": True, "error_code": "INTERNAL_ERROR"}), None),
    ("hunter", lambda: _balance("/v2/account", 403, {}), None),
    ("hunter", lambda: _balance("/v2/account", 429, {}),
     {"status": "invalid", "reason": "hunter_api_key_no_credit"}),
    ("zerobounce", lambda: _balance(ZB_CREDITS, 200, {"error": "unavailable"}), None),
    ("findymail", lambda: _balance("/api/credits", 200, {"credits": True}), None),
    ("findymail", lambda: _balance("/api/credits", 200, {"credits": 40}), {"status": "valid", "balance": 40}),
    ("findymail", lambda: _balance("/api/credits", 200, {"credits": 0, "has_capacity": True}),
     {"status": "valid", "has_capacity": True}),
    ("findymail", lambda: _balance("/api/credits", 200, {"credits": 40, "has_capacity": False}),
     {"status": "invalid", "reason": "findymail_api_key_no_credit"}),
    ("findymail", lambda: _balance("/api/credits", 200, {"credits": 0, "has_capacity": "true"}), None),
    ("findymail", lambda: _balance("/api/credits", 401, {}), {"status": "invalid", "reason": "findymail_api_key_invalid"}),
    ("findymail", lambda: _balance("/api/credits", 402, {}),
     {"status": "invalid", "reason": "findymail_api_key_no_credit"}),
    # Hunter's account answer proves the key but gives no balance.
    ("hunter", lambda: _balance("/v2/account", 200, {"data": {"requests": {"searches": {"used": 3, "available": 50}}}}),
     {"status": "valid"}),
    ("exa", FakeProvider, {"status": "unchecked"}),
    ("harvestapi", FakeProvider, {"status": "unchecked"}),
    # Lead orders: a stray 400 from Deepline's check is not a bad key.
    ("deepline", lambda: _balance("/api/v2/billing/balance", 400, {}), None),
])
def test_check_reads_a_tool_balance_where_it_has_a_free_one(tool, provider, expected):
    upstream = provider()
    key = TOOL_CALLS[tool][3] if tool in TOOL_CALLS else "dl_" + "g" * 30
    if expected is None:
        with pytest.raises(VaultError, match="check_unavailable"):
            _vault(upstream).check({"provider": tool, "envelope": _seal(key, provider=tool)})
        return
    result = _vault(upstream).check({"provider": tool, "envelope": _seal(key, provider=tool)})
    assert {k: result[k] for k in expected} == expected and result["key_fingerprint"] == env.fingerprint(tool, key)
    if expected["status"] == "unchecked":
        assert upstream.requests == []  # no free check: nothing is spent to check it
    if tool == "hunter":
        assert "balance" not in result


def test_a_non_number_balance_is_not_read():
    from lead_order_vault.vault import _field
    for value in ("", "1e9", "12abc", " 5", True, None, float("nan"), "9" * 16):
        assert _field({"credits": value}, ("credits",)) is None
    assert _field({"credits": "12.5"}, ("credits",)) == 12.5


def test_identity_reveals_no_key():
    vault = _vault()
    vault.call(_call())
    text = json.dumps(vault.identity())
    assert OPENROUTER_KEY not in text and vault.identity()["boot_id"] == vault.boot_id


# -- the vault's HTTPS server ---------------------------------------------------------

# The tests reach the server without pinning; the trust tests pin.
UNVERIFIED = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
UNVERIFIED.check_hostname, UNVERIFIED.verify_mode = False, ssl.CERT_NONE


def _tls_vault(provider=None):
    context, spki = tls_server_context()
    vault = Vault(encryption_key=ENCRYPTION, receipts_key=RECEIPTS, identity=_identity(compose_hash=COMPOSE_HASH), caller_token=TOKEN,
                  tls_spki_sha256=spki, upstream=provider or FakeProvider())
    return vault, (context, spki)


@contextlib.contextmanager
def _serving(handler, tls, server_class=BoundedServer, port=0):
    """``handler`` behind the vault's own HTTPS server on a loopback port."""

    server = server_class(("127.0.0.1", port), handler, tls[0])
    thread = threading.Thread(target=server.serve_forever, args=(0.05,))
    thread.start()
    try:
        yield server, "https://127.0.0.1:%d" % server.server_address[1]
    finally:
        server.shutdown()
        thread.join()
        server.server_close()


def _connect(server):
    return http.client.HTTPSConnection("127.0.0.1", server.server_address[1], timeout=5, context=UNVERIFIED)


def test_http_server_routes_authenticates_and_never_logs(capsys):
    provider = FakeProvider()
    vault, tls = _tls_vault(provider)

    def post(base, path, document, token=TOKEN):
        request = urllib.request.Request(base + path, data=json.dumps(document).encode(), method="POST",
                                         headers={CALLER_HEADER: token} if token else {})
        try:
            with urllib.request.urlopen(request, context=UNVERIFIED) as response:
                return response.status, json.loads(response.read())
        except urllib.error.HTTPError as error:
            return error.code, json.loads(error.read())

    with _serving(make_handler(vault), tls) as (_, base):
        with urllib.request.urlopen(base + "/v1/identity", context=UNVERIFIED) as response:
            assert json.loads(response.read())["boot_id"] == vault.boot_id
        assert post(base, "/v1/call", _call(), token=None) == (401, {"error": "caller_unauthorized"})
        assert post(base, "/v1/call", _call(url="https://evil.example/x")) == (400, {"error": "host_not_allowed"})
        status, result = post(base, "/v1/call", _call())
        assert status == 200 and result["status"] == 200 and len(provider.requests) == 1
        assert post(base, "/v1/nope", {})[0] == 404
    captured = capsys.readouterr()
    assert captured.out == "" and captured.err == ""

def test_a_request_head_is_capped_before_it_is_buffered():
    vault, tls = _tls_vault()
    with _serving(make_handler(vault), tls) as (server, _):
        connection = _connect(server)
        connection.putrequest("GET", "/healthz")
        for index in range(4):
            connection.putheader("x-pad-%d" % index, "a" * 10000)
        connection.endheaders()
        assert connection.getresponse().status == 431
        connection.close()
        connection = _connect(server)
        connection.request("GET", "/healthz")
        assert connection.getresponse().status == 200
        connection.close()


def test_a_client_that_resets_mid_request_leaves_no_trace(capsys):
    import struct

    vault, tls = _tls_vault()
    with _serving(make_handler(vault), tls) as (server, _):
        client = UNVERIFIED.wrap_socket(socket.create_connection(server.server_address))
        client.sendall(b"POST /v1/call HTTP/1.1\r\ncontent-length: 1000\r\n" + CALLER_HEADER.encode()
                       + b": " + TOKEN.encode() + b"\r\n\r\n{")
        time.sleep(0.1)
        # Close with a reset, not a clean shutdown.
        client.setsockopt(socket.SOL_SOCKET, socket.SO_LINGER, struct.pack("ii", 1, 0))
        client.close()
        time.sleep(0.2)
    captured = capsys.readouterr()
    assert captured.out == "" and captured.err == ""


def test_stopping_the_server_lets_a_call_in_flight_finish():
    started, release = threading.Event(), threading.Event()

    class HeldProvider(FakeProvider):
        def __call__(self, *args):
            started.set()
            release.wait(5)
            return super().__call__(*args)

    vault, tls = _tls_vault(HeldProvider())
    server = BoundedServer(("127.0.0.1", 0), make_handler(vault), tls[0])
    serving = threading.Thread(target=server.serve_forever)
    serving.start()
    answers = []

    def call():
        connection = _connect(server)
        connection.request("POST", "/v1/call", body=json.dumps(_call()).encode(), headers={CALLER_HEADER: TOKEN})
        answers.append(json.loads(connection.getresponse().read()))

    caller = threading.Thread(target=call)
    caller.start()
    assert started.wait(5)
    server.shutdown()
    serving.join()
    closing = threading.Thread(target=server.server_close)
    closing.start()
    closing.join(0.3)
    assert closing.is_alive()  # waiting for the call in flight
    release.set()
    closing.join(5)
    caller.join(5)
    assert answers[0]["receipt"]["document"]["outcome"] == "response"


def test_every_answer_closes_its_connection_and_slow_clients_are_cut(monkeypatch):
    from lead_order_vault import vault as vault_module

    monkeypatch.setattr(vault_module, "REQUEST_READ_SECONDS", 0.5)

    released = threading.Event()

    class OneSlot(BoundedServer):
        MAX_CONNECTIONS = 1

        def process_request_thread(self, request, client_address):
            super().process_request_thread(request, client_address)
            released.set()

    def wait_for_release():
        # Receiving EOF precedes the worker returning its one connection slot.
        assert released.wait(3)
        released.clear()

    vault, tls = _tls_vault()
    with _serving(make_handler(vault), tls, OneSlot) as (server, _):
        # A refusal reads the body first and still closes the connection.
        connection = _connect(server)
        connection.request("POST", "/v1/call", body=json.dumps(_call()).encode())
        refused = connection.getresponse()
        refused.read()
        assert refused.status == 401 and refused.will_close
        connection.close()
        wait_for_release()
        # A client that never finishes the TLS handshake is cut too.
        silent = socket.create_connection(server.server_address)
        silent.settimeout(3)
        started = time.monotonic()
        try:
            assert silent.recv(1) == b""
        except ConnectionResetError:
            pass
        assert time.monotonic() - started < 2
        silent.close()
        wait_for_release()
        # A client sending one byte at a time holds the only slot only until
        # the read deadline, not for as long as it keeps trickling.
        slow = UNVERIFIED.wrap_socket(socket.create_connection(server.server_address))
        slow.settimeout(0.2)
        started = time.monotonic()
        try:
            while time.monotonic() - started < 3:
                slow.sendall(b"G")
                try:
                    if slow.recv(1) == b"":
                        break
                except socket.timeout:
                    pass
        except OSError:
            pass
        assert time.monotonic() - started < 2
        slow.close()
        wait_for_release()
        connection = _connect(server)
        connection.request("GET", "/healthz")
        answered = connection.getresponse()
        assert answered.status == 200 and answered.will_close
        connection.close()

def test_the_real_upstream_bounds_total_time_and_size():
    from lead_order_vault.vault import https_upstream

    server_context, _ = tls_server_context()
    listener = socket.create_server(("127.0.0.1", 0))
    port = listener.getsockname()[1]

    def serve(answer):
        raw, _ = listener.accept()
        with server_context.wrap_socket(raw, server_side=True) as connection:
            connection.recv(65536)
            answer(connection)

    def trickle(connection):
        connection.sendall(b"HTTP/1.1 200 OK\r\ncontent-length: 100\r\n\r\n")
        for _ in range(30):
            time.sleep(0.1)
            try:
                connection.sendall(b"x")
            except OSError:
                return

    def oversize(connection):
        connection.sendall(b"HTTP/1.1 200 OK\r\ncontent-length: 2048\r\n\r\n" + b"x" * 2048)

    def short_body(connection):
        connection.sendall(b"HTTP/1.1 200 OK\r\ncontent-length: 20\r\n\r\n{}")

    def whole(connection):
        connection.sendall(b"HTTP/1.1 200 OK\r\ncontent-length: 2\r\n\r\nok")

    def closing(connection):
        # http.client drops the connection's socket when the answer says close.
        connection.sendall(b"HTTP/1.1 429 Too Many Requests\r\nconnection: close\r\ncontent-length: 2\r\n\r\nno")

    client_context = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
    client_context.check_hostname, client_context.verify_mode = False, ssl.CERT_NONE
    try:
        for answer, error in ((trickle, "upstream_timeout"), (oversize, "response_too_large"),
                              (short_body, "upstream_incomplete"), (whole, b"ok"), (closing, b"no")):
            thread = threading.Thread(target=serve, args=(answer,), daemon=True)
            thread.start()
            started = time.monotonic()
            call = lambda: https_upstream("GET", "127.0.0.1", "/", {}, b"", 1.0, 1024, port=port,
                                          context=client_context)
            if isinstance(error, str):
                with pytest.raises(UpstreamError, match=error) as raised:
                    call()
                assert raised.value.observed_status == 200
            else:
                assert call().body == error
            assert time.monotonic() - started < 2
            thread.join(5)
    finally:
        listener.close()


def test_jev_standing_call_signs_the_original_decision_and_refuses_a_changed_prompt():
    from lead_order_vault import icp_fit as study
    cid = "ICP-s2"
    wire = study.encoded(study.request(study.JEV, cid))
    response = study.encoded({"id":"gen-dec-fixture", "model":study.REVISIONS[study.JEV],
                              "answers":{"action":{"type":"choice","choice":"reject"}}, "provider":"TypeSafe",
                              "usage":{"cost":0.000009}})
    forwarded = []
    def upstream(method, host, target, headers, body, timeout, maximum):
        if host == "gateway.subnet71.com":
            claim = json.loads(body)
            assert claim["request_hash"] == hashlib.sha256(wire).hexdigest()
            return UpstreamResponse(200, [], study.encoded(dict(authorized=True, request_hash=claim["request_hash"], boot=claim["boot"])))
        assert (method,host,target,body) == ("POST","openrouter.ai",study.DECISIONS,wire)
        forwarded.append(target)
        return UpstreamResponse(200, [], response)
    vault = _vault(upstream)
    sealed = _seal(OPENROUTER_KEY, purpose=env.standing_purpose("paid","sha256:"+"f"*64))
    scope = {"job":"job-1","request":"icp-"+cid,"lease":"lease"}
    request = _call("https://openrouter.ai"+study.DECISIONS, sealed, body_b64=base64.b64encode(wire).decode())
    receipt = _check_receipt(vault.call(request, standing=scope)["receipt"])
    assert (receipt["generation_id"],receipt["standing_request"],receipt["response_sha256"]) == (
        "gen-dec-fixture",scope["request"],hashlib.sha256(response).hexdigest())
    with pytest.raises(VaultError):
        vault.call(dict(request,body_b64=base64.b64encode(wire+b" ").decode()),standing=scope)
    assert forwarded == [study.DECISIONS]


def test_evaluation_standing_receipt_binds_the_next_transcript_prefix():
    wire = canonical({
        "model": "future/provider-model",
        "messages": [
            {"role": "system", "content": "generic policy"},
            {"role": "user", "content": "opaque fixture"},
        ],
        "max_tokens": 256,
        "usage": {"include": True},
        "response_format": {
            "type": "json_schema",
            "json_schema": {
                "name": "result", "strict": True,
                "schema": {"type": "object", "properties": {}, "additionalProperties": False},
            },
        },
        "provider": {
            "only": ["provider/route"], "zdr": True, "allow_fallbacks": False,
            "data_collection": "deny", "require_parameters": True,
            "max_price": {"prompt": 0.001, "completion": 0.002, "request": 0.25},
        },
    })
    response = canonical({
        "choices": [{"message": {"role": "assistant", "content": '{"calls":[]}'}}],
    })

    def upstream(method, host, target, headers, body, timeout, maximum):
        if host == "gateway.subnet71.com":
            claim = json.loads(body)
            return UpstreamResponse(200, [], canonical({**claim, "authorized": True}))
        assert host == "openrouter.ai"
        return UpstreamResponse(200, [("content-type", "application/json")], response)

    vault = _vault(upstream)
    sealed = _seal(OPENROUTER_KEY, purpose=env.standing_purpose("paid", "sha256:" + "f" * 64))
    scope = {
        "namespace": "evaluation", "purpose": "evaluation_chat_v1",
        "job": "job-1", "lease": "lease", "request": "eval-0",
    }
    request = _call("https://openrouter.ai/api/v1/chat/completions", sealed,
                    body_b64=base64.b64encode(wire).decode())
    receipt = _check_receipt(vault.call(request, standing=scope)["receipt"])
    assert receipt["transcript_prefix_sha256"].startswith("sha256:")
    assert receipt["assistant_content_sha256"].startswith("sha256:")


def test_generation_read_back_is_allowed_with_only_an_id():
    provider = FakeProvider()
    request = _call(url="https://openrouter.ai/api/v1/generation?id=gen-abc_123", method="GET")
    request.pop("body_b64")
    receipt = _check_receipt(_vault(provider).call(request)["receipt"])
    assert provider.requests[0]["target"] == "/api/v1/generation?id=gen-abc_123"
    assert receipt["target_sha256"] == hashlib.sha256(b"/api/v1/generation?id=gen-abc_123").hexdigest()
    # Content checks require a standing paid receipt, even for a valid generation ID.
    request["url"] = "https://openrouter.ai/api/v1/generation/content?id=gen-abc_123"
    with pytest.raises(VaultError, match="path_not_allowed"):
        _vault(provider).call(request)
    assert len(provider.requests) == 1
    for path in ("/api/v1/generation", "/api/v1/generation/content"):
        for query in ("id=a&id=b", "id=a/b", ""):
            request["url"] = "https://openrouter.ai" + path + ("?" + query if query else "")
            with pytest.raises(VaultError, match="path_not_allowed"):
                _vault(provider).call(request)
    request["url"] = "https://openrouter.ai/api/v1/generation/contents?id=gen-abc_123"
    with pytest.raises(VaultError, match="path_not_allowed"):
        _vault(provider).call(request)


@pytest.mark.parametrize("status", [403, 404])
def test_verified_management_key_privacy_read_failure_stays_unavailable(status):
    provider = _openrouter_provider()
    original = provider.responses["/api/v1/workspaces/" + WORKSPACE]
    assert original.status == 200
    provider.responses["/api/v1/workspaces/" + WORKSPACE] = UpstreamResponse(status, [], b"{}")
    with pytest.raises(VaultError, match="check_unavailable"):
        _vault(provider).check(_check_request())


def test_a_standing_key_reads_only_the_stored_content_of_the_call_it_paid_for():
    asked, fetched = [], []

    def upstream(method, host, target, headers, body, timeout, max_bytes):
        if host == "gateway.subnet71.com":
            asked.append(json.loads(body))
            return UpstreamResponse(200, [], b'{"authorized":true}')
        fetched.append((method, target, headers["authorization"]))
        return UpstreamResponse(404, [], b'{"error":{"message":"Content not available for this generation","code":404}}')

    vault = _vault(upstream)
    sealed = _seal(OPENROUTER_KEY, purpose=env.standing_purpose("paid", "sha256:" + "d" * 64))
    paid = vault._signed({
        "provider": "openrouter", "method": "POST", "generation_id": "gen-1.a:b", "boot_id": vault.boot_id,
        "request_sha256": "c" * 64, "standing_job": "job-1", "standing_request": "generate-1",
        "standing_envelope": hashlib.sha256(sealed.encode()).hexdigest(),
    })
    scope = {"job": "job-1", "request": "generate-1", "original_receipt": paid}

    def read(url, scope=scope):
        request = _call(url=url, sealed=sealed, method="GET")
        request.pop("body_b64")
        return vault.standing_call({"request": request, "standing": scope})

    answer = read("https://openrouter.ai/api/v1/generation/content?id=gen-1.a%3Ab")
    assert answer["status"] == 404
    assert set(answer["timings_ms"]) == {"authorization", "provider"}
    assert all(type(ms) is int and ms >= 0 for ms in answer["timings_ms"].values())
    assert "timings_ms" not in _check_receipt(answer["receipt"])
    assert json.loads(base64.b64decode(answer["body_b64"])) == {"content_verdict": "clean"}
    assert fetched == [("GET", "/api/v1/generation/content?id=gen-1.a%3Ab", "Bearer " + OPENROUTER_KEY)]
    assert asked[0]["readback"] is True and asked[0]["request"] == "generate-1"
    # Another generation, another route or another run's receipt is refused before anything is sent.
    for url, other in (
        ("https://openrouter.ai/api/v1/generation/content?id=gen-2", scope),
        ("https://openrouter.ai/api/v1/activity?id=gen-1.a%3Ab", scope),
        ("https://openrouter.ai/api/v1/generation/content?id=gen-1.a%3Ab", dict(scope, job="job-2")),
    ):
        with pytest.raises(VaultError) as refusal:
            read(url, other)
        if "/activity" in url:
            assert not refusal.value.timings_ms  # route rejected before authorization
        else:
            assert set(refusal.value.timings_ms) == {"authorization"}
    assert len(fetched) == 1 and len(asked) == 1

    protected = "private-response-sentinel"
    def stored_upstream(method, host, target, headers, body, timeout, max_bytes):
        if host == "gateway.subnet71.com":
            return upstream(method, host, target, headers, body, timeout, max_bytes)
        assert timeout <= 8
        assert max_bytes <= 1024 * 1024
        return UpstreamResponse(200, [("x-generation-id", protected)],
                                canonical({"data": {"output": {"completion": protected}}}))
    vault._upstream = stored_upstream
    answer = read("https://openrouter.ai/api/v1/generation/content?id=gen-1.a%3Ab")
    checked = base64.b64decode(answer["body_b64"])
    assert json.loads(checked) == {"content_verdict": "stored"}
    assert protected not in json.dumps(answer)
    assert _check_receipt(answer["receipt"])["response_sha256"] == hashlib.sha256(checked).hexdigest()

    # A transport-error receipt does not authenticate any verdict payload.
    from lab_arena.lead_orders.vault_client import VaultClient, VaultUnavailable

    client = VaultClient({"url": "https://unused.invalid"}, TOKEN)
    client._identity = _identity()
    client._post = lambda path, document, timeout: answer
    query = _call(url="https://openrouter.ai/api/v1/generation/content?id=gen-1.a%3Ab", sealed=sealed, method="GET")
    query.pop("body_b64")
    assert client.standing_call(query, scope, 8) == answer
    answer["receipt"] = vault._signed(dict(answer["receipt"]["document"], outcome="transport_error", response_sha256=None))
    with pytest.raises(VaultUnavailable, match="standing_vault_receipt_invalid") as failure:
        client.standing_call(query, scope, 8)
    assert failure.value.reason == "provider_transport_error"
    assert failure.value.timings_ms == answer["timings_ms"]


@pytest.mark.parametrize("headers", [{"bad name": "x"}, {"x:y": "z"}, {"x-a": "caf\u00e9"}])
def test_bad_headers_are_refused_before_the_call_is_counted(headers):
    vault = _vault()
    request = _call()
    request["headers"].update(headers)
    with pytest.raises(VaultError, match="headers_invalid"):
        vault.call(request)
    assert _check_receipt(vault.call(_call())["receipt"])["key_sequence"] == 1


def test_an_envelope_has_one_spelling():
    sealed = _seal(OPENROUTER_KEY)
    for variant in (sealed + "=", sealed[:10] + "!" + sealed[10:], sealed + "+"):
        with pytest.raises(env.EnvelopeError):
            env.open_envelope(variant, ENCRYPTION)


def test_any_deepline_tool_works_without_a_vault_change():
    provider = FakeProvider()
    sealed = _seal(DEEPLINE_KEY, provider="deepline")
    receipts = [_check_receipt(_vault(provider).call(_call(url="https://code.deepline.com/api/v2/integrations/%s/execute" % tool,
                                                             sealed=sealed))["receipt"])
                for tool in ("harvestapi_get_profile", "a_tool_added_next_year")]
    assert [r["path"] for r in receipts] == ["/api/v2/integrations/harvestapi_get_profile/execute",
                                             "/api/v2/integrations/a_tool_added_next_year/execute"]


def test_every_request_the_broker_sends_fits_the_vault():
    from lab_arena.lead_orders import broker
    from lead_order_vault.tools import TOOLS

    assert TOOLS["openrouter"].route("POST", "/" + broker.OPENROUTER_CHAT_PATH, "")
    assert TOOLS["openrouter"].route("POST", "/" + broker.OPENROUTER_DECISIONS_PATH, "")
    from urllib.parse import quote, urlsplit
    from lab_arena.broker import OPENROUTER_GENERATION_URL
    from urllib.parse import urlencode
    from lead_order_vault import privacy
    for generation in ("gen-1", "gen-1.a:b"):
        readback = urlsplit(OPENROUTER_GENERATION_URL + quote(generation, safe=""))
        assert TOOLS["openrouter"].route("GET", readback.path, readback.query)
        # The collection worker's stored-prompt read (lab_arena/collection_logging.py).
        stored = urlsplit(privacy.CONTENT_URL + "?" + urlencode({"id": generation}))
        assert TOOLS["openrouter"].route("GET", stored.path, stored.query)
    from lead_order_vault.vault import FORWARDED_HEADERS
    assert set(broker.DEEPLINE_FORWARDED_HEADERS) <= FORWARDED_HEADERS
    for tool in broker.DEEPLINE_OPERATIONS:
        assert TOOLS["deepline"].route("POST", "/api/v2/integrations/%s/execute" % tool, "")


# -- the gateway's client, against the real HTTP server ---------------------------


@pytest.fixture
def served_vault(monkeypatch):
    """The real vault server, ending TLS itself, with a KMS-issued identity."""

    _base(monkeypatch)
    provider = FakeProvider({"/api/v2/integrations/boom/execute": UpstreamError("reset", observed_status=None)})
    vault, tls = _tls_vault(provider)
    with _serving(make_handler(vault), tls) as (_, url):
        yield _boot_deployment(url, tls[1]), provider


def _send(transport, url="https://openrouter.ai/api/v1/chat/completions", sealed=None):
    return transport.send(method="POST", url=url, body=b'{"model":"x"}', timeout_seconds=30,
                          headers={"authorization": "Bearer " + (sealed or _seal(OPENROUTER_KEY)),
                                   "content-type": "application/json"})


def test_unapproved_vault_build_cannot_receive_envelopes(served_vault, monkeypatch):
    from lab_arena.lead_orders.vault_client import VaultClient, VaultTransport, VaultTransportError

    deployment, provider = served_vault
    _base(monkeypatch, approved=False)
    with pytest.raises(VaultTransportError) as error:
        _send(VaultTransport(VaultClient(deployment, TOKEN)))
    assert error.value.forwarded is False
    assert not provider.requests


def test_vault_transport_returns_the_answer_and_its_receipt(served_vault):
    from lab_arena.lead_orders.vault_client import VaultClient, VaultResponse, VaultTransport

    url, provider = served_vault
    response = _send(VaultTransport(VaultClient(url, TOKEN)))
    assert isinstance(response, VaultResponse) and response.status == 200 and response.body == b'{"ok":true}'
    assert _check_receipt(response.vault_receipt)["key_sequence"] == 1
    assert provider.requests[0]["headers"]["authorization"] == "Bearer " + OPENROUTER_KEY


def test_vault_transport_says_whether_the_provider_was_reached(served_vault):
    from lab_arena.lead_orders.vault_client import VaultClient, VaultTransport, VaultTransportError

    deployment, provider = served_vault
    with pytest.raises(VaultTransportError) as refused:
        _send(VaultTransport(VaultClient(deployment, TOKEN)), url="https://openrouter.ai/api/v1/keys")
    assert refused.value.forwarded is False and refused.value.vault_receipt is None and not provider.requests
    with pytest.raises(VaultTransportError) as unauthorized:
        _send(VaultTransport(VaultClient(deployment, "x" * 40)))
    assert unauthorized.value.forwarded is False
    with pytest.raises(VaultTransportError) as lost:
        _send(VaultTransport(VaultClient(deployment, TOKEN)), url="https://code.deepline.com/api/v2/integrations/boom/execute",
              sealed=_seal(DEEPLINE_KEY, "deepline"))
    assert lost.value.forwarded is True and _check_receipt(lost.value.vault_receipt)["outcome"] == "transport_error"
    with pytest.raises(VaultTransportError) as down:
        _send(VaultTransport(VaultClient(dict(deployment, url="https://127.0.0.1:9"), TOKEN)))
    assert down.value.forwarded is False


def test_vault_client_checks_a_sealed_key(served_vault):
    from lab_arena.lead_orders.vault_client import VaultClient

    url, _ = served_vault
    checked = VaultClient(url, TOKEN).check(provider="deepline", envelope=_seal(DEEPLINE_KEY, "deepline"),
                                            management_envelope=None)
    assert checked["status"] == "valid" and checked["key_fingerprint"] == env.fingerprint("deepline", DEEPLINE_KEY)


def test_re_verifying_leaves_requests_in_flight_alone(served_vault, monkeypatch):
    from lab_arena.lead_orders import vault_client
    from lab_arena.lead_orders.vault_client import VaultClient

    deployment, _ = served_vault
    verified = []
    real_connect = vault_client.trust.connect
    monkeypatch.setattr(vault_client.trust, "connect", lambda d: verified.append(1) or real_connect(d))
    client = VaultClient(deployment, TOKEN)
    first = client._pinned()
    # Two threads saw the same connect failure: one re-verifies, the other reuses its result.
    second = client._pinned(failed=first)
    assert client._pinned(failed=first) is second and len(verified) == 2
    # The replaced client stays open for requests still running on it.
    assert not first.is_closed and first.get(deployment["url"] + "/healthz").json() == {"ok": True}


def test_vault_client_follows_a_restarted_vault_to_its_new_tls_key(monkeypatch):
    from lab_arena.lead_orders.vault_client import VaultClient, VaultTransport

    _base(monkeypatch)
    first, tls = _tls_vault()
    with _serving(make_handler(first), tls) as (server, url):
        port = server.server_address[1]
        transport = VaultTransport(VaultClient(_boot_deployment(url, tls[1]), TOKEN))
        assert _check_receipt(_send(transport).vault_receipt)["key_sequence"] == 1
    # Same address, new boot: a new TLS key and a new boot id.
    restarted, tls = _tls_vault()
    with _serving(make_handler(restarted), tls, port=port):
        verified = []
        def verify_restarted_boot(deployment, identity, pem):
            assert deployment["compose_hash"] == identity["compose_hash"] == COMPOSE_HASH
            assert env.spki_sha256(ssl.PEM_cert_to_DER_cert(pem)) == tls[1]
            verified.append(identity["boot_id"])
        monkeypatch.setattr(trust, "verify_boot", verify_restarted_boot)
        assert _check_receipt(_send(transport).vault_receipt)["boot_id"] == restarted.boot_id
        assert verified == [restarted.boot_id]


# -- the miner's receipts check ---------------------------------------------------


def _receipts_page(count=3):
    vault = _vault()
    rows = [{"sequence": n + 1, "call_id": "c%d" % n, "kind": "call", "receipt": vault.call(_call())["receipt"]}
            for n in range(count)]
    keys = [{"key_id": "k1", "provider": "openrouter", "key_fingerprint": env.fingerprint("openrouter", OPENROUTER_KEY),
             "sealed_to": VAULT_KEY}]
    return {"receipts": rows, "keys": keys}


def test_receipts_check_passes_a_complete_history():
    report = cli.audit_receipts(_receipts_page(), _identity())
    assert report["ok"] and report["sequences"][0]["highest"] == 3 and report["sequences"][0]["missing"] == []


def test_receipts_check_finds_a_hidden_call_a_forgery_and_a_stale_seal():
    page = _receipts_page(4)
    del page["receipts"][1]  # a call Leadpoet did not report
    forged = json.loads(json.dumps(page["receipts"][0]))
    forged["receipt"]["document"]["key_sequence"] = 9
    page["receipts"].append(forged)
    page["keys"].append({"key_id": "old", "provider": "deepline", "key_fingerprint": "sha256:" + "0" * 64,
                         "sealed_to": None})
    report = cli.audit_receipts(page, _identity())
    assert not report["ok"] and report["sequences"][0]["missing"] == [2]
    assert report["bad_signatures"] == [1] and report["keys_to_seal_again"] == ["old"]


def test_receipts_check_trusts_only_the_verified_receipts_key():
    page = _receipts_page(1)
    impostor = _key(0x9999)
    document = page["receipts"][0]["receipt"]["document"]
    page["receipts"][0]["receipt"] = {"document": document, "public_key": _compressed(impostor).hex(),
                                      "signature": impostor.sign(canonical(document), ec.ECDSA(hashes.SHA256())).hex()}
    assert cli.audit_receipts(page, _identity())["bad_signatures"] == [1]


def test_a_timeout_after_headers_keeps_the_generation_id_for_the_cost_read_back():
    from lab_arena.lead_orders.vault_client import VaultTransport, VaultTransportError

    seen = [("X-Generation-Id", "gen-abc.1"), ("Set-Cookie", "drop")]
    vault = _vault(FakeProvider({"/api/v1/chat/completions": UpstreamError("reset", 200, seen)}))
    result = vault.call(_call())
    assert result["observed_headers"] == [["x-generation-id", "gen-abc.1"]]

    class Direct:
        def call(self, document, timeout):
            return vault.call(document)

    with pytest.raises(VaultTransportError) as lost:
        _send(VaultTransport(Direct()))
    assert lost.value.forwarded is True and lost.value.openrouter_generation_id == "gen-abc.1"


def test_pre_failure_headers_that_echo_the_key_are_dropped():
    vault = _vault(FakeProvider({"/api/v1/chat/completions": UpstreamError("reset", 200, [("x-echo", OPENROUTER_KEY)])}))
    assert vault.call(_call())["observed_headers"] == []


def test_a_vault_fault_leaves_it_unknown_whether_the_call_was_sent():
    import httpx

    from lab_arena.lead_orders.vault_client import VaultClient, VaultUnavailable

    for status, document in ((500, {"error": "vault_error"}), (503, {"error": "check_unavailable"}), (200, [])):
        with pytest.raises(VaultUnavailable) as raised:
            VaultClient._document(httpx.Response(status, json=document))
        assert raised.value.forwarded is None, status


def test_a_withheld_answer_keeps_the_generation_id():
    echo = UpstreamResponse(200, [("X-Generation-Id", "gen-9"), ("X-Other", "x")], OPENROUTER_KEY.encode())
    result = _vault(FakeProvider({"/api/v1/chat/completions": echo})).call(_call())
    assert result["status"] == 502 and ["x-generation-id", "gen-9"] in result["headers"]
    assert OPENROUTER_KEY not in json.dumps(result)


# -- the vault ends TLS itself ------------------------------------------------------


@contextlib.contextmanager
def _tls_server(identity_source, tls=None):
    """A server like the vault's whose /v1/identity is ``identity_source()``: (deployment, spki)."""

    from http.server import BaseHTTPRequestHandler

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_GET(self):
            self.server.request_read()
            data = json.dumps(identity_source()).encode()
            self.send_response(200)
            self.send_header("content-length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

    tls = tls or tls_server_context()
    with _serving(Handler, tls) as (_, url):
        yield _boot_deployment(url, tls[1]), tls[1]

def test_the_cli_trusts_only_a_tls_session_the_vault_ends_itself():
    vault, tls = _tls_vault()
    with _tls_server(vault.identity, tls) as (deployment, spki):
        identity, certificate = trust.connect(deployment)
        assert identity["tls"]["document"]["spki_sha256"] == spki
        context = trust.tls_context(certificate)
        with urllib.request.urlopen(deployment["url"] + "/v1/identity", context=context) as response:
            assert json.loads(response.read())["boot_id"] == vault.boot_id
        # After a restart the vault has a new TLS key: the old pin fails closed.
        with _tls_server(vault.identity) as (again, _):
            with pytest.raises(urllib.error.URLError, match="CERTIFICATE_VERIFY_FAILED"):
                urllib.request.urlopen(again["url"] + "/v1/identity", context=context)


def test_a_gateway_that_ends_tls_itself_is_refused():
    from lab_arena.lead_orders.vault_client import VaultClient, VaultTransport, VaultTransportError

    vault, _ = _tls_vault()
    # The gateway relays the vault's real, KMS-signed identity over its own TLS key.
    with _tls_server(vault.identity) as (deployment, _):
        with pytest.raises(trust.TrustError, match="does not end in the vault"):
            trust.connect(deployment)
        # Leadpoet's broker sends nothing through it either.
        with pytest.raises(VaultTransportError) as refused:
            _send(VaultTransport(VaultClient(deployment, TOKEN)))
        assert refused.value.forwarded is False and str(refused.value) == "vault_unverified"


def test_a_gateway_cannot_rebind_the_tls_key_without_the_receipts_key():
    vault, _ = _tls_vault()
    context, spki = tls_server_context()

    def forged():
        identity = json.loads(json.dumps(vault.identity()))
        identity["tls"]["document"]["spki_sha256"] = spki
        return identity

    with _tls_server(forged, (context, spki)) as (deployment, _):
        with pytest.raises(trust.TrustError, match="not signed by the vault.s receipts key"):
            trust.connect(deployment)


def test_compose_stop_grace_covers_the_longest_call():
    import pathlib
    import re as _re

    from lead_order_vault import envelope, vault as measured

    compose = (pathlib.Path(measured.__file__).parent / "docker-compose.yml").read_text()
    grace = int(_re.search(r"stop_grace_period: (\d+)s", compose).group(1))
    # Request read, the gateway consume round trip, two credit probes, then the call.
    longest = (measured.REQUEST_READ_SECONDS + envelope.STANDING_CONSUME_TIMEOUT_SECONDS
               + 2 * 15 + measured.MAX_TIMEOUT_SECONDS)
    assert grace >= longest
