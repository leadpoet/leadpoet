"""Seal a miner's provider key to the vault, and open it inside the vault.

ECIES on secp256k1: an ephemeral key agrees a secret with the vault's
encryption key, HKDF-SHA256 turns it into an AES-256-GCM key, and the
envelope's public header (version, provider, purpose, miner hotkey, vault
key) is the authenticated data. So an envelope opens only inside the vault it
was sealed to, and only for the provider, purpose and miner it names.

Leadpoet stores the envelope and passes it to the vault as the request's
credential. It never holds the key.

This module is also the wire contract the vault shares with ``cli``,
``trust`` and Leadpoet's gateway: key domains, document schemas, provider
hosts and the one canonical JSON encoding. Changing one of these is a vault
release.
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import os
import re
from dataclasses import dataclass
from typing import Mapping, Tuple

from cryptography import x509
from cryptography.exceptions import InvalidTag
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import ec
from cryptography.hazmat.primitives.ciphers.aead import AESGCM
from cryptography.hazmat.primitives.kdf.hkdf import HKDF

from .tools import TOOLS

PREFIX = "lov1."
# One entry per tool in tools.py; lead orders use OpenRouter and Deepline.
PROVIDERS = tuple(TOOLS)
ENCRYPTION_DOMAIN = "leadpoet/lead-order-vault/encryption/v1"
RECEIPTS_DOMAIN = "leadpoet/lead-order-vault/receipts/v1"
KEY_ALGORITHM = "secp256k1"
IDENTITY_SCHEMA = "leadpoet.lead_order_vault.identity.v1"
RECEIPT_SCHEMA = "leadpoet.lead_order_vault.receipt.v1"
TLS_SCHEMA = "leadpoet.lead_order_vault.tls.v1"
CALLER_HEADER = "x-lead-order-vault-token"
CHECK_TIMEOUT_SECONDS = 15.0
STANDING_CONSUME_TIMEOUT_SECONDS = 30.0
# A runtime key makes calls. An OpenRouter management key is used once, at
# registration, to prove the miner owns the runtime key; it never makes calls.
PURPOSES = ("runtime", "management")
_HKDF_INFO = b"leadpoet.lead_order_vault.envelope.v1"
_FINGERPRINT_TAG = b"leadpoet.lead_order_vault.key.v1\x00"
MAX_SECRET_BYTES = 1024
MAX_ENVELOPE_CHARS = 4096
_HOTKEY_CHARS = frozenset("123456789ABCDEFGHJKLMNPQRSTUVWXYZabcdefghijkmnopqrstuvwxyz")
_DECISIONMODELS_ENROLLMENT_RE = re.compile(r"^decisionmodels-enrollment:[0-9a-f]{64}$")


class EnvelopeError(ValueError):
    """The envelope is malformed, sealed elsewhere, or tampered with."""


@dataclass(frozen=True)
class Header:
    provider: str
    purpose: str
    miner_hotkey: str
    vault_key: str  # hex, SEC1 compressed secp256k1


def fingerprint(provider: str, secret: str) -> str:
    """The key's public name on receipts. A miner computes it from their own key."""

    material = _FINGERPRINT_TAG + provider.encode("ascii") + b"\x00" + secret.encode("utf-8")
    return "sha256:" + hashlib.sha256(material).hexdigest()


def standing_purpose(kind: str, consent_sha256: str) -> str:
    """Bind an OpenRouter ownership-check envelope to one existing signed registration."""
    if (
        kind not in (*PURPOSES, "paid")
        or not isinstance(consent_sha256, str)
        or not re.fullmatch(r"sha256:[0-9a-f]{64}", consent_sha256)
    ):
        raise EnvelopeError("purpose_invalid")
    return "standing-" + kind + ":" + consent_sha256[7:]


def registry_mac(token: bytes, claim: Mapping) -> str:
    return hmac.new(token, b"leadpoet.registry.active.v1\0" + canonical(claim), hashlib.sha256).hexdigest()


def reservation_mac(token: bytes, claim: Mapping) -> str:
    # An intercepted callback signature cannot authenticate to the marketplace vault.
    return hmac.new(token, b"leadpoet.standing.reserve.v1\0" + canonical(claim), hashlib.sha256).hexdigest()


def _check_header(header: Header) -> None:
    decisionmodels_enrollment = (
        header.provider == "decisionmodels"
        and isinstance(header.purpose, str)
        and _DECISIONMODELS_ENROLLMENT_RE.fullmatch(header.purpose) is not None
    )
    registered_tool = (
        isinstance(header.purpose, str) and re.fullmatch(r"registry-v1:[a-f0-9]{64}", header.purpose)
        and isinstance(header.provider, str) and re.fullmatch(r"[a-z][a-z0-9_]{1,39}", header.provider)
        and header.provider not in ("openrouter", "deepline", "decisionmodels")
    )
    if header.provider not in PROVIDERS and not decisionmodels_enrollment and not registered_tool:
        raise EnvelopeError("provider_invalid")
    if header.provider == "decisionmodels" and not decisionmodels_enrollment:
        raise EnvelopeError("purpose_invalid")
    standing = isinstance(header.purpose, str) and re.fullmatch(
        r"standing-(?:runtime|management|paid):[0-9a-f]{64}", header.purpose
    )
    research_paid = header.provider == "deepline" and standing and header.purpose.startswith("standing-paid:")
    if (not registered_tool and not decisionmodels_enrollment and header.purpose not in PURPOSES and not standing) or (
            (header.purpose == "management" or standing) and header.provider != "openrouter" and not research_paid):
        raise EnvelopeError("purpose_invalid")
    if not (40 <= len(header.miner_hotkey) <= 64) or not set(header.miner_hotkey) <= _HOTKEY_CHARS:
        raise EnvelopeError("miner_hotkey_invalid")
    if len(header.vault_key) != 66 or header.vault_key[:2] not in ("02", "03"):
        raise EnvelopeError("vault_key_invalid")
    try:
        bytes.fromhex(header.vault_key)
    except ValueError:
        raise EnvelopeError("vault_key_invalid") from None


def canonical(document: Mapping) -> bytes:
    """The one JSON encoding that is signed, hashed or bound as associated data."""

    return json.dumps(document, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("ascii")


def _aad(header: Header) -> bytes:
    return canonical({"v": 1, "provider": header.provider, "purpose": header.purpose,
                      "miner_hotkey": header.miner_hotkey, "vault_key": header.vault_key})


def _aes_key(shared: bytes, ephemeral: bytes, vault_key: bytes) -> bytes:
    return HKDF(algorithm=hashes.SHA256(), length=32, salt=None,
                info=_HKDF_INFO + ephemeral + vault_key).derive(shared)


def boot_report_data(identity: Mapping) -> str:
    """Bind the dstack report to this boot's TLS key and both vault public keys."""
    return hashlib.sha512(b"leadpoet.vault.boot.v1\0" + canonical(identity)).hexdigest()


def spki_sha256(certificate_der: bytes) -> str:
    """SHA-256 of a certificate's public key, which is what the identity signs."""

    public_key = x509.load_der_x509_certificate(certificate_der).public_key()
    return hashlib.sha256(public_key.public_bytes(serialization.Encoding.DER,
                                                  serialization.PublicFormat.SubjectPublicKeyInfo)).hexdigest()


def compressed(public_key: ec.EllipticCurvePublicKey) -> bytes:
    return public_key.public_bytes(serialization.Encoding.X962, serialization.PublicFormat.CompressedPoint)


def _key_ok(plaintext: bytes) -> bool:
    """A provider key is 1 to MAX_SECRET_BYTES of printable ASCII, so any
    header can carry it."""

    return 1 <= len(plaintext) <= MAX_SECRET_BYTES and all(0x21 <= byte <= 0x7e for byte in plaintext)


def seal(secret: str, header: Header) -> str:
    """Encrypt ``secret`` to the vault named in ``header``."""

    _check_header(header)
    plaintext = secret.encode("utf-8")
    if not _key_ok(plaintext):
        raise EnvelopeError("secret_invalid")
    vault_key = bytes.fromhex(header.vault_key)
    vault = ec.EllipticCurvePublicKey.from_encoded_point(ec.SECP256K1(), vault_key)
    ephemeral_private = ec.generate_private_key(ec.SECP256K1())
    ephemeral = compressed(ephemeral_private.public_key())
    key = _aes_key(ephemeral_private.exchange(ec.ECDH(), vault), ephemeral, vault_key)
    nonce = os.urandom(12)
    ciphertext = AESGCM(key).encrypt(nonce, plaintext, _aad(header))
    document = {
        "v": 1, "provider": header.provider, "purpose": header.purpose, "miner_hotkey": header.miner_hotkey,
        "vault_key": header.vault_key, "epk": ephemeral.hex(), "nonce": nonce.hex(), "ct": ciphertext.hex(),
    }
    raw = canonical(document)
    return PREFIX + base64.urlsafe_b64encode(raw).decode("ascii").rstrip("=")


def read_header(envelope: str) -> Tuple[Header, dict]:
    """Parse and check the public header without opening the envelope."""

    if not isinstance(envelope, str) or not envelope.startswith(PREFIX) or len(envelope) > MAX_ENVELOPE_CHARS:
        raise EnvelopeError("envelope_invalid")
    body = envelope[len(PREFIX):]
    if any(c in body for c in "+/="):
        raise EnvelopeError("envelope_invalid")
    try:
        # Strict: one string per envelope, no ignored characters.
        document = json.loads(base64.b64decode(body + "=" * (-len(body) % 4), altchars=b"-_", validate=True))
    except (ValueError, TypeError, RecursionError):
        raise EnvelopeError("envelope_invalid") from None
    expected = {"v", "provider", "purpose", "miner_hotkey", "vault_key", "epk", "nonce", "ct"}
    if not isinstance(document, dict) or set(document) != expected or type(document["v"]) is not int or document["v"] != 1:
        raise EnvelopeError("envelope_invalid")
    if not all(isinstance(document[name], str) for name in expected - {"v"}):
        raise EnvelopeError("envelope_invalid")
    header = Header(document["provider"], document["purpose"], document["miner_hotkey"], document["vault_key"])
    _check_header(header)
    return header, document


def open_envelope(envelope: str, private_key: ec.EllipticCurvePrivateKey) -> Tuple[str, Header]:
    """Decrypt inside the vault. Refuses an envelope sealed to another key."""

    header, document = read_header(envelope)
    own = compressed(private_key.public_key())
    if header.vault_key != own.hex():
        raise EnvelopeError("sealed_to_another_vault")
    try:
        ephemeral = bytes.fromhex(document["epk"])
        nonce = bytes.fromhex(document["nonce"])
        ciphertext = bytes.fromhex(document["ct"])
        peer = ec.EllipticCurvePublicKey.from_encoded_point(ec.SECP256K1(), ephemeral)
    except ValueError:
        raise EnvelopeError("envelope_invalid") from None
    if len(nonce) != 12:
        raise EnvelopeError("envelope_invalid")
    key = _aes_key(private_key.exchange(ec.ECDH(), peer), ephemeral, own)
    try:
        plaintext = AESGCM(key).decrypt(nonce, ciphertext, _aad(header))
    except InvalidTag:
        raise EnvelopeError("envelope_tampered") from None
    if not _key_ok(plaintext):  # fails its check, not every call
        raise EnvelopeError("envelope_invalid")
    return plaintext.decode("ascii"), header


def seal_standing_keys(signed, identity, keys, *, paid):
    consent = "sha256:" + hashlib.sha256(canonical(signed)).hexdigest()
    if "sha256:" + hashlib.sha256(canonical(keys)).hexdigest() != signed["body"]["credentials_sha256"]:
        raise ValueError("keys differ from signed enrollment")
    provider = signed["body"].get("funded_provider")
    if "funded_provider" in signed["body"]:
        required = {"openrouter": {"openrouter_api_key", "openrouter_management_key"},
                    "deepline": {"deepline_api_key"}}
        if (not paid or signed["body"].get("task_scope") != "live_gtm_research"
                or not isinstance(provider, str) or set(keys) != required.get(provider)):
            raise ValueError("keys differ from signed provider scope")
        if provider == "deepline":
            header = Header("deepline", standing_purpose("paid", consent), signed["hotkey"],
                            identity["encryption"]["public_key"])
            return {"provider": provider, "envelope": seal(keys["deepline_api_key"], header)}
    sealed = {"provider": "openrouter"}
    for field, kind, secret in (
        ("envelope", "paid" if paid else "runtime", keys["openrouter_api_key"]),
        ("management_envelope", "management", keys["openrouter_management_key"]),
    ):
        header = Header(
            "openrouter",
            standing_purpose(kind, consent),
            signed["hotkey"],
            identity["encryption"]["public_key"],
        )
        sealed[field] = seal(secret, header)
    if keys.get("deepline_api_key") is not None:
        if not paid or signed["body"].get("task_scope") != "live_gtm_research":
            raise EnvelopeError("research paid consent required")
        sealed["deepline_envelope"] = seal(
            keys["deepline_api_key"],
            Header(
                "deepline",
                standing_purpose("paid", consent),
                signed["hotkey"],
                identity["encryption"]["public_key"],
            ),
        )
    return sealed
