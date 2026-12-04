"""Decide whether the live vault can be trusted, and talk only to it.

Used by the miner CLI and by Leadpoet's gateway alike, so both trust exactly
the same thing: a vault whose keys chain to Phala's KMS root for the app in
``deployment.json``, reached over a TLS session that ends inside it.

``on_chain`` then reads Base itself: the KMS root key, the app's
registration and the approval of the build the vault reports. What is left
to compare by hand is one address, ``kms_contract``, with the one Phala
publishes.
"""

from __future__ import annotations

import http.client
import json
import re
import shutil
import subprocess
import tempfile
import ssl
from pathlib import Path
from typing import Any, Mapping, Optional, Tuple
from urllib.parse import urlsplit

from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives import hashes
from cryptography.hazmat.primitives.asymmetric import ec

from . import chain
from .envelope import (ENCRYPTION_DOMAIN, IDENTITY_SCHEMA, KEY_ALGORITHM, RECEIPTS_DOMAIN, TLS_SCHEMA, boot_report_data, canonical,
                       spki_sha256)

BASE_RPC = "https://mainnet.base.org"
DEPLOYMENT_FILE = Path(__file__).with_name("deployment.json")
_DEPLOYMENT_FIELDS = ("url", "app_id", "kms_root_public_key", "kms_contract", "chain")


_PIN_FIELDS = ("compose_hash", "os_image_hash", "verified_tls_spki_sha256")
# Builds already reviewed for the next vault update. Listing one lets miners and
# the gateway accept the updated vault as soon as it boots, after the same full
# boot verification and Base approval check, instead of refusing it until a new
# release pins it. ``activate`` writes a deployment without this list, so it
# lasts only until the update is promoted.
_NEXT_FIELD = "next_compose_hashes"
_MAX_NEXT = 4
# Phala Cloud's non-dev Intel TDX dstack 0.6.5 OS reference manifest.
VERIFIER_IMAGE = ("ghcr.io/dstack-tee/dstack-verifier:0.6.5"
                  "@sha256:a8f4d606ec53bbbf05bb128d618de1de8fbe2f0b8679d326b34710260a290ca4")
PRODUCTION_OS = "4771a29e03e93f0e2d5e37174cd8bb1112942c9689deb36b16c5df9e183d8623"


class TrustError(Exception):
    """The vault, or something it signed, cannot be trusted."""


class VaultNotConfigured(TrustError):
    """The shipped empty deployment has not selected a vault yet."""


def load_deployment(path: Path = DEPLOYMENT_FILE) -> Mapping:
    deployment = json.loads(path.read_text())
    if not isinstance(deployment, Mapping):
        raise TrustError("deployment.json must be an object")
    if set(deployment) == set(_DEPLOYMENT_FIELDS) and all(deployment[name] is None for name in _DEPLOYMENT_FIELDS):
        raise VaultNotConfigured("The vault is not deployed yet (empty deployment.json).")
    missing = [name for name in _DEPLOYMENT_FIELDS if not deployment.get(name)]
    if missing:
        raise TrustError("The vault is not deployed yet (deployment.json is missing %s)." % ", ".join(missing))
    parts = urlsplit(str(deployment["url"]))
    if (parts.scheme != "https" or not parts.hostname or parts.path not in ("", "/") or parts.query
            or parts.fragment or parts.username is not None or parts.password is not None):
        raise TrustError("deployment.json url must be https with no path")
    if (deployment.get("chain") != "base" or deployment.get("kms_contract") != chain.BASE_KMS
            or not re.fullmatch(r"[0-9a-f]{40}", str(deployment.get("app_id", "")))
            or not all(re.fullmatch(r"[0-9a-f]{64}", str(deployment.get(k, ""))) for k in _PIN_FIELDS)
            or deployment["os_image_hash"] != PRODUCTION_OS
            or not re.fullmatch(r"(?:[0-9a-f]{2})+", str(deployment.get("kms_ca_public_key", "")))):
        raise TrustError("deployment.json lacks reviewed TDX, Base KMS and boot pins; activate it first")
    following = deployment.get(_NEXT_FIELD, [])
    if (not isinstance(following, list) or len(following) > _MAX_NEXT
            or not all(isinstance(h, str) and re.fullmatch(r"[0-9a-f]{64}", h) for h in following)
            or len(set(following)) != len(following) or deployment["compose_hash"] in following):
        raise TrustError("deployment.json next_compose_hashes must list distinct reviewed builds")
    return deployment


def reviewed_compose_hashes(deployment: Mapping) -> frozenset:
    """The active build and any reviewed next build ``deployment`` trusts."""
    return frozenset([deployment["compose_hash"], *deployment.get(_NEXT_FIELD, ())])


def _reported_compose(identity: Mapping) -> str:
    return str(identity.get("compose_hash") or "").lower().removeprefix("0x")


def tls_context(certificate_pem: Optional[str]) -> ssl.SSLContext:
    """Accept only ``certificate_pem``, or, with None, any certificate, which
    ``connect`` then checks against the vault's signed identity."""

    context = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
    context.minimum_version = ssl.TLSVersion.TLSv1_3
    # The vault's certificate is self-signed and names no host; it is trusted
    # only as the exact key its identity signed.
    context.check_hostname = False
    if certificate_pem is None:
        context.verify_mode = ssl.CERT_NONE
    else:
        context.verify_flags |= ssl.VERIFY_X509_PARTIAL_CHAIN
        context.load_verify_locations(cadata=certificate_pem)
    return context


def connect_identity(deployment: Mapping) -> Tuple[Mapping, str]:
    """The verified identity and the vault's certificate, from one TLS session.

    The identity is read over the same session whose certificate it must
    sign, so the session provably ends inside the vault.
    """

    parts = urlsplit(str(deployment["url"]))
    connection = http.client.HTTPSConnection(parts.hostname, parts.port or 443, timeout=30,
                                             context=tls_context(None))
    try:
        connection.request("GET", "/v1/identity")
        certificate = connection.sock.getpeercert(binary_form=True) if connection.sock else None
        if not certificate:
            raise TrustError("The vault sent no certificate.")
        response = connection.getresponse()
        if response.status != 200:
            raise TrustError("The vault's identity answered %d." % response.status)
        identity = json.loads(response.read(65536))
    except http.client.HTTPException:
        raise TrustError("The vault's identity answer is not HTTP.") from None
    except (ValueError, RecursionError):
        raise TrustError("The vault's identity is not JSON.") from None
    finally:
        connection.close()
    identity = verified_identity(deployment, identity)
    tls = verify_signed(identity, identity.get("tls"))
    if tls != {"schema": TLS_SCHEMA, "boot_id": identity.get("boot_id"), "spki_sha256": spki_sha256(certificate)}:
        raise TrustError("The TLS session does not end in the vault (a gateway or proxy ended it).")
    return identity, ssl.DER_cert_to_PEM_cert(certificate)


def verify_boot(deployment: Mapping, identity: Mapping, pem: str) -> None:
    """Use the official full dstack verifier with current Intel collateral and measured OS/app."""
    parts = urlsplit(deployment["url"])
    conn = http.client.HTTPSConnection(parts.hostname, parts.port or 443, timeout=30, context=tls_context(pem))
    try:
        conn.request("GET", "/v1/attestation")
        response = conn.getresponse()
        body = response.read(2 * 1024 * 1024 + 1)
        if response.status != 200 or len(body) > 2 * 1024 * 1024:
            raise TrustError("vault boot attestation unavailable")
        evidence = json.loads(body)
        if not isinstance(evidence, dict) or not re.fullmatch(r"(?:[0-9a-f]{2})+", str(evidence.get("attestation", ""))):
            raise TrustError("invalid dstack attestation")
    finally:
        conn.close()
    # The official CLI checks the quote, Intel collateral, RTMR log and OS measurements.
    # Use a fresh private directory for the request, result and working directory.
    with tempfile.TemporaryDirectory() as td:
        path = Path(td) / "evidence.json"
        path.write_text(json.dumps({"quote": None, "attestation": evidence["attestation"]}))
        verifier = shutil.which("dstack-verifier")
        command = ([verifier, "--verify", str(path)] if verifier else [
            "docker", "run", "--rm", "--pull=never", "--platform", "linux/amd64", "-i",
            "--read-only", "--cap-drop=ALL", "--security-opt=no-new-privileges", "--tmpfs", "/tmp",
            "--entrypoint", "sh", VERIFIER_IMAGE, "-c",
            "cat >/tmp/proof.json && exec dstack-verifier --verify /tmp/proof.json",
        ])
        try:
            proc = subprocess.run(command, cwd=td, input=None if verifier else path.read_bytes(),
                                  capture_output=True, timeout=330)
            if proc.returncode != 0:
                raise TrustError("dstack-verifier could not validate the boot evidence")
            result = json.loads(proc.stdout)
        except (OSError, ValueError, subprocess.TimeoutExpired) as exc:
            raise TrustError("full dstack-verifier is required for a new vault boot") from exc
    require_boot_report(deployment, identity, result)


def require_boot_report(deployment: Mapping, identity: Mapping, result: Mapping) -> None:
    details = result.get("details") if isinstance(result, Mapping) else None
    app = details.get("app_info") if isinstance(details, Mapping) else None
    if not isinstance(app, Mapping):
        raise TrustError("missing TDX measurement report")
    if (result.get("is_valid") is not True
            or not all(details.get(k) is True for k in ("quote_verified", "event_log_verified", "os_image_hash_verified"))
            or details.get("tee_variant") != "dstack-tdx" or details.get("tcb_status") != "UpToDate"
            or details.get("os_image_is_dev") is True
            or details.get("report_data") != boot_report_data(identity)
            or app.get("app_id") != deployment["app_id"]
            or app.get("compose_hash") not in reviewed_compose_hashes(deployment)
            or app.get("compose_hash") != _reported_compose(identity)
            or app.get("os_image_hash") != PRODUCTION_OS
            or details.get("key_provider") != {"name": "kms", "id": deployment["kms_ca_public_key"]}):
        raise TrustError("TDX verification differs from the reviewed boot, build, app or Base KMS")


def connect(deployment: Mapping) -> Tuple[Mapping, str]:
    identity, pem = connect_identity(deployment)
    spki = identity["tls"]["document"]["spki_sha256"]
    if (not deployment.get("compose_hash") or _reported_compose(identity) not in reviewed_compose_hashes(deployment)
            or deployment.get("os_image_hash") != PRODUCTION_OS or not deployment.get("kms_ca_public_key")):
        raise TrustError("vault build differs from its reviewed TDX deployment")
    if spki != deployment.get("verified_tls_spki_sha256") or _reported_compose(identity) != deployment["compose_hash"]:
        # A new boot needs its own proof. The live TLS handshake proves possession of
        # an already verified key without a hardware-verifier install on each miner.
        # That key was pinned with the active build, so a next build always needs it.
        verify_boot(deployment, identity, pem)
    return identity, pem


def verified_identity(deployment: Mapping, identity: Any) -> Mapping:
    """Return the identity only if both vault keys chain to the KMS root for our app."""

    if not isinstance(identity, Mapping) or identity.get("schema") != IDENTITY_SCHEMA:
        raise TrustError("The vault's identity is not an identity document.")
    app_id = str(deployment["app_id"]).lower().removeprefix("0x")
    if str(identity.get("app_id", "")).lower().removeprefix("0x") != app_id:
        raise TrustError("The vault reports a different app id than deployment.json.")
    for name, domain in (("encryption", ENCRYPTION_DOMAIN), ("receipts", RECEIPTS_DOMAIN)):
        key = identity.get(name)
        if not isinstance(key, Mapping) or key.get("domain") != domain or key.get("algorithm") != KEY_ALGORITHM:
            raise TrustError("The vault's %s key is not the expected kind." % name)
        try:
            chain.verify_key(algorithm=KEY_ALGORITHM, domain=domain, public_key_hex=str(key.get("public_key", "")),
                             signature_chain=list(key.get("signature_chain") or []), app_id_hex=app_id,
                             kms_root_public_key_hex=str(deployment["kms_root_public_key"]))
        except chain.ChainError as error:
            raise TrustError("The vault's %s key does not chain to the KMS root (%s)." % (name, error)) from None
    return identity


def on_chain(deployment: Mapping, identity: Mapping, rpc_url: str, *, batch: bool = False) -> str:
    """The app's owner on Base, once Base confirms what ``deployment.json`` and the vault claim."""

    try:
        return chain.on_chain(rpc_url=rpc_url, chain=str(deployment["chain"]),
                              kms_contract_hex=str(deployment["kms_contract"]), app_id_hex=str(deployment["app_id"]),
                              kms_root_public_key_hex=str(deployment["kms_root_public_key"]),
                              compose_hash_hex=str(identity.get("compose_hash") or ""),
                              kms_ca_public_key_hex=deployment.get("kms_ca_public_key"), batch=batch)
    except chain.ChainError as error:
        raise TrustError("Base does not confirm the vault (%s)." % error) from None


def verify_signed(identity: Mapping, signed: Any) -> Mapping:
    """The document of ``signed`` if the verified identity's receipts key signed it.

    Never trust the ``public_key`` a signed document carries itself.
    """

    if not isinstance(signed, Mapping) or not isinstance(signed.get("document"), Mapping):
        raise TrustError("A signed vault document is malformed.")
    try:
        key = ec.EllipticCurvePublicKey.from_encoded_point(ec.SECP256K1(),
                                                           bytes.fromhex(identity["receipts"]["public_key"]))
        key.verify(bytes.fromhex(str(signed.get("signature"))), canonical(signed["document"]),
                   ec.ECDSA(hashes.SHA256()))
    except (InvalidSignature, ValueError):
        raise TrustError("A vault document is not signed by the vault's receipts key.") from None
    return signed["document"]
