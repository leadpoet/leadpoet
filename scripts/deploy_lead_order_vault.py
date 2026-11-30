#!/usr/bin/env python3
"""Turnkey Phala TEE vault compose hashing, live/offline activation, and status CLI."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
import tempfile
from pathlib import Path
from typing import Mapping, Optional
from urllib.parse import urlsplit

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from lead_order_vault import chain, trust  # noqa: E402

DEFAULT_COMPOSE_FILE = REPO_ROOT / "lead_order_vault" / "docker-compose.yml"
DEFAULT_DEPLOYMENT_FILE = trust.DEPLOYMENT_FILE
DEFAULT_IMAGE = "ghcr.io/leadpoet/lead-order-vault"
_HEX_40_RE = re.compile(r"^(?:0x)?([0-9a-fA-F]{40})$")
_HEX_ADDRESS_RE = re.compile(r"^0x([0-9a-fA-F]{40})$")
_IMAGE_DIGEST_RE = re.compile(r"^sha256:[0-9a-f]{64}$")


class DeploymentConfigError(ValueError):
    """Invalid deployment parameters or failed live attestation."""


def compute_compose_hash(
    compose_file: Path = DEFAULT_COMPOSE_FILE,
    *,
    image_digest: Optional[str] = None,
    image_name: str = DEFAULT_IMAGE,
) -> dict[str, str]:
    raw_bytes = Path(compose_file).read_bytes()
    if image_digest is not None:
        if not isinstance(image_digest, str) or not _IMAGE_DIGEST_RE.fullmatch(image_digest):
            raise DeploymentConfigError("image_digest must match sha256:<64 lowercase hex chars>")
        text = raw_bytes.decode("utf-8")
        pinned = f"{image_name}@{image_digest}"
        replaced, count = re.subn(
            r"^(\s*image:\s*).*$",
            rf"\g<1>{pinned}",
            text,
            count=1,
            flags=re.MULTILINE,
        )
        if count != 1:
            raise DeploymentConfigError("docker-compose.yml has no replaceable image line")
        raw_bytes = replaced.encode("utf-8")
    digest = hashlib.sha256(raw_bytes).hexdigest()
    result = {
        "compose_file": str(compose_file),
        "compose_hash": "0x" + digest,
        "sha256": digest,
    }
    if image_digest is not None:
        result["pinned_image"] = f"{image_name}@{image_digest}"
    return result


def _normalize_https_url(raw_url: str) -> str:
    if not isinstance(raw_url, str) or not raw_url.strip() or raw_url != raw_url.strip():
        raise DeploymentConfigError("url must be a non-empty https:// origin with no whitespace")
    parts = urlsplit(raw_url)
    if (
        parts.scheme != "https"
        or not parts.hostname
        or parts.username is not None
        or parts.password is not None
        or parts.path not in ("", "/")
        or parts.query
        or parts.fragment
    ):
        raise DeploymentConfigError("url must be https:// with a hostname and no path, query, or fragment")
    return raw_url.rstrip("/")


def _normalize_app_id(raw_app_id: str) -> str:
    match = _HEX_40_RE.fullmatch(str(raw_app_id or ""))
    if not match:
        raise DeploymentConfigError("app_id must be a 20-byte hex identifier (40 hex chars, optional 0x prefix)")
    return match.group(1).lower()


def _normalize_kms_contract(raw_contract: str) -> str:
    match = _HEX_ADDRESS_RE.fullmatch(str(raw_contract or ""))
    if not match:
        raise DeploymentConfigError("kms_contract must be a 0x-prefixed 20-byte EVM address")
    return "0x" + match.group(1).lower()


def _normalize_chain(raw_chain: str) -> str:
    normalized = str(raw_chain or "").strip().lower()
    if normalized not in chain.CHAIN_IDS:
        raise DeploymentConfigError(
            f"unsupported chain {raw_chain!r}; expected one of {sorted(chain.CHAIN_IDS)}"
        )
    return normalized


def _normalize_kms_root_pubkey(raw_pubkey: str) -> str:
    cleaned = str(raw_pubkey or "").strip().removeprefix("0x")
    if not cleaned:
        raise DeploymentConfigError("kms_root_public_key must be non-empty hex")
    try:
        compressed = chain._compressed(bytes.fromhex(cleaned))
    except (ValueError, chain.ChainError) as exc:
        raise DeploymentConfigError("kms_root_public_key is not a valid secp256k1 public key") from exc
    return compressed.hex()


def fetch_kms_root_public_key(*, rpc_url: str, chain_name: str, kms_contract_hex: str) -> str:
    try:
        if int(chain._rpc(rpc_url, "eth_chainId", []), 16) != chain.CHAIN_IDS.get(chain_name):
            raise DeploymentConfigError("Base RPC reported unexpected chainId")
        kms = bytes.fromhex(kms_contract_hex.removeprefix("0x"))
        info = chain._call(rpc_url, kms, "kmsInfo()")
        start = int.from_bytes(info[:32], "big")
        length = int.from_bytes(info[start : start + 32], "big")
        compressed = chain._compressed(info[start + 32 : start + 32 + length])
    except DeploymentConfigError:
        raise
    except Exception as exc:
        raise DeploymentConfigError(f"unable to read kmsInfo() from Base KMS contract: {exc}") from exc
    return compressed.hex()


def atomic_write_deployment(path: Path, deployment: Mapping[str, Optional[str]]) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    ordered = {name: deployment[name] for name in trust._DEPLOYMENT_FIELDS}
    payload = json.dumps(ordered, indent=2) + "\n"
    fd, tmp_name = tempfile.mkstemp(
        prefix=f".{target.name}.",
        suffix=".tmp",
        dir=str(target.parent),
    )
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        os.chmod(tmp_path, 0o644)
        os.replace(tmp_path, target)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise


def deployment_status(path: Path = DEFAULT_DEPLOYMENT_FILE) -> dict[str, object]:
    target = Path(path)
    try:
        loaded = trust.load_deployment(target)
    except trust.VaultNotConfigured:
        return {
            "active": False,
            "status": "unconfigured",
            "deployment_file": str(target),
            "url": None,
        }
    return {
        "active": True,
        "status": "active",
        "deployment_file": str(target),
        "url": loaded["url"],
        "app_id": loaded["app_id"],
        "kms_contract": loaded["kms_contract"],
        "kms_root_public_key": loaded["kms_root_public_key"],
        "chain": loaded["chain"],
    }


def activate_deployment(
    *,
    url: str,
    app_id: str,
    kms_contract: str,
    chain_name: str = "base",
    kms_root_public_key: Optional[str] = None,
    output_path: Path = DEFAULT_DEPLOYMENT_FILE,
    verify_live: bool = True,
    rpc_url: str = trust.BASE_RPC,
    expected_compose_hash: Optional[str] = None,
) -> dict[str, object]:
    normalized_url = _normalize_https_url(url)
    normalized_app = _normalize_app_id(app_id)
    normalized_kms = _normalize_kms_contract(kms_contract)
    normalized_chain = _normalize_chain(chain_name)

    if kms_root_public_key is not None:
        normalized_root = _normalize_kms_root_pubkey(kms_root_public_key)
    elif verify_live:
        normalized_root = fetch_kms_root_public_key(
            rpc_url=rpc_url,
            chain_name=normalized_chain,
            kms_contract_hex=normalized_kms,
        )
    else:
        raise DeploymentConfigError(
            "kms_root_public_key is required with --offline because Base KMS cannot be queried"
        )

    deployment = {
        "url": normalized_url,
        "app_id": normalized_app,
        "kms_root_public_key": normalized_root,
        "kms_contract": normalized_kms,
        "chain": normalized_chain,
    }

    verification: dict[str, object] = {"verified_live": False}
    if verify_live:
        try:
            identity, _ = trust.connect(deployment)
            owner = trust.on_chain(deployment, identity, rpc_url)
        except trust.TrustError as exc:
            raise DeploymentConfigError(str(exc)) from exc
        observed_compose = str(identity.get("compose_hash") or "").lower().removeprefix("0x")
        if expected_compose_hash is not None:
            expected_clean = str(expected_compose_hash).strip().lower().removeprefix("0x")
            if len(expected_clean) != 64 or any(c not in "0123456789abcdef" for c in expected_clean):
                raise DeploymentConfigError("expected_compose_hash must be 32-byte hex")
            if observed_compose != expected_clean:
                raise DeploymentConfigError(
                    f"live vault compose_hash 0x{observed_compose} differs from expected 0x{expected_clean}"
                )
        verification = {
            "verified_live": True,
            "app_owner": owner,
            "compose_hash": "0x" + observed_compose if observed_compose else None,
            "encryption_public_key": identity["encryption"]["public_key"],
            "receipts_public_key": identity["receipts"]["public_key"],
            "tls_spki_sha256": identity["tls"]["document"]["spki_sha256"],
        }

    atomic_write_deployment(output_path, deployment)
    verified_disk = trust.load_deployment(output_path)
    return {
        "active": True,
        "deployment_file": str(output_path),
        "deployment": dict(verified_disk),
        **verification,
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    compose = sub.add_parser(
        "compose-hash",
        help="Compute deterministic SHA-256 compose_hash for Base KMS approval",
    )
    compose.add_argument(
        "--compose-file",
        type=Path,
        default=DEFAULT_COMPOSE_FILE,
        help="Path to docker-compose.yml (default: lead_order_vault/docker-compose.yml)",
    )
    compose.add_argument(
        "--image-digest",
        help="Optional reproducible OCI manifest digest (sha256:...) to substitute before hashing",
    )
    compose.add_argument(
        "--image-name",
        default=DEFAULT_IMAGE,
        help="Container image repository when --image-digest is supplied",
    )

    activate = sub.add_parser(
        "activate",
        help="Validate Phala TDX vault config and atomically write deployment.json",
    )
    activate.add_argument("--url", required=True, help="TLS passthrough HTTPS URL (e.g. https://<id>-8080s.<domain>)")
    activate.add_argument("--app-id", required=True, help="Phala dstack 20-byte app ID (hex, with or without 0x)")
    activate.add_argument("--kms-contract", required=True, help="Base Onchain KMS contract address (0x...)")
    activate.add_argument("--chain", default="base", help="EVM chain name (default: base)")
    activate.add_argument(
        "--kms-root-public-key",
        help="SEC1 secp256k1 KMS root public key hex (auto-fetched from Base kmsInfo() in --verify-live mode)",
    )
    activate.add_argument(
        "--rpc",
        default=trust.BASE_RPC,
        help="Trusted Base JSON-RPC endpoint for --verify-live (default: https://mainnet.base.org)",
    )
    activate.add_argument(
        "--expected-compose-hash",
        help="Optional 32-byte compose_hash hex that the live TDX vault must report",
    )
    activate.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_DEPLOYMENT_FILE,
        help="Destination deployment.json path (default: lead_order_vault/deployment.json)",
    )
    mode = activate.add_mutually_exclusive_group()
    mode.add_argument(
        "--verify-live",
        dest="verify_live",
        action="store_true",
        default=True,
        help="Verify live TDX TLS session, KMS key chain, and Base contract approval before writing (default)",
    )
    mode.add_argument(
        "--offline",
        dest="verify_live",
        action="store_false",
        help="Validate formats and write deployment.json offline without live TDX/Base network calls",
    )

    status = sub.add_parser(
        "status",
        help="Report whether lead_order_vault/deployment.json is active or unconfigured",
    )
    status.add_argument(
        "--deployment",
        type=Path,
        default=DEFAULT_DEPLOYMENT_FILE,
        help="Path to deployment.json (default: lead_order_vault/deployment.json)",
    )
    return parser


def main(argv: Optional[list[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        if args.command == "compose-hash":
            report = compute_compose_hash(
                args.compose_file,
                image_digest=args.image_digest,
                image_name=args.image_name,
            )
        elif args.command == "activate":
            report = activate_deployment(
                url=args.url,
                app_id=args.app_id,
                kms_contract=args.kms_contract,
                chain_name=args.chain,
                kms_root_public_key=args.kms_root_public_key,
                output_path=args.output,
                verify_live=args.verify_live,
                rpc_url=args.rpc,
                expected_compose_hash=args.expected_compose_hash,
            )
        else:
            report = deployment_status(args.deployment)
    except (DeploymentConfigError, trust.TrustError, OSError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
