#!/usr/bin/env python3
"""Turnkey Phala TEE vault compose hashing, live/offline activation, and status CLI."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
import time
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
# Phala's published Base KmsAuth proxy (phala-pay/deploy/onchain-kms.json).
BASE_KMS = chain.BASE_KMS
_HEX_40_RE = re.compile(r"^(?:0x)?([0-9a-fA-F]{40})$")
_HEX_ADDRESS_RE = re.compile(r"^0x([0-9a-fA-F]{40})$")
_IMAGE_DIGEST_RE = re.compile(r"^sha256:[0-9a-f]{64}$")
# Phala Cloud replaces an empty pre-launch script with its managed default, which
# runs as root before the vault and reads host-supplied /dstack/user_config. The
# vault is prepared with this measured no-op instead; any other script is refused.
NOOP_PRE_LAUNCH_SCRIPT = "#!/bin/sh\n# SN71 lead-order vault: no pre-launch steps.\n"


class DeploymentConfigError(ValueError):
    """Invalid deployment parameters or failed live attestation."""


def compute_compose_hash(compose_file: Path, *, image_digest: str) -> dict[str, str]:
    """Hash the exact app-compose JSON Phala prepared, including its runtime options."""
    if not _IMAGE_DIGEST_RE.fullmatch(image_digest or "") or image_digest == "sha256:" + "0" * 64:
        raise DeploymentConfigError("the reviewed non-placeholder OCI digest is required")
    raw = Path(compose_file).read_bytes()
    if len(raw) > 256 * 1024:
        raise DeploymentConfigError("app-compose is too large")
    app = json.loads(raw)
    pinned = f"{DEFAULT_IMAGE}@{image_digest}"
    expected = DEFAULT_COMPOSE_FILE.read_text().replace(f"{DEFAULT_IMAGE}@sha256:" + "0" * 64, pinned)
    fields = {"allowed_envs", "docker_compose_file", "features", "gateway_enabled", "init_script",
              "kms_enabled", "local_key_provider_enabled", "manifest_version", "name", "no_instance_id",
              "port_policy", "pre_launch_script", "public_logs", "public_sysinfo", "public_tcbinfo",
              "runner", "secure_time", "storage_fs", "tproxy_enabled", "key_provider", "key_provider_id",
              "requirements", "env_pubkey", "salt"}
    if (not isinstance(app, dict) or set(app) - fields or app.get("docker_compose_file") != expected
            or app.get("runner") != "docker-compose" or str(app.get("manifest_version")) not in {"2", "3"}
            or app.get("kms_enabled") is not True or app.get("key_provider") != "kms"
            or not re.fullmatch(r"(?:[0-9a-f]{2})+", str(app.get("key_provider_id", "")))
            or app.get("allowed_envs") != ["LEAD_ORDER_VAULT_CALLER_TOKEN"]
            or app.get("public_logs") is not False or app.get("public_sysinfo") is not False
            or app.get("no_instance_id", False) is not False
            or app.get("features", ["kms", "tproxy-net"]) != ["kms", "tproxy-net"]
            or app.get("local_key_provider_enabled", False) is not False
            or app.get("requirements") not in (None, {}, {"tdx_measure_acpi_tables": True})
            or app.get("init_script") or app.get("pre_launch_script") not in (None, "", NOOP_PRE_LAUNCH_SCRIPT)):
        raise DeploymentConfigError("app-compose differs from the reviewed vault workload or KMS policy")
    digest = hashlib.sha256(raw).hexdigest()
    return {"compose_hash": "0x" + digest, "sha256": digest, "pinned_image": pinned,
            "kms_ca_public_key": app["key_provider_id"]}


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


def fetch_kms_keys(rpc_url: str, chain_name: str, kms_contract_hex: str) -> tuple[str, str]:
    if int(chain._rpc(rpc_url, "eth_chainId", []), 16) != chain.CHAIN_IDS[chain_name]:
        raise DeploymentConfigError("unexpected Base chain id")
    return chain.kms_public_keys(rpc_url, bytes.fromhex(kms_contract_hex[2:]))


def atomic_write_deployment(path: Path, deployment: Mapping[str, Optional[str]]) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(deployment, indent=2, sort_keys=True) + "\n"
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


def deployment_status(path: Path = DEFAULT_DEPLOYMENT_FILE, *, verify_live=False, rpc_url=trust.BASE_RPC) -> dict[str, object]:
    target = Path(path)
    try:
        loaded = trust.load_deployment(target)
    except trust.VaultNotConfigured:
        if verify_live:
            raise DeploymentConfigError("live check requires a configured vault") from None
        return {
            "active": False,
            "status": "unconfigured",
            "deployment_file": str(target),
            "url": None,
        }
    report = {"active": True, "status": "configured", "deployment_file": str(target),
              "url": loaded["url"], "app_id": loaded["app_id"], "compose_hash": loaded["compose_hash"],
              "next_compose_hashes": list(loaded.get("next_compose_hashes", []))}
    if verify_live:
        identity, _ = trust.connect(loaded)
        report.update(verified_live=True, live_compose_hash=identity.get("compose_hash"), live_boot_id=identity.get("boot_id"),
                      app_owner=trust.on_chain(loaded, identity, rpc_url))
    return report


_PILOT_TIMER = "leadpoet-collection-pilot.timer"
_PILOT_SERVICE = "leadpoet-collection-pilot.service"
# Other checkouts on the gateway host that verify the vault: the gateway release, the
# release slots its running Arena API, driver and edge record, and the watch runner
# (watch, billing lookups and export) that these units run from.
_GATEWAY_ROOT = Path("/home/ec2-user/leadpoet_repo")
_ARENA_RUNTIME = Path("/home/ec2-user/.config/leadpoet/arena-runtime")
_VAULT_CLIENT_UNITS = ("leadpoet-collection-watch.service", "leadpoet-collection-export.service")


def _unit_states(*units):
    result = subprocess.run(
        ["/usr/bin/systemctl", "show", "--property=ActiveState", "--value", *units],
        check=True, capture_output=True, text=True,
    )
    return result.stdout.split()


def _vault_client_files():
    result = subprocess.run(
        ["/usr/bin/systemctl", "show", "--property=WorkingDirectory", "--value", *_VAULT_CLIENT_UNITS],
        check=True, capture_output=True, text=True,
    )
    roots = {REPO_ROOT, _GATEWAY_ROOT, *(Path(line) for line in result.stdout.split())}
    # gw_restart.sh writes one record per running component and removes it on stop.
    for record in sorted(_ARENA_RUNTIME.glob("*-process.json")):
        try:
            roots.add(Path(json.loads(record.read_text())["cwd"]))
        except (OSError, ValueError, KeyError, TypeError) as error:
            raise DeploymentConfigError(f"unreadable Arena process record: {record}") from error
    return sorted(root / "lead_order_vault" / "deployment.json" for root in roots)


def _require_vault_clients_accept(compose, app_id):
    """A cutover must not leave any checkout pinned to builds that will no longer boot."""
    stale = []
    for path in _vault_client_files():
        try:
            pinned = trust.load_deployment(path)
        except (OSError, ValueError, trust.TrustError):
            stale.append(str(path))
            continue
        if pinned["app_id"] != app_id or compose not in trust.reviewed_compose_hashes(pinned):
            stale.append(str(path))
    if stale:
        raise DeploymentConfigError(
            "deploy the staged deployment.json to every vault client before the cutover: " + ", ".join(stale))


def collection_update(compose, owner):
    """Hold the production worker timer across the operator's manual Phala commit."""
    compose = compose.lower().removeprefix("0x")
    before = deployment_status(verify_live=True)
    if (not re.fullmatch(r"[0-9a-f]{64}", compose)
            or compose not in {before["compose_hash"], *before["next_compose_hashes"]}
            or not _HEX_ADDRESS_RE.fullmatch(owner)
            or before["app_owner"].lower() != owner.lower() or not before.get("live_boot_id")):
        raise DeploymentConfigError("expected a staged build, verified old boot and matching Safe owner")
    _require_vault_clients_accept(compose, before["app_id"])
    if _unit_states(_PILOT_TIMER) != ["active"]:
        raise DeploymentConfigError("pilot timer was not active; preserve the existing operator pause")

    def set_timer(action):
        subprocess.run(["sudo", "-n", "/usr/bin/systemctl", action, _PILOT_TIMER], check=True)

    print("Previously active timer. Old boot:", before["live_boot_id"], flush=True)
    set_timer("stop")
    # The oneshot dispatcher stays activating until all its shard loops have drained.
    # Also inspect the loaded shard instances so an independently started one is visible.
    deadline = time.monotonic() + 2 * 3600
    while True:
        if _unit_states(_PILOT_TIMER) != ["inactive"]:
            raise DeploymentConfigError("pilot timer did not stay stopped")
        parent = _unit_states(_PILOT_SERVICE)
        shards = _unit_states("leadpoet-collection-shard@*.service")
        if parent == ["inactive"] and all(state == "inactive" for state in shards):
            break
        if "failed" in parent + shards or time.monotonic() >= deadline:
            raise DeploymentConfigError("drain incomplete; inspect units before committing in Phala")
        time.sleep(5)
    print("Collection drained. Commit the reviewed update in Phala now.", flush=True)
    deadline = time.monotonic() + 1800
    while time.monotonic() < deadline:
        try:
            live = deployment_status(verify_live=True)
        except (trust.TrustError, chain.ChainError, OSError, ValueError):
            time.sleep(15)
            continue
        if (live.get("live_boot_id") and live["live_boot_id"] != before["live_boot_id"]
                and str(live["live_compose_hash"]).lower().removeprefix("0x") == compose
                and live["app_owner"].lower() == owner.lower()):
            if _unit_states(_PILOT_TIMER) != ["inactive"]:
                raise DeploymentConfigError("timer changed during cutover; inspect the release lock")
            set_timer("start")
            if _unit_states(_PILOT_TIMER) != ["active"]:
                raise DeploymentConfigError("verified boot but pilot timer did not resume")
            return {"resumed": True, "live_compose_hash": compose, "live_boot_id": live["live_boot_id"]}
        time.sleep(15)
    raise DeploymentConfigError("new boot was not verified in 30 minutes; timer remains stopped")


def stage_next(*, app_compose: Path, image_digest: str, output_path=DEFAULT_DEPLOYMENT_FILE) -> dict[str, object]:
    """List a prepared build in ``next_compose_hashes`` so clients accept it on boot.

    The build passes the same workload and KMS checks as ``activate``. Base must
    still approve it, and its boot is still verified in full before any use.
    """
    measured = compute_compose_hash(app_compose, image_digest=image_digest)
    deployment = dict(trust.load_deployment(output_path))
    if measured["kms_ca_public_key"] != deployment["kms_ca_public_key"]:
        raise DeploymentConfigError("prepared workload uses a different KMS than the active deployment")
    if measured["sha256"] == deployment["compose_hash"]:
        raise DeploymentConfigError("prepared workload is already the active build")
    following = list(deployment.get("next_compose_hashes", []))
    if measured["sha256"] not in following:
        following.append(measured["sha256"])
    if len(following) > trust._MAX_NEXT:
        raise DeploymentConfigError("too many next builds are staged; promote or remove one first")
    deployment["next_compose_hashes"] = following
    atomic_write_deployment(output_path, deployment)
    return {"staged": measured["compose_hash"], "pinned_image": measured["pinned_image"],
            "next_compose_hashes": list(trust.load_deployment(output_path)["next_compose_hashes"]),
            "deployment_file": str(output_path)}


def activate_deployment(*, url: str, app_id: str, kms_contract: str, chain_name: str = "base",
                        kms_root_public_key=None, output_path=DEFAULT_DEPLOYMENT_FILE,
                        verify_live=True, rpc_url=trust.BASE_RPC, expected_compose_hash=None,
                        app_compose=None, image_digest=None) -> dict[str, object]:
    deployment = {"url": _normalize_https_url(url), "app_id": _normalize_app_id(app_id),
                  "kms_contract": _normalize_kms_contract(kms_contract), "chain": _normalize_chain(chain_name)}
    if kms_root_public_key is not None:
        deployment["kms_root_public_key"] = _normalize_kms_root_pubkey(kms_root_public_key)
    if not verify_live:
        return {"active": False, "verified_live": False, "deployment": deployment}
    if deployment["kms_contract"] != BASE_KMS:
        raise DeploymentConfigError("live activation requires the published Phala Base KMS contract")
    if app_compose is None:
        raise DeploymentConfigError("the exact prepared app-compose and release image digest are required")
    measured = compute_compose_hash(app_compose, image_digest=image_digest)
    if expected_compose_hash is not None and str(expected_compose_hash).lower().removeprefix("0x") != measured["sha256"]:
        raise DeploymentConfigError("prepared app-compose hash differs from the expected value")
    root, ca = fetch_kms_keys(rpc_url, deployment["chain"], deployment["kms_contract"])
    if deployment.get("kms_root_public_key", root) != root or measured["kms_ca_public_key"] != ca:
        raise DeploymentConfigError("prepared workload or pinned root differs from Base kmsInfo()")
    deployment.update(kms_root_public_key=root, kms_ca_public_key=ca, compose_hash=measured["sha256"],
                      os_image_hash=trust.PRODUCTION_OS)
    identity, pem = trust.connect_identity(deployment)
    if str(identity.get("compose_hash")).lower().removeprefix("0x") != deployment["compose_hash"]:
        raise DeploymentConfigError("live vault differs from the reviewed app-compose")
    trust.verify_boot(deployment, identity, pem)
    owner = trust.on_chain(deployment, identity, rpc_url)
    deployment["verified_tls_spki_sha256"] = identity["tls"]["document"]["spki_sha256"]
    atomic_write_deployment(output_path, deployment)
    return {"active": True, "verified_live": True, "app_owner": owner, "compose_hash": measured["compose_hash"],
            "deployment": trust.load_deployment(output_path), "deployment_file": str(output_path)}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    compose = sub.add_parser(
        "compose-hash",
        help="Compute deterministic SHA-256 compose_hash for Base KMS approval",
    )
    compose.add_argument("--app-compose", "--compose-file", dest="compose_file", required=True, type=Path,
                         help="Exact serialized Phala app-compose JSON")
    compose.add_argument("--image-digest", required=True, help="OCI digest from the reproducible vault release")

    activate = sub.add_parser(
        "activate",
        help="Validate Phala TDX vault config and atomically write deployment.json",
    )
    activate.add_argument("--app-compose", type=Path, help="Exact serialized app-compose required for activation")
    activate.add_argument("--image-digest", help="Reviewed OCI digest required for activation")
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
        help="Preview identifiers offline, without writing a deployment",
    )

    update = sub.add_parser("collection-update", help="Drain the gateway worker during a manual Phala update")
    update.add_argument("--expected-compose-hash", required=True)
    update.add_argument("--expected-owner", required=True)
    stage = sub.add_parser(
        "stage-next",
        help="Add a prepared, reviewed build to next_compose_hashes before committing it in Phala",
    )
    stage.add_argument("--app-compose", required=True, type=Path, help="Exact serialized app-compose Phala prepared")
    stage.add_argument("--image-digest", required=True, help="OCI digest from the reproducible vault release")
    stage.add_argument("--deployment", type=Path, default=DEFAULT_DEPLOYMENT_FILE,
                       help="Path to deployment.json (default: lead_order_vault/deployment.json)")

    status = sub.add_parser(
        "status",
        help="Report whether lead_order_vault/deployment.json is active or unconfigured",
    )
    status.add_argument("--verify-live", action="store_true", help="Check the serving vault boot and current Base approvals")
    status.add_argument("--rpc", default=trust.BASE_RPC, help="Trusted Base RPC for live status")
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
                expected_compose_hash=args.expected_compose_hash, app_compose=args.app_compose,
                image_digest=args.image_digest,
            )
        elif args.command == "collection-update":
            report = collection_update(args.expected_compose_hash, args.expected_owner)
        elif args.command == "stage-next":
            report = stage_next(app_compose=args.app_compose, image_digest=args.image_digest,
                                output_path=args.deployment)
        else:
            report = deployment_status(args.deployment, verify_live=args.verify_live, rpc_url=args.rpc)
    except (DeploymentConfigError, trust.TrustError, chain.ChainError, OSError, ValueError, subprocess.CalledProcessError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
