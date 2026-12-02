"""Fail-closed gateway release checks that run before shutdown."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import re
from typing import Any, Dict, Mapping, Optional, Sequence

from gateway.tee.release_manifest_v2 import validate_release_manifest
from gateway.tee.topology import (
    ROLE_SPECS, TopologyError, _imds_instance_type, _observed_capacity,
    validate_manifest, validate_production_capacity,
)


_COMMIT_RE = re.compile(r"^[0-9a-f]{40}$")


class GatewayRestartPreflightV2Error(RuntimeError):
    """The selected host or release cannot safely replace production."""


def _json(path: Path, field: str) -> Dict[str, Any]:
    try:
        value = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise GatewayRestartPreflightV2Error(
            "%s is unavailable or invalid" % field
        ) from exc
    if not isinstance(value, Mapping):
        raise GatewayRestartPreflightV2Error("%s must be an object" % field)
    return dict(value)


def verify_gateway_restart_preflight_v2(
    *,
    deploy_commit: str,
    release_manifest: Mapping[str, Any],
    topology_manifest: Mapping[str, Any],
    topology_mode: str,
    instance_type: str,
    parent_vcpus: int,
    parent_memory_mib: int,
) -> Dict[str, Any]:
    commit = str(deploy_commit or "").lower()
    if not _COMMIT_RE.fullmatch(commit):
        raise GatewayRestartPreflightV2Error("gateway deployment commit is invalid")
    release = validate_release_manifest(release_manifest)
    if release["commit_sha"] != commit:
        raise GatewayRestartPreflightV2Error(
            "local gateway release is for another commit"
        )
    topology = validate_manifest(topology_manifest)
    mode = str(topology_mode or "")
    if mode not in {"full", "component"}:
        raise GatewayRestartPreflightV2Error(
            "GATEWAY_TEE_TOPOLOGY_MODE must be full or component"
        )
    if mode == "full":
        try:
            validate_production_capacity(
                instance_type=instance_type, parent_vcpus=parent_vcpus, parent_memory_mib=parent_memory_mib
            )
        except TopologyError as exc:
            raise GatewayRestartPreflightV2Error(str(exc)) from exc
    return {
        "schema_version": "leadpoet.gateway_restart_preflight.v3",
        "status": "ready",
        "deploy_commit": commit,
        "release_hash": release["release_hash"],
        "topology_hash": topology["topology_hash"],
        "topology_mode": mode,
        "instance_type": instance_type,
        "parent_vcpus": int(parent_vcpus),
        "parent_memory_mib": int(parent_memory_mib),
        "role_count": len(ROLE_SPECS) if mode == "full" else 1,
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--deploy-commit", required=True)
    parser.add_argument("--release-manifest", required=True, type=Path)
    parser.add_argument("--topology-manifest", required=True, type=Path)
    parser.add_argument("--config-dir", required=True, type=Path)
    parser.add_argument("--topology-mode", choices=("full", "component"), required=True)
    args = parser.parse_args(argv)
    try:
        from scripts.gateway_git_deploy import write_tree_verification_evidence

        candidate_tree_evidence = write_tree_verification_evidence(
            repo_root=Path(
                os.environ.get("LEADPOET_REPO_ROOT", "/home/ec2-user/leadpoet_repo")
            ),
            materialized_root=Path.cwd(),
            target_sha=str(args.deploy_commit).lower(),
            phase="prepared_archive",
            strict_extras=True,
            output_path=args.config_dir / "gateway-candidate-tree-preflight.json",
        )
    except Exception as exc:
        raise GatewayRestartPreflightV2Error(
            "prepared gateway candidate tree does not match its exact Git blobs"
        ) from exc
    parent_vcpus, parent_memory_mib = _observed_capacity()
    result = verify_gateway_restart_preflight_v2(
        deploy_commit=args.deploy_commit,
        release_manifest=_json(args.release_manifest, "gateway release manifest"),
        topology_manifest=_json(args.topology_manifest, "gateway topology manifest"),
        topology_mode=args.topology_mode,
        instance_type=_imds_instance_type(),
        parent_vcpus=parent_vcpus,
        parent_memory_mib=parent_memory_mib,
    )
    result["prepared_candidate_tree"] = candidate_tree_evidence
    print(json.dumps(result, sort_keys=True, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
