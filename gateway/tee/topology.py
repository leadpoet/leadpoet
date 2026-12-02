"""Canonical coordinator-enclave topology for the gateway deployment."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
from typing import Any, Dict, Mapping, Optional, Sequence
from urllib.request import Request, urlopen


TOPOLOGY_SCHEMA_VERSION = "leadpoet.gateway_enclave_topology.v4"
PRODUCTION_PARENT_VCPUS = 16
# Linux MemTotal excludes firmware/kernel reservations. Keep the original R7i
# observed floor and the same fraction of nominal capacity on M7i.
PARENT_PROFILES = {
    "m7i.4xlarge": {"memory_mib": 65536, "min_observed_memory_mib": 62500},
    "r7i.4xlarge": {"memory_mib": 131072, "min_observed_memory_mib": 125000},
}

COORDINATOR_ROLE = "gateway_coordinator"

ROLE_SPECS = {
    COORDINATOR_ROLE: {
        "cid": 16,
        "vcpus": 2,
        "memory_mib": 8 * 1024,
        "service_role": COORDINATOR_ROLE,
    },
}

HOST_RESERVED_VCPUS = PRODUCTION_PARENT_VCPUS - 2


class TopologyError(ValueError):
    """The selected parent cannot safely host the measured coordinator."""


def topology_document() -> Dict[str, Any]:
    return {
        "schema_version": TOPOLOGY_SCHEMA_VERSION,
        "production_parents": {name: dict(spec) for name, spec in PARENT_PROFILES.items()},
        "production_parent_vcpus": PRODUCTION_PARENT_VCPUS,
        "host_reserved_vcpus": HOST_RESERVED_VCPUS,
        "roles": {
            role: dict(spec) for role, spec in sorted(ROLE_SPECS.items())
        },
    }


def topology_hash() -> str:
    encoded = json.dumps(
        topology_document(),
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
    ).encode("ascii")
    return "sha256:" + hashlib.sha256(encoded).hexdigest()


def manifest_document() -> Dict[str, Any]:
    return {**topology_document(), "topology_hash": topology_hash()}


def validate_manifest(value: Mapping[str, Any]) -> Dict[str, Any]:
    expected = manifest_document()
    if not isinstance(value, Mapping) or dict(value) != expected:
        raise TopologyError("gateway enclave topology manifest is not canonical")
    return expected


def role_spec(role: str) -> Dict[str, Any]:
    if role not in ROLE_SPECS:
        raise TopologyError("unknown gateway enclave role")
    return dict(ROLE_SPECS[role])


def _imds_instance_type(timeout_seconds: float = 2.0) -> str:
    try:
        token_request = Request(
            "http://169.254.169.254/latest/api/token",
            method="PUT",
            headers={"X-aws-ec2-metadata-token-ttl-seconds": "60"},
        )
        with urlopen(token_request, timeout=timeout_seconds) as response:
            token = response.read().decode("ascii").strip()
        if not token:
            raise ValueError("empty IMDS token")
        type_request = Request(
            "http://169.254.169.254/latest/meta-data/instance-type",
            headers={"X-aws-ec2-metadata-token": token},
        )
        with urlopen(type_request, timeout=timeout_seconds) as response:
            return response.read().decode("ascii").strip()
    except Exception as exc:
        raise TopologyError(
            "gateway EC2 instance type is unavailable from IMDSv2"
        ) from exc


def _configured_processor_count() -> int:
    try:
        cpus = int(os.sysconf("SC_NPROCESSORS_CONF"))
    except (AttributeError, OSError, TypeError, ValueError):
        cpus = 0
    if cpus > 0:
        return cpus
    cpus = sum(
        1
        for line in Path("/proc/cpuinfo").read_text(encoding="utf-8").splitlines()
        if line.partition(":")[0].strip() == "processor"
    )
    return cpus if cpus > 0 else int(os.cpu_count() or 0)


def _observed_capacity() -> tuple[int, int]:
    try:
        cpus = _configured_processor_count()
        memory_kib = next(
            int(line.split()[1])
            for line in Path("/proc/meminfo").read_text().splitlines()
            if line.startswith("MemTotal:")
        )
    except Exception as exc:
        raise TopologyError(
            "gateway parent capacity is unavailable"
        ) from exc
    return cpus, memory_kib // 1024


def validate_production_capacity(
    *, instance_type: str, parent_vcpus: int, parent_memory_mib: int
) -> Dict[str, int]:
    profile = PARENT_PROFILES.get(instance_type)
    if profile is None:
        raise TopologyError("full deployment requires an approved EC2 parent")
    if parent_vcpus < PRODUCTION_PARENT_VCPUS:
        raise TopologyError("full deployment requires at least 16 vCPUs")
    if parent_memory_mib < profile["min_observed_memory_mib"]:
        raise TopologyError("full deployment has insufficient parent memory for " + instance_type)
    coordinator = ROLE_SPECS[COORDINATOR_ROLE]
    return {
        "parent_vcpus": parent_vcpus,
        "parent_memory_mib": parent_memory_mib,
        "enclave_vcpus": coordinator["vcpus"],
        "enclave_memory_mib": coordinator["memory_mib"],
        "host_vcpus": parent_vcpus - coordinator["vcpus"],
        "host_memory_mib": parent_memory_mib - coordinator["memory_mib"],
    }


def validate_topology() -> None:
    spec = ROLE_SPECS.get(COORDINATOR_ROLE)
    if (
        set(ROLE_SPECS) != {COORDINATOR_ROLE}
        or spec is None
        or spec.get("cid") != 16
        or spec.get("service_role") != COORDINATOR_ROLE
        or HOST_RESERVED_VCPUS != 14
        or spec.get("memory_mib") != 8192
        or spec.get("vcpus") != 2
    ):
        raise TopologyError("gateway coordinator topology differs from policy")


def validate_worker_partition() -> None:
    validate_topology()


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", type=Path)
    parser.add_argument("--verify", type=Path)
    parser.add_argument("--check-host", action="store_true", help="verify the full production parent")
    args = parser.parse_args(argv)
    validate_topology()
    if args.verify:
        validate_manifest(json.loads(args.verify.read_text(encoding="utf-8")))
    if args.check_host:
        cpus, memory = _observed_capacity()
        validate_production_capacity(
            instance_type=_imds_instance_type(), parent_vcpus=cpus, parent_memory_mib=memory
        )
    if args.write:
        args.write.parent.mkdir(parents=True, exist_ok=True)
        args.write.write_text(
            json.dumps(manifest_document(), sort_keys=True, indent=2) + "\n",
            encoding="utf-8",
        )
    print("gateway_enclave_topology_hash=%s" % topology_hash())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
