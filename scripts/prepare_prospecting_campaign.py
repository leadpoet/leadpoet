#!/usr/bin/env python3
"""Plan or materialize a sharded, repeatable prospecting campaign.

``plan`` is offline and reports the exact native V3 program matrix.  The
``materialize`` command delegates to the existing ``collection_program_schedule``
publisher, which owns signed terms, private inputs, duplicate checks, slot
ownership, and scheduler-compatible ``pool-*.json`` offers.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from hashlib import sha256
from pathlib import Path
from typing import Any, Sequence

from lab_arena import collection_programs as programs


SCHEMA = "leadpoet.prospecting-campaign-plan.v1"
DEFAULT_FAMILIES = ("P7", "P8", "P9", "P10")
MIN_NEW_ORDINAL = 400


class CampaignError(ValueError):
    """Raised when a campaign cannot be mapped to a registered V3 program."""


def _canonical(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True)


def _digest(value: Any) -> str:
    return "sha256:" + sha256(_canonical(value).encode("utf-8")).hexdigest()


def _validate_range(start: int, count: int, shard_index: int, shard_count: int) -> None:
    if type(start) is not int or start < MIN_NEW_ORDINAL:
        raise CampaignError(
            f"ordinal-start must be an integer >= {MIN_NEW_ORDINAL}; "
            "ordinals 200..399 are reserved development"
        )
    if type(count) is not int or count < 1:
        raise CampaignError("ordinal-count must be a positive integer")
    if type(shard_count) is not int or shard_count < 1:
        raise CampaignError("shard-count must be a positive integer")
    if shard_count > count:
        raise CampaignError("shard-count cannot exceed the ordinal count")
    if type(shard_index) is not int or not 0 <= shard_index < shard_count:
        raise CampaignError("shard-index must be within shard-count")
    if start + count > programs.BAND:
        raise CampaignError("ordinal range exceeds the registered training band")
    if any(not programs.is_eligible_training_ordinal(n) for n in range(start, start + count)):
        raise CampaignError("ordinal range overlaps reserved development ordinals")


def _shard(start: int, count: int, shard_index: int, shard_count: int) -> tuple[int, int]:
    _validate_range(start, count, shard_index, shard_count)
    first = (count * shard_index) // shard_count
    last = (count * (shard_index + 1)) // shard_count
    if first == last:
        raise CampaignError("shard-count cannot exceed the ordinal count")
    return start + first, last - first


def _matrix_for_family(family: str, ordinal_count: int) -> dict[str, Any]:
    entry = programs.sandbox(family)
    # pilot-wedge intentionally excludes the base student/teacher presentation
    # for non-chain sandboxes; brief/review are the registered comparison pair.
    variants = ("base", "brief", "review") if entry.get("grader") == "chain" else ("brief", "review")
    student_slots = ordinal_count * len(variants) * 8
    teacher_slots = ordinal_count * len(variants) * len(programs.TEACHERS) * 8
    return {
        "family": family,
        "grader": entry["grader"],
        "variants": list(variants),
        "ordinals": ordinal_count,
        "student": {
            "collection": "C3",
            "model": programs.INKLING_STUDENT,
            "repeats": 8,
            "slots": student_slots,
        },
        "teachers": {
            "collections": ["C1", "C2"] if entry.get("grader") == "chain" else ["C2"],
            "models": list(programs.TEACHERS),
            "repeats": 8,
            "slots": teacher_slots,
        },
        "followup_policy": "conditional C4 only after a verified native failure",
        "slots": student_slots + teacher_slots,
    }


def _validate_families(families: Sequence[str]) -> tuple[str, ...]:
    normalized = tuple(dict.fromkeys(families))
    if not normalized:
        raise CampaignError("at least one family is required")
    if any(family not in DEFAULT_FAMILIES for family in normalized):
        raise CampaignError("families must be one of P7, P8, P9, or P10")
    return normalized


def plan_campaign(
    *,
    families: Sequence[str] = DEFAULT_FAMILIES,
    ordinal_start: int = MIN_NEW_ORDINAL,
    ordinal_count: int = 200,
    shard_index: int = 0,
    shard_count: int = 1,
    campaign_id: str = "prospecting-wedge-v1",
) -> dict[str, Any]:
    """Return a native-program matrix; no queue or provider is touched."""

    families = _validate_families(families)
    _validate_range(ordinal_start, ordinal_count, shard_index, shard_count)
    shard_start, shard_size = _shard(ordinal_start, ordinal_count, shard_index, shard_count)
    matrix = [_matrix_for_family(family, shard_size) for family in families]
    body = {
        "schema": SCHEMA,
        "campaign_id": campaign_id,
        "collection": "pilot-wedge",
        "families": list(families),
        "ordinal_range": {
            "requested_start": ordinal_start,
            "requested_count": ordinal_count,
            "shard_index": shard_index,
            "shard_count": shard_count,
            "materialized_start": shard_start,
            "materialized_count": shard_size,
        },
        "matrix": matrix,
        "totals": {
            "families": len(families),
            "variant_scenarios": sum(item["ordinals"] * len(item["variants"]) for item in matrix),
            "slots": sum(item["slots"] for item in matrix),
            "student_slots": sum(item["student"]["slots"] for item in matrix),
            "teacher_slots": sum(item["teachers"]["slots"] for item in matrix),
        },
        "deduplication": {
            "native_slot_key": "registry_sha256,scenario_id,decision_sha256,model,role,reasoning_effort,repeat",
            "existing_offer_policy": "collection_program_schedule.publish refuses equivalent funded slots and pilot-wedge skips slots already owned by the same route",
            "repeat_range": "1..8 per model/presentation",
            "source_policy": "C4 follows only verified native failures; no raw/live case is mapped into a synthetic continuation",
        },
        "execution": {
            "native_entrypoint": "python -m scripts.prepare_collection_experiment prepare-v3 pilot-wedge",
            "recommended_caps": True,
            "followups": True,
            "no_new_allocator": True,
            "no_worker_parallelism_change": True,
        },
    }
    body["plan_sha256"] = _digest(body)
    return body


def _write_new(path: str | Path, value: Any) -> None:
    target = Path(path)
    if target.exists():
        raise CampaignError(f"refusing to overwrite existing output: {target}")
    target.parent.mkdir(parents=True, exist_ok=True)
    payload = (json.dumps(value, indent=2, sort_keys=True) + "\n").encode("utf-8")
    try:
        descriptor = os.open(target, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    except FileExistsError as exc:
        raise CampaignError(f"refusing to overwrite existing output: {target}") from exc
    try:
        with os.fdopen(descriptor, "wb") as stream:
            stream.write(payload)
    except Exception:
        try:
            target.unlink()
        except OSError:
            pass
        raise


def _common_parser(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--family", action="append", required=True)
    parser.add_argument("--ordinal-start", type=int, default=MIN_NEW_ORDINAL)
    parser.add_argument("--ordinal-count", type=int, default=200)
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--shard-count", type=int, default=1)


def _materialize_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        allow_abbrev=False,
        description="Materialize one native pilot-wedge shard with fixed dimensions",
    )
    _common_parser(parser)
    parser.add_argument("--prompt", type=Path, required=True)
    parser.add_argument("--directory", type=Path, required=True)
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--champion-repo", type=Path, required=True)
    parser.add_argument("--poet-repo", type=Path, required=True)
    parser.add_argument("--environment-file", type=Path)
    parser.add_argument(
        "--recommended-caps",
        action="store_true",
        help="Explicitly confirm the native recommended caps (the default)",
    )
    return parser


def _plan_cli(args: argparse.Namespace) -> int:
    plan = plan_campaign(
        families=args.family,
        ordinal_start=args.ordinal_start,
        ordinal_count=args.ordinal_count,
        shard_index=args.shard_index,
        shard_count=args.shard_count,
        campaign_id=args.campaign_id,
    )
    if args.output:
        _write_new(args.output, plan)
    print(json.dumps({"plan_sha256": plan["plan_sha256"], **plan["totals"]}, sort_keys=True))
    return 0


def _native_argv(argv: Sequence[str]) -> list[str]:
    """Translate wrapper controls into one native pilot-wedge invocation."""

    args = _materialize_parser().parse_args(argv)
    families = _validate_families(args.family)
    if len(families) != len(args.family):
        raise CampaignError("duplicate family")
    shard_start, shard_size = _shard(
        args.ordinal_start, args.ordinal_count, args.shard_index, args.shard_count
    )
    native_argv = [
        "--prompt", str(args.prompt),
        "--directory", str(args.directory),
        "--inputs", str(args.inputs),
        "--champion-repo", str(args.champion_repo),
        "--poet-repo", str(args.poet_repo),
        "--recommended-caps",
        "pilot-wedge",
        "--ordinal-start", str(shard_start),
        "--ordinal-count", str(shard_size),
    ]
    if args.environment_file:
        native_argv.extend(["--environment-file", str(args.environment_file)])
    for family in families:
        native_argv.extend(["--family", family])
    return native_argv


def _materialize_cli(argv: Sequence[str]) -> int:
    from scripts.collection_program_schedule import cli as native_cli

    return native_cli(_native_argv(argv))


def main(argv: Sequence[str] | None = None) -> int:
    raw = list(sys.argv[1:] if argv is None else argv)
    if raw and raw[0] == "materialize":
        try:
            return _materialize_cli(raw[1:])
        except CampaignError as exc:
            print(f"prepare_prospecting_campaign: {exc}", file=sys.stderr)
            return 2
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    sub = parser.add_subparsers(dest="command", required=True)
    plan = sub.add_parser("plan", help="offline matrix and slot plan")
    _common_parser(plan)
    plan.add_argument("--campaign-id", default="prospecting-wedge-v1")
    plan.add_argument("--output", type=Path)
    sub.add_parser(
        "materialize",
        help="delegate to the signed native pilot-wedge compiler and scheduler",
    )
    args = parser.parse_args(raw)
    try:
        if args.command == "plan":
            return _plan_cli(args)
        raise CampaignError("unknown campaign command")
    except CampaignError as exc:
        print(f"prepare_prospecting_campaign: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
