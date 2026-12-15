#!/usr/bin/env python3
"""Plan or materialize a sharded, repeatable prospecting campaign.

``plan`` is offline and reports the exact native V3 program matrix.  The
``publish`` (also called ``materialize``) takes the saved plan and its preview digest
and delegates to the existing ``collection_program_schedule``
publisher, which owns signed terms, private inputs, duplicate checks, slot
ownership, and scheduler-compatible ``pool-*.json`` offers.

Ordinals select surface draws, not new tasks: each registered family has a fixed
pattern bank and ``case_pattern = ordinal % patterns``. Ordinals 400+ redraw the
same patterns used by training (0..199), reserved development (200..399) and the
held-out panels. Publishing requires an explicit Kimi decision because
the registered pilot-wedge teacher set includes Kimi.
"""

from __future__ import annotations

import argparse
from collections import Counter
import json
import os
import sys
from hashlib import sha256
from pathlib import Path
from typing import Any, Sequence

from lab_arena import collection_programs as programs
from lab_arena.collection_pool import POOL_TERMS_BY_RATE, pool_target_microusd
from scripts.collection_program_caps import RECOMMENDED_CAPS_MICROUSD


SCHEMA = "leadpoet.prospecting-campaign-plan.v1"
DEFAULT_FAMILIES = ("P7", "P8", "P9", "P10")
# First ordinal not already used by an earlier wave or reserved for development.
# It is not a new pattern: ordinals map onto the same registered pattern bank.
MIN_CAMPAIGN_ORDINAL = 400
KIMI = next(model for model in programs.TEACHERS if model.startswith("moonshotai/"))
PATTERN_NOTE = (
    "Ordinals are fresh surface draws of each family's registered patterns "
    "(case_pattern = ordinal % patterns). Training ordinals 0-199, reserved "
    "development ordinals 200-399 and the held-out panels use the same patterns, "
    "so this campaign adds no new patterns."
)


class CampaignError(ValueError):
    """Raised when a campaign cannot be mapped to a registered V3 program."""


def _canonical(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True)


def _digest(value: Any) -> str:
    return "sha256:" + sha256(_canonical(value).encode("utf-8")).hexdigest()


def _validate_range(start: int, count: int, shard_index: int, shard_count: int) -> None:
    if type(start) is not int or start < MIN_CAMPAIGN_ORDINAL:
        raise CampaignError(
            f"ordinal-start must be an integer >= {MIN_CAMPAIGN_ORDINAL}; "
            "ordinals 0..199 belong to the first wave and 200..399 are reserved development "
            "(all ordinals share the same registered patterns)"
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
    # The integer and band checks above leave only the reserved interval.
    # Check the full request, even when the selected shard lies outside it.
    reserved = programs.A15_RESERVED_ORDINALS
    if start < reserved.stop and reserved.start < start + count:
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
    patterns = entry["patterns"]
    return {
        "family": family,
        "grader": entry["grader"],
        "variants": list(variants),
        "ordinals": ordinal_count,
        "case_patterns": {
            "registered": patterns,
            # Consecutive ordinals visit each residue once before repeating.
            "covered": min(ordinal_count, patterns),
            "new": 0,
        },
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


def _spend_ceiling(matrix: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Upper bound from the native per-run caps; actual settled charges are usually lower."""

    caps = RECOMMENDED_CAPS_MICROUSD
    draws: Counter[str] = Counter()
    for row in matrix:
        draws[row["student"]["model"]] += row["student"]["slots"]
        teachers = row["teachers"]["models"]
        for model in teachers:
            draws[model] += row["teachers"]["slots"] // len(teachers)
    by_model = {
        model: {"draws": count, "ceiling_microusd": count * caps[model]}
        for model, count in sorted(draws.items())
    }
    total = sum(item["ceiling_microusd"] for item in by_model.values())
    teacher_total = sum(by_model[model]["ceiling_microusd"] for model in programs.TEACHERS if model in by_model)
    kimi = by_model.get(KIMI, {"draws": 0, "ceiling_microusd": 0})
    return {
        "basis": "planned draws x collection_program_schedule.RECOMMENDED_CAPS_MICROUSD per run",
        "miner_spend_ceiling_microusd": total,
        "by_model": by_model,
        "kimi": {
            "model": KIMI,
            **kimi,
            "share_of_teacher_ceiling_bps": kimi["ceiling_microusd"] * 10_000 // teacher_total if teacher_total else 0,
            "licensing": "open owner decision; materialize requires --kimi include or --kimi exclude",
        },
        "reward_target_ceiling_microusd_by_rate_bps": {
            str(rate): pool_target_microusd({"reward_rate_bps": rate}, total)
            for rate in sorted(POOL_TERMS_BY_RATE)
        },
        "excludes": "conditional C4 rescue follow-ups and their reward targets come on top",
    }


def plan_campaign(
    *,
    families: Sequence[str] = DEFAULT_FAMILIES,
    ordinal_start: int = MIN_CAMPAIGN_ORDINAL,
    ordinal_count: int,
    shard_index: int = 0,
    shard_count: int = 1,
    campaign_id: str = "prospecting-wedge-v1",
) -> dict[str, Any]:
    """Return a native-program matrix; no queue or provider is touched."""

    families = _validate_families(families)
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
            "pattern_note": PATTERN_NOTE,
        },
        "matrix": matrix,
        "totals": {
            "families": len(families),
            "variant_scenarios": sum(item["ordinals"] * len(item["variants"]) for item in matrix),
            "slots": sum(item["slots"] for item in matrix),
            "student_slots": sum(item["student"]["slots"] for item in matrix),
            "teacher_slots": sum(item["teachers"]["slots"] for item in matrix),
        },
        "spend_ceiling": _spend_ceiling(matrix),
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


def _reviewed_plan(path: Path, expected_digest: str) -> dict[str, Any]:
    try:
        saved = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise CampaignError(f"cannot read saved plan: {path}") from exc
    if not isinstance(saved, dict) or saved.get("schema") != SCHEMA:
        raise CampaignError("unknown prospecting plan schema")
    if saved.pop("plan_sha256", None) != expected_digest or _digest(saved) != expected_digest:
        raise CampaignError("saved plan differs from the reviewed digest")

    # Regenerate before handing any dimensions to the native publisher. This also
    # catches changes to registered model sets, recommended caps and pool rates.
    try:
        window = saved["ordinal_range"]
        current = plan_campaign(
            families=saved["families"], campaign_id=saved["campaign_id"],
            ordinal_start=window["requested_start"], ordinal_count=window["requested_count"],
            shard_index=window["shard_index"], shard_count=window["shard_count"],
        )
    except (KeyError, TypeError) as exc:
        raise CampaignError("invalid dimensions in the saved plan") from exc
    if current["plan_sha256"] != expected_digest:
        raise CampaignError("current campaign differs from the reviewed plan; preview it again")
    return current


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
    print(json.dumps({
        "plan_sha256": plan["plan_sha256"],
        **plan["totals"],
        "selected_families": plan["families"],
        "ordinal_range": plan["ordinal_range"],
        "spend_ceiling": plan["spend_ceiling"],
        "pattern_note": PATTERN_NOTE,
    }, sort_keys=True))
    return 0


def _publish_cli(args: argparse.Namespace) -> int:
    from scripts import collection_program_schedule as schedule

    if args.kimi == "exclude":
        raise CampaignError(
            f"the registered pilot-wedge program pins all six teachers, including {KIMI}; "
            "it cannot drop Kimi without a new registered program, so nothing was published"
        )
    plan = _reviewed_plan(args.plan, args.plan_sha256)
    window = plan["ordinal_range"]
    native_argv = [
        "--prompt", str(args.prompt),
        "--directory", str(args.directory),
        "--inputs", str(args.inputs),
        "--champion-repo", str(args.champion_repo),
        "--poet-repo", str(args.poet_repo),
        "--recommended-caps",
        "pilot-wedge",
        "--ordinal-start", str(window["materialized_start"]),
        "--ordinal-count", str(window["materialized_count"]),
    ]
    if args.environment_file:
        native_argv.extend(["--environment-file", str(args.environment_file)])
    for family in plan["families"]:
        native_argv.extend(["--family", family])
    return schedule.cli(native_argv)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    sub = parser.add_subparsers(dest="command", required=True)
    plan = sub.add_parser("plan", help="preview a campaign and optionally save its plan", allow_abbrev=False)
    plan.add_argument("--family", action="append", required=True)
    plan.add_argument("--ordinal-start", type=int, default=MIN_CAMPAIGN_ORDINAL)
    plan.add_argument("--ordinal-count", type=int, required=True)
    plan.add_argument("--shard-index", type=int, default=0)
    plan.add_argument("--shard-count", type=int, default=1)
    plan.add_argument("--campaign-id", default="prospecting-wedge-v1")
    plan.add_argument("--output", type=Path)
    publish = sub.add_parser("publish", aliases=["materialize"], allow_abbrev=False,
                             help="stage the saved plan using the digest printed by its preview")
    publish.add_argument("--plan", type=Path, required=True)
    publish.add_argument("--plan-sha256", required=True)
    for field in ("prompt", "directory", "inputs", "champion-repo", "poet-repo"):
        publish.add_argument("--" + field, type=Path, required=True)
    publish.add_argument("--environment-file", type=Path)
    publish.add_argument("--recommended-caps", action="store_true",
                         help="Explicitly confirm the recommended caps already bound to the plan")
    publish.add_argument("--kimi", choices=("include", "exclude"), required=True,
                         help="Required decision: the registered teacher set includes " + KIMI)
    args = parser.parse_args(argv)
    try:
        return _plan_cli(args) if args.command == "plan" else _publish_cli(args)
    except CampaignError as exc:
        print(f"prepare_prospecting_campaign: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
