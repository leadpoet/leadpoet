"""Plan, stage, or report the 80-case SN71 GTM workflow evaluation rosters."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

from lab_arena import collection_gtm_workflows as measure, ranked_campaign


def cli(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    plan = commands.add_parser("plan")
    plan.add_argument("--canary", action="store_true", help="select only the first matched pair (slots 0 and 1)")
    plan.add_argument("--receipt", type=Path)
    stage = commands.add_parser("stage")
    stage.add_argument("--batch", required=True)
    stage.add_argument("--directory", type=Path, required=True)
    report_cmd = commands.add_parser("report")
    report_cmd.add_argument("--blind-drafts", action="store_true", help="include anonymized code-passing draft pairs")
    for sub in (plan, stage, report_cmd):
        rosters = sub.add_mutually_exclusive_group()
        rosters.add_argument(
            "--sonnet",
            action="store_true",
            help="select the Mini + Sonnet frontier roster (default is Gate 0 Mini + Sol)",
        )
        rosters.add_argument(
            "--sol-sonnet",
            action="store_true",
            help="select the Sol + Sonnet direct frontier comparison roster",
        )
        rosters.add_argument(
            "--opus-sol",
            action="store_true",
            help="select the Sol + Opus 5.5 direct frontier ceiling comparison roster",
        )
        rosters.add_argument(
            "--open27b",
            action="store_true",
            help="select the Qwen3.8-27B + DeepSeek-v4-Pro open-weight teacher comparison roster",
        )
        rosters.add_argument(
            "--kimi-mistral",
            action="store_true",
            help="select the Kimi-k3.1-Pro + Mistral-Large-4.0 open-weight teacher comparison roster",
        )
        rosters.add_argument(
            "--nemotron-flash",
            action="store_true",
            help="select the Nemotron-3.5-Super-VL + DeepSeek-v4.1-Flash standing generator roster",
        )
        rosters.add_argument(
            "--small-mini",
            action="store_true",
            help="select the Inkling-2-Small + Inkling-2-Mini correction-teacher comparison roster",
        )
        rosters.add_argument(
            "--mini-luna",
            action="store_true",
            help="select the Inkling-2-Mini + GPT-6 Luna cost comparison roster",
        )
        rosters.add_argument(
            "--mini-off-luna",
            action="store_true",
            help="select the reasoning-off Inkling-2-Mini + GPT-6 Luna cost comparison roster",
        )
    args = parser.parse_args(argv)
    roster = (
        "sonnet"
        if args.sonnet
        else (
            "sol_sonnet"
            if args.sol_sonnet
            else (
                "opus_sol"
                if args.opus_sol
                else (
                    "open27b"
                    if args.open27b
                    else (
                        "kimi_mistral"
                        if args.kimi_mistral
                        else (
                            "nemotron_flash"
                            if args.nemotron_flash
                            else (
                                "small_mini"
                                if args.small_mini
                                else (
                                    "mini_luna"
                                    if args.mini_luna
                                    else ("mini_off_luna" if args.mini_off_luna else "gate0")
                                )
                            )
                        )
                    )
                )
            )
        )
    )
    raw = measure.manifest(roster)
    cap = ranked_campaign.GTM_WORKFLOW_CAP_MICROUSD
    spec = measure.load(raw)
    if args.command == "report":
        from scripts.run_locked_collection import evidence_stores

        db, objects = evidence_stores()
        jobs = db.rpc("collection_batch_jobs_v1", {"p_batch": spec.batch_id})
        result = measure.report(jobs, objects, roster=roster, include_blind_drafts=args.blind_drafts)
    else:
        result = {
            "batch": spec.batch_id,
            "roster": roster,
            "pairs": len(raw["cases"]) // 2,
            "slots": len(spec.slots),
            "per_job_cap_microusd": cap,
            "miner_cap_microusd": len(spec.slots) * cap,
            "routes": raw["routes"],
            "staged": False,
        }
        if args.command == "plan":
            from scripts.prepare_prospecting_campaign import _write_new

            prefix = f"{raw['id']}-"
            selected = spec.slots[:2] if args.canary else spec.slots[2:]
            offset = 0 if args.canary else 2
            receipt = {
                "scope": prefix + ("canary" if args.canary else "remainder"),
                "slot_fields": [
                    "batch_id",
                    "slot",
                    "scenario_id",
                    "model",
                    "repeat",
                    "original_cap_microusd",
                ],
                "slots": [
                    [spec.batch_id, offset + i, c["scenario_id"], a["model"], n, cap]
                    for i, (c, a, n) in enumerate(selected)
                ],
            }
            payload = (json.dumps(receipt, indent=2, sort_keys=True) + "\n").encode("utf-8")
            if args.receipt:
                _write_new(args.receipt, receipt)
                if args.receipt.read_bytes() != payload:
                    raise ValueError("written receipt bytes differ from the reviewed identity")
            result.update(
                selected_slots=len(selected),
                selected_cap_microusd=len(selected) * cap,
                scope_sha256=sha256(payload).hexdigest(),
            )
        if args.command == "stage":
            from scripts.prepare_collection_experiment import lock_pool_directory, store_private_json

            if args.batch != spec.batch_id:
                parser.error("supplied batch differs from the frozen GTM workflow measurement")
            with lock_pool_directory(args.directory):
                store_private_json(args.directory / (spec.batch_id + ".json"), raw)
            result["staged"] = True
    print(json.dumps(result, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(cli())
