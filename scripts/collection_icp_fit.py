"""Preview or stage the finite synthetic ICP study, or read its aggregate results."""
import argparse
import json
from pathlib import Path

from lab_arena import collection_icp_fit as measure, ranked_campaign
from lead_order_vault import icp_fit as icp
from scripts.collection_queue_receipts import experiment_summary


def cli(argv):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    plan = commands.add_parser("plan")
    plan.add_argument("--receipt", type=Path, help="write the exact private receipt for operator review")
    plan.add_argument("--canary", action="store_true", help="select only the first matched pair on both routes")
    stage = commands.add_parser("stage")
    stage.add_argument("--batch", required=True)
    stage.add_argument("--directory", type=Path, required=True)
    report_cmd = commands.add_parser("report")
    for sub in (plan, stage, report_cmd):
        rosters = sub.add_mutually_exclusive_group()
        rosters.add_argument("--frontier", action="store_true", help="select the Sol + Sonnet ZDR frontier ICP roster")
        rosters.add_argument("--open-qwen-kimi", action="store_true", help="select the Qwen3.8-27B + Kimi-k3.1-Pro ICP roster")
        rosters.add_argument("--small-flash", action="store_true", help="select the Inkling-2-Small + DeepSeek-v4.1-Flash ICP roster")
        rosters.add_argument("--mini-luna", action="store_true", help="select the Inkling-2-Mini + GPT-6 Luna ICP roster")
    args = parser.parse_args(argv)
    roster = (
        "frontier"
        if args.frontier
        else (
            "open_qwen_kimi"
            if args.open_qwen_kimi
            else ("small_flash" if args.small_flash else ("mini_luna" if args.mini_luna else None))
        )
    )
    is_frontier_schema = roster is not None
    raw = measure.frontier_manifest(roster) if is_frontier_schema else icp.manifest()
    cap = measure.frontier_roster_config(roster)[3] if is_frontier_schema else icp.CAP
    spec = measure.load_frontier(raw) if is_frontier_schema else measure.load(raw)
    if args.command == "report":
        from lab_arena.collection_evaluation_costs import evaluation_jobs
        from scripts.run_locked_collection import evidence_stores
        db, objects = evidence_stores()
        jobs = evaluation_jobs(db, spec.batch_id)
        result = measure.report(jobs, objects, frontier=is_frontier_schema, roster=roster)
    else:
        result = {"batch": spec.batch_id, "pairs": len(raw["cases"]) // 2, "slots": len(spec.slots),
                  "per_job_cap_microusd": cap, "miner_cap_microusd": len(spec.slots) * cap,
                  "routes": raw["routes"], "staged": False}
        if args.command == "plan":
            if is_frontier_schema:
                prefix = measure.frontier_roster_config(roster)[0]
                selection = slice(2) if args.canary else slice(2, None)
                suffix = "canary" if args.canary else "remainder"
            else:
                prefix = "paired-icp-actions-v1"
                selection = slice(4) if args.canary else slice(None)
                suffix = "canary" if args.canary else "full"
            result.update(experiment_summary(spec, f"{prefix}-{suffix}", selection, cap, args.receipt))
        if args.command == "stage":
            from scripts.prepare_collection_experiment import lock_pool_directory, store_private_json
            if args.batch != spec.batch_id:
                parser.error("the supplied batch differs from this frozen plan")
            with lock_pool_directory(args.directory):
                store_private_json(args.directory / (spec.batch_id + ".json"), raw)
            result["staged"] = True
    print(json.dumps(result, sort_keys=True))
    return 0
