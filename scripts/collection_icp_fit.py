"""Preview or stage the finite synthetic ICP study, or read its aggregate results."""
import argparse
import json
from pathlib import Path

from lab_arena import collection_icp_fit as measure, ranked_campaign
from lead_order_vault import icp_fit as icp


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
        from scripts.run_locked_collection import evidence_stores
        db, objects = evidence_stores()
        jobs = db.rpc("collection_batch_jobs_v1", {"p_batch": spec.batch_id})
        result = measure.report(jobs, objects, frontier=is_frontier_schema, roster=roster)
    else:
        result = {"batch": spec.batch_id, "pairs": len(raw["cases"]) // 2, "slots": len(spec.slots),
                  "per_job_cap_microusd": cap, "miner_cap_microusd": len(spec.slots) * cap,
                  "routes": raw["routes"], "staged": False}
        if args.command == "plan":
            from hashlib import sha256
            from scripts.prepare_prospecting_campaign import _write_new
            canary_slots = 2 if is_frontier_schema else 4
            count = canary_slots if args.canary else len(spec.slots)
            prefix = (measure.frontier_roster_config(roster)[0] + "-") if is_frontier_schema else "paired-icp-actions-v1-"
            slots = spec.slots[:2] if (is_frontier_schema and args.canary) else (
                spec.slots[2:] if (is_frontier_schema and not args.canary) else spec.slots[:count]
            )
            receipt = {"scope": prefix + ("canary" if args.canary else ("remainder" if is_frontier_schema else "full")),
                       "slot_fields": ["batch_id", "slot", "scenario_id", "model", "repeat", "original_cap_microusd"],
                       "slots": [[spec.batch_id, (i if (not is_frontier_schema or args.canary) else i + 2),
                                  c["scenario_id"], a["model"], n, cap]
                                 for i, (c, a, n) in enumerate(slots)]}
            payload = (json.dumps(receipt, indent=2, sort_keys=True) + "\n").encode()
            if args.receipt:
                _write_new(args.receipt, receipt)
                if args.receipt.read_bytes() != payload:
                    raise ValueError("written receipt bytes differ from the reviewed identity")
            result.update(selected_slots=len(slots), selected_cap_microusd=len(slots) * cap,
                          scope_sha256=sha256(payload).hexdigest())
        if args.command == "stage":
            from scripts.prepare_collection_experiment import lock_pool_directory, store_private_json
            if args.batch != spec.batch_id:
                parser.error("the supplied batch differs from this frozen plan")
            with lock_pool_directory(args.directory):
                store_private_json(args.directory / (spec.batch_id + ".json"), raw)
            result["staged"] = True
    print(json.dumps(result, sort_keys=True))
    return 0
