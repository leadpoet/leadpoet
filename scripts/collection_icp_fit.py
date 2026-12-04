"""Preview or stage the finite synthetic ICP study, or read its aggregate results."""
import argparse
import json
from pathlib import Path

from lab_arena import collection_icp_fit as measure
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
    commands.add_parser("report")
    args = parser.parse_args(argv)
    raw = icp.manifest()
    spec = measure.load(raw)
    if args.command == "report":
        from scripts.run_locked_collection import evidence_stores
        db, objects = evidence_stores()
        jobs = db.rpc("collection_batch_jobs_v1", {"p_batch": spec.batch_id})
        result = measure.report(jobs, objects)
    else:
        result = {"batch": spec.batch_id, "pairs": len(raw["cases"]) // 2, "slots": len(spec.slots),
                  "per_job_cap_microusd": icp.CAP, "miner_cap_microusd": len(spec.slots) * icp.CAP,
                  "routes": raw["routes"], "staged": False}
        if args.command == "plan":
            from hashlib import sha256
            from scripts.prepare_prospecting_campaign import _write_new
            count = 4 if args.canary else len(spec.slots)
            receipt = {"scope": "paired-icp-actions-v1-" + ("canary" if args.canary else "full"),
                       "slot_fields": ["batch_id", "slot", "scenario_id", "model", "repeat", "original_cap_microusd"],
                       "slots": [[spec.batch_id, i, c["scenario_id"], a["model"], n, icp.CAP]
                                 for i, (c, a, n) in enumerate(spec.slots[:count])]}
            payload = (json.dumps(receipt, indent=2, sort_keys=True) + "\n").encode()
            if args.receipt:
                _write_new(args.receipt, receipt)
                if args.receipt.read_bytes() != payload:
                    raise ValueError("written receipt bytes differ from the reviewed identity")
            result.update(selected_slots=count, selected_cap_microusd=count * icp.CAP,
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
