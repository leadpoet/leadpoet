"""Preview the two disjoint queue scopes for the frozen December 4 comparison."""
import argparse
import json
from pathlib import Path

from lab_arena.collection_ranked_spec import SONNET_KIMI_RECOVERY_COHORTS, plan
from scripts.collection_queue_receipts import prepare


def preview(scope, *, path=None, public_actions=False, bounded_actions=False, gate0=False, sol_sonnet=False,
            open27b=False, qwen_sol=False, mini_qwen=False, kimi_flash=False, small_nemotron=False,
            mini_luna=False, submit_checks=False, qwen_submit_checks=False,
            sonnet_kimi_recovery=False, small_nemotron_recovery=False, cohort=None):
    if sonnet_kimi_recovery and cohort in SONNET_KIMI_RECOVERY_COHORTS[2:]:
        raise ValueError("use the single-draw ranked failover receipts")
    if scope not in ("canary", "remainder"):
        raise ValueError("unknown ranked campaign scope")
    if bounded_actions and scope != "canary":
        raise ValueError("bounded-action rerun is limited to the first matched pair")
    _, batch_id, all_slots = plan(
        public_actions=public_actions,
        bounded_actions=bounded_actions,
        gate0=gate0,
        sol_sonnet=sol_sonnet,
        open27b=open27b,
        qwen_sol=qwen_sol,
        mini_qwen=mini_qwen,
        kimi_flash=kimi_flash,
        small_nemotron=small_nemotron,
        mini_luna=mini_luna,
        submit_checks=submit_checks,
        qwen_submit_checks=qwen_submit_checks,
        sonnet_kimi_recovery=sonnet_kimi_recovery,
        small_nemotron_recovery=small_nemotron_recovery,
        cohort=cohort,
    )
    slots = all_slots[:2] if scope == "canary" else all_slots[2:]
    # The original studies covered all control cases. Keep the mandatory
    # opening pairs separate and admit only previously unissued target draws.
    if scope == "remainder":
        if sonnet_kimi_recovery:
            slots = [row for row in slots if row[1] in range(20, 72, 2) or row[1] in range(55, 72, 2)]
        elif small_nemotron_recovery:
            slots = [row for row in slots if row[1] in range(42, 72, 2)]
    prefix = ("ranked-prospecting-mini-submit-checks-v3-" if submit_checks else
              "ranked-prospecting-qwen-submit-checks-v1-" if qwen_submit_checks else
              "ranked-prospecting-gate0-mini-sol-v1-" if gate0 else
              "ranked-prospecting-frontier-sol-sonnet-v1-" if sol_sonnet else
              ("ranked-prospecting-sonnet-kimi-recovery-v1-" if cohort == "ranked_sonnet_kimi_recovery_v1"
               else "ranked-prospecting-sonnet-kimi-recovery-v2-") if sonnet_kimi_recovery else
              "ranked-prospecting-open27b-qwen-deepseek-v1-" if open27b else
              "ranked-prospecting-open27b-qwen-sol-v1-" if qwen_sol else
              "ranked-prospecting-open27b-mini-qwen-v5-" if mini_qwen else
              "ranked-prospecting-open-kimi-flash-v3-" if kimi_flash else
              "ranked-prospecting-open-small-nemotron-v3-" if small_nemotron else
              "ranked-prospecting-open-small-nemotron-v4-" if small_nemotron_recovery else
              "ranked-prospecting-mini-luna-v1-" if mini_luna else
              "ranked-prospecting-bounded-actions-v3-" if bounded_actions else
              "ranked-prospecting-public-actions-v2-" if public_actions else "ranked-prospecting-20261204-")
    receipt, summary = prepare(prefix + scope, slots, path)
    return receipt, {"batch": batch_id, "scope": scope,
                     "selected_slots": summary["slot_count"],
                     "maximum_inference_microusd": summary["max_spend_microusd"],
                     "scope_sha256": summary["scope_sha256"]}


def cli(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    preview_cmd = commands.add_parser("plan")
    preview_cmd.add_argument("--scope", choices=["canary", "remainder"], required=True)
    preview_cmd.add_argument("--receipt", type=Path, help="save the native priority receipt to a new path")
    stage = commands.add_parser("stage")
    stage.add_argument("--batch", required=True)
    stage.add_argument("--directory", type=Path, required=True, help="private worker offers directory")
    report = commands.add_parser("report")
    report.add_argument("--experiment-inputs", type=Path, required=True)
    report.add_argument("--mini-canary", type=Path, help="private bounded Mini receipt for matched replay")
    for command in (preview_cmd, stage, report):
        versions = command.add_mutually_exclusive_group()
        versions.add_argument("--gate0", action="store_true", help="matched Mini + Sol bounded-action Gate 0 roster")
        versions.add_argument("--sol-sonnet", action="store_true", help="matched Sol + Sonnet bounded-action frontier roster")
        versions.add_argument("--sonnet-kimi-recovery", action="store_true", help="recover missing Kimi and Sonnet cases")
        versions.add_argument("--open27b", action="store_true", help="matched Qwen3.8-27B + DeepSeek-v4-Pro bounded-action open-weight roster")
        versions.add_argument("--qwen-sol", action="store_true", help="matched Qwen3.8-27B + Sol bounded-action comparison roster")
        versions.add_argument("--mini-qwen", action="store_true", help="matched Mini + Qwen3.8-27B bounded-action comparison roster")
        versions.add_argument("--kimi-flash", action="store_true", help="matched Kimi-k3.1-Pro + DeepSeek-v4.1-Flash bounded-action comparison roster")
        versions.add_argument("--small-nemotron", action="store_true", help="matched Inkling-2-Small + Nemotron-3.5-Super-VL bounded-action comparison roster")
        versions.add_argument("--small-nemotron-recovery", action="store_true", help="versioned Inkling + Nemotron recovery roster with a 2400-second episode")
        versions.add_argument("--mini-luna", action="store_true", help="matched Inkling-2-Mini + GPT-6 Luna bounded-action comparison roster")
        versions.add_argument("--submit-checks", action="store_true",
                              help="untuned Mini twice per campaign: the original loop and the one behind the submit checks")
        versions.add_argument("--qwen-submit-checks", action="store_true",
                              help="untuned Qwen3.8-27B twice per campaign: the original loop and the one behind the submit checks")
        versions.add_argument("--bounded-actions", action="store_true", help="matched prompt with the explicit 24-action limit")
        versions.add_argument("--public-actions", action="store_true", help="select the provider-default public-action comparison")
    for command in (stage, report):
        command.add_argument("--recovery-cohort", choices=SONNET_KIMI_RECOVERY_COHORTS)
    args = parser.parse_args(argv)
    if getattr(args, "recovery_cohort", None) and not args.sonnet_kimi_recovery:
        parser.error("--recovery-cohort requires --sonnet-kimi-recovery")
    if args.command == "stage":
        from lab_arena import collection_ranked_campaign as native
        from lab_arena.collection_ranked_worker import installed_harness
        from scripts.prepare_collection_experiment import lock_pool_directory, store_private_json
        manifest, batch, slots = plan(
            public_actions=args.public_actions,
            bounded_actions=args.bounded_actions,
            gate0=args.gate0,
            sol_sonnet=args.sol_sonnet,
            open27b=args.open27b,
            qwen_sol=args.qwen_sol,
            mini_qwen=args.mini_qwen,
            kimi_flash=args.kimi_flash,
            small_nemotron=args.small_nemotron,
            sonnet_kimi_recovery=args.sonnet_kimi_recovery,
            cohort=args.recovery_cohort,
            small_nemotron_recovery=args.small_nemotron_recovery,
            mini_luna=args.mini_luna,
            submit_checks=args.submit_checks,
            qwen_submit_checks=args.qwen_submit_checks,
        )
        if args.batch != batch:
            parser.error("supplied batch differs from the frozen ranked campaign")
        harness = installed_harness(args.directory.parent / "experiment-inputs")
        for case in manifest["cases"]:
            native.load_case(
                harness,
                case["market"],
                case["seed"],
                bounded_actions=(args.bounded_actions or args.gate0 or args.sol_sonnet or args.sonnet_kimi_recovery or args.open27b
                                 or args.qwen_sol or args.mini_qwen or args.kimi_flash or args.small_nemotron
                                 or args.small_nemotron_recovery
                                 or args.mini_luna or args.submit_checks or args.qwen_submit_checks),
                strict_schema=(args.gate0 or args.sol_sonnet or args.sonnet_kimi_recovery or args.open27b or args.qwen_sol
                               or args.mini_qwen or args.kimi_flash or args.small_nemotron
                               or args.small_nemotron_recovery or args.mini_luna
                               or args.submit_checks or args.qwen_submit_checks),
            )
        with lock_pool_directory(args.directory):
            store_private_json(args.directory / (batch + ".json"), manifest)
        print(json.dumps({"batch": batch, "staged": True, "slots": len(slots)}))
        return 0
    if args.command == "report":
        from lab_arena.collection_evaluation_costs import evaluation_jobs
        from lab_arena.collection_ranked_spec import batch_id
        from lab_arena.collection_ranked_worker import installed_harness, report_jobs, report_submit_checks
        from scripts.run_locked_collection import evidence_stores
        harness = installed_harness(args.experiment_inputs)
        mini = None
        if args.mini_canary:
            if not args.bounded_actions:
                parser.error("--mini-canary requires --bounded-actions")
            from scripts.ranked_inkling_canary import verify_receipt
            from scripts.collection_review import read_file
            mini = verify_receipt(harness, json.loads(read_file(args.mini_canary)))
        database, objects = evidence_stores()
        batch = batch_id(
            args.public_actions,
            bounded_actions=args.bounded_actions,
            gate0=args.gate0,
            sol_sonnet=args.sol_sonnet,
            open27b=args.open27b,
            qwen_sol=args.qwen_sol,
            mini_qwen=args.mini_qwen,
            kimi_flash=args.kimi_flash,
            small_nemotron=args.small_nemotron,
            sonnet_kimi_recovery=args.sonnet_kimi_recovery,
            cohort=args.recovery_cohort,
            small_nemotron_recovery=args.small_nemotron_recovery,
            mini_luna=args.mini_luna,
            submit_checks=args.submit_checks,
            qwen_submit_checks=args.qwen_submit_checks,
        )
        jobs = evaluation_jobs(database, batch)
        if args.submit_checks or args.qwen_submit_checks:
            print(json.dumps(report_submit_checks(harness, jobs, objects, qwen=args.qwen_submit_checks), sort_keys=True))
            return 0
        print(json.dumps(report_jobs(
            harness,
            jobs,
            objects,
            public_actions=args.public_actions,
            bounded_actions=args.bounded_actions,
            gate0=args.gate0,
            sol_sonnet=args.sol_sonnet,
            open27b=args.open27b,
            qwen_sol=args.qwen_sol,
            mini_qwen=args.mini_qwen,
            kimi_flash=args.kimi_flash,
            small_nemotron=args.small_nemotron,
            sonnet_kimi_recovery=args.sonnet_kimi_recovery,
            cohort=args.recovery_cohort,
            small_nemotron_recovery=args.small_nemotron_recovery,
            mini_luna=args.mini_luna,
            mini_canary=mini,
        ), sort_keys=True))
        return 0
    _, result = preview(
        args.scope,
        path=args.receipt,
        public_actions=args.public_actions,
        bounded_actions=args.bounded_actions,
        gate0=args.gate0,
        sol_sonnet=args.sol_sonnet,
        open27b=args.open27b,
        qwen_sol=args.qwen_sol,
        mini_qwen=args.mini_qwen,
        kimi_flash=args.kimi_flash,
        small_nemotron=args.small_nemotron,
        mini_luna=args.mini_luna,
        submit_checks=args.submit_checks,
        qwen_submit_checks=args.qwen_submit_checks,
        sonnet_kimi_recovery=args.sonnet_kimi_recovery,
        small_nemotron_recovery=args.small_nemotron_recovery,
    )
    print(json.dumps(result, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(cli())
