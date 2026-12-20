"""Plan, stage and report the P-panel rosters. Evaluation only.

The component gap read is Sonnet against untuned Mini (`price_check`, `remainder`). The open-teacher
ceiling read is the six open teachers in three pairs on the same units (`<pair>_price_check`,
`<pair>_remainder`). `rerun` runs the gap read's arms on heldout-P8 and V3-BRIEF-REVIEW-DEV under
action protocol v2; staging it checks the v2 engine's openings on the installed tree. The
reasoning-off open-teacher read (`<pair>_p9p10_off`) runs on contact-P9 and contact-P10 only; its
canary is one unit of each panel (four slots), and its report adds a per-row
`reasoning_off_verified` check and a per-model line for rows whose route kept reasoning. The
frontier arm (`opus_<panel>`) runs Opus 5.5 alone on one panel per stage. Both reads register
in batches after their canaries: `plan --scope slots:<first>-<end>` prints one batch's receipt.
"""
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile

from lab_arena import p_panel_cases as cases
from lab_arena.collection_p_panel_spec import (
    ALL_STAGES, batch_id, canary_size, plan, stage_arms, stage_protocol, stage_roster, stage_units,
)
from scripts.collection_queue_receipts import prepare

OPENINGS_PER_ENGINE_RUN = 40


def preview(stage, scope=None, *, path=None):
    """Slots of one stage; `canary` is its first matched pair (two pairs on a reasoning-off stage)
    and `remainder` the rest."""
    roster = stage_roster(stage)
    return _preview(roster, stage_arms(stage)[0], stage, canary_size(stage), scope, path)


def _preview(roster, experiment, stage, canary, scope, path):
    selected = roster.slots
    if isinstance(scope, str) and scope.startswith("slots:"):
        # A batch receipt: whole units after the canary, `slots:<first>-<end>` with `end` exclusive.
        first, _, end = scope[6:].partition("-")
        if not (first.isdigit() and end.isdigit()):
            raise ValueError("unknown P-panel scope")
        first, end = int(first), int(end)
        width = len(roster.models)
        if not canary <= first < end <= len(selected) or first % width or end % width:
            raise ValueError("P-panel batch must be whole units after the canary")
        selected = selected[first:end]
    elif scope not in (None, "canary", "remainder"):
        raise ValueError("unknown P-panel scope")
    elif scope == "canary":
        selected = selected[:canary]
    elif scope == "remainder":
        selected = selected[canary:]
    # A caller may edit the receipt. Copy just the selected rows.
    label = f"{experiment}-{stage}" + (f"-{scope}" if scope else "")
    receipt, summary = prepare(label, [list(slot) for slot in selected], path)
    return receipt, {"batch": roster.batch_id, "stage": stage, "scope": scope or "all",
                     "selected_slots": summary["slot_count"],
                     "maximum_inference_microusd": summary["max_spend_microusd"],
                     "scope_sha256": summary["scope_sha256"]}


def export_tree(checkout, target, *, commit=None, protocol="v1"):
    """Write exactly the protocol's pinned files as they are at `commit` (by default its own) in a Poet checkout, then verify them."""
    from lab_arena.collection_p_panel_worker import verify_tree
    commit = commit or cases.harness_commit(protocol)
    paths = sorted(cases.manifest(protocol)["files"])
    request = "".join(f"{commit}:{path}\n" for path in paths).encode()
    done = subprocess.run(["git", "-C", str(checkout), "cat-file", "--batch"], input=request,
                          capture_output=True, timeout=300, check=False)
    if done.returncode != 0:
        raise ValueError("cannot read the pinned commit from the Poet checkout")
    out, at = done.stdout, 0
    for path in paths:
        end = out.find(b"\n", at)
        header = out[at:end].split(b" ") if end >= 0 else []
        if len(header) != 3 or header[1] != b"blob" or not header[2].isdigit():
            raise ValueError("Poet checkout lacks a pinned file: " + path)
        size = int(header[2])
        body = out[end + 1:end + 1 + size]
        if len(body) != size or out[end + 1 + size:end + 2 + size] != b"\n":
            raise ValueError("Poet checkout returned a truncated file: " + path)
        at = end + 2 + size
        destination = Path(target, path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(body)
    return verify_tree(target, protocol)


def check_openings(root, units, protocol="v1"):
    """Run the protocol's pinned engine on every unit's opening; each must match its registered hashes."""
    keys = ("unit", "task_sha256", "initial_messages_sha256", "action_schema_sha256")
    for start in range(0, len(units), OPENINGS_PER_ENGINE_RUN):
        chunk = units[start:start + OPENINGS_PER_ENGINE_RUN]
        openings = cases.engine(root, {"op": "openings", "units": chunk}, protocol)["openings"]
        if (len(openings) != len(chunk)
                or any(opening.get("state") != "open"
                       or any(opening.get(key) != cases.case(unit, protocol)[key] for key in keys)
                       for unit, opening in zip(chunk, openings))):
            raise ValueError("staged P-panel tree does not rebuild the registered openings")


def install(inputs, checkout, units, protocol="v1"):
    """Install the pinned tree once under `<inputs>/p-panel/<commit>`; a second call only re-verifies it.

    A new tree is exported and checked beside the target, then moved into place whole. The openings
    are checked with the engine of the protocol about to run; v1 and v2 share one tree, the clear desk has its own.
    The clear desk's private tasks.jsonl must already stand beside its tree as `<its SHA-256>.jsonl`.
    """
    from lab_arena.collection_p_panel_worker import verify_tree
    root = cases.tree_root(cases.harness_root(inputs), protocol)
    if root.exists():
        check_openings(verify_tree(root, protocol), units, protocol)
        return root
    if checkout is None:
        raise ValueError("supply --poet-checkout to install the pinned Poet tree")
    root.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=".staging-", dir=root.parent))
    try:
        check_openings(export_tree(checkout, staging, protocol=protocol), units, protocol)
        os.replace(staging, root)
    except BaseException:
        shutil.rmtree(staging, ignore_errors=True)
        raise
    return verify_tree(root, protocol)


def _write_private(path, value):
    """A new owner-only file: the per-slot grades must not be readable by others."""
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    handle = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(handle, "wb") as stream:
        stream.write((json.dumps(value, indent=1, sort_keys=True) + "\n").encode("utf-8"))


def cli(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    preview_cmd = commands.add_parser("plan")
    preview_cmd.add_argument("--stage", choices=ALL_STAGES, required=True)
    preview_cmd.add_argument("--scope", help="canary, remainder, or a batch as slots:<first>-<end> (end exclusive)")
    preview_cmd.add_argument("--receipt", type=Path, help="save the native priority receipt to a new path")
    stage = commands.add_parser("stage")
    stage.add_argument("--batch", required=True)
    stage.add_argument("--directory", type=Path, required=True,
                       help="private worker offers directory; the tree goes to ../experiment-inputs/p-panel/<commit>")
    stage.add_argument("--poet-checkout", type=Path, help="Poet checkout that holds the pinned commit")
    report = commands.add_parser("report")
    report.add_argument("--experiment-inputs", type=Path, required=True)
    report.add_argument("--stage", choices=ALL_STAGES, required=True)
    report.add_argument("--out", type=Path, required=True,
                        help="new private file for the per-slot JSON; only a blinded summary is printed")
    report.add_argument("--control-report", type=Path,
                        help="heldout-P8 serving stages: the private audited `rerun` report, so the report adds "
                             "the card's P8 stop-rule inputs against Sonnet")
    args = parser.parse_args(argv)
    if args.command == "stage":
        from scripts.prepare_collection_experiment import lock_pool_directory, store_private_json
        stages = {batch_id(name): name for name in ALL_STAGES}
        if args.batch not in stages:
            parser.error("supplied batch differs from the frozen P-panel stages")
        manifest, batch, slots = plan(stages[args.batch])
        install(args.directory.parent / "experiment-inputs", args.poet_checkout, stage_units(manifest["stage"]),
                stage_protocol(manifest["stage"]))
        with lock_pool_directory(args.directory):
            store_private_json(args.directory / (batch + ".json"), manifest)
        print(json.dumps({"batch": batch, "stage": manifest["stage"], "staged": True, "slots": len(slots)}))
        return 0
    if args.command == "report":
        from lab_arena.collection_p_panel_worker import blinded_summary, installed_root, p8_stop_inputs, report_jobs
        from lab_arena.collection_evaluation_costs import evaluation_jobs
        from scripts.run_locked_collection import evidence_stores
        root = installed_root(args.experiment_inputs, stage_protocol(args.stage))
        database, objects = evidence_stores()
        jobs = evaluation_jobs(database, batch_id(args.stage))
        report = report_jobs(root, jobs, objects, args.stage, audit=True)
        if args.control_report is not None:
            report["p8_stop_inputs"] = p8_stop_inputs(report, json.loads(args.control_report.read_bytes()))
        # Grades go only to a private file for Poet's report, so the operator stays blinded.
        _write_private(args.out, report)
        print(json.dumps(blinded_summary(report), sort_keys=True))
        return 0
    _, result = preview(args.stage, args.scope, path=args.receipt)
    print(json.dumps(result, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(cli())
