"""Plan, install, stage or export a frozen SN71 scorecard evaluation."""
import argparse
from contextlib import nullcontext
import json
import os
import subprocess
import sys
from pathlib import Path

from lab_arena import collection_scorecard as cards
from scripts.collection_queue_receipts import experiment_summary


_COLLECTION = Path("/home/ec2-user/.local/share/leadpoet/collection")


def _check_export_reader(directory, raw, batch):
    _check_export_readers(directory, [(raw, batch)])


def _check_export_readers(directory, manifests):
    """Check every public manifest in the isolated watch checkout under the same release locks."""
    if directory.resolve() != (_COLLECTION / "pilot/paid/offers").resolve():
        return
    # Use the independent watch checkout. Its frozen roster may lag the pilot.
    # Only public manifest bytes cross the boundary. No private inputs or keys.
    check = """
import os, sys, json
from pathlib import Path
sys.path.insert(0, os.getcwd())
from lab_arena import collection_experiment as reader
if Path(reader.__file__).resolve() != Path.cwd() / "lab_arena" / "collection_experiment.py":
    raise ValueError("Reader loaded from outside the watch checkout")
for raw in json.load(sys.stdin):
    print(reader.load_experiment(raw, "").batch_id)
"""
    # Bound requests per process so large packs do not consume the whole readiness timeout.
    for start in range(0, len(manifests), 32):
        group = manifests[start:start + 32]
        try:
            result = subprocess.run(
                [sys.executable, "-I", "-B", "-c", check], cwd=_COLLECTION / "watch-runner",
                input=json.dumps([raw for raw, _ in group]), text=True, capture_output=True,
                env={"PATH": os.defpath}, timeout=30,
            )
        except (OSError, subprocess.TimeoutExpired) as exc:
            raise ValueError("Cannot check the collection watch-runner before staging") from exc
        if result.returncode or result.stdout.splitlines() != [batch for _, batch in group]:
            raise ValueError("The collection watch-runner must verify every frozen roster before staging")


def windows(count=cards.COUNT):
    yield (0, 2)
    for start in range(2, count, 20):
        yield (start, min(start + 20, count))


def plan(spec, start, path=None):
    roster = cards.roster_for(spec.batch_id)
    stop = dict(windows(roster.COUNT))[start]
    scope = f"{roster.ID}-{start}-{stop}"
    return experiment_summary(spec, scope, slice(start, stop), roster.CAP_MICROUSD, path)


def install(source, inputs, roster=cards):
    from scripts.collection_queue_receipts import _publish

    if cards.ranked.digest(roster.freeze(roster.read_block(source))) != cards.ranked.digest(roster.pins()):
        raise ValueError("private inputs differ from the signed-off scorecard wires")
    target = roster.inputs_directory(inputs) / "requests.jsonl"
    data = (source / "requests.jsonl").read_bytes()
    if target.exists():
        if target.read_bytes() != data:
            raise ValueError("a different block is installed")
    else:
        _publish(target, data)
    roster.installed(inputs)


def stage_base_skills(argv):
    """Publish only named sibling offers after one live check of their complete inputs and wires."""
    from scripts.collection_evaluation_readiness import INPUTS, OFFERS, _rosters, host_guard
    from scripts.collection_review import read_file
    from scripts.prepare_collection_experiment import lock_pool_directory, store_private_json

    parser = argparse.ArgumentParser(description=stage_base_skills.__doc__)
    parser.add_argument("--directory", type=Path, required=True)
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--batch", nargs=2, action="append", required=True, metavar=("ROSTER", "BATCH"))
    args = parser.parse_args(argv)
    if args.directory.resolve() != OFFERS.resolve() or args.inputs.resolve() != INPUTS.resolve():
        raise ValueError("grouped staging requires the live offers and input directories")
    batches = [batch for _, batch in args.batch]
    rosters = {r.batch_id(): r for r in _rosters(batches)}
    if any(rosters[batch].ID != name for name, batch in args.batch):
        raise ValueError("wrong base-skill roster for batch")
    with host_guard(batches, staged=False), lock_pool_directory(OFFERS):
        # Reject conflicting offers before publishing the first sibling. A retry
        # after an interrupted write still checks the full group and each file.
        for batch in batches:
            path = OFFERS / (batch + ".json")
            if path.exists() or path.is_symlink():
                rosters[batch].load(json.loads(read_file(path)))
        for batch in batches:
            store_private_json(OFFERS / (batch + ".json"), rosters[batch].manifest())
    print(json.dumps({"batches": batches, "staged": True}, sort_keys=True))
    return 0


def cli(argv=None, *, roster=cards):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    preview = commands.add_parser("plan")
    preview.add_argument("--start", type=int, choices=list(dict(windows(roster.COUNT))), required=True)
    preview.add_argument("--receipt", type=Path)
    copy = commands.add_parser("install-inputs")
    copy.add_argument("--block-dir", type=Path, required=True)
    stage = commands.add_parser("stage")
    stage.add_argument("--directory", type=Path, required=True)
    stage.add_argument("--batch", required=True)
    export = commands.add_parser("attempts")
    export.add_argument("--out", type=Path, required=True)
    for sub in (copy, stage, export):
        sub.add_argument("--inputs", type=Path, required=True)
    args = parser.parse_args(argv)
    raw = roster.manifest()
    spec = roster.load(raw)
    summary = {"batch": spec.batch_id, "slots": len(spec.slots), "model": roster.MODEL}
    if args.command == "plan":
        summary.update(plan(spec, args.start, args.receipt))
    elif args.command == "install-inputs":
        install(args.block_dir, args.inputs, roster)
        summary.update(requests_sha256=roster.BLOCK_SHA)
    elif args.command == "stage":
        from scripts.prepare_collection_experiment import lock_pool_directory, store_private_json

        if args.batch != spec.batch_id:
            parser.error("wrong scorecard batch")
        roster.installed(args.inputs)
        from lab_arena.collection_base_skills import Roster
        guard = nullcontext()
        if isinstance(roster, Roster) and args.directory.resolve() == (_COLLECTION / "pilot/paid/offers").resolve():
            from scripts.collection_evaluation_readiness import host_guard
            guard = host_guard([spec.batch_id], staged=False)
        else:
            _check_export_reader(args.directory, raw, spec.batch_id)
        with guard, lock_pool_directory(args.directory):
            store_private_json(args.directory / (spec.batch_id + ".json"), raw)
        summary["staged"] = True
    elif args.command == "attempts":
        from lab_arena.collection_evaluation_costs import evaluation_jobs
        from scripts.run_locked_collection import evidence_stores

        db, objects = evidence_stores()
        jobs = evaluation_jobs(db, spec.batch_id)
        fd = os.open(args.out, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            for row in roster.attempts(jobs, objects, args.inputs):
                f.write(json.dumps(row, sort_keys=True, allow_nan=False) + "\n")
        summary["attempts"] = len(jobs)
    print(json.dumps(summary, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(cli())
