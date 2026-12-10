"""Plan, stage, install inputs for, or export attempts of the SN71 email RL draft rosters."""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import tempfile

from lab_arena import collection_email_rl as rosters


def _install_block(source: Path, inputs: Path, block: str) -> Path:
    """Copy a verified Poet requests.jsonl into the worker's private experiment inputs."""
    rosters.read_block(source, block)  # Checks the pinned digest before anything is written.
    target = rosters.inputs_directory(inputs, block)
    target.mkdir(mode=0o700, parents=True, exist_ok=True)
    final = target / "requests.jsonl"
    data = (source / "requests.jsonl").read_bytes()
    if final.exists():
        if final.read_bytes() != data:
            raise ValueError("a different email RL block is already installed")
        return final
    with tempfile.NamedTemporaryFile(dir=target, delete=False) as tmp:
        tmp.write(data)
        tmp.flush()
        os.fsync(tmp.fileno())
    os.chmod(tmp.name, 0o600)
    try:
        os.link(tmp.name, final)
    finally:
        os.unlink(tmp.name)
    rosters.read_block(target, block)
    return final


def cli(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    plan = commands.add_parser("plan")
    plan.add_argument("--canary", action="store_true", help="select only the cell's canary slots 0 and 1")
    plan.add_argument("--receipt", type=Path)
    stage = commands.add_parser("stage")
    stage.add_argument("--batch", required=True)
    stage.add_argument("--directory", type=Path, required=True)
    install = commands.add_parser("install-inputs", help="install a Poet block under the worker's experiment inputs")
    install.add_argument("--block-dir", type=Path, required=True)
    install.add_argument("--directory", type=Path, required=True, help="the worker's experiment-inputs directory")
    attempts = commands.add_parser("attempts", help="write every job of the roster as Poet attempt JSONL")
    attempts.add_argument("--out", type=Path, required=True)
    for sub in (plan, stage, attempts):
        sub.add_argument("--roster", choices=rosters.ROSTERS, required=True)
    install.add_argument("--block", choices=sorted(rosters.BLOCKS), required=True)
    args = parser.parse_args(argv)

    if args.command == "install-inputs":
        path = _install_block(args.block_dir, args.directory, args.block)
        print(json.dumps({"block": args.block, "installed": str(path),
                          "requests_sha256": rosters.BLOCKS[args.block]["requests_sha256"]}, sort_keys=True))
        return 0

    raw = rosters.manifest(args.roster)
    spec = rosters.load(raw)
    cap = rosters.CAP_MICROUSD
    if args.command == "attempts":
        from scripts.run_locked_collection import evidence_stores

        db, objects = evidence_stores()
        jobs = db.rpc("collection_batch_jobs_v1", {"p_batch": spec.batch_id})
        rows = rosters.attempts(jobs, objects, args.roster)
        descriptor = os.open(args.out, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
            for row in rows:
                stream.write(json.dumps(row, sort_keys=True, default=str) + "\n")
        print(json.dumps({"batch": spec.batch_id, "roster": args.roster, "attempts": len(rows),
                          "statuses": {s: sum(r["status"] == s for r in rows) for s in sorted({r["status"] for r in rows})}},
                         sort_keys=True))
        return 0

    result = {
        "batch": spec.batch_id,
        "roster": args.roster,
        "requested_model": raw["requested_model"],
        "model": raw["arms"][0]["model"],
        "slots": len(spec.slots),
        "per_job_cap_microusd": cap,
        "miner_cap_microusd": len(spec.slots) * cap,
        "routes": raw["routes"],
        "staged": False,
    }
    if args.command == "plan":
        from scripts.prepare_prospecting_campaign import _write_new

        selected = spec.slots[:2] if args.canary else spec.slots[2:]
        offset = 0 if args.canary else 2
        receipt = {
            "scope": raw["id"] + "-" + ("canary" if args.canary else "remainder"),
            "slot_fields": ["batch_id", "slot", "scenario_id", "model", "repeat", "original_cap_microusd"],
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
            parser.error("supplied batch differs from the frozen email RL roster")
        with lock_pool_directory(args.directory):
            store_private_json(args.directory / (spec.batch_id + ".json"), raw)
        result["staged"] = True
    print(json.dumps(result, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(cli())
