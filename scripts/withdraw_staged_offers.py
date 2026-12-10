"""Withdraw staged pool offers without removing inputs that other offers still use.

Dry run by default. With --apply, move each named offer manifest into --to, then each
experiment input that only the withdrawn offers reach. Inputs are content-addressed
and shared: any ``sha256:`` digest in a remaining offer, or in an input it reaches,
keeps that input in place. Offers with exported work are refused, because the
exporter stops publication when a manifest with exported work disappears.
"""

import argparse
import json
import os
from pathlib import Path
import re
import sys

DIGEST = re.compile(rb"sha256:([0-9a-f]{64})")
BATCH = re.compile(r"pool-[0-9a-f]{64}")


def _digests(path):
    return {match.decode() for match in DIGEST.findall(path.read_bytes())}


def reachable(manifests, inputs):
    """Every top-level input file reachable from these manifests, transitively."""
    found, checked, stack = set(), set(), []
    for path in manifests:
        stack.extend(_digests(path))
    while stack:
        digest = stack.pop()
        if digest in checked:
            continue
        checked.add(digest)
        file = inputs / (digest + ".json")
        if file.is_file():
            found.add(digest)
            stack.extend(_digests(file))
    return found


def exported(exports, batches):
    """Batches the current private export index already holds work for."""
    snapshot = json.loads((exports / "current.json").read_bytes())["snapshot"]
    offers = json.loads((exports / "snapshots" / (snapshot + ".json")).read_bytes())["offers"]
    return sorted(batch for batch in batches if offers.get(batch))


def plan(paid, batches, exports=None):
    offers, inputs = paid / "offers", paid / "experiment-inputs"
    batches = sorted(set(batches))
    if not batches or any(not BATCH.fullmatch(batch) for batch in batches):
        raise ValueError("name staged pool offers by their pool-<sha256> batch ID")
    withdrawn = [offers / (batch + ".json") for batch in batches]
    missing = [path.name for path in withdrawn if not path.is_file()]
    if missing:
        raise ValueError("offer manifest not found: " + ", ".join(missing))
    if exports is not None and (busy := exported(exports, batches)):
        raise ValueError("offers with exported work cannot be withdrawn: " + ", ".join(busy))
    remaining = [path for path in offers.glob("*.json") if path.stem not in batches]
    keep = reachable(remaining, inputs)
    reached = reachable(withdrawn, inputs)
    return {
        "offers": batches,
        "inputs": sorted(reached - keep),
        "shared_inputs_kept": sorted(reached & keep),
        "remaining_offers": len(remaining),
    }


def apply(paid, batches, destination, exports=None):
    result = plan(paid, batches, exports)
    destination.mkdir(mode=0o700, parents=True)
    if os.stat(destination).st_dev != os.stat(paid).st_dev:
        raise ValueError("--to must be on the same filesystem as the paid directory")
    (destination / "offers").mkdir(mode=0o700)
    (destination / "inputs").mkdir(mode=0o700)
    for batch in result["offers"]:
        os.rename(paid / "offers" / (batch + ".json"), destination / "offers" / (batch + ".json"))
    # Another operator can stage an offer meanwhile. Check the inputs again after
    # the withdrawn manifests are gone, immediately before moving any of them.
    inputs = paid / "experiment-inputs"
    keep = reachable(list((paid / "offers").glob("*.json")), inputs)
    moved = [digest for digest in result["inputs"] if digest not in keep]
    for digest in moved:
        os.rename(inputs / (digest + ".json"), destination / "inputs" / (digest + ".json"))
    result.update(inputs=moved, shared_inputs_kept=sorted(set(result["shared_inputs_kept"]) | (set(result["inputs"]) - set(moved))))
    record = destination / "withdrawal.json"
    record.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    record.chmod(0o600)
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--paid", type=Path, required=True, help="pilot/paid directory with offers/ and experiment-inputs/")
    parser.add_argument("--exports", type=Path, help="private export directory with current.json; refuses exported offers")
    parser.add_argument("--to", type=Path, help="new withdrawal directory on the same filesystem (required with --apply)")
    parser.add_argument("--apply", action="store_true")
    parser.add_argument("batch", nargs="+")
    args = parser.parse_args(argv)
    os.umask(0o077)
    try:
        if args.apply:
            if args.to is None:
                parser.error("--apply requires --to")
            result = apply(args.paid, args.batch, args.to, args.exports)
        else:
            result = plan(args.paid, args.batch, args.exports)
    except ValueError as exc:
        print(json.dumps({"status": "refused", "reason": str(exc)}))
        return 2
    summary = {key: len(value) if isinstance(value, list) else value for key, value in result.items()}
    print(json.dumps({"status": "withdrawn" if args.apply else "preview", **summary}, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
