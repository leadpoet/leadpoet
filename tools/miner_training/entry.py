"""Build a private reveal or independently check it before any model loading."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import secrets

from .adapter import read_regular_file, validate_adapter_file
from .screen import commitment, read, require, validate_plan


def recipe_hash(path):
    return hashlib.sha256(read_regular_file(Path(path), 1024 * 1024)).hexdigest()


def prepare(candidate, reference, protocol, hotkey, recipe):
    return seal(protocol, hotkey, validate_adapter_file(candidate, reference).sha256, recipe_hash(recipe))


def seal(protocol, hotkey, adapter, recipe):
    entry = dict(hotkey=hotkey, adapter=adapter, recipe=recipe, salt=secrets.token_hex(32))
    receipt = dict(hotkey=hotkey, commitment=commitment(protocol, **entry))
    return entry, receipt


def check(candidate, reference, plan, expected_plan, hotkey, recipe):
    validate_plan(plan, expected_plan)
    fingerprint = validate_adapter_file(candidate, reference, expected_reference=plan["reference"]).sha256
    manifest = recipe_hash(recipe)
    require(any(row["adapter"] == fingerprint and row["hotkey"] == hotkey and row["recipe"] == manifest
                for row in plan["entries"]), "adapter, recipe or owner mismatch")
    return fingerprint


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--hotkey", required=True)
    commands = parser.add_subparsers(dest="action", required=True)
    seal = commands.add_parser("seal")
    seal.add_argument("--protocol", required=True)
    seal.add_argument("--recipe", type=Path, required=True)
    seal.add_argument("--private", type=Path, required=True)
    verify = commands.add_parser("verify")
    verify.add_argument("--recipe", type=Path, required=True)
    verify.add_argument("--plan", type=Path, required=True)
    verify.add_argument("--plan-sha256", required=True)
    args = parser.parse_args()
    if args.action == "seal":
        entry, receipt = prepare(args.candidate, args.reference, args.protocol, args.hotkey, args.recipe)
        with open(args.private, "x", encoding="utf-8",
                  opener=lambda path, flags: os.open(path, flags, 0o600)) as out:
            json.dump(entry, out, sort_keys=True)
        print(json.dumps(receipt, sort_keys=True))
    else:
        fingerprint = check(args.candidate, args.reference, read(args.plan), args.plan_sha256, args.hotkey, args.recipe)
        print(json.dumps({"adapter": fingerprint, "plan": args.plan_sha256}))


if __name__ == "__main__":
    main()
