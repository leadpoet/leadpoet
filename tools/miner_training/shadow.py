"""Private, file-based SN71 exhibition. No chain writes, rentals or public endpoint."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import time

from . import custody, envelope, replay
from .adapter import validate_adapter_file
from .benchmark import snapshot, write
from .entry import check
from .results import closing, standings
from .screen import canonical, digest, fields, read, require
from .sponsor import (LEASE_HASH, RETURN_HASH, build_digest, job, make_plan, offer, unsigned,
                      validate_job, verify_ticket)


# Installed separately by the validator operator on read-only mounts. Never
# accept roots, archive destinations or a verifier from the submitted package.
TRUST = Path("/etc/sn71/miner-training.json")
SPOOL = Path("/var/lib/sn71/miner-training/saved")


def freeze(slate, panel):
    fields(slate, "protocol reference parent offers entries")
    plan = make_plan(**slate, panel=panel)
    return {"plan": plan, "panel": panel, "offers": slate["offers"]}


def preflight(bundle, assets, trust):
    """Validate every submission and control on CPU before provisioning."""
    lock = trust["plan"]
    roots = [custody.check_pin(trust[k]) for k in (LEASE_HASH, RETURN_HASH, custody.PROOF_HASH)]
    require(len(set(roots)) == 3, "separate custody required")
    digest(trust["policy"])
    digest(trust["image"])
    plan = bundle["plan"]
    require(canonical(plan) == digest(lock), "wrong plan")
    offers = bundle["offers"]
    require(plan == make_plan(plan["protocol"], plan["reference"], plan["parent"],
                              offers, plan["entries"], bundle["panel"]), "inconsistent plan")
    ref = assets / "reference" / "adapter_model.safetensors"
    parent = validate_adapter_file(assets / "parent", ref, expected_reference=plan["reference"])
    require(parent.sha256 == plan["parent"], "parent mismatch")
    base = assets / "snapshots" / plan["base"].split("@")[1]
    require(snapshot(base) == digest(trust["base_snapshot"]), "untrusted model snapshot")
    for item in offers:
        submission = assets / item["lease"]
        check(submission / "candidate", ref, plan, lock, item["sealed"]["hotkey"], submission / "recipe.json")


def stage(bundle, leases, assets, directory, trust):
    preflight(bundle, assets, trust)
    plan, offers = bundle["plan"], bundle["offers"]
    require(set(leases) == {item["lease"] for item in offers}, "incomplete slate")
    require(len({l["gpu"]["name"] for l in leases.values()}) == 1, "hardware mismatch")
    for field in ("credit", "custody", "payer_id", "claim"):
        require(len({l[field] for l in leases.values()}) == len(offers), "reused sponsor evidence")
    requests = []
    for item in offers:
        lease = leases[item["lease"]]
        work = job(plan, bundle["panel"], item, lease)
        require(lease["image"] == trust["image"] and lease["base_snapshot"] == trust["base_snapshot"],
                "untrusted deployment")
        requests.append(work)
    directory.mkdir(mode=0o700, exist_ok=False)
    for work in requests:
        folder = directory / work["lease"]["lease"]
        folder.mkdir(mode=0o700)
        write(folder / "work.json", work)
        write(folder / "challenge.json", custody.challenge(work, trust))


def release(folder, proof, trust):
    """Create a sealed package and an issuer request only on independent clearance."""
    work = read(folder / "work.json")
    validate_job(work)
    custody.verify_proof(proof, trust)
    custody.bind(work, proof, trust)
    custody.check_evidence(folder, proof)
    custody.fresh(proof, time.time())
    require(proof["challenge"] == read(folder / "challenge.json"), "challenge substitution")
    require(work["lease"]["plan"] == trust["plan"] and work["lease"]["image"] == trust["image"]
            and work["lease"]["base_snapshot"] == trust["base_snapshot"]
            and time.time() < work["lease"]["expires"], "wrong or expired deployment")
    blob = envelope.seal(work, proof["recipient"])
    with open(folder / "sealed.der", "xb", opener=lambda p, f: os.open(p, f, 0o600)) as stream:
        stream.write(blob)
    body = dict(work=canonical(work), proof=proof, ciphertext=hashlib.sha256(blob).hexdigest())
    write(folder / "request.json", unsigned(body, LEASE_HASH))


def main(argv=None):
    cli = argparse.ArgumentParser(description=__doc__)
    subs = cli.add_subparsers(dest="command", required=True)

    def command(name, *paths):
        parser = subs.add_parser(name)
        for arg in paths:
            parser.add_argument(arg, type=Path)
        return parser

    miner = command("offer", "sealed", "out")
    for arg in ("protocol", "credit", "wallet", "hotkey"):
        miner.add_argument("--" + arg, required=True)
    miner.add_argument("--prepaid-micros", type=int, required=True)
    command("snapshot", "base")
    command("public-mount", "assets", "out")
    command("freeze", "slate", "panel", "bundle")
    command("preflight", "bundle", "assets")
    command("stage", "bundle", "leases", "assets", "directory")
    command("release", "folder", "proof")
    command("packet", "folder")
    command("run", "challenge", "assets")
    command("close", "work", "ticket", "spool", "settlement", "assets", "out")
    command("grade", "bundle", "directory", "spool", "assets", "out")
    args = cli.parse_args(argv)
    if args.command == "offer":
        from bittensor_wallet import Wallet
        wallet = Wallet(name=args.wallet, hotkey=args.hotkey)
        write(args.out, offer(wallet.hotkey, args.protocol, read(args.sealed), args.credit, args.prepaid_micros))
    elif args.command == "public-mount":
        require(not args.out.resolve().is_relative_to(args.assets.resolve()), "write evidence outside mount")
        write(args.out, custody.public_mount(args.assets, read(TRUST)))
    elif args.command == "snapshot":
        files, _ = replay.inventory(args.base)
        print(json.dumps(dict(base_snapshot=canonical(files), files=files, build=build_digest())))
    elif args.command == "freeze":
        bundle = freeze(read(args.slate), read(args.panel))
        write(args.bundle, bundle)
        print(json.dumps({"plan": canonical(bundle["plan"]), "panel": canonical(bundle["panel"])}))
    elif args.command == "preflight":
        preflight(read(args.bundle), args.assets, read(TRUST))
        print(json.dumps({"assets_verified": True, "authorized": False, "emission_bps": 0}))
    elif args.command == "stage":
        stage(read(args.bundle), read(args.leases), args.assets, args.directory, read(TRUST))
    elif args.command == "release":
        release(args.folder, read(args.proof), read(TRUST))
    elif args.command == "packet":
        from .supervisor import packet
        print(json.dumps(packet(args.folder, read(TRUST))))
    elif args.command == "run":
        from .supervisor import run
        run(read(args.challenge), read(TRUST), args.assets, SPOOL)
    elif args.command == "close":
        work = read(args.work)
        ticket = read(args.ticket)
        trust = read(TRUST)
        verify_ticket(work, ticket, trust)
        verifier = replay.load(args.assets, trust["base_snapshot"])
        write(args.out, closing(work, args.spool / work["lease"]["lease"], read(args.settlement),
                                ticket, verifier))
    elif args.command == "grade":
        report = standings(read(args.bundle), args.directory, args.spool, read(TRUST), args.assets)
        write(args.out, report)
        print(json.dumps({k: v for k, v in report.items() if k != "results"}))


if __name__ == "__main__":
    main()
