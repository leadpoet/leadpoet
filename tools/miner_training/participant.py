"""Offline miner tools. No registration, uploads, model calls or payments."""

import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import sys

from . import adapter, entry, practice, sales, screen

DEFAULT_SEED = sales.PUBLIC_SEED
STATUS = dict(base=screen.BASE, entries_open=False, emission_bps=0, submitted=False,
              mode="offline_practice", training_authorized=False)


def _save(path, data):
    with open(path, "xb", opener=lambda name, flags: os.open(name, flags, 0o600)) as stream:
        stream.write(data)
        stream.flush()
        os.fsync(stream.fileno())


def _json_file(path, value):
    _save(path, json.dumps(value, sort_keys=True, allow_nan=False).encode())


def pack(candidate, reference, reference_sha256, parent, protocol, hotkey, recipe, out):
    """Validate a frozen snapshot before exporting only the three allowed private files."""
    from . import intake, sponsor

    sponsor.check_hotkey(hotkey)
    ref = adapter.read_regular_file(reference)
    screen.require(sha256(ref).hexdigest() == screen.digest(reference_sha256), "wrong reference")
    data = adapter.read_regular_file(adapter._candidate_file_path(candidate))
    checked = adapter.validate_adapter_bytes(data, ref)
    screen.require(checked.sha256 != screen.digest(parent), "incumbent replay")
    adapter.require_new_update(data)
    raw = adapter.read_regular_file(recipe, intake.JSON_LIMIT)
    intake.check_recipe(raw, parent)
    reveal, sealed = entry.seal(protocol, hotkey, checked.sha256, sha256(raw).hexdigest())
    out.mkdir(mode=0o700)
    private = out / "private"
    private.mkdir(mode=0o700)
    (private / "candidate").mkdir(mode=0o700)
    _save(private / "candidate" / adapter.ADAPTER_FILENAME, data)
    _save(private / "recipe.json", raw)
    _json_file(private / "reveal.json", reveal)
    _json_file(out / "sealed.json", sealed)
    return sealed


def configure(cli):
    commands = cli.add_subparsers(dest="glimmer_command")
    commands.add_parser("status", help="Show participation status and pinned base.")
    commands.add_parser("rehearse", help="Run the public exercise with a policy that always defers.")
    exercises = commands.add_parser("practice", help="Export the 48 public action cases.")
    exercises.add_argument("out", type=Path)
    exercises.add_argument("--answers", action="store_true", help="Include the public answer key.")
    grade = commands.add_parser("score", help="Grade local predictions keyed by public case ID.")
    grade.add_argument("predictions", type=Path)
    grade.add_argument("--mistakes", action="store_true", help="Show failed public IDs and correct answers.")
    for parser in (exercises, grade):
        parser.add_argument("--seed", default=DEFAULT_SEED)
    for name, help_text in (("quote", "Inspect a private quote and get the exact digest for consent."),
                            ("consent", "Sign one stage of a pinned private quote locally.")):
        parser = commands.add_parser(name, help=help_text)
        parser.add_argument("terms", type=Path)
        parser.add_argument("offer", type=Path)
        parser.add_argument("--issuer-key", type=Path, required=True)
        parser.add_argument("--issuer-pin", required=True, help="Independent sha256:... public key pin.")
        if name == "consent":
            parser.add_argument("out", type=Path)
            parser.add_argument("--approve-sha256", required=True)
            parser.add_argument("--max-micros", type=int, required=True)
            parser.add_argument("--wallet", required=True)
            parser.add_argument("--hotkey", required=True)
    receipt = commands.add_parser("verify", help="Verify a signed outcome from the independent reviewer.")
    for field in ("statement", "offer", "key"):
        receipt.add_argument(field, type=Path)
    receipt.add_argument("--key-hash", required=True)
    package = commands.add_parser("pack", help="Check a local adapter and prepare a private reveal.")
    for field in ("candidate", "reference", "recipe", "out"):
        package.add_argument(field, type=Path)
    for field in ("reference-sha256", "parent", "protocol", "hotkey"):
        package.add_argument("--" + field, required=True)


def _run(args):
    command = args.glimmer_command
    if command in (None, "status"):
        return dict(build_sha256=screen.build_digest(), next="python -m tools.miner_training.participant rehearse")
    if command == "rehearse":
        # Paired cases have identical option order. Defer even when action is permitted.
        cases = sales.cases(DEFAULT_SEED, 8)
        defer = {v["family"]: v["expected"] for v in cases.values() if not v["permitted"]}
        predictions = {key: defer[v["family"]] for key, v in cases.items()}
        return dict(example="always_defer", **practice.practice_report(DEFAULT_SEED, predictions))
    if command == "practice":
        cases = practice.public_examples(args.seed, answers=args.answers)
        _json_file(args.out, cases)
        return dict(cases=len(cases), answers_included=args.answers)
    if command == "score":
        from .intake import _json, JSON_LIMIT
        predictions = _json(adapter.read_regular_file(args.predictions, JSON_LIMIT))
        return practice.practice_report(args.seed, predictions, mistakes=args.mistakes)
    if command in ("quote", "consent"):
        from . import receipts
        from .intake import _json, JSON_LIMIT
        from lab_arena.signing import load_public_key_from_document
        document, offer, key = (_json(adapter.read_regular_file(p, JSON_LIMIT))
                                for p in (args.terms, args.offer, args.issuer_key))
        issuer = dict(der=load_public_key_from_document(key).hex(), hash=args.issuer_pin)
        terms = receipts.verify_quote(document, issuer)
        receipts.check_offer(terms, offer)
        pin = screen.canonical(terms)
        if command == "quote":
            return dict(terms, active=receipts.active(terms), handoff_by=receipts.handoff_by(terms),
                        **receipts.coverage(terms),
                        miner_cap_usd_micros=terms["prepaid_micros"], quote_sha256=pin)
        screen.require(pin == screen.digest(args.approve_sha256) and receipts.active(terms)
                       and args.max_micros >= terms["prepaid_micros"], "unapproved quote")
        from bittensor_wallet import Wallet
        from bittensor_wallet.errors import KeyFileError, PasswordError, WalletError
        try:
            hotkey = Wallet(name=args.wallet, hotkey=args.hotkey).hotkey
        except (KeyFileError, PasswordError, WalletError):
            raise ValueError("unavailable hotkey") from None
        approval = receipts.consent(hotkey, document, offer, args.max_micros, issuer)
        _json_file(args.out, approval)
        return dict(stage=terms["stage"], quote_sha256=pin, signed=True)
    if command == "verify":
        from . import champion
        from .intake import _json, JSON_LIMIT
        docs = [_json(adapter.read_regular_file(path, JSON_LIMIT)) for path in (args.statement, args.offer, args.key)]
        return champion.verify_statement(*docs, args.key_hash)
    if command == "pack":
        sealed = pack(args.candidate, args.reference, args.reference_sha256, args.parent,
                      args.protocol, args.hotkey, args.recipe, args.out)
        return dict(commitment=sealed["commitment"], next="Keep private/ offline. No entry was sent.")
    raise ValueError("unknown command")


def run(args):
    try:
        result = _run(args)
    except KeyboardInterrupt:
        return 130
    except adapter.AdapterValidationError as exc:
        print("Adapter check failed (" + str(exc) + ").", file=sys.stderr)
        return 2
    except FileExistsError:
        print("Output exists. Choose a new private destination.", file=sys.stderr)
        return 2
    except (OSError, ValueError, KeyError, TypeError, RecursionError) as exc:
        # Never echo private paths, wallet data, recipe fields or raw predictions.
        hint = {"pack": "Check the public hotkey, pins, recipe and local files.",
                "score": "Supply exactly one answer per public case ID for the same seed.",
                "consent": "Check the wallet, signed quote, issuer pin, expiry and approved ceiling.",
                "quote": "Check the signed quote, offer and independent issuer pin.",
                "verify": "Check the statement, offer and independent reviewer pin."}
        print("Glimmer stopped (" + type(exc).__name__ + "). " +
              hint.get(args.glimmer_command, "Check inputs and destination."), file=sys.stderr)
        return 2
    print(json.dumps({**result, **STATUS}, sort_keys=True))
    return 0


def main(argv=None, *, prog=None):
    cli = argparse.ArgumentParser(prog=prog, description=__doc__)
    configure(cli)
    return run(cli.parse_args(argv))


if __name__ == "__main__":
    raise SystemExit(main())
