"""Local practice and private packaging, with explicit opt-in for live commitment registration."""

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


def _checked(candidate, reference, reference_sha256, parent, hotkey, recipe):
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
    return data, raw, checked.sha256


def pack(candidate, reference, reference_sha256, parent, protocol, hotkey, recipe, out):
    """Validate a frozen snapshot before exporting only the three allowed private files."""
    data, raw, fingerprint = _checked(candidate, reference, reference_sha256, parent, hotkey, recipe)
    reveal, sealed = entry.seal(protocol, hotkey, fingerprint, sha256(raw).hexdigest())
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
    status = commands.add_parser("status", allow_abbrev=False, help="Show offline practice status or check the gateway.")
    status.add_argument("--live", action="store_true", help="Require agreement with this installed release.")
    for name, description in (("preview", "Check local files and preview prospective registration."),
                              ("commit", "Send signed registration consent only. No funds or model uploads.")):
        action = commands.add_parser(name, help=description, allow_abbrev=False)
        for field in ("candidate", "reference", "recipe"):
            action.add_argument(field, type=Path)
        action.add_argument("--address", required=True, help="Public miner hotkey SS58 address.")
        action.add_argument("--owner", required=True, help="Public owner coldkey SS58 address.")
        action.add_argument("--uid", type=int, required=True, help="Miner UID on Finney 71.")
        if name == "commit":
            action.add_argument("out", type=Path, help="New private directory for consent and receipt.")
            action.add_argument("--wallet", required=True)
            action.add_argument("--hotkey", required=True, help="Local hotkey name.")
            action.add_argument("--approve-sha256", required=True, help="Exact SHA-256 from preview.")
    recover = commands.add_parser("recover", allow_abbrev=False, help="Retrieve an existing registration receipt.")
    recover.add_argument("consent", type=Path, help="Unchanged signed consent.json from the original attempt.")
    recover.add_argument("out", type=Path, help="New private directory for the recovery record.")
    recover.add_argument("--approve-sha256", required=True, help="Exact original preview SHA-256.")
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


class _LiveError(Exception):
    """Only fixed local codes can reach the terminal."""


def _gateway(consent=None, out=None, *, recovery=False):
    """One fixed TLS endpoint. Never follow a redirect or retry an uncertain send."""
    from http.client import HTTPSConnection
    from .intake import _json

    host = HTTPSConnection("gateway.subnet71.com", timeout=15)
    try:
        if consent is None:
            host.request("GET", "/arena/v1/glimmer/status")
        else:
            host.request("POST", "/arena/v1/glimmer/receipt" if recovery else "/arena/v1/glimmer/commit",
                         body=json.dumps(consent, allow_nan=False, sort_keys=True).encode(),
                         headers={"Content-Type": "application/json"})
        response = host.getresponse()
        if consent is not None:
            # Keep a failed or interrupted gateway return separate from the verified receipt.
            _json_file(out / "http.json", {"status": response.status})
            with open(out / "response.raw", "xb", opener=lambda p, flags: os.open(p, flags, 0o600)) as stream:
                while chunk := response.read(65536):
                    stream.write(chunk)
                stream.flush()
                os.fsync(stream.fileno())
        if recovery and response.status == 404:
            raise _LiveError("glimmer_receipt_not_found")
        if consent is not None and response.status == 409:
            raise _LiveError("glimmer_commitment_conflict")
        if response.status != 200:
            raise _LiveError("glimmer_status_unavailable" if consent is None else "glimmer_receipt_missing")
        raw = response.read(65537) if consent is None else adapter.read_regular_file(out / "response.raw", 65536)
        screen.require(len(raw) <= 65536, "oversize response")
        if not raw and consent is not None:
            raise _LiveError("glimmer_receipt_missing")
        return _json(raw)
    finally:
        host.close()


def _live(args):
    from lab_arena import glimmer_program
    from . import registration

    if args.glimmer_command == "recover":
        from .intake import _json
        signed = _json(adapter.read_regular_file(args.consent, 4096))
        terms = glimmer_program.verified_request(signed)
        if screen.digest(args.approve_sha256) != screen.canonical(terms):
            raise _LiveError("glimmer_approval_mismatch")
        return _submit(args.out, signed, recovery=True)

    status = _gateway()
    local = glimmer_program.status()
    if screen.canonical(status) not in (screen.canonical(local),
                                        screen.canonical(glimmer_program._disclosure(local["release"], False))):
        raise _LiveError("glimmer_release_mismatch")
    if args.glimmer_command == "status":
        return status
    release = status["release"]
    if status["entries_open"] is not True:
        raise _LiveError("glimmer_registration_closed")
    screen.require(glimmer_program.GATEWAY_PUBLIC_KEY_DER and status["mode"] == "registration"
                   and status["training_authorized"] is False and status["emission_bps"] == 0
                   and status["base"] == screen.BASE and release
                   and status["release_sha256"] == screen.canonical(release)
                   and release["terms_sha256"] == status["terms_sha256"] == screen.canonical(status["terms"]),
                   "no approved release")
    _, recipe, fingerprint = _checked(args.candidate, args.reference, release["reference"],
                                      release["parent"], args.address, args.recipe)
    terms = dict(round_id=release["round_id"], previous=release["previous"], parent=release["parent"],
                 reference=release["reference"], release_sha256=status["release_sha256"],
                 uid=args.uid, owner=args.owner, hotkey=args.address,
                 commitment=registration.commitment(release["round_id"], args.address, fingerprint,
                                                    sha256(recipe).hexdigest()))
    registration.consent_message(terms)
    approval = screen.canonical(terms)
    if args.glimmer_command == "preview":
        return dict(registration=terms, approve_sha256=approval, submitted=False,
                    terms=status["terms"], terms_sha256=status["terms_sha256"])
    if screen.digest(args.approve_sha256) != approval:
        raise _LiveError("glimmer_approval_mismatch")
    if args.out.exists():
        raise _LiveError("glimmer_output_exists")
    from bittensor_wallet import Wallet
    signer = Wallet(name=args.wallet, hotkey=args.hotkey).hotkey
    signed = registration.consent(signer, terms)
    screen.fields(signed, "terms consent")
    screen.require(screen.canonical(signed["terms"]) == approval and len(bytes.fromhex(signed["consent"])) == 64,
                   "invalid signed payload")
    screen.require(screen.canonical(status) == screen.canonical(glimmer_program.status()), "release changed")
    return _submit(args.out, signed, recovery=False)


def _submit(out, signed, *, recovery):
    from lab_arena import glimmer_program

    terms = signed["terms"]
    approval = screen.canonical(terms)
    out.mkdir(mode=0o700)
    _json_file(out / "consent.json", signed)
    try:
        receipt = _gateway(signed, out, recovery=recovery)
    except _LiveError:
        raise
    except Exception:
        _json_file(out / "interrupted.json", {"outcome": "uncertain"})
        raise _LiveError("glimmer_submission_uncertain") from None
    try:
        verified = glimmer_program.verify_receipt(receipt, terms)
        screen.require(type(receipt) is dict and verified == receipt and receipt["approval_sha256"] == approval,
                       "no verified receipt")
        _json_file(out / "receipt.json", verified)
    except Exception:
        raise _LiveError("glimmer_receipt_unverified") from None
    return dict(submitted=not recovery, recovered=recovery, commitment=terms["commitment"], round_id=terms["round_id"],
                approved_sha256=approval, training_authorized=False, emission_bps=0)


def run(args):
    live = args.glimmer_command in ("preview", "commit", "recover") or getattr(args, "live", False)
    if live:
        try:
            result = _live(args)
        except KeyboardInterrupt:
            return 130
        except Exception as error:
            # HTTP, parsing and wallet errors may contain private paths or provider messages.
            code = str(error) if isinstance(error, _LiveError) else "glimmer_request_failed"
            print(f"{code}. No verified registration. Check the release, gateway and approved inputs. "
                  "If consent.json exists, use recover instead of another commitment.", file=sys.stderr)
            return 2
        print(json.dumps(result, sort_keys=True))
        return 0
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
