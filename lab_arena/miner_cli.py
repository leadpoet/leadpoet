"""Miner access to SN71 collection and historical Arena reviews."""

from __future__ import annotations

import argparse
import json
import os
import sys

from lab_arena import collection_cli
from lab_arena import decisionmodels_keys
from lab_arena.miner_submit import (
    MinerSubmissionError,
    read_submission_review,
    retry_credit_failures,
    submission_credentials_from_environment,
    submit_agent_source,
)


PUBLIC_GATEWAY = "https://gateway.subnet71.com"


def _common_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--api-base-url",
        default=os.environ.get("LAB_ARENA_API_BASE_URL")
        or os.environ.get("GATEWAY_URL", PUBLIC_GATEWAY),
    )
    parser.add_argument("--wallet-name", default=None)
    parser.add_argument("--hotkey-name", default=None)
    parser.add_argument("--wallet-path", default=None)
    parser.add_argument(
        "--hotkey-uri",
        default=None,
        help="development only: derive the hotkey from a URI",
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Fund SN71 sales-workflow collection and inspect your spending.")
    commands = parser.add_subparsers(dest="command", required=True)
    collection_cli.add_commands(commands, _common_arguments)
    commands.add_parser(
        "glimmer", help="Practice Glimmer sales actions offline and check a local adapter. Entries closed.",
    )
    source = commands.add_parser(
        "submit-model",
        aliases=["submit-source"],
        help="legacy source upload for separate Arena deployments",
    )
    source.add_argument("--source", required=True, help="directory with harness.py")
    _common_arguments(source)
    interactive = commands.add_parser(
        "interactive", help="open the miner menu (default): submit keys, view, raise or stop them"
    )
    _common_arguments(interactive)
    interactive.set_defaults(mode=None)
    interactive.add_argument(
        "--task-scope",
        choices=(collection_cli.TASK_SCOPE, collection_cli.CORRECTION_SCOPE),
        default=collection_cli.TASK_SCOPE,
    )
    retry = commands.add_parser(
        "retry-credit-failures", help="legacy credit retry for separate Arena deployments",
    )
    retry.add_argument("--round-id", required=True)
    retry.add_argument("--submission-id", required=True)
    _common_arguments(retry)
    review = commands.add_parser("review", help="read private admission findings with the submitting hotkey")
    review.add_argument("--round-id", required=True)
    review.add_argument("--submission-id", required=True)
    _common_arguments(review)
    dm_register = commands.add_parser(
        "decisionmodels-register", help="opt in an encrypted Decision Models key for a pending research enrollment",
    )
    _common_arguments(dm_register)
    dm_register.add_argument("--mode", choices=("live",), default="live")
    dm_register.add_argument("--model", default=decisionmodels_keys.MODEL,
                             help="permitted model ID, or '*' to opt in to any model on the EU inference endpoint")
    dm_register.add_argument("--spend-limit-usd", required=True, help="maximum future provider spend; no calls are activated by enrollment")
    dm_revoke = commands.add_parser(
        "decisionmodels-revoke", help="revoke a Decision Models enrollment",
    )
    _common_arguments(dm_revoke)
    dm_revoke.add_argument("--mode", choices=("pilot", "live"), default="live")
    dm_revoke.add_argument("--submission-id", required=True)
    dm_statement = commands.add_parser(
        "decisionmodels-statement", help="show Decision Models enrollment status without ciphertext",
    )
    _common_arguments(dm_statement)
    dm_statement.add_argument("--mode", choices=("pilot", "live"), default="live")
    return parser


def _keypair(args):
    if args.hotkey_uri:
        from bittensor_wallet import Keypair

        return Keypair.create_from_uri(args.hotkey_uri)
    from bittensor_wallet import Wallet

    wallet_arguments = {
        "name": args.wallet_name or "default",
        "hotkey": args.hotkey_name or "default",
    }
    if args.wallet_path:
        wallet_arguments["path"] = args.wallet_path
    return Wallet(**wallet_arguments).hotkey


def submit_source(args) -> int:
    try:
        credentials = submission_credentials_from_environment()
        result = submit_agent_source(
            source_dir=args.source,
            api_base_url=args.api_base_url,
            keypair=_keypair(args),
            credentials=credentials,
        )
    except MinerSubmissionError as exc:
        forbidden = credentials.values() if "credentials" in locals() else ()
        print(
            "submission failed: %s" % exc.format_for_cli(forbidden_values=forbidden),
            file=sys.stderr,
        )
        return 2
    print(json.dumps(dict(result), sort_keys=True))
    return 0


def interactive(args) -> int:
    if sys.stdin.isatty() and sys.stdout.isatty():
        from lab_arena import miner_menu

        return miner_menu.main(args, _keypair)
    print(
        "View comparison terms with leadpoet collection-terms, or use "
        "leadpoet collection-terms --task-scope synthetic_corrections for corrections.\n"
        "To enroll, see leadpoet collection-register --help and "
        "https://github.com/leadpoet/leadpoet/blob/main/docs/locked-collection.md#enrollment",
        file=sys.stderr,
    )
    args.command = "collection-terms"
    return collection_cli.run(args, _keypair)


def retry_credits(args) -> int:
    try:
        result = retry_credit_failures(
            round_id=args.round_id, submission_id=args.submission_id,
            api_base_url=args.api_base_url, keypair=_keypair(args),
        )
    except MinerSubmissionError as exc:
        print("credit retry failed: %s" % exc.format_for_cli(), file=sys.stderr)
        return 2
    print(json.dumps(dict(result), sort_keys=True))
    return 0 if result["status"] in {"queued", "replayed"} else 2


def main(argv=None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if not argv or (argv[0].startswith("-") and argv[0] not in ("-h", "--help")):
        argv = ["interactive", *argv]  # the menu, with any wallet options
    if argv[0] == "glimmer":
        from tools.miner_training import participant
        return participant.main(argv[1:], prog="leadpoet glimmer")
    args = build_parser().parse_args(argv)
    public_gateway = args.api_base_url.strip().lower().rstrip("/") in {PUBLIC_GATEWAY, PUBLIC_GATEWAY + ":443"}
    if public_gateway and args.command in {"submit-model", "submit-source", "retry-credit-failures"}:
        print(
            "Public champion submission commands are retired. Run leadpoet collection-terms to join collection.",
            file=sys.stderr,
        )
        return 2
    if args.command.startswith("collection-"):
        try:
            return collection_cli.run(args, _keypair)
        except KeyboardInterrupt:
            return 130
    if args.command in {"submit-model", "submit-source"}:
        return submit_source(args)
    if args.command == "interactive":
        return interactive(args)
    if args.command == "retry-credit-failures":
        return retry_credits(args)
    if args.command == "review":
        try:
            result = read_submission_review(
                round_id=args.round_id, submission_id=args.submission_id,
                api_base_url=args.api_base_url, keypair=_keypair(args),
            )
        except MinerSubmissionError as exc:
            print("review unavailable: %s" % exc.format_for_cli(), file=sys.stderr)
            return 2
        print(json.dumps(dict(result), sort_keys=True))
        return 0
    if args.command.startswith("decisionmodels-"):
        from lab_arena import decisionmodels_cli

        try:
            keypair = collection_cli._signing_key(args, _keypair)
        except (MinerSubmissionError, ValueError):
            print(collection_cli._ERROR_GUIDANCE["collection_hotkey_unavailable"], file=sys.stderr)
            return 2
        except KeyboardInterrupt:
            return 130
        command = {
            "decisionmodels-register": decisionmodels_cli.register,
            "decisionmodels-revoke": decisionmodels_cli.revoke,
            "decisionmodels-statement": decisionmodels_cli.statement,
        }[args.command]
        return command(args, keypair)
    return 2
