"""Free ownership preflight for an existing signed standing registration. Cannot enroll or dispatch."""
import argparse
import getpass
import json
import os
from pathlib import Path

from lab_arena import chain, collection_intake, contracts
from lab_arena.lead_orders.vault_client import VaultClient
from lead_order_vault import envelope, trust
from scripts.collection_review import read_file


def registration(document):
    """Check identity at signing time. This is an ownership check, never a live spending authorization."""
    collection_intake.register_signatures()
    signed = contracts.validate_signed_request(
        document, expected_scope=collection_intake.SCOPE["register"], expected_round_id=collection_intake.scope_id("live"),
        now=document["timestamp"], verify_signature=chain.wallet_signature_verifier,
    )
    collection_intake.standing_limit(signed["body"])
    return signed


def seal_funding(signed, identity, read_secret, *, paid=False):
    consent = contracts.document_hash(signed)
    keys = {"openrouter_api_key": read_secret("OpenRouter runtime key: "),
            "openrouter_management_key": read_secret("OpenRouter ownership-check key: ")}
    if contracts.document_hash(keys) != signed["body"]["credentials_sha256"]:
        raise ValueError("keys differ from signed enrollment")
    sealed = {"provider": "openrouter"}
    for field, kind, secret in (("envelope", "paid" if paid else "runtime", keys["openrouter_api_key"]),
                                ("management_envelope", "management", keys["openrouter_management_key"])):
        header = envelope.Header("openrouter", envelope.standing_purpose(kind, consent), signed["hotkey"],
                                 identity["encryption"]["public_key"])
        sealed[field] = envelope.seal(secret, header)
    return sealed


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    for name in ("seal", "check"):
        command = commands.add_parser(name)
        command.add_argument("--registration", required=True, type=Path)
        command.add_argument("--paid-standing",action="store_true",help="explicitly bind a new envelope to metered standing use")
        if name == "check":
            command.add_argument("--sealed", required=True, type=Path)
    args = parser.parse_args(argv)
    signed = registration(json.loads(read_file(args.registration, maximum=32768)))
    deployment = trust.load_deployment()
    if args.action == "seal":
        identity, _ = trust.connect(deployment)
        trust.on_chain(deployment, identity, trust.BASE_RPC)
        result = seal_funding(signed, identity, getpass.getpass,paid=args.paid_standing)
    else:
        sealed = json.loads(read_file(args.sealed, maximum=16384))
        if set(sealed) != {"provider", "envelope", "management_envelope"} or sealed["provider"] != "openrouter":
            raise ValueError("expected sealed standing OpenRouter ownership check")
        client = VaultClient(deployment, os.environ["LEAD_ORDER_VAULT_CALLER_TOKEN"])
        result = client.check(**sealed, standing_consent=signed,standing_paid=args.paid_standing)
        if result.get("provider") != "openrouter" or result.get("miner_hotkey") != signed["hotkey"]:
            raise ValueError("vault returned a different funding identity")
    print(json.dumps(result))


if __name__ == "__main__":
    main()
