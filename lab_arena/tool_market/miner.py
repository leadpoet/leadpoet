"""Miner CLI for listing a sealed tool-market key.

The endpoint-registry path is deliberately opt-in.  A miner supplies the
scope JSON that was signed into the registry policy; this command validates
that scope against the gateway's expected tool configuration and the sealed
envelope before it sends the signed registration.  The gateway repeats those
checks, and the vault remains the authority for the actual route policy.

Examples::

    python -m lab_arena.tool_market.miner --url https://gateway.example terms
    python -m lab_arena.tool_market.miner --url https://gateway.example register \
        --tool exa --envelope-file exa-envelope.txt --scope-file exa-scope.json \
        --daily-cap-usd 20
"""

from __future__ import annotations

import argparse
from decimal import Decimal, InvalidOperation
import json
import os
from pathlib import Path
import sys
from typing import Any, Mapping, Optional

from lab_arena.tool_market import client
from lab_arena.tool_market.config import PUBLISHED_TERMS
from lead_order_vault import endpoint_registry, envelope, tools as vault_tools
from lead_order_vault.envelope import EnvelopeError


def _read_json(path: Path) -> Mapping[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, ValueError, RecursionError) as error:
        raise ValueError("scope_file_invalid") from error
    if not isinstance(value, dict):
        raise ValueError("scope_file_invalid")
    return value


def _read_envelope(args: argparse.Namespace) -> str:
    if args.envelope is not None:
        value = args.envelope
    else:
        try:
            value = args.envelope_file.read_text(encoding="utf-8").strip()
        except (OSError, UnicodeError) as error:
            raise ValueError("envelope_file_invalid") from error
    if not isinstance(value, str) or not value:
        raise ValueError("envelope_invalid")
    return value


def _daily_cap(value: str) -> int:
    try:
        amount = Decimal(value) * 1_000_000
    except (InvalidOperation, ValueError, TypeError):
        raise ValueError("daily_cap_invalid") from None
    if not amount.is_finite() or amount != int(amount) or not 1 <= amount <= 20_000_000:
        raise ValueError("daily_cap_invalid")
    return int(amount)


def registration_body(*, tool: str, sealed: str, scope: Optional[Mapping[str, Any]], daily_cap_microusd: int) -> dict:
    """Build and locally validate the exact miner registration body.

    ``scope`` is required for a registry envelope and forbidden for an
    ordinary measured-vault runtime envelope.  The function is kept separate
    from HTTP signing so miners can review or persist the body before sending.
    """

    try:
        header, _ = envelope.read_header(sealed)
    except EnvelopeError:
        raise ValueError("envelope_invalid") from None
    expected = vault_tools.TOOLS.get(tool)
    if expected is None:
        raise ValueError("tool_unavailable")
    registry_envelope = isinstance(header.purpose, str) and header.purpose.startswith(endpoint_registry.PREFIX)
    if registry_envelope:
        if not isinstance(scope, Mapping):
            raise ValueError("scope_required")
        try:
            expected_purpose = endpoint_registry.purpose(dict(scope))
            endpoint_registry.validate_tool(dict(scope), header.provider, expected)
        except (ValueError, KeyError, TypeError):
            raise ValueError("scope_invalid") from None
        if header.provider != tool or header.purpose != expected_purpose:
            raise ValueError("envelope_mismatch")
        body = {"tool": tool, "envelope": sealed, "daily_cap_microusd": daily_cap_microusd,
                "attestation": _attestation(), "scope": dict(scope)}
    else:
        if scope is not None or header.provider != tool or header.purpose != "runtime":
            raise ValueError("envelope_mismatch")
        body = {"tool": tool, "envelope": sealed, "daily_cap_microusd": daily_cap_microusd,
                "attestation": _attestation()}
    return body


def _attestation() -> str:
    # Importing this constant avoids duplicating the signed statement in two
    # miner-facing paths and keeps the server's version as the source of truth.
    from lab_arena.tool_market.market import ATTESTATION

    return ATTESTATION


def _keypair(args: argparse.Namespace) -> Any:
    return client._keypair(args)


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(prog="subnet71-miner", description=__doc__.split("\n")[0])
    parser.add_argument("--url", default=os.environ.get("SUBNET71_URL", ""))
    parser.add_argument("--wallet-name", default="default")
    parser.add_argument("--hotkey-name", default="default")
    parser.add_argument("--hotkey-uri", default="", help="for tests, such as //Alice")
    commands = parser.add_subparsers(dest="command", required=True)
    terms = commands.add_parser("terms", help="accept the current miner terms")
    terms.set_defaults()
    register = commands.add_parser("register", help="list one sealed vendor key")
    register.add_argument("--tool", required=True)
    source = register.add_mutually_exclusive_group(required=True)
    source.add_argument("--envelope")
    source.add_argument("--envelope-file", type=Path)
    register.add_argument("--scope-file", type=Path,
                          help="signed endpoint scope JSON; required for registry-v1 envelopes")
    cap = register.add_mutually_exclusive_group(required=True)
    cap.add_argument("--daily-cap-usd")
    cap.add_argument("--daily-cap-microusd", type=int)
    args = parser.parse_args(argv)
    if not args.url:
        parser.error("set SUBNET71_URL or --url")
    try:
        pair = _keypair(args)
        gateway = client.Client(args.url, keypair=pair)
        if args.command == "terms":
            version, digest = list(PUBLISHED_TERMS.items())[-1]
            answer = gateway.request("POST", "/tool-market/terms",
                                     {"role": "miner", "terms_version": version, "terms_sha256": digest},
                                     proof=True)
        else:
            sealed = _read_envelope(args)
            scope = _read_json(args.scope_file) if args.scope_file is not None else None
            cap_microusd = args.daily_cap_microusd if args.daily_cap_microusd is not None else _daily_cap(args.daily_cap_usd)
            if isinstance(cap_microusd, bool) or not isinstance(cap_microusd, int) or not 1 <= cap_microusd <= 20_000_000:
                raise ValueError("daily_cap_invalid")
            body = registration_body(tool=args.tool, sealed=sealed, scope=scope,
                                     daily_cap_microusd=cap_microusd)
            answer = gateway.request("POST", "/tool-market/keys", body, proof=True)
    except (ValueError, OSError) as error:
        print("error: %s" % error, file=sys.stderr)
        return 2
    print(json.dumps(answer, indent=2))
    return 1 if "error" in answer else 0


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = ["main", "registration_body"]
