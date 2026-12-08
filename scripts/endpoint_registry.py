#!/usr/bin/env python3
"""Prepare and sign a two-operator endpoint registry document."""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from lead_order_vault import endpoint_registry as reg
from lead_order_vault.endpoint_registry import PREFIX, purpose, signing_bytes, verify


def _read(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def _write(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(value, stream, sort_keys=True, indent=2)
        stream.write("\n")


def _policy(args) -> dict:
    issued = int(args.issued_at if args.issued_at is not None else time.time())
    expires = int(args.expires_at if args.expires_at is not None else issued + 90 * 24 * 60 * 60)
    query_fields = {}
    for path, field in args.query:
        query_fields.setdefault(path, []).append(field)
    routes = []
    for method, path in args.route:
        route = {"method": method, "path": path}
        if path in query_fields:
            route["query"] = sorted(query_fields[path])
        routes.append(route)
    if set(query_fields) - {path for _, path in args.route}:
        raise SystemExit("query path must be declared by a route")
    return {
        "scope": {
            "provider": args.provider,
            "host": args.host,
            "auth": args.auth,
            "signers": list(reg.SAFE_OWNERS),
        },
        "version": args.version,
        "issued_at": issued,
        "expires_at": expires,
        "routes": routes,
    }


def _load_policy(path: Path) -> tuple[dict, list[str]]:
    value = _read(path)
    if isinstance(value, dict) and set(value) == {"policy", "signatures"}:
        return value["policy"], list(value["signatures"])
    return value, []


def _validate_safe_scope(policy: dict) -> None:
    scope = policy.get("scope") if isinstance(policy, dict) else None
    if not isinstance(scope, dict) or tuple(scope.get("signers", ())) != reg.SAFE_OWNERS:
        raise SystemExit("policy Safe owners are not pinned")


def _validate_catalog(policy: dict) -> None:
    _validate_safe_scope(policy)
    signing_bytes(policy)
    from lead_order_vault.tools import TOOLS
    if policy["routes"] and policy["scope"]["provider"] not in TOOLS:
        raise SystemExit("add the provider to the gateway tool catalog before signing")


def _cmd_prepare(args) -> None:
    policy = _policy(args)
    _validate_catalog(policy)
    _write(args.output, policy)


def _cmd_message(args) -> None:
    policy, signatures = _load_policy(args.input)
    if signatures:
        raise SystemExit("message input must be an unsigned policy")
    _validate_catalog(policy)
    sys.stdout.write(signing_bytes(policy).decode("ascii"))


def _signature_parts(value: str) -> list[str]:
    if not isinstance(value, str):
        raise SystemExit("signature must be hexadecimal")
    value = value.removeprefix("0x")
    if len(value) == 260:
        parts = [value[:130], value[130:]]
    elif len(value) == 130:
        parts = [value]
    else:
        raise SystemExit("signature must be one or two 65-byte hexadecimal signatures")
    if any(not all(char in "0123456789abcdefABCDEF" for char in part) for part in parts):
        raise SystemExit("signature must be hexadecimal")
    return [part.lower() for part in parts]


def _cmd_combine(args) -> None:
    policy = _read(args.policy)
    _validate_catalog(policy)
    signatures = [signature for value in args.signature for signature in _signature_parts(value)]
    if len(signatures) != 2:
        raise SystemExit("a policy requires exactly two signatures")
    by_owner = {}
    try:
        for signature in signatures:
            owner = reg.signer(policy, signature).lower()
            if owner in by_owner:
                raise SystemExit("duplicate Safe owner signature")
            by_owner[owner] = signature
        ordered = [by_owner[owner.lower()] for owner in reg.SAFE_OWNERS]
    except (KeyError, ValueError, TypeError) as exc:
        raise SystemExit("signature is not from an authorized Safe owner") from exc
    document = {"policy": policy, "signatures": ordered}
    verify(document, now=args.now)
    _write(args.output, document)


def _cmd_verify(args) -> None:
    document = _read(args.input)
    _validate_safe_scope(document.get("policy") if isinstance(document, dict) else None)
    scope = verify(document, now=args.now)
    print(json.dumps(scope, sort_keys=True))


def _cmd_install(args):
    # Run on the gateway. The signing machines need neither the caller token nor
    # the live transport dependencies.
    import fcntl  # Install only on the Linux gateway.
    from lab_arena.lead_orders.registry_authority import check_safe, load, policy_path
    from lead_order_vault import trust
    from lab_arena.lead_orders.vault_client import VaultClient, VaultUnavailable

    document = _read(args.input)
    scope = verify(document, now=time.time())
    _validate_catalog(document["policy"])
    check_safe(scope, trust.BASE_RPC)
    directory = Path(os.environ["LEADPOET_TOOL_REGISTRY_DIR"])
    if not directory.is_absolute() or not directory.is_dir():
        raise SystemExit("configure an absolute registry directory")
    destination = policy_path(purpose(scope))
    vault = VaultClient(trust.load_deployment(), os.environ["LEAD_ORDER_VAULT_CALLER_TOKEN"])
    raw = json.dumps(document, separators=(",", ":")).encode()
    if len(raw) > 131072:
        raise ValueError("registry_oversize")
    stream = tempfile.NamedTemporaryFile(dir=directory, delete=False)
    temp = Path(stream.name)
    try:
        with stream:
            # The setgid policy directory grants read access to both gateway services.
            os.fchmod(stream.fileno(), 0o640)
            stream.write(raw)
            stream.flush()
            os.fsync(stream.fileno())
        with destination.with_suffix(".lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            try:
                previous = load(purpose(scope), historical=True)
            except FileNotFoundError:
                previous = None
            if previous and previous != document and previous["policy"]["version"] >= document["policy"]["version"]:
                raise ValueError("registry_rollback")
            os.replace(temp, destination)
            fd = os.open(directory, os.O_DIRECTORY)
            try:
                os.fsync(fd)
            finally:
                os.close(fd)
            # Publish first. Never restore a revoked grant on an ambiguous ack.
            ack = vault.install_registry(document)
        print(json.dumps(ack, sort_keys=True))
    except VaultUnavailable:
        raise SystemExit("registry installation not confirmed; check the pinned vault and retry the same policy") from None
    finally:
        temp.unlink(missing_ok=True)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    prepare = sub.add_parser("prepare", help="write an unsigned policy")
    prepare.add_argument("--provider", required=True)
    prepare.add_argument("--host", required=True)
    prepare.add_argument("--auth", required=True, choices=("bearer", "x-key", "x-api-key"))
    prepare.add_argument("--route", nargs=2, metavar=("METHOD", "PATH"), action="append", default=[])
    prepare.add_argument("--query", nargs=2, metavar=("PATH", "FIELD"), action="append", default=[], help="allow one GET query field")
    prepare.add_argument("--version", type=int, default=1)
    prepare.add_argument("--issued-at", type=int)
    prepare.add_argument("--expires-at", type=int)
    prepare.add_argument("--output", type=Path, required=True)
    prepare.set_defaults(func=_cmd_prepare)

    message = sub.add_parser("message", help="print the Safe personal-sign message")
    message.add_argument("--input", "--policy", dest="input", type=Path, required=True)
    message.set_defaults(func=_cmd_message)

    combine = sub.add_parser("combine", help="combine two Safe owner signatures and verify")
    combine.add_argument("--policy", type=Path, required=True)
    combine.add_argument("--signature", action="append", required=True)
    combine.add_argument("--now", type=int, default=int(time.time()))
    combine.add_argument("--output", type=Path, required=True)
    combine.set_defaults(func=_cmd_combine)

    checked = sub.add_parser("verify", help="verify a signed policy")
    checked.add_argument("--input", type=Path, required=True)
    checked.add_argument("--now", type=int, default=int(time.time()))
    checked.set_defaults(func=_cmd_verify)
    install = sub.add_parser("install", help="activate on a pinned gateway and vault")
    install.add_argument("--input", type=Path, required=True)
    install.set_defaults(func=_cmd_install)
    args = parser.parse_args(argv)
    try:
        args.func(args)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        raise SystemExit(str(exc)) from exc
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
