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

from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from lead_order_vault.endpoint_registry import PREFIX, purpose, signing_bytes, verify


def _read(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def _write(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(value, stream, sort_keys=True, indent=2)
        stream.write("\n")


def _private_key(path: Path):
    if path.is_symlink() or not path.is_file() or (os.name != "nt" and path.stat().st_mode & 0o077):
        raise SystemExit("private key must be owner-readable only")
    try:
        return serialization.load_pem_private_key(path.read_bytes(), password=None)
    except (OSError, ValueError, TypeError) as exc:
        raise SystemExit("private key could not be loaded") from exc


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
            "signers": sorted(args.signer),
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


def _cmd_prepare(args) -> None:
    policy = _policy(args)
    signing_bytes(policy)
    _write(args.output, policy)


def _cmd_sign(args) -> None:
    policy, signatures = _load_policy(args.input)
    from lead_order_vault.tools import TOOLS
    normalized = signing_bytes(policy)
    if policy["routes"] and policy["scope"]["provider"] not in TOOLS:
        raise SystemExit("add the provider to the gateway tool catalog before signing")
    key = _private_key(args.private_key)
    if not isinstance(key, Ed25519PrivateKey):
        raise SystemExit("private key must be Ed25519")
    public = key.public_key().public_bytes(serialization.Encoding.Raw, serialization.PublicFormat.Raw).hex()
    signers = policy["scope"]["signers"]
    if public not in signers:
        raise SystemExit("signer is not authorized by this policy")
    if len(signatures) >= 2:
        raise SystemExit("a policy requires exactly two signatures")
    signature = key.sign(normalized).hex()
    if len(signatures) == 1:
        # Intermediate documents intentionally carry no signer metadata. The
        # policy's sorted signer order lets the second operator fill the
        # missing slot without changing the final document schema.
        if public == signers[0]:
            signatures = [signature, signatures[0]]
        else:
            signatures = [signatures[0], signature]
    else:
        signatures = [signature]
    document = {"policy": policy, "signatures": signatures}
    # Verify only once both signatures exist. A one-signature intermediate is
    # useful for handoff but is intentionally not accepted by the vault.
    if len(signatures) == 2:
        verify(document, now=policy["issued_at"])
    _write(args.output, document)


def _cmd_combine(args) -> None:
    policy = _read(args.policy)
    signatures = []
    for path in args.signature:
        value = _read(path)
        if isinstance(value, str):
            signatures.append(value)
        elif isinstance(value, list):
            signatures.extend(value)
        elif isinstance(value, dict) and set(value) == {"policy", "signatures"}:
            if value["policy"] != policy:
                raise SystemExit("signature policy differs")
            signatures.extend(value["signatures"])
        else:
            raise SystemExit("signature file is not a signature or signed document")
    document = {"policy": policy, "signatures": signatures}
    try:
        verify(document, now=args.now)
    except ValueError:
        signatures.reverse()
        verify(document, now=args.now)
    _write(args.output, document)


def _cmd_verify(args) -> None:
    scope = verify(_read(args.input), now=args.now)
    print(json.dumps(scope, sort_keys=True))


def _cmd_install(args):
    # Run on the gateway. The signing machines need neither the caller token nor
    # the live transport dependencies.
    import fcntl  # Install only on the Linux gateway.
    from lab_arena.lead_orders.registry_authority import load, policy_path
    from lead_order_vault import trust
    from lab_arena.lead_orders.vault_client import VaultClient, VaultUnavailable

    document = _read(args.input)
    scope = verify(document, now=time.time())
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
    prepare.add_argument("--signer", action="append", required=True)
    prepare.add_argument("--route", nargs=2, metavar=("METHOD", "PATH"), action="append", default=[])
    prepare.add_argument("--query", nargs=2, metavar=("PATH", "FIELD"), action="append", default=[], help="allow one GET query field")
    prepare.add_argument("--version", type=int, default=1)
    prepare.add_argument("--issued-at", type=int)
    prepare.add_argument("--expires-at", type=int)
    prepare.add_argument("--output", type=Path, required=True)
    prepare.set_defaults(func=_cmd_prepare)

    sign = sub.add_parser("sign", help="add one operator signature")
    sign.add_argument("--input", type=Path, required=True)
    sign.add_argument("--private-key", type=Path, required=True)
    sign.add_argument("--output", type=Path, required=True)
    sign.set_defaults(func=_cmd_sign)

    combine = sub.add_parser("combine", help="combine two signature files and verify")
    combine.add_argument("--policy", type=Path, required=True)
    combine.add_argument("--signature", type=Path, action="append", required=True)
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
