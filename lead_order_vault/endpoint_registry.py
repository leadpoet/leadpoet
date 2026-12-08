"""Two-party route delegation for explicitly scoped data-tool keys only.

The encrypted header commits to the entire authority and vendor, never a
gateway-selected keyring. Route changes do not change that trust boundary.
"""
from __future__ import annotations

import hashlib
import ipaddress
import re
import socket
import sqlite3
from contextlib import closing

from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric import ec

from . import chain

from .envelope import canonical
from .tools import HOSTS, TOOLS, Tool, shape

# Measured alongside the vault. Never select a Safe or its owners from a request.
SAFE = "0x1cdeb07437b4abe4c5d7714641f6d3b319f37aa1"
SAFE_OWNERS = ("0x3b8aebe8338d950d8871e7a198beeb1e9c6726d5", "0xc9db444e7dd9a89dc88b96b9ba619067c4c7c97b")
APP = "0xce60d7b49d8871a2a1277fc5835704434145bb15"
PREFIX = "registry-v1:"
MAX_TTL = 365 * 86400
_AUTH = {"bearer": ("authorization", "Bearer "), "x-key": ("x-key", ""), "x-api-key": ("x-api-key", "")}
_RESERVED = {"openrouter", "deepline", "decisionmodels"}
_HOST = re.compile(r"(?:[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?\.)+[a-z]{2,63}")
_PATH = re.compile(r"(?:/[A-Za-z0-9_~-]{1,80}){1,12}")
_ADMIN = re.compile(r"(?:^|[/_-])(?:admins?|accounts?|billing|keys?|api[-_]?keys?|tokens?|oauth|"
                    r"secrets?|payments?|credits?|topups?|webhooks?|callbacks?|jobs?|queues?|"
                    r"monitors?|plays?|workspaces?|users?|settings|permissions|management)(?:$|[/_-])", re.I)


def _require(valid):
    if not valid:
        raise ValueError("registry_invalid")


def _hex(value, length):
    return isinstance(value, str) and len(value) == length and re.fullmatch("[a-f0-9]+", value)


def validate_tool(scope, provider, tool):
    _require(scope["provider"] == provider and scope["host"] == tool.host and
             tool.query_param is None and _AUTH.get(scope["auth"]) == (tool.header, tool.scheme))


def purpose(scope: dict) -> str:
    _require(isinstance(scope, dict) and set(scope) == {"provider", "host", "auth", "signers"})
    name, host, auth, keys = (scope[k] for k in ("provider", "host", "auth", "signers"))
    _require(isinstance(name, str) and re.fullmatch("[a-z][a-z0-9_]{1,39}", name) and name not in _RESERVED)
    _require(isinstance(host, str) and len(host) <= 253 and _HOST.fullmatch(host)
             and not host.endswith((".localhost", ".local", ".internal", ".onion"))
             and host not in {"api.decisionmodels.io", "openrouter.ai", "code.deepline.com"}
             and HOSTS.get(host, name) == name)
    _require(isinstance(auth, str) and auth in _AUTH)
    if name in TOOLS:
        validate_tool(scope, name, TOOLS[name])
    _require(isinstance(keys, list) and len(keys) == 2 and all(isinstance(k, str) and re.fullmatch("0x[0-9a-f]{40}", k) for k in keys) and keys[0] < keys[1])
    return PREFIX + hashlib.sha256(b"leadpoet.tool-scope.v1\0" + canonical(scope)).hexdigest()


def signing_bytes(policy: dict) -> bytes:
    _require(isinstance(policy, dict) and set(policy) == {"scope", "version", "issued_at", "expires_at", "routes"})
    purpose(policy["scope"])
    version, start, end, routes = (policy[k] for k in ("version", "issued_at", "expires_at", "routes"))
    _require(all(type(n) is int and 0 < n < 2**63 for n in (version, start, end)) and 0 < end-start <= MAX_TTL)
    _require(isinstance(routes, list) and len(routes) <= 64)
    seen = set()
    for route in routes:
        _require(isinstance(route, dict) and set(route) in ({"method", "path"}, {"method", "path", "query"}))
        method, path = route["method"], route["path"]
        _require(method in ("GET", "POST") and isinstance(path, str) and _PATH.fullmatch(path)
                 and not _ADMIN.search(path) and (method, path) not in seen)
        if "query" in route:
            names = route["query"]
            _require(method == "GET" and isinstance(names, list) and 1 <= len(names) <= 16
                     and all(isinstance(n, str) and re.fullmatch("[a-z][a-z0-9_]{0,31}", n)
                             and not _ADMIN.search(n) and n not in ("url", "redirect", "authorization", "auth", "method")
                             for n in names) and names == sorted(set(names)))
        seen.add((method, path))
    return (b"Leadpoet tool routes v1 | Base 8453 | Phala " + APP.encode("ascii")
            + b" | Safe " + SAFE.encode("ascii") + b" | " + canonical(policy))


def safe_domain():
    keccak = chain.keccak256
    return keccak(keccak(b"EIP712Domain(uint256 chainId,address verifyingContract)")
                  + (8453).to_bytes(32, "big") + bytes.fromhex(SAFE[2:]).rjust(32, b"\0"))


def _personal_hash(message):
    return chain.keccak256(b"\x19Ethereum Signed Message:\n" + str(len(message)).encode("ascii") + message)


def safe_message_hash(policy):
    """Safe v1.5 personal_sign wraps the EIP-191 digest as SafeMessage(bytes)."""
    keccak = chain.keccak256
    message = _personal_hash(signing_bytes(policy))
    struct_hash = keccak(keccak(b"SafeMessage(bytes message)") + keccak(message))
    return keccak(b"\x19\x01" + safe_domain() + struct_hash)


def _recover_owner(digest, signature):
    _require(_hex(signature, 130))
    raw = bytes.fromhex(signature)
    _require(raw[-1] in (27, 28, 31, 32))
    if raw[-1] in (31, 32):  # Safe encodes eth_sign as v + 4.
        digest = _personal_hash(digest)
        raw = raw[:-1] + bytes([raw[-1] - 4])
    _require(0 < int.from_bytes(raw[32:64], "big") <= chain._N // 2)
    compressed = chain.recover(digest, raw)
    chain.verify(compressed, digest, raw)
    key = ec.EllipticCurvePublicKey.from_encoded_point(ec.SECP256K1(), compressed)
    point = key.public_bytes(serialization.Encoding.X962, serialization.PublicFormat.UncompressedPoint)
    return "0x" + chain.keccak256(point[1:])[-20:].hex()


def signer(policy, signature):
    return _recover_owner(safe_message_hash(policy), signature)


def verify(document, *, now):
    _require(isinstance(document, dict) and set(document) == {"policy", "signatures"})
    policy, signatures = document["policy"], document["signatures"]
    digest = safe_message_hash(policy)
    _require(policy["issued_at"] <= now < policy["expires_at"])
    _require(isinstance(signatures, list) and len(signatures) == 2)
    _require([_recover_owner(digest, sig) for sig in signatures] == policy["scope"]["signers"])
    return policy["scope"]


def tool_for(policy, method, path, query):
    scope = policy["scope"]
    rule = next((r for r in policy["routes"] if (method, path) == (r["method"], r["path"])), None)
    _require(rule is not None)
    if query:
        names = [pair.partition("=")[0] for pair in query.split("&")]
        _require(len(set(names)) == len(names) and set(names) <= set(rule.get("query", ())))
    route = shape(method, re.escape(path), query=method == "GET")
    _require(route(method, path, query))
    return Tool(scope["host"], route, *_AUTH[scope["auth"]])


def advance(database, scope_id, version, digest):
    """Atomically reject older or conflicting signed policies across restarts."""
    try:
        with closing(sqlite3.connect(database, timeout=2)) as db, db:
            db.execute("BEGIN IMMEDIATE")
            db.execute("CREATE TABLE IF NOT EXISTS policies "
                       "(scope TEXT PRIMARY KEY, version INTEGER NOT NULL, digest TEXT NOT NULL)")
            previous = db.execute("SELECT version, digest FROM policies WHERE scope=?", (scope_id,)).fetchone()
            if previous:
                if previous == (version, digest):
                    return
                if previous[0] >= version:
                    raise ValueError("registry_rollback")
            db.execute("INSERT OR REPLACE INTO policies VALUES (?,?,?)", (scope_id, version, digest))
    except sqlite3.Error:
        raise ValueError("registry_storage_unavailable") from None


def public_connection(address, timeout, source_address=None):
    """Connect to the checked numeric address, keeping the hostname for TLS."""
    host, port = address
    for family, kind, proto, _, sockaddr in socket.getaddrinfo(host, port, socket.AF_INET, socket.SOCK_STREAM):
        ip = ipaddress.ip_address(sockaddr[0])
        if not ip.is_global or ip.is_multicast or ip.is_reserved:
            raise OSError("registry_address_denied")
        sock = socket.socket(family, kind, proto)
        try:
            sock.settimeout(timeout)
            sock.connect(sockaddr)
            return sock
        except OSError:
            sock.close()
    raise OSError("registry_unreachable")
