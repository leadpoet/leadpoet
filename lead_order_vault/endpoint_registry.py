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

from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey

from .envelope import canonical
from .tools import HOSTS, TOOLS, Tool, shape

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
    _require(isinstance(keys, list) and len(keys) == 2 and all(_hex(k, 64) for k in keys) and keys[0] < keys[1])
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
    return b"leadpoet.tool-routes.v1\0" + canonical(policy)


def verify(document, *, now):
    _require(isinstance(document, dict) and set(document) == {"policy", "signatures"})
    policy, signatures = document["policy"], document["signatures"]
    message = signing_bytes(policy)
    _require(policy["issued_at"] <= now < policy["expires_at"])
    _require(isinstance(signatures, list) and len(signatures) == 2 and all(_hex(s, 128) for s in signatures))
    try:
        for key, signature in zip(policy["scope"]["signers"], signatures):
            Ed25519PublicKey.from_public_bytes(bytes.fromhex(key)).verify(bytes.fromhex(signature), message)
    except InvalidSignature:
        raise ValueError("registry_signature_invalid") from None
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
