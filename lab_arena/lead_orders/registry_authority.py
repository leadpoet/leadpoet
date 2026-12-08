"""Freshness authority outside Phala, on the same gateway that owns reservations."""
import hashlib
import hmac
import json
import os
from pathlib import Path
import re
import time

from lead_order_vault import endpoint_registry as registry, envelope


def policy_path(purpose):
    directory = Path(os.environ["LEADPOET_TOOL_REGISTRY_DIR"])
    if not directory.is_absolute() or not re.fullmatch(registry.PREFIX + "[0-9a-f]{64}", purpose):
        raise ValueError("registry_scope_invalid")
    return directory / (purpose.removeprefix(registry.PREFIX) + ".json")


def load(purpose, *, historical=False):
    with policy_path(purpose).open("rb") as stream:
        raw = stream.read(131073)
    if len(raw) > 131072:
        raise ValueError("registry_oversize")
    doc = json.loads(raw)
    scope = registry.verify(doc, now=doc["policy"]["issued_at"] if historical else time.time())
    if registry.purpose(scope) != purpose:
        raise ValueError("registry_scope_invalid")
    return doc


def confirm(claim, caller):
    token = os.environ.get("LEAD_ORDER_VAULT_CALLER_TOKEN", "")
    if (os.environ.get("LAB_ARENA_STANDING_VAULT") != "1"
            or len(token) < 32 or not isinstance(caller, str) or not isinstance(claim, dict)
            or set(claim) != {"scope", "digest", "nonce", "install"}
            or not hmac.compare_digest(envelope.registry_mac(token.encode(), claim), caller)):
        raise ValueError("registry_unauthorized")
    policy = load(claim["scope"])["policy"]
    if (not policy["routes"] and claim["install"] is not True) or hashlib.sha256(registry.signing_bytes(policy)).hexdigest() != claim["digest"]:
        raise ValueError("registry_inactive")
    return claim
