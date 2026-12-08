"""Freshness authority outside Phala, on the same gateway that owns reservations."""
import hashlib
import hmac
import json
import os
from functools import lru_cache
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


@lru_cache(maxsize=128)
def _checked_owners(owners, digest, interval):
    # Each new policy gets a fresh Base read. Cache only successful ownership
    # checks, never the active policy, the callback nonce or a revocation.
    from lead_order_vault.trust import BASE_RPC
    check_safe({"signers": owners}, BASE_RPC)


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
    if claim["install"] is True:
        from lead_order_vault.trust import BASE_RPC
        check_safe(policy["scope"], BASE_RPC)
        _checked_owners.cache_clear()
    else:
        _checked_owners(tuple(policy["scope"]["signers"]), claim["digest"], int(time.monotonic() // 300))
    return claim


def check_safe(scope, rpc):
    """Refuse publication after a change of Safe, owners, threshold or domain."""
    from lead_order_vault import chain

    if tuple(scope["signers"]) != registry.SAFE_OWNERS:
        raise ValueError("registry_owners_mismatch")
    block = chain._rpc(rpc, "eth_blockNumber", [])
    if not isinstance(block, str) or not re.fullmatch("0x[0-9a-f]+", block):
        raise ValueError("registry_block_invalid")

    def read(address, method):
        selector = "0x" + chain.keccak256(method.encode("ascii"))[:4].hex()
        return "eth_call", [{"to": address, "data": selector}, block]

    reads = {"chain": ("eth_chainId", []), "owner": read(registry.APP, "owner()"),
             "owners": read(registry.SAFE, "getOwners()"), "threshold": read(registry.SAFE, "getThreshold()"),
             "domain": read(registry.SAFE, "domainSeparator()")}
    replies = chain._batch_results(rpc, reads)

    def word(n):
        return "0x" + format(n, "064x")

    owners = replies["owners"].get("result", "")
    if (replies["chain"].get("result") != hex(8453)
            or replies["owner"].get("result") != word(int(registry.SAFE, 16))
            or replies["threshold"].get("result") != word(2)
            or replies["domain"].get("result") != "0x" + registry.safe_domain().hex()
            or not isinstance(owners, str) or len(owners) != 258
            or owners[:130] != word(32) + word(2)[2:]
            or sorted([owners[130:194], owners[194:]]) != [word(int(a, 16))[2:] for a in registry.SAFE_OWNERS]):
        raise ValueError("registry_safe_changed")
