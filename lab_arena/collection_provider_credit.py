"""Zero-cost provider metadata used only for ranking signed standing grants."""

import hashlib
from collections.abc import Mapping
from datetime import datetime, timezone
from decimal import Decimal, ROUND_FLOOR

from lab_arena.credentials import CredentialError, OPENROUTER_CURRENT_KEY_URL

CREDITS_URL = "https://openrouter.ai/api/v1/credits"


def _dollars(value):
    if isinstance(value, bool) or not isinstance(value, (str, int, float, Decimal)):
        raise ValueError("invalid credit value")
    result = Decimal(str(value))
    if not result.is_finite() or abs(result) > 1_000_000_000:
        raise ValueError("invalid credit value")
    return result


def _micros(value):
    return int(
        (max(value, Decimal(0)) * 1_000_000).to_integral_value(rounding=ROUND_FLOOR)
    )


def _owner(info):
    if not isinstance(info, Mapping):
        return None
    org = info["organization_id"]
    owner = org if org is not None else info["creator_user_id"]
    if not isinstance(owner, str) or not owner or len(owner) > 256:
        return None
    return hashlib.sha256(
        (("org:" if org is not None else "user:") + owner).encode()
    ).hexdigest()


def observe(manager, runtime, *, management=None):
    """Retain only a hashed billing owner and money values. Never request inference."""
    started = datetime.now(timezone.utc).isoformat()
    try:
        info = manager._probe(
            OPENROUTER_CURRENT_KEY_URL, runtime, "credit_access_unavailable"
        )["data"]
        if (
            not isinstance(info, Mapping)
            or info.get("is_management_key") is not False
            or info.get("disabled") is True
        ):
            return None
        # A personal owner's ID and an organization ID occupy distinct namespaces.
        # Without an explicit billing scope, do not infer one from an SN71 wallet or balance.
        digest = _owner(info)
        if digest is None:
            return None
        try:
            wallet = manager._probe(CREDITS_URL, runtime, "credit_access_unavailable")[
                "data"
            ]
        except CredentialError as exc:
            if exc.code != "credit_access_unavailable" or not management:
                return None
            # Only during authenticated enrollment. Its management credential has
            # already proved ownership of this exact runtime key and is never retained.
            management_info = manager._probe(
                OPENROUTER_CURRENT_KEY_URL, management, "credit_access_unavailable"
            )["data"]
            if _owner(management_info) != digest:
                return None
            wallet = manager._probe(
                CREDITS_URL, management, "credit_access_unavailable"
            )["data"]
        # No finite limit is different from a missing response field.
        cap = info["limit_remaining"]
        if cap is None and info.get("limit") is not None:
            return None
        caps = [] if cap is None else [_dollars(cap)]
        shared_caps = []
        budgets = info.get("budgets", [])
        if not isinstance(budgets, list):
            return None
        effective = info.get("effective_budget")
        for budget in budgets + ([effective] if effective is not None else []):
            if not isinstance(budget, Mapping):
                return None
            remaining = budget.get("remaining_usd")
            if remaining is None:
                if budget.get("limit_usd") is not None:
                    return None
                continue
            target = (
                caps
                if budget.get("scope") in ("key", "key_limit", "workspace_default_key")
                else shared_caps
            )
            target.append(_dollars(remaining))
        credits, usage = _dollars(wallet["total_credits"]), _dollars(
            wallet["total_usage"]
        )
        if usage < 0 or credits < 0:
            return None
        return {
            "account": digest,
            "account_room": _micros(credits - usage),
            "key_room": _micros(min(caps)) if caps else None,
            "shared_room": _micros(min(shared_caps)) if shared_caps else None,
            "observed_at": started,
        }
    except (CredentialError, KeyError, TypeError, ValueError, ArithmeticError):
        return None
