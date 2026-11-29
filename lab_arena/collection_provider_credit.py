"""Zero-cost provider metadata used only for ranking signed standing grants."""

from collections.abc import Mapping
from datetime import datetime, timezone
from lead_order_vault.standing_credit import owner as _owner, proof as credit_proof

from lab_arena.credentials import CredentialError, OPENROUTER_CURRENT_KEY_URL

CREDITS_URL = "https://openrouter.ai/api/v1/credits"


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
        return credit_proof(info, wallet, started)
    except (CredentialError, KeyError, TypeError, ValueError, ArithmeticError):
        return None
