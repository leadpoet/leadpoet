"""Provider metadata is free, scoped to the billed account and conservative on errors."""

from types import SimpleNamespace
import pytest

from lab_arena.collection_provider_credit import CREDITS_URL, observe
from lab_arena.credentials import CredentialError, OPENROUTER_CURRENT_KEY_URL as KEY


def reader(*, key=None, credits=None, denied=False, management=None):
    identity = {
        "is_management_key": False,
        "organization_id": None,
        "creator_user_id": "personal-1",
        "limit_remaining": None,
        "limit": None,
    }
    info = dict(identity, **(key or {}))
    other = dict(identity, **(management or {}))

    def get(url, token, code):
        if url == KEY:
            return {"data": info if token == "runtime" else other}
        assert url == CREDITS_URL
        if denied and token == "runtime":
            raise CredentialError(code)
        return {
            "data": (
                credits
                if credits is not None
                else {"total_credits": "3.40", "total_usage": "2.0000009"}
            )
        }

    return SimpleNamespace(_probe=get)


def test_separate_wallet_and_key_and_guardrail():
    data = observe(
        reader(
            key={
                "limit": 5,
                "limit_remaining": 3,
                "effective_budget": {"scope": "key", "remaining_usd": 0.5},
            }
        ),
        "runtime",
    )
    assert data["account_room"] == 1_399_999 and data["key_room"] == 500_000
    assert data["account"] != "personal-1" and len(data["account"]) == 64
    assert observe(reader(), "runtime")["key_room"] is None
    assert (
        observe(reader(credits={"total_credits": 0.5, "total_usage": 1}), "runtime")[
            "account_room"
        ]
        == 0
    )


def test_unavailable_is_unknown_and_management_fallback_is_same_account_only():
    assert observe(reader(denied=True), "runtime") is None
    assert (
        observe(reader(denied=True), "runtime", management="management")["account_room"]
        == 1_399_999
    )
    assert (
        observe(
            reader(denied=True, management={"creator_user_id": "wrong-account"}),
            "runtime",
            management="management",
        )
        is None
    )
    assert observe(reader(key={"creator_user_id": None}), "runtime") is None
    assert observe(reader(key={"limit": 25}), "runtime") is None
    assert (
        observe(reader(credits={"total_credits": "NaN", "total_usage": 0}), "runtime")
        is None
    )
    assert (
        observe(reader(credits={"total_credits": True, "total_usage": 0}), "runtime")
        is None
    )


def test_shared_workspace_limit_is_reported_separately():
    data = observe(
        reader(
            key={
                "limit": 8,
                "limit_remaining": 6,
                "budgets": [{"scope": "workspace", "remaining_usd": 4}],
            }
        ),
        "runtime",
    )
    assert data["key_room"] == 6_000_000 and data["shared_room"] == 4_000_000
