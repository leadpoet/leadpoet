"""Only an authenticated funding refusal can temporarily stop new spending on its payer."""

from psycopg2.extras import Json
import pytest

from tests.lab_arena.collection_single_cap_claim_pg_test import (
    acquire,
    current,
    db,
    pool,
)
from tests.lab_arena.collection_provider_credit_pg_test import proof, register
from tests.lab_arena.collection_ordered_fallback_pg_test import install
from tests.lab_arena.collection_standing_pool_pg_test import digest


def denied(p, job, token, *, http=403, scope="openrouter_key_limit", mismatch=False):
    request = "generate-1"
    assert p.reserve(job, token, request, 70) == "reserved"
    p.record(job, token, request, None, "denied-" + job["job_id"], status=http)
    quality = (
        {}
        if scope is None
        else {
            "funding_refusal": {
                "request_id": request,
                "response_hash": digest(
                    "different" if mismatch else request + "response"
                ),
                "limit_source": scope,
            }
        }
    )
    p.rpc("finish", job["job_id"], token, "failed", Json(quality), None, 201)


def setup(p):
    for number in (799, 811, 812, 813, 816):
        install(p, number)
    install(p, 816)
    high = register(p, 1, 1, 4_000_000, proof("shared", 4_000_000))
    sibling = register(p, 2, 1, 2_000_000, proof("shared", 4_000_000))
    independent = register(p, 3, 0, 3_000_000, proof("reserve", 3_000_000))
    return high, sibling, independent


@pytest.mark.parametrize(
    "scope",
    [
        "openrouter_key_limit",
        "openrouter_guardrail_budget",
        "openrouter_workspace_budget",
    ],
)
def test_native_budget_refusal_blocks_only_new_assignments_for_the_identified_credential(
    current, scope
):
    p = current
    high, sibling, _ = setup(p)
    token = "sha256:" + digest("denied")
    before = acquire(p, "older", token=token)
    refused = acquire(p, "refused", token=token)
    assert before["registration_id"] == refused["registration_id"] == high[0]
    assert p.reserve(before, token, "already-sent", 5) == "reserved"
    denied(p, refused, token, scope=scope)
    assert p.reserve(before, token, "already-sent", 5) == "already_reserved"
    assert p.reserve(before, token, "new-generation", 5) == "reserved"
    after = acquire(p, "other-original-case", token=token)
    assert after and after["registration_id"] == sibling[0]
    assert (
        p.sql(
            "select price_microusd from collection_jobs where job_id=%s",
            (refused["job_id"],),
            owner=True,
        )
        == 0
    )
    assert (
        p.sql(
            "select count(*) from collection_unsettled_standing_calls where job_id=%s",
            (refused["job_id"],),
            owner=True,
        )
        == 1
    )
    # Local fixture clock: published receipts and signed registration remain untouched in production.
    with p.driver.connect(**p.dsn) as conn, conn.cursor() as c:
        c.execute("set local session_replication_role=replica")
        c.execute(
            "update collection_calls set created_at=now()-interval '6 minutes' where job_id=%s",
            (refused["job_id"],),
        )
    assert acquire(p, "next-case", token=token)["registration_id"] == high[0]


@pytest.mark.parametrize(
    "http,scope,mismatch",
    [
        (403, None, False),
        (403, "unclassified", False),
        (429, "openrouter_key_limit", False),
        (403, "openrouter_key_limit", True),
    ],
)
def test_other_refusals_do_not_pause_the_credential(current, http, scope, mismatch):
    p = current
    high, _, _ = setup(p)
    token = "sha256:" + digest("control")
    original = acquire(p, "original", token=token)
    denied(p, original, token, http=http, scope=scope, mismatch=mismatch)
    # A real 429 still applies its original route cooldown, independently.
    if http == 429:
        p.sql(
            "update collection_route_backoff set unavailable_until=now()-interval '1 second'",
            owner=True,
        )
    assert acquire(p, "next-case", token=token)["registration_id"] == high[0]


def test_recovery_requires_a_later_billed_success_on_the_same_credential(current):
    p = current
    high, sibling, _ = setup(p)
    token = "sha256:" + digest("existing")
    earlier = acquire(p, "already-dispatched", token=token)
    later = acquire(p, "already-leased", token=token)
    refused = acquire(p, "budget-refusal", token=token)
    assert p.reserve(earlier, token, "in-flight", 50) == "reserved"
    denied(p, refused, token)
    p.record(earlier, token, "in-flight", 12, "late-reply")
    p.finish(earlier, token, passed=False)
    assert acquire(p, "still-paused", token=token)["registration_id"] == sibling[0]
    assert p.reserve(later, token, "after-the-refusal", 50) == "reserved"
    p.record(later, token, "after-the-refusal", 20, "actual-recovery")
    p.finish(later, token, passed=True)
    assert acquire(p, "recovered", token=token)["registration_id"] == high[0]


def test_missing_balance_metadata_cannot_restore_a_denied_key_or_lose_its_bill(current):
    p = current
    high, sibling, reserve = setup(p)
    token = "sha256:" + digest("stale")
    original = acquire(p, "declined", token=token)
    denied(p, original, token)
    p.rpc("revoke", sibling[0], sibling[1], "live")
    assert acquire(p, "reserve-case", token=token)["registration_id"] == reserve[0]
    p.rpc("revoke", reserve[0], reserve[1], "live")
    p.sql(
        "update collection_provider_credit set checked_at=now()-interval '20 minutes',observed_at=now()-interval '20 minutes'",
        owner=True,
    )
    assert acquire(p, "no-authorized-key", token=token, expected=None) is None
    assert (
        p.sql(
            "select count(*) from collection_jobs where batch_id=%s",
            ("pool-" + digest("no-authorized-key"),),
            owner=True,
        )
        == 0
    )
    assert (
        p.sql(
            "select count(*) from collection_call_receipts where job_id=%s and http_status=403 and cost_microusd is null",
            (original["job_id"],),
            owner=True,
        )
        == 1
    )
