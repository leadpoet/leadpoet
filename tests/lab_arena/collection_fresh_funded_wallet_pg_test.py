"""Fresh account debits stay identical to the original invoice and lease ledger."""

from datetime import datetime, timedelta, timezone

from psycopg2.extras import Json
import pytest

from tests.lab_arena.collection_bounded_invoice_reads_pg_test import prepare
from tests.lab_arena.collection_ordered_fallback_pg_test import install
from tests.lab_arena.collection_single_cap_claim_pg_test import current, db, pool
from tests.lab_arena.collection_native_wallet_debits_pg_test import compare
from tests.lab_arena.collection_standing_pool_pg_test import digest


@pytest.fixture
def priced(current):
    p = current
    job, token = prepare(p, 1_000_000)
    install(p, 829)
    install(p, 831)
    install(p, 819)
    p.original = (
        p.sql(
            "select prosrc from pg_proc where oid='collection_credit_debits_v1(uuid[],timestamptz)'::regprocedure",
            owner=True,
        )
        .replace("p_keys", "$1")
        .replace("at_time", "$2")
    )
    install(p, 853)
    install(p, 853)
    return p, job, token


def test_original_pending_and_late_settlement_and_fallback(priced):
    p, j, lease = priced
    rid = j["job_id"]
    key = j["openrouter_key_id"]
    assert p.reserve(j, lease, "unknown-report", 30) == "reserved"
    p.record(j, lease, "unknown-report", None, "gen-unpriced-history")
    assert p.reserve(j, lease, "absent-response", 40) == "reserved"
    assert p.reserve(j, lease, "zero", 15) == "reserved"
    p.record(j, lease, "zero", 0, "gen-zero-history")
    now = datetime.now(timezone.utc)
    for t in (now, now - timedelta(days=1), now + timedelta(minutes=1), None):
        compare(p, [key, key, None], t)
    p.rpc("finish", rid, lease, "failed", Json({}), None, 201)
    finished = p.sql(
        "select finished_at from collection_jobs where job_id=%s", (rid,), owner=True
    )
    assert compare(p, [key], finished + timedelta(microseconds=1)) == 70
    compare(p, [key], finished)
    with p.driver.connect(**p.dsn) as conn, conn.cursor() as c:
        c.execute("set role lab_arena_owner")
        # Missing secondary-index entry cannot turn a charged reservation into new credit.
        c.execute(
            "delete from collection_unsettled_standing_calls where job_id=%s and request_id='absent-response'",
            (rid,),
        )
    assert compare(p, [key], finished + timedelta(microseconds=1)) == 70
    p.rpc(
        "settle_generation",
        rid,
        "unknown-report",
        "gen-unpriced-history",
        digest("unknown-reportresponse"),
        digest("late"),
        23,
    )
    assert compare(p, [key], finished + timedelta(microseconds=1)) == 40
    p.sql("delete from collection_key_cost_totals where key_id=%s", (key,), owner=True)
    assert compare(p, [key], finished + timedelta(microseconds=1)) == 40
    assert compare(p, [], now) == 0


def test_bound_live_indexes_exist_only_after_the_change(priced):
    p, _, _ = priced
    assert (
        p.sql(
            "select count(*) from pg_indexes where schemaname='public' and indexname in ('collection_wallet_completed_time','collection_wallet_other_history','collection_wallet_running_key')",
            owner=True,
        )
        == 3
    )


@pytest.fixture
def upgraded_wallet(current):
    p = current
    # Existing wallet tests need their own empty enrollment set. Install the
    # pricing prerequisites before registering the first key.
    install(p, 819)
    p.original = (
        p.sql(
            "select prosrc from pg_proc where oid='collection_credit_debits_v1(uuid[],timestamptz)'::regprocedure",
            owner=True,
        )
        .replace("p_keys", "$1")
        .replace("at_time", "$2")
    )
    for n in (799, 811, 812, 813, 824):
        install(p, n)
    from tests.lab_arena.collection_bounded_invoice_reads_pg_test import install_index

    install_index(p)
    install(p, 829)
    install(p, 831)
    install(p, 853)
    return p


def test_renews_and_releases_originals_at_snapshot(upgraded_wallet):
    from tests.lab_arena.collection_native_wallet_debits_pg_test import (
        test_original_invoices_and_holds_survive_reenrollment,
    )

    test_original_invoices_and_holds_survive_reenrollment(upgraded_wallet)


def test_unreceipted_and_expired_lease_at_snapshot(upgraded_wallet):
    from tests.lab_arena.collection_native_wallet_debits_pg_test import (
        test_original_unreceipted_and_zero_with_expired_leases,
    )

    test_original_unreceipted_and_zero_with_expired_leases(upgraded_wallet)
