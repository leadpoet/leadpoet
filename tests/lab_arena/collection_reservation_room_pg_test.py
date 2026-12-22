"""Admitting a provider call must use its own job's signed escrow on fallback."""

from tests.lab_arena.collection_clipped_payer_pg_test import history
from tests.lab_arena.collection_ordered_fallback_pg_test import install
from tests.lab_arena.collection_provider_credit_pg_test import proof, register
from tests.lab_arena.collection_single_cap_claim_pg_test import (
    acquire,
    current,
    db,
    first_paid,
    pool,
)
from tests.lab_arena.collection_standing_pool_pg_test import digest


def funded_job(p, cap):
    install(p, 799)
    register(p, 1, 1, cap, proof("normal", 4_000_000))
    original = first_paid(p)
    history(p, original, 1023)
    install(p, 811)
    install(p, 812)
    token = "sha256:" + digest("lease")
    return acquire(p, "student-next", cost=100, token=token), token


def measured(p, job, token, request, amount):
    with p.driver.connect(**p.dsn) as conn, conn.cursor() as c:
        c.execute("set local track_functions='all'")
        c.execute("set local role lab_arena_service")
        c.execute(
            "select public.collection_reserve_call_v1(%s,%s,%s,'openrouter',%s,%s)",
            (job["job_id"], token, request, digest(request), amount),
        )
        outcome = c.fetchone()[0]["status"]
        c.execute(
            "select coalesce(pg_stat_get_xact_function_calls("
            "'public.collection_pool_available_v1(uuid,uuid)'::regprocedure), 0)"
        )
        return outcome, c.fetchone()[0]


def test_dense_funded_calls_use_the_existing_proof(current):
    p = current
    job, token = funded_job(p, 4_000_000)
    assert measured(p, job, token, "before", 30) == ("reserved", 1)
    install(p, 813)
    install(p, 813)
    assert measured(p, job, token, "after", 30) == ("reserved", 0)
    assert measured(p, job, token, "after", 30) == ("already_reserved", 0)
    assert measured(p, job, token, "above-job-ceiling", 41)[0] == "budget_exhausted"


def test_tight_grant_can_use_its_own_escrow(current):
    p = current
    job, token = funded_job(p, 120)
    # The historical payment used 20 and this live job holds the other 100.
    key = job["openrouter_key_id"]
    assert (
        p.sql("select collection_pool_available_v1(%s,null)", (key,), owner=True) == 0
    )
    install(p, 813)
    assert measured(p, job, token, "full-draw", 100) == ("reserved", 1)
    assert measured(p, job, token, "over", 1)[0] == "budget_exhausted"


def test_sibling_bill_over_reservation_counts_before_the_next_call(current):
    p = current
    first, token = funded_job(p, 220)
    sibling_token = "sha256:" + digest("sibling-lease")
    sibling = acquire(p, "sibling", cost=100, token=sibling_token)
    install(p, 813)
    assert measured(p, sibling, sibling_token, "underestimated", 1)[0] == "reserved"
    p.record(sibling, sibling_token, "underestimated", 125, "generation-sibling")
    # Historical spend 20 and the late bill 125 leave only 75 even though this job holds 100.
    assert measured(p, first, token, "too-large", 76) == ("budget_exhausted", 1)
    assert measured(p, first, token, "permitted", 75) == ("reserved", 1)


def test_unsettled_call_on_one_payer_does_not_block_an_independent_funded_payer(current):
    p = current
    held, held_token = funded_job(p, 120)
    held_key = held["openrouter_key_id"]
    assert p.reserve(held, held_token, "unsettled", 100) == "reserved"
    # The original payer is full: its settled $20 and unresolved $100 reservation
    # still consume its signed $120 room.
    assert p.sql(
        "select collection_pool_available_v1(%s,null)", (held_key,), owner=True
    ) == 0

    independent = register(p, 2, 1, 120, proof("independent-payer", 4_000_000))
    independent_token = "sha256:" + digest("independent-lease")
    other = acquire(p, "independent-next", cost=100, token=independent_token)
    assert other is not None
    assert other["registration_id"] == independent[0]
    assert other["openrouter_key_id"] == independent[6].adapted["key_id"]
    assert other["openrouter_key_id"] != held_key
    assert p.reserve(other, independent_token, "unrelated-work", 100) == "reserved"
