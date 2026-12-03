"""Bound the final fallback's signed-room read at the amount its ordering actually uses."""
from tests.lab_arena.collection_clipped_payer_pg_test import history, measured
from tests.lab_arena.collection_costly_outcome_admission_pg_test import setup_grant
from tests.lab_arena.collection_ordered_fallback_pg_test import install
from tests.lab_arena.collection_provider_credit_pg_test import proof, register
from tests.lab_arena.collection_single_cap_claim_pg_test import INKLING, acquire, current, db, first_paid, pool


def test_unobserved_dense_normal_is_chosen_before_reserve_without_replaying_its_ledger(current):
    p = current
    initial = setup_grant(p)
    assert p.rpc("revoke", initial[0], initial[1], "live")["status"] == "revoked"
    normal = register(p, 2, 1, 4_000_000)
    first = first_paid(p)
    assert first["registration_id"] == normal[0]
    history(p, first, 1023)
    for n in (834, 835, 836):
        install(p, n)
    assert measured(p, None) == ({"model": INKLING}, 1)
    install(p, 837)
    install(p, 837)
    assert measured(p, None) == ({"model": INKLING}, 0)
    job, reads = measured(p, INKLING)
    assert job["registration_id"] == normal[0] and job["slot"] == 1 and reads == 0

    # An unknown normal can cover this draw. A reserve with more observed
    # credit must still wait. Among reserves the actual room sets their rank.
    smaller = register(p, 3, 0, 90_000, proof("reserve-small", 10_000))
    larger = register(p, 4, 0, 80_000, proof("reserve-large", 70_000))
    assert acquire(p, "normal-first")["registration_id"] == normal[0]
    p.rpc("revoke", normal[0], normal[1], "live")
    assert acquire(p, "actual-room")["registration_id"] == larger[0]
    p.rpc("revoke", larger[0], larger[1], "live")
    assert acquire(p, "small-room")["registration_id"] == smaller[0]
    assert acquire(p, "reserve-too-small", cost=90_001) is None
