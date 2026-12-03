"""New grants use the existing original-charge index under the same financial guards."""
from tests.lab_arena.collection_bounded_invoice_reads_pg_test import prepare
from tests.lab_arena.collection_ordered_fallback_pg_test import install
from tests.lab_arena.collection_provider_credit_pg_test import proof, register
from tests.lab_arena.collection_single_cap_claim_pg_test import acquire, current, db, pool
from tests.lab_arena.collection_standing_pool_pg_test import digest


def clipped(p, key, ceiling, own=None):
    with p.driver.connect(**p.dsn) as conn, conn.cursor() as c:
        c.execute("set local track_functions='all'")
        c.execute("set local role lab_arena_owner")
        c.execute("select collection_clipped_signed_room_v1(%s,%s,%s)", (key, ceiling, own))
        value = c.fetchone()[0]
        c.execute("select coalesce(pg_stat_get_xact_function_calls("
                  "'public.collection_pool_available_v1(uuid,uuid)'::regprocedure),0)")
        return value, c.fetchone()[0]


def test_sparse_original_charge_proof_and_fallback(current):
    p = current
    prepare(p, 1_000_000)
    install(p, 829)
    install(p, 831)
    key = register(p, 2, 1, 5_000_000, proof("new-wallet", 8_000_000))[6].adapted["key_id"]
    assert clipped(p, key, 100) == (100, 1)
    install(p, 839)
    install(p, 839)
    assert clipped(p, key, 100) == (100, 0)
    token = "sha256:" + digest("sparse-lease")
    job = acquire(p, "sparse", cost=2_000_000, token=token)
    assert job["openrouter_key_id"] == key
    assert p.reserve(job, token, "unpriced", 100_000) == "reserved"
    assert clipped(p, key, 100) == (100, 0)
    assert clipped(p, key, 4_000_000) == (3_000_000, 1)
    p.record(job, token, "unpriced", 120_000, "gen-actual")
    for own in (None, job["job_id"]):
        exact = p.sql("select collection_pool_available_v1(%s,%s)", (key, own), owner=True)
        for ceiling in (0, 1, exact, exact + 1, None):
            assert clipped(p, key, ceiling, own)[0] == (exact if ceiling is None else min(exact, ceiling))
    p.sql("delete from collection_key_cost_totals where key_id=%s", (key,), owner=True)
    assert clipped(p, key, 100) == (100, 1)
