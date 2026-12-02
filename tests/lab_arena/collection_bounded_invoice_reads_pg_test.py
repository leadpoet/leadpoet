"""Large receipts and uncertain reserves must still consume the signer's original room."""
from contextlib import closing
from pathlib import Path

from tests.lab_arena.collection_ordered_fallback_pg_test import install
from tests.lab_arena.collection_provider_credit_pg_test import proof, register
from tests.lab_arena.collection_reservation_room_pg_test import funded_job, measured
from tests.lab_arena.collection_single_cap_claim_pg_test import acquire, current, db, pool
from tests.lab_arena.collection_standing_pool_pg_test import digest


def install_index(p):
    sql = (Path(__file__).resolve().parents[2] / "scripts/826-index-original-provider-costs.sql").read_text()
    with closing(p.driver.connect(**p.dsn)) as conn, conn.cursor() as cursor:
        conn.autocommit = True
        cursor.execute("set role rate_test_migrator")
        cursor.execute(sql)


def prepare(p, cap):
    job, token = funded_job(p, cap)
    install(p, 813)
    install(p, 824)
    install_index(p)
    return job, token


def insert_originals(p, job, amounts):
    with p.driver.connect(**p.dsn) as conn, conn.cursor() as cursor:
        cursor.execute("set local role lab_arena_owner")
        for n, (cap, price) in enumerate(amounts):
            request = "test-provider-call-" + str(n)
            cursor.execute("""insert into collection_calls(job_id,request_id,provider,key_id,request_hash,reserved_microusd)
                              values(%s,%s,'openrouter',%s,%s,%s)""",
                           (job["job_id"], request, job["openrouter_key_id"], digest(request), cap))
            if price is not None:
                cursor.execute("""insert into collection_call_receipts(job_id,request_id,response_hash,provider_id,cost_microusd,http_status)
                                  values(%s,%s,%s,%s,%s,200)""",
                               (job["job_id"], request, digest("response"), "gen-" + job["job_id"] + "-" + str(n), price))


def test_other_accounts_small_bills_do_not_force_an_exact_history_scan(current):
    p = current
    job, token = prepare(p, 1_000_000)
    register(p, 2, 1, 9_000_000, proof("unrelated-wallet", 8_000_000))
    other = acquire(p, "other-bills", cost=1_500_000)
    assert other["openrouter_key_id"] != job["openrouter_key_id"]
    insert_originals(p, other, [(10_000, 10_000)] * 105)
    assert measured(p, job, token, "old-proof", 10) == ("reserved", 1)
    install(p, 829)
    install(p, 829)
    assert measured(p, job, token, "new-proof", 10) == ("reserved", 0)


def test_cutoff_boundaries_and_own_lease_match_the_exact_funding_ledger(current):
    p = current
    job, _ = prepare(p, 130_000)
    # Include zero and late/missing receipts, and actual charges above reservation.
    insert_originals(p, job, [(2, 0), (1, 9_999), (1, 10_000), (1, 10_001),
                             (17_000, 2), (30, 42_790), (9_903, None)])
    key = job["openrouter_key_id"]
    for own in (None, job["job_id"]):
        native = p.sql("select public.collection_pool_available_v1(%s,%s)", (key, own), owner=True)
        assert 0 < native < 130_000
        for request in (1, native, native + 1, 130_001):
            assert p.sql("select public.collection_clipped_signed_room_v1(%s,%s,%s)",
                         (key, request, own), owner=True) == min(native, request)
    install(p, 829)
    for own in (None, job["job_id"]):
        native = p.sql("select public.collection_pool_available_v1(%s,%s)", (key, own), owner=True)
        for request in (1, native, native + 1, 130_001):
            assert p.sql("select public.collection_clipped_signed_room_v1(%s,%s,%s)",
                         (key, request, own), owner=True) == min(native, request)

def test_renewed_key_holds_and_large_receipts_stay_in_the_native_budget(current):
    from tests.lab_arena.collection_grouped_reservations_pg_test import register_key
    from tests.lab_arena.collection_clipped_payer_pg_test import history

    p = current
    install(p, 799)
    fingerprint = "sha256:" + digest("renewed-key")
    old, original = register_key(p, 1, fingerprint, 800_000)
    insert_originals(p, original, [(10_001, None), (1, 35_000)])
    assert p.rpc("revoke", old[0], old[1], "live")["status"] == "revoked"
    _, successor = register_key(p, 2, fingerprint, 800_000)
    history(p, successor, 1023)
    key = successor["openrouter_key_id"]
    insert_originals(p, successor, [(1, 722_000), (1, 10_000), (9_999, None)])
    for n in (811, 812, 813, 824):
        install(p, n)
    install_index(p)
    room = p.sql("select public.collection_pool_available_v1(%s,null)", (key,), owner=True)
    assert 0 < room < 60_000
    install(p, 829)
    for amount in (1, 9_999, 10_000, 10_001, room, room+1, 799_999):
        assert p.sql("select public.collection_clipped_signed_room_v1(%s,%s,null)",
                     (key, amount), owner=True) == min(room, amount)
