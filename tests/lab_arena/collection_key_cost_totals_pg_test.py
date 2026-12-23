from concurrent.futures import ThreadPoolExecutor
from psycopg2.extras import Json

from tests.lab_arena.collection_bounded_invoice_reads_pg_test import install_index, prepare
from tests.lab_arena.collection_ordered_fallback_pg_test import install
from tests.lab_arena.collection_provider_credit_pg_test import proof, register
from tests.lab_arena.collection_reservation_room_pg_test import measured
from tests.lab_arena.collection_grouped_reservations_pg_test import register_key, archived_reservations
from tests.lab_arena.collection_clipped_payer_pg_test import history
from tests.lab_arena.collection_single_cap_claim_pg_test import acquire, current, db, pool
from tests.lab_arena.collection_standing_pool_pg_test import digest


def totals(p, key):
    value = p.sql("""select jsonb_build_array(settled_microusd,unresolved_microusd)
                     from collection_key_cost_totals where key_id=%s""", (key,), owner=True)
    original = p.sql("""select jsonb_build_array(coalesce(sum(r.cost_microusd),0),
                          coalesce(sum(c.reserved_microusd)filter(where r.cost_microusd is null),0))
                        from collection_calls c left join collection_call_receipts r using(job_id,request_id)
                        where c.key_id=%s""", (key,), owner=True)
    assert value == original
    return value


def test_existing_calls_new_grants_and_late_receipts(current):
    p = current
    job, token = prepare(p, 1_000_000)
    install(p, 829)
    key = job["openrouter_key_id"]
    assert p.reserve(job, token, "unknown", 20) == "reserved"
    p.record(job, token, "unknown", None, "gen-unknown")
    # Install over an existing positive invoice and a previously unknown receipt.
    install(p, 831)
    assert totals(p, key) == [20, 20]
    assert p.reserve(job, token, "free", 15) == "reserved"
    assert p.reserve(job, token, "free", 15) == "already_reserved"
    p.record(job, token, "free", 0, "gen-free")
    p.record(job, token, "free", 0, "gen-free")
    assert totals(p, key) == [20, 20]
    assert p.reserve(job, token, "priced", 20) == "reserved"
    p.record(job, token, "priced", 9, "gen-priced")
    assert totals(p, key) == [29, 20]

    p.rpc("finish", job["job_id"], token, "failed", Json({}), None, 201)
    args = (job["job_id"], "unknown", "gen-unknown", digest("unknownresponse"), digest("lookup"), 32)
    for _ in range(2):
        assert p.rpc("settle_generation", *args)["status"] == "settled"
    assert totals(p, key) == [61, 0]
    grant = register(p, 2, 1, 2_000_000, proof("another-wallet", 2_000_000))
    assert totals(p, grant[6].adapted["key_id"]) == [0, 0]
    install(p, 831)
    assert totals(p, key) == [61, 0]
    assert not p.sql("""select has_table_privilege('lab_arena_service','collection_key_cost_totals','SELECT')
                        or has_table_privilege('service_role','collection_key_cost_totals','UPDATE')""", owner=True)


def test_parallel_reservations_and_rollback(current):
    p = current
    job, token = prepare(p, 2_000_000)
    install(p, 829)
    install(p, 831)
    key = job["openrouter_key_id"]

    def collect(i):
        request = "concurrent-" + str(i)
        assert p.reserve(job, token, request, 4) == "reserved"
        p.record(job, token, request, i % 5, "gen-" + request)

    with ThreadPoolExecutor(6) as workers:
        list(workers.map(collect, range(12)))
    expected = [20 + sum(i % 5 for i in range(12)), 0]
    assert totals(p, key) == expected
    # Both the append and its derived totals roll back together.
    with p.driver.connect(**p.dsn) as conn, conn.cursor() as c:
        c.execute("set local role lab_arena_owner")
        c.execute("""insert into collection_calls(job_id,request_id,provider,key_id,request_hash,reserved_microusd)
                     values (%s,'rolled-back','openrouter',%s,%s,11)""", (job["job_id"], key, digest("rollback")))
        conn.rollback()
    assert totals(p, key) == expected

def test_renewed_key_uses_only_original_holds_and_handles_missing_totals(current):
    p = current
    install(p, 799)
    fingerprint = "sha256:" + digest("same-funder")
    old, old_job = register_key(p, 1, fingerprint, 4_000_000)
    archived_reservations(p, old_job, [2**63 - 1, 2**63 - 1])
    p.rpc("revoke", old[0], old[1], "live")
    _, last_paid = register_key(p, 2, fingerprint, 4_000_000)
    history(p, last_paid, 1023)
    for n in (811, 812, 813, 824):
        install(p, n)
    install_index(p)
    install(p, 829)
    token = "sha256:" + digest("renewed-live-lease")
    job = acquire(p, "renewed-active", cost=100, token=token)
    assert measured(p, job, token, "old-bound", 10) == ("reserved", 1)
    install(p, 831)
    assert measured(p, job, token, "new-bound", 10) == ("reserved", 0)
    assert totals(p, old_job["openrouter_key_id"]) == [20, 0]
    assert totals(p, job["openrouter_key_id"]) == [20, 20]
    p.sql("delete from collection_key_cost_totals where key_id=%s", (old_job["openrouter_key_id"],), owner=True)
    assert measured(p, job, token, "missing-predecessor", 10) == ("reserved", 1)
    install(p, 831)
    assert measured(p, job, token, "restored-predecessor", 10) == ("reserved", 0)
    # Even an imported extra pending-index entry keeps the original conservative charge.
    p.sql("""insert into collection_unsettled_standing_calls
             select job_id,request_id from collection_calls where job_id=%s and reserved_microusd=%s limit 1""",
          (old_job["job_id"], 2**63 - 1), owner=True)
    assert p.sql("select public.collection_clipped_signed_room_v1(%s,1,null)",
                 (job["openrouter_key_id"],), owner=True) == 0


def test_inconsistent_or_disabled_summary_never_prevents_an_original_bill(current):
    p = current
    job, token = prepare(p, 1_000_000)
    install(p, 829)
    install(p, 831)
    key = job["openrouter_key_id"]
    assert p.reserve(job, token, "unknown", 12) == "reserved"
    p.sql("update collection_key_cost_totals set unresolved_microusd=0 where key_id=%s", (key,), owner=True)
    p.record(job, token, "unknown", 14, "gen-priced")
    assert p.sql("select settled_microusd is null and unresolved_microusd is null from collection_key_cost_totals where key_id=%s",
                 (key,), owner=True)
    assert measured(p, job, token, "invalid-summary", 5) == ("reserved", 1)
    install(p, 831)
    assert totals(p, key) == [34, 5]
    p.sql("alter table collection_calls disable trigger collection_add_original_reservation", owner=True)
    assert measured(p, job, token, "disabled", 5) == ("reserved", 1)
    p.sql("alter table collection_calls enable trigger collection_add_original_reservation", owner=True)
    install(p, 831)
    assert totals(p, key) == [34, 10]


def test_unresolved_totals_are_numeric_and_do_not_create_spend_room(current):
    p = current
    job, _ = prepare(p, 1_000_000)
    install(p, 829)
    install(p, 831)
    key = job["openrouter_key_id"]
    maximum = 2**63 - 1
    for name in ("first-imported-unknown", "second-imported-unknown"):
        p.sql("""insert into collection_calls(job_id,request_id,provider,key_id,request_hash,reserved_microusd)
                 values (%s,%s,'openrouter',%s,%s,%s)""",
              (job["job_id"], name, key, digest(name), maximum), owner=True)
    assert totals(p, key) == [20, maximum * 2]
    assert p.sql("select public.collection_clipped_signed_room_v1(%s,1,null)", (key,), owner=True) == 0
    install(p, 831)
    assert totals(p, key) == [20, maximum * 2]


def test_install_includes_a_request_committed_while_waiting_for_the_original_tables(current):
    import time
    from threading import Event

    p = current
    job, _ = prepare(p, 1_000_000)
    install(p, 829)
    key = job["openrouter_key_id"]
    started = Event()

    def bootstrap():
        started.set()
        install(p, 831)

    with ThreadPoolExecutor(1) as workers, p.driver.connect(**p.dsn) as conn, conn.cursor() as c:
        c.execute("set local role lab_arena_owner")
        c.execute("""insert into collection_calls(job_id,request_id,provider,key_id,request_hash,reserved_microusd)
                     values (%s,'before-install','openrouter',%s,%s,123)""",
                  (job["job_id"], key, digest("before-install")))
        pending = workers.submit(bootstrap)
        assert started.wait(2)
        until = time.monotonic() + 2
        while time.monotonic() < until:
            c.execute("""select exists(select from pg_locks where relation='public.collection_calls'::regclass
                         and mode='ShareRowExclusiveLock' and not granted)""")
            if c.fetchone()[0]:
                break
            time.sleep(0.01)
        else:
            raise AssertionError("the migration did not wait for the original reservation")
        conn.commit()
        pending.result(timeout=4)
    assert totals(p, key) == [20, 123]


def test_aged_unbilled_refusal_releases_only_its_original_reservation(current):
    p = current
    job, token = prepare(p, 1_000_000)
    install(p, 829)
    install(p, 831)
    install(p, 877)
    key = job["openrouter_key_id"]
    settled, unresolved = totals(p, key)
    assert p.reserve(job, token, "transport", 30) == "reserved"
    p.record(job, token, "transport", None, None, status=0)
    assert p.reserve(job, token, "refused", 25) == "reserved"
    p.record(job, token, "refused", None, "gen-refused", status=429)
    p.rpc("finish", job["job_id"], token, "failed", Json({}), None, 201)
    assert totals(p, key) == [settled, unresolved + 55]
    refused = (job["job_id"], "refused", "gen-refused", digest("refusedresponse"), digest("lookup"))
    assert p.rpc("settle_unbilled_refusal", *refused)["reason"] == "not_an_aged_refusal"
    with p.driver.connect(**p.dsn) as conn, conn.cursor() as c:
        c.execute("set local session_replication_role=replica")
        c.execute("update collection_calls set created_at=created_at-interval '25 hours' where job_id=%s",
                  (job["job_id"],))
    for _ in range(2):
        assert p.rpc("settle_unbilled_refusal", *refused) == {"status": "settled", "cost_microusd": 0}
    # Only the refusal leaves the unresolved total. Its reservation is not counted as spend.
    assert totals(p, key) == [settled, unresolved + 30]
    transport = (job["job_id"], "transport", "gen-transport", digest("transportresponse"), digest("lookup"))
    assert p.rpc("settle_unbilled_refusal", *transport)["reason"] == "not_an_aged_refusal"
    assert totals(p, key) == [settled, unresolved + 30]


def billing_feed(p):
    """Every call the existing watcher would look up, following its own page cursor."""
    seen, after = [], (None, None)
    while True:
        page = p.rpc("pending_billing", *after)
        seen += [(item["job"], item["request"]) for item in page]
        if len(page) < 2:
            return set(seen)
        after = (page[-1]["job"], page[-1]["request"])


def test_reenrolled_same_key_reconciles_holds_left_on_its_revoked_grant(current):
    from tests.lab_arena.collection_pool_reward_rate_pg_test import NEW_TERMS

    p = current
    job, token = prepare(p, 1_000_000)
    install(p, 829)
    install(p, 831)
    install(p, 877)
    old_key, rid = job["openrouter_key_id"], job["job_id"]
    for request, status in (("late", 200), ("upstream", 503), ("refused", 429)):
        assert p.reserve(job, token, request, 25) == "reserved"
        p.record(job, token, request, None, "gen-old-" + request, status=status)
    p.rpc("finish", rid, token, "failed", Json({}), None, 201)
    with p.driver.connect(**p.dsn) as conn, conn.cursor() as c:
        c.execute("set local session_replication_role=replica")
        c.execute("update collection_calls set created_at=created_at-interval '25 hours' where job_id=%s", (rid,))
    settled, unresolved = totals(p, old_key)
    calls = {(rid, r) for r in ("refused", "late", "upstream")}
    assert calls <= billing_feed(p)

    hotkey, fingerprint = p.sql("""select jsonb_build_array(miner_hotkey,fingerprint) from collection_keys
                                   where key_id=%s""", (old_key,), owner=True)
    assert p.rpc("revoke", job["registration_id"], hotkey, "live")["status"] == "revoked"

    def enroll(index, name, key_fingerprint=fingerprint):
        grant = list(p.enrollment(index, 1, 2_000_000, fingerprint=key_fingerprint, alter={"terms_sha256": NEW_TERMS}))
        grant[6] = Json(dict(grant[6].adapted, provider_credit=proof(name, 2_000_000)))
        assert p.rpc("register", *grant)["status"] == "enrolled"
        return grant

    def closed():
        return not calls & billing_feed(p) and p.rpc("billing_subject", rid, "refused")["credential"] is None

    own = "ABCDEFGHJKLMNPQRSTUVWXYZ".index(hotkey[1])
    # Before 881, a same-key re-enrollment leaves the old holds in its room with no lookup.
    renewed = enroll(own, "same-hotkey")
    assert renewed[1] == hotkey and closed()
    assert p.rpc("revoke", renewed[0], renewed[1], "live")["status"] == "revoked"

    for _ in range(2):
        install(p, 881)
    for _ in range(2):
        install(p, 1091)
    assert closed()
    # Another hotkey funding the same account does not reopen this hotkey's revoked grant.
    other = enroll(2, "other-hotkey")
    assert other[1] != hotkey and closed()
    assert p.rpc("revoke", other[0], other[1], "live")["status"] == "revoked"
    # Nor does the same hotkey enrolling a different key.
    different = enroll(own, "other-key", "sha256:" + digest("a-different-key"))
    assert different[1] == hotkey and closed()
    assert p.rpc("revoke", different[0], different[1], "live")["status"] == "revoked"

    renewed = enroll(own, "same-hotkey-again")
    assert calls <= billing_feed(p)
    subject = p.rpc("billing_subject", rid, "refused")
    assert subject["credential"]["key_id"] == old_key and subject["generation"] == "gen-old-refused"
    room = "select public.collection_clipped_signed_room_v1(%s,1000000000000,null)"
    before = p.sql(room, (renewed[6].adapted["key_id"],), owner=True)
    # Existing settlement paths prove each charge exactly once on the original receipt.
    refused = (rid, "refused", "gen-old-refused", digest("refusedresponse"), digest("lookup"))
    assert p.rpc("settle_unbilled_refusal", *refused) == {"status": "settled", "cost_microusd": 0}
    late = (rid, "late", "gen-old-late", digest("lateresponse"), digest("lookup"), 7)
    assert p.rpc("settle_generation", *late)["status"] == "settled"
    upstream = (rid, "upstream", "gen-old-upstream", digest("upstreamresponse"), digest("lookup"))
    assert p.rpc("settle_unbilled_refusal", *upstream)["reason"] == "not_an_aged_refusal"
    assert totals(p, old_key) == [settled + 7, unresolved - 50]
    # Both released holds return to the live grant. The exact late charge stays on the old grant's limit.
    assert p.sql(room, (renewed[6].adapted["key_id"],), owner=True) - before == 50
    assert billing_feed(p) & calls == {(rid, "upstream")}
    # A vault-sealed original is read only through its own attested vault receipt.
    with p.driver.connect(**p.dsn) as conn, conn.cursor() as c:
        c.execute("set local session_replication_role=replica")
        c.execute("update collection_keys set ciphertext_b64='lov1.sealed' where key_id=%s", (old_key,))
    assert not calls & billing_feed(p)
    assert p.rpc("billing_subject", rid, "upstream")["credential"] is None
    with p.driver.connect(**p.dsn) as conn, conn.cursor() as c:
        c.execute("set local session_replication_role=replica")
        c.execute("update collection_keys set ciphertext_b64='local-fixture' where key_id=%s", (old_key,))
    assert billing_feed(p) & calls == {(rid, "upstream")}

    # Revoking the re-enrollment closes the lookup again.
    assert p.rpc("revoke", renewed[0], renewed[1], "live")["status"] == "revoked"
    assert not calls & billing_feed(p)
    assert p.rpc("billing_subject", rid, "upstream")["credential"] is None


def test_original_bill_replaces_only_one_reservation_after_missing_lookups(current):
    p = current
    job, token = prepare(p, 1_000_000)
    for n in (829, 831, 877, 1094, 1094):
        install(p, n)
    key = job["openrouter_key_id"]
    settled, unresolved = totals(p, key)
    for name, status in (("routing", 404), ("refused", 429)):
        assert p.reserve(job, token, name, 25) == "reserved"
        p.record(job, token, name, None, "gen-" + name, status=status)
    p.rpc("finish", job["job_id"], token, "failed", Json({}), None, 201)
    refused = (job["job_id"], "refused", "gen-refused", digest("refusedresponse"), digest("lookup"))
    for _ in range(2):
        assert p.rpc("settle_unbilled_refusal", *refused)["reason"] == "original_bill_required"
        assert totals(p, key) == [settled, unresolved + 50]
    for _ in range(2):
        assert p.rpc("settle_generation", *refused, 8)["status"] == "settled"
        assert totals(p, key) == [settled + 8, unresolved + 25]
