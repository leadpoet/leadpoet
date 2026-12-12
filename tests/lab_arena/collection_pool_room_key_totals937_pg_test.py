"""INC-1336: the pool room takes a key's own calls from 831's totals (937) and keeps every value."""

from tests.lab_arena.collection_bounded_invoice_reads_pg_test import install_index
from tests.lab_arena.collection_clipped_payer_pg_test import history
from tests.lab_arena.collection_grouped_reservations_pg_test import archived_reservations, register_key
from tests.lab_arena.collection_ordered_fallback_pg_test import install
from tests.lab_arena.collection_provider_credit_pg_test import proof, register
from tests.lab_arena.collection_single_cap_claim_pg_test import acquire, current, db, pool  # noqa: F401
from tests.lab_arena.collection_sparse_indexed_room_pg_test import clipped
from tests.lab_arena.collection_standing_pool_pg_test import digest

FN = "public.collection_pool_available_v1(uuid,uuid)"
REF = "public.collection_pool_available_799_ref"
BODY_799 = "48c6115840127a93477780548cbbd48d7f025c1abf8c7d40b6d198708ef912d3"
BODY_937 = "d9400b68d4bdc39674f21a798b7ef6eb7d07da9083fedb3d8ca28f7b63fad17d"


def body_hash(p):
    return p.sql("select encode(sha256(convert_to(prosrc,'UTF8')),'hex') from pg_proc where oid=%s::regprocedure",
                 (FN,), owner=True)


def reference_799(p):
    """Install the production 799 body under another name so both read the same rows."""
    with p.driver.connect(**p.dsn) as conn, conn.cursor() as c:
        c.execute("select pg_get_functiondef(%s::regprocedure)", (FN,))
        (create,) = c.fetchone()
        c.execute(create.replace("public.collection_pool_available_v1(", REF + "("))
        c.execute("alter function " + REF + "(uuid,uuid) owner to lab_arena_owner")


def compare(p):
    """Every key, with no job and with each running job excluded, in one snapshot."""
    with p.driver.connect(**p.dsn) as conn, conn.cursor() as c:
        c.execute("set transaction isolation level repeatable read")
        c.execute("set local role lab_arena_owner")
        c.execute("select key_id from collection_keys")
        keys = [k for (k,) in c.fetchall()]
        c.execute("select job_id from collection_jobs where status='running'")
        jobs = [None] + [j for (j,) in c.fetchall()]
        values = {}
        for key in keys:
            for job in jobs:
                c.execute("select public.collection_pool_available_v1(%s,%s)," + REF + "(%s,%s)",
                          (key, job, key, job))
                new, old = c.fetchone()
                assert new == old, (key, job, new, old)
                values[(key, job)] = new
        conn.rollback()
    assert any(v is not None and v > 0 for v in values.values())
    return values


def receipt_reads(p, key):
    """Receipt rows the room body reads for one key (fast path: only running and tool jobs)."""
    with p.driver.connect(**p.dsn) as conn, conn.cursor() as c:
        c.execute("set local role lab_arena_owner")
        c.execute("set local search_path=pg_catalog")
        c.execute("select prosrc from pg_proc where oid=%s::regprocedure", (FN,))
        (body,) = c.fetchone()
        c.execute("explain (analyze, format json, timing off) "
                  + body.replace("%", "%%").replace("p_key", "%(key)s::uuid").replace("p_job", "null::uuid"), {"key": key})
        plan = c.fetchone()[0][0]["Plan"]
        conn.rollback()

    def nodes(node):
        yield node
        for child in node.get("Plans", []):
            yield from nodes(child)

    return sum(n["Actual Rows"] * n["Actual Loops"] + n.get("Rows Removed by Filter", 0)
               for n in nodes(plan) if n.get("Relation Name") == "collection_call_receipts")


def calls(p, job, count, cost):
    """Append priced (or unpriced when cost is None) calls under a job's own key."""
    with p.driver.connect(**p.dsn) as conn, conn.cursor() as c:
        c.execute("set local role lab_arena_owner")
        c.execute("""insert into collection_calls(job_id,request_id,provider,key_id,request_hash,reserved_microusd)
                     select j.job_id,'bulk-'||i,'openrouter',j.openrouter_key_id,%s,7
                     from collection_jobs j cross join generate_series(1,%s)i where j.job_id=%s""",
                  (digest("bulk-request"), count, job))
        if cost is not None:
            c.execute("""insert into collection_call_receipts(job_id,request_id,response_hash,provider_id,cost_microusd,http_status)
                         select %s,'bulk-'||i,%s,'gen-bulk-'||%s||'-'||i,%s,200 from generate_series(1,%s)i""",
                      (job, digest("bulk-response"), job, cost, count))


def test_pool_room_from_key_totals_matches_799_in_every_state(current):
    p = current
    install(p, 799)
    fingerprint = "sha256:" + digest("inc1336-funder")
    old, old_job = register_key(p, 1, fingerprint, 4_000_000)
    archived_reservations(p, old_job, [30, 40])
    p.rpc("revoke", old[0], old[1], "live")
    _, last_paid = register_key(p, 2, fingerprint, 4_000_000)
    history(p, last_paid, 300)
    for n in (811, 812, 813, 824):
        install(p, n)
    install_index(p)
    install(p, 829)
    install(p, 831)
    install(p, 839)
    key = last_paid["openrouter_key_id"]

    # Long priced history on the key's own jobs, some unpriced, and two running leases:
    # one under budget (adds its remaining budget), one over it (adds only its spend).
    hist = p.sql("select array_agg(job_id::text order by job_id) from collection_jobs where openrouter_key_id=%s and status='failed'",
                 (key,), owner=True)
    for n, job in enumerate(hist[:200]):
        calls(p, job, 3, None if n % 17 == 0 else n % 5)
    under_token = "sha256:" + digest("under-budget")
    under = acquire(p, "under-budget", cost=500, token=under_token)
    assert under["openrouter_key_id"] == key
    assert p.reserve(under, under_token, "under-1", 100) == "reserved"
    p.record(under, under_token, "under-1", 60, "gen-under-1")
    assert p.reserve(under, under_token, "under-2", 50) == "reserved"
    over_token = "sha256:" + digest("over-budget")
    over = acquire(p, "over-budget", cost=100, token=over_token)
    assert p.reserve(over, over_token, "over-1", 100) == "reserved"
    p.record(over, over_token, "over-1", 120, "gen-over-1")  # The invoice exceeds the 100 budget.
    p.sql("analyze collection_calls", owner=True)
    p.sql("analyze collection_call_receipts", owner=True)

    # Registered after the leases so it cannot become their payer.
    fresh = register(p, 3, 1, 5_000_000, proof("new-wallet", 8_000_000))[6].adapted["key_id"]
    # 812's signed-room proof answers without the full pool room read.
    assert clipped(p, fresh, 100) == (100, 0)
    # The fixture runs the exact production 799 body.
    assert body_hash(p) == BODY_799
    reference_799(p)
    old_reads = receipt_reads(p, key)
    before = compare(p)

    install(p, 937)
    install(p, 937)  # A second apply is a no-op.
    assert body_hash(p) == BODY_937
    assert compare(p) == before
    # 937 moved the proof's pin to the new body, so the proof still short-circuits.
    assert clipped(p, fresh, 100) == (100, 0)
    # 799 read a receipt for every call of the key; 937 reads only the running jobs' calls.
    new_reads = receipt_reads(p, key)
    assert old_reads > 500 and new_reads < 10, (old_reads, new_reads)

    # A damaged, missing or unhooked total falls back to the full read with the same value.
    p.sql("update collection_key_cost_totals set settled_microusd=null,unresolved_microusd=null where key_id=%s",
          (key,), owner=True)
    assert compare(p) == before
    p.sql("delete from collection_key_cost_totals where key_id=%s", (key,), owner=True)
    assert compare(p) == before
    # Rebuild the total as 831 does (831 itself pins the pre-937 proof hash).
    p.sql("""insert into collection_key_cost_totals(key_id,settled_microusd,unresolved_microusd)
             select %s,coalesce(sum(r.cost_microusd),0),coalesce(sum(c.reserved_microusd) filter(where r.cost_microusd is null),0)
             from collection_calls c left join collection_call_receipts r using(job_id,request_id) where c.key_id=%s""",
          (key, key), owner=True)
    p.sql("alter table collection_call_receipts disable trigger collection_price_original_reservation", owner=True)
    assert compare(p) == before
    p.sql("alter table collection_call_receipts enable trigger collection_price_original_reservation", owner=True)

    # New spend after 937 moves both bodies the same way.
    assert p.reserve(under, under_token, "under-3", 40) == "reserved"
    p.record(under, under_token, "under-2", 45, "gen-under-2")
    after = compare(p)
    assert after != before

    # Owner, security definer, volatility, search_path and grants are unchanged.
    assert p.sql("""select pg_get_userbyid(proowner)='lab_arena_owner' and prosecdef and provolatile='s'
                    and proconfig=array['search_path=pg_catalog'] from pg_proc where oid=%s::regprocedure""",
                 (FN,), owner=True)
    assert not p.sql("select has_function_privilege('anon',%s,'execute')", (FN,), owner=True)
