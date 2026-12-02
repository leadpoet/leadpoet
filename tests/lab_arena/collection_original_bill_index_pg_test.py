"""The online index covers original receipts, including bills received after a reservation."""
from contextlib import closing
from pathlib import Path

from tests.lab_arena.collection_provider_credit_pg_test import proof, register
from tests.lab_arena.collection_single_cap_claim_pg_test import acquire, current, db, pool
from tests.lab_arena.collection_standing_pool_pg_test import digest


def test_online_index_leaves_late_zero_and_positive_costs_intact(current):
    p = current
    register(p, 1, 1, 100_000, proof("payer", 100_000))
    token = "sha256:" + digest("index-draw")
    job = acquire(p, "original-costs", cost=1200, token=token)

    def check_totals():
        return p.sql("""select jsonb_build_array(count(c.request_id),count(r.cost_microusd),
                         coalesce(sum(greatest(r.cost_microusd,0)),0))
                       from collection_calls c left join collection_call_receipts r using(job_id,request_id)
                       where c.job_id=%s""", (job["job_id"],), owner=True)

    for request in ("bill", "free", "waiting"):
        assert p.reserve(job, token, request, 100) == "reserved"
    p.record(job, token, "bill", 23, "gen-index-first")
    p.record(job, token, "free", 0, "gen-index-zero")
    assert check_totals() == [3, 2, 23]
    path = Path(__file__).resolve().parents[2] / "scripts/826-index-original-provider-costs.sql"
    with closing(p.driver.connect(**p.dsn)) as conn, conn.cursor() as cursor:
        conn.autocommit = True
        cursor.execute("set role rate_test_migrator")
        for _ in range(2):
            cursor.execute(path.read_text())
        cursor.execute("""select i.indisvalid and i.indisready, pg_get_userbyid(c.relowner),
                          pg_get_indexdef(c.oid), i.indpred is null
                          from pg_index i join pg_class c on c.oid=i.indexrelid
                          where c.oid=to_regclass('public.collection_receipts_original_cost_idx')""")
        valid, owner, definition, all_rows = cursor.fetchone()
        assert valid and all_rows and owner == "lab_arena_owner"
        assert "ON public.collection_call_receipts USING btree (cost_microusd)" in definition
    assert check_totals() == [3, 2, 23]
    p.record(job, token, "waiting", 56, "gen-index-late")
    assert check_totals() == [3, 3, 79]
