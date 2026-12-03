"""A funding check should read the sparse original refusals and their request identities."""
from contextlib import closing
from pathlib import Path
from tests.lab_arena.collection_provider_credit_pg_test import proof, register
from tests.lab_arena.collection_single_cap_claim_pg_test import acquire, current, db, pool
from tests.lab_arena.collection_standing_pool_pg_test import digest


def test_original_funding_refusal_read_uses_tiny_index(current):
    p = current
    one = register(p, 1, 1, 8_000_000, proof("first", 7_000_000))[6].adapted["key_id"]
    two = register(p, 2, 1, 5_000_000, proof("second", 4_000_000))[6].adapted["key_id"]
    tk = "sha256:" + digest("receipt-history")
    job = acquire(p, "receipt-history", token=tk)
    assert job["openrouter_key_id"] == one
    with closing(p.driver.connect(**p.dsn)) as conn, conn.cursor() as c:
        conn.autocommit = True
        c.execute("set role lab_arena_owner")
        c.execute("""insert into collection_calls(job_id,request_id,provider,key_id,request_hash,reserved_microusd)
                     select %s,'history-'||i,'openrouter',%s,%s,1 from generate_series(1,12000)i""",
                  (job["job_id"], one, digest("history-request")))
        c.execute("""insert into collection_call_receipts(job_id,request_id,response_hash,http_status,cost_microusd)
                     select %s,'history-'||i,%s,case i when 1 then 401 when 2 then 402 else 200 end,0
                     from generate_series(1,12000)i""", (job["job_id"], digest("history-response")))
        c.execute("analyze collection_calls")
        c.execute("analyze collection_call_receipts")
        sql = """select distinct c.key_id::text from collection_call_receipts b join collection_calls c using(job_id,request_id)
                 where b.http_status in (401,402) and c.created_at>statement_timestamp()-interval '1 hour'"""
        c.execute(sql)
        before = c.fetchall()
        c.execute("select key_id::text from collection_funding_candidates_v1(null) order by 1")
        allowed = c.fetchall()
        assert before == [(one,)] and (one,) not in allowed and (two,) in allowed
        c.execute("reset role")
        c.execute("set role rate_test_migrator")
        source = Path(__file__).resolve().parents[2] / "scripts/843-index-original-funding-refusals.sql"
        for _ in range(2):
            c.execute(source.read_text())
        c.execute("reset role")
        c.execute("set role lab_arena_owner")
        c.execute(sql)
        assert c.fetchall() == before
        c.execute("select key_id::text from collection_funding_candidates_v1(null) order by 1")
        assert c.fetchall() == allowed
        c.execute("explain (analyze, buffers, format json, timing off) " + sql)
        plan = c.fetchone()[0][0]["Plan"]

        def reads(node):
            yield node
            for child in node.get("Plans", []):
                yield from reads(child)

        assert any(node.get("Index Name") == "collection_original_funding_refusals"
                   and node["Actual Rows"] == 2 for node in reads(plan))
