"""The signed-cap check must find prior Deepline work even among many model-only jobs."""
from contextlib import closing
from pathlib import Path

from tests.lab_arena.collection_clipped_payer_pg_test import history
from tests.lab_arena.collection_live_gtm_research_pg_test import _claim_research, _research_enrollment
from tests.lab_arena.collection_provider_credit_pg_test import proof, register
from tests.lab_arena.collection_single_cap_claim_pg_test import current, db, first_paid, pool


def test_sparse_tool_history(current):
    p = current
    register(p, 1, 1, 8_000_000, proof("simulation", 7_000_000))
    student = first_paid(p)
    history(p, student, 256)
    enrolled = _research_enrollment(p, 0, 1, 100_000)
    assert p.rpc("register", *enrolled)["status"] == "enrolled"
    research = _claim_research(p, "licensed-history", licensed_registration=enrolled[0])
    assert research["deepline_key_id"] == enrolled[7].adapted["key_id"]

    query = """select openrouter_key_id::text from collection_jobs
               where openrouter_key_id = any(%s::uuid[]) and deepline_key_id is not null"""
    keys = [student["openrouter_key_id"], research["openrouter_key_id"]]
    migration = Path(__file__).resolve().parents[2] / "scripts/849-index-generator-tool-history.sql"
    with closing(p.driver.connect(**p.dsn)) as conn, conn.cursor() as cursor:
        conn.autocommit = True
        cursor.execute("set role rate_test_migrator")
        cursor.execute("analyze collection_jobs")
        cursor.execute(query, (keys,))
        before = cursor.fetchall()
        for _ in range(2):
            cursor.execute(migration.read_text())
        cursor.execute(query, (keys,))
        assert before == cursor.fetchall() == [(research["openrouter_key_id"],)]
        cursor.execute("explain (analyze, timing off, format json) " + query, (keys,))
        plan = cursor.fetchone()[0][0]["Plan"]
        assert plan["Index Name"] == "collection_generator_with_tool_history"
        assert plan["Actual Rows"] == 1
