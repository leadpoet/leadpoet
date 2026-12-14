"""Keep the operator's aged billing count tied to the original evidence."""
from pathlib import Path

from lab_arena import store
from tests.lab_arena.collection_verified_p7_fees_test import db
from tests.lab_arena.locked_collection_pipeline_test import claim, registered


def test_aged_billing_separates_missing_receipts_and_missing_lookup_ids(db):
    pg, dsn = db

    def connect():
        connection = pg.connect(**dsn)
        connection.autocommit = True
        return connection

    service = store.PsycopgTransport(connect, role="lab_arena_service")
    job = claim(registered(service, "M"), "receipt-evidence", "P1-s1101")["job_id"]
    with pg.connect(**dsn) as connection, connection.cursor() as q:
        def billing():
            q.execute("SET LOCAL ROLE lab_arena_service")
            q.execute("SELECT public.collection_participation_v1()->'billing'")
            row, = q.fetchone()[0]
            q.execute("RESET ROLE")
            return row

        def call(name, provider_id=None, cost=None, *, age=3, receipt=True):
            q.execute(
                "INSERT INTO public.collection_calls"
                "(job_id,request_id,provider,key_id,request_hash,reserved_microusd,created_at) "
                "SELECT job_id,%s,'openrouter',openrouter_key_id,%s,40000,now()-make_interval(hours=>%s) "
                "FROM public.collection_jobs WHERE job_id=%s", (name, "a" * 64, age, job))
            if receipt:
                q.execute("INSERT INTO public.collection_call_receipts VALUES (%s,%s,%s,%s,%s,200)",
                          (job, name, "c" * 64, provider_id, cost))

        call("absent", receipt=False)
        call("no-id")
        call("invalid-id", "not a lookup id")
        call("identified", "gen-123")
        call("recent", age=1, receipt=False)
        call("priced", "gen-456", 17)
        call("second-priced", "gen-457", 9)
        call("free", cost=0)
        before = billing()
        assert (before["unresolved"], before["funded_runs"], before["miner_microusd"]) == (4, 1, 26)

        migration = (Path(__file__).resolve().parents[2] / "scripts/955-collection-billing-evidence.sql").read_text()
        connection.commit()
        q.execute(migration)
        q.execute(migration)  # A restart after commit must be harmless.
        after = billing()
        assert after.pop("unresolved_evidence") == {
            "no_receipt": 1, "no_lookup_id": 2, "with_lookup_id": 1}
        assert after == before

        # A priced receipt arriving after the report clears just that reservation.
        q.execute("INSERT INTO public.collection_call_receipts VALUES (%s,'absent',%s,'gen-late',7,200)",
                  (job, "d" * 64))
        updated = billing()
        assert (updated["unresolved"], updated["miner_microusd"]) == (3, 33)
        assert updated["unresolved_evidence"] == {
            "no_receipt": 0, "no_lookup_id": 2, "with_lookup_id": 1}
        q.execute("SELECT has_function_privilege('anon', 'public.collection_participation_v1()', 'EXECUTE')")
        assert q.fetchone() == (False,)

        rollup = (Path(__file__).resolve().parents[2] / "scripts/958-aggregate-collection-billing-by-job.sql").read_text()
        connection.commit()
        q.execute(rollup)
        q.execute(rollup)
        assert billing() == updated

        # Keep individual calls out of the global per-arm distinct-job sort.
        q.execute("SELECT prosrc FROM pg_proc WHERE oid='public.collection_participation_v1()'::regprocedure")
        q.execute("EXPLAIN (FORMAT JSON, COSTS OFF) " + q.fetchone()[0])

        def groups_by_job(plan):
            return plan.get("Group Key") == ["c.job_id"] or any(
                groups_by_job(child) for child in plan.get("Plans", []))

        assert groups_by_job(q.fetchone()[0][0]["Plan"])
