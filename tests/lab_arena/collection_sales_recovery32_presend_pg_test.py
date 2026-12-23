"""A pending request must block a pre-dispatch replacement even before billing."""

from contextlib import closing
from pathlib import Path

from tests.lab_arena.collection_sales_recovery32_registration_pg_test import (
    test_registration_creates_only_exact_unselected_links_and_disabled_scopes as _register_468,
)
from tests.lab_arena.ranked_evaluation_vault_postgres_test import current, db, pool, ranked_pool  # noqa: F401

SQL = Path(__file__).resolve().parents[2] / "scripts/1117-sales-1000-recovery32-presend.sql"


def test_presend_requires_four_uncharged_untouched_leases(ranked_pool):
    p = ranked_pool
    _register_468(p)
    with closing(p.driver.connect(**p.dsn)) as conn, conn.cursor() as cur:
        cur.execute("SET ROLE lab_arena_owner")
        # Seed failed leases before installing the replacement proof functions.
        # This historical fixture predates admission of the continuation scenarios.
        cur.execute("ALTER TABLE public.collection_jobs DROP CONSTRAINT collection_synthetic_key_scope")
        cur.execute("ALTER TABLE public.collection_jobs DISABLE TRIGGER USER")
        cur.execute("""INSERT INTO public.collection_jobs
                       (job_id,batch_id,mode,network,netuid,miner_hotkey,registration_id,openrouter_key_id,
                        deepline_key_id,slot,attempt,collection_day,scenario_id,model,harness_commit,
                        budget_microusd,price_microusd,lease_token_hash,lease_expires_at,status,reward_rate_bps,finished_at,quality)
                       SELECT gen_random_uuid(),l.batch_id,'live','finney',71,p.miner_hotkey,p.registration_id,p.openrouter_key_id,
                         NULL,l.slot,1,current_date,b.scenario_ids->>l.slot,p.model,p.harness_commit,
                         (select sum(cap) from unnest(l.per_turn_provider_caps_microusd) cap),0,
                         'sha256:'||repeat('e',64),now()-interval '1 minute','failed',13000,now(),'{}'::jsonb
                       FROM public.collection_evaluation_recovery_links l JOIN public.collection_jobs p ON p.job_id=l.parent_job_id
                       JOIN public.collection_batches b ON b.batch_id=l.batch_id
                       WHERE l.first_recovery_turn>0 AND l.slot<2""")
        assert cur.rowcount==4
        assert cur.rowcount == 4
        cur.execute("ALTER TABLE public.collection_jobs ENABLE TRIGGER USER")
        cur.execute("SET ROLE rate_test_migrator")
        conn.commit()
        source = SQL.read_text()
        cur.execute(source[:source.index("DO $preflight$")])
        cur.execute("SET ROLE lab_arena_owner")
        eligible = """
            SELECT count(*) FROM public.collection_evaluation_recovery_links l
            WHERE arena_ops.sales_recovery32_replacement_eligible_v1(l.batch_id,l.slot)
        """
        cur.execute(eligible)
        assert cur.fetchone() == (4,)
        cur.execute("""INSERT INTO public.collection_calls(job_id,request_id,provider,key_id,request_hash,reserved_microusd)
                          SELECT j.job_id,'eval-'||l.first_recovery_turn::text,'openrouter',j.openrouter_key_id,l.parent_request_hash,1000
                          FROM public.collection_jobs j JOIN public.collection_evaluation_recovery_links l USING(batch_id,slot)
                          WHERE l.first_recovery_turn>0 and j.attempt=1""")
        assert cur.rowcount == 4
        cur.execute(eligible)
        assert cur.fetchone() == (0,)
