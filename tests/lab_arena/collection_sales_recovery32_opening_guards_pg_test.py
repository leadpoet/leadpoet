"""Exercise the disabled #468 opening guards on disposable PostgreSQL."""

from contextlib import closing
from hashlib import sha256
from pathlib import Path
from uuid import uuid4

from tests.lab_arena.collection_sales_recovery32_registration_pg_test import (
    test_registration_creates_only_exact_unselected_links_and_disabled_scopes as _register_468,
)
from tests.lab_arena.ranked_evaluation_vault_postgres_test import current, db, pool, ranked_pool  # noqa: F401


SQL = Path(__file__).resolve().parents[2] / "scripts/1106-sales-1000-recovery32-opening-guards.sql"
OPENING_BATCHES = (
    "pool-940634e5196116921625d2618760ca0209d4a1434d198db0cc913e9849a54966",
    "pool-8a7189834851fcb6d409c6a1add1810aa91f4a0d2849ca5c0bf4f5aa1885b246",
    "pool-49c8d0d6909eac686107271e2d6577beae7e071c4c27d342941d2ef027b79609",
)


def _install_guard_predecessor_shapes(p):
    """Install compact test-only SQL predecessors with the exact patch anchors."""
    job_guard = """
    CREATE OR REPLACE FUNCTION public.collection_evaluation_job_guard_v1()
    RETURNS trigger LANGUAGE plpgsql SECURITY DEFINER SET search_path=pg_catalog AS $function$
    DECLARE e public.collection_evaluation_rosters; b public.collection_batches; total integer;
    BEGIN
      SELECT * INTO e FROM public.collection_evaluation_rosters WHERE batch_id=NEW.batch_id;
      IF NOT FOUND THEN RETURN NEW; END IF;
      SELECT * INTO b FROM public.collection_batches WHERE batch_id=NEW.batch_id;
      total:=jsonb_array_length(b.models);
      IF NEW.mode <> 'live' OR (CASE WHEN b.batch_id='pool-0000000000000000000000000000000000000000000000000000000000000000'
          THEN total<>2 ELSE total NOT IN (72,80,96,160,200,600,800,1240,1520) END)
         OR jsonb_array_length(b.scenario_ids)<>total OR NEW.slot<0 OR NEW.slot>=total
         OR NEW.attempt IS DISTINCT FROM 1 THEN
        RAISE EXCEPTION 'test job outside roster';
      END IF;
      IF b.models->NEW.slot::integer IS DISTINCT FROM to_jsonb(NEW.model)
         OR b.scenario_ids->NEW.slot::integer IS DISTINCT FROM to_jsonb(NEW.scenario_id)
         OR (e.slot_caps->>NEW.model)::bigint IS DISTINCT FROM NEW.budget_microusd THEN
        RAISE EXCEPTION 'test job differs from roster';
      END IF;
 RETURN NEW;
END $function$;
    """
    consume = """
    CREATE OR REPLACE FUNCTION public.collection_consume_evaluation_request_v1(
      p_job uuid,p_lease text,p_request text,p_hash text,p_envelope_hash text,p_hotkey text,
      p_model text,p_route text,p_minimum bigint,p_boot uuid,p_batch text,p_scenario text,
      p_previous_transcript_prefix_sha256 text,p_previous_assistant_content_sha256 text)
    RETURNS jsonb LANGUAGE plpgsql SECURITY DEFINER SET search_path=pg_catalog AS $function$
    DECLARE e public.collection_evaluation_rosters; j public.collection_jobs; b public.collection_batches;
      turn_number integer; total integer;
    BEGIN
      IF p_request IS NULL OR p_request !~ '^eval-([0-9]|[1-5][0-9]|6[0-3])$' OR p_batch IS NULL THEN RETURN NULL; END IF;
      turn_number:=substring(p_request from 6)::integer;
      IF NOT EXISTS (SELECT FROM public.collection_evaluation_rosters WHERE batch_id=p_batch)
        OR NOT EXISTS (SELECT FROM public.collection_batches WHERE batch_id=p_batch AND mode='live') THEN RETURN NULL; END IF;
      SELECT * INTO e FROM public.collection_evaluation_rosters WHERE batch_id=p_batch;
      SELECT * INTO b FROM public.collection_batches WHERE batch_id=p_batch AND mode='live';
      total:=jsonb_array_length(b.models);
      IF false OR (CASE WHEN b.batch_id='pool-0000000000000000000000000000000000000000000000000000000000000000'
          THEN total<>2 ELSE total NOT IN (72,80,96,160,200,600,800,1240,1520) END)
         OR jsonb_array_length(b.scenario_ids)<>total THEN RETURN NULL; END IF;
      IF turn_number >= (CASE WHEN b.batch_id='pool-0000000000000000000000000000000000000000000000000000000000000000'
          THEN 1 ELSE e.max_unique_requests END) THEN RETURN NULL; END IF;
      RETURN jsonb_build_object('batch',p_batch,'scenario',p_scenario);
    END $function$;
    """
    dispatch = """
    CREATE OR REPLACE FUNCTION public.collection_dispatch_vault_reservation_v1(
      p_job uuid,p_lease text,p_request text,p_hash text,p_envelope_hash text,p_hotkey text,
      p_model text,p_route text,p_minimum bigint,p_boot uuid)
    RETURNS jsonb LANGUAGE plpgsql SECURITY DEFINER SET search_path=pg_catalog AS $function$
    DECLARE j public.collection_jobs;
    BEGIN
      SELECT * INTO j FROM public.collection_jobs WHERE job_id=p_job;
      IF (p_model='thinkingmachines/inkling-2-mini' AND p_route='primeintellect/flex' AND j.batch_id NOT IN ('pool-0000000000000000000000000000000000000000000000000000000000000000'))
      THEN RETURN NULL; END IF;
      RETURN jsonb_build_object('authorized',true);
    END $function$;
    """
    with closing(p.driver.connect(**p.dsn)) as conn, conn.cursor() as cur:
        cur.execute("SET ROLE rate_test_migrator")
        cur.execute("GRANT CREATE ON SCHEMA public TO lab_arena_owner")
        cur.execute("SET ROLE lab_arena_owner")
        cur.execute(job_guard)
        cur.execute(consume)
        cur.execute(dispatch)
        cur.execute("SET ROLE rate_test_migrator")
        cur.execute("REVOKE CREATE ON SCHEMA public FROM lab_arena_owner")
        conn.commit()


def test_migration_is_limited_to_six_openings_and_does_not_release_scopes():
    sql = SQL.read_text()
    assert len(OPENING_BATCHES) == 3
    assert all(batch in sql for batch in OPENING_BATCHES)
    assert "NEW.slot NOT IN (0,1)" in sql
    assert "NEW.attempt IS DISTINCT FROM 1" in sql
    assert "l.first_recovery_turn=0" in sql
    assert "p_hash IS NOT DISTINCT FROM CASE WHEN turn_number=0 THEN l.parent_request_hash" in sql
    assert "sales_recovery_link" in sql
    assert "to_jsonb(l)-'created_at'" in sql
    assert "UPDATE arena_ops.approved_scopes" not in sql
    assert "enabled=true" not in sql
    assert "GRANT " not in sql
    assert "INSERT INTO public.collection_selected_slots" not in sql
    assert "INSERT INTO public.collection_jobs" not in sql
    assert "INSERT INTO public.collection_calls" not in sql
    assert "INSERT INTO public.collection_vault_dispatches" not in sql


def test_opening_guards_install_and_direct_child_wire_is_rejected(ranked_pool):
    p = ranked_pool
    _register_468(p)
    assert p.sql(
        "SELECT count(*) FROM public.collection_evaluation_recovery_links "
        "WHERE batch_id=ANY(%s) AND slot IN (0,1) AND parent_attempt=1 AND first_recovery_turn=0",
        (list(OPENING_BATCHES),), owner=True,
    ) == 6
    assert p.sql(
        "SELECT count(*) FROM public.collection_evaluation_recovery_links WHERE batch_id=ANY(%s)",
        (list(OPENING_BATCHES),), owner=True,
    ) == 11
    assert p.sql(
        "SELECT count(*) FROM arena_ops.approved_scopes "
        "WHERE purpose LIKE 'Sales 1000 recovery32 disabled group %%' "
        "AND NOT enabled AND slot_count>0 AND max_spend_microusd>0",
        owner=True,
    ) == 11
    _install_guard_predecessor_shapes(p)
    with closing(p.driver.connect(**p.dsn)) as conn, conn.cursor() as cur:
        cur.execute("SET ROLE rate_test_migrator")
        cur.execute(SQL.read_text())

    assert p.sql(
        "SELECT count(*) FROM arena_ops.approved_scopes "
        "WHERE purpose LIKE 'Sales 1000 recovery32 disabled group %%' AND enabled",
        owner=True,
    ) == 0
    assert p.sql(
        "SELECT count(*) FROM public.collection_selected_slots WHERE batch_id=ANY(%s)",
        (list(OPENING_BATCHES),), owner=True,
    ) == 0
    assert p.sql(
        "SELECT count(*) FROM public.collection_jobs WHERE batch_id=ANY(%s)",
        (list(OPENING_BATCHES),), owner=True,
    ) == 0

    consume = p.sql(
        "SELECT public.collection_consume_evaluation_request_v1(%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)",
        (
            "00000000-0000-0000-0000-000000000001", "sha256:test", "eval-0", "sha256:test",
            "sha256:test", "test-hotkey", "mistralai/mistral-5-nano", "mistral/zdr", 1,
            "00000000-0000-0000-0000-000000000002", OPENING_BATCHES[2], "SalesRecovery32d2t0-s1",
            None, None,
        ),
        owner=True,
    )
    assert consume is None

    claim = p.sql(
        "SELECT pg_get_functiondef('public.collection_governed_claim_v1(uuid,text,text,text,text,jsonb,jsonb,jsonb,jsonb,text,text,bigint,jsonb)'::regprocedure)",
        owner=True,
    )
    assert "'sales_recovery_link'" in claim
    assert "to_jsonb(l)-'created_at'" in claim


def test_parent_wire_remaps_only_for_exact_child_link_and_turn_zero_hash(ranked_pool):
    p = ranked_pool
    _register_468(p)
    _install_guard_predecessor_shapes(p)
    with closing(p.driver.connect(**p.dsn)) as conn, conn.cursor() as cur:
        cur.execute("SET ROLE rate_test_migrator")
        cur.execute(SQL.read_text())

    parent = p.sql(
        """SELECT jsonb_build_array(l.parent_batch_id,p.scenario_id,l.parent_request_hash,p.miner_hotkey,
                  p.registration_id,p.openrouter_key_id)
             FROM public.collection_evaluation_recovery_links l
             JOIN public.collection_jobs p ON p.job_id=l.parent_job_id
            WHERE l.batch_id=%s AND l.slot=0""",
        (OPENING_BATCHES[2],), owner=True,
    )
    parent_batch, parent_scenario, parent_hash, hotkey, registration_id, key_id = parent
    child_job = str(uuid4())
    lease = "sha256:" + sha256(child_job.encode()).hexdigest()
    child_batch = OPENING_BATCHES[2]
    child_scenario = "SalesRecovery32d2t0-s1"

    with closing(p.driver.connect(**p.dsn)) as conn, conn.cursor() as cur:
        cur.execute("SET ROLE lab_arena_owner")
        cur.execute(
            "INSERT INTO public.collection_selected_slots(batch_id,slot,work_rank,draw_cap) "
            "VALUES(%s,0,0,3605)",
            (child_batch,),
        )
        cur.execute("ALTER TABLE public.collection_jobs DISABLE TRIGGER collection_approved_job_price")
        cur.execute(
            """INSERT INTO public.collection_jobs
                 (job_id,batch_id,mode,network,netuid,miner_hotkey,registration_id,openrouter_key_id,
                  deepline_key_id,slot,attempt,collection_day,scenario_id,model,harness_commit,
                  budget_microusd,price_microusd,lease_token_hash,lease_expires_at,status,reward_rate_bps)
               VALUES (%s,%s,'live','finney',71,%s,%s,%s,NULL,0,1,current_date,%s,
                  'mistralai/mistral-5-nano','710f23f26484a49f71d22547100812c91faeea7a',
                  3605,3605,%s,clock_timestamp()+interval '2 hours','running',13000)""",
            (child_job, child_batch, hotkey, registration_id, key_id, child_scenario, lease),
        )
        cur.execute("ALTER TABLE public.collection_jobs ENABLE TRIGGER collection_approved_job_price")

        args = (
            child_job, lease, "eval-0", parent_hash, "sha256:" + "a" * 64, hotkey,
            "mistralai/mistral-5-nano", "mistral/zdr", 1, str(uuid4()), parent_batch,
            parent_scenario, None, None,
        )
        cur.execute(
            "SELECT public.collection_consume_evaluation_request_v1(%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)",
            args,
        )
        accepted = cur.fetchone()[0]
        assert accepted == {"batch": child_batch, "scenario": child_scenario}

        cur.execute(
            "SELECT public.collection_consume_evaluation_request_v1(%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)",
            args[:3] + ("sha256:" + "b" * 64,) + args[4:],
        )
        assert cur.fetchone()[0] is None

        cur.execute(
            "SELECT public.collection_consume_evaluation_request_v1(%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)",
            args[:10] + (child_batch, child_scenario, None, None),
        )
        assert cur.fetchone()[0] is None
        conn.rollback()
