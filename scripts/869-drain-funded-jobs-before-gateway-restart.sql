-- The attested vault calls the gateway again on each funded request.
BEGIN;
SET LOCAL search_path=pg_catalog;
SET LOCAL lock_timeout='5s';
SET LOCAL statement_timeout='30s';
SELECT pg_advisory_xact_lock(hashtextextended('lab-arena-claim-control',0));

DO $migration$
DECLARE
    target regprocedure := 'public.lab_arena__restart_drain_state_v1()'::regprocedure;
    definition text := pg_get_functiondef(target);
    old_count constant text := $old$SELECT COUNT(*)::INTEGER INTO v_current_leased
  FROM public.lab_arena_runs WHERE status = 'leased';$old$;
    new_count constant text := old_count || $count$
  IF v_control.guard_commitment <> '' AND v_control.restart_scope IN ('gateway','all') THEN
    SELECT v_current_leased + count(*)::integer INTO v_current_leased
    FROM public.collection_jobs
    WHERE network='finney' AND netuid=71 AND mode='live' AND status='running'
      AND lease_expires_at > clock_timestamp()
      AND (openrouter_key_id IS NOT NULL OR deepline_key_id IS NOT NULL);
  END IF;$count$;
BEGIN
    IF strpos(definition, new_count) > 0 THEN
        RETURN;
    END IF;
    IF EXISTS (SELECT FROM public.lab_arena_restart_claim_control
               WHERE singleton AND guard_commitment <> '') THEN
        RAISE EXCEPTION 'a restart already owns the claim guard';
    END IF;
    IF cardinality(string_to_array(definition, old_count)) <> 2 THEN
        RAISE EXCEPTION 'unexpected restart lease count definition';
    END IF;
    EXECUTE replace(definition, old_count, new_count);
END;
$migration$;
COMMIT;
