-- Give the generic plan the same fresh-observation window already checked by
-- the outer CASE. Match sparse funding refusals to the exact original key and
-- request once before testing candidate grants.
BEGIN;
SET LOCAL search_path=pg_catalog;
SET LOCAL lock_timeout='4s';
SET LOCAL statement_timeout='30s';
SELECT pg_advisory_xact_lock(hashtextextended('collection_claim:finney:71',0));
DO $migration$
DECLARE f regprocedure; original text; definition text; revised text; attrs jsonb; expected text; updated text;
BEGIN
 IF NOT EXISTS(SELECT FROM pg_index i WHERE i.indexrelid='public.collection_original_funding_refusals'::regclass
       AND i.indrelid='public.collection_call_receipts'::regclass AND i.indisvalid AND i.indisready)
 THEN RAISE EXCEPTION 'original funding refusal index is missing'; END IF;
 FOR f,expected,updated IN VALUES
   ('public.collection_credit_debits_v1(uuid[],timestamptz)'::regprocedure,'495b55085ba65ee040160d4521e084343b07d8a949a2ce20ab3b92a5714bf35e','a6a3d159c24488a9b4d0d0024ecbffb9d6b15a67912f2b6a4460c88a8bdce305'),
   ('public.collection_funding_candidates_v1(integer)'::regprocedure,'157fcd65580ba2f317833d0f4430252df5091a8f007f13be2fd926fb89933227','6ee1598780eecbb78cdc91bf88486b0920042239936eb5c84479806a6edc8322')
 LOOP
  SELECT p.prosrc,pg_get_functiondef(p.oid),to_jsonb(p)-'prosrc' INTO STRICT original,definition,attrs
  FROM pg_proc p WHERE p.oid=f AND p.proowner='lab_arena_owner'::regrole AND p.prosecdef=(f='public.collection_credit_debits_v1(uuid[],timestamptz)'::regprocedure) AND p.provolatile='s'
       AND p.prolang=(SELECT oid FROM pg_language WHERE lanname='sql');
  IF encode(sha256(convert_to(original,'UTF8')),'hex')=updated THEN CONTINUE; END IF;
  IF encode(sha256(convert_to(original,'UTF8')),'hex')<>expected THEN RAISE EXCEPTION 'unexpected funding source %',f; END IF;
  IF f='public.collection_credit_debits_v1(uuid[],timestamptz)'::regprocedure THEN
   revised:=replace(original,$old$WHERE j.finished_at>=at_time AND j.openrouter_key_id$old$,$new$WHERE j.finished_at>=statement_timestamp()-interval '15 minutes' AND j.finished_at>=at_time AND j.openrouter_key_id$new$);
  ELSE
   revised:=$fund$WITH refused AS MATERIALIZED (
 SELECT job_id,request_id FROM public.collection_call_receipts WHERE http_status IN (401,402)
), denied AS MATERIALIZED (
 SELECT DISTINCT c.key_id FROM refused r JOIN public.collection_calls c USING(job_id,request_id)
 WHERE c.created_at>statement_timestamp()-interval '1 hour' AND c.key_id IS NOT NULL
)

 SELECT k.key_id,(r.consent#>>'{body,priority}')::integer,
        least(k.daily_cap_microusd,balance.provider_room),balance.provider_room,r.created_at
 FROM public.collection_registrations r JOIN public.collection_keys k USING(registration_id)
 LEFT JOIN public.collection_provider_rooms_v1() balance ON balance.key_id=k.key_id
 WHERE r.mode='live' AND k.provider='openrouter' AND k.miner_hotkey=r.miner_hotkey
   AND r.revoked_at IS NULL AND k.revoked_at IS NULL AND r.consent#>>'{body,task_scope}'='sales_sandbox'
   AND (p_priority IS NULL OR (r.consent#>>'{body,priority}')::integer=p_priority)
   AND NOT EXISTS (SELECT FROM denied d WHERE d.key_id=k.key_id)
$fund$;
  END IF;
  IF encode(sha256(convert_to(revised,'UTF8')),'hex')<>updated THEN RAISE EXCEPTION 'funding rule rewrite mismatch'; END IF;
  EXECUTE replace(definition,original,revised);
  IF (SELECT to_jsonb(p)-'prosrc' FROM pg_proc p WHERE p.oid=f) IS DISTINCT FROM attrs THEN RAISE EXCEPTION 'funding authority changed'; END IF;
 END LOOP;
END
$migration$;
COMMIT;
