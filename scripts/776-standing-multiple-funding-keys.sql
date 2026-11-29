-- Each standing grant is already signed, budgeted and revoked by registration ID.
-- Permit distinct keys on one hotkey. Older enrollment modes retain their exclusivity.
BEGIN;
SET LOCAL search_path=pg_catalog;
SET LOCAL lock_timeout='5s';
SET LOCAL statement_timeout='30s';
SELECT pg_advisory_xact_lock(hashtextextended('collection_pool_registration',0));

DO $migration$
DECLARE
 fn regprocedure := 'public.collection_register_v1(uuid,text,text,text,jsonb,bigint,jsonb,jsonb)'::regprocedure;
 prior jsonb;
 definition text;
 old_clause constant text := $old$IF EXISTS(SELECT FROM public.collection_registrations WHERE miner_hotkey=p_hotkey AND mode=p_mode AND revoked_at IS NULL)$old$;
 new_clause constant text := $new$IF EXISTS(SELECT FROM public.collection_registrations WHERE miner_hotkey=p_hotkey AND mode=p_mode AND revoked_at IS NULL
     AND (p_mode <> 'live' OR p_consent#>>'{body,task_scope}' IS DISTINCT FROM 'sales_sandbox'
          OR consent#>>'{body,task_scope}' IS DISTINCT FROM 'sales_sandbox' OR owner_coldkey IS DISTINCT FROM p_owner))$new$;
BEGIN
 SELECT pg_get_functiondef(p.oid),to_jsonb(p)-'prosrc' INTO STRICT definition,prior
 FROM pg_proc p WHERE p.oid=fn AND p.prosecdef AND p.proowner='lab_arena_owner'::regrole;
 IF cardinality(string_to_array(definition,old_clause))<>2 THEN
  RAISE EXCEPTION '776 unexpected predecessor: %',fn;
 END IF;
 EXECUTE replace(definition,old_clause,new_clause);
 IF (SELECT to_jsonb(p)-'prosrc' FROM pg_proc p WHERE p.oid=fn) IS DISTINCT FROM prior THEN
  RAISE EXCEPTION '776 changed registration function authority';
 END IF;
END $migration$;

DROP INDEX public.collection_active_miner;
CREATE UNIQUE INDEX collection_active_miner ON public.collection_registrations(miner_hotkey,mode)
 WHERE revoked_at IS NULL AND (mode <> 'live' OR consent#>>'{body,task_scope}' IS DISTINCT FROM 'sales_sandbox');
COMMIT;
