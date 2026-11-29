-- Replace one explicitly signed standing grant only after the new grant validates.
-- Keep the original RPC, registration lock, consent records and cost ledger.
BEGIN;
SET LOCAL search_path=pg_catalog;
SET LOCAL lock_timeout='5s';
SET LOCAL statement_timeout='60s';
SELECT pg_advisory_xact_lock(hashtextextended('collection_pool_registration',0));

DO $migration$
DECLARE
 fn regprocedure := 'public.collection_register_v1(uuid,text,text,text,jsonb,bigint,jsonb,jsonb)'::regprocedure;
 prior jsonb; definition text; old_sql text; new_sql text;
BEGIN
 SELECT pg_get_functiondef(p.oid),to_jsonb(p)-'prosrc' INTO STRICT definition,prior
 FROM pg_proc p WHERE p.oid=fn AND p.prosecdef AND p.proowner='lab_arena_owner'::regrole;
 old_sql := 'DECLARE reg public.collection_registrations;';
 new_sql := 'DECLARE reg public.collection_registrations; replacement public.collection_registrations; replacement_id uuid;';
 IF cardinality(string_to_array(definition,old_sql))<>2 THEN RAISE EXCEPTION '794 unexpected register declaration'; END IF;
 definition:=replace(definition,old_sql,new_sql);

 old_sql := ' IF EXISTS(SELECT FROM public.collection_registrations WHERE miner_hotkey=p_hotkey';
 new_sql := $replace$ IF p_consent->'body' ? 'replaces_registration_id' THEN
   IF p_mode IS DISTINCT FROM 'live' OR p_consent#>>'{body,task_scope}' IS DISTINCT FROM 'sales_sandbox'
      OR jsonb_typeof(p_consent#>'{body,replaces_registration_id}') IS DISTINCT FROM 'string'
      OR p_consent#>>'{body,replaces_registration_id}' !~ '^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$'
   THEN RETURN jsonb_build_object('error','collection_consent_invalid'); END IF;
   replacement_id:=(p_consent#>>'{body,replaces_registration_id}')::uuid;
   SELECT * INTO replacement FROM public.collection_registrations
   WHERE registration_id=replacement_id AND miner_hotkey=p_hotkey AND owner_coldkey=p_owner
     AND mode='live' AND consent#>>'{body,task_scope}'='sales_sandbox' AND revoked_at IS NULL
   FOR UPDATE;
   IF NOT FOUND THEN RETURN jsonb_build_object('error','collection_replacement_conflict'); END IF;
   -- Claiming work also locks the grant. Do not stop a paid worker's next turn.
   IF EXISTS(SELECT FROM public.collection_jobs WHERE registration_id=replacement_id
       AND status='running' AND lease_expires_at>clock_timestamp())
   THEN RETURN jsonb_build_object('error','collection_replacement_busy'); END IF;
 END IF;
$replace$ || old_sql;
 IF cardinality(string_to_array(definition,old_sql))<>2 THEN RAISE EXCEPTION '794 unexpected active-grant check'; END IF;
 definition:=replace(definition,old_sql,new_sql);

 old_sql := 'ARRAY[''terms_sha256'',''task_scope'',''credentials_sha256'',''priority'',''spend_limit_microusd'']';
 new_sql := 'ARRAY[''terms_sha256'',''task_scope'',''credentials_sha256'',''priority'',''spend_limit_microusd'',''replaces_registration_id'']';
 IF cardinality(string_to_array(definition,old_sql))<>2 THEN RAISE EXCEPTION '794 unexpected signed fields'; END IF;
 definition:=replace(definition,old_sql,new_sql);

 old_sql := ' INSERT INTO public.collection_registrations(registration_id,miner_hotkey,owner_coldkey,mode,consent,max_slots_per_utc_day)';
 new_sql := $replace$ IF replacement_id IS NOT NULL THEN
   PERFORM public.collection_revoke_v1(replacement_id,p_hotkey,p_mode);
 END IF;
$replace$ || old_sql;
 IF cardinality(string_to_array(definition,old_sql))<>2 THEN RAISE EXCEPTION '794 unexpected insertion'; END IF;
 definition:=replace(definition,old_sql,new_sql);
 -- Existing unique_violation handling rolls back revocation and insertion together.
 -- Invalid credit proof and all other exceptions also roll back the transaction.
 EXECUTE definition;
 IF (SELECT to_jsonb(p)-'prosrc' FROM pg_proc p WHERE p.oid=fn) IS DISTINCT FROM prior THEN
   RAISE EXCEPTION '794 changed registration authority';
 END IF;
END $migration$;
NOTIFY pgrst,'reload schema';
COMMIT;
