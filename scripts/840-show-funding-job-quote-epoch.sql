-- Let a miner match an accepted live job to its epoch quote. All existing
-- grants, amounts, forfeiture evidence and the original row limits are kept.
BEGIN;
SET LOCAL search_path=pg_catalog;
SET LOCAL lock_timeout='5s';
SET LOCAL statement_timeout='30s';

DO $patch$
DECLARE
 fn regprocedure:='public.collection_statement_v1(text,text)'::regprocedure;
 old text := 'j.slot,j.model,j.status,j.scenario_id,j.created_at,j.finished_at,';
 new text := old || 'CASE WHEN j.mode=''live'' AND j.status=''accepted'' THEN j.accepted_epoch+1 END AS quote_epoch,';
 definition text; attributes jsonb; previous_acl aclitem[]; had_create boolean;
BEGIN
 SELECT pg_get_functiondef(p.oid),to_jsonb(p)-'prosrc' INTO STRICT definition,attributes
 FROM pg_proc p WHERE p.oid=fn AND p.proowner='lab_arena_owner'::regrole AND p.prosecdef AND p.provolatile='s';
 IF strpos(definition,new)>0 THEN RETURN; END IF;
 IF cardinality(string_to_array(definition,old))<>2
   OR strpos(definition,'public.collection_job_payees_v1(j)')=0
   OR strpos(definition,'source_profile')=0 THEN RAISE EXCEPTION 'unexpected original miner statement'; END IF;
 SELECT nspacl,has_schema_privilege('lab_arena_owner','public','CREATE') INTO previous_acl,had_create FROM pg_namespace WHERE nspname='public';
 GRANT CREATE ON SCHEMA public TO lab_arena_owner;
 EXECUTE replace(definition,old,new);
 IF NOT had_create THEN REVOKE CREATE ON SCHEMA public FROM lab_arena_owner; END IF;
 IF (SELECT to_jsonb(p)-'prosrc' FROM pg_proc p WHERE p.oid=fn) IS DISTINCT FROM attributes
 OR (SELECT nspacl FROM pg_namespace WHERE nspname='public') IS DISTINCT FROM previous_acl
 THEN RAISE EXCEPTION 'miner statement authority changed'; END IF;
END $patch$;
COMMIT;
