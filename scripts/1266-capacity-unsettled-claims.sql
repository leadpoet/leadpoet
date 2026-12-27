-- Include failed attempts held by an unresolved bill in the private report.
-- A missing price can block the route before it ever reaches a recovery probe.
-- Keep release reasons, claims, reservations, credits and payment rules unchanged.
BEGIN;
SET LOCAL search_path=pg_catalog;
SET LOCAL lock_timeout='4s';
SET LOCAL statement_timeout='30s';

DO $patch$
DECLARE
 f constant regprocedure := 'public.collection_capacity_v1()'::regprocedure;
 prior constant text := $old$WHERE h.reason='probe_failed_review' AND j.mode='live'$old$;
 revised constant text := $new$WHERE h.reason IN ('probe_failed_review','unsettled_charge') AND j.mode='live'$new$;
 body text; attrs jsonb; schema_acl aclitem[]; had_create boolean;
BEGIN
 SELECT pg_get_functiondef(p.oid),to_jsonb(p)-'prosrc' INTO STRICT body,attrs
 FROM pg_proc p WHERE p.oid=f AND p.proowner='lab_arena_owner'::regrole AND p.prosecdef
   AND p.provolatile='s' AND p.proconfig=ARRAY['search_path=pg_catalog'];
 IF strpos(body,'count(*) FILTER(WHERE c.job_id IS NOT NULL AND r.cost_microusd IS NULL) AS unresolved_calls')=0
    OR strpos(body,'FROM releases h JOIN public.collection_jobs j USING(batch_id,model)')=0
 THEN RAISE EXCEPTION 'unexpected held billing aggregate'; END IF;
 IF cardinality(string_to_array(body,revised))=2 AND strpos(body,prior)=0 THEN RETURN; END IF;
 IF cardinality(string_to_array(body,prior))<>2 OR strpos(body,revised)>0
 THEN RAISE EXCEPTION 'unexpected capacity report'; END IF;
 SELECT nspacl,has_schema_privilege('lab_arena_owner','public','CREATE')
 INTO STRICT schema_acl,had_create FROM pg_namespace WHERE nspname='public';
 IF NOT had_create THEN GRANT CREATE ON SCHEMA public TO lab_arena_owner; END IF;
 EXECUTE replace(body,prior,revised);
 IF NOT had_create THEN REVOKE CREATE ON SCHEMA public FROM lab_arena_owner; END IF;
 IF pg_get_functiondef(f) IS DISTINCT FROM replace(body,prior,revised)
    OR (SELECT to_jsonb(p)-'prosrc' FROM pg_proc p WHERE p.oid=f) IS DISTINCT FROM attrs
    OR (SELECT nspacl FROM pg_namespace WHERE nspname='public') IS DISTINCT FROM schema_acl
 THEN RAISE EXCEPTION 'capacity report or authority changed unexpectedly'; END IF;
END $patch$;
COMMIT;
