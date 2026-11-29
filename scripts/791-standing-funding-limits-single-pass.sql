-- Calculate normal and reserve grant headroom once per governed preview or
-- claim. Preserve the existing protected funding bounds and the epoch ceiling.
BEGIN;
SET LOCAL search_path=pg_catalog;
SET LOCAL lock_timeout='5s';
SET LOCAL statement_timeout='60s';
SELECT pg_advisory_xact_lock(hashtextextended('collection_claim:finney:71',0));
CREATE TEMP TABLE funding_limits_acl ON COMMIT DROP AS
 SELECT nspacl,has_schema_privilege('lab_arena_owner','public','CREATE') had_create
 FROM pg_namespace WHERE nspname='public';
GRANT CREATE ON SCHEMA public TO lab_arena_owner;

CREATE FUNCTION public.collection_funding_limits_v1(p_priority integer DEFAULT NULL)
 RETURNS TABLE(all_grants bigint, normal_grants bigint)
 LANGUAGE sql STABLE SECURITY DEFINER SET search_path=pg_catalog AS $limits$
 WITH funds AS MATERIALIZED (
   SELECT (r.consent#>>'{body,priority}')::integer priority,
     least(public.collection_pool_available_v1(k.key_id,NULL),balance.provider_room) room
   FROM public.collection_registrations r JOIN public.collection_keys k USING(registration_id)
   LEFT JOIN public.collection_provider_rooms_v1() balance ON balance.key_id=k.key_id
   WHERE r.mode='live' AND k.provider='openrouter' AND k.miner_hotkey=r.miner_hotkey
     AND r.revoked_at IS NULL AND k.revoked_at IS NULL AND r.consent#>>'{body,task_scope}'='sales_sandbox'
     AND (p_priority IS NULL OR (r.consent#>>'{body,priority}')::integer=p_priority)
     AND NOT EXISTS (SELECT FROM public.collection_calls c JOIN public.collection_call_receipts b USING(job_id,request_id)
        WHERE k.key_id=c.key_id AND b.http_status IN(401,402) AND c.created_at>statement_timestamp()-interval '1 hour')
 )
 SELECT coalesce(max(room),0), coalesce(max(room) FILTER(WHERE priority=1),0) FROM funds
$limits$;
ALTER FUNCTION public.collection_funding_limits_v1(integer) OWNER TO lab_arena_owner;
REVOKE ALL ON FUNCTION public.collection_funding_limits_v1(integer) FROM PUBLIC,anon,authenticated,service_role,lab_arena_service;

CREATE OR REPLACE FUNCTION public.collection_pool_fundable_v1(p_priority integer DEFAULT NULL) RETURNS bigint
 LANGUAGE sql STABLE SECURITY DEFINER SET search_path=pg_catalog AS $fundable$
 SELECT all_grants FROM public.collection_funding_limits_v1(p_priority)
$fundable$;

DO $claim$
DECLARE
 f regprocedure := 'public.collection_governed_claim_v1(uuid,text,text,text,text,jsonb,jsonb,jsonb,jsonb,text,text,bigint,jsonb)'::regprocedure;
 body text; attrs jsonb; marker text;
BEGIN
 SELECT pg_get_functiondef(f),to_jsonb(p)-'prosrc' INTO STRICT body,attrs FROM pg_proc p
 WHERE p.oid=f AND p.prosecdef AND p.proowner='lab_arena_owner'::regrole;
 marker:='available:=least(public.collection_pool_fundable_v1(),';
 IF cardinality(string_to_array(body,marker))<>2 THEN RAISE EXCEPTION 'unexpected all-grants funding call'; END IF;
 body:=replace(body,marker,'SELECT all_grants,normal_grants INTO available,normal_funds FROM public.collection_funding_limits_v1();'||E'\n     available:=least(available,');
 marker:='normal_funds:=public.collection_pool_fundable_v1(1);';
 IF cardinality(string_to_array(body,marker))<>2 THEN RAISE EXCEPTION 'unexpected normal-grants funding call'; END IF;
 EXECUTE replace(body,marker,'');
 IF (SELECT to_jsonb(p)-'prosrc' FROM pg_proc p WHERE p.oid=f) IS DISTINCT FROM attrs THEN RAISE EXCEPTION 'governed claim authority changed'; END IF;
 IF NOT (SELECT had_create FROM pg_temp.funding_limits_acl) THEN REVOKE CREATE ON SCHEMA public FROM lab_arena_owner; END IF;
 IF (SELECT nspacl FROM pg_namespace WHERE nspname='public') IS DISTINCT FROM (SELECT nspacl FROM pg_temp.funding_limits_acl) THEN
   RAISE EXCEPTION 'schema privileges changed';
 END IF;
END $claim$;
COMMIT;
