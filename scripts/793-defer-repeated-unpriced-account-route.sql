-- A failed, first generator turn with an original ID and no authoritative cost
-- stays unsettled. Three such terminal draws in five minutes pause new purchases
-- on that account/model/route only. Existing paid work and receipt lookup continue.
BEGIN;
SET LOCAL search_path=pg_catalog;
SET LOCAL lock_timeout='5s';
SET LOCAL statement_timeout='60s';
SELECT pg_advisory_xact_lock(hashtextextended('collection_claim:finney:71',0));
CREATE TEMP TABLE billing_hold_acl ON COMMIT DROP AS
 SELECT nspacl,has_schema_privilege('lab_arena_owner','public','CREATE') had_create FROM pg_namespace WHERE nspname='public';
GRANT CREATE ON SCHEMA public TO lab_arena_owner;
CREATE INDEX collection_recent_unpriced_failures ON public.collection_jobs(finished_at,job_id)
 WHERE status='failed' AND mode='live' AND batch_id LIKE 'pool-%';

-- Both the ordinary two-limit read and the exceptional scope-specific read
-- consume the same native grant predicate and one lifetime-ledger traversal.
CREATE FUNCTION public.collection_funding_grants_v1(p_priority integer DEFAULT NULL)
 RETURNS TABLE(key_id uuid, priority integer, room bigint)
 LANGUAGE sql STABLE SECURITY DEFINER SET search_path=pg_catalog AS $grants$
   SELECT k.key_id,(r.consent#>>'{body,priority}')::integer priority,
     least(public.collection_pool_available_v1(k.key_id,NULL),balance.provider_room) room
   FROM public.collection_registrations r JOIN public.collection_keys k USING(registration_id)
   LEFT JOIN public.collection_provider_rooms_v1() balance ON balance.key_id=k.key_id
   WHERE r.mode='live' AND k.provider='openrouter' AND k.miner_hotkey=r.miner_hotkey
     AND r.revoked_at IS NULL AND k.revoked_at IS NULL AND r.consent#>>'{body,task_scope}'='sales_sandbox'
     AND (p_priority IS NULL OR (r.consent#>>'{body,priority}')::integer=p_priority)
     AND NOT EXISTS (SELECT FROM public.collection_calls c JOIN public.collection_call_receipts b USING(job_id,request_id)
        WHERE k.key_id=c.key_id AND b.http_status IN(401,402) AND c.created_at>statement_timestamp()-interval '1 hour')
$grants$;
ALTER FUNCTION public.collection_funding_grants_v1(integer) OWNER TO lab_arena_owner;
REVOKE ALL ON FUNCTION public.collection_funding_grants_v1(integer) FROM PUBLIC,anon,authenticated,service_role,lab_arena_service;
CREATE OR REPLACE FUNCTION public.collection_funding_limits_v1(p_priority integer DEFAULT NULL)
 RETURNS TABLE(all_grants bigint,normal_grants bigint)
 LANGUAGE sql STABLE SECURITY DEFINER SET search_path=pg_catalog AS $ordinary$
 SELECT coalesce(max(g.room),0),coalesce(max(g.room) FILTER(WHERE g.priority=1),0)
 FROM public.collection_funding_grants_v1(p_priority) g
$ordinary$;

CREATE FUNCTION public.collection_unpriced_route_funds_v1(routes jsonb) RETURNS jsonb
 LANGUAGE plpgsql STABLE SECURITY DEFINER SET search_path=pg_catalog AS $funds$
DECLARE holds jsonb; allowed jsonb;
BEGIN
 WITH incidents AS (
  SELECT g.model,coalesce(p.account,'key:'||j.openrouter_key_id::text) account
  FROM public.collection_jobs j JOIN public.collection_governed_jobs g USING(job_id)
  JOIN public.collection_unsettled_standing_calls u ON u.job_id=j.job_id AND u.request_id='generate-1'
  JOIN public.collection_calls c ON c.job_id=u.job_id AND c.request_id=u.request_id AND c.key_id=j.openrouter_key_id
  JOIN public.collection_call_receipts r ON (r.job_id,r.request_id)=(u.job_id,u.request_id)
  LEFT JOIN public.collection_provider_credit p ON p.key_id=j.openrouter_key_id
  WHERE j.status='failed' AND j.mode='live' AND j.batch_id LIKE 'pool-%'
   AND j.finished_at>statement_timestamp()-interval '5 minutes' AND j.finished_at<=statement_timestamp()-interval '30 seconds'
   AND routes->>g.model=g.route AND c.provider='openrouter' AND r.http_status=200 AND r.cost_microusd IS NULL
   AND r.provider_id ~ '^[A-Za-z0-9][A-Za-z0-9._:-]{0,199}$'
   AND NOT EXISTS(SELECT FROM public.collection_calls sibling WHERE sibling.job_id=j.job_id AND sibling.request_id<>u.request_id)
  GROUP BY g.model,coalesce(p.account,'key:'||j.openrouter_key_id::text)
  HAVING count(DISTINCT r.provider_id)>=3
 ), by_model AS (SELECT model,jsonb_object_agg(account,true) accounts FROM incidents GROUP BY model)
 SELECT jsonb_object_agg(model,accounts) INTO holds FROM by_model;
 IF holds IS NULL THEN RETURN NULL; END IF;
 WITH grants AS MATERIALIZED (
  SELECT g.key_id,coalesce(p.account,'key:'||g.key_id::text) account,g.priority,g.room available
  FROM public.collection_funding_grants_v1(NULL) g LEFT JOIN public.collection_provider_credit p ON p.key_id=g.key_id
 ), per_model AS (
  SELECT h.model,
    coalesce(jsonb_object_agg(g.key_id,jsonb_build_array(g.available,g.priority)) FILTER(WHERE g.key_id IS NOT NULL),'{}'::jsonb) grants
  FROM jsonb_each(holds) h(model,bad) LEFT JOIN grants g ON NOT(h.bad ? g.account) AND g.available>0 GROUP BY h.model
 ) SELECT jsonb_build_object('allowed', (SELECT jsonb_object_agg(model,grants) FROM per_model),
     'all',coalesce(max(available),0),'normal',coalesce(max(available) FILTER(WHERE priority=1),0)) INTO allowed FROM grants;
 RETURN allowed;
END $funds$;
ALTER FUNCTION public.collection_unpriced_route_funds_v1(jsonb) OWNER TO lab_arena_owner;
REVOKE ALL ON FUNCTION public.collection_unpriced_route_funds_v1(jsonb) FROM PUBLIC,anon,authenticated,service_role,lab_arena_service;

DO $claim$
DECLARE f regprocedure:='public.collection_governed_claim_v1(uuid,text,text,text,text,jsonb,jsonb,jsonb,jsonb,text,text,bigint,jsonb)'::regprocedure;
 body text; attrs jsonb; marker text;
BEGIN
 SELECT pg_get_functiondef(f),to_jsonb(p)-'prosrc' INTO STRICT body,attrs FROM pg_proc p WHERE p.oid=f AND p.prosecdef AND p.proowner='lab_arena_owner'::regrole;
 marker:='spare_keys jsonb;';
 IF cardinality(string_to_array(body,marker))<>2 THEN RAISE EXCEPTION 'unexpected governed declarations'; END IF;
 body:=replace(body,marker,marker||' bill_rooms jsonb;');
 marker:='SELECT all_grants,normal_grants INTO available,normal_funds FROM public.collection_funding_limits_v1();';
 IF cardinality(string_to_array(body,marker))<>2 THEN RAISE EXCEPTION 'unexpected funding preflight'; END IF;
 body:=replace(body,marker,'bill_rooms:=public.collection_unpriced_route_funds_v1(p_routes); IF bill_rooms IS NULL THEN '||marker||$f$
     ELSE
       available:=(bill_rooms->>'all')::bigint; normal_funds:=(bill_rooms->>'normal')::bigint; bill_rooms:=bill_rooms->'allowed';
     END IF;$f$);
 marker:='LEFT JOIN public.collection_selected_slots selection ON selection.batch_id=p_batch AND selection.slot=candidate.slot';
 IF cardinality(string_to_array(body,marker))<>2 THEN RAISE EXCEPTION 'unexpected governed selection'; END IF;
 body:=replace(body,marker,marker||$bounds$
     LEFT JOIN LATERAL (
       SELECT coalesce(max(usable),0) healthy_cap,coalesce(max(usable) FILTER(WHERE priority=1),0) normal
       FROM (
         SELECT least((g.room->>0)::bigint,(phase_rooms->selection.work_rank::text->'keys'->>g.id)::bigint) usable,
                (g.room->>1)::integer priority
         FROM jsonb_each(bill_rooms->(p_models->>candidate.slot)) g(id,room)
         WHERE phase_rooms->selection.work_rank::text IS NULL OR phase_rooms->selection.work_rank::text->'keys' ? g.id
       ) healthy
       HAVING bill_rooms ? (p_models->>candidate.slot)
     ) billing ON true$bounds$);
 marker:='      AND NOT EXISTS(SELECT FROM held_routes h WHERE h.model=p_models->>candidate.slot)';
 IF cardinality(string_to_array(body,marker))<>2 THEN RAISE EXCEPTION 'unexpected provider admission'; END IF;
 body:=replace(body,marker,marker||' AND (billing.healthy_cap IS NULL OR (p_budgets->>(p_models->>candidate.slot))::bigint<=billing.healthy_cap)');
 marker:='coalesce((phase_rooms->selection.work_rank::text->>''normal'')::bigint,normal_funds)';
 IF cardinality(string_to_array(body,marker))<>2 THEN RAISE EXCEPTION 'unexpected normal key ordering'; END IF;
 body:=replace(body,marker,'coalesce(billing.normal,'||marker||')');
 marker:='AND capacity.available>=spending AND (balance.provider_room IS NULL OR balance.provider_room>=spending)';
 IF cardinality(string_to_array(body,marker))<>2 THEN RAISE EXCEPTION 'unexpected selected grant conditions'; END IF;
 EXECUTE replace(body,marker,marker||' AND (bill_rooms->generator IS NULL OR (bill_rooms->generator) ? o.key_id::text)');
 IF (SELECT to_jsonb(p)-'prosrc' FROM pg_proc p WHERE p.oid=f) IS DISTINCT FROM attrs THEN RAISE EXCEPTION 'allocator ACL changed'; END IF;
 IF NOT (SELECT had_create FROM pg_temp.billing_hold_acl) THEN REVOKE CREATE ON SCHEMA public FROM lab_arena_owner; END IF;
 IF (SELECT nspacl FROM pg_namespace WHERE nspname='public') IS DISTINCT FROM (SELECT nspacl FROM pg_temp.billing_hold_acl) THEN RAISE EXCEPTION 'schema ACL changed'; END IF;
END $claim$;
COMMIT;
