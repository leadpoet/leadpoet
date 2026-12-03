-- Return only packs with a fundable, routable candidate in the same slot.
-- A hint cannot authorize a lease, alter route backoff, or change funding.
BEGIN;
SET LOCAL search_path=pg_catalog;
SET LOCAL lock_timeout='4s';
SET LOCAL statement_timeout='30s';
SELECT pg_advisory_xact_lock(hashtextextended('collection_claim:finney:71',0));
DO $prior$
BEGIN
 IF EXISTS(SELECT FROM (VALUES
   ('public.collection_visible_packs_v1(text[])'::regprocedure, '23d73ec95f25f1bb24e7f1423512e6c06a1013ddc95f5e25e16ac34bb1abaad0','ae979669851d64e244e5aa6413c61984ffdd2260e9e9bb4c274b06bb12fc0975'),
   ('public.collection_routable_packs_v1(jsonb)'::regprocedure, '527802c6d7b0b394e3b01cbd5909cd31cfb3b3368b7859c73036e00cc57e09de','f19529c1bfd3e73ae7ba6c64166a447f2ffe689cc3b581f7e52feffb35d91286')
 ) expected(id,original,installed) JOIN pg_proc p ON p.oid=expected.id
 WHERE p.proowner<>'lab_arena_owner'::regrole
    OR encode(sha256(convert_to(p.prosrc,'UTF8')),'hex') NOT IN (expected.original,expected.installed))
 THEN RAISE EXCEPTION 'unexpected standing hint predecessor'; END IF;
END $prior$;
CREATE TEMP TABLE schema_acl_856 ON COMMIT DROP AS
 SELECT nspacl,has_schema_privilege('lab_arena_owner','public','CREATE') had_create
 FROM pg_namespace WHERE nspname='public';
GRANT CREATE ON SCHEMA public TO lab_arena_owner;

-- Reuse the established rank/cap/parking filter in both the unfiltered operator
-- view and the route-aware worker poll. A new pack may have no model row yet.
CREATE OR REPLACE FUNCTION public.collection_hint_slots_v1()
RETURNS TABLE (batch_id text,model text)
LANGUAGE sql STABLE SECURITY INVOKER SET search_path=pg_catalog AS $eligible$
 WITH caps AS MATERIALIZED (
    SELECT public.collection_phase_grant_map_v1(NULL) rooms,
           CASE WHEN EXISTS(SELECT FROM public.collection_selected_slots WHERE work_rank>0)
                THEN public.collection_pool_fundable_v1() END max_available
 )
 SELECT DISTINCT s.batch_id,b.models->>s.slot
 FROM public.collection_selected_slots s CROSS JOIN caps
 LEFT JOIN public.collection_batches b ON b.batch_id=s.batch_id
 WHERE NOT EXISTS(SELECT FROM public.collection_jobs j WHERE (j.batch_id,j.slot)=(s.batch_id,s.slot))
   AND (b.models->>s.slot IS NULL OR b.models->>s.slot IS DISTINCT FROM (SELECT public.collection_unavailable_flash_v1()))
   AND (caps.max_available IS NULL OR s.draw_cap IS NULL OR s.draw_cap<=caps.max_available OR b.batch_id IS NULL)
   AND (caps.rooms->s.work_rank::text IS NULL OR s.draw_cap<=(caps.rooms->s.work_rank::text->>'maximum')::bigint)
$eligible$;
ALTER FUNCTION public.collection_hint_slots_v1() OWNER TO lab_arena_owner;
REVOKE ALL ON FUNCTION public.collection_hint_slots_v1() FROM PUBLIC,anon,authenticated,service_role,lab_arena_service;

CREATE OR REPLACE FUNCTION public.collection_visible_packs_v1(p_held text[])
RETURNS jsonb LANGUAGE sql STABLE SECURITY INVOKER SET search_path=pg_catalog AS $visible$
 SELECT CASE WHEN EXISTS(SELECT FROM public.collection_selected_slots) THEN
  coalesce((SELECT jsonb_agg(DISTINCT s.batch_id ORDER BY s.batch_id) FROM public.collection_hint_slots_v1() s
            WHERE p_held IS NULL OR s.model IS NULL OR s.model<>ALL(p_held)),'[]'::jsonb) END
$visible$;

CREATE OR REPLACE FUNCTION public.collection_routable_packs_v1(p_single_routes jsonb)
RETURNS jsonb LANGUAGE sql STABLE SECURITY DEFINER SET search_path=pg_catalog AS $routable$
 WITH cap AS MATERIALIZED (
   SELECT max(epoch) epoch,public.collection_worker_lanes_v1() tier FROM public.collection_epoch_capacity
 ), held AS MATERIALIZED (
   -- Same route-recovery evidence as the funded claim: an expired cooldown
   -- permits another call when reported successes have caught up to in-flight work.
   SELECT h.model,h.route FROM public.collection_route_backoff h CROSS JOIN cap
   WHERE h.unavailable_until>statement_timestamp()-interval '15 minutes'
     AND (h.unavailable_until>statement_timestamp() OR
      (cap.epoch IS NOT NULL AND
       (SELECT count(*) FROM public.collection_jobs j JOIN public.collection_governed_jobs g USING(job_id)
        WHERE j.mode='live' AND j.status='running' AND (g.model,g.route)=(h.model,h.route)
          AND (NOT EXISTS(SELECT FROM public.collection_keys k WHERE k.key_id=j.openrouter_key_id AND k.revoked_at IS NOT NULL)
               OR EXISTS(SELECT FROM public.collection_calls c WHERE c.job_id=j.job_id)))
       > (SELECT count(*) FROM (SELECT FROM public.collection_jobs j JOIN public.collection_governed_jobs g USING(job_id)
           WHERE j.mode='live' AND j.status='accepted' AND j.price_microusd>0
             AND j.accepted_epoch BETWEEN cap.epoch-1 AND cap.epoch AND j.created_at>=h.unavailable_until
             AND (g.model,g.route)=(h.model,h.route) LIMIT cap.tier) proven)))
 ), guarded AS MATERIALIZED (
   SELECT model,jsonb_object_agg(route,true) routes FROM held GROUP BY model
 )
 SELECT CASE WHEN EXISTS(SELECT FROM public.collection_selected_slots) THEN coalesce((
   SELECT jsonb_agg(DISTINCT s.batch_id ORDER BY s.batch_id)
   FROM public.collection_hint_slots_v1() s LEFT JOIN guarded h ON h.model=s.model
   WHERE h.model IS NULL OR NOT coalesce(h.routes ? CASE
      WHEN s.model<>'deepseek/deepseek-v4-pro-0813' AND p_single_routes->>s.model IS NOT NULL THEN p_single_routes->>s.model
      ELSE (
        -- A reference model can have several authorized providers. Establish
        -- its route for this exact batch and model only. Missing or conflicting
        -- original records provide no ground to remove it from discovery.
        SELECT CASE WHEN min(g.route)=max(g.route) THEN min(g.route) END
        FROM public.collection_jobs j JOIN public.collection_governed_jobs g USING(job_id)
        WHERE j.batch_id=s.batch_id AND j.model=s.model AND g.model=s.model
          AND j.mode='live' AND j.netuid=71 AND j.network='finney'
      ) END,false)
 ),'[]'::jsonb) END
$routable$;
DO $verify$
BEGIN
 IF EXISTS(SELECT FROM pg_proc p WHERE p.oid='public.collection_routable_packs_v1(jsonb)'::regprocedure
       AND (p.proowner<>'lab_arena_owner'::regrole OR NOT p.prosecdef OR p.provolatile<>'s'
            OR NOT has_function_privilege('lab_arena_service',p.oid,'execute')
            OR has_function_privilege('anon',p.oid,'execute') OR has_function_privilege('authenticated',p.oid,'execute')
            OR has_function_privilege('service_role',p.oid,'execute')))
 THEN RAISE EXCEPTION 'route advisory reader authority changed'; END IF;
 IF NOT (SELECT had_create FROM schema_acl_856) THEN REVOKE CREATE ON SCHEMA public FROM lab_arena_owner; END IF;
 IF (SELECT nspacl FROM pg_namespace WHERE nspname='public') IS DISTINCT FROM (SELECT nspacl FROM schema_acl_856)
 THEN RAISE EXCEPTION 'public schema privileges changed'; END IF;
END $verify$;
COMMIT;
