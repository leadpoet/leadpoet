-- Pause future Flash/Flex draws without changing a selection, a real cooldown,
-- or an existing job. The worker's standing roster pins Flash to this one route.
BEGIN;
SET LOCAL search_path=pg_catalog;
SET LOCAL lock_timeout='5s';
SET LOCAL statement_timeout='45s';
SELECT pg_advisory_xact_lock(hashtextextended('lab-arena-claim-control',0));
SELECT pg_advisory_xact_lock(hashtextextended('collection_claim:finney:71',0));

ALTER TABLE public.collection_worker_limit
 ADD COLUMN IF NOT EXISTS park_flash_flex boolean NOT NULL DEFAULT true;
CREATE TEMP TABLE parking_schema_810 ON COMMIT DROP AS
 SELECT nspacl,has_schema_privilege('lab_arena_owner','public','CREATE') had_create
 FROM pg_namespace WHERE nspname='public';
GRANT CREATE ON SCHEMA public TO lab_arena_owner;

-- Read once per hint or floor query. Unknown batches still need their original
-- no-spend preview to register the immutable model assigned to each draw.
CREATE OR REPLACE FUNCTION public.collection_unavailable_flash_v1()
 RETURNS text LANGUAGE sql STABLE SECURITY INVOKER SET search_path=pg_catalog AS $flash$
 SELECT 'deepseek/deepseek-v4.1-flash-1017'::text
 WHERE coalesce((SELECT park_flash_flex FROM public.collection_worker_limit WHERE singleton),true)
    OR EXISTS (SELECT FROM public.collection_route_backoff
               WHERE model='deepseek/deepseek-v4.1-flash-1017' AND route='particle-ai/us/flex'
                 AND unavailable_until>statement_timestamp())
$flash$;
ALTER FUNCTION public.collection_unavailable_flash_v1() OWNER TO lab_arena_owner;
REVOKE ALL ON FUNCTION public.collection_unavailable_flash_v1()
 FROM PUBLIC,anon,authenticated,service_role,lab_arena_service;

DO $patch$
DECLARE
 f regprocedure; marker text; addition text; definition text; attrs jsonb;
BEGIN
 -- Keep the full native allocation and all existing lease replay paths. This
 -- filter applies only when choosing a fresh standing draw in a registered pack.
 FOR f,marker,addition IN VALUES
 ('public.collection_governed_claim_v1(uuid,text,text,text,text,jsonb,jsonb,jsonb,jsonb,text,text,bigint,jsonb)'::regprocedure,
  'WHERE (p_budgets->>(p_models->>candidate.slot))::bigint<=available',
  $claim$
      AND (p_models->>candidate.slot <> 'deepseek/deepseek-v4.1-flash-1017'
           OR (p_routes->>'deepseek/deepseek-v4.1-flash-1017' = 'particle-ai/us/flex'
               AND (SELECT public.collection_unavailable_flash_v1()) IS NULL))$claim$),
 ('public.collection_visible_packs_v1(text[])'::regprocedure,
  'WHERE NOT EXISTS(SELECT FROM public.collection_jobs j WHERE j.batch_id=s.batch_id AND j.slot=s.slot)',
  $hint$
     AND (b.models->>s.slot IS NULL OR b.models->>s.slot IS DISTINCT FROM (SELECT public.collection_unavailable_flash_v1()))$hint$),
 ('public.collection_phase_grant_map_v1(text)'::regprocedure,
  'LEFT JOIN public.collection_batches b USING(batch_id)
       WHERE h.work_rank<r.work_rank',
  $floor$
         AND (b.models->>h.slot IS NULL OR b.models->>h.slot IS DISTINCT FROM (SELECT public.collection_unavailable_flash_v1())
              OR EXISTS (SELECT FROM public.collection_jobs started
                         WHERE started.batch_id=h.batch_id AND started.slot=h.slot
                           AND started.status IN ('running','ready')))$floor$)
 LOOP
   SELECT pg_get_functiondef(f),to_jsonb(p)-'prosrc' INTO STRICT definition,attrs
   FROM pg_proc p WHERE p.oid=f AND p.proowner='lab_arena_owner'::regrole;
   IF strpos(definition,marker||addition)>0 THEN CONTINUE; END IF;
   IF cardinality(string_to_array(definition,marker))<>2 THEN
     RAISE EXCEPTION 'unexpected standing route filter in %',f;
   END IF;
   EXECUTE replace(definition,marker,marker||addition);
   IF (SELECT to_jsonb(p)-'prosrc' FROM pg_proc p WHERE p.oid=f) IS DISTINCT FROM attrs THEN
     RAISE EXCEPTION 'standing function authority changed in %',f;
   END IF;
 END LOOP;
 IF NOT (SELECT had_create FROM pg_temp.parking_schema_810) THEN REVOKE CREATE ON SCHEMA public FROM lab_arena_owner; END IF;
 IF (SELECT nspacl FROM pg_namespace WHERE nspname='public') IS DISTINCT FROM (SELECT nspacl FROM pg_temp.parking_schema_810) THEN
   RAISE EXCEPTION 'public schema privileges changed';
 END IF;
END $patch$;
COMMIT;
