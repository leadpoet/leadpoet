-- Apply provider backoff and standing funding eligibility to the same unissued
-- slot. Two different slots cannot jointly make an otherwise blocked pack ready.
BEGIN;
SET LOCAL search_path=pg_catalog;
SET LOCAL lock_timeout='4s';
SET LOCAL statement_timeout='30s';
CREATE TEMP TABLE hint_schema_809 ON COMMIT DROP AS
 SELECT nspacl,has_schema_privilege('lab_arena_owner','public','CREATE') had_create
 FROM pg_namespace WHERE nspname='public';
GRANT CREATE ON SCHEMA public TO lab_arena_owner;

CREATE OR REPLACE FUNCTION public.collection_visible_packs_v1(p_held text[])
 RETURNS jsonb LANGUAGE sql STABLE SECURITY INVOKER SET search_path=pg_catalog AS $visible$
 WITH caps AS MATERIALIZED (
   SELECT public.collection_phase_grant_map_v1(NULL) rooms,
     CASE WHEN EXISTS (SELECT FROM public.collection_selected_slots WHERE work_rank>0)
          THEN public.collection_pool_fundable_v1() END max_available
 )
 SELECT CASE WHEN EXISTS(SELECT FROM public.collection_selected_slots) THEN coalesce((
   SELECT jsonb_agg(DISTINCT s.batch_id ORDER BY s.batch_id)
   FROM public.collection_selected_slots s CROSS JOIN caps
   LEFT JOIN public.collection_batches b ON b.batch_id=s.batch_id
   WHERE NOT EXISTS(SELECT FROM public.collection_jobs j WHERE j.batch_id=s.batch_id AND j.slot=s.slot)
     AND (caps.max_available IS NULL OR s.draw_cap IS NULL OR s.draw_cap<=caps.max_available OR b.batch_id IS NULL)
     AND (caps.rooms->s.work_rank::text IS NULL OR s.draw_cap<=(caps.rooms->s.work_rank::text->>'maximum')::bigint)
     AND (p_held IS NULL OR b.models->>s.slot IS NULL OR (b.models->>s.slot)<>ALL(p_held))
 ),'[]'::jsonb) END
$visible$;
ALTER FUNCTION public.collection_visible_packs_v1(text[]) OWNER TO lab_arena_owner;
REVOKE ALL ON FUNCTION public.collection_visible_packs_v1(text[])
 FROM PUBLIC,anon,authenticated,service_role,lab_arena_service;

CREATE OR REPLACE FUNCTION public.collection_selected_packs_v1()
 RETURNS jsonb LANGUAGE sql STABLE SECURITY DEFINER SET search_path=pg_catalog AS $selected$
 SELECT public.collection_visible_packs_v1(NULL)
$selected$;
CREATE OR REPLACE FUNCTION public.collection_routable_packs_v1(p_single_routes jsonb)
 RETURNS jsonb LANGUAGE sql STABLE SECURITY DEFINER SET search_path=pg_catalog AS $routable$
 SELECT public.collection_visible_packs_v1(array_agg(h.model))
 FROM public.collection_route_backoff h
 WHERE h.unavailable_until>statement_timestamp() AND p_single_routes->>h.model=h.route
$routable$;
DO $verify$
BEGIN
 IF EXISTS(SELECT FROM pg_proc p WHERE p.oid IN (
   'public.collection_selected_packs_v1()'::regprocedure,'public.collection_routable_packs_v1(jsonb)'::regprocedure)
   AND (p.proowner<>'lab_arena_owner'::regrole OR NOT p.prosecdef OR
    NOT has_function_privilege('lab_arena_service',p.oid,'execute') OR
    has_function_privilege('anon',p.oid,'execute') OR has_function_privilege('authenticated',p.oid,'execute')
    OR has_function_privilege('service_role',p.oid,'execute'))) THEN RAISE EXCEPTION 'standing hint authority changed'; END IF;
 IF NOT (SELECT had_create FROM pg_temp.hint_schema_809) THEN REVOKE CREATE ON SCHEMA public FROM lab_arena_owner; END IF;
 IF (SELECT nspacl FROM pg_namespace WHERE nspname='public') IS DISTINCT FROM
    (SELECT nspacl FROM pg_temp.hint_schema_809) THEN RAISE EXCEPTION 'public schema privileges changed'; END IF;
END $verify$;
NOTIFY pgrst, 'reload schema';
COMMIT;
