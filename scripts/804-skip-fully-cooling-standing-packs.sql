-- A scheduling hint. Only the governed claim RPC can allocate a lease.
BEGIN;
SET LOCAL search_path=pg_catalog;
SET LOCAL lock_timeout='4s';
SET LOCAL statement_timeout='45s';
CREATE TEMP TABLE route_hint_acl ON COMMIT DROP AS
 SELECT nspacl,has_schema_privilege('lab_arena_owner','public','CREATE') AS had_create
 FROM pg_namespace WHERE nspname='public';
GRANT CREATE ON SCHEMA public TO lab_arena_owner;

CREATE OR REPLACE FUNCTION public.collection_routable_packs_v1(p_single_routes jsonb)
 RETURNS jsonb LANGUAGE plpgsql STABLE SECURITY DEFINER SET search_path=pg_catalog AS $hint$
DECLARE selected jsonb; held text[]; visible jsonb;
BEGIN
 selected:=public.collection_selected_packs_v1();
 IF selected IS NULL OR selected='[]'::jsonb THEN RETURN selected; END IF;
 SELECT array_agg(h.model) INTO held FROM public.collection_route_backoff h
 WHERE h.unavailable_until>statement_timestamp() AND p_single_routes->>h.model=h.route;
 IF held IS NULL THEN RETURN selected; END IF;

 -- Models with multiple approved routes are omitted by the client. Unknown
 -- batches still need their first native preview to register the frozen slots.
 SELECT coalesce(jsonb_agg(batch ORDER BY batch),'[]'::jsonb) INTO visible
 FROM jsonb_array_elements_text(selected) picked(batch)
 LEFT JOIN public.collection_batches b ON b.batch_id=picked.batch
 WHERE b.batch_id IS NULL OR EXISTS (
   SELECT FROM public.collection_selected_slots s WHERE s.batch_id=picked.batch
     AND ((b.models->>s.slot) IS NULL OR (b.models->>s.slot)<>ALL(held))
     AND NOT EXISTS (SELECT FROM public.collection_jobs j
                     WHERE j.batch_id=s.batch_id AND j.slot=s.slot)
 );
 RETURN visible;
END
$hint$;
ALTER FUNCTION public.collection_routable_packs_v1(jsonb) OWNER TO lab_arena_owner;
REVOKE ALL ON FUNCTION public.collection_routable_packs_v1(jsonb) FROM PUBLIC,anon,authenticated,service_role;
GRANT EXECUTE ON FUNCTION public.collection_routable_packs_v1(jsonb) TO lab_arena_service;
DO $check$
BEGIN
 IF NOT (SELECT had_create FROM pg_temp.route_hint_acl) THEN
  REVOKE CREATE ON SCHEMA public FROM lab_arena_owner;
 END IF;
 IF (SELECT nspacl FROM pg_namespace WHERE nspname='public') IS DISTINCT FROM
    (SELECT nspacl FROM pg_temp.route_hint_acl) THEN RAISE EXCEPTION 'schema privileges changed'; END IF;
END $check$;
NOTIFY pgrst, 'reload schema';
COMMIT;
