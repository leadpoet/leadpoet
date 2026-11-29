-- A read-only scheduling hint. The allocator still checks every slot under its lock.
BEGIN;
SET LOCAL search_path=pg_catalog;
SET LOCAL lock_timeout='5s';
SET LOCAL statement_timeout='60s';
CREATE TEMP TABLE selected_pack_acl ON COMMIT DROP AS
 SELECT nspacl,has_schema_privilege('lab_arena_owner','public','CREATE') AS had_create
 FROM pg_namespace WHERE nspname='public';
GRANT CREATE ON SCHEMA public TO lab_arena_owner;
CREATE FUNCTION public.collection_selected_packs_v1() RETURNS jsonb
 LANGUAGE sql STABLE SECURITY DEFINER SET search_path=pg_catalog AS $$
 SELECT CASE WHEN EXISTS (SELECT FROM public.collection_selected_slots)
 THEN coalesce((
   SELECT jsonb_agg(DISTINCT s.batch_id ORDER BY s.batch_id)
   FROM public.collection_selected_slots s WHERE NOT EXISTS (
    SELECT FROM public.collection_jobs j WHERE j.batch_id=s.batch_id AND j.slot=s.slot
   )
 ),'[]'::jsonb) END
$$;
ALTER FUNCTION public.collection_selected_packs_v1() OWNER TO lab_arena_owner;
REVOKE ALL ON FUNCTION public.collection_selected_packs_v1() FROM PUBLIC,anon,authenticated,service_role;
GRANT EXECUTE ON FUNCTION public.collection_selected_packs_v1() TO lab_arena_service;
DO $$ BEGIN
 IF NOT (SELECT had_create FROM pg_temp.selected_pack_acl) THEN REVOKE CREATE ON SCHEMA public FROM lab_arena_owner; END IF;
 IF (SELECT nspacl FROM pg_namespace WHERE nspname='public') IS DISTINCT FROM
    (SELECT nspacl FROM pg_temp.selected_pack_acl) THEN RAISE EXCEPTION 'schema privileges changed'; END IF;
END $$;
NOTIFY pgrst,'reload schema';
COMMIT;
