-- Read the existing job and signed funding projections in one bounded request.
BEGIN;
SET LOCAL search_path = pg_catalog;
SET LOCAL lock_timeout = '5s';
SET LOCAL statement_timeout = '60s';
CREATE TEMP TABLE export_roster_acl ON COMMIT DROP AS
 SELECT nspacl, has_schema_privilege('lab_arena_owner','public','CREATE') AS had_create
 FROM pg_namespace WHERE nspname='public';
GRANT CREATE ON SCHEMA public TO lab_arena_owner;

CREATE FUNCTION public.collection_export_rosters_v1(p_batches text[])
RETURNS jsonb LANGUAGE plpgsql STABLE SECURITY INVOKER SET search_path = pg_catalog AS $rosters$
BEGIN
 IF p_batches IS NULL OR cardinality(p_batches) NOT BETWEEN 1 AND 8
    OR array_ndims(p_batches) <> 1 OR
    (SELECT count(DISTINCT batch) FROM unnest(p_batches) AS ids(batch)) <> cardinality(p_batches) THEN
  RAISE EXCEPTION 'invalid collection export batch page' USING ERRCODE='22023';
 END IF;
 RETURN (SELECT jsonb_object_agg(batch, jsonb_build_object(
   'jobs', public.collection_batch_jobs_v1(batch),
   'consents', public.collection_training_consents_v1(batch)))
   FROM unnest(p_batches) AS ids(batch));
END
$rosters$;
ALTER FUNCTION public.collection_export_rosters_v1(text[]) OWNER TO lab_arena_owner;
REVOKE ALL ON FUNCTION public.collection_export_rosters_v1(text[])
 FROM PUBLIC,anon,authenticated,service_role,lab_arena_service;
GRANT EXECUTE ON FUNCTION public.collection_export_rosters_v1(text[]) TO lab_arena_service;
DO $restore$
BEGIN
 IF NOT (SELECT had_create FROM pg_temp.export_roster_acl) THEN
  REVOKE CREATE ON SCHEMA public FROM lab_arena_owner;
 END IF;
 IF (SELECT nspacl FROM pg_namespace WHERE nspname='public')
    IS DISTINCT FROM (SELECT nspacl FROM pg_temp.export_roster_acl) THEN
  RAISE EXCEPTION 'schema ACL changed';
 END IF;
END
$restore$;
NOTIFY pgrst, 'reload schema';
COMMIT;
