-- Return each export roster's digest, and its rows only when they differ from the caller's copy.
-- The exporter then skips unchanged history without trusting timestamps or caches: the digest and
-- the rows come from the same existing projections in one statement snapshot.
BEGIN;
SET LOCAL search_path = pg_catalog;
SET LOCAL lock_timeout = '5s';
SET LOCAL statement_timeout = '60s';
CREATE TEMP TABLE export_roster_acl ON COMMIT DROP AS
 SELECT nspacl, has_schema_privilege('lab_arena_owner','public','CREATE') AS had_create
 FROM pg_namespace WHERE nspname='public';
GRANT CREATE ON SCHEMA public TO lab_arena_owner;

CREATE FUNCTION public.collection_export_rosters_v2(p_batches text[], p_known text[])
RETURNS jsonb LANGUAGE plpgsql STABLE SECURITY INVOKER SET search_path = pg_catalog AS $rosters$
BEGIN
 IF p_batches IS NULL OR p_known IS NULL OR cardinality(p_batches) NOT BETWEEN 1 AND 32
    OR array_ndims(p_batches) <> 1 OR array_ndims(p_known) <> 1
    OR cardinality(p_known) <> cardinality(p_batches)
    OR (SELECT count(DISTINCT batch) FROM unnest(p_batches) AS ids(batch)) <> cardinality(p_batches)
    OR EXISTS (SELECT FROM unnest(p_known) AS k(digest) WHERE digest !~ '^[0-9a-f]{64}$') THEN
  RAISE EXCEPTION 'invalid collection export batch page' USING ERRCODE='22023';
 END IF;
 -- jsonb text output is a faithful rendering of the value, so equal digests mean equal rosters.
 -- OFFSET 0 keeps the planner from inlining the subqueries, so each projection runs
 -- once per offer: the same database work as a v1 page.
 RETURN (SELECT jsonb_object_agg(r.batch, CASE WHEN r.digest = r.known
            THEN jsonb_build_object('roster_sha256', r.digest)
            ELSE jsonb_build_object('roster_sha256', r.digest, 'jobs', r.jobs, 'consents', r.consents) END)
   FROM (SELECT x.batch, x.known, x.jobs, x.consents,
                encode(sha256(convert_to(jsonb_build_array(x.jobs, x.consents)::text, 'UTF8')), 'hex') AS digest
         FROM (SELECT ids.batch, ids.known,
                      public.collection_batch_jobs_v1(ids.batch) AS jobs,
                      public.collection_training_consents_v1(ids.batch) AS consents
               FROM unnest(p_batches, p_known) AS ids(batch, known)
               OFFSET 0) x
         OFFSET 0) r);
END
$rosters$;
ALTER FUNCTION public.collection_export_rosters_v2(text[], text[]) OWNER TO lab_arena_owner;
REVOKE ALL ON FUNCTION public.collection_export_rosters_v2(text[], text[])
 FROM PUBLIC,anon,authenticated,service_role,lab_arena_service;
GRANT EXECUTE ON FUNCTION public.collection_export_rosters_v2(text[], text[]) TO lab_arena_service;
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
