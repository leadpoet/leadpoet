-- List the finished, labelled live research jobs, so the research training export can find
-- every one of them without operator pack files. Read-only: one row per accepted job whose
-- batch was frozen under a live research grant. A job with no training label (a failed or
-- incomplete run) is not listed, because it has no positive or negative example to export.
--
-- Also report the epoch room a research claim compares its budget with, the same expression
-- collection_governed_claim_v1 uses for licensed research. A waiting research run reads it only to
-- decide whether briefly holding standing claim admission can help; the claim still decides.
BEGIN;
SET LOCAL search_path = pg_catalog;
SET LOCAL lock_timeout = '5s';
SET LOCAL statement_timeout = '60s';
CREATE TEMP TABLE research_export_roster_acl ON COMMIT DROP AS
 SELECT nspacl, has_schema_privilege('lab_arena_owner','public','CREATE') AS had_create
 FROM pg_namespace WHERE nspname='public';
GRANT CREATE ON SCHEMA public TO lab_arena_owner;

CREATE FUNCTION public.collection_research_export_jobs_v1(p_terms text[])
RETURNS jsonb LANGUAGE plpgsql STABLE SECURITY DEFINER SET search_path = pg_catalog AS $roster$
BEGIN
 IF p_terms IS NULL OR array_ndims(p_terms) <> 1 OR cardinality(p_terms) NOT BETWEEN 1 AND 8
    OR EXISTS (SELECT FROM unnest(p_terms) AS t(digest) WHERE digest IS NULL OR digest !~ '^sha256:[0-9a-f]{64}$') THEN
  RAISE EXCEPTION 'invalid research grant terms' USING ERRCODE='22023';
 END IF;
 RETURN (SELECT coalesce(jsonb_agg(jsonb_build_object(
            'batch_id', j.batch_id, 'job_id', j.job_id, 'harness_commit', j.harness_commit,
            'training_status', j.quality->>'training_status', 'finished_at', j.finished_at)
          ORDER BY j.finished_at, j.job_id), '[]'::jsonb)
   FROM public.collection_batches b
   JOIN public.collection_jobs j ON j.batch_id = b.batch_id
   WHERE b.experiment_terms_hash = ANY (p_terms) AND b.mode = 'live'
     AND j.mode = 'live' AND j.network = 'finney' AND j.netuid = 71
     AND j.status = 'accepted' AND j.scenario_id ~ '^research-'
     AND j.quality->>'training_status' IN ('accepted', 'code_rejected'));
END
$roster$;
ALTER FUNCTION public.collection_research_export_jobs_v1(text[]) OWNER TO lab_arena_owner;
REVOKE ALL ON FUNCTION public.collection_research_export_jobs_v1(text[])
 FROM PUBLIC,anon,authenticated,service_role,lab_arena_service;
GRANT EXECUTE ON FUNCTION public.collection_research_export_jobs_v1(text[]) TO lab_arena_service;
CREATE FUNCTION public.collection_research_room_v1(p_epoch bigint)
RETURNS bigint LANGUAGE sql STABLE SECURITY DEFINER SET search_path = pg_catalog AS $room$
 -- NULL unless p_epoch is the current, freshly validated epoch, as the claim requires.
 SELECT trunc(greatest(0, c.target_limit_microusd - public.collection_epoch_liability_v1(p_epoch))::numeric
              * 10000 / 13000)::bigint
 FROM public.collection_epoch_capacity c
 WHERE c.epoch = p_epoch AND c.epoch = (SELECT max(epoch) FROM public.collection_epoch_capacity)
   AND c.validated_at > clock_timestamp() - interval '5 minutes'
$room$;
ALTER FUNCTION public.collection_research_room_v1(bigint) OWNER TO lab_arena_owner;
REVOKE ALL ON FUNCTION public.collection_research_room_v1(bigint)
 FROM PUBLIC,anon,authenticated,service_role,lab_arena_service;
GRANT EXECUTE ON FUNCTION public.collection_research_room_v1(bigint) TO lab_arena_service;
DO $restore$
BEGIN
 IF NOT (SELECT had_create FROM pg_temp.research_export_roster_acl) THEN
  REVOKE CREATE ON SCHEMA public FROM lab_arena_owner;
 END IF;
 IF (SELECT nspacl FROM pg_namespace WHERE nspname='public')
    IS DISTINCT FROM (SELECT nspacl FROM pg_temp.research_export_roster_acl) THEN
  RAISE EXCEPTION 'schema ACL changed';
 END IF;
END
$restore$;
NOTIFY pgrst, 'reload schema';
COMMIT;
