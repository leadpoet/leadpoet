-- The public status page needs only the live run counts. Give it a readback that
-- computes those and nothing else, so it stops paying for the billing joins and the
-- per-batch review-candidate scan it discards. The work aggregate matches
-- collection_participation_v1 as amended by 758 (pool arm included), which is unchanged.
-- Never return identities, consent or key material.
BEGIN;
SET LOCAL lock_timeout='5s';
SET LOCAL statement_timeout='60s';
SET LOCAL search_path=pg_catalog;
CREATE TEMP TABLE watch_previous_acl ON COMMIT DROP AS
 SELECT nspacl,has_schema_privilege('lab_arena_owner','public','CREATE') had_create
 FROM pg_namespace WHERE nspname='public';
GRANT CREATE ON SCHEMA public TO lab_arena_owner;

CREATE FUNCTION public.collection_participation_work_v1() RETURNS jsonb
LANGUAGE sql STABLE SECURITY DEFINER SET search_path=pg_catalog AS $$
 WITH work AS (
  SELECT j.mode,CASE WHEN j.batch_id LIKE 'pool-%' THEN 'pool'
    WHEN j.batch_id LIKE 'xp-%' THEN 'correction' ELSE 'comparison' END arm,
    count(*) assigned,count(*) FILTER(WHERE j.artifact_sha256 IS NOT NULL) artifacts,
    count(*) FILTER(WHERE j.status='failed') failed,count(*) FILTER(WHERE j.status='rejected') rejected,
    count(*) FILTER(WHERE j.status='running' AND j.lease_expires_at<=statement_timestamp()) expired,
    count(*) FILTER(WHERE j.status='accepted') accepted,count(*) FILTER(WHERE j.status='ready') ready
  FROM public.collection_jobs j WHERE j.netuid=71 AND j.network='finney' GROUP BY 1,2
 )
 SELECT jsonb_build_object('work',coalesce((SELECT jsonb_agg(to_jsonb(work) ORDER BY mode,arm) FROM work),'[]'))
$$;
ALTER FUNCTION public.collection_participation_work_v1() OWNER TO lab_arena_owner;
REVOKE ALL ON FUNCTION public.collection_participation_work_v1() FROM PUBLIC,anon,authenticated,service_role,lab_arena_service;
GRANT EXECUTE ON FUNCTION public.collection_participation_work_v1() TO lab_arena_service;
DO $$ BEGIN
 IF NOT(SELECT had_create FROM pg_temp.watch_previous_acl) THEN REVOKE CREATE ON SCHEMA public FROM lab_arena_owner; END IF;
 IF (SELECT nspacl FROM pg_namespace WHERE nspname='public') IS DISTINCT FROM (SELECT nspacl FROM pg_temp.watch_previous_acl)
 THEN RAISE EXCEPTION 'unexpected schema privileges'; END IF;
END $$;
NOTIFY pgrst,'reload schema';
COMMIT;
