-- Capacity is proved by real overlapping funded work. A terminal provider or
-- harness failure may occupy a lane without ever earning a collection reward.
BEGIN;
SET LOCAL search_path=pg_catalog;
SET LOCAL lock_timeout='4s';
SET LOCAL statement_timeout='30s';
SELECT pg_advisory_xact_lock(hashtextextended('collection_claim:finney:71',0));
CREATE TEMP TABLE capacity_acl ON COMMIT DROP AS
 SELECT nspacl,has_schema_privilege('lab_arena_owner','public','CREATE') had_create
 FROM pg_namespace WHERE nspname='public';
GRANT CREATE ON SCHEMA public TO lab_arena_owner;

CREATE OR REPLACE FUNCTION public.collection_worker_cohorts_v1(p_tier integer,p_since timestamptz)
RETURNS TABLE(anchor_at timestamptz,job_ids uuid[])
LANGUAGE sql STABLE SECURITY INVOKER SET search_path=pg_catalog AS $cohorts$
 WITH jobs AS MATERIALIZED (
   SELECT j.job_id,j.created_at,j.finished_at,j.status,j.price_microusd,j.artifact_sha256,
          g.concurrent_claims,g.model,g.route
   FROM public.collection_governed_jobs g JOIN public.collection_jobs j USING(job_id)
   WHERE g.tier=p_tier AND j.mode='live' AND j.batch_id LIKE 'pool-%'
     AND j.created_at>=greatest(p_since,statement_timestamp()-interval '24 hours')
 ), anchors AS (
   SELECT DISTINCT created_at FROM jobs WHERE concurrent_claims=p_tier AND finished_at IS NOT NULL
 ), closed AS (
   SELECT a.created_at AS anchor_at,array_agg(j.job_id ORDER BY j.job_id) AS job_ids
   FROM anchors a JOIN jobs j ON j.created_at<=a.created_at
     AND (j.finished_at IS NULL OR j.finished_at>=a.created_at)
   GROUP BY a.created_at
   HAVING count(*)=p_tier
      AND bool_and(j.finished_at IS NOT NULL AND (
          (j.status='accepted' AND j.price_microusd>0 AND j.artifact_sha256 IS NOT NULL)
          OR (j.status IN ('failed','rejected') AND j.price_microusd=0)))
      AND count(*) FILTER(WHERE j.status='accepted')*100>=95*p_tier
      AND bool_or(j.status='accepted' AND NOT EXISTS (
        SELECT FROM public.collection_route_backoff h WHERE (h.model,h.route)=(j.model,j.route)
          AND h.unavailable_until>statement_timestamp()))
 )
 SELECT a.anchor_at,a.job_ids FROM closed a
 WHERE NOT EXISTS (
   SELECT FROM unnest(a.job_ids) id
   WHERE NOT EXISTS(SELECT FROM public.collection_calls c
                    WHERE c.job_id=id AND c.key_id IS NOT NULL AND c.provider='openrouter')
 )
$cohorts$;
ALTER FUNCTION public.collection_worker_cohorts_v1(integer,timestamptz) OWNER TO lab_arena_owner;
REVOKE ALL ON FUNCTION public.collection_worker_cohorts_v1(integer,timestamptz)
 FROM PUBLIC,anon,authenticated,service_role,lab_arena_service;

CREATE OR REPLACE FUNCTION public.collection_set_worker_lanes_v1(p_lanes integer) RETURNS integer
LANGUAGE plpgsql SECURITY DEFINER SET search_path=pg_catalog AS $set$
DECLARE
 tiers constant integer[]:=ARRAY[4,16,40,66,128,256,512];
 current_limit public.collection_worker_limit;
BEGIN
 PERFORM pg_advisory_xact_lock(hashtextextended('collection_claim:finney:71',0));
 SELECT * INTO STRICT current_limit FROM public.collection_worker_limit WHERE singleton FOR UPDATE;
 IF array_position(tiers,p_lanes) IS NULL THEN RAISE EXCEPTION 'invalid worker tier'; END IF;
 IF p_lanes>current_limit.lanes THEN
  IF array_position(tiers,p_lanes)<>array_position(tiers,current_limit.lanes::integer)+1
     OR NOT EXISTS(SELECT FROM public.collection_worker_cohorts_v1(current_limit.lanes,current_limit.changed_at))
  THEN RAISE EXCEPTION 'prior worker tier lacks a funded, closed cohort with 95 percent verified work on available routes'; END IF;
 END IF;
 UPDATE public.collection_worker_limit SET lanes=p_lanes,changed_at=clock_timestamp() WHERE singleton AND lanes<>p_lanes;
 RETURN p_lanes;
END $set$;

DO $verify$
BEGIN
 IF EXISTS (SELECT FROM pg_proc f WHERE f.oid IN ('public.collection_set_worker_lanes_v1(integer)'::regprocedure,
          'public.collection_worker_cohorts_v1(integer,timestamptz)'::regprocedure)
     AND (f.proowner <> 'lab_arena_owner'::regrole OR EXISTS (
        SELECT FROM aclexplode(coalesce(f.proacl,acldefault('f',f.proowner))) a WHERE a.grantee<>f.proowner)))
 THEN RAISE EXCEPTION 'worker capacity must remain owner-only'; END IF;
 IF NOT (SELECT had_create FROM pg_temp.capacity_acl) THEN REVOKE CREATE ON SCHEMA public FROM lab_arena_owner; END IF;
 IF (SELECT nspacl FROM pg_namespace WHERE nspname='public') IS DISTINCT FROM
    (SELECT nspacl FROM pg_temp.capacity_acl) THEN RAISE EXCEPTION 'schema privileges changed'; END IF;
END $verify$;
COMMIT;
