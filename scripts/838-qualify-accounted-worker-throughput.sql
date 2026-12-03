-- A full-width overlap proves capacity. Recent terminal work measures the
-- economics independently of the long jobs overrepresented at a busy instant.
BEGIN;
SET LOCAL search_path=pg_catalog;
SET LOCAL lock_timeout='4s';
SET LOCAL statement_timeout='30s';
SELECT pg_advisory_xact_lock(hashtextextended('collection_claim:finney:71',0));

DO $predecessor$
BEGIN
 IF NOT EXISTS (SELECT FROM pg_proc f WHERE f.oid='public.collection_worker_cohorts_v1(integer,timestamptz)'::regprocedure
    AND f.proowner='lab_arena_owner'::regrole AND NOT f.prosecdef AND f.provolatile='s'
    AND encode(sha256(convert_to(f.prosrc,'UTF8')),'hex') IN
      ('f03e55d0b64088e6f6fe7bf868997e76bd202d6d1e70a65fc386e80d0b7ae04c','03072750f0c85ad2a895073233319aa51ea14c9ae4385b63c2add3825be74ec4')) THEN RAISE EXCEPTION 'unexpected funded cohort policy'; END IF;
END $predecessor$;

CREATE OR REPLACE FUNCTION public.collection_worker_cohorts_v1(p_tier integer,p_since timestamptz)
RETURNS TABLE(anchor_at timestamptz,job_ids uuid[])
LANGUAGE sql STABLE SECURITY INVOKER SET search_path=pg_catalog AS $cohorts$
 WITH jobs AS MATERIALIZED (
   SELECT j.job_id,j.created_at,j.finished_at,j.status,j.price_microusd,j.artifact_sha256,
          j.openrouter_key_id,j.deepline_key_id,j.reward_rate_bps,j.quality->>'training_status' AS grade,
          g.concurrent_claims,g.model,g.route
   FROM public.collection_governed_jobs g JOIN public.collection_jobs j USING(job_id)
   WHERE g.tier=p_tier AND j.mode='live' AND j.batch_id LIKE 'pool-%'
     AND j.created_at>=greatest(p_since,statement_timestamp()-interval '24 hours')
 ), recent AS MATERIALIZED (
   SELECT * FROM jobs
   WHERE p_tier>=66 AND finished_at>=statement_timestamp()-interval '1 hour'
     AND status IN ('accepted','failed','rejected')
   ORDER BY finished_at DESC,job_id DESC LIMIT (CASE WHEN p_tier IN (66,128,256,512) THEN 4*p_tier ELSE 0 END)
 ), accounted AS (
   SELECT j.status,j.price_microusd,b.exposure,
          CASE WHEN j.status='accepted' THEN
            j.artifact_sha256 IS NOT NULL AND j.grade IN ('accepted','code_rejected')
            AND j.reward_rate_bps IN (12500,13000,15000) AND b.priced=b.calls AND b.exposure>0
            AND j.price_microusd=ceil(b.exposure*j.reward_rate_bps/10000)
          ELSE j.price_microusd=0 END AND b.valid AS valid
   FROM recent j CROSS JOIN LATERAL (
     SELECT count(*) AS calls,count(r.cost_microusd) AS priced,
            coalesce(sum(coalesce(r.cost_microusd,c.reserved_microusd)),0)::numeric AS exposure,
            coalesce(bool_and(((c.provider='openrouter' AND c.key_id IS NOT DISTINCT FROM j.openrouter_key_id)
                         OR (c.provider='deepline' AND c.key_id IS NOT DISTINCT FROM j.deepline_key_id))
                         AND (r.cost_microusd IS NOT NULL OR u.request_id IS NOT NULL)),true) AS valid
     FROM public.collection_calls c
     LEFT JOIN public.collection_call_receipts r USING(job_id,request_id)
     LEFT JOIN public.collection_unsettled_standing_calls u USING(job_id,request_id)
     WHERE c.job_id=j.job_id AND c.key_id IS NOT NULL
   ) b
 ), anchors AS (
   SELECT DISTINCT created_at FROM jobs WHERE concurrent_claims=p_tier AND finished_at IS NOT NULL
 ), closed AS (
   SELECT a.created_at AS anchor_at,array_agg(j.job_id ORDER BY j.job_id) AS job_ids,
          min(j.finished_at) AS first_finish
   FROM anchors a JOIN jobs j ON j.created_at<=a.created_at
     AND (j.finished_at IS NULL OR j.finished_at>=a.created_at)
   GROUP BY a.created_at
   HAVING count(*)=p_tier
      AND bool_and(j.finished_at IS NOT NULL AND (
          (j.status='accepted' AND j.price_microusd>0 AND j.artifact_sha256 IS NOT NULL)
          OR (j.status IN ('failed','rejected') AND j.price_microusd=0)))
      AND CASE WHEN p_tier<66 THEN count(*) FILTER(WHERE j.status='accepted')*100>=95*p_tier
               ELSE count(*) FILTER(WHERE j.status='accepted')*2>p_tier END
      AND bool_or(j.status='accepted' AND NOT EXISTS (
        SELECT FROM public.collection_route_backoff h WHERE (h.model,h.route)=(j.model,j.route)
          AND h.unavailable_until>statement_timestamp()))
 )
 SELECT a.anchor_at,a.job_ids FROM closed a
 WHERE (p_tier<66 OR (SELECT count(*) FILTER(WHERE status='accepted')>=p_tier
         AND bool_and(valid IS TRUE) AND sum(price_microusd)>=sum(exposure) FROM accounted))
   AND NOT EXISTS (
     SELECT FROM unnest(a.job_ids) id
     WHERE NOT EXISTS (
       SELECT FROM public.collection_calls c
       LEFT JOIN public.collection_call_receipts r USING(job_id,request_id)
       WHERE c.job_id=id AND c.key_id IS NOT NULL AND c.provider='openrouter'
         AND (p_tier<66 OR (r.cost_microusd>0 AND c.created_at<a.first_finish
                AND c.key_id=(SELECT j.openrouter_key_id FROM public.collection_jobs j WHERE j.job_id=id)))
     )
   )
$cohorts$;

-- Keep the owner-only, serialized, one-tier setter and its no-op/downgrade behavior.
DO $message$
DECLARE
 fn regprocedure:='public.collection_set_worker_lanes_v1(integer)'::regprocedure;
 old_message text:='prior worker tier lacks a funded, closed cohort with 95 percent verified work on available routes';
 new_message text:='prior worker tier lacks qualifying funded overlap and recent accounted work';
 def text;
BEGIN
 SELECT pg_get_functiondef(fn) INTO STRICT def FROM pg_proc f WHERE f.oid=fn
   AND f.proowner='lab_arena_owner'::regrole AND f.prosecdef
   AND strpos(f.prosrc,'public.collection_worker_cohorts_v1(current_limit.lanes,current_limit.changed_at)')>0;
 IF strpos(def,old_message)>0 THEN EXECUTE replace(def,old_message,new_message);
 ELSIF strpos(def,new_message)=0 THEN RAISE EXCEPTION 'unexpected worker tier setter'; END IF;
 IF EXISTS (SELECT FROM pg_proc f WHERE f.oid IN (fn,'public.collection_worker_cohorts_v1(integer,timestamptz)'::regprocedure)
    AND (f.proowner<>'lab_arena_owner'::regrole OR EXISTS (
      SELECT FROM aclexplode(coalesce(f.proacl,acldefault('f',f.proowner))) a WHERE a.grantee<>f.proowner)))
 THEN RAISE EXCEPTION 'worker capacity must remain owner-only'; END IF;
END $message$;
COMMIT;
