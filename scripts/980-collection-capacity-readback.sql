-- Read-only aggregate for the collection watch. Never return prompts, request
-- identifiers, receipts or individual scenario identifiers to the service.
BEGIN;
SET LOCAL search_path=pg_catalog;
SET LOCAL lock_timeout='4s';
SET LOCAL statement_timeout='30s';
CREATE TEMP TABLE capacity_schema_acl ON COMMIT DROP AS
 SELECT nspacl,has_schema_privilege('lab_arena_owner','public','CREATE') AS had_create
 FROM pg_namespace WHERE nspname='public';
GRANT CREATE ON SCHEMA public TO lab_arena_owner;

CREATE OR REPLACE FUNCTION public.collection_capacity_v1() RETURNS jsonb
LANGUAGE sql STABLE SECURITY DEFINER SET search_path=pg_catalog AS $capacity$
WITH waiting AS MATERIALIZED (
 SELECT s.batch_id,s.slot FROM public.collection_selected_slots s
 WHERE s.work_rank=0 AND NOT EXISTS(
   SELECT FROM public.collection_jobs j WHERE (j.batch_id,j.slot)=(s.batch_id,s.slot))
), pending AS MATERIALIZED (
 SELECT w.*,b.models->>w.slot::integer AS model,
        b.scenario_ids->>w.slot::integer AS scenario,
        e.route_map->>(b.models->>w.slot::integer) AS route,
        e.batch_id IS NOT NULL AS evaluation
 FROM waiting w LEFT JOIN public.collection_batches b USING(batch_id)
 LEFT JOIN public.collection_evaluation_rosters e USING(batch_id)
), releases AS MATERIALIZED (
 SELECT e.batch_id,r.* FROM (SELECT DISTINCT batch_id FROM pending WHERE evaluation) e
 CROSS JOIN LATERAL public.collection_evaluation_release_v1(e.batch_id) r
), hints AS MATERIALIZED (
 SELECT * FROM public.collection_hint_slots_v1()
), evaluated AS MATERIALIZED (
 -- Seek only registered evaluation batches sharing a pending model.
 SELECT j.batch_id,j.model,j.scenario_id
 FROM public.collection_evaluation_rosters e
 CROSS JOIN LATERAL (
   SELECT a.batch_id,a.model,a.scenario_id FROM public.collection_jobs a
   WHERE a.batch_id=e.batch_id AND a.mode='live' AND a.network='finney'
     AND a.netuid=71 AND a.status='accepted' OFFSET 0
 ) j
 WHERE EXISTS (SELECT FROM pending p WHERE p.evaluation AND e.route_map ? p.model)
), matches AS MATERIALIZED (
 -- A different reasoning mode or version can use the same model and scenario.
 -- Report a possible overlap only. Never reuse a grade or alter a selection.
 SELECT DISTINCT p.batch_id,p.slot FROM pending p JOIN evaluated j
   ON j.scenario_id=p.scenario AND j.model=p.model AND j.batch_id<>p.batch_id
 WHERE p.evaluation
), inventory AS (
 SELECT p.batch_id,p.model,p.route,r.reason,r.failure_kind,r.probe_after,
    count(*) AS unissued,count(m.slot) AS possible_overlap,
    count(*) FILTER (WHERE h.batch_id IS NOT NULL AND
        (NOT p.evaluation OR p.slot=ANY(r.eligible_slots)) AND
        NOT EXISTS(SELECT FROM public.collection_route_backoff b WHERE
          (b.model,b.route)=(p.model,p.route) AND b.unavailable_until>statement_timestamp())) AS candidates
 FROM pending p LEFT JOIN releases r USING(batch_id,model)
 LEFT JOIN matches m ON (m.batch_id,m.slot)=(p.batch_id,p.slot)
 LEFT JOIN hints h ON h.batch_id=p.batch_id AND h.model IS NOT DISTINCT FROM p.model
 GROUP BY p.batch_id,p.model,p.route,r.reason,r.failure_kind,r.probe_after
), failures AS (
 -- Probe holds outlive the hourly window. A missing receipt is unresolved
 -- even after provider backoff expires. Never turn this report into a retry.
 SELECT j.batch_id,j.model,count(DISTINCT j.job_id) AS failed_attempts,
   count(*) FILTER(WHERE d.job_id IS NOT NULL) AS dispatched_calls,
   count(*) FILTER(WHERE c.job_id IS NOT NULL AND r.cost_microusd IS NULL) AS unresolved_calls,
   coalesce(sum(c.reserved_microusd) FILTER(WHERE r.cost_microusd IS NULL),0) AS reserved_microusd,
   coalesce(sum(r.cost_microusd),0) AS billed_microusd
 FROM releases h JOIN public.collection_jobs j USING(batch_id,model)
 LEFT JOIN public.collection_calls c ON c.job_id=j.job_id AND c.key_id IS NOT NULL
 LEFT JOIN public.collection_call_receipts r ON (r.job_id,r.request_id)=(c.job_id,c.request_id)
 LEFT JOIN public.collection_vault_dispatches d ON (d.job_id,d.request_id)=(c.job_id,c.request_id)
 WHERE h.reason='probe_failed_review' AND j.mode='live' AND j.network='finney' AND j.netuid=71
   AND j.status IN ('failed','expired','rejected')
 GROUP BY j.batch_id,j.model
), recent AS MATERIALIZED (
 SELECT j.job_id,j.batch_id,j.model,g.route,j.status,j.price_microusd,
        j.budget_microusd,j.reward_rate_bps,j.artifact_sha256 IS NOT NULL AS evidence,
        extract(epoch FROM j.finished_at-j.created_at) AS seconds
 FROM public.collection_jobs j LEFT JOIN public.collection_governed_jobs g USING(job_id)
 WHERE j.mode='live' AND j.network='finney' AND j.netuid=71 AND j.batch_id LIKE 'pool-%'
   AND (j.finished_at>=statement_timestamp()-interval '1 hour' OR j.status IN ('ready','running'))
), calls AS (
 SELECT c.job_id,count(*) FILTER(WHERE r.http_status=429) AS throttled,
        count(*) FILTER(WHERE r.cost_microusd IS NULL) AS unresolved,
        sum(c.reserved_microusd) FILTER(WHERE r.cost_microusd IS NULL) AS reserved,
        sum(r.cost_microusd) AS billed
 FROM recent j JOIN public.collection_calls c USING(job_id)
 LEFT JOIN public.collection_call_receipts r USING(job_id,request_id)
 WHERE c.key_id IS NOT NULL GROUP BY c.job_id
), throughput AS (
 SELECT e.batch_id,j.model,j.route,
   count(*) FILTER(WHERE j.status='accepted') AS accepted,
   count(*) FILTER(WHERE j.status='accepted' AND j.evidence AND c.unresolved=0 AND c.billed>0) AS receipted,
   count(*) FILTER(WHERE j.status='failed') AS failed,
   count(*) FILTER(WHERE j.status='rejected') AS rejected,
   count(*) FILTER(WHERE j.status='expired') AS expired,
   count(*) FILTER(WHERE j.status IN ('ready','running')) AS outstanding,
   coalesce(sum(c.throttled),0) AS http429,coalesce(sum(c.unresolved),0) AS unresolved_calls,
   coalesce(sum(c.reserved),0) AS reserved_microusd,coalesce(sum(c.billed),0) AS billed_microusd,
   coalesce(sum(j.price_microusd),0) AS rewarded_microusd,
   coalesce(sum(ceil(j.budget_microusd*j.reward_rate_bps::numeric/10000))
       FILTER(WHERE j.status IN ('ready','running')),0) AS pending_cap_microusd,
   round((percentile_cont(.95) WITHIN GROUP (ORDER BY j.seconds))::numeric,2) AS p95_seconds
 FROM recent j LEFT JOIN calls c USING(job_id)
 LEFT JOIN public.collection_evaluation_rosters e ON e.batch_id=j.batch_id
 GROUP BY e.batch_id,j.model,j.route
)
SELECT jsonb_build_object(
 'as_of',statement_timestamp(), 'lanes',public.collection_worker_lanes_v1(),
 'fundable',coalesce(public.collection_pool_fundable_v1()>0,false),
 'starts_5m',(SELECT count(*) FROM public.collection_jobs WHERE mode='live' AND network='finney'
   AND netuid=71 AND batch_id LIKE 'pool-%' AND created_at>=statement_timestamp()-interval '5 minutes'),
 'inventory',coalesce((SELECT jsonb_agg(i ORDER BY batch_id,model) FROM inventory i),'[]'::jsonb),
 'held_failures',coalesce((SELECT jsonb_agg(f ORDER BY batch_id,model) FROM failures f),'[]'::jsonb),
 'hour',coalesce((SELECT jsonb_agg(t ORDER BY batch_id,model,route) FROM throughput t),'[]'::jsonb))
$capacity$;
ALTER FUNCTION public.collection_capacity_v1() OWNER TO lab_arena_owner;
REVOKE ALL ON FUNCTION public.collection_capacity_v1() FROM PUBLIC,anon,authenticated,service_role;
GRANT EXECUTE ON FUNCTION public.collection_capacity_v1() TO lab_arena_service;
DO $check$
BEGIN
 IF to_regrole('arena_queue_priority') IS NOT NULL THEN
   REVOKE ALL ON FUNCTION public.collection_capacity_v1() FROM arena_queue_priority;
 END IF;
 IF NOT (SELECT had_create FROM pg_temp.capacity_schema_acl) THEN
   REVOKE CREATE ON SCHEMA public FROM lab_arena_owner;
 END IF;
 IF (SELECT nspacl FROM pg_namespace WHERE nspname='public') IS DISTINCT FROM
    (SELECT nspacl FROM pg_temp.capacity_schema_acl) THEN RAISE EXCEPTION 'schema ACL changed'; END IF;
END $check$;
COMMIT;
