-- Stop the miner reward statement from re-reading a miner's whole job history.
--
-- collection_reward_statement_v1 builds source_rows over EVERY live job the
-- miner has ever had, calling collection_job_payees_v1 once per row, and only
-- then takes the most recent 100 epochs in the recent CTE. Per-call cost grows
-- linearly with accumulated jobs: on production the fastest one percent of
-- POST /arena/v1/collection/{operation} went 9ms (11-30) -> 329ms (12-20) on
-- flat-to-falling volume, and the slowest call reached 6.2s against the 8s
-- transport budget. 25 calls were already refused 12-09..12-12.
--
-- This bounds the three source_rows branches by a floor epoch and changes
-- nothing else: no signed state, quote, credit, payment, permission, output
-- shape or value.
--
-- Why the floor is safe. Let U be the epochs the union produces and T the
-- epochs of jobs that satisfy, by themselves, every condition branch one
-- applies: the miner's own live accepted jobs, not forfeited by them, whose
-- deepline key is absent or is the miner's own. For exactly those jobs
-- collection_job_payees_v1 takes its first branch -- the key owner is unset or
-- is the job's own miner -- and returns the job's own miner as sole payee, so
-- each member of T is a member of U. T is a subset of U by construction, not
-- by assumption, and it is the ordinary case rather than a rare one: a miner
-- funding their own work is every job that is not cross-provider research. Taking the 100th highest epoch of T therefore guarantees U
-- holds at least 100 epochs at or above it, so no epoch below it can survive
-- the ORDER BY epoch DESC LIMIT 100 and dropping those rows cannot change the
-- result. Fewer than 100 members of T yields no floor and the old unbounded
-- read.
--
-- The floor is taken only when the miner has no open logging finding. With one
-- open, the recent CTE drops epochs that have no accepted weight state, so the
-- surviving 100 can reach arbitrarily far back and no floor derived from job
-- rows is sound. Those miners keep the original unbounded behaviour exactly.
BEGIN;
SET LOCAL search_path=pg_catalog;
SET LOCAL lock_timeout='5s';
SET LOCAL statement_timeout='60s';

DO $prereq1059$
BEGIN
 IF to_regprocedure('public.collection_reward_statement_v1(text)') IS NULL
    OR to_regprocedure('public.collection_job_payees_v1(public.collection_jobs)') IS NULL
    OR to_regprocedure('public.collection_open_logging_findings_v1()') IS NULL
    OR to_regprocedure('public.collection_reimbursement_payable_v1(bigint,text)') IS NULL
    OR to_regclass('public.collection_settled_usage_credits') IS NULL
    OR strpos(pg_get_functiondef('public.collection_reward_statement_v1(text)'::regprocedure),
              'collection_settled_usage_credits')=0 THEN
  RAISE EXCEPTION '1059 requires the 914 settled-usage read models';
 END IF;
END $prereq1059$;

CREATE OR REPLACE FUNCTION public.collection_reward_statement_v1(p_hotkey text) RETURNS jsonb
 LANGUAGE sql STABLE SECURITY DEFINER SET search_path=pg_catalog AS $statement1059$
 WITH bound AS (
  SELECT CASE WHEN p_hotkey NOT IN (SELECT miner_hotkey FROM public.collection_open_logging_findings_v1())
   THEN (SELECT min(e) FROM (
          SELECT DISTINCT j.accepted_epoch e
          FROM public.collection_jobs j
          WHERE j.miner_hotkey=p_hotkey AND j.mode='live' AND j.status='accepted'
            AND j.accepted_epoch IS NOT NULL
            AND (j.deepline_key_id IS NULL
                 OR EXISTS(SELECT FROM public.collection_keys k
                           WHERE k.key_id=j.deepline_key_id AND k.miner_hotkey=p_hotkey))
            AND NOT EXISTS(SELECT FROM public.collection_forfeited_jobs x
                           WHERE x.job_id=j.job_id AND x.miner_hotkey=p_hotkey)
          ORDER BY 1 DESC LIMIT 100) t
         HAVING count(*)>=100)
   ELSE NULL::bigint
  END first_epoch
 ), source_rows AS (
  SELECT j.accepted_epoch+1 epoch,
         sum(share.price_microusd)::bigint quote,
         0::bigint reimbursement_cost,
         0::bigint reimbursement_target,
         0::bigint settled_usage_cost,
         0::bigint settled_usage_target
  FROM public.collection_jobs j
  CROSS JOIN LATERAL public.collection_job_payees_v1(j) share
  WHERE j.mode='live' AND j.status='accepted'
    AND ((SELECT first_epoch FROM bound) IS NULL
         OR j.accepted_epoch>=(SELECT first_epoch FROM bound))
    AND share.miner_hotkey=p_hotkey
    AND (j.miner_hotkey=p_hotkey OR j.deepline_key_id IN
         (SELECT key_id FROM public.collection_keys
          WHERE miner_hotkey=p_hotkey AND provider='deepline'))
    AND NOT EXISTS(SELECT FROM public.collection_forfeited_jobs x
                   WHERE x.job_id=j.job_id AND x.miner_hotkey=p_hotkey)
  GROUP BY j.accepted_epoch
  UNION ALL
  SELECT r.source_epoch+1,
         sum(r.reward_microusd)::bigint,
         sum(r.cost_microusd)::bigint,
         sum(r.reward_microusd)::bigint,
         0::bigint,
         0::bigint
  FROM public.collection_interrupted_reimbursements r
  JOIN public.collection_jobs j USING(job_id)
  WHERE r.miner_hotkey=p_hotkey AND j.status='failed' AND j.mode='live'
    AND ((SELECT first_epoch FROM bound) IS NULL
         OR r.source_epoch>=(SELECT first_epoch FROM bound))
    AND public.collection_reimbursement_payable_v1(r.source_epoch,r.miner_hotkey)
  GROUP BY r.source_epoch
  UNION ALL
  SELECT s.source_epoch+1,
         sum(s.reward_microusd)::bigint,
         0::bigint,
         0::bigint,
         sum(s.cost_microusd)::bigint,
         sum(s.reward_microusd)::bigint
  FROM public.collection_settled_usage_credits s
  JOIN public.collection_jobs j USING(job_id)
  WHERE s.miner_hotkey=p_hotkey AND j.status IN ('failed','rejected') AND j.mode='live'
    AND ((SELECT first_epoch FROM bound) IS NULL
         OR s.source_epoch>=(SELECT first_epoch FROM bound))
    AND NOT EXISTS(SELECT FROM public.collection_forfeited_jobs x
                   WHERE x.job_id=s.job_id AND x.miner_hotkey=s.miner_hotkey)
    AND public.collection_reimbursement_payable_v1(s.source_epoch,s.miner_hotkey)
  GROUP BY s.source_epoch
 ), recent AS (
  SELECT epoch,sum(quote)::bigint quote,
         sum(reimbursement_cost)::bigint reimbursement_cost,
         sum(reimbursement_target)::bigint reimbursement_target,
         sum(settled_usage_cost)::bigint settled_usage_cost,
         sum(settled_usage_target)::bigint settled_usage_target
  FROM source_rows
  WHERE p_hotkey NOT IN (SELECT miner_hotkey FROM public.collection_open_logging_findings_v1())
     OR EXISTS(SELECT FROM public.lab_arena_accepted_weight_states w
               WHERE w.network='finney' AND w.netuid=71 AND w.epoch=source_rows.epoch)
  GROUP BY epoch
  ORDER BY epoch DESC
  LIMIT 100
 ), states AS (
  SELECT recent.*,w.state_hash,w.state_doc->'reward_basis' basis
  FROM recent LEFT JOIN public.lab_arena_accepted_weight_states w ON
    w.network='finney' AND w.netuid=71 AND w.epoch=recent.epoch
 ), amounts AS (
  SELECT *, (basis->'valuation'->>'emission_microusd')::numeric budget,
     (SELECT sum(value::numeric) FROM jsonb_each_text(basis->'quotes_microusd')) total
  FROM states
 )
 SELECT coalesce(jsonb_agg(
   jsonb_build_object(
    'epoch',epoch,'quote_microusd',quote,'state_hash',state_hash,
    'emission_microusd',budget,'total_quote_microusd',total,
    'target_microusd',CASE WHEN budget IS NULL THEN NULL ELSE floor(quote*budget/greatest(budget,total)) END
   ) || CASE WHEN reimbursement_cost>0 THEN jsonb_build_object(
      'reimbursement_cost_microusd',reimbursement_cost,
      'reimbursement_target_microusd',reimbursement_target)
     ELSE '{}'::jsonb END
     || CASE WHEN settled_usage_cost>0 THEN jsonb_build_object(
      'settled_usage_cost_microusd',settled_usage_cost,
      'settled_usage_target_microusd',settled_usage_target)
     ELSE '{}'::jsonb END
   ORDER BY epoch DESC),'[]')
 FROM amounts
$statement1059$;

ALTER FUNCTION public.collection_reward_statement_v1(text) OWNER TO lab_arena_owner;
NOTIFY pgrst,'reload schema';
COMMIT;
