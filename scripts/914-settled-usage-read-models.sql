-- Show migration 907's settled-usage credits in the miner read models.
--
-- 907 added each failed or rejected job's settled own-key usage to the signed
-- quote (collection_reward_quotes_v1, row kind settled_usage), and validators
-- pay it. The two read models still sum only accepted jobs and 866
-- interruptions. From quote epoch 26899 on, every epoch with a credit therefore
-- differs from its signed quote and settlement receipt. The public miners page
-- and the private statement then refuse the finalized receipt and report the
-- payment as unavailable, although the chain paid it.
--
-- This adds the same rows, with the same predicates as the signed quote, to
-- both read models, as 867 did for 866. It changes no signed state, quote,
-- credit, payment or permission.
BEGIN;
SET LOCAL search_path=pg_catalog;
SET LOCAL lock_timeout='5s';
SET LOCAL statement_timeout='60s';

DO $prereq914$
BEGIN
 IF to_regclass('public.collection_settled_usage_credits') IS NULL
    OR to_regclass('public.collection_interrupted_reimbursements') IS NULL
    OR to_regprocedure('public.collection_reward_statement_v1(text)') IS NULL
    OR to_regprocedure('public.collection_public_miners_v1(text)') IS NULL
    OR to_regprocedure('public.collection_reimbursement_payable_v1(bigint,text)') IS NULL
    OR strpos(pg_get_functiondef('public.collection_reward_quotes_v1(bigint)'::regprocedure),
              'collection_settled_usage_credits')=0 THEN
  RAISE EXCEPTION '914 requires the 907 settled-usage ledger and quote and the 867 read models';
 END IF;
END $prereq914$;

-- The statement keeps every existing field. An epoch with settled usage also
-- reports that usage's provider cost and its signed-rate target, and its
-- quote_microusd includes the target, as the signed quote does.
CREATE OR REPLACE FUNCTION public.collection_reward_statement_v1(p_hotkey text) RETURNS jsonb
 LANGUAGE sql STABLE SECURITY DEFINER SET search_path=pg_catalog AS $statement914$
 WITH source_rows AS (
  SELECT j.accepted_epoch+1 epoch,
         sum(share.price_microusd)::bigint quote,
         0::bigint reimbursement_cost,
         0::bigint reimbursement_target,
         0::bigint settled_usage_cost,
         0::bigint settled_usage_target
  FROM public.collection_jobs j
  CROSS JOIN LATERAL public.collection_job_payees_v1(j) share
  WHERE j.mode='live' AND j.status='accepted'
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
$statement914$;

ALTER FUNCTION public.collection_reward_statement_v1(text) OWNER TO lab_arena_owner;

-- The public roster keeps its page, cursor and funded-run semantics. The quote
-- aggregation gains the page miners' settled-usage credits. A credit goes to the
-- funding key's owner, so it is read by payee, not through the job's miner.
CREATE OR REPLACE FUNCTION public.collection_public_miners_v1(p_after text) RETURNS jsonb
LANGUAGE sql STABLE SECURITY DEFINER SET search_path=pg_catalog AS $public914$
 WITH roster AS MATERIALIZED (
   SELECT miner_hotkey, min(created_at) joined_at
   FROM public.collection_registrations WHERE mode='live' GROUP BY miner_hotkey
 ), page AS MATERIALIZED (
   SELECT * FROM roster WHERE p_after IS NULL OR (joined_at,miner_hotkey) <
       (SELECT joined_at,miner_hotkey FROM roster WHERE miner_hotkey=p_after)
   ORDER BY joined_at DESC,miner_hotkey DESC LIMIT 26
 ), jobs AS MATERIALIZED (
   SELECT j.job_id,j.miner_hotkey,j.status,j.price_microusd,j.accepted_epoch,
     (SELECT max(c.created_at) FROM public.collection_calls c
       JOIN public.collection_call_receipts r USING(job_id,request_id)
       WHERE c.job_id=j.job_id AND r.cost_microusd>0 AND
         ((c.provider='openrouter' AND c.key_id=j.openrouter_key_id) OR
          (c.provider='deepline' AND c.key_id=j.deepline_key_id))) funded_at
   FROM public.collection_jobs j JOIN page USING(miner_hotkey)
   WHERE j.mode='live' AND j.netuid=71 AND j.network='finney'
 ), work AS (
   SELECT miner_hotkey,count(funded_at) funded_runs,max(funded_at) last_funded_at
   FROM jobs GROUP BY miner_hotkey
 ), quote_rows AS (
   SELECT jobs.miner_hotkey,jobs.accepted_epoch+1 quote_epoch,jobs.price_microusd::bigint fee
   FROM jobs
   WHERE jobs.status='accepted'
     AND NOT EXISTS(SELECT FROM public.collection_forfeited_jobs x
                    WHERE x.job_id=jobs.job_id)
     AND (jobs.miner_hotkey NOT IN (SELECT miner_hotkey FROM public.collection_open_logging_findings_v1())
       OR EXISTS(SELECT FROM public.lab_arena_accepted_weight_states w
                 WHERE w.network='finney' AND w.netuid=71 AND w.epoch=jobs.accepted_epoch+1))
   UNION ALL
   SELECT r.miner_hotkey,r.source_epoch+1,sum(r.reward_microusd)::bigint
   FROM public.collection_interrupted_reimbursements r
   JOIN jobs ON jobs.job_id=r.job_id
   WHERE jobs.status='failed'
     AND public.collection_reimbursement_payable_v1(r.source_epoch,r.miner_hotkey)
     AND (r.miner_hotkey NOT IN (SELECT miner_hotkey FROM public.collection_open_logging_findings_v1())
       OR EXISTS(SELECT FROM public.lab_arena_accepted_weight_states w
                 WHERE w.network='finney' AND w.netuid=71 AND w.epoch=r.source_epoch+1))
   GROUP BY r.miner_hotkey,r.source_epoch
   UNION ALL
   SELECT s.miner_hotkey,s.source_epoch+1,sum(s.reward_microusd)::bigint
   FROM public.collection_settled_usage_credits s
   JOIN page ON page.miner_hotkey=s.miner_hotkey
   JOIN public.collection_jobs j ON j.job_id=s.job_id
   WHERE j.status IN ('failed','rejected') AND j.mode='live'
     AND NOT EXISTS(SELECT FROM public.collection_forfeited_jobs x
                    WHERE x.job_id=s.job_id AND x.miner_hotkey=s.miner_hotkey)
     AND public.collection_reimbursement_payable_v1(s.source_epoch,s.miner_hotkey)
     AND (s.miner_hotkey NOT IN (SELECT miner_hotkey FROM public.collection_open_logging_findings_v1())
       OR EXISTS(SELECT FROM public.lab_arena_accepted_weight_states w
                 WHERE w.network='finney' AND w.netuid=71 AND w.epoch=s.source_epoch+1))
   GROUP BY s.miner_hotkey,s.source_epoch
 ), quotes AS (
   SELECT miner_hotkey,quote_epoch,sum(fee)::bigint fee
   FROM quote_rows GROUP BY miner_hotkey,quote_epoch
 ), earned AS (
   SELECT miner_hotkey,jsonb_object_agg(quote_epoch::text,fee) epochs
   FROM quotes GROUP BY miner_hotkey
 )
 SELECT coalesce(jsonb_agg(jsonb_build_object(
   'hotkey',p.miner_hotkey,'joined_at',p.joined_at,'last_funded_at',w.last_funded_at,
   'funded_runs',coalesce(w.funded_runs,0),'epochs',coalesce(e.epochs,'{}'::jsonb)
 ) ORDER BY p.joined_at DESC,p.miner_hotkey DESC),'[]'::jsonb)
 FROM page p LEFT JOIN work w USING(miner_hotkey) LEFT JOIN earned e USING(miner_hotkey)
$public914$;

ALTER FUNCTION public.collection_public_miners_v1(text) OWNER TO lab_arena_owner;
NOTIFY pgrst,'reload schema';
COMMIT;
