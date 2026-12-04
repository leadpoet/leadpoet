-- Keep the miner-facing read models aligned with migration 866.
--
-- 866 is the only writer and the signed quote authority.  This follow-on
-- exposes its immutable interrupted rows in the two existing read models;
-- it does not recalculate the core quote or change any signed state.
BEGIN;
SET LOCAL search_path=pg_catalog;
SET LOCAL lock_timeout='5s';
SET LOCAL statement_timeout='60s';

DO $prereq867$
BEGIN
 IF to_regclass('public.collection_interrupted_reimbursements') IS NULL
    OR to_regprocedure('public.collection_reward_statement_v1(text)') IS NULL
    OR to_regprocedure('public.collection_public_miners_v1(text)') IS NULL
    OR to_regprocedure('public.collection_job_payees_v1(public.collection_jobs)') IS NULL
    OR to_regprocedure('public.collection_reimbursement_payable_v1(bigint,text)') IS NULL THEN
  RAISE EXCEPTION '867 requires the 866 reimbursement ledger, eligibility function and current reward read models';
 END IF;
END $prereq867$;

-- The private statement keeps the old six fields byte-for-byte for ordinary
-- epochs.  Reimbursement epochs additionally report the original provider
-- cost and its signed-rate reward target.  The 100-epoch limit is applied
-- after accepted and interrupted rows are combined, so a new adjustment cannot
-- displace or duplicate an epoch in a later consumer.
CREATE OR REPLACE FUNCTION public.collection_reward_statement_v1(p_hotkey text) RETURNS jsonb
 LANGUAGE sql STABLE SECURITY DEFINER SET search_path=pg_catalog AS $statement867$
 WITH source_rows AS (
  SELECT j.accepted_epoch+1 epoch,
         sum(share.price_microusd)::bigint quote,
         0::bigint reimbursement_cost,
         0::bigint reimbursement_target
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
         sum(r.reward_microusd)::bigint
  FROM public.collection_interrupted_reimbursements r
  JOIN public.collection_jobs j USING(job_id)
  WHERE r.miner_hotkey=p_hotkey AND j.status='failed' AND j.mode='live'
    AND public.collection_reimbursement_payable_v1(r.source_epoch,r.miner_hotkey)
  GROUP BY r.source_epoch
 ), recent AS (
  SELECT epoch,sum(quote)::bigint quote,
         sum(reimbursement_cost)::bigint reimbursement_cost,
         sum(reimbursement_target)::bigint reimbursement_target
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
   ORDER BY epoch DESC),'[]')
 FROM amounts
$statement867$;

ALTER FUNCTION public.collection_reward_statement_v1(text) OWNER TO lab_arena_owner;

-- The public roster remains page-first and keeps its funded-run semantics.
-- Only the epoch quote aggregation gains the exact 866 interrupted rows; the
-- source job is already in the page's jobs CTE, so reimbursement cannot add a
-- phantom miner or move the cursor.
CREATE OR REPLACE FUNCTION public.collection_public_miners_v1(p_after text) RETURNS jsonb
LANGUAGE sql STABLE SECURITY DEFINER SET search_path=pg_catalog AS $public867$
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
$public867$;

ALTER FUNCTION public.collection_public_miners_v1(text) OWNER TO lab_arena_owner;
NOTIFY pgrst,'reload schema';
COMMIT;
