-- INC-1358: the public miners roster passed the gateway's 8 s read limit again. Its first
-- page looked up the newest funded call of all ~900k jobs (~6.3 of 8.2 s), although
-- accepted jobs are funded by rule and the roster shows only each miner's newest one.
-- Count accepted jobs directly and find that one call by walking each paying key's
-- calls newest first. Other jobs keep 934's lookup. Same output; epochs are untouched.
BEGIN;
SET LOCAL search_path=pg_catalog;
SET LOCAL lock_timeout='5s';
SET LOCAL statement_timeout='60s';
DO $check1030$
BEGIN
 IF (SELECT encode(sha256(convert_to(prosrc,'UTF8')),'hex') FROM pg_proc
     WHERE oid='public.collection_public_miners_v1(text)'::regprocedure)
     NOT IN ('4dadb494b0263a3689b2a9e37c0ddb862d1308afb1669b2973511eaa1fbee719',
             '4b2b862f06892d469d0b1d66b35d086a249b3f93ad77a19b67c2e052700dbb6e') THEN
  RAISE EXCEPTION '1030 requires the verified 934 public miners reader';
 END IF;
 IF (SELECT count(*) FROM pg_index i
     JOIN (VALUES
       ('public.collection_calls_job_time',
        'CREATE INDEX collection_calls_job_time ON public.collection_calls USING btree (job_id, created_at DESC)'),
       ('public.collection_calls_key_time',
        'CREATE INDEX collection_calls_key_time ON public.collection_calls USING btree (key_id, created_at)')
     ) need(name,def) ON i.indexrelid=to_regclass(need.name)
     WHERE i.indisvalid AND i.indisready AND pg_get_indexdef(i.indexrelid)=need.def)<>2 THEN
  RAISE EXCEPTION '1030 requires the valid 722 and 933 calls indexes';
 END IF;
END $check1030$;
CREATE OR REPLACE FUNCTION public.collection_public_miners_v1(p_after text) RETURNS jsonb
LANGUAGE sql STABLE SECURITY DEFINER SET search_path=pg_catalog AS $public1030$
 WITH roster AS MATERIALIZED (
   SELECT miner_hotkey, min(created_at) joined_at
   FROM public.collection_registrations WHERE mode='live' GROUP BY miner_hotkey
 ), page AS MATERIALIZED (
   SELECT * FROM roster WHERE p_after IS NULL OR (joined_at,miner_hotkey) <
       (SELECT joined_at,miner_hotkey FROM roster WHERE miner_hotkey=p_after)
   ORDER BY joined_at DESC,miner_hotkey DESC LIMIT 26
 ), jobs AS MATERIALIZED (
   SELECT j.job_id,j.miner_hotkey,j.status,
     CASE WHEN j.status='accepted' AND j.deepline_key_id IS NOT NULL THEN
       (SELECT share.price_microusd FROM public.collection_job_payees_v1(j) share
        WHERE share.miner_hotkey=j.miner_hotkey)
     ELSE j.price_microusd END AS price_microusd,
     j.accepted_epoch,
     CASE WHEN j.status='accepted' AND j.deepline_key_id IS NULL AND j.price_microusd>0
       THEN j.openrouter_key_id END AS paid_key_id,
     -- collection_funding_guard accepts a job only with a funded openrouter call, and
     -- receipts are write-once: count an accepted, priced job without reading its calls.
     -- Every other job reads its newest funded call through 933's index.
     CASE WHEN j.status='accepted' AND j.deepline_key_id IS NULL AND j.price_microusd>0 THEN NULL ELSE
     (SELECT c.created_at FROM public.collection_calls c
       WHERE c.job_id=j.job_id AND
         ((c.provider='openrouter' AND c.key_id=j.openrouter_key_id) OR
          (c.provider='deepline' AND c.key_id=j.deepline_key_id AND EXISTS (
             SELECT FROM public.collection_keys k WHERE k.key_id=c.key_id AND k.miner_hotkey=j.miner_hotkey)))
         AND (SELECT r.cost_microusd FROM public.collection_call_receipts r
              WHERE r.job_id=c.job_id AND r.request_id=c.request_id)>0
       ORDER BY c.created_at DESC LIMIT 1) END funded_at
   FROM public.collection_jobs j JOIN page USING(miner_hotkey)
   WHERE j.mode='live' AND j.netuid=71 AND j.network='finney'
   UNION ALL
   -- A separate tool payer funds this job once, even when it pays for several tool calls.
   SELECT j.job_id,tool.miner_hotkey,j.status,
     CASE WHEN j.status='accepted' THEN
       (SELECT share.price_microusd FROM public.collection_job_payees_v1(j) share
        WHERE share.miner_hotkey=tool.miner_hotkey)
     END AS price_microusd,
     j.accepted_epoch,NULL::uuid,tool.funded_at
   FROM (
     SELECT k.miner_hotkey,k.key_id,c.job_id,max(c.created_at) funded_at
     FROM page JOIN public.collection_keys k USING(miner_hotkey)
     CROSS JOIN LATERAL (
       SELECT a.job_id,a.created_at FROM public.collection_calls a
       WHERE a.key_id=k.key_id AND a.provider='deepline' AND EXISTS (
         SELECT FROM public.collection_call_receipts r WHERE r.job_id=a.job_id
           AND r.request_id=a.request_id AND r.cost_microusd>0)
       OFFSET 0
     ) c
     WHERE k.provider='deepline'
     GROUP BY k.miner_hotkey,k.key_id,c.job_id
   ) tool
   JOIN public.collection_jobs j ON j.job_id=tool.job_id AND j.deepline_key_id=tool.key_id
   WHERE j.mode='live' AND j.netuid=71 AND j.network='finney' AND j.miner_hotkey<>tool.miner_hotkey
 ), paid AS (
   -- The newest funded call of those accepted jobs: walk each key's calls newest first.
   SELECT key.miner_hotkey,max(newest.created_at) last_funded_at
   FROM (SELECT DISTINCT miner_hotkey,paid_key_id FROM jobs WHERE paid_key_id IS NOT NULL) key
   CROSS JOIN LATERAL (
     SELECT c.created_at FROM public.collection_calls c
     WHERE c.key_id=key.paid_key_id AND c.provider='openrouter'
       AND (SELECT r.cost_microusd FROM public.collection_call_receipts r
            WHERE r.job_id=c.job_id AND r.request_id=c.request_id)>0
       AND (SELECT j.miner_hotkey=key.miner_hotkey
             AND j.openrouter_key_id=key.paid_key_id AND j.deepline_key_id IS NULL
             AND j.status='accepted' AND j.price_microusd>0
             AND j.mode='live' AND j.netuid=71 AND j.network='finney'
           FROM public.collection_jobs j WHERE j.job_id=c.job_id)
     ORDER BY c.created_at DESC LIMIT 1
   ) newest
   GROUP BY key.miner_hotkey
 ), work AS (
   SELECT jobs.miner_hotkey,count(*) FILTER (WHERE funded_at IS NOT NULL OR paid_key_id IS NOT NULL) funded_runs,
     greatest(max(funded_at),max(paid.last_funded_at)) last_funded_at
   FROM jobs LEFT JOIN paid USING(miner_hotkey) GROUP BY jobs.miner_hotkey
 ), quote_rows AS (
   SELECT jobs.miner_hotkey,jobs.accepted_epoch+1 quote_epoch,jobs.price_microusd::bigint fee
   FROM jobs
   WHERE jobs.status='accepted' AND jobs.price_microusd IS NOT NULL
     AND NOT EXISTS(SELECT FROM public.collection_forfeited_jobs x
                    WHERE x.job_id=jobs.job_id AND x.miner_hotkey=jobs.miner_hotkey)
     AND (jobs.miner_hotkey NOT IN (SELECT miner_hotkey FROM public.collection_open_logging_findings_v1())
       OR EXISTS(SELECT FROM public.lab_arena_accepted_weight_states w
                 WHERE w.network='finney' AND w.netuid=71 AND w.epoch=jobs.accepted_epoch+1))
   UNION ALL
   SELECT r.miner_hotkey,r.source_epoch+1,sum(r.reward_microusd)::bigint
   FROM public.collection_interrupted_reimbursements r
   JOIN jobs ON jobs.job_id=r.job_id AND jobs.miner_hotkey=r.miner_hotkey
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
$public1030$;
ALTER FUNCTION public.collection_public_miners_v1(text) OWNER TO lab_arena_owner;
NOTIFY pgrst,'reload schema';
COMMIT;
