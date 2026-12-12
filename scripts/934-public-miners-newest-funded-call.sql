-- INC-1307: the public miners roster timed out. For each listed job, funded_at read
-- every qualifying call and its receipt (2.5M receipt reads per page, ~8 s of 9.5 s).
-- Read a job's calls newest first and stop at the first funded one. Same output.
-- Apply 933 first: without its index this reader would sort and check every call.
BEGIN;
SET LOCAL search_path=pg_catalog;
SET LOCAL lock_timeout='5s';
SET LOCAL statement_timeout='60s';
DO $check934$
BEGIN
 IF (SELECT encode(sha256(convert_to(prosrc,'UTF8')),'hex') FROM pg_proc
     WHERE oid='public.collection_public_miners_v1(text)'::regprocedure)
     NOT IN ('c440d1b0b63cde5034dba1722858c36770b94662384da6e463a281176677b381',
             '4dadb494b0263a3689b2a9e37c0ddb862d1308afb1669b2973511eaa1fbee719') THEN
  RAISE EXCEPTION '934 requires the verified 918 public miners reader';
 END IF;
 IF NOT EXISTS (
   SELECT FROM pg_index i
   WHERE i.indexrelid=to_regclass('public.collection_calls_job_time')
     AND i.indisvalid AND i.indisready
     AND pg_get_indexdef(i.indexrelid)=
       'CREATE INDEX collection_calls_job_time ON public.collection_calls USING btree (job_id, created_at DESC)') THEN
  RAISE EXCEPTION '934 requires the valid 933 calls index';
 END IF;
END $check934$;
CREATE OR REPLACE FUNCTION public.collection_public_miners_v1(p_after text) RETURNS jsonb
LANGUAGE sql STABLE SECURITY DEFINER SET search_path=pg_catalog AS $public934$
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
     -- The newest qualifying call with a funded receipt: max(created_at) without
     -- reading every call. 933's index returns a job's calls newest first.
     (SELECT c.created_at FROM public.collection_calls c
       WHERE c.job_id=j.job_id AND
         ((c.provider='openrouter' AND c.key_id=j.openrouter_key_id) OR
          (c.provider='deepline' AND c.key_id=j.deepline_key_id AND EXISTS (
             SELECT FROM public.collection_keys k WHERE k.key_id=c.key_id AND k.miner_hotkey=j.miner_hotkey)))
         AND (SELECT r.cost_microusd FROM public.collection_call_receipts r
              WHERE r.job_id=c.job_id AND r.request_id=c.request_id)>0
       ORDER BY c.created_at DESC LIMIT 1) funded_at
   FROM public.collection_jobs j JOIN page USING(miner_hotkey)
   WHERE j.mode='live' AND j.netuid=71 AND j.network='finney'
   UNION ALL
   -- A separate tool payer funds this job once, even when it pays for several tool calls.
   SELECT j.job_id,tool.miner_hotkey,j.status,
     CASE WHEN j.status='accepted' THEN
       (SELECT share.price_microusd FROM public.collection_job_payees_v1(j) share
        WHERE share.miner_hotkey=tool.miner_hotkey)
     END AS price_microusd,
     j.accepted_epoch,tool.funded_at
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
 ), work AS (
   SELECT miner_hotkey,count(funded_at) funded_runs,max(funded_at) last_funded_at
   FROM jobs GROUP BY miner_hotkey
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
$public934$;
ALTER FUNCTION public.collection_public_miners_v1(text) OWNER TO lab_arena_owner;
NOTIFY pgrst,'reload schema';
COMMIT;
