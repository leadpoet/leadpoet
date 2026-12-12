-- INC-1336: a miner's statement shows each pool grant's room through
-- collection_pool_available_v1, which re-added the key's whole call and receipt
-- history per job. For the largest key (322k jobs, 1.9M calls) that took 6.7 s
-- of the statement's 7.0 s on production. The room now takes the key's own
-- calls from 831's per-key totals, adds the job's tool calls apart, and reads
-- only running jobs per job. Same value: production read-only parity on every
-- key (255) and 60 running-job exclusions matched, worst read 166 ms.
-- Requires the 799 body. A missing, damaged or unhooked total keeps the full read.
BEGIN;
SET LOCAL search_path=pg_catalog;
SET LOCAL lock_timeout='5s';
SET LOCAL statement_timeout='60s';
CREATE TEMP TABLE pool937_attrs ON COMMIT DROP AS
 SELECT to_jsonb(p)-'prosrc' attrs,proacl FROM pg_proc p
 WHERE p.oid='public.collection_pool_available_v1(uuid,uuid)'::regprocedure;
DO $check937$
BEGIN
 IF (SELECT encode(sha256(convert_to(prosrc,'UTF8')),'hex') FROM pg_proc
     WHERE oid='public.collection_pool_available_v1(uuid,uuid)'::regprocedure)
     NOT IN ('48c6115840127a93477780548cbbd48d7f025c1abf8c7d40b6d198708ef912d3',
             'd9400b68d4bdc39674f21a798b7ef6eb7d07da9083fedb3d8ca28f7b63fad17d') THEN
  RAISE EXCEPTION '937 requires the verified 799 pool room';
 END IF;
 IF to_regclass('public.collection_key_cost_totals') IS NULL
    OR to_regprocedure('public.collection_track_original_key_cost_v1()') IS NULL THEN
  RAISE EXCEPTION '937 requires the 831 key cost totals';
 END IF;
END $check937$;
CREATE OR REPLACE FUNCTION public.collection_pool_available_v1(p_key uuid,p_job uuid) RETURNS bigint
LANGUAGE sql STABLE SECURITY DEFINER SET search_path=pg_catalog AS $pool937$
 WITH k AS (
  SELECT * FROM public.collection_keys WHERE key_id=p_key AND provider='openrouter'
 ), jobs AS (
  SELECT j.job_id,j.status,j.lease_expires_at,j.budget_microusd,
   coalesce(sum(coalesce(r.cost_microusd,c.reserved_microusd)),0) spent
  FROM public.collection_jobs j LEFT JOIN public.collection_calls c ON c.job_id=j.job_id AND c.key_id IN (p_key,j.deepline_key_id)
  LEFT JOIN public.collection_call_receipts r ON (r.job_id,r.request_id)=(c.job_id,c.request_id)
  WHERE j.openrouter_key_id=p_key GROUP BY j.job_id
 ), totals AS (
  -- INC-1336: 831's per-key total equals the sum of this key's calls, each at its
  -- receipt cost or else its reservation. collection_reserve_call_v1 gives an
  -- openrouter call its job's openrouter key, so those are this key's jobs' calls.
  -- Used only while 831's hooks and the append-only guards are live; else the
  -- full job read below answers.
  SELECT t.settled_microusd+t.unresolved_microusd spent FROM public.collection_key_cost_totals t
  WHERE t.key_id=p_key AND t.settled_microusd IS NOT NULL AND t.unresolved_microusd IS NOT NULL
    AND current_setting('session_replication_role')<>'replica'
    AND (SELECT count(*) FROM pg_trigger hooks
         WHERE hooks.tgfoid='public.collection_track_original_key_cost_v1()'::regprocedure
           AND hooks.tgenabled IN ('O','A')
           AND (hooks.tgrelid,hooks.tgname) IN (
               ('public.collection_keys'::regclass,'collection_start_key_costs'),
               ('public.collection_calls'::regclass,'collection_add_original_reservation'),
               ('public.collection_call_receipts'::regclass,'collection_price_original_reservation')))=3
    AND (SELECT count(*) FROM pg_trigger original WHERE original.tgenabled IN ('O','A')
         AND (original.tgrelid,original.tgname,original.tgfoid) IN (
           ('public.collection_calls'::regclass,'collection_calls_immutable',
            'public.lab_arena_append_only_v1()'::regprocedure),
           ('public.collection_call_receipts'::regclass,'collection_receipts_immutable',
            'public.collection_verified_late_cost_v1()'::regprocedure)))=2
 ), historic AS (
  WITH old_keys AS MATERIALIZED (
   SELECT old.key_id FROM k JOIN public.collection_keys old
   ON old.fingerprint=k.fingerprint AND old.provider=k.provider AND old.key_id<>p_key
  ), unpriced AS (
   SELECT c.reserved_microusd FROM public.collection_unsettled_standing_calls u
   JOIN public.collection_calls c USING(job_id,request_id) JOIN old_keys old ON old.key_id=c.key_id
   UNION ALL
   -- Non-standing jobs predate or fall outside the index and use their original receipts.
   SELECT c.reserved_microusd FROM public.collection_jobs j
   JOIN public.collection_calls c USING(job_id) JOIN old_keys old ON old.key_id=c.key_id
   LEFT JOIN public.collection_call_receipts r USING(job_id,request_id)
   WHERE (j.mode<>'live' OR j.batch_id NOT LIKE 'pool-%') AND r.cost_microusd IS NULL
  )
  SELECT coalesce(sum(reserved_microusd),0) held FROM unpriced
 )
 SELECT greatest(0,k.daily_cap_microusd-historic.held-coalesce((
     WITH prior_tools AS MATERIALIZED (
       SELECT prior.key_id FROM public.collection_keys tool
       JOIN public.collection_keys prior ON prior.provider='deepline' AND prior.fingerprint=tool.fingerprint
            AND prior.key_id<>tool.key_id
       WHERE tool.registration_id=k.registration_id AND tool.provider='deepline'
     ), unknown_bills AS (
       SELECT c.reserved_microusd FROM prior_tools prior
       JOIN public.collection_calls c ON c.key_id=prior.key_id
       JOIN public.collection_unsettled_standing_calls u USING(job_id,request_id)
       UNION ALL
       SELECT c.reserved_microusd FROM prior_tools prior
       JOIN public.collection_calls c ON c.key_id=prior.key_id
       JOIN public.collection_jobs j USING(job_id)
       LEFT JOIN public.collection_call_receipts r USING(job_id,request_id)
       WHERE (j.mode<>'live' OR j.batch_id NOT LIKE 'pool-%') AND r.cost_microusd IS NULL
     )
     SELECT sum(reserved_microusd) FROM unknown_bills
   ),0)-CASE WHEN EXISTS(SELECT FROM totals) THEN
   -- Every job's spend is non-negative (reserved>0, cost>=0), so each job adds its
   -- spend plus, while its lease runs, what its budget still exceeds that spend.
   -- Its calls under this key are the key's total; tool calls are added apart.
   (SELECT spent FROM totals)
   +coalesce((SELECT sum(coalesce(r.cost_microusd,c.reserved_microusd)) FROM public.collection_jobs j
     JOIN public.collection_calls c ON c.job_id=j.job_id AND c.key_id=j.deepline_key_id
     LEFT JOIN public.collection_call_receipts r ON (r.job_id,r.request_id)=(c.job_id,c.request_id)
     WHERE j.openrouter_key_id=p_key AND j.deepline_key_id IS NOT NULL AND j.deepline_key_id<>p_key),0)
   +coalesce((SELECT sum(greatest(0,j.budget_microusd-(
       SELECT coalesce(sum(coalesce(r.cost_microusd,c.reserved_microusd)),0) FROM public.collection_calls c
       LEFT JOIN public.collection_call_receipts r ON (r.job_id,r.request_id)=(c.job_id,c.request_id)
       WHERE c.job_id=j.job_id AND c.key_id IN (p_key,j.deepline_key_id))))
     FROM public.collection_jobs j WHERE j.openrouter_key_id=p_key AND j.status='running'
       AND j.lease_expires_at>statement_timestamp() AND j.job_id IS DISTINCT FROM p_job),0)
  ELSE coalesce((SELECT sum(
   greatest(spent,CASE WHEN status='running' AND lease_expires_at>statement_timestamp()
            AND job_id IS DISTINCT FROM p_job THEN budget_microusd ELSE 0 END)) FROM jobs),0) END)::bigint
 FROM k CROSS JOIN historic
$pool937$;
DO $verify937$
BEGIN
 IF NOT EXISTS (SELECT FROM pg_proc p, pool937_attrs a
   WHERE p.oid='public.collection_pool_available_v1(uuid,uuid)'::regprocedure
     AND to_jsonb(p)-'prosrc'=a.attrs AND p.proacl IS NOT DISTINCT FROM a.proacl
     AND encode(sha256(convert_to(p.prosrc,'UTF8')),'hex')=
       'd9400b68d4bdc39674f21a798b7ef6eb7d07da9083fedb3d8ca28f7b63fad17d') THEN
  RAISE EXCEPTION '937 changed the pool room authority or body';
 END IF;
END $verify937$;
COMMIT;
