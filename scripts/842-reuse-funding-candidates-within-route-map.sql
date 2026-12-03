-- Compute the loss mask and its spendable balances against one native
-- funding-candidate read in the existing stable PostgreSQL snapshot.
BEGIN;
SET LOCAL search_path=pg_catalog;
SET LOCAL lock_timeout='4s';
SET LOCAL statement_timeout='25s';
SELECT pg_advisory_xact_lock(hashtextextended('collection_claim:finney:71',0));

DO $predecessor$
BEGIN
 IF NOT EXISTS (SELECT FROM pg_proc f WHERE f.oid='public.collection_unpriced_route_funds_v1(jsonb,bigint)'::regprocedure
    AND f.proowner='lab_arena_owner'::regrole AND f.prosecdef AND f.provolatile='s'
    AND f.proconfig=ARRAY['search_path=pg_catalog']
    AND encode(sha256(convert_to(f.prosrc,'UTF8')),'hex') IN ('c9e2125293fd28e311586181622b0f61ff5af504fa51c4bf1b2faa65625cd2ec','42b397ca8383c0728b0dba36e824d6606e7ee9310299e26b23a67e02e20f8c12')
    AND NOT EXISTS (SELECT FROM aclexplode(coalesce(f.proacl,acldefault('f',f.proowner))) a WHERE a.grantee<>f.proowner))
 THEN RAISE EXCEPTION 'unexpected bounded route funding authority or source'; END IF;
END $predecessor$;

CREATE OR REPLACE FUNCTION public.collection_unpriced_route_funds_v1(routes jsonb,p_max_draw bigint)
RETURNS jsonb LANGUAGE plpgsql STABLE SECURITY DEFINER SET search_path=pg_catalog AS $funds$
DECLARE allowed jsonb;
BEGIN
 -- An update to the canonical route policy must take effect immediately.
 IF NOT EXISTS (SELECT FROM pg_proc f WHERE f.oid='public.collection_unpriced_route_funds_v1(jsonb)'::regprocedure
      AND f.proowner='lab_arena_owner'::regrole AND f.prosecdef AND f.provolatile='s'
      AND encode(sha256(convert_to(f.prosrc,'UTF8')),'hex')='383cbcf819f7c657cfa847fd6e45ed69f0b021d208eeede505d9e601bf8b7d16')
 THEN RETURN public.collection_unpriced_route_funds_v1(routes); END IF;
 WITH candidates AS MATERIALIZED (SELECT * FROM public.collection_funding_candidates_v1(NULL)), incidents AS (
  SELECT g.model,coalesce(p.account,'key:'||j.openrouter_key_id::text) account
  FROM public.collection_jobs j JOIN public.collection_governed_jobs g USING(job_id)
  JOIN public.collection_unsettled_standing_calls u ON u.job_id=j.job_id AND u.request_id='generate-1'
  JOIN public.collection_calls c ON c.job_id=u.job_id AND c.request_id=u.request_id AND c.key_id=j.openrouter_key_id
  JOIN public.collection_call_receipts r ON (r.job_id,r.request_id)=(u.job_id,u.request_id)
  LEFT JOIN public.collection_provider_credit p ON p.key_id=j.openrouter_key_id
  WHERE j.status='failed' AND j.mode='live' AND j.batch_id LIKE 'pool-%'
   AND j.finished_at>statement_timestamp()-interval '5 minutes' AND j.finished_at<=statement_timestamp()-interval '30 seconds'
   AND routes->>g.model=g.route AND c.provider='openrouter' AND r.http_status=200 AND r.cost_microusd IS NULL
   AND r.provider_id ~ '^[A-Za-z0-9][A-Za-z0-9._:-]{0,199}$'
   AND NOT EXISTS(SELECT FROM public.collection_calls sibling WHERE sibling.job_id=j.job_id AND sibling.request_id<>u.request_id)
  GROUP BY g.model,coalesce(p.account,'key:'||j.openrouter_key_id::text)
  HAVING count(DISTINCT r.provider_id)>=3
 UNION ALL SELECT bad.model,'key:'||bad.key_id::text FROM public.collection_loss_limited_keys_v1(routes) bad
      WHERE EXISTS (SELECT FROM candidates available
                    WHERE available.key_id=bad.key_id AND available.ceiling>0)
 ), by_model AS (SELECT model,jsonb_object_agg(account,true) accounts FROM incidents GROUP BY model),
 masks AS MATERIALIZED (SELECT jsonb_object_agg(model,accounts) AS holds FROM by_model),
 grants AS MATERIALIZED (
  SELECT g.key_id,coalesce(p.account,'key:'||g.key_id::text) account,g.priority,
   least(public.collection_clipped_signed_room_v1(g.key_id,least(g.provider_room,p_max_draw)),g.provider_room) available
  FROM candidates g LEFT JOIN public.collection_provider_credit p ON p.key_id=g.key_id
 ), per_model AS (
  SELECT h.model,
    coalesce(jsonb_object_agg(g.key_id,jsonb_build_array(g.available,g.priority)) FILTER(WHERE g.key_id IS NOT NULL),'{}'::jsonb) grants
  FROM jsonb_each((SELECT holds FROM masks)) h(model,bad) LEFT JOIN grants g ON NOT(h.bad ? g.account OR h.bad ? ('key:'||g.key_id::text)) AND g.available>0 GROUP BY h.model
 ) SELECT CASE WHEN (SELECT holds FROM masks) IS NULL THEN NULL ELSE (SELECT jsonb_build_object('allowed', (SELECT jsonb_object_agg(model,grants) FROM per_model),
     'all',coalesce(max(available),0),'normal',coalesce(max(available) FILTER(WHERE priority=1),0)) FROM grants) END INTO allowed;
 RETURN allowed;
END $funds$;
COMMIT;
