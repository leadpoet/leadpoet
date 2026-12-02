-- Faster reads of the same original wallet charges in the provider's existing freshness window.
BEGIN;
SET LOCAL search_path=pg_catalog;
SET LOCAL lock_timeout='4s';
SET LOCAL statement_timeout='25s';

DO $migrate$
DECLARE
 fn regprocedure := 'public.collection_credit_debits_v1(uuid[],timestamptz)'::regprocedure;
 original text; definition text; attributes jsonb; revised text;
BEGIN
 SELECT f.prosrc,pg_get_functiondef(f.oid),to_jsonb(f)-'prosrc'
 INTO STRICT original,definition,attributes FROM pg_proc f
 WHERE f.oid=fn AND f.proowner='lab_arena_owner'::regrole AND f.prosecdef AND f.provolatile='s'
   AND f.prolang=(SELECT oid FROM pg_language WHERE lanname='sql');
 IF encode(sha256(convert_to(original,'UTF8')),'hex')='c22e0c9ef3b706f3f9f8d5e189db3e6a52002cc8ae14c298ae496fdae25e771c' THEN RETURN; END IF;
 IF encode(sha256(convert_to(original,'UTF8')),'hex')<>'2077200ae215ada04d4ace55ad57fa41e849f0bc832fe01eb5ef239ef1f31f3b' THEN
   RAISE EXCEPTION 'unrecognized original wallet debit function';
 END IF;
 revised := $input$SELECT CASE WHEN at_time BETWEEN statement_timestamp() - interval '15 minutes' AND statement_timestamp() THEN (
-- Recent and running usage requires every original bill; previously finished work
-- needs only original requests still lacking a settled charge.
WITH wallet_keys AS MATERIALIZED (
  SELECT DISTINCT historic.key_id FROM public.collection_keys enrolled
  JOIN public.collection_keys historic ON (historic.provider,historic.fingerprint)=(enrolled.provider,enrolled.fingerprint)
  WHERE enrolled.key_id=ANY(p_keys)
)
SELECT coalesce(sum(CASE WHEN j.status='running' OR j.finished_at >= at_time THEN greatest(
  coalesce((SELECT sum(coalesce(r.cost_microusd,c.reserved_microusd)) FROM public.collection_calls c
    LEFT JOIN public.collection_call_receipts r USING(job_id,request_id)
    WHERE c.job_id=j.job_id AND c.key_id=j.openrouter_key_id),0),
  CASE WHEN j.status='running' AND k.revoked_at IS NULL AND j.lease_expires_at>statement_timestamp() THEN j.budget_microusd ELSE 0 END
) ELSE coalesce((SELECT sum(c.reserved_microusd) FROM public.collection_calls c
  WHERE c.job_id=j.job_id AND c.key_id=j.openrouter_key_id AND c.request_id NOT IN (
    SELECT r.request_id FROM public.collection_call_receipts r
    WHERE r.job_id=j.job_id AND r.cost_microusd IS NOT NULL)),0) END),0)::bigint
FROM public.collection_jobs j JOIN wallet_keys w ON w.key_id=j.openrouter_key_id
JOIN public.collection_keys k ON k.key_id=j.openrouter_key_id
WHERE j.status<>'accepted' OR j.batch_id NOT LIKE 'pool-%' OR j.finished_at >= at_time
) ELSE (
$input$ || original || $closing$) END$closing$;
 EXECUTE replace(definition, original, revised);
 IF NOT EXISTS(SELECT FROM pg_proc f WHERE f.oid=fn AND to_jsonb(f)-'prosrc'=attributes
      AND encode(sha256(convert_to(f.prosrc,'UTF8')),'hex')='c22e0c9ef3b706f3f9f8d5e189db3e6a52002cc8ae14c298ae496fdae25e771c') THEN
   RAISE EXCEPTION 'provider debit authority or source changed';
 END IF;
END $migrate$;
COMMIT;
