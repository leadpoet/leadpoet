-- Let an evaluation canary slot that OpenRouter refused before any work count toward the
-- canary, so a rate limit on one canary brief no longer holds a roster forever.
--
-- collection_evaluation_canary_complete_v1 (888) opens a roster's remainder only when canary
-- slots 0 and 1 are both accepted with verified bills. A live slot runs once, so a canary job
-- that fails for any reason blocks the roster for good. On 2026-12-11 the kimi_off roster
-- (923) lost slot 0 to an OpenRouter 429 while slot 1 was accepted with a verified bill.
--
-- A canary slot now also counts when its job failed with no artifact and no payment, it made
-- at least one call, and every call got an OpenRouter 403 or 429 receipt with no cost, or the
-- zero cost 877 settles such a refusal at after a day. That is the same pre-generation refusal
-- collection_evaluation_release_v1 already treats as settled. The other canary slot must pass
-- in full on the same model, so every model a roster opens has an accepted canary with a
-- verified bill. Any other failure (an HTTP 400, an unsettled charge,
-- a parse failure, a paid reply) still blocks. A read-only dry run of this rule over all 53
-- production rosters on 2026-12-11 changed only kimi_off.
BEGIN;
SET LOCAL search_path=pg_catalog;
SET LOCAL lock_timeout='5s';
SET LOCAL statement_timeout='60s';
SELECT pg_advisory_xact_lock(hashtextextended('lab-arena-claim-control',0));
SELECT pg_advisory_xact_lock(hashtextextended('collection_claim:finney:71',0));

DO $canary$
DECLARE
 f constant regprocedure:='public.collection_evaluation_canary_complete_v1(text)'::regprocedure;
 old_check constant text:=$old$ SELECT bool_and(
   j.job_id IS NOT NULL
   AND j.status='accepted'
   AND j.finished_at IS NOT NULL
   AND j.artifact_sha256 IS NOT NULL
   AND j.quality IS NOT DISTINCT FROM jsonb_build_object(
     'training_status','evaluation_only','payment_rule','verified_actual_cost_v1')
   AND j.model IS NOT DISTINCT FROM (b.models->>(s.slot::integer))
   AND j.scenario_id IS NOT DISTINCT FROM (b.scenario_ids->>(s.slot::integer))
   AND public.collection_verified_generator_bill_v1(j.job_id) IS NOT NULL
 ) INTO complete
 FROM (VALUES (0::bigint),(1::bigint)) AS s(slot)
 LEFT JOIN public.collection_jobs j
   ON j.batch_id=p_batch AND j.slot=s.slot;$old$;
 new_check constant text:=$new$ -- 926: one canary slot may be an unbilled OpenRouter 403/429 refusal.
 WITH canary AS (
  SELECT j.model,
   (j.job_id IS NOT NULL
    AND j.status='accepted'
    AND j.finished_at IS NOT NULL
    AND j.artifact_sha256 IS NOT NULL
    AND j.quality IS NOT DISTINCT FROM jsonb_build_object(
      'training_status','evaluation_only','payment_rule','verified_actual_cost_v1')
    AND j.model IS NOT DISTINCT FROM (b.models->>(s.slot::integer))
    AND j.scenario_id IS NOT DISTINCT FROM (b.scenario_ids->>(s.slot::integer))
    AND public.collection_verified_generator_bill_v1(j.job_id) IS NOT NULL) AS passed,
   (j.job_id IS NOT NULL
    AND j.status='failed'
    AND j.finished_at IS NOT NULL
    AND j.artifact_sha256 IS NULL
    AND j.price_microusd=0
    AND j.model IS NOT DISTINCT FROM (b.models->>(s.slot::integer))
    AND j.scenario_id IS NOT DISTINCT FROM (b.scenario_ids->>(s.slot::integer))
    AND EXISTS (SELECT FROM public.collection_calls c WHERE c.job_id=j.job_id)
    AND NOT EXISTS (
      SELECT FROM public.collection_calls c
      LEFT JOIN public.collection_call_receipts r USING(job_id,request_id)
      WHERE c.job_id=j.job_id
        AND NOT coalesce(c.provider='openrouter' AND r.http_status IN (403,429)
                         AND coalesce(r.cost_microusd,0)=0,false))) AS refused
  FROM (VALUES (0::bigint),(1::bigint)) AS s(slot)
  LEFT JOIN public.collection_jobs j
    ON j.batch_id=p_batch AND j.slot=s.slot
 )
 SELECT coalesce(count(*) FILTER (WHERE x.refused)<=1
                 AND bool_and(x.passed OR (x.refused AND EXISTS (
                   SELECT FROM canary y WHERE y.passed AND y.model=x.model))),false)
 INTO complete
 FROM canary x;$new$;
 body text; attrs jsonb;
BEGIN
 SELECT pg_get_functiondef(p.oid),to_jsonb(p)-'prosrc' INTO STRICT body,attrs
 FROM pg_proc p WHERE p.oid=f AND p.proowner='lab_arena_owner'::regrole;
 IF strpos(body,new_check)>0 AND strpos(body,old_check)=0 THEN RETURN; END IF;
 IF cardinality(string_to_array(body,old_check))<>2 OR strpos(body,'926:')>0 THEN
  RAISE EXCEPTION 'unexpected canary check in %',f;
 END IF;
 EXECUTE replace(body,old_check,new_check);
 IF (SELECT to_jsonb(p)-'prosrc' FROM pg_proc p WHERE p.oid=f) IS DISTINCT FROM attrs
  THEN RAISE EXCEPTION 'canary function privileges changed in %',f; END IF;
END
$canary$;

COMMIT;
