-- Treat an unpriced OpenRouter 403/429 like every other unpriced funded call.
-- Its reservation remains live until the original account proves a cost. The
-- existing 24-hour release exception still permits sparse aged unknowns, and
-- more than three aged jobs still hold the lane. A refusal with NULL cost does
-- not pass the two-slot canary as a zero-cost bill.
BEGIN;
SET LOCAL search_path=pg_catalog;
SET LOCAL lock_timeout='5s';
SET LOCAL statement_timeout='60s';
SELECT pg_advisory_xact_lock(hashtextextended('lab-arena-claim-control',0));
SELECT pg_advisory_xact_lock(hashtextextended('collection_claim:finney:71',0));

DO $release$
DECLARE
  fn constant regprocedure := 'public.collection_evaluation_release_v1(text)'::regprocedure;
  body text;
  attrs jsonb;
  old_unknown constant text := $old$bool_or(r.cost_microusd IS NULL AND NOT coalesce(c.provider='openrouter' AND r.http_status IN (403,429),false)) AS unknown,$old$;
  new_unknown constant text := $new$bool_or(r.cost_microusd IS NULL) AS unknown,$new$;
  old_holds constant text := $old$bool_or(r.cost_microusd IS NULL AND NOT coalesce(c.provider='openrouter' AND r.http_status IN (403,429),false)
                      AND NOT coalesce(c.provider='openrouter' AND j.finished_at<statement_timestamp()-interval '24 hours',false)) AS holds,$old$;
  new_holds constant text := $new$bool_or(r.cost_microusd IS NULL
                      AND NOT coalesce(c.provider='openrouter' AND j.finished_at<statement_timestamp()-interval '24 hours',false)) AS holds,$new$;
BEGIN
  SELECT pg_get_functiondef(p.oid),to_jsonb(p)-'prosrc' INTO STRICT body,attrs
  FROM pg_proc p WHERE p.oid=fn AND p.proowner='lab_arena_owner'::regrole;
  IF strpos(body,'-- 1095: unpriced refusal remains unknown')>0 THEN
    IF cardinality(string_to_array(body,new_unknown))<>2 OR cardinality(string_to_array(body,new_holds))<>2 THEN
      RAISE EXCEPTION 'partial 1095 release change in %',fn;
    END IF;
    RETURN;
  END IF;
  IF cardinality(string_to_array(body,old_unknown))<>2 OR cardinality(string_to_array(body,old_holds))<>2 THEN
    RAISE EXCEPTION 'unexpected 938 release policy predecessor';
  END IF;
  body:=replace(body,old_unknown,new_unknown);
  body:=replace(body,old_holds,new_holds);
  body:=replace(body,'recent:=''{}''; tripped:=false; failed_probe:=false; unresolved:=false; aged_unknown:=0;',
    'recent:=''{}''; tripped:=false; failed_probe:=false; unresolved:=false; aged_unknown:=0; -- 1095: unpriced refusal remains unknown');
  EXECUTE body;
  IF (SELECT to_jsonb(p)-'prosrc' FROM pg_proc p WHERE p.oid=fn) IS DISTINCT FROM attrs THEN
    RAISE EXCEPTION '1095 changed release authority';
  END IF;
END
$release$;

DO $canary$
DECLARE
  fn constant regprocedure := 'public.collection_evaluation_canary_complete_v1(text)'::regprocedure;
  body text;
  attrs jsonb;
  refusal_check constant text := $refusal$ -- 926: one canary slot may be an unbilled OpenRouter 403/429 refusal.$refusal$;
  passed_check constant text := $passed$ -- 1095: an unpriced refusal cannot satisfy a billed canary.$passed$;
  new_check text := $new$ -- 926: one canary slot may be an unbilled OpenRouter 403/429 refusal.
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
  old_check constant text := $old$ SELECT bool_and(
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
  strict_check text := $strict$ -- 1095: an unpriced refusal cannot satisfy a billed canary.
 SELECT bool_and(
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
   ON j.batch_id=p_batch AND j.slot=s.slot;$strict$;
  marker constant text := 'ON j.batch_id=p_batch AND j.slot=s.slot';
  recovery text;
BEGIN
  SELECT pg_get_functiondef(p.oid),to_jsonb(p)-'prosrc' INTO STRICT body,attrs
  FROM pg_proc p WHERE p.oid=fn AND p.proowner='lab_arena_owner'::regrole;
  -- Preserve 998's accepted second-attempt restriction verbatim. Only the
  -- reviewed eight-roster predicate is an authorized join extension.
  recovery:=substring(body from position(marker in body)+length(marker) for 717);
  IF cardinality(string_to_array(body,marker))<>2 OR
     encode(sha256(convert_to(recovery,'UTF8')),'hex') IS DISTINCT FROM
       '0fadd135eba059eacef3ae8350b08461bc5533e7422a0aaac88f5f4206ae744f'
  THEN RAISE EXCEPTION 'unexpected 998 recovery canary predicate'; END IF;
  new_check:=replace(new_check,marker,marker||recovery);
  strict_check:=replace(strict_check,marker,marker||recovery);
  IF strpos(body,passed_check)>0 THEN
    IF cardinality(string_to_array(body,strict_check))<>2 THEN
      RAISE EXCEPTION 'partial 1095 canary change in %',fn;
    END IF;
    RETURN;
  END IF;
  IF cardinality(string_to_array(body,new_check))<>2 OR cardinality(string_to_array(body,old_check))<>1
     OR strpos(body,refusal_check)=0 THEN
    RAISE EXCEPTION 'unexpected 926 canary predecessor';
  END IF;
  body:=replace(body,new_check,strict_check);
  EXECUTE body;
  IF (SELECT to_jsonb(p)-'prosrc' FROM pg_proc p WHERE p.oid=fn) IS DISTINCT FROM attrs THEN
    RAISE EXCEPTION '1095 changed canary authority';
  END IF;
END
$canary$;

COMMIT;
