-- Break down the existing two-hour hold count in the same snapshot. An ID
-- identifies a possible lookup. It says nothing about permission or the bill.
BEGIN;
SET LOCAL lock_timeout='2s';
SET LOCAL statement_timeout='15s';
SET LOCAL search_path=pg_catalog;

DO $billing$
DECLARE
 f constant regprocedure := 'public.collection_participation_v1()'::regprocedure;
 original constant text := $old$count(*) FILTER(WHERE r.cost_microusd IS NULL AND c.created_at<statement_timestamp()-interval '2 hours') unresolved
  FROM public.collection_jobs j JOIN public.collection_calls c USING(job_id)
  LEFT JOIN public.collection_call_receipts r USING(job_id,request_id)$old$;
 replacement constant text := $new$count(e.gap) unresolved,
    jsonb_build_object(
      'no_receipt',count(*) FILTER(WHERE e.gap='no_receipt'),
      'no_lookup_id',count(*) FILTER(WHERE e.gap='no_lookup_id'),
      'with_lookup_id',count(*) FILTER(WHERE e.gap='with_lookup_id')
    ) unresolved_evidence
  FROM public.collection_jobs j JOIN public.collection_calls c USING(job_id)
  LEFT JOIN public.collection_call_receipts r USING(job_id,request_id)
  CROSS JOIN LATERAL (
    SELECT CASE WHEN r.cost_microusd IS NULL AND c.created_at<statement_timestamp()-interval '2 hours' THEN
      CASE WHEN r.job_id IS NULL THEN 'no_receipt'
           WHEN r.provider_id ~ '^[A-Za-z0-9][A-Za-z0-9._:-]{0,199}$' THEN 'with_lookup_id'
           ELSE 'no_lookup_id' END
    END AS gap
  ) e$new$;
 body text;
 attrs jsonb;
BEGIN
 SELECT pg_get_functiondef(p.oid),to_jsonb(p)-'prosrc' INTO STRICT body,attrs
 FROM pg_proc p WHERE p.oid=f AND p.proowner='lab_arena_owner'::regrole AND p.prosecdef AND p.provolatile='s';
 IF strpos(body,replacement)>0 THEN RETURN; END IF;
 IF cardinality(string_to_array(body,original))<>2 OR strpos(body,'unresolved_evidence')>0 THEN
  RAISE EXCEPTION 'unexpected collection billing readback';
 END IF;
 EXECUTE replace(body,original,replacement);
 IF (SELECT to_jsonb(p)-'prosrc' FROM pg_proc p WHERE p.oid=f) IS DISTINCT FROM attrs THEN
  RAISE EXCEPTION 'collection participation function attributes changed';
 END IF;
END
$billing$;
COMMIT;
