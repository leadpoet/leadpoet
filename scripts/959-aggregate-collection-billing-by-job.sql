-- In 955 the distinct funded job count sorts every call together with
-- receipt evidence. Collapse calls by job before grouping jobs by arm.
-- A missing receipt is the only way the NOT NULL http_status can be NULL.
BEGIN;
SET LOCAL lock_timeout='2s';
SET LOCAL statement_timeout='15s';
SET LOCAL search_path=pg_catalog;

DO $rollup$
DECLARE
 f constant regprocedure := 'public.collection_participation_v1()'::regprocedure;
 first_marker constant text := 'count(DISTINCT j.job_id) FILTER(WHERE r.http_status=200 AND r.cost_microusd>0) funded_runs,';
 last_marker constant text := 'WHERE j.netuid=71 AND j.network=''finney'' AND c.key_id IS NOT NULL GROUP BY 1,2';
 replacement constant text := $new$count(*) FILTER (WHERE b.funded) funded_runs,
    coalesce(sum(b.cost_microusd),0) miner_microusd,
    sum(b.no_receipt + b.no_lookup_id + b.with_lookup_id)::bigint unresolved,
    jsonb_build_object(
      'no_receipt',sum(b.no_receipt),
      'no_lookup_id',sum(b.no_lookup_id),
      'with_lookup_id',sum(b.with_lookup_id)
    ) unresolved_evidence
  FROM public.collection_jobs j JOIN (
    SELECT c.job_id,
      bool_or(r.http_status=200 AND r.cost_microusd>0) funded,
      sum(r.cost_microusd) cost_microusd,
      count(*) FILTER (WHERE e.aged AND r.http_status IS NULL) no_receipt,
      count(*) FILTER (WHERE e.aged AND r.http_status IS NOT NULL AND e.has_id IS NOT TRUE) no_lookup_id,
      count(*) FILTER (WHERE e.aged AND e.has_id) with_lookup_id
    FROM public.collection_calls c
    LEFT JOIN public.collection_call_receipts r USING(job_id,request_id)
    CROSS JOIN LATERAL (
      SELECT r.cost_microusd IS NULL AND c.created_at<statement_timestamp()-interval '2 hours' AS aged,
             r.provider_id ~ '^[A-Za-z0-9][A-Za-z0-9._:-]{0,199}$' AS has_id
    ) e
    WHERE c.key_id IS NOT NULL
    GROUP BY c.job_id
  ) b USING(job_id)
  WHERE j.netuid=71 AND j.network='finney' GROUP BY 1,2$new$;
 body text;
 original text;
 attrs jsonb;
BEGIN
 SELECT pg_get_functiondef(p.oid),to_jsonb(p)-'prosrc' INTO STRICT body,attrs
 FROM pg_proc p WHERE p.oid=f AND p.proowner='lab_arena_owner'::regrole AND p.prosecdef AND p.provolatile='s';
 IF strpos(body,replacement)>0 THEN RETURN; END IF;
 IF cardinality(string_to_array(body,first_marker))<>2 OR cardinality(string_to_array(body,last_marker))<>2 THEN
  RAISE EXCEPTION 'unexpected collection billing markers';
 END IF;
 original := substr(body,strpos(body,first_marker),strpos(body,last_marker)+length(last_marker)-strpos(body,first_marker));
 -- Replace only the exact billing fragment installed by 742 and 955.
 IF encode(sha256(convert_to(original,'UTF8')),'hex') <> 'bc702253c7567233b560197df2964a8be019df20c1bc41cd06ce1bde99ce4210' THEN
  RAISE EXCEPTION 'unexpected collection billing expression';
 END IF;
 EXECUTE replace(body,original,replacement);
 IF (SELECT to_jsonb(p)-'prosrc' FROM pg_proc p WHERE p.oid=f) IS DISTINCT FROM attrs THEN
  RAISE EXCEPTION 'collection participation function attributes changed';
 END IF;
END
$rollup$;
COMMIT;
