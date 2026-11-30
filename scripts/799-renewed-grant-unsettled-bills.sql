-- Carry only unresolved reservations from earlier enrollments of the same key.
-- Standing calls are indexed from reservation until their actual cost settles.
BEGIN;
SET LOCAL search_path=pg_catalog;
SET LOCAL lock_timeout='5s';
SET LOCAL statement_timeout='60s';

DO $migration$
DECLARE
 fn regprocedure := 'public.collection_pool_available_v1(uuid,uuid)'::regprocedure;
 definition text;
 attributes jsonb;
 old_sql text := $old$SELECT coalesce(sum(c.reserved_microusd),0) held FROM k
  JOIN public.collection_keys old ON old.fingerprint=k.fingerprint AND old.provider=k.provider AND old.key_id<>p_key
  JOIN public.collection_calls c ON c.key_id=old.key_id
  LEFT JOIN public.collection_call_receipts r USING(job_id,request_id)
  WHERE r.cost_microusd IS NULL$old$;
 new_sql text := $new$WITH old_keys AS MATERIALIZED (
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
  SELECT coalesce(sum(reserved_microusd),0) held FROM unpriced$new$;
BEGIN
 SELECT pg_get_functiondef(fn),to_jsonb(p)-'prosrc' INTO STRICT definition,attributes
 FROM pg_proc p WHERE p.oid=fn AND p.prosecdef AND p.proowner='lab_arena_owner'::regrole;
 IF cardinality(string_to_array(definition,old_sql))<>2 THEN
  RAISE EXCEPTION '799 unexpected historical grant calculation';
 END IF;
 EXECUTE replace(definition,old_sql,new_sql);
 IF (SELECT to_jsonb(p)-'prosrc' FROM pg_proc p WHERE p.oid=fn) IS DISTINCT FROM attributes THEN
  RAISE EXCEPTION '799 changed grant function authority';
 END IF;
END $migration$;
COMMIT;
