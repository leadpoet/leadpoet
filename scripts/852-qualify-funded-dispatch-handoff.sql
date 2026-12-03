-- At a wide tier, one last worker can enter the funded cohort while the first
-- worker finishes. All workers must incur an original charge. Only the unique
-- final entrant may cross the first finish, and its first positively billed
-- request must enter before a second worker finishes. Every other worker must
-- already have a paid request in the original common execution interval.
-- Bound the exceptional startup by one existing five-second refill tick.
-- This is an admission test. It does not redefine the measured paid overlap.
BEGIN;
SET LOCAL search_path=pg_catalog;
SET LOCAL lock_timeout='4s';
SET LOCAL statement_timeout='30s';
SELECT pg_advisory_xact_lock(hashtextextended('collection_claim:finney:71',0));

DO $migration$
DECLARE
 f regprocedure:='public.collection_worker_cohorts_v1(integer,timestamptz)'::regprocedure;
 def text; before_hash text; attrs jsonb; marker text; replacement text;
BEGIN
 SELECT pg_get_functiondef(f),encode(sha256(convert_to(p.prosrc,'UTF8')),'hex'),to_jsonb(p)-'prosrc'
   INTO STRICT def,before_hash,attrs FROM pg_proc p WHERE p.oid=f
   AND p.proowner='lab_arena_owner'::regrole AND NOT p.prosecdef AND p.provolatile='s';
 IF before_hash='e6edbe3bed3cc0393690ada45bcf43a67b410f5093dbb5bb1dcfaa3a60939d2c' THEN RETURN; END IF;
 IF before_hash<>'b45e29b7a5dbffac6ac3894b9824aa9c9152bc53a269ed2f1fa345aca03fbda5' THEN RAISE EXCEPTION 'unexpected funded capacity policy'; END IF;
 FOR marker,replacement IN SELECT * FROM (VALUES
   ($old$min(j.finished_at) AS first_finish$old$,$new$min(j.finished_at) AS first_finish,
          (array_agg(j.finished_at ORDER BY j.finished_at))[2] AS second_finish,
          count(*) FILTER (WHERE j.created_at=a.created_at)=1 AS one_entrant$new$),
   ($old$r.cost_microusd>0 AND c.created_at<a.first_finish$old$,$new$r.cost_microusd>0 AND (
           c.created_at<a.first_finish OR (
             p_tier>=128 AND a.one_entrant AND a.anchor_at<a.first_finish
             AND r.http_status=200 AND c.created_at<a.second_finish
             AND c.created_at<a.anchor_at+interval '5 seconds'
             AND EXISTS (
               SELECT FROM jobs entrant JOIN public.collection_governed_jobs g USING(job_id)
               WHERE entrant.job_id=id AND entrant.created_at=a.anchor_at
                 AND c.created_at<entrant.finished_at AND g.startup_expires_at IS NULL
             )
           )
         )$new$)
 ) AS substitutions(original,revised) LOOP
   IF cardinality(string_to_array(def,marker))<>2 THEN RAISE EXCEPTION 'unexpected cohort input'; END IF;
   def:=replace(def,marker,replacement);
 END LOOP;
 EXECUTE def;
 IF NOT EXISTS (SELECT FROM pg_proc p WHERE p.oid=f AND to_jsonb(p)-'prosrc'=attrs
    AND encode(sha256(convert_to(p.prosrc,'UTF8')),'hex')='e6edbe3bed3cc0393690ada45bcf43a67b410f5093dbb5bb1dcfaa3a60939d2c')
 THEN RAISE EXCEPTION 'funded capacity policy or authority differs'; END IF;
END
$migration$;
COMMIT;
