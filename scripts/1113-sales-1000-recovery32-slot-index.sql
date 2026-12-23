-- Use JSON integer subscripts for the bounded Sales recovery slots. No queue changes.
BEGIN;
SET LOCAL search_path=pg_catalog;
SET LOCAL lock_timeout='5s';
SET LOCAL statement_timeout='60s';
SELECT pg_advisory_xact_lock(hashtextextended('lab-arena-claim-control',0));
SELECT pg_advisory_xact_lock(hashtextextended('collection_claim:finney:71',0));
DO $fix$
DECLARE fn regprocedure; body text; attrs jsonb; marker text; patched text; child text; alias_name text; field text;
BEGIN
 FOR fn,child IN SELECT * FROM (VALUES
   ('public.collection_evaluation_job_guard_v1()'::regprocedure,'NEW'),
   ('public.collection_consume_evaluation_request_v1(uuid,text,text,text,text,text,text,text,bigint,uuid,text,text,text,text)'::regprocedure,'x')
 ) targets(proc,child_name)
 LOOP
   SELECT pg_get_functiondef(p.oid),to_jsonb(p)-'prosrc' INTO STRICT body,attrs
     FROM pg_proc p WHERE p.oid=fn AND p.proowner='lab_arena_owner'::regrole AND p.prosecdef;
   patched:=body;
   FOREACH alias_name IN ARRAY ARRAY[child,'p'] LOOP
     FOREACH field IN ARRAY ARRAY['models->','scenario_ids->>'] LOOP
       marker:=(CASE WHEN alias_name='p' THEN 'pb.' ELSE 'cb.' END)||field;
       IF cardinality(string_to_array(patched,marker||alias_name||'.slot'))<>2 THEN
         RAISE EXCEPTION 'unexpected recovery slot expression in %',fn;
       END IF;
       patched:=replace(patched,marker||alias_name||'.slot',marker||'('||alias_name||'.slot::integer)');
     END LOOP;
   END LOOP;
   EXECUTE patched;
   IF (SELECT to_jsonb(p)-'prosrc' FROM pg_proc p WHERE p.oid=fn) IS DISTINCT FROM attrs
      OR pg_get_functiondef(fn) IS DISTINCT FROM patched THEN
     RAISE EXCEPTION 'unexpected function drift in %',fn;
   END IF;
 END LOOP;
 -- Exercise both JSON operators using the actual jobs.slot type before committing.
 IF EXISTS (
   SELECT FROM public.collection_evaluation_recovery_links l
   JOIN public.collection_jobs p ON p.job_id=l.parent_job_id
   JOIN public.collection_batches pb ON pb.batch_id=p.batch_id
   WHERE pb.models->(p.slot::integer) IS DISTINCT FROM to_jsonb(p.model)
      OR pb.scenario_ids->>(p.slot::integer) IS DISTINCT FROM p.scenario_id
 ) THEN RAISE EXCEPTION 'recovery parent mismatch'; END IF;
END
$fix$;
COMMIT;
