-- A revoked key cannot start a new provider request. A recorded reservation
-- can still be in flight, so it must continue to count during recovery.
BEGIN;
SET LOCAL search_path=pg_catalog;
SET LOCAL lock_timeout='5s';
SET LOCAL statement_timeout='30s';
SELECT pg_advisory_xact_lock(hashtextextended('collection_claim:finney:71',0));
DO $migration$
DECLARE
 f regprocedure:='public.collection_governed_claim_v1(uuid,text,text,text,text,jsonb,jsonb,jsonb,jsonb,text,text,bigint,jsonb)'::regprocedure;
 body text; authority jsonb;
 marker text:=$old$current_job.status='running' AND a.model=h.model AND a.route=h.route)$old$;
BEGIN
 SELECT pg_get_functiondef(f),to_jsonb(p)-'prosrc' INTO STRICT body,authority
 FROM pg_proc p WHERE p.oid=f AND p.proowner='lab_arena_owner'::regrole AND p.prosecdef;
 IF cardinality(string_to_array(body,marker))<>2 THEN
   RAISE EXCEPTION 'unexpected route recovery predecessor';
 END IF;
 EXECUTE replace(body,marker,$new$current_job.status='running' AND a.model=h.model AND a.route=h.route
                        AND (NOT EXISTS (SELECT FROM public.collection_keys k
                                         WHERE k.key_id=current_job.openrouter_key_id AND k.revoked_at IS NOT NULL)
                             OR EXISTS (SELECT FROM public.collection_calls c
                                        WHERE c.job_id=current_job.job_id)))$new$);
 IF (SELECT to_jsonb(p)-'prosrc' FROM pg_proc p WHERE p.oid=f) IS DISTINCT FROM authority THEN
   RAISE EXCEPTION 'route recovery function authority changed';
 END IF;
END $migration$;
COMMIT;
