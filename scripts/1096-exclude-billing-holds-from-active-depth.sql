-- Mirror the release decision per (batch, model) in both queue readers.
-- Keep held selections visible as review work. Never edit selections or claims.
BEGIN;
SET LOCAL search_path=pg_catalog;
SET LOCAL lock_timeout='4s';
SET LOCAL statement_timeout='30s';
DO $patch$
DECLARE
 f constant regprocedure:='arena_ops.collection_queue_pending_v1(jsonb,boolean)'::regprocedure;
 prior constant text:=$old$WHERE r.reason='probe_failed_review'$old$;
 revised constant text:=$new$WHERE r.reason IN ('probe_failed_review','unsettled_charge')$new$;
 body text; attrs jsonb;
BEGIN
 SELECT pg_get_functiondef(p.oid),to_jsonb(p)-'prosrc' INTO STRICT body,attrs
 FROM pg_proc p WHERE p.oid=f AND p.proowner='lab_arena_owner'::regrole AND NOT p.prosecdef;
 IF cardinality(string_to_array(body,revised))=2 AND strpos(body,prior)=0 THEN RETURN; END IF;
 IF cardinality(string_to_array(body,prior))<>2 OR strpos(body,revised)>0
    OR strpos(body,'LEFT JOIN needs_review r USING(batch_id,model)')=0
 THEN RAISE EXCEPTION 'unexpected pending queue definition'; END IF;
 EXECUTE replace(body,prior,revised);
 IF (SELECT to_jsonb(p)-'prosrc' FROM pg_proc p WHERE p.oid=f) IS DISTINCT FROM attrs
 THEN RAISE EXCEPTION 'queue function privileges changed'; END IF;
END $patch$;
COMMIT;
