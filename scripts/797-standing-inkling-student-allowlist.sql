-- Allow standing pool C3 failure-mining packs for thinkingmachines/inkling-2-mini.
-- Existing job records, signed grants, charges and finalized rewards are untouched.
BEGIN;
SET LOCAL search_path=pg_catalog;
SET LOCAL lock_timeout='5s';
SET LOCAL statement_timeout='60s';
SELECT pg_advisory_xact_lock(hashtextextended('collection_claim:finney:71',0));

DO $allowlist$
DECLARE
 claim regprocedure := 'public.collection_governed_claim_v1(uuid,text,text,text,text,jsonb,jsonb,jsonb,jsonb,text,text,bigint,jsonb)'::regprocedure;
 body text;
 prior jsonb;
 before_text text := $old$'qwen/qwen3.8-27b','nvidia/nemotron-3.5-super-vl','deepseek/deepseek-v4.1-flash-1017')$old$;
 after_text text := $new$'qwen/qwen3.8-27b','nvidia/nemotron-3.5-super-vl','deepseek/deepseek-v4.1-flash-1017','thinkingmachines/inkling-2-mini')
        OR (m.id='thinkingmachines/inkling-2-mini' AND p_routes->>m.id IS DISTINCT FROM 'primeintellect/fp4')$new$;
BEGIN
 SELECT pg_get_functiondef(p.oid),to_jsonb(p)-'prosrc' INTO STRICT body,prior
 FROM pg_proc p WHERE p.oid=claim AND p.prosecdef AND p.proowner='lab_arena_owner'::regrole;
 IF cardinality(string_to_array(body,before_text))=2 AND strpos(body,after_text)=0 THEN
   EXECUTE replace(body,before_text,after_text);
 ELSIF strpos(body,before_text)=0 AND cardinality(string_to_array(body,after_text))=2 THEN
   NULL; -- Exact already-applied state supports an idempotent migration retry.
 ELSE
   RAISE EXCEPTION '797 unexpected predecessor for %',claim;
 END IF;
 IF (SELECT to_jsonb(p)-'prosrc' FROM pg_proc p WHERE p.oid=claim) IS DISTINCT FROM prior THEN
   RAISE EXCEPTION '797 changed function authority for %',claim;
 END IF;
END $allowlist$;
NOTIFY pgrst,'reload schema';
COMMIT;
