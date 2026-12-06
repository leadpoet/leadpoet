-- Release only after the P8 teacher preflight and owner canary pass.
-- No enrollment, funding, selection, historical job or reward changes.
BEGIN;
SET LOCAL search_path=pg_catalog;
SET LOCAL lock_timeout='4s';
SET LOCAL statement_timeout='60s';
SELECT pg_advisory_xact_lock(hashtextextended('lab-arena-claim-control',0));
SELECT pg_advisory_xact_lock(hashtextextended('collection_claim:finney:71',0));

DO $migration$
DECLARE
 claim regprocedure := 'public.collection_governed_claim_v1(uuid,text,text,text,text,jsonb,jsonb,jsonb,jsonb,text,text,bigint,jsonb)'::regprocedure;
 body text;
 prior jsonb;
 original text := $old$'deepseek/deepseek-v4.1-flash-1017','thinkingmachines/inkling-2-mini')
        OR (NOT icp_wave AND m.id='thinkingmachines/inkling-2-mini'$old$;
 revised text := $new$'deepseek/deepseek-v4.1-flash-1017','thinkingmachines/inkling-2-mini','thinkingmachines/inkling-2-small')
        OR (m.id='thinkingmachines/inkling-2-small' AND (
            research_pool OR icp_wave OR ranked_wave
            OR p_models IS DISTINCT FROM '["thinkingmachines/inkling-2-small","deepseek/deepseek-v4.1-flash-1017",
                                           "thinkingmachines/inkling-2-small","deepseek/deepseek-v4.1-flash-1017"]'::jsonb
            OR p_routes IS DISTINCT FROM '{"thinkingmachines/inkling-2-small":"primeintellect/fp4",
                                          "deepseek/deepseek-v4.1-flash-1017":"particle-ai/us/flex"}'::jsonb
            OR (p_scenarios->>0 ~ '^P8-s[123][0-9]{7}$') IS NOT TRUE
            OR p_scenarios->>0 ~ '^P8-s[123]0000[23][0-9]{2}$'
            OR p_scenarios IS DISTINCT FROM jsonb_build_array(p_scenarios->>0,p_scenarios->>0,
                                                               p_scenarios->>0,p_scenarios->>0)))
        OR (NOT icp_wave AND m.id='thinkingmachines/inkling-2-mini'$new$;
 guard text := $old$ IF p_expected_model IS NULL THEN RETURN jsonb_build_object('model',generator); END IF;$old$;
 guarded text := $new$ IF p_models ? 'thinkingmachines/inkling-2-small' AND NOT EXISTS (
   SELECT FROM public.collection_selected_slots s WHERE s.batch_id=p_batch AND s.slot=n
     AND s.draw_cap=(p_budgets->>generator)::bigint
 ) THEN RETURN NULL; END IF;
$new$ || guard;
BEGIN
 SELECT pg_get_functiondef(p.oid),to_jsonb(p)-'prosrc' INTO STRICT body,prior
 FROM pg_proc p WHERE p.oid=claim AND p.prosecdef AND p.proowner='lab_arena_owner'::regrole;
 IF cardinality(string_to_array(body,guard))<>2 THEN
   RAISE EXCEPTION '871 unexpected preview guard for %',claim;
 END IF;
 IF cardinality(string_to_array(body,original))=2 AND strpos(body,'thinkingmachines/inkling-2-small')=0 THEN
   EXECUTE replace(replace(body,original,revised),guard,guarded);
 ELSIF strpos(body,original)<>0 OR cardinality(string_to_array(body,revised))<>2
       OR cardinality(string_to_array(body,guarded))<>2 THEN
   RAISE EXCEPTION '871 unexpected governed claim predecessor for %',claim;
 END IF;
 IF (SELECT to_jsonb(p)-'prosrc' FROM pg_proc p WHERE p.oid=claim) IS DISTINCT FROM prior THEN
   RAISE EXCEPTION '871 changed function authority for %',claim;
 END IF;
END $migration$;
COMMIT;
