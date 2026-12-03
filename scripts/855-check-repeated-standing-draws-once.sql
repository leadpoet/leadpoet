-- Re-certify the verified sparse-refusal candidate implementation. Future
-- candidate-policy changes still take the original full signed-room path.
-- In an established bounded batch, validate each distinct scenario ID once in
-- each membership check. All original positions and comparison inputs survive.
BEGIN;
SET LOCAL search_path=pg_catalog;
SET LOCAL lock_timeout='4s';
SET LOCAL statement_timeout='30s';
SELECT pg_advisory_xact_lock(hashtextextended('collection_claim:finney:71',0));

DO $migration$
DECLARE
 f regprocedure:='public.collection_governed_claim_v1(uuid,text,text,text,text,jsonb,jsonb,jsonb,jsonb,text,text,bigint,jsonb)'::regprocedure;
 def text; attrs jsonb; original_hash text; marker text; replacement text; expected integer;
BEGIN
 SELECT pg_get_functiondef(f),to_jsonb(p)-'prosrc',encode(sha256(convert_to(p.prosrc,'UTF8')),'hex')
 INTO STRICT def,attrs,original_hash FROM pg_proc p WHERE oid=f AND proowner='lab_arena_owner'::regrole AND prosecdef;
 IF original_hash='67d5af9048601e1d374e5bed5e116eb7f157f6e427b779b4c2f57a81c27f611a' THEN RETURN; END IF;
 IF original_hash<>'97828c7b423ad6a277e1c486325e17b1260bec2836057a47975911fb7792b601' OR NOT EXISTS (
   SELECT FROM pg_proc WHERE oid='public.collection_funding_candidates_v1(integer)'::regprocedure
     AND proowner='lab_arena_owner'::regrole AND NOT prosecdef AND provolatile='s'
     AND encode(sha256(convert_to(prosrc,'UTF8')),'hex')='6ee1598780eecbb78cdc91bf88486b0920042239936eb5c84479806a6edc8322'
 ) THEN RAISE EXCEPTION 'unexpected standing claim or candidate policy'; END IF;
 FOR marker,replacement,expected IN SELECT * FROM (VALUES
   ($old$scenario text; job public.collection_jobs;$old$,$new$policy_scenarios jsonb := p_scenarios;
 scenario text; job public.collection_jobs;$new$,1),
   ($old$ IF jsonb_typeof(p_scenarios) IS DISTINCT FROM 'array'$old$,$new$ -- Only repeated membership tests use the compact list. Frozen batch identity,
 -- registry version checks, slot selection and the funded claim keep the ordered input.
 IF established_admission AND jsonb_typeof(p_scenarios)='array' THEN
   IF jsonb_array_length(p_scenarios) BETWEEN 2 AND 4096 THEN
     SELECT jsonb_agg(DISTINCT item) INTO policy_scenarios FROM jsonb_array_elements(p_scenarios) ids(item);
   END IF;
 END IF;
 IF jsonb_typeof(p_scenarios) IS DISTINCT FROM 'array'$new$,1),
   ($old$FROM jsonb_array_elements_text(p_scenarios) s(id)$old$,$new$FROM jsonb_array_elements_text(policy_scenarios) s(id)$new$,2),
   ($old$157fcd65580ba2f317833d0f4430252df5091a8f007f13be2fd926fb89933227$old$,$new$6ee1598780eecbb78cdc91bf88486b0920042239936eb5c84479806a6edc8322$new$,1)
 ) AS parts(before_text,after_text,occurrences) LOOP
   IF cardinality(string_to_array(def,marker))<>expected+1 THEN RAISE EXCEPTION 'unexpected claim input'; END IF;
   def:=replace(def,marker,replacement);
 END LOOP;
 EXECUTE def;
 IF NOT EXISTS (SELECT FROM pg_proc p WHERE oid=f AND to_jsonb(p)-'prosrc'=attrs AND
    encode(sha256(convert_to(p.prosrc,'UTF8')),'hex')='67d5af9048601e1d374e5bed5e116eb7f157f6e427b779b4c2f57a81c27f611a') THEN
    RAISE EXCEPTION 'standing claim authority or body differs';
 END IF;
END
$migration$;
COMMIT;
