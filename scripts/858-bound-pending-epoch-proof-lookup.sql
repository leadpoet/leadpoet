-- Look up each unresolved job's original governed record by its unique ID.
-- Keep the two deployment-specific cutover epochs and every financial predicate.
BEGIN;
SET LOCAL search_path=pg_catalog;
SET LOCAL lock_timeout='4s';
SET LOCAL statement_timeout='30s';
DO $patch$
DECLARE
 f regprocedure:='public.collection_epoch_liability_v1(bigint)'::regprocedure;
 attrs jsonb; original text; definition text; normalized text;
 cutoff_pattern constant text:='[0-9]+ (/\* (incomplete_generator_cutover|final_nonpayable_cutover) \*/)';
 old_join constant text:=$old$JOIN public.collection_governed_jobs g ON g.job_id=pending.job_id$old$;
 new_join constant text:=$new$JOIN LATERAL (
      SELECT pending_evidence.job_id,pending_evidence.budget_epoch,pending_evidence.finished_epoch,
             pending_evidence.incomplete_generator_sha256,pending_evidence.incomplete_generator_proof_epoch
      FROM public.collection_governed_jobs pending_evidence
      WHERE pending_evidence.job_id=pending.job_id OFFSET 0
    ) g ON true$new$;
BEGIN
 SELECT p.prosrc,pg_get_functiondef(f),to_jsonb(p)-'prosrc' INTO STRICT original,definition,attrs
 FROM pg_proc p WHERE p.oid=f AND p.proowner='lab_arena_owner'::regrole AND p.prosecdef AND p.provolatile='s';
 normalized:=regexp_replace(original,cutoff_pattern,'0 \1','g');
 IF encode(sha256(convert_to(normalized,'UTF8')),'hex')='c0e011c59352b7bd77a5fc9c2983d5b3b192a8b05e4f35fd493d9777308abdb2' THEN RETURN; END IF;
 IF encode(sha256(convert_to(normalized,'UTF8')),'hex')<>'b5fd03b383b6d752ada759a754a5cedb202b27e80907849355e25937e0c8d17c'
    OR cardinality(string_to_array(original,old_join))<>2 THEN RAISE EXCEPTION 'unexpected epoch liability function'; END IF;
 EXECUTE replace(definition,old_join,new_join);
 IF NOT EXISTS(SELECT FROM pg_proc p WHERE oid=f AND to_jsonb(p)-'prosrc'=attrs AND
    p.prosrc=replace(original,old_join,new_join)) THEN RAISE EXCEPTION 'unexpected epoch liability change'; END IF;
END $patch$;
COMMIT;
