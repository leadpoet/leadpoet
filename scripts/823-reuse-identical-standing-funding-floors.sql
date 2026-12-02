-- A statement uses one snapshot. Equal protected draw caps have identical spare
-- wallets. A pack whose cheapest model exceeds the known room has no candidate.
BEGIN;
SET LOCAL search_path=pg_catalog;
SET LOCAL lock_timeout='4s';
SET LOCAL statement_timeout='30s';
SELECT pg_advisory_xact_lock(hashtextextended('lab-arena-claim-control',0));
SELECT pg_advisory_xact_lock(hashtextextended('collection_claim:finney:71',0));

DO $migration$
DECLARE
 phase regprocedure := 'public.collection_phase_grant_map_v1(text)'::regprocedure;
 claim regprocedure := 'public.collection_governed_claim_v1(uuid,text,text,text,text,jsonb,jsonb,jsonb,jsonb,text,text,bigint,jsonb)'::regprocedure;
 phase_before text; claim_before text; phase_src text; phase_after text; claim_after text;
 old_digest text := '564be1087829e2b40611c2ea289ed992b4d2a023ef62cdec9988b0068828b15d';
 phase_attrs jsonb; claim_attrs jsonb; saved_acl aclitem[]; had_create boolean;
 old_end text := $old$SELECT jsonb_object_agg(work_rank::text, CASE WHEN floor=1
   THEN '{"keys":{},"normal":0,"maximum":0}'::jsonb ELSE public.collection_spare_grants_v1(floor) END)
 FROM floors WHERE floor IS NOT NULL$old$;
 new_end text := $new$, rooms AS MATERIALIZED (
   SELECT floor, CASE WHEN floor=1 THEN '{"keys":{},"normal":0,"maximum":0}'::jsonb
               ELSE public.collection_spare_grants_v1(floor) END AS room
   FROM (SELECT DISTINCT floor FROM floors WHERE floor IS NOT NULL) distinct_floors
 )
 SELECT jsonb_object_agg(work_rank::text,room) FROM floors JOIN rooms USING(floor)$new$;
 anchor text := 'first_rank_only:=NOT research_pool AND EXISTS (';
 budget_check text := $check$IF NOT research_pool AND NOT EXISTS (
       SELECT FROM jsonb_array_elements_text(p_models) funded(model)
       WHERE (p_budgets->>funded.model)::bigint<=available
     ) THEN RETURN NULL; END IF;
     $check$;
BEGIN
 SELECT pg_get_functiondef(phase),p.prosrc,to_jsonb(p)-'prosrc' INTO STRICT phase_before,phase_src,phase_attrs
 FROM pg_proc p WHERE oid=phase AND proowner='lab_arena_owner'::regrole AND prosecdef AND provolatile='s';
 SELECT pg_get_functiondef(claim),to_jsonb(p)-'prosrc' INTO STRICT claim_before,claim_attrs
 FROM pg_proc p WHERE oid=claim AND proowner='lab_arena_owner'::regrole AND prosecdef;
 IF strpos(phase_src,new_end)>0 AND strpos(claim_before,budget_check||anchor)>0 AND
    strpos(claim_before,encode(sha256(convert_to(phase_src,'UTF8')),'hex'))>0 THEN RETURN; END IF;
 IF encode(sha256(convert_to(phase_src,'UTF8')),'hex')<>old_digest OR strpos(phase_src,old_end)=0
    OR cardinality(string_to_array(claim_before,old_digest))<>2
    OR cardinality(string_to_array(claim_before,anchor))<>2
    OR strpos(claim_before,'gov_limit-public.collection_epoch_liability_v1(p_epoch)')=0 THEN
   RAISE EXCEPTION 'unexpected standing funding or claim definition';
 END IF;
 phase_after:=replace(phase_src,old_end,new_end);
 -- Retain the front-rank shortcut's exact source pin for the equivalent map.
 claim_after:=replace(replace(claim_before,old_digest,encode(sha256(convert_to(phase_after,'UTF8')),'hex')),anchor,budget_check||anchor);
 SELECT nspacl,has_schema_privilege('lab_arena_owner','public','CREATE') INTO saved_acl,had_create FROM pg_namespace WHERE nspname='public';
 GRANT CREATE ON SCHEMA public TO lab_arena_owner;
 EXECUTE replace(phase_before,phase_src,phase_after);
 EXECUTE claim_after;
 IF NOT had_create THEN REVOKE CREATE ON SCHEMA public FROM lab_arena_owner; END IF;
 IF (SELECT to_jsonb(p)-'prosrc' FROM pg_proc p WHERE oid=phase) IS DISTINCT FROM phase_attrs
 OR (SELECT to_jsonb(p)-'prosrc' FROM pg_proc p WHERE oid=claim) IS DISTINCT FROM claim_attrs
 OR (SELECT nspacl FROM pg_namespace WHERE nspname='public') IS DISTINCT FROM saved_acl THEN
   RAISE EXCEPTION 'standing funding or claim authority changed';
 END IF;
END
$migration$;
COMMIT;
