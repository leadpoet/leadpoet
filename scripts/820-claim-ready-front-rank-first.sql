-- Rank zero has no higher work to protect. Only calculate spare funding for a
-- lower rank when the original slot query cannot find an eligible front draw.
BEGIN;
SET LOCAL search_path=pg_catalog;
SET LOCAL lock_timeout='4s';
SET LOCAL statement_timeout='30s';
SELECT pg_advisory_xact_lock(hashtextextended('lab-arena-claim-control',0));
SELECT pg_advisory_xact_lock(hashtextextended('collection_claim:finney:71',0));

DO $patch$
DECLARE
 f regprocedure:='public.collection_governed_claim_v1(uuid,text,text,text,text,jsonb,jsonb,jsonb,jsonb,text,text,bigint,jsonb)'::regprocedure;
 body text; attrs jsonb; saved_acl aclitem[]; had_create boolean;
 decl text:='phase_rooms jsonb;';
 phase text:='SELECT CASE WHEN NOT research_pool THEN public.collection_phase_grant_map_v1(p_batch) END INTO phase_rooms;';
 start_query text:='     WITH held_routes AS MATERIALIZED (';
 filter_slot text:='     WHERE (p_budgets->>(p_models->>candidate.slot))::bigint<=available';
 finish_query text:='     IF NOT FOUND THEN RETURN NULL; END IF;
   IF phase_rooms IS NOT NULL THEN';
BEGIN
 SELECT pg_get_functiondef(f),to_jsonb(p)-'prosrc' INTO STRICT body,attrs FROM pg_proc p
 WHERE p.oid=f AND p.proowner='lab_arena_owner'::regrole AND p.prosecdef;
 IF strpos(body,'first_rank_only boolean')>0 THEN RETURN; END IF;
 IF cardinality(string_to_array(body,decl))<>2 OR cardinality(string_to_array(body,phase))<>2
   OR cardinality(string_to_array(body,start_query))<>2 OR cardinality(string_to_array(body,filter_slot))<>2
   OR cardinality(string_to_array(body,finish_query))<>2
   OR strpos(body,'ORDER BY coalesce(selection.work_rank,0),')=0
   OR strpos(body,'collection_unavailable_flash_v1')=0 OR strpos(body,'collection_clipped_signed_room_v1')=0
 THEN RAISE EXCEPTION 'unexpected standing selection contract'; END IF;
 body:=replace(body,decl,decl||' first_rank_only boolean;');
 body:=replace(body,phase,$first$first_rank_only:=NOT research_pool AND EXISTS (
       SELECT FROM public.collection_selected_slots front
       WHERE front.batch_id=p_batch AND front.work_rank=0
         AND NOT EXISTS (SELECT FROM public.collection_jobs j WHERE (j.batch_id,j.slot)=(front.batch_id,front.slot))
     ) AND EXISTS (
       SELECT FROM pg_catalog.pg_proc ranks WHERE ranks.oid='public.collection_phase_grant_map_v1(text)'::regprocedure
       AND encode(sha256(convert_to(ranks.prosrc,'UTF8')),'hex')='564be1087829e2b40611c2ea289ed992b4d2a023ef62cdec9988b0068828b15d'
     );$first$);
 body:=replace(body,start_query,$loop$     LOOP
       IF NOT first_rank_only AND NOT research_pool THEN
         phase_rooms:=public.collection_phase_grant_map_v1(p_batch);
       END IF;
$loop$||start_query);
 body:=replace(body,filter_slot,filter_slot||'
       AND (NOT first_rank_only OR selection.work_rank=0)');
 body:=replace(body,finish_query,$finish$     EXIT WHEN FOUND;
     IF NOT first_rank_only THEN RETURN NULL; END IF;
     first_rank_only:=false;
     END LOOP;
   IF phase_rooms IS NOT NULL THEN$finish$);
 SELECT nspacl,has_schema_privilege('lab_arena_owner','public','CREATE') INTO saved_acl,had_create FROM pg_namespace WHERE nspname='public';
 GRANT CREATE ON SCHEMA public TO lab_arena_owner;
 EXECUTE body;
 IF NOT had_create THEN REVOKE CREATE ON SCHEMA public FROM lab_arena_owner; END IF;
 IF (SELECT to_jsonb(p)-'prosrc' FROM pg_proc p WHERE oid=f) IS DISTINCT FROM attrs
   OR (SELECT nspacl FROM pg_namespace WHERE nspname='public') IS DISTINCT FROM saved_acl
 THEN RAISE EXCEPTION 'standing selection authority changed'; END IF;
END $patch$;
COMMIT;
