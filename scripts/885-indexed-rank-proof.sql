-- Keep the rank-cap index order until the first qualifying witness.
-- OFFSET 0 keeps PostgreSQL from flattening probes into full joins and sorts.
-- No candidate limit. Funding predicates and the native fallback stay unchanged.
BEGIN;
SET LOCAL search_path=pg_catalog;
SET LOCAL lock_timeout='4s';
SET LOCAL statement_timeout='30s';
SELECT pg_advisory_xact_lock(hashtextextended('collection_claim:finney:71',0));
CREATE TEMP TABLE schema_acl_885 ON COMMIT DROP AS
 SELECT nspacl,has_schema_privilege('lab_arena_owner','public','CREATE') had_create
 FROM pg_namespace WHERE nspname='public';
GRANT CREATE ON SCHEMA public TO lab_arena_owner;

DO $patch$
DECLARE
 f regprocedure:='public.collection_hint_lower_ranks_closed_v1()'::regprocedure;
 definition text; body text; attrs jsonb;
 old text:=$old$-- The canonical floor is a minimum. One established, still-unfinished
   -- rank-zero draw therefore bounds the floor of every lower rank from above.
   SELECT s.draw_cap AS ceiling
   FROM public.collection_selected_slots s JOIN public.collection_batches b USING(batch_id)
   WHERE s.work_rank=0 AND NOT coalesce(((SELECT public.collection_held_evaluation_draws_v1())->s.batch_id) ? s.slot::text,false) AND s.draw_cap>0 AND s.draw_cap=(b.budgets->>(b.models->>s.slot))::bigint
     AND b.models->>s.slot IS DISTINCT FROM (SELECT public.collection_unavailable_flash_v1())
     AND NOT EXISTS(SELECT FROM public.collection_jobs j WHERE (j.batch_id,j.slot)=(s.batch_id,s.slot)
                     AND j.status IN ('accepted','rejected','failed'))
     AND EXISTS(SELECT FROM public.collection_jobs j WHERE j.batch_id=s.batch_id AND j.model=b.models->>s.slot
                AND j.mode='live' AND j.status='accepted' AND j.artifact_sha256 IS NOT NULL AND j.price_microusd>0)
   ORDER BY s.draw_cap,s.batch_id,s.slot LIMIT 1$old$;
 updated text:=$new$-- The canonical floor is a minimum. One established, still-unfinished
   -- rank-zero draw therefore bounds the floor of every lower rank from above.
   SELECT s.draw_cap AS ceiling
   FROM (
     SELECT * FROM public.collection_selected_slots
     WHERE work_rank=0 AND draw_cap>0 ORDER BY draw_cap,batch_id,slot OFFSET 0
   ) s CROSS JOIN LATERAL (
     SELECT models,budgets FROM public.collection_batches b WHERE b.batch_id=s.batch_id OFFSET 0
   ) b
   WHERE s.work_rank=0 AND NOT coalesce(((SELECT public.collection_held_evaluation_draws_v1())->s.batch_id) ? s.slot::text,false) AND s.draw_cap>0 AND s.draw_cap=(b.budgets->>(b.models->>s.slot))::bigint
     AND b.models->>s.slot IS DISTINCT FROM (SELECT public.collection_unavailable_flash_v1())
     AND NOT EXISTS(SELECT FROM public.collection_jobs j WHERE (j.batch_id,j.slot)=(s.batch_id,s.slot)
                     AND j.status IN ('accepted','rejected','failed') OFFSET 0)
     AND EXISTS(SELECT FROM public.collection_jobs j WHERE j.batch_id=s.batch_id AND j.model=b.models->>s.slot
                AND j.mode='live' AND j.status='accepted' AND j.artifact_sha256 IS NOT NULL AND j.price_microusd>0 OFFSET 0)
   ORDER BY s.draw_cap,s.batch_id,s.slot LIMIT 1$new$;
BEGIN
 SELECT pg_get_functiondef(f),p.prosrc,to_jsonb(p)-'prosrc' INTO STRICT definition,body,attrs
 FROM pg_proc p WHERE p.oid=f AND p.proowner='lab_arena_owner'::regrole AND NOT p.prosecdef;
 IF encode(sha256(convert_to(body,'UTF8')),'hex')='fbf45223d0231f8eeaee23625bf1cbef373e1c9dad5a07cb7debba5742898372' THEN
   EXECUTE replace(definition,old,updated);
 END IF;
 IF (SELECT encode(sha256(convert_to(prosrc,'UTF8')),'hex') FROM pg_proc WHERE oid=f)
     IS DISTINCT FROM '6b8cd8a447455e7dbae71457d0723b073d0c54106d7ab8a64a37d95cd1ee6ea2'
 THEN RAISE EXCEPTION 'unexpected rank proof body'; END IF;
 IF (SELECT to_jsonb(p)-'prosrc' FROM pg_proc p WHERE p.oid=f) IS DISTINCT FROM attrs
 THEN RAISE EXCEPTION 'standing hint access changed'; END IF;
 IF NOT (SELECT had_create FROM schema_acl_885) THEN REVOKE CREATE ON SCHEMA public FROM lab_arena_owner; END IF;
 IF (SELECT nspacl FROM pg_namespace WHERE nspname='public') IS DISTINCT FROM (SELECT nspacl FROM schema_acl_885)
 THEN RAISE EXCEPTION 'public schema privileges changed'; END IF;
END $patch$;
COMMIT;
