-- Skip idle paid lanes when every remaining selected draw exceeds signed and
-- provider headroom. A hint never changes the allocator's own locked checks.
BEGIN;
SET LOCAL search_path=pg_catalog;
SET LOCAL lock_timeout='5s';
SET LOCAL statement_timeout='60s';
CREATE TEMP TABLE hint_acl ON COMMIT DROP AS
 SELECT nspacl,has_schema_privilege('lab_arena_owner','public','CREATE') had_create
 FROM pg_namespace WHERE nspname='public';
GRANT CREATE ON SCHEMA public TO lab_arena_owner;
DO $hint$
DECLARE f regprocedure:='public.collection_selected_packs_v1()'::regprocedure;
 body text; attrs jsonb; marker text;
BEGIN
 SELECT pg_get_functiondef(f),to_jsonb(p)-'prosrc' INTO STRICT body,attrs FROM pg_proc p
 WHERE p.oid=f AND p.prosecdef AND p.proowner='lab_arena_owner'::regrole;
 marker:='SELECT public.collection_phase_grant_map_v1(NULL) AS rooms';
 IF cardinality(string_to_array(body,marker))<>2 THEN RAISE EXCEPTION 'unexpected funded pack hint'; END IF;
 body:=replace(body,marker,marker||', CASE WHEN EXISTS (SELECT FROM public.collection_selected_slots WHERE work_rank>0) THEN public.collection_pool_fundable_v1() END max_available');
 marker:='AND (caps.rooms->s.work_rank::text IS NULL';
 IF cardinality(string_to_array(body,marker))<>2 THEN RAISE EXCEPTION 'unexpected ranked pack filter'; END IF;
 EXECUTE replace(body,marker,'AND (caps.max_available IS NULL OR s.draw_cap IS NULL OR s.draw_cap<=caps.max_available OR NOT EXISTS(SELECT FROM public.collection_batches frozen WHERE frozen.batch_id=s.batch_id)) '||marker);
 IF (SELECT to_jsonb(p)-'prosrc' FROM pg_proc p WHERE p.oid=f) IS DISTINCT FROM attrs THEN RAISE EXCEPTION 'hint authority changed'; END IF;
 IF NOT (SELECT had_create FROM pg_temp.hint_acl) THEN REVOKE CREATE ON SCHEMA public FROM lab_arena_owner; END IF;
 IF (SELECT nspacl FROM pg_namespace WHERE nspname='public') IS DISTINCT FROM (SELECT nspacl FROM pg_temp.hint_acl) THEN
   RAISE EXCEPTION 'schema privileges changed';
 END IF;
END $hint$;
COMMIT;
