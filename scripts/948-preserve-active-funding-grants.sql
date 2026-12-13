-- A miner can have several live grants. Keep the statement's recent history
-- and include every older unrevoked registration so it can still be stopped.
BEGIN;
SET LOCAL search_path=pg_catalog;
SET LOCAL lock_timeout='5s';
SET LOCAL statement_timeout='30s';

DO $patch$
DECLARE
 fn constant regprocedure := 'public.collection_statement_v1(text,text)'::regprocedure;
 prior constant text := $old$FROM public.collection_registrations r WHERE r.miner_hotkey=p_hotkey AND r.mode=p_mode
   ORDER BY r.created_at DESC,r.registration_id LIMIT 50$old$;
 replacement constant text := $new$FROM (
     SELECT g.*, row_number() OVER (ORDER BY g.created_at DESC,g.registration_id) AS recency
     FROM public.collection_registrations g WHERE g.miner_hotkey=p_hotkey AND g.mode=p_mode
   ) r WHERE r.revoked_at IS NULL OR r.recency<=50$new$;
 definition text;
 attributes jsonb;
 previous_acl aclitem[];
 had_create boolean;
BEGIN
 SELECT pg_get_functiondef(p.oid),to_jsonb(p)-'prosrc' INTO STRICT definition,attributes
 FROM pg_proc p WHERE p.oid=fn AND p.proowner='lab_arena_owner'::regrole AND p.prosecdef AND p.provolatile='s';
 IF strpos(definition,replacement)>0 THEN RETURN; END IF;
 IF cardinality(string_to_array(definition,prior))<>2 OR strpos(definition,'AS quote_epoch')=0
    OR strpos(definition,'END ORDER BY created_at DESC,registration_id) FROM enrollments e')=0 THEN
   RAISE EXCEPTION 'unexpected miner statement before active grant change';
 END IF;

 SELECT nspacl,has_schema_privilege('lab_arena_owner','public','CREATE') INTO previous_acl,had_create
 FROM pg_namespace WHERE nspname='public';
 GRANT CREATE ON SCHEMA public TO lab_arena_owner;
 EXECUTE replace(definition,prior,replacement);
 IF NOT had_create THEN REVOKE CREATE ON SCHEMA public FROM lab_arena_owner; END IF;
 IF (SELECT to_jsonb(p)-'prosrc' FROM pg_proc p WHERE p.oid=fn) IS DISTINCT FROM attributes
    OR (SELECT nspacl FROM pg_namespace WHERE nspname='public') IS DISTINCT FROM previous_acl THEN
   RAISE EXCEPTION 'miner statement authority changed';
 END IF;
END $patch$;
COMMIT;
