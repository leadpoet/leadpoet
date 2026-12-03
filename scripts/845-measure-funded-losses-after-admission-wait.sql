-- A claim can wait on the funding lock after its SQL statement starts.
-- Include outcomes visible when the existing loss guard actually runs.
BEGIN;
SET LOCAL search_path=pg_catalog;
SET LOCAL lock_timeout='4s';
SET LOCAL statement_timeout='25s';
SELECT pg_advisory_xact_lock(hashtextextended('collection_claim:finney:71',0));

DO $migration$
DECLARE
 fn regprocedure:='public.collection_loss_limited_keys_v1(jsonb)'::regprocedure;
 definition text; attributes jsonb; source_hash text; prior_acl aclitem[]; had_create boolean;
 old_hash constant text:='022585ae1cc511a8281280f8b68c4339d4be13a05038f2d7331a2500fd1c2604';
 new_hash constant text:='3d838cf48db198b475b664ba322158fc079ecdc02b5dd1ef8949b1a7b9b0f6f0';
 old_select constant text:=' SELECT requested.model,active.key_id';
BEGIN
 SELECT pg_get_functiondef(f.oid),to_jsonb(f)-'prosrc',encode(sha256(convert_to(f.prosrc,'UTF8')),'hex')
 INTO STRICT definition,attributes,source_hash FROM pg_proc f
 WHERE f.oid=fn AND f.proowner='lab_arena_owner'::regrole AND NOT f.prosecdef
   AND f.provolatile='s' AND f.proconfig=ARRAY['search_path=pg_catalog'];
 IF source_hash=new_hash THEN RETURN; END IF;
 IF source_hash<>old_hash THEN RAISE EXCEPTION 'unexpected loss guard definition'; END IF;

 SELECT nspacl,has_schema_privilege('lab_arena_owner','public','CREATE') INTO prior_acl,had_create
 FROM pg_namespace WHERE nspname='public';
 GRANT CREATE ON SCHEMA public TO lab_arena_owner;
 definition:=replace(definition,old_select,
    E' WITH decision_clock AS MATERIALIZED (SELECT clock_timestamp() AS checked_at)\n'||old_select);
 EXECUTE replace(definition,'statement_timestamp()','(SELECT checked_at FROM decision_clock)');
 IF NOT had_create THEN REVOKE CREATE ON SCHEMA public FROM lab_arena_owner; END IF;
 IF (SELECT nspacl FROM pg_namespace WHERE nspname='public') IS DISTINCT FROM prior_acl OR
    NOT EXISTS(SELECT FROM pg_proc f WHERE f.oid=fn AND to_jsonb(f)-'prosrc'=attributes
        AND encode(sha256(convert_to(f.prosrc,'UTF8')),'hex')=new_hash)
 THEN RAISE EXCEPTION 'loss guard timing or authority differs'; END IF;
END $migration$;
COMMIT;
