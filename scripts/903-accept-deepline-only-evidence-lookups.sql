-- A company evidence lookup runs four fixed Deepline operations and never calls a model.
-- The funding guard accepts its job on settled Deepline calls from the job's own sealed
-- Deepline key, only for pool research scenarios named research-evidence-<16 hex>.
-- The verified bill (798) still requires a signed vault response receipt for every call.
-- Every other job keeps the original rule: one paid OpenRouter call.
BEGIN;
SET LOCAL search_path=pg_catalog;
SET LOCAL lock_timeout='5s';
SET LOCAL statement_timeout='60s';
SELECT pg_advisory_xact_lock(hashtextextended('collection_claim:finney:71',0));

CREATE TEMP TABLE evidence903_acl ON COMMIT DROP AS
 SELECT nspacl,has_schema_privilege('lab_arena_owner','public','CREATE') had_create
 FROM pg_namespace WHERE nspname='public';
GRANT CREATE ON SCHEMA public TO lab_arena_owner;

DO $guard903$
DECLARE
 fn constant regprocedure:='public.collection_verify_funding_v1()'::regprocedure;
 prior constant text:=$old$WHERE c.job_id=NEW.job_id AND c.provider='openrouter' AND r.http_status=200 AND r.cost_microusd>0)$old$;
 replacement constant text:=$new$WHERE c.job_id=NEW.job_id AND (c.provider='openrouter' OR (c.provider='deepline'
       AND c.key_id=NEW.deepline_key_id AND NEW.batch_id ~ '^pool-[a-f0-9]{64}$'
       AND NEW.scenario_id ~ '^research-evidence-[a-f0-9]{16}$')) AND r.http_status=200 AND r.cost_microusd>0)$new$;
 source text; attrs jsonb;
BEGIN
 SELECT pg_get_functiondef(p.oid),to_jsonb(p)-'prosrc' INTO STRICT source,attrs FROM pg_proc p
 WHERE p.oid=fn AND p.proowner='lab_arena_owner'::regrole AND NOT p.prosecdef;
 IF strpos(source,replacement)>0 AND strpos(source,prior)=0 THEN RETURN; END IF;
 IF cardinality(string_to_array(source,prior))<>2 THEN RAISE EXCEPTION 'unexpected collection funding guard'; END IF;
 EXECUTE replace(source,prior,replacement);
 IF (SELECT to_jsonb(p)-'prosrc' FROM pg_proc p WHERE p.oid=fn) IS DISTINCT FROM attrs
 THEN RAISE EXCEPTION 'collection funding guard authority changed'; END IF;
END $guard903$;

DO $acl903$
BEGIN
 IF NOT (SELECT had_create FROM evidence903_acl) THEN REVOKE CREATE ON SCHEMA public FROM lab_arena_owner; END IF;
 IF (SELECT nspacl FROM pg_namespace WHERE nspname='public') IS DISTINCT FROM (SELECT nspacl FROM evidence903_acl)
 THEN RAISE EXCEPTION 'schema authority changed'; END IF;
END $acl903$;
COMMIT;
