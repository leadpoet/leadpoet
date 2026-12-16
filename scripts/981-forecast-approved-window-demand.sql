-- Change the lookahead only. The existing owner opt-in, funding, route,
-- freshness, qualification, claim lock and one-window audit rules still apply.
BEGIN;
SET LOCAL search_path=pg_catalog;
SET LOCAL lock_timeout='4s';
SET LOCAL statement_timeout='25s';
SELECT pg_advisory_xact_lock(hashtextextended('collection_refill:finney:71',0));

DO $patch$
DECLARE
  fn regprocedure := 'public.collection_auto_refill_v1()'::regprocedure;
  before_hash constant text := '5c4a8cc04f1ee210244d6d2d7f16ed77fb2528068f240b90e1727d92553398a0';
  after_hash constant text := 'a2b9b489b54bee112c82161bdc3f6504419badc4a2088d1dfd86aad6db4ee691';
  prior constant text := $old$  -- 144 minutes at the last 30 minutes of starts, with one configured wave as a floor.
  goal := greatest(lanes,(starts*144+29)/30);$old$;
  revised constant text := $new$  -- Keep the 144-minute baseline and one funded wave. If demand just
  -- accelerated, also cover 30 minutes at the last five minutes' pace.
  -- This can raise the velocity target by at most 25 percent.
  SELECT greatest(lanes,(starts*144+29)/30,6*count(*)) INTO goal
    FROM public.collection_jobs j
    WHERE j.mode='live' AND j.network='finney' AND j.netuid=71 AND j.batch_id LIKE 'pool-%'
      AND j.created_at>=statement_timestamp()-interval '5 minutes';$new$;
  definition text;
  attrs jsonb;
  source_hash text;
  schema_acl aclitem[];
  had_create boolean;
BEGIN
  SELECT pg_get_functiondef(fn),to_jsonb(p)-'prosrc',encode(sha256(convert_to(p.prosrc,'UTF8')),'hex')
    INTO STRICT definition,attrs,source_hash FROM pg_proc p
    WHERE p.oid=fn AND p.proowner='lab_arena_owner'::regrole AND p.prosecdef
      AND p.proconfig=ARRAY['search_path=pg_catalog'];
  IF source_hash=after_hash THEN RETURN; END IF;
  IF source_hash<>before_hash OR cardinality(string_to_array(definition,prior))<>2 THEN
    RAISE EXCEPTION 'unexpected native refill forecast predecessor';
  END IF;
  SELECT nspacl,has_schema_privilege('lab_arena_owner','public','CREATE') INTO STRICT schema_acl,had_create
    FROM pg_namespace WHERE nspname='public';
  IF NOT had_create THEN GRANT CREATE ON SCHEMA public TO lab_arena_owner; END IF;
  EXECUTE replace(definition,prior,revised);
  IF NOT EXISTS(SELECT FROM pg_proc p WHERE p.oid=fn AND to_jsonb(p)-'prosrc'=attrs
     AND encode(sha256(convert_to(p.prosrc,'UTF8')),'hex')=after_hash)
  THEN RAISE EXCEPTION 'native refill implementation or authority differs'; END IF;
  IF NOT had_create THEN REVOKE CREATE ON SCHEMA public FROM lab_arena_owner; END IF;
  IF (SELECT nspacl FROM pg_namespace WHERE nspname='public') IS DISTINCT FROM schema_acl
  THEN RAISE EXCEPTION 'schema privileges changed'; END IF;
END $patch$;
COMMIT;
