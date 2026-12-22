-- One authoritative candidate query for both the regular cursor and short
-- OpenRouter windows. Never grant settlement or credential access here.
BEGIN;
SET LOCAL lock_timeout='5s';
SET LOCAL statement_timeout='60s';
SET LOCAL search_path=pg_catalog;
DO $migration$
DECLARE
  old_fn regprocedure := 'public.collection_pending_billing_v1(uuid,text)'::regprocedure;
  new_sig text := 'public.collection_pending_billing_window_v1(uuid,text,bigint,bigint)';
  src text;
  prior jsonb;
  had_create boolean := has_schema_privilege('lab_arena_owner','public','CREATE');
  prior_acl aclitem[] := (SELECT nspacl FROM pg_namespace WHERE nspname='public');
  wrapper text := 'SELECT public.collection_pending_billing_window_v1(p_after_job,p_after_request,NULL,NULL)';
BEGIN
  SELECT p.prosrc,to_jsonb(p)-'prosrc' INTO STRICT src,prior
    FROM pg_proc p WHERE p.oid=old_fn AND p.prosecdef AND p.proowner='lab_arena_owner'::regrole;
  IF src=wrapper AND to_regprocedure(new_sig) IS NOT NULL THEN RETURN; END IF;
  IF to_regprocedure(new_sig) IS NOT NULL OR encode(sha256(convert_to(src,'UTF8')),'hex') NOT IN (
    '35f7030241289bba5ec751a0cc0d3ca135d8b21b9f72f14a941baa1fdaf11538', -- 750
    'baf709b3004c4c77b3109344b160d2ff537d8baaf7d269ff6d1d38405eed520c'  -- 881
  ) THEN RAISE EXCEPTION 'unexpected pending billing predecessor'; END IF;

  src := replace(src,'r.provider_id generation,',
    'r.provider_id generation, floor(extract(epoch FROM coalesce(j.finished_at,c.created_at)))::bigint created_unix,');
  src := replace(src,'to_jsonb(candidate) ORDER BY',
    $projection$(CASE WHEN candidate.provider='openrouter' THEN to_jsonb(candidate)
      ELSE to_jsonb(candidate)-'created_unix' END) ORDER BY$projection$);
  src := replace(src,'AND (p_after_job IS NULL',
    $window$AND ((p_since IS NULL AND p_until IS NULL) OR
      (c.provider='openrouter' AND p_since>=0 AND p_until>p_since
       AND coalesce(j.finished_at,c.created_at)>=to_timestamp(p_since)
       AND coalesce(j.finished_at,c.created_at)<to_timestamp(p_until)))
    AND (p_after_job IS NULL$window$);
  IF strpos(src,'p_until>p_since')=0 OR strpos(src,'bigint created_unix')=0 THEN
    RAISE EXCEPTION 'billing window anchors changed';
  END IF;
  IF NOT had_create THEN GRANT CREATE ON SCHEMA public TO lab_arena_owner; END IF;
  EXECUTE format('CREATE FUNCTION public.collection_pending_billing_window_v1(
    p_after_job uuid,p_after_request text,p_since bigint,p_until bigint)
    RETURNS jsonb LANGUAGE sql STABLE SECURITY DEFINER SET search_path=pg_catalog AS %L',src);
  EXECUTE 'ALTER FUNCTION '||new_sig||' OWNER TO lab_arena_owner';
  EXECUTE 'REVOKE ALL ON FUNCTION '||new_sig||' FROM PUBLIC,anon,authenticated,service_role,lab_arena_service';
  EXECUTE 'GRANT EXECUTE ON FUNCTION '||new_sig||' TO lab_arena_service';
  EXECUTE format('CREATE OR REPLACE FUNCTION public.collection_pending_billing_v1(
    p_after_job uuid,p_after_request text) RETURNS jsonb LANGUAGE sql STABLE SECURITY DEFINER
    SET search_path=pg_catalog AS %L',wrapper);
  IF NOT had_create THEN REVOKE CREATE ON SCHEMA public FROM lab_arena_owner; END IF;
  IF (SELECT to_jsonb(p)-'prosrc' FROM pg_proc p WHERE p.oid=old_fn) IS DISTINCT FROM prior
     OR (SELECT nspacl FROM pg_namespace WHERE nspname='public') IS DISTINCT FROM prior_acl
  THEN RAISE EXCEPTION 'billing permissions changed'; END IF;
END $migration$;
NOTIFY pgrst,'reload schema';
COMMIT;
