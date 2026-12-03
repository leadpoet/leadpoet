-- Retain the installed round trigger and explicit application grants. The
-- historical rerun guard is absent on fresh installations.
BEGIN;
SET LOCAL search_path = pg_catalog;
SET LOCAL lock_timeout = '2s';
SET LOCAL statement_timeout = '15s';

DO $migration$
DECLARE
  guard oid := to_regprocedure('public.lab_arena_sep15_rerun_publication_guard_v1()');
  app_role text;
  named_acl aclitem[];
  actual_acl aclitem[];
BEGIN
  IF guard IS NULL THEN
    RETURN;
  END IF;
  IF NOT EXISTS (
    SELECT FROM pg_proc p JOIN pg_trigger t ON t.tgfoid=p.oid
    WHERE p.oid=guard AND p.proowner='lab_arena_owner'::regrole
      AND p.prosecdef AND p.prorettype='trigger'::regtype
      AND t.tgrelid=to_regclass('public.lab_arena_rounds')
      AND t.tgname='lab_arena_sep15_rerun_publication_guard'
      AND NOT t.tgisinternal AND t.tgenabled IN ('O','A')
  ) THEN
    RAISE EXCEPTION 'Historical publication guard identity or trigger differs';
  END IF;
  SELECT proacl INTO actual_acl FROM pg_proc WHERE oid=guard;
  FOREACH app_role IN ARRAY ARRAY['anon','authenticated','service_role'] LOOP
    IF NOT EXISTS (
      SELECT FROM aclexplode(actual_acl) a
      WHERE a.grantee=to_regrole(app_role) AND a.privilege_type='EXECUTE'
    ) THEN
      RAISE EXCEPTION 'Missing explicit publication guard grant for %', app_role;
    END IF;
  END LOOP;

  -- The grantee of an empty ACL name is PUBLIC. Use PostgreSQL's ACL
  -- comparison for the snapshot; role names with quoting remain intact.
  SELECT array_agg(entry ORDER BY entry::text) INTO named_acl
  FROM unnest(actual_acl) entry WHERE entry::text NOT LIKE '=%';
  REVOKE EXECUTE ON FUNCTION public.lab_arena_sep15_rerun_publication_guard_v1() FROM PUBLIC;
  SELECT proacl INTO actual_acl FROM pg_proc WHERE oid=guard;
  IF EXISTS (SELECT FROM aclexplode(actual_acl) a WHERE a.grantee=0)
     OR (SELECT array_agg(entry ORDER BY entry::text) FROM unnest(actual_acl) entry)
        IS DISTINCT FROM named_acl THEN
    RAISE EXCEPTION 'Unexpected change to publication guard grants';
  END IF;
END
$migration$;
COMMIT;
