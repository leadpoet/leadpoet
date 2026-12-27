-- A lease can expire while a vault consumer waits for the job, key or
-- reservation lock. Both consumers require a successful single-use insert
-- before opening a key. A skipped insert follows their normal refusal path.
BEGIN;
SET LOCAL search_path=pg_catalog;
SET LOCAL lock_timeout='4s';
SET LOCAL statement_timeout='30s';

DO $install$
DECLARE
 prior_acl aclitem[];
 had_create boolean;
BEGIN
 SELECT nspacl,has_schema_privilege('lab_arena_owner','public','CREATE')
 INTO STRICT prior_acl,had_create FROM pg_namespace WHERE nspname='public';
 IF NOT had_create THEN GRANT CREATE ON SCHEMA public TO lab_arena_owner; END IF;

 CREATE OR REPLACE FUNCTION public.collection_dispatch_lease_guard_v1()
 RETURNS trigger LANGUAGE plpgsql SECURITY INVOKER SET search_path=pg_catalog AS $guard$
 DECLARE
  deadline timestamptz;
  live_running boolean;
 BEGIN
  -- The consumers already lock this row. Read the clock *after* locking,
  -- never in the WHERE clause evaluated before PostgreSQL waits.
  SELECT j.lease_expires_at,j.mode='live' AND j.status='running' INTO deadline,live_running
  FROM public.collection_jobs j WHERE j.job_id=NEW.job_id FOR UPDATE;
  IF live_running IS NOT TRUE OR deadline IS NULL OR deadline<=clock_timestamp() THEN
   RETURN NULL;
  END IF;
  RETURN NEW;
 END $guard$;
 ALTER FUNCTION public.collection_dispatch_lease_guard_v1() OWNER TO lab_arena_owner;
 REVOKE ALL ON FUNCTION public.collection_dispatch_lease_guard_v1()
 FROM PUBLIC,anon,authenticated,service_role,lab_arena_service;

 IF NOT had_create THEN REVOKE CREATE ON SCHEMA public FROM lab_arena_owner; END IF;
 IF (SELECT nspacl FROM pg_namespace WHERE nspname='public') IS DISTINCT FROM prior_acl
 THEN RAISE EXCEPTION 'public schema authority changed'; END IF;
END $install$;

-- A late receipt for an existing dispatch is an UPDATE and remains valid.
CREATE OR REPLACE TRIGGER collection_dispatch_lease_guard
 BEFORE INSERT ON public.collection_vault_dispatches
 FOR EACH ROW EXECUTE FUNCTION public.collection_dispatch_lease_guard_v1();
COMMIT;
