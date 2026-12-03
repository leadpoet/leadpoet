-- Run on the Arena writer before activating the separately provisioned machine role.
DO $check$
DECLARE
  executor oid := 'arena_queue_executor'::regrole;
  queue_group oid := 'arena_queue_priority'::regrole;
  entrypoint oid := 'arena_ops.prioritize_registered_draws(text,boolean)'::regprocedure;
BEGIN
  IF NOT EXISTS (
    SELECT FROM pg_catalog.pg_roles WHERE oid=executor
      AND NOT (rolsuper OR rolcreatedb OR rolcreaterole OR rolreplication OR rolbypassrls OR rolinherit)
  ) OR (SELECT count(*) FROM pg_catalog.pg_auth_members WHERE member=executor) <> 1
    OR NOT EXISTS (SELECT FROM pg_catalog.pg_auth_members WHERE member=executor
        AND roleid=queue_group AND NOT admin_option AND inherit_option AND NOT set_option)
    OR EXISTS (SELECT FROM pg_catalog.pg_auth_members WHERE member=queue_group)
    OR NOT has_schema_privilege(executor,'arena_ops','USAGE')
    OR NOT has_function_privilege(executor,entrypoint,'EXECUTE') THEN
    RAISE EXCEPTION 'Queue executor role or membership differs from the reviewed bootstrap';
  END IF;

  IF current_database() <> 'postgres' OR pg_is_in_recovery()
    OR has_database_privilege(executor,current_database(),'CREATE')
    OR EXISTS (SELECT FROM pg_catalog.pg_namespace n WHERE has_schema_privilege(executor,n.oid,'CREATE')
      AND n.nspname !~ '^pg_' AND n.nspname <> 'information_schema')
    OR EXISTS (
      SELECT FROM pg_catalog.pg_class c JOIN pg_catalog.pg_namespace n ON n.oid=c.relnamespace
      WHERE n.nspname !~ '^pg_' AND n.nspname <> 'information_schema'
        AND has_schema_privilege(executor,n.oid,'USAGE') AND (
          (c.relkind IN ('r','p','v','m','f') AND (
            has_table_privilege(executor,c.oid,'SELECT,INSERT,UPDATE,DELETE,TRUNCATE,TRIGGER')
            OR has_any_column_privilege(executor,c.oid,'SELECT,INSERT,UPDATE')))
          OR (c.relkind='S' AND has_sequence_privilege(executor,c.oid,'USAGE,UPDATE'))
        )
    ) OR EXISTS (
      SELECT FROM pg_catalog.pg_proc p JOIN pg_catalog.pg_namespace n ON n.oid=p.pronamespace
      WHERE p.prosecdef AND n.nspname !~ '^pg_' AND n.nspname <> 'information_schema'
        AND p.oid <> entrypoint AND has_schema_privilege(executor,n.oid,'USAGE')
        AND has_function_privilege(executor,p.oid,'EXECUTE')
    ) THEN
    RAISE EXCEPTION 'Queue executor has broader access than the approved queue action or this is the wrong database';
  END IF;
END
$check$;
