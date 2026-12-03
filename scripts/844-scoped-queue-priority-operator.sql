-- Narrow queue-priority capability for the existing, separately bootstrapped
-- `arena_queue_priority` NOLOGIN group. This migration creates no login,
-- grants no owner membership, and grants no table access.
BEGIN;
SET LOCAL search_path = pg_catalog;
SET LOCAL lock_timeout = '5s';
SET LOCAL statement_timeout = '60s';

DO $preflight$
DECLARE
  r record;
BEGIN
  IF NOT EXISTS (SELECT FROM pg_roles WHERE rolname='lab_arena_owner') THEN
    RAISE EXCEPTION 'lab_arena_owner must be bootstrapped by the database owner';
  END IF;
  SELECT oid,rolcanlogin,rolsuper,rolcreaterole,rolcreatedb,rolbypassrls,
         rolreplication,rolinherit,rolconnlimit,rolconfig
    INTO STRICT r
    FROM pg_roles
   WHERE rolname='arena_queue_priority';
  IF r.rolcanlogin OR r.rolsuper OR r.rolcreaterole OR r.rolcreatedb
     OR r.rolbypassrls OR r.rolreplication OR NOT r.rolinherit
     OR r.rolconnlimit<>-1 OR r.rolconfig IS NOT NULL
     OR EXISTS (SELECT FROM pg_auth_members m WHERE m.member=r.oid)
     OR EXISTS (SELECT FROM pg_namespace n WHERE n.nspowner=r.oid)
     OR EXISTS (SELECT FROM pg_class c WHERE c.relowner=r.oid)
     OR EXISTS (SELECT FROM pg_database d WHERE d.datdba=r.oid) THEN
    RAISE EXCEPTION 'arena_queue_priority must be a NOLOGIN, non-owner group role without upstream membership';
  END IF;
  IF to_regclass('public.collection_selected_slots') IS NULL
     OR to_regclass('public.collection_batches') IS NULL
     OR to_regclass('public.collection_jobs') IS NULL
     OR to_regclass('public.collection_standing_route_slots') IS NULL
     OR to_regclass('public.collection_route_backoff') IS NULL THEN
    RAISE EXCEPTION 'collection priority schema is incomplete';
  END IF;
  IF to_regprocedure('public.collection_unavailable_flash_v1()') IS NULL THEN
    RAISE EXCEPTION 'collection flash route guard is missing';
  END IF;
  IF to_regprocedure('public.lab_arena_append_only_v1()') IS NULL THEN
    RAISE EXCEPTION 'append-only audit trigger is missing';
  END IF;
  IF to_regnamespace('arena_ops') IS NULL THEN
    RAISE EXCEPTION 'arena_ops schema must be bootstrapped by the database owner';
  END IF;
END
$preflight$;

DO $schema$
BEGIN
  IF (SELECT nspowner FROM pg_namespace WHERE nspname='arena_ops')
     IS DISTINCT FROM 'lab_arena_owner'::regrole THEN
    RAISE EXCEPTION 'arena_ops schema owner differs';
  END IF;
END
$schema$;

REVOKE CREATE ON SCHEMA arena_ops FROM PUBLIC,arena_queue_priority;
REVOKE ALL ON ALL TABLES IN SCHEMA arena_ops FROM PUBLIC,arena_queue_priority;
REVOKE ALL ON ALL SEQUENCES IN SCHEMA arena_ops FROM PUBLIC,arena_queue_priority;
GRANT USAGE ON SCHEMA arena_ops TO arena_queue_priority;

CREATE TABLE IF NOT EXISTS arena_ops.approved_scopes (
  scope_sha256 text PRIMARY KEY CHECK(scope_sha256 ~ '^[0-9a-f]{64}$'),
  purpose text NOT NULL CHECK(length(purpose) BETWEEN 1 AND 200),
  slot_count integer NOT NULL CHECK(slot_count BETWEEN 1 AND 4096),
  max_spend_microusd bigint NOT NULL CHECK(max_spend_microusd>0),
  enabled boolean NOT NULL DEFAULT true,
  created_at timestamptz NOT NULL DEFAULT clock_timestamp()
);
ALTER TABLE arena_ops.approved_scopes OWNER TO lab_arena_owner;
REVOKE ALL ON arena_ops.approved_scopes FROM PUBLIC,arena_queue_priority;

DO $approved_contract$
BEGIN
  IF (SELECT relowner FROM pg_class WHERE oid='arena_ops.approved_scopes'::regclass)
       IS DISTINCT FROM 'lab_arena_owner'::regrole
     OR EXISTS (
       SELECT FROM (VALUES
         ('scope_sha256','text'),('purpose','text'),('slot_count','integer'),
         ('max_spend_microusd','bigint'),('enabled','boolean'),
         ('created_at','timestamp with time zone')) AS expected(name,typ)
       WHERE NOT EXISTS (
         SELECT FROM pg_attribute a
         WHERE a.attrelid='arena_ops.approved_scopes'::regclass
           AND a.attname=expected.name AND NOT a.attisdropped
           AND format_type(a.atttypid,a.atttypmod)=expected.typ
       )) THEN
    RAISE EXCEPTION 'arena_ops.approved_scopes contract differs';
  END IF;
END
$approved_contract$;

INSERT INTO arena_ops.approved_scopes
  (scope_sha256,purpose,slot_count,max_spend_microusd)
VALUES
  ('ff28f79c97df07ed2d8408df5a25bd891afd9144f3ba534f0d94e4ed16a0dde6',
   'P7-P10 smoke window ordinals 400-403',1792,116480000)
ON CONFLICT (scope_sha256) DO NOTHING;
DO $scope$
BEGIN
  IF NOT EXISTS (
    SELECT FROM arena_ops.approved_scopes
    WHERE scope_sha256='ff28f79c97df07ed2d8408df5a25bd891afd9144f3ba534f0d94e4ed16a0dde6'
      AND purpose='P7-P10 smoke window ordinals 400-403'
      AND slot_count=1792 AND max_spend_microusd=116480000 AND enabled
  ) THEN
    RAISE EXCEPTION 'approved P7-P10 scope differs';
  END IF;
END
$scope$;

CREATE TABLE IF NOT EXISTS arena_ops.priority_audit (
  audit_id bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
  created_at timestamptz NOT NULL DEFAULT clock_timestamp(),
  session_user_name name NOT NULL DEFAULT session_user,
  scope_sha256 text NOT NULL REFERENCES arena_ops.approved_scopes(scope_sha256),
  applied boolean NOT NULL,
  slot_count integer NOT NULL,
  changed_count integer NOT NULL,
  action_counts jsonb NOT NULL CHECK(jsonb_typeof(action_counts)='object'),
  client_address inet DEFAULT inet_client_addr()
);
ALTER TABLE arena_ops.priority_audit OWNER TO lab_arena_owner;
REVOKE ALL ON arena_ops.priority_audit FROM PUBLIC,arena_queue_priority;

DO $audit_contract$
BEGIN
  IF (SELECT relowner FROM pg_class WHERE oid='arena_ops.priority_audit'::regclass)
       IS DISTINCT FROM 'lab_arena_owner'::regrole
     OR EXISTS (
       SELECT FROM (VALUES
         ('audit_id','bigint'),('created_at','timestamp with time zone'),
         ('session_user_name','name'),('scope_sha256','text'),('applied','boolean'),
         ('slot_count','integer'),('changed_count','integer'),('action_counts','jsonb'),
         ('client_address','inet')) AS expected(name,typ)
       WHERE NOT EXISTS (
         SELECT FROM pg_attribute a
         WHERE a.attrelid='arena_ops.priority_audit'::regclass
           AND a.attname=expected.name AND NOT a.attisdropped
           AND format_type(a.atttypid,a.atttypmod)=expected.typ
       )) THEN
    RAISE EXCEPTION 'arena_ops.priority_audit contract differs';
  END IF;
END
$audit_contract$;

DROP TRIGGER IF EXISTS priority_audit_append_only ON arena_ops.priority_audit;
CREATE TRIGGER priority_audit_append_only
  BEFORE UPDATE OR DELETE ON arena_ops.priority_audit
  FOR EACH ROW EXECUTE FUNCTION public.lab_arena_append_only_v1();
DROP TRIGGER IF EXISTS priority_audit_no_truncate ON arena_ops.priority_audit;
CREATE TRIGGER priority_audit_no_truncate
  BEFORE TRUNCATE ON arena_ops.priority_audit
  FOR EACH STATEMENT EXECUTE FUNCTION public.lab_arena_append_only_v1();

CREATE OR REPLACE FUNCTION arena_ops.classify_registered_draws(p_doc jsonb)
RETURNS TABLE(batch_id text,slot bigint,cap bigint,action text)
LANGUAGE sql
STABLE
SECURITY DEFINER
SET search_path = pg_catalog
AS $classify$
  WITH scope AS (
    SELECT
      CASE WHEN jsonb_typeof(item->0)='string' THEN item->>0 END AS batch,
      CASE WHEN jsonb_typeof(item->1)='number' AND item->>1 ~ '^[0-9]+$'
           THEN (item->>1)::bigint END AS slot,
      CASE WHEN jsonb_typeof(item->2)='string' THEN item->>2 END AS scenario,
      CASE WHEN jsonb_typeof(item->3)='string' THEN item->>3 END AS model,
      CASE WHEN jsonb_typeof(item->4)='number' AND item->>4 ~ '^[0-9]+$'
           THEN (item->>4)::bigint END AS repeat,
      CASE WHEN jsonb_typeof(item->5)='number' AND item->>5 ~ '^[0-9]+$'
           THEN (item->>5)::bigint END AS cap
    FROM jsonb_array_elements(p_doc->'slots') AS e(item)
    WHERE jsonb_typeof(item)='array' AND jsonb_array_length(item)=6
  ), held_models AS (
    SELECT DISTINCT model
    FROM public.collection_route_backoff
    WHERE unavailable_until > statement_timestamp()
  )
  SELECT x.batch,x.slot,x.cap,
    CASE
      WHEN x.batch IS NULL OR x.batch='' OR x.slot IS NULL OR x.slot<0 OR x.slot>4095
        OR x.scenario IS NULL OR x.scenario='' OR x.model IS NULL OR x.model=''
        OR x.repeat IS NULL OR x.cap IS NULL OR x.cap<=0
        THEN 'identity_mismatch'
      WHEN b.batch_id IS NULL THEN 'awaiting_native_registration'
      WHEN b.mode <> 'live'
        OR b.scenario_ids->>(x.slot::integer) IS DISTINCT FROM x.scenario
        OR b.models->>(x.slot::integer) IS DISTINCT FROM x.model
        OR b.budgets->>x.model IS DISTINCT FROM x.cap::text
        OR (s.batch_id IS NOT NULL AND s.draw_cap IS NOT NULL
            AND s.draw_cap IS DISTINCT FROM x.cap)
        OR (s.batch_id IS NOT NULL AND s.work_rank>0 AND s.draw_cap IS NULL)
        THEN 'identity_mismatch'
      WHEN EXISTS (
        SELECT FROM public.collection_jobs j
        WHERE j.batch_id=x.batch AND j.slot=x.slot
      ) THEN 'issued'
      WHEN EXISTS (
        SELECT FROM public.collection_standing_route_slots t
        WHERE (t.source_batch=x.batch AND t.slot=x.slot)
           OR t.successor_batch=x.batch
      ) THEN 'route_transfer'
      WHEN h.model IS NOT NULL
        OR x.model=public.collection_unavailable_flash_v1()
        THEN 'provider_hold'
      WHEN s.batch_id IS NULL THEN 'add'
      WHEN s.work_rank>0 THEN 'promote'
      ELSE 'already_first'
    END
  FROM scope x
  LEFT JOIN public.collection_batches b ON b.batch_id=x.batch
  LEFT JOIN public.collection_selected_slots s
    ON s.batch_id=x.batch AND s.slot=x.slot
  LEFT JOIN held_models h ON h.model=x.model
$classify$;
ALTER FUNCTION arena_ops.classify_registered_draws(jsonb) OWNER TO lab_arena_owner;
REVOKE ALL ON FUNCTION arena_ops.classify_registered_draws(jsonb) FROM PUBLIC,arena_queue_priority;

CREATE OR REPLACE FUNCTION arena_ops.prioritize_registered_draws(
  p_receipt text,
  p_apply boolean DEFAULT false
)
RETURNS jsonb
LANGUAGE plpgsql
SECURITY DEFINER
SET search_path = pg_catalog
AS $prioritize$
DECLARE
  doc jsonb;
  scope_hash text;
  expected_slots integer;
  expected_spend bigint;
  row_count integer;
  identity_count integer;
  distinct_count integer;
  actual_spend bigint;
  candidate_count integer;
  action_counts jsonb;
  classified jsonb;
  changed_count integer := 0;
  has_selection boolean;
BEGIN
  IF p_apply IS NULL THEN
    RAISE EXCEPTION 'queue priority apply flag is required';
  END IF;
  IF p_receipt IS NULL
     OR octet_length(convert_to(p_receipt,'UTF8'))<1
     OR octet_length(convert_to(p_receipt,'UTF8'))>2097152 THEN
    RAISE EXCEPTION 'queue priority receipt must be at most 2 MiB of UTF-8 bytes';
  END IF;
  scope_hash := pg_catalog.encode(pg_catalog.sha256(pg_catalog.convert_to(p_receipt,'UTF8')),'hex');
  SELECT slot_count,max_spend_microusd
    INTO expected_slots,expected_spend
    FROM arena_ops.approved_scopes
   WHERE scope_sha256=scope_hash AND enabled;
  IF NOT FOUND THEN
    RAISE EXCEPTION 'queue priority receipt is not approved';
  END IF;
  doc := p_receipt::jsonb;
  IF jsonb_typeof(doc)<>'object' OR jsonb_typeof(doc->'slots')<>'array'
     OR jsonb_array_length(doc->'slots')<>expected_slots
     OR doc->>'scope' IS NULL
     OR doc->'slot_fields' IS DISTINCT FROM
        '["batch_id","slot","scenario_id","model","repeat","original_cap_microusd"]'::jsonb THEN
    RAISE EXCEPTION 'queue priority receipt shape differs';
  END IF;

  IF p_apply THEN
    IF current_setting('transaction_isolation') <> 'read committed' THEN
      RAISE EXCEPTION 'queue priority apply requires READ COMMITTED';
    END IF;
    SELECT s.slot_count,s.max_spend_microusd
      INTO expected_slots,expected_spend
      FROM arena_ops.approved_scopes AS s
     WHERE s.scope_sha256=scope_hash AND s.enabled
     FOR SHARE;
    IF NOT FOUND THEN
      RAISE EXCEPTION 'queue priority receipt is no longer approved';
    END IF;
    PERFORM pg_catalog.pg_advisory_xact_lock(
      pg_catalog.hashtextextended('collection_claim:finney:71',0)
    );
  END IF;

  SELECT EXISTS(SELECT FROM public.collection_selected_slots) INTO has_selection;
  IF NOT has_selection THEN
    RAISE EXCEPTION 'queue priority requires an existing restricted selection';
  END IF;

  -- Materialize the classification once so preview is read-only and apply
  -- compares its write count with the pre-write candidate count.
  SELECT coalesce(jsonb_agg(to_jsonb(c) ORDER BY c.batch_id,c.slot),'[]'::jsonb)
    INTO classified
    FROM arena_ops.classify_registered_draws(doc) AS c;
  SELECT count(*)::integer,
         count(*) FILTER (WHERE r.action='identity_mismatch')::integer,
         count(DISTINCT (r.batch_id,r.slot))::integer,
         coalesce(sum(r.cap),0)::bigint,
         count(*) FILTER (WHERE r.action IN ('add','promote'))::integer
    INTO row_count,identity_count,distinct_count,actual_spend,candidate_count
    FROM jsonb_to_recordset(classified) AS r(
      batch_id text,slot bigint,cap bigint,action text
    );
  IF row_count<>expected_slots OR identity_count>0 OR distinct_count<>expected_slots
     OR actual_spend<>expected_spend THEN
    RAISE EXCEPTION 'queue priority receipt totals or registered identity differs';
  END IF;
  SELECT coalesce(jsonb_object_agg(action,n ORDER BY action),'{}'::jsonb)
    INTO action_counts
    FROM (
      SELECT r.action,count(*)::integer n
      FROM jsonb_to_recordset(classified) AS r(
        batch_id text,slot bigint,cap bigint,action text
      )
      GROUP BY r.action
    ) counts;

  IF p_apply AND candidate_count>0 THEN
    WITH candidates AS (
      SELECT r.batch_id,r.slot,r.cap
      FROM jsonb_to_recordset(classified) AS r(
        batch_id text,slot bigint,cap bigint,action text
      )
      WHERE r.action IN ('add','promote')
    ), written AS (
      INSERT INTO public.collection_selected_slots AS s
        (batch_id,slot,work_rank,draw_cap)
      SELECT batch_id,slot,0,cap FROM candidates
      ON CONFLICT (batch_id,slot) DO UPDATE
        SET work_rank=0
        WHERE s.work_rank>0 AND s.draw_cap=EXCLUDED.draw_cap
      RETURNING 1
    )
    SELECT count(*)::integer INTO changed_count FROM written;
    IF changed_count<>candidate_count THEN
      RAISE EXCEPTION 'queue selection changed during priority update';
    END IF;
    INSERT INTO arena_ops.priority_audit
      (scope_sha256,applied,slot_count,changed_count,action_counts)
    VALUES(scope_hash,true,row_count,changed_count,action_counts);
  END IF;

  RETURN jsonb_build_object(
    'scope_sha256',scope_hash,'applied',p_apply,'slot_count',row_count,
    'changed_count',changed_count,'action_counts',action_counts
  );
END
$prioritize$;
ALTER FUNCTION arena_ops.prioritize_registered_draws(text,boolean) OWNER TO lab_arena_owner;
REVOKE ALL ON FUNCTION arena_ops.prioritize_registered_draws(text,boolean) FROM PUBLIC;
DO $function_acl$
DECLARE
  r name;
BEGIN
  FOR r IN
    SELECT rolname
    FROM pg_roles
    WHERE rolname IN ('anon','authenticated','service_role','lab_arena_service')
  LOOP
    EXECUTE format(
      'REVOKE ALL ON FUNCTION arena_ops.prioritize_registered_draws(text,boolean) FROM %I',
      r
    );
  END LOOP;
END
$function_acl$;
GRANT EXECUTE ON FUNCTION arena_ops.prioritize_registered_draws(text,boolean)
  TO arena_queue_priority;

DO $privileges$
DECLARE
  r record;
BEGIN
  IF has_schema_privilege('arena_queue_priority','arena_ops','CREATE') THEN
    RAISE EXCEPTION 'arena_queue_priority unexpectedly has CREATE on arena_ops';
  END IF;
  FOR r IN
    SELECT c.oid
    FROM pg_class c JOIN pg_namespace n ON n.oid=c.relnamespace
    WHERE n.nspname='arena_ops' AND c.relkind IN ('r','p','v','m','S','f')
  LOOP
    IF has_table_privilege('arena_queue_priority',r.oid,
       'SELECT,INSERT,UPDATE,DELETE,TRUNCATE,REFERENCES,TRIGGER') THEN
      RAISE EXCEPTION 'arena_queue_priority unexpectedly has table privilege on %',r.oid::regclass;
    END IF;
  END LOOP;
END
$privileges$;
COMMIT;
