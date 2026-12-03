-- Register exact, owner-approved queue receipts once in the private subnet DB.
-- The site reads their aggregate status through collection_queue_status_v1();
-- it never receives the receipt or calls the registration function.
BEGIN;
SET LOCAL search_path = pg_catalog;
SET LOCAL lock_timeout = '5s';
SET LOCAL statement_timeout = '30s';

DO $queue_scope_registry_preflight$
BEGIN
  IF to_regnamespace('arena_ops') IS NULL
     OR to_regclass('arena_ops.approved_scopes') IS NULL
     OR to_regprocedure('arena_ops.classify_registered_draws(jsonb)') IS NULL
     OR to_regprocedure('public.collection_queue_scope_status_v1(text)') IS NULL
  THEN
    RAISE EXCEPTION 'queue scope registry prerequisites are missing';
  END IF;
END
$queue_scope_registry_preflight$;

-- Keep the strict 844 approved_scopes contract unchanged.  The raw receipt
-- belongs in a separate owner-only registry, not in the approval record.
CREATE TABLE IF NOT EXISTS arena_ops.collection_queue_scope_registry (
  scope_sha256 text PRIMARY KEY
    REFERENCES arena_ops.approved_scopes(scope_sha256),
  queue_scope_receipt text NOT NULL,
  scope_members jsonb NOT NULL,
  registered_at timestamptz NOT NULL DEFAULT clock_timestamp(),
  CONSTRAINT collection_queue_scope_registry_hash
    CHECK (scope_sha256 ~ '^[0-9a-f]{64}$'),
  CONSTRAINT collection_queue_scope_registry_receipt_size
    CHECK (octet_length(convert_to(queue_scope_receipt,'UTF8')) BETWEEN 1 AND 2097152),
  CONSTRAINT collection_queue_scope_registry_members_array
    CHECK (jsonb_typeof(scope_members)='array')
);
-- Keep re-runs compatible with an interrupted/pre-release registry creation.
ALTER TABLE arena_ops.collection_queue_scope_registry
  ADD COLUMN IF NOT EXISTS scope_members jsonb;
DO $queue_scope_registry_members_constraint$
BEGIN
  IF NOT EXISTS (
    SELECT FROM pg_catalog.pg_constraint
     WHERE conrelid='arena_ops.collection_queue_scope_registry'::regclass
       AND conname='collection_queue_scope_registry_members_array'
  ) THEN
    ALTER TABLE arena_ops.collection_queue_scope_registry
      ADD CONSTRAINT collection_queue_scope_registry_members_array
      CHECK (scope_members IS NULL OR jsonb_typeof(scope_members)='array');
  END IF;
END
$queue_scope_registry_members_constraint$;
ALTER TABLE arena_ops.collection_queue_scope_registry OWNER TO lab_arena_owner;
REVOKE ALL ON arena_ops.collection_queue_scope_registry
  FROM PUBLIC,anon,authenticated,service_role,lab_arena_service;
DO $queue_scope_registry_acl$
BEGIN
  IF to_regrole('arena_queue_priority') IS NOT NULL THEN
    EXECUTE 'REVOKE ALL ON arena_ops.collection_queue_scope_registry FROM arena_queue_priority';
  END IF;
END
$queue_scope_registry_acl$;

CREATE OR REPLACE FUNCTION arena_ops.register_collection_queue_scope_v1(p_receipt text)
RETURNS jsonb
LANGUAGE plpgsql
SECURITY DEFINER
SET search_path = pg_catalog, public, arena_ops
AS $register_queue_scope$
DECLARE
  receipt_doc jsonb;
  scope_hash text;
  expected_slots integer;
  actual_slots bigint;
  invalid_slots bigint;
  distinct_slots bigint;
  malformed_slots bigint;
  scope_members jsonb;
BEGIN
  IF p_receipt IS NULL
     OR octet_length(convert_to(p_receipt,'UTF8'))<1
     OR octet_length(convert_to(p_receipt,'UTF8'))>2097152 THEN
    RAISE EXCEPTION 'queue scope receipt must be at most 2 MiB of UTF-8 bytes';
  END IF;
  scope_hash := encode(sha256(convert_to(p_receipt,'UTF8')),'hex');
  SELECT slot_count INTO expected_slots
    FROM arena_ops.approved_scopes
   WHERE scope_sha256=scope_hash AND enabled;
  IF NOT FOUND THEN
    RAISE EXCEPTION 'queue scope receipt is not approved';
  END IF;
  BEGIN
    receipt_doc := p_receipt::jsonb;
  EXCEPTION WHEN others THEN
    RAISE EXCEPTION 'queue scope receipt is not valid JSON';
  END;
  IF jsonb_typeof(receipt_doc) IS DISTINCT FROM 'object' THEN
    RAISE EXCEPTION 'queue scope receipt shape differs';
  END IF;
  IF jsonb_typeof(receipt_doc->'slots') IS DISTINCT FROM 'array' THEN
    RAISE EXCEPTION 'queue scope receipt shape differs';
  END IF;
  IF jsonb_array_length(receipt_doc->'slots') IS DISTINCT FROM expected_slots
     OR receipt_doc->>'scope' IS NULL
     OR receipt_doc->'slot_fields' IS DISTINCT FROM
        '["batch_id","slot","scenario_id","model","repeat","original_cap_microusd"]'::jsonb THEN
    RAISE EXCEPTION 'queue scope receipt shape differs';
  END IF;
  SELECT count(*)::bigint
    INTO malformed_slots
    FROM jsonb_array_elements(receipt_doc->'slots') AS slot_doc(item)
   WHERE jsonb_typeof(item) IS DISTINCT FROM 'array'
      OR CASE WHEN jsonb_typeof(item)='array' THEN jsonb_array_length(item) ELSE NULL END IS DISTINCT FROM 6
      OR NOT COALESCE(jsonb_typeof(item->0)='string' AND length(item->>0)>0,false)
      OR NOT COALESCE(jsonb_typeof(item->1)='number' AND item->>1 ~ '^[0-9]+$'
                     AND (item->>1)::numeric BETWEEN 0 AND 4095,false)
      OR NOT COALESCE(jsonb_typeof(item->2)='string' AND length(item->>2)>0,false)
      OR NOT COALESCE(jsonb_typeof(item->3)='string' AND length(item->>3)>0,false)
      OR NOT COALESCE(jsonb_typeof(item->4)='number' AND item->>4 ~ '^[0-9]+$'
                     AND (item->>4)::numeric >= 0,false)
      OR NOT COALESCE(jsonb_typeof(item->5)='number' AND item->>5 ~ '^[0-9]+$'
                     AND (item->5)::numeric > 0,false);
  IF malformed_slots<>0 THEN
    RAISE EXCEPTION 'queue scope receipt contains malformed slot tuple';
  END IF;
  WITH classified AS MATERIALIZED (
    SELECT batch_id,slot,action
      FROM arena_ops.classify_registered_draws(receipt_doc)
  )
  SELECT count(*)::bigint,
         count(*) FILTER (WHERE action IN ('identity_mismatch','awaiting_native_registration'))::bigint,
         count(DISTINCT (batch_id,slot))::bigint,
         coalesce(jsonb_agg(jsonb_build_array(batch_id,slot)
                            ORDER BY batch_id,slot),'[]'::jsonb)
    INTO actual_slots,invalid_slots,distinct_slots,scope_members
    FROM classified;
  IF actual_slots IS DISTINCT FROM expected_slots
     OR distinct_slots IS DISTINCT FROM actual_slots
     OR invalid_slots<>0 THEN
    RAISE EXCEPTION 'queue scope receipt does not match its approved registered draw set';
  END IF;
  INSERT INTO arena_ops.collection_queue_scope_registry
    (scope_sha256,queue_scope_receipt,scope_members)
  VALUES (scope_hash,p_receipt,scope_members)
  ON CONFLICT (scope_sha256) DO UPDATE
    SET queue_scope_receipt=EXCLUDED.queue_scope_receipt,
        scope_members=EXCLUDED.scope_members,
        registered_at=clock_timestamp();
  RETURN jsonb_build_object('registered',true,'scope_sha256',scope_hash);
END
$register_queue_scope$;
ALTER FUNCTION arena_ops.register_collection_queue_scope_v1(text) OWNER TO lab_arena_owner;
REVOKE ALL ON FUNCTION arena_ops.register_collection_queue_scope_v1(text)
  FROM PUBLIC,anon,authenticated,service_role,lab_arena_service;
DO $queue_scope_registry_revoke$
BEGIN
  IF to_regrole('arena_queue_priority') IS NOT NULL THEN
    EXECUTE 'REVOKE ALL ON FUNCTION arena_ops.register_collection_queue_scope_v1(text) FROM arena_queue_priority';
  END IF;
END
$queue_scope_registry_revoke$;

DO $queue_scope_registry_contract$
BEGIN
  IF (SELECT relowner FROM pg_catalog.pg_class
       WHERE oid='arena_ops.collection_queue_scope_registry'::regclass)
       IS DISTINCT FROM 'lab_arena_owner'::regrole
     OR EXISTS (SELECT FROM pg_catalog.pg_class c,pg_catalog.aclexplode(c.relacl) a
                WHERE c.oid='arena_ops.collection_queue_scope_registry'::regclass
                  AND a.grantee<>'lab_arena_owner'::regrole)
     OR EXISTS (SELECT FROM pg_catalog.pg_attribute a,pg_catalog.aclexplode(a.attacl) x
                WHERE a.attrelid='arena_ops.collection_queue_scope_registry'::regclass
                  AND x.grantee<>'lab_arena_owner'::regrole)
  THEN
    RAISE EXCEPTION 'queue scope registry ACL differs';
  END IF;
END
$queue_scope_registry_contract$;

NOTIFY pgrst, 'reload schema';
COMMIT;
