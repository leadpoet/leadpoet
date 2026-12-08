-- Activate one owner-approved auto-refill window when first-priority supply runs low.
-- The owner still decides every draw: only enabled arena_ops.approved_scopes rows
-- whose purpose starts with 'auto-refill:' and whose exact receipt the owner has
-- registered can be selected. Gateway workers ask for the activation once a minute
-- instead of an operator workstation visit. The function never mints approvals,
-- changes existing ranks or caps, or touches funding, the epoch governor, grading,
-- rewards or weights. Every activation writes arena_ops.priority_audit.
--
-- Fresh prepare-v3 packs register natively on their first claim, and selection
-- hints already route selected packs that are not registered yet. The 848 registry
-- requires registered draws, so fresh windows are registered in a separate
-- owner-only reserve store that also accepts awaiting_native_registration.
BEGIN;
SET LOCAL search_path = pg_catalog;
SET LOCAL lock_timeout = '5s';
SET LOCAL statement_timeout = '30s';

DO $auto_refill_preflight$
BEGIN
  IF to_regclass('arena_ops.approved_scopes') IS NULL
     OR to_regclass('arena_ops.priority_audit') IS NULL
     OR to_regclass('arena_ops.collection_queue_scope_registry') IS NULL
     OR to_regclass('public.collection_selected_slots') IS NULL
     OR to_regclass('public.collection_route_backoff') IS NULL
     OR to_regclass('public.lab_arena_restart_claim_control') IS NULL
     OR to_regprocedure('arena_ops.classify_registered_draws(jsonb)') IS NULL
     OR to_regprocedure('public.collection_hint_slots_v1()') IS NULL
     OR to_regprocedure('public.collection_worker_lanes_v1()') IS NULL
     OR to_regprocedure('public.collection_pool_reward_rate_bps_v1()') IS NULL
     OR to_regprocedure('public.collection_pool_fundable_v1(integer)') IS NULL THEN
    RAISE EXCEPTION 'auto-refill prerequisites are missing';
  END IF;
END
$auto_refill_preflight$;

-- A new public function needs schema CREATE for the duration of this migration only.
CREATE TEMP TABLE auto_refill_schema_acl ON COMMIT DROP AS
 SELECT nspacl,has_schema_privilege('lab_arena_owner','public','CREATE') AS had_create
 FROM pg_namespace WHERE nspname='public';
GRANT CREATE ON SCHEMA public TO lab_arena_owner;

CREATE TABLE IF NOT EXISTS arena_ops.collection_auto_refill_reserves (
  scope_sha256 text PRIMARY KEY REFERENCES arena_ops.approved_scopes(scope_sha256),
  receipt text NOT NULL,
  registered_at timestamptz NOT NULL DEFAULT clock_timestamp(),
  CONSTRAINT collection_auto_refill_reserves_hash CHECK (scope_sha256 ~ '^[0-9a-f]{64}$'),
  CONSTRAINT collection_auto_refill_reserves_size
    CHECK (octet_length(convert_to(receipt,'UTF8')) BETWEEN 1 AND 2097152)
);
ALTER TABLE arena_ops.collection_auto_refill_reserves OWNER TO lab_arena_owner;
REVOKE ALL ON arena_ops.collection_auto_refill_reserves
  FROM PUBLIC,anon,authenticated,service_role,lab_arena_service;

-- Owner-only, once per approved receipt. Every draw must be untouched: either
-- registered with the receipt's exact identity and cap, or in a pack that has never
-- been claimed. Registered receipts are immutable.
CREATE OR REPLACE FUNCTION arena_ops.register_auto_refill_reserve_v1(p_receipt text)
RETURNS jsonb
LANGUAGE plpgsql
VOLATILE
SECURITY INVOKER
SET search_path = pg_catalog
AS $register_reserve$
DECLARE
  scope_hash text;
  approved record;
  doc jsonb;
  row_count bigint;
  distinct_count bigint;
  spend numeric;
  fresh bigint;
BEGIN
  IF p_receipt IS NULL OR octet_length(convert_to(p_receipt,'UTF8')) NOT BETWEEN 1 AND 2097152 THEN
    RAISE EXCEPTION 'auto-refill receipt must be at most 2 MiB of UTF-8 bytes';
  END IF;
  scope_hash := encode(sha256(convert_to(p_receipt,'UTF8')),'hex');
  SELECT slot_count,max_spend_microusd INTO approved
    FROM arena_ops.approved_scopes
   WHERE scope_sha256=scope_hash AND enabled AND purpose LIKE 'auto-refill:%';
  IF NOT FOUND THEN
    RAISE EXCEPTION 'auto-refill receipt is not an approved auto-refill scope';
  END IF;
  BEGIN
    doc := p_receipt::jsonb;
  EXCEPTION WHEN others THEN
    RAISE EXCEPTION 'auto-refill receipt is not valid JSON';
  END;
  IF jsonb_typeof(doc) IS DISTINCT FROM 'object' OR jsonb_typeof(doc->'slots') IS DISTINCT FROM 'array'
     OR doc->>'scope' IS NULL
     OR doc->'slot_fields' IS DISTINCT FROM
        '["batch_id","slot","scenario_id","model","repeat","original_cap_microusd"]'::jsonb
     OR jsonb_array_length(doc->'slots')<>approved.slot_count THEN
    RAISE EXCEPTION 'auto-refill receipt shape differs';
  END IF;
  SELECT count(*),count(DISTINCT (c.batch_id,c.slot)),coalesce(sum(c.cap),0),
         count(*) FILTER (WHERE c.batch_id IS NOT NULL AND c.slot BETWEEN 0 AND 4095 AND c.cap>0
                            AND (c.action='add' OR (c.action='awaiting_native_registration'
                                 AND NOT EXISTS (SELECT FROM public.collection_selected_slots x
                                                  WHERE x.batch_id=c.batch_id AND x.slot=c.slot))))
    INTO row_count,distinct_count,spend,fresh
    FROM arena_ops.classify_registered_draws(doc) AS c;
  IF row_count<>approved.slot_count OR distinct_count<>row_count
     OR spend<>approved.max_spend_microusd OR fresh<>row_count THEN
    RAISE EXCEPTION 'auto-refill receipt does not match an untouched approved draw set';
  END IF;
  INSERT INTO arena_ops.collection_auto_refill_reserves (scope_sha256,receipt)
  VALUES (scope_hash,p_receipt)
  ON CONFLICT (scope_sha256) DO NOTHING;
  RETURN jsonb_build_object('registered',true,'scope_sha256',scope_hash,'slot_count',row_count);
END
$register_reserve$;
ALTER FUNCTION arena_ops.register_auto_refill_reserve_v1(text) OWNER TO lab_arena_owner;
REVOKE ALL ON FUNCTION arena_ops.register_auto_refill_reserve_v1(text)
  FROM PUBLIC,anon,authenticated,service_role,lab_arena_service;

CREATE OR REPLACE FUNCTION public.collection_auto_refill_v1()
RETURNS jsonb
LANGUAGE plpgsql
VOLATILE
SECURITY DEFINER
SET search_path = pg_catalog
AS $auto_refill$
DECLARE
  lanes integer;
  rate integer;
  starts bigint;
  ready bigint;
  enabled boolean;
  funds bigint;
  leased boolean;
  goal bigint;
  reserve record;
  doc jsonb;
  classified jsonb;
  row_count integer;
  distinct_count integer;
  spend bigint;
  fresh integer;
  written integer;
  counts jsonb;
BEGIN
  IF current_setting('transaction_isolation') <> 'read committed' THEN
    RAISE EXCEPTION 'auto-refill requires READ COMMITTED';
  END IF;
  -- Same visit lock as scripts/collection_queue_refill.py.
  IF NOT pg_try_advisory_xact_lock(hashtextextended('collection_refill:finney:71',0)) THEN
    RETURN jsonb_build_object('status','other_visit');
  END IF;

  -- The operator visit's supply estimate: unissued first-priority draws that the
  -- selection hints route, without models in route backoff. A selected pack that is
  -- still awaiting native registration counts, because its first claim registers it;
  -- otherwise each visit would add another window until those claims arrive.
  WITH hints AS MATERIALIZED (
    SELECT * FROM public.collection_hint_slots_v1()
  )
  SELECT public.collection_worker_lanes_v1(),
         public.collection_pool_reward_rate_bps_v1(),
         (SELECT count(*) FROM public.collection_jobs
           WHERE mode='live' AND network='finney' AND netuid=71 AND batch_id LIKE 'pool-%'
             AND created_at>=statement_timestamp()-interval '30 minutes'),
         (SELECT count(*) FROM public.collection_selected_slots s
            LEFT JOIN public.collection_batches b ON b.batch_id=s.batch_id
           WHERE s.work_rank=0
             AND EXISTS (SELECT FROM hints h WHERE h.batch_id=s.batch_id
                                               AND h.model IS NOT DISTINCT FROM b.models->>s.slot::integer)
             AND NOT EXISTS (SELECT FROM public.collection_jobs j
                              WHERE j.batch_id=s.batch_id AND j.slot=s.slot)
             AND NOT EXISTS (SELECT FROM public.collection_route_backoff r
                              WHERE r.model=b.models->>s.slot::integer
                                AND r.unavailable_until>statement_timestamp())),
         EXISTS (SELECT FROM public.lab_arena_restart_claim_control
                  WHERE singleton AND NOT operator_paused AND guard_commitment=''),
         public.collection_pool_fundable_v1(),
         EXISTS (SELECT FROM public.collection_jobs
                  WHERE mode='live' AND network='finney' AND netuid=71 AND batch_id LIKE 'pool-%'
                    AND status='running' AND lease_expires_at>statement_timestamp())
    INTO lanes,rate,starts,ready,enabled,funds,leased;
  -- 144 minutes at the last 30 minutes of starts, with one configured wave as a floor.
  goal := greatest(lanes,(starts*144+29)/30);
  IF NOT coalesce(enabled,false) OR rate IS DISTINCT FROM 13000 OR coalesce(funds,0)=0 THEN
    RETURN jsonb_build_object('status','paused_or_unfunded','ready',ready,'target',goal);
  END IF;
  IF ready>=goal THEN
    -- Hints cannot see worker-local retirement. Report a long idle period, never spend on it.
    RETURN jsonb_build_object('status',CASE WHEN starts=0 AND NOT leased THEN 'stalled' ELSE 'covered' END,
                              'ready',ready,'target',goal);
  END IF;

  FOR reserve IN
    SELECT s.scope_sha256,r.receipt,s.slot_count,s.max_spend_microusd
      FROM arena_ops.approved_scopes s
      JOIN (SELECT q.scope_sha256,q.queue_scope_receipt AS receipt
              FROM arena_ops.collection_queue_scope_registry q
            UNION
            SELECT a.scope_sha256,a.receipt FROM arena_ops.collection_auto_refill_reserves a) r
        ON r.scope_sha256=s.scope_sha256
     WHERE s.enabled AND s.purpose LIKE 'auto-refill:%'
       AND NOT EXISTS (SELECT FROM arena_ops.priority_audit a
                        WHERE a.scope_sha256=s.scope_sha256 AND a.applied)
     ORDER BY s.created_at,s.scope_sha256
  LOOP
    IF encode(sha256(convert_to(reserve.receipt,'UTF8')),'hex')
       IS DISTINCT FROM reserve.scope_sha256 THEN
      RAISE EXCEPTION 'auto-refill reserve identity changed';
    END IF;
    doc := reserve.receipt::jsonb;
    IF jsonb_typeof(doc) IS DISTINCT FROM 'object' OR jsonb_typeof(doc->'slots') IS DISTINCT FROM 'array'
       OR doc->'slot_fields' IS DISTINCT FROM
          '["batch_id","slot","scenario_id","model","repeat","original_cap_microusd"]'::jsonb THEN
      RAISE EXCEPTION 'auto-refill reserve shape differs';
    END IF;
    -- The queue operator's apply lock: no claim can take a slot mid-write.
    PERFORM pg_advisory_xact_lock(hashtextextended('collection_claim:finney:71',0));
    SELECT coalesce(jsonb_agg(to_jsonb(c)),'[]'::jsonb) INTO classified
      FROM arena_ops.classify_registered_draws(doc) AS c;
    SELECT count(*),count(DISTINCT (r.batch_id,r.slot)),coalesce(sum(r.cap),0),
           count(*) FILTER (WHERE r.action='add' OR (r.action='awaiting_native_registration'
                              AND NOT EXISTS (SELECT FROM public.collection_selected_slots x
                                               WHERE x.batch_id=r.batch_id AND x.slot=r.slot)))
      INTO row_count,distinct_count,spend,fresh
      FROM jsonb_to_recordset(classified) AS r(batch_id text,slot bigint,cap bigint,action text);
    IF row_count<>reserve.slot_count OR distinct_count<>reserve.slot_count
       OR spend<>reserve.max_spend_microusd THEN
      RAISE EXCEPTION 'auto-refill reserve totals differ';
    END IF;
    -- Only an untouched window. Issued, selected, transferred, held or mismatched
    -- draws leave the reserve for the operator; a held route is retried next visit.
    -- Classification reports every draw of an unclaimed pack as awaiting native
    -- registration, so an already selected one is excluded here. Its first claim
    -- registers the pack's frozen manifest under the batch ID the receipt names.
    CONTINUE WHEN fresh<>row_count;
    SELECT jsonb_object_agg(x.action,x.n) INTO counts
      FROM (SELECT r.action,count(*)::integer n
              FROM jsonb_to_recordset(classified) AS r(batch_id text,slot bigint,cap bigint,action text)
             GROUP BY r.action) x;
    INSERT INTO public.collection_selected_slots (batch_id,slot,work_rank,draw_cap)
    SELECT r.batch_id,r.slot,0,r.cap
      FROM jsonb_to_recordset(classified) AS r(batch_id text,slot bigint,cap bigint,action text)
    ON CONFLICT (batch_id,slot) DO NOTHING;
    GET DIAGNOSTICS written = ROW_COUNT;
    IF written<>row_count THEN
      RAISE EXCEPTION 'queue selection changed during auto-refill';
    END IF;
    INSERT INTO arena_ops.priority_audit (scope_sha256,applied,slot_count,changed_count,action_counts)
    VALUES (reserve.scope_sha256,true,row_count,written,counts);
    RETURN jsonb_build_object('status','refilled','scope_sha256',reserve.scope_sha256,
                              'added',written,'ready',ready,'target',goal);
  END LOOP;
  RETURN jsonb_build_object('status','reserve_needed','ready',ready,'target',goal);
END
$auto_refill$;

ALTER FUNCTION public.collection_auto_refill_v1() OWNER TO lab_arena_owner;
REVOKE ALL ON FUNCTION public.collection_auto_refill_v1() FROM PUBLIC,anon,authenticated,service_role;
GRANT EXECUTE ON FUNCTION public.collection_auto_refill_v1() TO lab_arena_service;
DO $auto_refill_acl$
BEGIN
  IF to_regrole('arena_queue_priority') IS NOT NULL THEN
    EXECUTE 'REVOKE ALL ON arena_ops.collection_auto_refill_reserves FROM arena_queue_priority';
    EXECUTE 'REVOKE ALL ON FUNCTION arena_ops.register_auto_refill_reserve_v1(text) FROM arena_queue_priority';
  END IF;
END
$auto_refill_acl$;
DO $auto_refill_restore_acl$
BEGIN
  IF NOT (SELECT had_create FROM pg_temp.auto_refill_schema_acl) THEN
    REVOKE CREATE ON SCHEMA public FROM lab_arena_owner;
  END IF;
  IF (SELECT nspacl FROM pg_namespace WHERE nspname='public')
     IS DISTINCT FROM (SELECT nspacl FROM pg_temp.auto_refill_schema_acl) THEN
    RAISE EXCEPTION 'unexpected schema privileges';
  END IF;
END
$auto_refill_restore_acl$;
NOTIFY pgrst,'reload schema';
COMMIT;
