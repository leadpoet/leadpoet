-- Corrections first, and an early warning before the approved queue windows run out.
--
-- 1. The queue rule "Distinct Inkling corrections before repeated comparisons"
--    (docs/locked-collection.md) puts a correction of a distinct Inkling mistake ahead
--    of more teacher demonstrations. collection_auto_refill_v1 (875) took approved
--    windows oldest first, so a correction window approved after the 48 C1 base windows
--    (876) would wait about two days. It now takes enabled windows whose purpose starts
--    with 'auto-refill: correction' first, then oldest first. Nothing else changes.
-- 2. collection_auto_refill_runway_v1 gives the gateway watcher the registered, unapplied
--    windows and their draws, the unissued first-priority draws and the last 30 minutes
--    of pool starts. The watcher warns while those cover less than 24 hours of starts,
--    so the next windows can be prepared and approved before supply drains.
-- 3. Approve one correction window: one teacher continuation for each of the 388
--    current-revision Inkling mistakes that were never attempted and have no released
--    repair. The draws come from the existing C4 offers on the gateway, chosen with
--    scripts/collection_frontier_priority.catalogue and its rescue rule: an eligible
--    teacher on its standing route, the original cap within the recommended cap, and the
--    least-used model first (Qwen 3.8 295, DeepSeek V4 Pro 32, Mistral Large 4 31,
--    Kimi K3.1 Pro 30; 23.89 USD of original caps). The private receipt stays in the
--    gateway's research-receipts directory; the owner registers it with
--    arena_ops.register_auto_refill_reserve_v1 after this migration.
-- Caps, funding, the epoch governor, 1.30x rewards, grading and payment are unchanged.
BEGIN;
SET LOCAL search_path = pg_catalog;
SET LOCAL lock_timeout = '5s';
SET LOCAL statement_timeout = '30s';

DO $corrections_first_preflight$
BEGIN
  IF to_regclass('arena_ops.approved_scopes') IS NULL
     OR to_regclass('arena_ops.priority_audit') IS NULL
     OR to_regclass('arena_ops.collection_queue_scope_registry') IS NULL
     OR to_regclass('arena_ops.collection_auto_refill_reserves') IS NULL
     OR to_regclass('public.collection_selected_slots') IS NULL
     OR to_regprocedure('public.collection_auto_refill_v1()') IS NULL
     OR to_regprocedure('arena_ops.register_auto_refill_reserve_v1(text)') IS NULL
     OR to_regprocedure('arena_ops.classify_registered_draws(jsonb)') IS NULL
     OR to_regprocedure('public.collection_hint_slots_v1()') IS NULL THEN
    RAISE EXCEPTION 'auto-refill prerequisites are missing';
  END IF;
END
$corrections_first_preflight$;

-- A new public function needs schema CREATE for the duration of this migration only.
CREATE TEMP TABLE corrections_first_schema_acl ON COMMIT DROP AS
 SELECT nspacl,has_schema_privilege('lab_arena_owner','public','CREATE') AS had_create
 FROM pg_namespace WHERE nspname='public';
GRANT CREATE ON SCHEMA public TO lab_arena_owner;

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
     -- Distinct corrections before repeated comparisons, then oldest first.
     ORDER BY s.purpose LIKE 'auto-refill: correction%' DESC,s.created_at,s.scope_sha256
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

-- Read-only, for the gateway watcher. Windows are counted as registered and unapplied;
-- one that a later selection made partly stale still counts until the refill skips it.
CREATE OR REPLACE FUNCTION public.collection_auto_refill_runway_v1()
RETURNS jsonb
LANGUAGE sql
STABLE
SECURITY DEFINER
SET search_path = pg_catalog
AS $runway$
  WITH reserves AS (
    SELECT s.scope_sha256,s.slot_count
      FROM arena_ops.approved_scopes s
     WHERE s.enabled AND s.purpose LIKE 'auto-refill:%'
       AND (EXISTS (SELECT FROM arena_ops.collection_auto_refill_reserves a
                     WHERE a.scope_sha256=s.scope_sha256)
            OR EXISTS (SELECT FROM arena_ops.collection_queue_scope_registry q
                        WHERE q.scope_sha256=s.scope_sha256))
       AND NOT EXISTS (SELECT FROM arena_ops.priority_audit a
                        WHERE a.scope_sha256=s.scope_sha256 AND a.applied)
  )
  SELECT jsonb_build_object(
    'windows',(SELECT count(*) FROM reserves),
    'draws',(SELECT coalesce(sum(slot_count),0) FROM reserves),
    'ready',(SELECT count(*) FROM public.collection_selected_slots s
              WHERE s.work_rank=0
                AND NOT EXISTS (SELECT FROM public.collection_jobs j
                                 WHERE j.batch_id=s.batch_id AND j.slot=s.slot)),
    'starts_30m',(SELECT count(*) FROM public.collection_jobs
                   WHERE mode='live' AND network='finney' AND netuid=71 AND batch_id LIKE 'pool-%'
                     AND created_at>=statement_timestamp()-interval '30 minutes'))
$runway$;
ALTER FUNCTION public.collection_auto_refill_runway_v1() OWNER TO lab_arena_owner;
REVOKE ALL ON FUNCTION public.collection_auto_refill_runway_v1() FROM PUBLIC,anon,authenticated,service_role;
GRANT EXECUTE ON FUNCTION public.collection_auto_refill_runway_v1() TO lab_arena_service;
DO $runway_acl$
BEGIN
  IF to_regrole('arena_queue_priority') IS NOT NULL THEN
    EXECUTE 'REVOKE ALL ON FUNCTION public.collection_auto_refill_runway_v1() FROM arena_queue_priority';
  END IF;
END
$runway_acl$;

INSERT INTO arena_ops.approved_scopes (scope_sha256,purpose,slot_count,max_spend_microusd) VALUES
  ('d9bca2a295d10cea43d052b711a8f1deedbed3afee445a9bab81c8e312db2a9c',
   'auto-refill: correction window, one teacher continuation for each of 388 never-attempted Inkling mistakes without a released repair (current-revision C4, P7-P10)',
   388,23890000)
ON CONFLICT (scope_sha256) DO NOTHING;

DO $corrections_first_check$
BEGIN
  IF NOT EXISTS (SELECT FROM arena_ops.approved_scopes
                  WHERE scope_sha256='d9bca2a295d10cea43d052b711a8f1deedbed3afee445a9bab81c8e312db2a9c'
                    AND enabled AND purpose LIKE 'auto-refill: correction%'
                    AND slot_count=388 AND max_spend_microusd=23890000) THEN
    RAISE EXCEPTION 'correction window approval differs';
  END IF;
  IF NOT (SELECT had_create FROM pg_temp.corrections_first_schema_acl) THEN
    REVOKE CREATE ON SCHEMA public FROM lab_arena_owner;
  END IF;
  IF (SELECT nspacl FROM pg_namespace WHERE nspname='public')
     IS DISTINCT FROM (SELECT nspacl FROM pg_temp.corrections_first_schema_acl) THEN
    RAISE EXCEPTION 'unexpected schema privileges';
  END IF;
END
$corrections_first_check$;
NOTIFY pgrst,'reload schema';
COMMIT;
