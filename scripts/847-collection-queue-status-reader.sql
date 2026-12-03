-- Private, aggregate-only queue health for the site's Data capture operator view.
-- This does not expose batch, slot, scenario, model, route, hotkey, key or
-- provider payload data.  The worker process has no database heartbeat, so the
-- worker section deliberately reports configuration only; liveness is inferred
-- by the caller from starts, accepts and expired leases.
BEGIN;
SET LOCAL search_path = pg_catalog;
SET LOCAL lock_timeout = '5s';
SET LOCAL statement_timeout = '30s';

DO $queue_status_preflight$
BEGIN
  IF NOT EXISTS (SELECT FROM pg_catalog.pg_roles
                 WHERE rolname='leadpoet_capture_reader'
                   AND NOT rolcanlogin AND NOT rolsuper AND NOT rolbypassrls
                   AND NOT rolreplication AND NOT rolcreatedb AND NOT rolcreaterole
                   AND NOT rolinherit)
     OR NOT EXISTS (SELECT FROM pg_catalog.pg_roles WHERE rolname='lab_arena_owner')
     OR to_regclass('public.collection_jobs') IS NULL
     OR to_regclass('public.collection_selected_slots') IS NULL
     OR to_regclass('public.collection_worker_limit') IS NULL
     OR to_regclass('public.collection_route_backoff') IS NULL
     OR to_regprocedure('public.collection_selected_packs_v1()') IS NULL THEN
    RAISE EXCEPTION 'collection queue status prerequisites are missing';
  END IF;
  IF NOT EXISTS (
    SELECT FROM pg_catalog.pg_attribute
    WHERE attrelid='public.collection_worker_limit'::regclass
      AND attname='park_flash_flex' AND NOT attisdropped
  ) THEN
    RAISE EXCEPTION 'collection worker parking state is missing';
  END IF;
END
$queue_status_preflight$;

CREATE OR REPLACE FUNCTION public.collection_queue_status_v1()
RETURNS jsonb
LANGUAGE plpgsql
STABLE
SECURITY DEFINER
SET search_path = pg_catalog, public
AS $queue_status$
DECLARE
  v_observed_at timestamptz := clock_timestamp();
  finite_selection boolean;
  selected_slots bigint;
  issued_selected_slots bigint;
  unissued_slots bigint;
  rank0_unissued_slots bigint;
  lower_rank_unissued_slots bigint;
  provider_hold_slots bigint;
  workflow_rows jsonb;
  campaign_rows jsonb := '[]'::jsonb;
  selected_hint jsonb;
  eligible_packs bigint;
  active_route_holds bigint;
  latest_route_hold timestamptz;
  flash_parked boolean;
  configured_lanes integer;
  lanes_changed_at timestamptz;
  standing_running bigint;
  standing_accepted bigint;
  standing_rejected bigint;
  standing_failed bigint;
  standing_expired_running bigint;
  standing_last_started timestamptz;
  standing_last_finished timestamptz;
  standing_last_accepted timestamptz;
  standing_oldest_running timestamptz;
  standing_started_window bigint;
  standing_accepted_window bigint;
  standing_finished_window bigint;
  selected_running bigint;
  selected_accepted bigint;
  selected_rejected bigint;
  selected_failed bigint;
  selected_expired_running bigint;
  selected_last_started timestamptz;
  selected_last_finished timestamptz;
  selected_last_accepted timestamptz;
  selected_oldest_running timestamptz;
BEGIN
  -- No rows means the allocator's documented unrestricted/fallback pool.  A
  -- finite selection is represented only by rows; an explicit empty finite
  -- selection is not a state the current allocator persists, so it is never
  -- guessed from a zero count.
  SELECT EXISTS (SELECT FROM public.collection_selected_slots)
    INTO finite_selection;

  SELECT coalesce(bool_or(park_flash_flex),false),
         max(lanes)::integer,
         max(changed_at)
    INTO flash_parked, configured_lanes, lanes_changed_at
    FROM public.collection_worker_limit
   WHERE singleton;

  IF finite_selection THEN
    SELECT count(*)::bigint,
           count(*) FILTER (WHERE j.job_id IS NOT NULL)::bigint,
           count(*) FILTER (WHERE j.job_id IS NULL)::bigint,
           count(*) FILTER (WHERE j.job_id IS NULL AND s.work_rank=0)::bigint,
           count(*) FILTER (WHERE j.job_id IS NULL AND s.work_rank>0)::bigint
      INTO selected_slots, issued_selected_slots, unissued_slots,
           rank0_unissued_slots, lower_rank_unissued_slots
      FROM public.collection_selected_slots s
      LEFT JOIN public.collection_jobs j
        ON j.batch_id=s.batch_id AND j.slot=s.slot
       AND j.mode='live' AND j.network='finney' AND j.netuid=71;

    -- The existing hint is already security-definer and applies the same
    -- funding, route and Flash parking rules as the worker.  Count its result;
    -- never return the pack identifiers themselves.
    selected_hint := public.collection_selected_packs_v1();
    eligible_packs := CASE WHEN selected_hint IS NULL THEN NULL
                           ELSE jsonb_array_length(selected_hint) END;

    -- Only Flash parking can be attributed to an unissued slot from the
    -- persisted schema. Route backoff is keyed by model+route, but the
    -- selected-slot table does not persist each slot's route; a model-only
    -- join would overstate held slots when a model has two routes.
    SELECT count(*) FILTER (WHERE j.job_id IS NULL AND
      flash_parked AND b.models->>(s.slot::integer)='deepseek/deepseek-v4.1-flash-1017')::bigint
      INTO provider_hold_slots
      FROM public.collection_selected_slots s
      JOIN public.collection_batches b ON b.batch_id=s.batch_id
      LEFT JOIN public.collection_jobs j
        ON j.batch_id=s.batch_id AND j.slot=s.slot
       AND j.mode='live' AND j.network='finney' AND j.netuid=71
      ;
  END IF;

  SELECT count(*) FILTER (WHERE rb.unavailable_until>v_observed_at)::bigint,
         max(rb.unavailable_until) FILTER (WHERE rb.unavailable_until>v_observed_at)
    INTO active_route_holds, latest_route_hold
    FROM public.collection_route_backoff rb;

  SELECT count(*) FILTER (WHERE status='running')::bigint,
         count(*) FILTER (WHERE status='accepted')::bigint,
         count(*) FILTER (WHERE status='rejected')::bigint,
         count(*) FILTER (WHERE status='failed')::bigint,
         count(*) FILTER (WHERE status='running' AND lease_expires_at<v_observed_at)::bigint,
         max(created_at),
         max(finished_at) FILTER (WHERE status<>'running'),
         max(finished_at) FILTER (WHERE status='accepted'),
         min(created_at) FILTER (WHERE status='running'),
         count(*) FILTER (WHERE created_at>=v_observed_at-interval '1 hour')::bigint,
         count(*) FILTER (WHERE status='accepted' AND finished_at>=v_observed_at-interval '1 hour')::bigint,
         count(*) FILTER (WHERE status<>'running' AND finished_at>=v_observed_at-interval '1 hour')::bigint
    INTO standing_running, standing_accepted, standing_rejected, standing_failed,
         standing_expired_running, standing_last_started, standing_last_finished,
         standing_last_accepted, standing_oldest_running, standing_started_window,
         standing_accepted_window, standing_finished_window
    FROM public.collection_jobs
   WHERE mode='live' AND network='finney' AND netuid=71 AND batch_id LIKE 'pool-%';

  IF finite_selection THEN
    SELECT count(*) FILTER (WHERE j.status='running')::bigint,
           count(*) FILTER (WHERE j.status='accepted')::bigint,
           count(*) FILTER (WHERE j.status='rejected')::bigint,
           count(*) FILTER (WHERE j.status='failed')::bigint,
           count(*) FILTER (WHERE j.status='running' AND j.lease_expires_at<v_observed_at)::bigint,
           max(j.created_at),
           max(j.finished_at) FILTER (WHERE j.status<>'running'),
           max(j.finished_at) FILTER (WHERE j.status='accepted'),
           min(j.created_at) FILTER (WHERE j.status='running')
      INTO selected_running, selected_accepted, selected_rejected, selected_failed,
           selected_expired_running, selected_last_started, selected_last_finished,
           selected_last_accepted, selected_oldest_running
      FROM public.collection_selected_slots s
      JOIN public.collection_jobs j
        ON j.batch_id=s.batch_id AND j.slot=s.slot
       AND j.mode='live' AND j.network='finney' AND j.netuid=71;

    SELECT coalesce(jsonb_agg(jsonb_build_object(
      'workflow',workflow,
      'queued',queued,
      'eligible',NULL,
      'held',held,
      'running',running,
      'expired_running',expired_running,
      'accepted',accepted,
      'last_started_at',last_started_at,
      'last_accepted_at',last_accepted_at) ORDER BY workflow),'[]'::jsonb)
      INTO workflow_rows
      FROM (
        SELECT CASE WHEN split_part(b.scenario_ids->>(s.slot::integer),'-',1) ~ '^P[0-9]{1,3}$'
                    THEN split_part(b.scenario_ids->>(s.slot::integer),'-',1) ELSE 'other' END AS workflow,
               count(*) FILTER (WHERE j.job_id IS NULL)::bigint AS queued,
               count(*) FILTER (WHERE j.job_id IS NULL AND
                 flash_parked AND b.models->>(s.slot::integer)='deepseek/deepseek-v4.1-flash-1017')::bigint AS held,
               count(*) FILTER (WHERE j.status='running')::bigint AS running,
               count(*) FILTER (WHERE j.status='running' AND j.lease_expires_at<v_observed_at)::bigint AS expired_running,
               count(*) FILTER (WHERE j.status='accepted')::bigint AS accepted,
               max(j.created_at) AS last_started_at,
               max(j.finished_at) FILTER (WHERE j.status='accepted') AS last_accepted_at
          FROM public.collection_selected_slots s
          JOIN public.collection_batches b ON b.batch_id=s.batch_id
          LEFT JOIN public.collection_jobs j
            ON j.batch_id=s.batch_id AND j.slot=s.slot
           AND j.mode='live' AND j.network='finney' AND j.netuid=71
         GROUP BY 1
      ) per_workflow;
  ELSE
    -- In fallback mode only issued activity is observable.  Do not invent a
    -- queued or held slot count for the unmaterialized fallback roster.
    SELECT coalesce(jsonb_agg(jsonb_build_object(
      'workflow',workflow,
      'queued',NULL,
      'eligible',NULL,
      'held',NULL,
      'running',running,
      'expired_running',expired_running,
      'accepted',accepted,
      'last_started_at',last_started_at,
      'last_accepted_at',last_accepted_at) ORDER BY workflow),'[]'::jsonb)
      INTO workflow_rows
      FROM (
        SELECT CASE WHEN split_part(j.scenario_id,'-',1) ~ '^P[0-9]{1,3}$'
                    THEN split_part(j.scenario_id,'-',1) ELSE 'other' END AS workflow,
               count(*) FILTER (WHERE j.status='running')::bigint AS running,
               count(*) FILTER (WHERE j.status='running' AND j.lease_expires_at<v_observed_at)::bigint AS expired_running,
               count(*) FILTER (WHERE j.status='accepted')::bigint AS accepted,
               max(j.created_at) AS last_started_at,
               max(j.finished_at) FILTER (WHERE j.status='accepted') AS last_accepted_at
          FROM public.collection_jobs j
         WHERE j.mode='live' AND j.network='finney' AND j.netuid=71 AND j.batch_id LIKE 'pool-%'
         GROUP BY 1
      ) per_workflow;
  END IF;

  -- Migration 848 adds the owner-populated receipt registry.  Keep this
  -- reader compatible with databases before that migration while making the
  -- main endpoint the only site surface needed once scopes are enrolled.
  IF to_regclass('arena_ops.collection_queue_scope_registry') IS NOT NULL THEN
    IF EXISTS (SELECT FROM pg_catalog.pg_attribute
                WHERE attrelid='arena_ops.collection_queue_scope_registry'::regclass
                  AND attname='queue_scope_receipt' AND NOT attisdropped)
    THEN
      EXECUTE $campaign_query$
        SELECT coalesce(jsonb_agg(public.collection_queue_scope_status_v1(queue_scope_receipt)
                                  ORDER BY r.scope_sha256),'[]'::jsonb)
          FROM arena_ops.collection_queue_scope_registry r
          JOIN arena_ops.approved_scopes s USING (scope_sha256)
         WHERE s.enabled
      $campaign_query$ INTO campaign_rows;
    END IF;
  END IF;

  RETURN jsonb_build_object(
    'schema_version','1',
    'generated_at',v_observed_at,
    'scope','standing_pool',
    'campaign',NULL,
    'campaigns',campaign_rows,
    'selection_mode',CASE WHEN finite_selection THEN 'finite_selection'
                          ELSE 'fallback_pool' END,
    'selected_slots',CASE WHEN finite_selection THEN selected_slots END,
    'issued_selected_slots',CASE WHEN finite_selection THEN issued_selected_slots END,
    'unissued_slots',CASE WHEN finite_selection THEN unissued_slots END,
    'rank0_unissued_slots',CASE WHEN finite_selection THEN rank0_unissued_slots END,
    'lower_rank_unissued_slots',CASE WHEN finite_selection THEN lower_rank_unissued_slots END,
    'queued_slots',CASE WHEN finite_selection THEN unissued_slots END,
    'eligible_slots',NULL,
    'held_slots',CASE WHEN finite_selection THEN provider_hold_slots END,
    'eligible_packs',CASE WHEN finite_selection THEN eligible_packs END,
    'active_route_holds',active_route_holds,
    'latest_route_hold_until',latest_route_hold,
    'flash_parked',flash_parked,
    'jobs',jsonb_build_object(
      'running',standing_running,
      'accepted',standing_accepted,
      'rejected',standing_rejected,
      'failed',standing_failed,
      'expired_running',standing_expired_running,
      'last_started_at',standing_last_started,
      'last_finished_at',standing_last_finished,
      'last_accepted_at',standing_last_accepted,
      'oldest_running_at',standing_oldest_running,
      'started_last_hour',standing_started_window,
      'accepted_last_hour',standing_accepted_window,
      'finished_last_hour',standing_finished_window,
      'selected',CASE WHEN finite_selection THEN jsonb_build_object(
        'running',selected_running,
        'accepted',selected_accepted,
        'rejected',selected_rejected,
        'failed',selected_failed,
        'expired_running',selected_expired_running,
        'last_started_at',selected_last_started,
        'last_finished_at',selected_last_finished,
        'last_accepted_at',selected_last_accepted,
        'oldest_running_at',selected_oldest_running)
        ELSE NULL END),
    'workflows',workflow_rows,
    'workers',jsonb_build_object(
      'configured_lanes',configured_lanes,
      'changed_at',lanes_changed_at,
      'health','configuration_only'),
    'eligibility',jsonb_build_object(
      'state',CASE WHEN NOT finite_selection THEN 'unknown'
                   WHEN eligible_packs IS NULL THEN 'unknown'
                   WHEN eligible_packs>0 THEN 'eligible'
                   ELSE 'held' END,
      'eligible_packs',CASE WHEN finite_selection THEN eligible_packs END)
  );
END
$queue_status$;
ALTER FUNCTION public.collection_queue_status_v1() OWNER TO lab_arena_owner;

DO $queue_status_acl$
DECLARE
  target CONSTANT regprocedure := 'public.collection_queue_status_v1()'::regprocedure;
  grantee text;
BEGIN
  -- Default privileges may name other roles; revoke every non-owner grant.
  FOR grantee IN
    SELECT DISTINCT CASE WHEN a.grantee=0 THEN 'PUBLIC'
                         ELSE quote_ident(pg_get_userbyid(a.grantee)) END
      FROM pg_catalog.pg_proc p,
           pg_catalog.aclexplode(coalesce(p.proacl,pg_catalog.acldefault('f',p.proowner))) a
     WHERE p.oid=target AND a.grantee<>p.proowner
  LOOP
    EXECUTE format('REVOKE ALL ON FUNCTION %s FROM %s',target,grantee);
  END LOOP;
  REVOKE ALL ON FUNCTION public.collection_queue_status_v1()
    FROM PUBLIC,anon,authenticated,service_role;
  GRANT EXECUTE ON FUNCTION public.collection_queue_status_v1()
    TO leadpoet_capture_reader;

  IF (SELECT jsonb_build_array(pg_get_userbyid(p.proowner),p.proacl::text,p.prosecdef,
        p.provolatile,p.proconfig,l.lanname)
        FROM pg_catalog.pg_proc p JOIN pg_catalog.pg_language l ON l.oid=p.prolang
       WHERE p.oid=target)
     IS DISTINCT FROM
     '["lab_arena_owner","{lab_arena_owner=X/lab_arena_owner,leadpoet_capture_reader=X/lab_arena_owner}",true,"s",["search_path=pg_catalog, public"],"plpgsql"]'::jsonb
  THEN
    RAISE EXCEPTION 'collection queue status function security differs';
  END IF;

END
$queue_status_acl$;

-- The standing-pool view is intentionally not a campaign view.  This second
-- entry point makes campaign attribution explicit: the caller must submit the
-- exact owner-approved receipt, whose raw bytes are checked against the
-- private scope allowlist before any aggregate is returned.
CREATE OR REPLACE FUNCTION public.collection_queue_scope_status_v1(p_receipt text)
RETURNS jsonb
LANGUAGE plpgsql
STABLE
SECURITY DEFINER
SET search_path = pg_catalog, public
AS $queue_scope_status$
DECLARE
  v_observed_at timestamptz := clock_timestamp();
  receipt_doc jsonb;
  scope_hash text;
  expected_slots integer;
  scope_slots bigint;
  issued_slots bigint;
  unissued_slots bigint;
  rank0_unissued_slots bigint;
  lower_rank_unissued_slots bigint;
  invalid_slots bigint;
  malformed_slots bigint;
  scope_held_slots bigint;
  workflow_rows jsonb;
  active_route_holds bigint;
  latest_route_hold timestamptz;
  flash_parked boolean;
  configured_lanes integer;
  lanes_changed_at timestamptz;
  running_jobs bigint;
  accepted_jobs bigint;
  rejected_jobs bigint;
  failed_jobs bigint;
  expired_running bigint;
  last_started timestamptz;
  last_finished timestamptz;
  last_accepted timestamptz;
  oldest_running timestamptz;
  started_window bigint;
  accepted_window bigint;
  finished_window bigint;
  registered_receipt text;
  registered_members jsonb;
  validated_members jsonb;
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
                     AND (item->>5)::numeric > 0,false);
  IF malformed_slots<>0 THEN
    RAISE EXCEPTION 'queue scope receipt contains malformed slot tuple';
  END IF;

  -- 848 stores a validated, normalized membership list at enrollment. The
  -- raw helper remains able to validate a never-enrolled receipt, but the
  -- global reader avoids reclassifying every enrolled campaign on each poll.
  IF to_regclass('arena_ops.collection_queue_scope_registry') IS NOT NULL THEN
    EXECUTE $registry_lookup$
      SELECT queue_scope_receipt,scope_members
        FROM arena_ops.collection_queue_scope_registry
       WHERE scope_sha256=$1
    $registry_lookup$ INTO registered_receipt,registered_members USING scope_hash;
    IF registered_receipt IS DISTINCT FROM p_receipt THEN
      registered_members := NULL;
    END IF;
  END IF;
  IF registered_members IS NULL THEN
    WITH classified AS MATERIALIZED (
      SELECT batch_id,slot,action
        FROM arena_ops.classify_registered_draws(receipt_doc)
    )
    SELECT count(*)::bigint,
           count(*) FILTER (WHERE action IN ('identity_mismatch','awaiting_native_registration'))::bigint,
           count(DISTINCT (batch_id,slot))::bigint,
           coalesce(jsonb_agg(jsonb_build_array(batch_id,slot)
                              ORDER BY batch_id,slot),'[]'::jsonb)
      INTO scope_slots,invalid_slots,issued_slots,validated_members
      FROM classified;
  ELSE
    validated_members := registered_members;
    scope_slots := jsonb_array_length(registered_members);
    invalid_slots := 0;
    issued_slots := scope_slots;
  END IF;
  IF scope_slots IS DISTINCT FROM expected_slots
     OR issued_slots IS DISTINCT FROM scope_slots
     OR invalid_slots<>0 THEN
    RAISE EXCEPTION 'queue scope receipt does not match its approved registered draw set';
  END IF;

  WITH scope AS MATERIALIZED (
    SELECT item->>0 AS batch_id,(item->>1)::bigint AS slot
      FROM jsonb_array_elements(validated_members) AS m(item)
  ), scope_jobs AS MATERIALIZED (
    SELECT s.batch_id,s.slot,j.job_id,j.status,j.lease_expires_at,j.created_at,j.finished_at
      FROM scope s
      LEFT JOIN public.collection_jobs j
        ON j.batch_id=s.batch_id AND j.slot=s.slot
       AND j.mode='live' AND j.network='finney' AND j.netuid=71
  )
  SELECT count(*) FILTER (WHERE j.job_id IS NOT NULL)::bigint,
         count(*) FILTER (WHERE j.job_id IS NULL)::bigint,
         count(*) FILTER (WHERE j.job_id IS NULL AND ss.work_rank=0)::bigint,
         count(*) FILTER (WHERE j.job_id IS NULL AND ss.work_rank>0)::bigint,
         count(*) FILTER (WHERE j.status='running')::bigint,
         count(*) FILTER (WHERE j.status='accepted')::bigint,
         count(*) FILTER (WHERE j.status='rejected')::bigint,
         count(*) FILTER (WHERE j.status='failed')::bigint,
         count(*) FILTER (WHERE j.status='running' AND j.lease_expires_at<v_observed_at)::bigint,
         max(j.created_at),
         max(j.finished_at) FILTER (WHERE j.status<>'running'),
         max(j.finished_at) FILTER (WHERE j.status='accepted'),
         min(j.created_at) FILTER (WHERE j.status='running'),
         count(*) FILTER (WHERE j.created_at>=v_observed_at-interval '1 hour')::bigint,
         count(*) FILTER (WHERE j.status='accepted' AND j.finished_at>=v_observed_at-interval '1 hour')::bigint,
         count(*) FILTER (WHERE j.status<>'running' AND j.finished_at>=v_observed_at-interval '1 hour')::bigint
    INTO issued_slots,unissued_slots,rank0_unissued_slots,lower_rank_unissued_slots,
         running_jobs,accepted_jobs,rejected_jobs,failed_jobs,expired_running,
         last_started,last_finished,last_accepted,oldest_running,
         started_window,accepted_window,finished_window
    FROM scope_jobs j
    LEFT JOIN public.collection_selected_slots ss
      ON ss.batch_id=j.batch_id AND ss.slot=j.slot;

  SELECT count(*) FILTER (WHERE rb.unavailable_until>v_observed_at)::bigint,
         max(rb.unavailable_until) FILTER (WHERE rb.unavailable_until>v_observed_at)
    INTO active_route_holds,latest_route_hold
    FROM public.collection_route_backoff rb;
  SELECT coalesce(bool_or(park_flash_flex),false),max(lanes)::integer,max(changed_at)
    INTO flash_parked,configured_lanes,lanes_changed_at
    FROM public.collection_worker_limit WHERE singleton;

  WITH scope AS MATERIALIZED (
    SELECT CASE WHEN split_part(b.scenario_ids->>(m.slot::integer),'-',1) ~ '^P[0-9]{1,3}$'
                THEN split_part(b.scenario_ids->>(m.slot::integer),'-',1) ELSE 'other' END AS workflow,
           m.batch_id,m.slot
      FROM jsonb_array_elements(validated_members) AS e(item)
      CROSS JOIN LATERAL (SELECT e.item->>0 AS batch_id,(e.item->>1)::bigint AS slot) m
      JOIN public.collection_batches b ON b.batch_id=m.batch_id
  ), scoped_jobs AS MATERIALIZED (
    SELECT s.workflow,s.batch_id,s.slot,j.job_id,j.status,j.lease_expires_at,j.created_at,j.finished_at,
           b.models
      FROM scope s
      JOIN public.collection_batches b ON b.batch_id=s.batch_id
      LEFT JOIN public.collection_jobs j
        ON j.batch_id=s.batch_id AND j.slot=s.slot
       AND j.mode='live' AND j.network='finney' AND j.netuid=71
  ), per_workflow AS (
    SELECT workflow,
           count(*) FILTER (WHERE j.job_id IS NULL)::bigint AS queued,
           count(*) FILTER (WHERE j.job_id IS NULL AND
             flash_parked AND j.models->>(j.slot::integer)='deepseek/deepseek-v4.1-flash-1017')::bigint AS held,
           count(*) FILTER (WHERE j.status='running')::bigint AS running,
           count(*) FILTER (WHERE j.status='running' AND j.lease_expires_at<v_observed_at)::bigint AS expired_running,
           count(*) FILTER (WHERE j.status='accepted')::bigint AS accepted,
           max(j.created_at) AS last_started_at,
           max(j.finished_at) FILTER (WHERE j.status='accepted') AS last_accepted_at
      FROM scoped_jobs j
     GROUP BY workflow
  )
  SELECT coalesce(sum(p.held),0)::bigint,
         coalesce(jsonb_agg(jsonb_build_object(
           'workflow',p.workflow,
           'scope_sha256',scope_hash,
           'queued',p.queued,
           'eligible',NULL,
           'held',p.held,
           'running',p.running,
           'expired_running',p.expired_running,
           'accepted',p.accepted,
           'last_started_at',p.last_started_at,
           'last_accepted_at',p.last_accepted_at)
           ORDER BY p.workflow),'[]'::jsonb)
    INTO scope_held_slots,workflow_rows
    FROM per_workflow p;

  RETURN jsonb_build_object(
    'schema_version','1',
    'generated_at',v_observed_at,
    'scope','approved_receipt',
    'scope_sha256',scope_hash,
    'campaign',NULL,
    'selection_mode','approved_receipt',
    'selected_slots',scope_slots,
    'issued_selected_slots',issued_slots,
    'unissued_slots',unissued_slots,
    'rank0_unissued_slots',rank0_unissued_slots,
    'lower_rank_unissued_slots',lower_rank_unissued_slots,
    'queued_slots',unissued_slots,
    'eligible_slots',NULL,
    'held_slots',scope_held_slots,
    'eligible_packs',NULL,
    'active_route_holds',active_route_holds,
    'latest_route_hold_until',latest_route_hold,
    'flash_parked',flash_parked,
    'jobs',jsonb_build_object(
      'running',running_jobs,
      'accepted',accepted_jobs,
      'rejected',rejected_jobs,
      'failed',failed_jobs,
      'expired_running',expired_running,
      'last_started_at',last_started,
      'last_finished_at',last_finished,
      'last_accepted_at',last_accepted,
      'oldest_running_at',oldest_running,
      'started_last_hour',started_window,
      'accepted_last_hour',accepted_window,
      'finished_last_hour',finished_window,
      'selected',NULL),
    'workflows',workflow_rows,
    'workers',jsonb_build_object(
      'configured_lanes',configured_lanes,
      'changed_at',lanes_changed_at,
      'health','configuration_only'),
    'eligibility',jsonb_build_object('state','unknown','eligible_packs',NULL)
  );
END
$queue_scope_status$;
ALTER FUNCTION public.collection_queue_scope_status_v1(text) OWNER TO lab_arena_owner;

DO $queue_scope_acl$
DECLARE
  target CONSTANT regprocedure := 'public.collection_queue_scope_status_v1(text)'::regprocedure;
BEGIN
  REVOKE ALL ON FUNCTION public.collection_queue_scope_status_v1(text)
    FROM PUBLIC,anon,authenticated,service_role,leadpoet_capture_reader;
  IF (SELECT jsonb_build_array(pg_get_userbyid(p.proowner),p.proacl::text,p.prosecdef,
        p.provolatile,p.proconfig,l.lanname)
        FROM pg_catalog.pg_proc p JOIN pg_catalog.pg_language l ON l.oid=p.prolang
       WHERE p.oid=target)
     IS DISTINCT FROM
     '["lab_arena_owner","{lab_arena_owner=X/lab_arena_owner}",true,"s",["search_path=pg_catalog, public"],"plpgsql"]'::jsonb
  THEN
    RAISE EXCEPTION 'collection queue scope function security differs';
  END IF;
  IF EXISTS (SELECT FROM pg_catalog.pg_class c,pg_catalog.aclexplode(c.relacl) a
              WHERE a.grantee='leadpoet_capture_reader'::regrole)
     OR EXISTS (SELECT FROM pg_catalog.pg_attribute att,pg_catalog.aclexplode(att.attacl) a
              WHERE a.grantee='leadpoet_capture_reader'::regrole)
     OR EXISTS (SELECT FROM pg_catalog.pg_proc p,pg_catalog.aclexplode(p.proacl) a
              WHERE a.grantee='leadpoet_capture_reader'::regrole
                AND replace(p.oid::regprocedure::text,'public.','') NOT IN (
                  'collection_queue_status_v1()',
                  'collection_capture_summary_v1(date,date,text)',
                  'lab_arena_capture_summary_v1(text,text)',
                  'lab_arena_capture_summary_v2(text,text)',
                  'lab_arena_capture_summary_v3(text,text)'))
  THEN
    RAISE EXCEPTION 'capture reader holds other privileges';
  END IF;
END
$queue_scope_acl$;

NOTIFY pgrst, 'reload schema';
COMMIT;
