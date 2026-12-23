-- Store immutable native links from a recovery slot to one failed parent slot.
-- This migration creates no roster rows, selections, claims, grants, or jobs.
BEGIN;
SET LOCAL search_path = pg_catalog;
SET LOCAL lock_timeout = '5s';
SET LOCAL statement_timeout = '60s';
SELECT pg_advisory_xact_lock(hashtextextended('lab-arena-claim-control', 0));
SELECT pg_advisory_xact_lock(hashtextextended('collection_claim:finney:71', 0));

DO $preflight$
BEGIN
  IF to_regclass('public.collection_evaluation_rosters') IS NULL
     OR to_regclass('public.collection_selected_slots') IS NULL
     OR to_regclass('public.collection_batches') IS NULL
     OR to_regclass('public.collection_jobs') IS NULL
     OR to_regclass('public.collection_governed_jobs') IS NULL
     OR to_regclass('public.collection_calls') IS NULL
     OR to_regclass('public.collection_call_receipts') IS NULL
     OR to_regclass('public.collection_vault_dispatches') IS NULL
     OR to_regprocedure('public.lab_arena_append_only_v1()') IS NULL THEN
    RAISE EXCEPTION '1104 requires the native evaluation, slot, job, receipt, and append-only foundations';
  END IF;
END
$preflight$;

CREATE TEMP TABLE recovery_link_schema_acl ON COMMIT DROP AS
 SELECT nspacl, has_schema_privilege('lab_arena_owner', 'public', 'CREATE') AS had_create
 FROM pg_namespace WHERE nspname = 'public';
GRANT CREATE ON SCHEMA public TO lab_arena_owner;

CREATE TABLE public.collection_evaluation_recovery_links (
  batch_id text NOT NULL CHECK (batch_id ~ '^pool-[0-9a-f]{64}$'),
  slot integer NOT NULL CHECK (slot >= 0),
  recovery_assignment_id text NOT NULL CHECK (recovery_assignment_id ~ '^sales-recovery-[0-9a-f]{64}$'),
  parent_batch_id text NOT NULL CHECK (parent_batch_id ~ '^pool-[0-9a-f]{64}$'),
  parent_slot integer NOT NULL CHECK (parent_slot >= 0),
  parent_job_id uuid NOT NULL REFERENCES public.collection_jobs(job_id),
  parent_assignment_id text NOT NULL CHECK (parent_assignment_id ~ '^[0-9a-f]{64}$'),
  parent_attempt smallint NOT NULL CHECK (parent_attempt = 1),
  parent_source_digest text NOT NULL CHECK (parent_source_digest ~ '^[0-9a-f]{64}$'),
  parent_request_hash text NOT NULL CHECK (parent_request_hash ~ '^[0-9a-f]{64}$'),
  first_recovery_turn smallint NOT NULL CHECK (first_recovery_turn >= 0),
  workflow_depth smallint NOT NULL CHECK (workflow_depth BETWEEN 1 AND 64),
  per_turn_provider_caps_microusd bigint[] NOT NULL CHECK (
    array_ndims(per_turn_provider_caps_microusd) = 1
    AND array_lower(per_turn_provider_caps_microusd, 1) = 1
    AND cardinality(per_turn_provider_caps_microusd) BETWEEN 1 AND 64
    AND cardinality(per_turn_provider_caps_microusd) = workflow_depth - first_recovery_turn
    AND array_position(per_turn_provider_caps_microusd, NULL) IS NULL
    AND 0 < ALL (per_turn_provider_caps_microusd)
    AND 10000000000 >= ALL (per_turn_provider_caps_microusd)
  ),
  created_at timestamptz NOT NULL DEFAULT clock_timestamp(),
  PRIMARY KEY (batch_id, slot),
  UNIQUE (recovery_assignment_id),
  UNIQUE (parent_assignment_id),
  UNIQUE (parent_job_id),
  FOREIGN KEY (batch_id) REFERENCES public.collection_evaluation_rosters(batch_id),
  FOREIGN KEY (batch_id) REFERENCES public.collection_batches(batch_id)
);
ALTER TABLE public.collection_evaluation_recovery_links OWNER TO lab_arena_owner;
ALTER TABLE public.collection_evaluation_recovery_links ENABLE ROW LEVEL SECURITY;
REVOKE ALL ON public.collection_evaluation_recovery_links
  FROM PUBLIC, anon, authenticated, service_role, lab_arena_service;

CREATE FUNCTION public.collection_evaluation_recovery_link_guard_v1()
RETURNS trigger
LANGUAGE plpgsql
SECURITY DEFINER
SET search_path = pg_catalog
AS $guard$
DECLARE
  parent public.collection_jobs;
  parent_roster public.collection_evaluation_rosters;
  parent_governed public.collection_governed_jobs;
  parent_batch public.collection_batches;
  child_roster public.collection_evaluation_rosters;
  child_batch public.collection_batches;
  total_cap bigint;
  turn_no integer;
  expected_status integer;
BEGIN
  -- Serialize registration against both the native claim path and slot selection.
  PERFORM pg_advisory_xact_lock(hashtextextended('lab-arena-claim-control', 0));
  PERFORM pg_advisory_xact_lock(hashtextextended('collection_claim:finney:71', 0));

  SELECT * INTO parent
    FROM public.collection_jobs
   WHERE job_id = NEW.parent_job_id
   FOR KEY SHARE;
  IF NOT FOUND
     OR parent.batch_id IS DISTINCT FROM NEW.parent_batch_id
     OR parent.slot IS DISTINCT FROM NEW.parent_slot
     OR parent.attempt IS DISTINCT FROM NEW.parent_attempt
     OR parent.mode IS DISTINCT FROM 'live'
     OR parent.network IS DISTINCT FROM 'finney'
     OR parent.netuid IS DISTINCT FROM 71
     OR parent.status IS DISTINCT FROM 'failed' THEN
    RAISE EXCEPTION 'recovery parent is not the exact failed native evaluation job';
  END IF;
  IF parent.model IS NULL OR parent.model NOT IN (
    'thinkingmachines/inkling-2-mini',
    'anthropic/claude-haiku-5.5',
    'mistralai/mistral-5-nano'
  ) THEN
    RAISE EXCEPTION 'recovery parent model is outside the approved Sales 1000 cohort';
  END IF;

  SELECT * INTO parent_roster
    FROM public.collection_evaluation_rosters
   WHERE batch_id = NEW.parent_batch_id
   FOR KEY SHARE;
  SELECT * INTO parent_batch
    FROM public.collection_batches
   WHERE batch_id = NEW.parent_batch_id
   FOR KEY SHARE;
  SELECT * INTO parent_governed
    FROM public.collection_governed_jobs
   WHERE job_id = NEW.parent_job_id
   FOR KEY SHARE;
  IF NOT FOUND OR parent_roster.batch_id IS NULL OR parent_batch.batch_id IS NULL
     OR parent_governed.job_id IS NULL
     OR parent_roster.namespace IS DISTINCT FROM 'evaluation'
     OR parent_roster.purpose IS DISTINCT FROM 'evaluation_chat_v1'
     OR parent_governed.model IS DISTINCT FROM parent.model
     OR jsonb_array_length(parent_batch.models) <> jsonb_array_length(parent_batch.scenario_ids)
     OR parent.slot >= jsonb_array_length(parent_batch.models)
     OR parent_batch.models->(parent.slot::integer) IS DISTINCT FROM to_jsonb(parent.model)
     OR parent_batch.scenario_ids->(parent.slot::integer) IS DISTINCT FROM to_jsonb(parent.scenario_id)
     OR parent_roster.route_map->>parent.model IS NULL
     OR parent_governed.route IS DISTINCT FROM parent_roster.route_map->>parent.model THEN
    RAISE EXCEPTION 'recovery parent route does not match its native roster';
  END IF;

  SELECT * INTO child_roster
    FROM public.collection_evaluation_rosters
   WHERE batch_id = NEW.batch_id
   FOR KEY SHARE;
  SELECT * INTO child_batch
    FROM public.collection_batches
   WHERE batch_id = NEW.batch_id
   FOR KEY SHARE;
  IF NOT FOUND OR child_batch.batch_id IS NULL OR child_roster.batch_id IS NULL
     OR child_roster.namespace IS DISTINCT FROM 'evaluation'
     OR child_roster.purpose IS DISTINCT FROM 'evaluation_chat_v1'
     OR child_roster.route_map->>parent.model IS DISTINCT FROM parent_roster.route_map->>parent.model THEN
    RAISE EXCEPTION 'recovery child slot is not registered for the parent model';
  END IF;

  IF jsonb_array_length(child_batch.models) <> jsonb_array_length(child_batch.scenario_ids)
     OR NEW.slot >= child_roster.max_unique_requests
     OR NEW.slot >= jsonb_array_length(child_batch.models)
     OR child_batch.models->NEW.slot IS DISTINCT FROM to_jsonb(parent.model)
     OR child_batch.scenario_ids->>NEW.slot IS DISTINCT FROM
          format('SalesRecovery32d%st%s-s%s', NEW.workflow_depth, NEW.first_recovery_turn, NEW.slot + 1)
     OR child_roster.route_map->>parent.model IS NULL
     OR EXISTS (SELECT FROM public.collection_selected_slots s
                WHERE s.batch_id = NEW.batch_id AND s.slot = NEW.slot)
     OR EXISTS (SELECT FROM public.collection_jobs j
                WHERE j.batch_id = NEW.batch_id AND j.slot = NEW.slot) THEN
    RAISE EXCEPTION 'recovery child slot is selected, claimed, or differs from the registered parent case';
  END IF;

  SELECT sum(cap) INTO total_cap
    FROM unnest(NEW.per_turn_provider_caps_microusd) AS caps(cap);
  IF total_cap NOT BETWEEN 1 AND 10000000000
     OR child_roster.slot_caps->>parent.model IS DISTINCT FROM total_cap::text
     OR child_batch.budgets->>parent.model IS DISTINCT FROM total_cap::text THEN
    RAISE EXCEPTION 'recovery child slot cap differs from the frozen per-turn caps';
  END IF;

  expected_status := CASE parent.model
    WHEN 'thinkingmachines/inkling-2-mini' THEN 429
    WHEN 'anthropic/claude-haiku-5.5' THEN 429
    WHEN 'mistralai/mistral-5-nano' THEN 404
  END;
  IF NOT EXISTS (
    SELECT FROM public.collection_calls c
    JOIN public.collection_call_receipts r USING (job_id, request_id)
    JOIN public.collection_vault_dispatches d USING (job_id, request_id)
    WHERE c.job_id = NEW.parent_job_id
      AND c.provider = 'openrouter'
      AND c.request_id = format('eval-%s', NEW.first_recovery_turn)
      AND c.request_hash = NEW.parent_request_hash
      AND r.http_status = expected_status
      AND d.boot IS NOT NULL
      AND d.receipt IS NOT NULL
      AND d.receipt->>'signature' ~ '^([0-9a-f]{140}|[0-9a-f]{142}|[0-9a-f]{144})$'
      AND d.receipt->>'public_key' ~ '^(02|03)[0-9a-f]{64}$'
      AND d.receipt#>>'{document,boot_id}' = d.boot::text
      AND d.receipt#>>'{document,standing_job}' = NEW.parent_job_id::text
      AND d.receipt#>>'{document,standing_request}' = c.request_id
      AND d.receipt#>>'{document,provider}' = 'openrouter'
      AND d.receipt#>>'{document,outcome}' = 'response'
      AND d.receipt#>>'{document,response_status}' = r.http_status::text
      AND d.receipt#>>'{document,request_sha256}' = c.request_hash
      AND d.receipt#>>'{document,response_sha256}' = r.response_hash
      AND d.receipt#>>'{document,generation_id}' = r.provider_id
  ) THEN
    RAISE EXCEPTION 'recovery parent request lacks its exact signed failure dispatch';
  END IF;

  IF NEW.first_recovery_turn > 0 THEN
    FOR turn_no IN 0 .. NEW.first_recovery_turn - 1 LOOP
      IF NOT EXISTS (
        SELECT FROM public.collection_calls c
        JOIN public.collection_call_receipts r USING (job_id, request_id)
        JOIN public.collection_vault_dispatches d USING (job_id, request_id)
        WHERE c.job_id = NEW.parent_job_id
          AND c.provider = 'openrouter'
          AND c.request_id = format('eval-%s', turn_no)
          AND r.http_status = 200
          AND r.cost_microusd BETWEEN 1 AND c.reserved_microusd
          AND d.boot IS NOT NULL
          AND d.receipt IS NOT NULL
          AND d.receipt->>'signature' ~ '^([0-9a-f]{140}|[0-9a-f]{142}|[0-9a-f]{144})$'
          AND d.receipt->>'public_key' ~ '^(02|03)[0-9a-f]{64}$'
          AND d.receipt#>>'{document,boot_id}' = d.boot::text
          AND d.receipt#>>'{document,standing_job}' = NEW.parent_job_id::text
          AND d.receipt#>>'{document,standing_request}' = c.request_id
          AND d.receipt#>>'{document,provider}' = 'openrouter'
          AND d.receipt#>>'{document,outcome}' = 'response'
          AND d.receipt#>>'{document,response_status}' = r.http_status::text
          AND d.receipt#>>'{document,request_sha256}' = c.request_hash
          AND d.receipt#>>'{document,response_sha256}' = r.response_hash
          AND d.receipt#>>'{document,generation_id}' = r.provider_id
      ) THEN
        RAISE EXCEPTION 'recovery parent successful history is incomplete';
      END IF;
    END LOOP;
  END IF;
  RETURN NEW;
END
$guard$;
ALTER FUNCTION public.collection_evaluation_recovery_link_guard_v1() OWNER TO lab_arena_owner;
REVOKE ALL ON FUNCTION public.collection_evaluation_recovery_link_guard_v1()
  FROM PUBLIC, anon, authenticated, service_role, lab_arena_service;

CREATE TRIGGER collection_evaluation_recovery_link_guard
  BEFORE INSERT ON public.collection_evaluation_recovery_links
  FOR EACH ROW EXECUTE FUNCTION public.collection_evaluation_recovery_link_guard_v1();
CREATE TRIGGER collection_evaluation_recovery_links_immutable
  BEFORE UPDATE OR DELETE ON public.collection_evaluation_recovery_links
  FOR EACH ROW EXECUTE FUNCTION public.lab_arena_append_only_v1();

DO $restore$
BEGIN
  IF NOT (SELECT had_create FROM pg_temp.recovery_link_schema_acl) THEN
    REVOKE CREATE ON SCHEMA public FROM lab_arena_owner;
  END IF;
  IF (SELECT nspacl FROM pg_namespace WHERE nspname = 'public')
     IS DISTINCT FROM (SELECT nspacl FROM pg_temp.recovery_link_schema_acl) THEN
    RAISE EXCEPTION 'public schema grants changed while registering recovery links';
  END IF;
END
$restore$;
COMMIT;
