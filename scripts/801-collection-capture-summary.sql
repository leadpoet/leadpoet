-- Leadpoet's admin Data capture tab reads collection activity (experiments,
-- standing pools and batches) as daily aggregates only. The existing NOLOGIN
-- capture reader gains EXECUTE on one more SECURITY DEFINER function and no
-- table privileges. It returns no hotkeys, keys, credentials, prompts, bodies,
-- model output or scenario text: scenarios appear only as truncated SHA-256
-- digests so the site can count distinct ones. No stored row, table ACL,
-- existing function or existing role changes.
--
-- One row per collection day and batch, for days on or after p_since (clamped
-- to the last 45 days). A job is one agent trajectory on one scenario. Calls
-- count the provider requests the broker admitted (collection_calls); a call is
-- completed when its receipt holds a 2xx status. Judge calls are excluded from
-- model and tool calls. Spend is the provider-reported receipt cost; a column
-- is NULL while any of its admitted calls lacks a costed receipt, so a partial
-- sum is never presented as the total.
--
-- Reasoning: the broker records each completed OpenRouter call's reported
-- completion and reasoning tokens in collection_call_usage, an append-only
-- sidecar of the receipt, through collection_record_call_usage_v1. A call
-- "with reasoning" reported more than zero reasoning tokens. Reasoning counts
-- are NULL while any completed model call has no recorded reasoning usage, so
-- days before this script, and calls whose provider omitted usage, stay
-- unknown rather than zero.
BEGIN;
SET LOCAL lock_timeout='5s';
SET LOCAL statement_timeout='60s';
DO $capture_reader_guard801$
BEGIN
  PERFORM pg_catalog.pg_advisory_xact_lock(
    pg_catalog.hashtextextended('leadpoet.lab-arena-roles.v1', 0));
  IF NOT EXISTS (SELECT 1 FROM pg_catalog.pg_roles WHERE rolname='leadpoet_capture_reader')
     OR EXISTS (SELECT 1 FROM pg_catalog.pg_roles WHERE rolname='leadpoet_capture_reader'
       AND (rolcanlogin OR rolsuper OR rolbypassrls OR rolreplication OR rolcreatedb
            OR rolcreaterole OR rolinherit))
     OR EXISTS (SELECT 1 FROM pg_catalog.pg_auth_members m
       WHERE m.member='leadpoet_capture_reader'::regrole) THEN
    RAISE EXCEPTION 'capture reader801 role attributes differ' USING ERRCODE='55000';
  END IF;
END;
$capture_reader_guard801$;
CREATE TEMP TABLE capture_reader801_schema ON COMMIT DROP AS
  SELECT nspacl, pg_catalog.has_schema_privilege('lab_arena_owner','public','CREATE') AS had_create
  FROM pg_catalog.pg_namespace WHERE nspname='public';
GRANT CREATE ON SCHEMA public TO lab_arena_owner;

CREATE TABLE IF NOT EXISTS public.collection_call_usage (
 job_id uuid NOT NULL,
 request_id text NOT NULL,
 completion_tokens integer CHECK(completion_tokens >= 0),
 reasoning_tokens integer CHECK(reasoning_tokens >= 0),
 recorded_at timestamptz NOT NULL DEFAULT clock_timestamp(),
 CHECK(completion_tokens IS NOT NULL OR reasoning_tokens IS NOT NULL),
 PRIMARY KEY(job_id,request_id),
 FOREIGN KEY(job_id,request_id) REFERENCES public.collection_call_receipts
);
ALTER TABLE public.collection_call_usage OWNER TO lab_arena_owner;
ALTER TABLE public.collection_call_usage ENABLE ROW LEVEL SECURITY;
REVOKE ALL ON public.collection_call_usage FROM PUBLIC,anon,authenticated,service_role,lab_arena_service;
CREATE OR REPLACE TRIGGER collection_call_usage_immutable BEFORE UPDATE OR DELETE ON public.collection_call_usage
 FOR EACH ROW EXECUTE FUNCTION public.lab_arena_append_only_v1();

-- Only the job's lease holder records usage, once, for its own completed OpenRouter call.
CREATE OR REPLACE FUNCTION public.collection_record_call_usage_v1(
  p_job uuid, p_lease text, p_request text, p_completion_tokens integer, p_reasoning_tokens integer)
 RETURNS jsonb LANGUAGE plpgsql SECURITY DEFINER SET search_path=pg_catalog AS $usage801$
BEGIN
 IF NOT EXISTS(SELECT 1 FROM public.collection_jobs WHERE job_id=p_job AND lease_token_hash=p_lease)
 THEN RAISE EXCEPTION 'invalid_collection_lease'; END IF;
 IF NOT EXISTS(SELECT 1 FROM public.collection_calls c JOIN public.collection_call_receipts r USING(job_id,request_id)
   WHERE c.job_id=p_job AND c.request_id=p_request AND c.provider='openrouter' AND r.http_status BETWEEN 200 AND 299)
 THEN RAISE EXCEPTION 'collection_usage_without_completed_call'; END IF;
 INSERT INTO public.collection_call_usage(job_id,request_id,completion_tokens,reasoning_tokens)
 VALUES(p_job,p_request,p_completion_tokens,p_reasoning_tokens) ON CONFLICT DO NOTHING;
 IF NOT EXISTS(SELECT 1 FROM public.collection_call_usage WHERE job_id=p_job AND request_id=p_request
   AND completion_tokens IS NOT DISTINCT FROM p_completion_tokens AND reasoning_tokens IS NOT DISTINCT FROM p_reasoning_tokens)
 THEN RAISE EXCEPTION 'collection_usage_conflict'; END IF;
 RETURN jsonb_build_object('status','recorded');
END $usage801$;
ALTER FUNCTION public.collection_record_call_usage_v1(uuid,text,text,integer,integer) OWNER TO lab_arena_owner;
-- Supabase and RDS can have different default table/function grants. Restrict
-- these two new objects before granting the service its one intended RPC.
DO $usage_defaults801$
DECLARE grantee text;
BEGIN
  FOR grantee IN
    SELECT DISTINCT CASE WHEN a.grantee=0 THEN 'PUBLIC' ELSE quote_ident(pg_get_userbyid(a.grantee)) END
    FROM pg_catalog.pg_class c, aclexplode(coalesce(c.relacl,acldefault('r',c.relowner))) a
    WHERE c.oid='public.collection_call_usage'::regclass AND a.grantee<>c.relowner
  LOOP
    EXECUTE format('REVOKE ALL ON TABLE public.collection_call_usage FROM %s', grantee);
  END LOOP;
  FOR grantee IN
    SELECT DISTINCT CASE WHEN a.grantee=0 THEN 'PUBLIC' ELSE quote_ident(pg_get_userbyid(a.grantee)) END
    FROM pg_catalog.pg_proc p, aclexplode(coalesce(p.proacl,acldefault('f',p.proowner))) a
    WHERE p.oid='public.collection_record_call_usage_v1(uuid,text,text,integer,integer)'::regprocedure
      AND a.grantee<>p.proowner
  LOOP
    EXECUTE format('REVOKE ALL ON FUNCTION public.collection_record_call_usage_v1(uuid,text,text,integer,integer) FROM %s', grantee);
  END LOOP;
END;
$usage_defaults801$;
GRANT EXECUTE ON FUNCTION public.collection_record_call_usage_v1(uuid,text,text,integer,integer) TO lab_arena_service;
DO $usage_acl801$
BEGIN
  IF (SELECT p.proacl::TEXT FROM pg_catalog.pg_proc p
      WHERE p.oid = 'public.collection_record_call_usage_v1(uuid,text,text,integer,integer)'::regprocedure)
     IS DISTINCT FROM '{lab_arena_owner=X/lab_arena_owner,lab_arena_service=X/lab_arena_owner}'
     OR EXISTS (SELECT 1 FROM pg_catalog.pg_class c, aclexplode(c.relacl) AS a
                WHERE c.oid = 'public.collection_call_usage'::regclass AND a.grantee <> c.relowner) THEN
    RAISE EXCEPTION 'collection usage801 privileges differ' USING ERRCODE='55000';
  END IF;
END;
$usage_acl801$;

CREATE OR REPLACE FUNCTION public.collection_capture_summary_v1(
  p_since DATE, p_after_day DATE DEFAULT NULL, p_after_batch TEXT DEFAULT NULL)
RETURNS TABLE (
  run_day DATE, batch_id TEXT, lane TEXT, mode TEXT,
  jobs INTEGER, finished_jobs INTEGER, accepted_jobs INTEGER,
  scenario_keys TEXT[],
  model_calls INTEGER, completed_model_calls INTEGER, cost_microusd BIGINT,
  reasoning_calls INTEGER, reasoning_tokens BIGINT,
  tool_calls INTEGER, completed_tool_calls INTEGER, tool_cost_microusd BIGINT,
  models JSONB, first_job_at TIMESTAMPTZ, last_activity_at TIMESTAMPTZ)
LANGUAGE sql STABLE SECURITY DEFINER
SET search_path = pg_catalog, public
AS $summary801$
  WITH page AS (
    SELECT DISTINCT j.collection_day, j.batch_id FROM public.collection_jobs j
    WHERE j.collection_day >= GREATEST(p_since, (pg_catalog.now() AT TIME ZONE 'UTC')::date - 45)
      AND ((p_after_day IS NULL AND p_after_batch IS NULL)
           OR (j.collection_day,j.batch_id) > (p_after_day,p_after_batch))
    ORDER BY j.collection_day, j.batch_id
    LIMIT 1000
  ), window_jobs AS (
    SELECT j.job_id, j.batch_id, j.mode, j.collection_day, j.model, j.status,
           j.scenario_id, j.created_at, j.finished_at
    FROM page JOIN public.collection_jobs j USING(collection_day,batch_id)
  ), calls AS (
    SELECT c.job_id, c.provider, c.created_at,
           r.http_status BETWEEN 200 AND 299 AS completed,
           r.cost_microusd, u.reasoning_tokens
    FROM window_jobs w
    JOIN public.collection_calls c ON c.job_id = w.job_id
    LEFT JOIN public.collection_call_receipts r ON r.job_id = c.job_id AND r.request_id = c.request_id
    LEFT JOIN public.collection_call_usage u ON u.job_id = c.job_id AND u.request_id = c.request_id
    WHERE c.provider IN ('openrouter','deepline')
  ), per_job AS (
    SELECT w.*,
      count(c.*) FILTER (WHERE c.provider='openrouter')::INTEGER AS model_calls,
      count(c.*) FILTER (WHERE c.provider='openrouter' AND c.completed)::INTEGER AS completed_model_calls,
      count(c.*) FILTER (WHERE c.provider='openrouter' AND c.cost_microusd IS NULL)::INTEGER AS uncosted_model_calls,
      sum(c.cost_microusd) FILTER (WHERE c.provider='openrouter')::NUMERIC AS cost_microusd,
      count(c.*) FILTER (WHERE c.provider='openrouter' AND c.completed AND c.reasoning_tokens IS NULL)::INTEGER
        AS unknown_reasoning_calls,
      count(c.*) FILTER (WHERE c.provider='openrouter' AND c.completed AND c.reasoning_tokens > 0)::INTEGER
        AS reasoning_calls,
      sum(c.reasoning_tokens) FILTER (WHERE c.provider='openrouter' AND c.completed)::NUMERIC AS reasoning_tokens,
      count(c.*) FILTER (WHERE c.provider='deepline')::INTEGER AS tool_calls,
      count(c.*) FILTER (WHERE c.provider='deepline' AND c.completed)::INTEGER AS completed_tool_calls,
      count(c.*) FILTER (WHERE c.provider='deepline' AND c.cost_microusd IS NULL)::INTEGER AS uncosted_tool_calls,
      sum(c.cost_microusd) FILTER (WHERE c.provider='deepline')::NUMERIC AS tool_cost_microusd,
      max(c.created_at) AS last_call_at
    FROM window_jobs w LEFT JOIN calls c ON c.job_id = w.job_id
    GROUP BY w.job_id, w.batch_id, w.mode, w.collection_day, w.model, w.status, w.scenario_id, w.created_at, w.finished_at
  ), per_model AS (
    SELECT collection_day, batch_id, model,
           count(*)::INTEGER AS jobs, sum(completed_model_calls)::INTEGER AS completed_model_calls,
           CASE WHEN sum(uncosted_model_calls) = 0 THEN COALESCE(sum(cost_microusd), 0) END AS cost_microusd,
           CASE WHEN sum(unknown_reasoning_calls) = 0 THEN COALESCE(sum(reasoning_tokens), 0) END AS reasoning_tokens
    FROM per_job GROUP BY collection_day, batch_id, model
  ), batch_models AS (
    SELECT m.collection_day, m.batch_id, jsonb_agg(jsonb_build_object('model', m.model, 'jobs', m.jobs,
              'completed_model_calls', m.completed_model_calls,
              'cost_microusd', CASE WHEN m.cost_microusd <= 9223372036854775807 THEN m.cost_microusd::BIGINT END,
              'reasoning_tokens', CASE WHEN m.reasoning_tokens <= 9223372036854775807 THEN m.reasoning_tokens::BIGINT END)
            ORDER BY m.completed_model_calls DESC, m.model) AS models
    FROM per_model m GROUP BY m.collection_day, m.batch_id
  )
  SELECT j.collection_day, j.batch_id,
    CASE WHEN j.batch_id ~ '^pool-' THEN 'pool' WHEN j.batch_id ~ '^xp-' THEN 'experiment' ELSE 'batch' END,
    min(j.mode),
    count(*)::INTEGER,
    count(*) FILTER (WHERE j.status <> 'running')::INTEGER,
    count(*) FILTER (WHERE j.status = 'accepted')::INTEGER,
    array_agg(DISTINCT left(encode(extensions.digest(j.scenario_id, 'sha256'), 'hex'), 16)
              ORDER BY left(encode(extensions.digest(j.scenario_id, 'sha256'), 'hex'), 16)),
    sum(j.model_calls)::INTEGER, sum(j.completed_model_calls)::INTEGER,
    CASE WHEN sum(j.uncosted_model_calls) = 0 AND COALESCE(sum(j.cost_microusd), 0) <= 9223372036854775807
         THEN COALESCE(sum(j.cost_microusd), 0)::BIGINT END,
    CASE WHEN sum(j.unknown_reasoning_calls) = 0 THEN sum(j.reasoning_calls)::INTEGER END,
    CASE WHEN sum(j.unknown_reasoning_calls) = 0 AND COALESCE(sum(j.reasoning_tokens), 0) <= 9223372036854775807
         THEN COALESCE(sum(j.reasoning_tokens), 0)::BIGINT END,
    sum(j.tool_calls)::INTEGER, sum(j.completed_tool_calls)::INTEGER,
    CASE WHEN sum(j.uncosted_tool_calls) = 0 AND COALESCE(sum(j.tool_cost_microusd), 0) <= 9223372036854775807
         THEN COALESCE(sum(j.tool_cost_microusd), 0)::BIGINT END,
    m.models,
    min(j.created_at),
    GREATEST(max(j.created_at), max(j.finished_at), max(j.last_call_at))
  FROM per_job j JOIN batch_models m USING (collection_day, batch_id)
  GROUP BY j.collection_day, j.batch_id, m.models
  ORDER BY j.collection_day, j.batch_id;
$summary801$;
ALTER FUNCTION public.collection_capture_summary_v1(DATE,DATE,TEXT) OWNER TO lab_arena_owner;

DO $capture_reader_acl801$
DECLARE
  target CONSTANT REGPROCEDURE := 'public.collection_capture_summary_v1(date,date,text)'::regprocedure;
  grantee TEXT;
BEGIN
  -- Default privileges may name other roles; revoke every non-owner grant.
  FOR grantee IN
    SELECT DISTINCT CASE WHEN a.grantee = 0 THEN 'PUBLIC' ELSE quote_ident(pg_get_userbyid(a.grantee)) END
    FROM pg_catalog.pg_proc p, aclexplode(coalesce(p.proacl, acldefault('f', p.proowner))) AS a
    WHERE p.oid = target AND a.grantee <> p.proowner
  LOOP
    EXECUTE format('REVOKE ALL ON FUNCTION %s FROM %s', target, grantee);
  END LOOP;
  REVOKE ALL ON FUNCTION public.collection_capture_summary_v1(DATE,DATE,TEXT)
    FROM PUBLIC, anon, authenticated, service_role;
  GRANT EXECUTE ON FUNCTION public.collection_capture_summary_v1(DATE,DATE,TEXT) TO leadpoet_capture_reader;
  IF (SELECT jsonb_build_array(pg_get_userbyid(p.proowner), p.proacl::TEXT, p.prosecdef,
        p.provolatile, p.proconfig, l.lanname)
      FROM pg_catalog.pg_proc p JOIN pg_catalog.pg_language l ON l.oid = p.prolang
      WHERE p.oid = target) IS DISTINCT FROM
     '["lab_arena_owner","{lab_arena_owner=X/lab_arena_owner,leadpoet_capture_reader=X/lab_arena_owner}",true,"s",["search_path=pg_catalog, public"],"sql"]'::JSONB THEN
    RAISE EXCEPTION 'capture reader801 function security differs' USING ERRCODE='55000';
  END IF;
  -- The reader reaches Arena and collection data only through the aggregate functions.
  IF EXISTS (SELECT 1 FROM pg_catalog.pg_class c, aclexplode(c.relacl) AS a
             WHERE a.grantee = 'leadpoet_capture_reader'::regrole)
     OR EXISTS (SELECT 1 FROM pg_catalog.pg_attribute att, aclexplode(att.attacl) AS a
                WHERE a.grantee = 'leadpoet_capture_reader'::regrole)
     OR EXISTS (SELECT 1 FROM pg_catalog.pg_proc p, aclexplode(p.proacl) AS a
                WHERE a.grantee = 'leadpoet_capture_reader'::regrole
                  AND p.oid::regprocedure::TEXT NOT IN (
                    'collection_capture_summary_v1(date,date,text)',
                    'lab_arena_capture_summary_v1(text,text)',
                    'lab_arena_capture_summary_v2(text,text)',
                    'lab_arena_capture_summary_v3(text,text)')) THEN
    RAISE EXCEPTION 'capture reader801 holds other privileges' USING ERRCODE='55000';
  END IF;
  IF NOT (SELECT had_create FROM pg_temp.capture_reader801_schema) THEN
    REVOKE CREATE ON SCHEMA public FROM lab_arena_owner;
  END IF;
  IF (SELECT nspacl FROM pg_catalog.pg_namespace WHERE nspname = 'public')
     IS DISTINCT FROM (SELECT nspacl FROM pg_temp.capture_reader801_schema) THEN
    RAISE EXCEPTION 'capture reader801 schema ACL changed' USING ERRCODE='55000';
  END IF;
END;
$capture_reader_acl801$;
NOTIFY pgrst, 'reload schema';
COMMIT;
