-- Generic job lane, phase 2: additive spec tables, SQL spend caps and usage v2.
--
-- Authority: Gavin, SUBNET desk, December 18 2026, "Approve all six" (design "SN71 generic job lane",
-- items 2 and 3). Item 2: $100 of subnet emissions per spec and $500 a day for all specs together,
-- enforced at register and claim, raisable only by migration. This script enforces them at register;
-- the claim branch is the one-time guard change (item 1, a later migration).
--
-- Nothing here touches a guard, reward, quote, settlement, weight or vault path, and no existing row,
-- table, function or grant changes. Every new table is append-only.
--
-- Caps live in lab_job_spec_caps. The boundary is privileges: no runtime role (lab_arena_service,
-- service_role, anon, authenticated, PUBLIC) holds any privilege on it and no function writes it, so
-- only an owner-member login (the migration login, arena_migrator) can append a row. The insert
-- trigger is a tripwire against an accidental owner write outside a migration, not a security barrier.
-- A higher cap is a new reviewed migration that appends a row; the latest row per kind wins.
--
-- What register enforces: a spec's max spend is at most the per-spec cap, and the max spend that specs
-- registered in one UTC day commit (disabled ones included, so disabling never frees room) is at most
-- the daily cap. That bounds new commitments per day, not spend per day. The claim branch (the
-- one-time guard migration) must enforce actual spend: per spec, settled plus open reservations plus
-- the draw within max_spend_microusd (the sum of slot draw caps may exceed it), and per UTC day across
-- all specs within the daily cap.
BEGIN;
SET LOCAL search_path=pg_catalog;
SET LOCAL lock_timeout='5s';
SET LOCAL statement_timeout='60s';
SELECT pg_advisory_xact_lock(hashtextextended('lab-job-spec-register',0));
CREATE TEMP TABLE spec1020_acl ON COMMIT DROP AS SELECT nspacl,
  has_schema_privilege('lab_arena_owner','public','CREATE') had_create FROM pg_namespace WHERE nspname='public';
GRANT CREATE ON SCHEMA public TO lab_arena_owner;

CREATE TABLE public.lab_job_spec_caps (
 cap_id bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
 kind text NOT NULL CHECK(kind IN ('per_spec','daily')),
 cap_microusd bigint NOT NULL CHECK(cap_microusd>0),
 migration text NOT NULL CHECK(migration ~ '^[0-9]{3,5}$'),
 set_at timestamptz NOT NULL DEFAULT clock_timestamp()
);

CREATE TABLE public.lab_job_specs (
 spec_sha256 text PRIMARY KEY CHECK(spec_sha256 ~ '^sha256:[0-9a-f]{64}$'),
 batch_id text NOT NULL UNIQUE CHECK(batch_id='pool-'||substr(spec_sha256,8)),
 document jsonb NOT NULL CHECK(jsonb_typeof(document)='object'),
 purpose text NOT NULL CHECK(purpose IN ('evaluation','training_generation')),
 use text NOT NULL CHECK(use IN ('evaluation_only','training_eligible')),
 case_pack_sha256 text NOT NULL CHECK(case_pack_sha256 ~ '^sha256:[0-9a-f]{64}$'),
 max_spend_microusd bigint NOT NULL CHECK(max_spend_microusd>0),
 slot_count integer NOT NULL CHECK(slot_count>0),
 expires_at timestamptz NOT NULL,
 signer_public_key_hash text NOT NULL CHECK(signer_public_key_hash ~ '^sha256:[0-9a-f]{64}$'),
 registered_at timestamptz NOT NULL DEFAULT clock_timestamp(),
 -- Path E is evaluation only; Path T (training_generation) is always held to training rights.
 CHECK((purpose='evaluation')=(use='evaluation_only')),
 -- IS NOT DISTINCT FROM: a missing document field fails the check instead of passing as NULL.
 CHECK(document->>'spec_sha256' IS NOT DISTINCT FROM spec_sha256 AND document->>'purpose' IS NOT DISTINCT FROM purpose
       AND document->>'use' IS NOT DISTINCT FROM use
       AND document->>'case_pack_sha256' IS NOT DISTINCT FROM case_pack_sha256
       AND document->>'max_spend_microusd' IS NOT DISTINCT FROM max_spend_microusd::text
       AND document#>>'{signature,public_key_hash}' IS NOT DISTINCT FROM signer_public_key_hash)
);
CREATE INDEX lab_job_specs_registered ON public.lab_job_specs(registered_at);

CREATE TABLE public.lab_job_spec_slots (
 spec_sha256 text NOT NULL REFERENCES public.lab_job_specs,
 slot integer NOT NULL CHECK(slot>=0),
 job_id uuid NOT NULL UNIQUE,
 case_sha256 text NOT NULL CHECK(case_sha256 ~ '^sha256:[0-9a-f]{64}$'),
 arm smallint NOT NULL CHECK(arm>=0),
 repeat smallint NOT NULL CHECK(repeat>=0),
 model text NOT NULL CHECK(length(model) BETWEEN 1 AND 160),
 route text NOT NULL CHECK(length(route) BETWEEN 1 AND 128),
 path text NOT NULL CHECK(path IN ('E','T')),
 draw_cap_microusd bigint NOT NULL CHECK(draw_cap_microusd>0),
 PRIMARY KEY(spec_sha256,slot),
 UNIQUE(spec_sha256,case_sha256,arm,repeat)
);

CREATE TABLE public.lab_job_spec_events (
 event_id bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
 spec_sha256 text NOT NULL REFERENCES public.lab_job_specs,
 event text NOT NULL CHECK(event IN ('disabled','breaker_reset')),
 model text,
 route text,
 reason text NOT NULL CHECK(length(reason) BETWEEN 1 AND 500),
 at timestamptz NOT NULL DEFAULT clock_timestamp(),
 CHECK((event='breaker_reset')=(model IS NOT NULL AND route IS NOT NULL))
);
CREATE INDEX lab_job_spec_events_spec ON public.lab_job_spec_events(spec_sha256,event,at);

-- Provider-reported usage per completed call, beside the v1 sidecar (which keeps being written).
CREATE TABLE public.collection_call_usage_v2 (
 job_id uuid NOT NULL,
 request_id text NOT NULL,
 generation_id text NOT NULL CHECK(length(generation_id) BETWEEN 1 AND 256),
 prompt_tokens integer CHECK(prompt_tokens>=0),
 cached_prompt_tokens integer CHECK(cached_prompt_tokens>=0),
 completion_tokens integer CHECK(completion_tokens>=0),
 reasoning_tokens integer CHECK(reasoning_tokens>=0),
 finish_reason text CHECK(length(finish_reason) BETWEEN 1 AND 64),
 native_finish_reason text CHECK(length(native_finish_reason) BETWEEN 1 AND 128),
 provider_name text CHECK(length(provider_name) BETWEEN 1 AND 128),
 total_cost_microusd bigint CHECK(total_cost_microusd>=0),
 recorded_at timestamptz NOT NULL DEFAULT clock_timestamp(),
 CHECK(cached_prompt_tokens IS NULL OR prompt_tokens IS NULL OR cached_prompt_tokens<=prompt_tokens),
 PRIMARY KEY(job_id,request_id),
 FOREIGN KEY(job_id,request_id) REFERENCES public.collection_call_receipts
);

DO $tables1020$ DECLARE t text; BEGIN
 FOREACH t IN ARRAY ARRAY['lab_job_spec_caps','lab_job_specs','lab_job_spec_slots','lab_job_spec_events',
                          'collection_call_usage_v2'] LOOP
  EXECUTE format('ALTER TABLE public.%I OWNER TO lab_arena_owner',t);
  EXECUTE format('ALTER TABLE public.%I ENABLE ROW LEVEL SECURITY',t);
  EXECUTE format('REVOKE ALL ON public.%I FROM PUBLIC,anon,authenticated,service_role,lab_arena_service',t);
  EXECUTE format('CREATE TRIGGER %I BEFORE UPDATE OR DELETE ON public.%I FOR EACH ROW '
                 'EXECUTE FUNCTION public.lab_arena_append_only_v1()',t||'_append_only',t);
  EXECUTE format('CREATE TRIGGER %I BEFORE TRUNCATE ON public.%I FOR EACH STATEMENT '
                 'EXECUTE FUNCTION public.lab_arena_append_only_v1()',t||'_no_truncate',t);
 END LOOP;
END $tables1020$;

-- A cap row exists only because a migration appended it and named itself in the same transaction.
CREATE FUNCTION public.lab_job_spec_cap_insert_guard_v1() RETURNS trigger
LANGUAGE plpgsql SET search_path=pg_catalog AS $guard1020$
BEGIN
 IF NEW.migration IS DISTINCT FROM current_setting('lab_job_spec.cap_migration',true) THEN
  RAISE EXCEPTION 'lab_job_spec_caps_written_only_by_migration' USING ERRCODE='42501';
 END IF;
 RETURN NEW;
END $guard1020$;
CREATE TRIGGER lab_job_spec_caps_migration_only BEFORE INSERT ON public.lab_job_spec_caps
 FOR EACH ROW EXECUTE FUNCTION public.lab_job_spec_cap_insert_guard_v1();

SET LOCAL lab_job_spec.cap_migration='1020';
INSERT INTO public.lab_job_spec_caps(kind,cap_microusd,migration) VALUES
 ('per_spec',100000000,'1020'),
 ('daily',500000000,'1020');
RESET lab_job_spec.cap_migration;

CREATE FUNCTION public.lab_job_spec_cap_v1(p_kind text) RETURNS bigint
LANGUAGE sql STABLE SECURITY DEFINER SET search_path=pg_catalog AS $cap1020$
 SELECT c.cap_microusd FROM public.lab_job_spec_caps c WHERE c.kind=p_kind ORDER BY c.cap_id DESC LIMIT 1
$cap1020$;

-- The specs registered in this UTC day commit at most the daily cap between them. A disabled spec keeps
-- its commitment: it may already have spent.
CREATE FUNCTION public.lab_job_spec_day_commitment_v1(p_at timestamptz) RETURNS bigint
LANGUAGE sql STABLE SECURITY DEFINER SET search_path=pg_catalog AS $day1020$
 SELECT coalesce(sum(s.max_spend_microusd),0)::bigint FROM public.lab_job_specs s
 WHERE s.registered_at>=date_trunc('day',p_at AT TIME ZONE 'UTC') AT TIME ZONE 'UTC'
   AND s.registered_at<(date_trunc('day',p_at AT TIME ZONE 'UTC')+interval '1 day') AT TIME ZONE 'UTC'
$day1020$;

-- The gateway verifies the Arena signature and the pack in Python (lab_arena.lab_job_spec) and then
-- calls this. It refuses anything over the caps, binds every slot to its arm, and never edits a row.
CREATE FUNCTION public.lab_job_spec_register_v1(p_document jsonb,p_slots jsonb) RETURNS jsonb
LANGUAGE plpgsql SECURITY DEFINER SET search_path=pg_catalog AS $register1020$
DECLARE
 spec_hash text; spend bigint; expires timestamptz; arms jsonb; arm jsonb; slot jsonb; slot_count integer;
 existing jsonb; index integer:=0; per_spec bigint; daily bigint;
BEGIN
 -- The lock serializes the daily sum only if each statement takes a fresh snapshot.
 IF current_setting('transaction_isolation')<>'read committed' THEN
  RAISE EXCEPTION 'lab_job_spec_register_needs_read_committed';
 END IF;
 PERFORM pg_advisory_xact_lock(hashtextextended('lab-job-spec-register',0));
 per_spec:=public.lab_job_spec_cap_v1('per_spec');
 daily:=public.lab_job_spec_cap_v1('daily');
 IF per_spec IS NULL OR daily IS NULL THEN RAISE EXCEPTION 'lab_job_spec_caps_missing'; END IF;
 -- Every test is NULL-safe: a missing field refuses rather than reading as NULL (not true).
 IF jsonb_typeof(p_document) IS DISTINCT FROM 'object' OR jsonb_typeof(p_slots) IS DISTINCT FROM 'array'
    OR p_document->>'schema' IS DISTINCT FROM 'leadpoet.lab_job_spec.v1'
    OR coalesce(p_document->>'spec_sha256','') !~ '^sha256:[0-9a-f]{64}$'
    OR jsonb_typeof(p_document->'signature') IS DISTINCT FROM 'object'
    OR jsonb_typeof(p_document->'max_spend_microusd') IS DISTINCT FROM 'number'
    OR coalesce(p_document->>'max_spend_microusd','') !~ '^[1-9][0-9]{0,17}$'
    OR jsonb_typeof(p_document->'arms') IS DISTINCT FROM 'array'
    OR coalesce(jsonb_array_length(p_document->'arms') BETWEEN 1 AND 16, false) IS NOT TRUE
    OR coalesce(p_document->>'purpose','') NOT IN ('evaluation','training_generation')
    OR EXISTS(SELECT FROM jsonb_array_elements(CASE WHEN jsonb_typeof(p_document->'arms')='array'
                                                    THEN p_document->'arms' ELSE '[]'::jsonb END) a
              WHERE jsonb_typeof(a.value) IS DISTINCT FROM 'object'
                 OR a.value->>'path' IS DISTINCT FROM CASE p_document->>'purpose' WHEN 'evaluation' THEN 'E' ELSE 'T' END
                 OR coalesce(a.value->>'model','')='' OR coalesce(a.value->>'route','')=''
                 OR coalesce(a.value->>'slot_cap_microusd','') !~ '^[1-9][0-9]{0,17}$')
    OR coalesce(p_document->>'expires_at','') !~ '^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z$'
 THEN RAISE EXCEPTION 'lab_job_spec_document_invalid'; END IF;
 spec_hash:=p_document->>'spec_sha256';
 SELECT document INTO existing FROM public.lab_job_specs WHERE spec_sha256=spec_hash;
 IF FOUND THEN
  IF existing<>p_document THEN RAISE EXCEPTION 'lab_job_spec_conflict'; END IF;
  RETURN jsonb_build_object('status','already_registered','spec_sha256',spec_hash,
                            'batch_id','pool-'||substr(spec_hash,8));
 END IF;
 spend:=(p_document->>'max_spend_microusd')::bigint;
 IF spend>per_spec THEN
  RAISE EXCEPTION 'lab_job_spec_over_per_spec_cap';
 END IF;
 IF public.lab_job_spec_day_commitment_v1(clock_timestamp())+spend>daily THEN
  RAISE EXCEPTION 'lab_job_spec_over_daily_cap';
 END IF;
 expires:=(p_document->>'expires_at')::timestamptz;
 IF expires<=clock_timestamp() THEN RAISE EXCEPTION 'lab_job_spec_expired'; END IF;
 slot_count:=jsonb_array_length(p_slots);
 IF slot_count=0 OR slot_count>100000 THEN RAISE EXCEPTION 'lab_job_spec_slots_invalid'; END IF;
 arms:=p_document->'arms';
 INSERT INTO public.lab_job_specs(spec_sha256,batch_id,document,purpose,use,case_pack_sha256,max_spend_microusd,
                                  slot_count,expires_at,signer_public_key_hash)
 VALUES(spec_hash,'pool-'||substr(spec_hash,8),p_document,p_document->>'purpose',p_document->>'use',
        p_document->>'case_pack_sha256',spend,slot_count,expires,p_document#>>'{signature,public_key_hash}');
 FOR slot IN SELECT value FROM jsonb_array_elements(p_slots) LOOP
  -- Text shape first, casts only after it passes (CASE fixes the evaluation order; the parentheses
  -- keep PL/pgSQL from ending the IF condition at the CASE's own THEN).
  IF (CASE WHEN jsonb_typeof(slot) IS DISTINCT FROM 'object'
            OR coalesce(slot->>'slot','') !~ '^[0-9]{1,6}$' OR coalesce(slot->>'arm','') !~ '^[0-9]{1,2}$'
            OR coalesce(slot->>'repeat','') !~ '^[0-9]{1,2}$'
            OR coalesce(slot->>'case_sha256','') !~ '^sha256:[0-9a-f]{64}$'
            OR coalesce(slot->>'job_id','') !~ '^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$'
            OR coalesce(slot->>'draw_cap_microusd','') !~ '^[1-9][0-9]{0,17}$' THEN true
          ELSE (slot->>'slot')::integer<>index OR (slot->>'arm')::integer>=jsonb_array_length(arms) END)
  THEN RAISE EXCEPTION 'lab_job_spec_slots_invalid'; END IF;
  arm:=arms->((slot->>'arm')::integer);
  IF (slot->>'draw_cap_microusd')::bigint<>(arm->>'slot_cap_microusd')::bigint
     OR (slot->>'draw_cap_microusd')::bigint>spend
  THEN RAISE EXCEPTION 'lab_job_spec_slot_cap_invalid'; END IF;
  INSERT INTO public.lab_job_spec_slots(spec_sha256,slot,job_id,case_sha256,arm,repeat,model,route,path,draw_cap_microusd)
  VALUES(spec_hash,index,(slot->>'job_id')::uuid,slot->>'case_sha256',(slot->>'arm')::smallint,
         (slot->>'repeat')::smallint,arm->>'model',arm->>'route',arm->>'path',(slot->>'draw_cap_microusd')::bigint);
  index:=index+1;
 END LOOP;
 RETURN jsonb_build_object('status','registered','spec_sha256',spec_hash,'batch_id','pool-'||substr(spec_hash,8),
                           'slots',slot_count);
END $register1020$;

CREATE FUNCTION public.lab_job_spec_disable_v1(p_spec text,p_reason text) RETURNS jsonb
LANGUAGE plpgsql SECURITY DEFINER SET search_path=pg_catalog AS $disable1020$
BEGIN
 IF NOT EXISTS(SELECT FROM public.lab_job_specs WHERE spec_sha256=p_spec) THEN
  RAISE EXCEPTION 'lab_job_spec_unknown';
 END IF;
 IF NOT EXISTS(SELECT FROM public.lab_job_spec_events WHERE spec_sha256=p_spec AND event='disabled') THEN
  INSERT INTO public.lab_job_spec_events(spec_sha256,event,reason) VALUES(p_spec,'disabled',p_reason);
 END IF;
 RETURN jsonb_build_object('status','disabled','spec_sha256',p_spec);
END $disable1020$;

-- Clears a breaker that reported review for one (spec, model, route), by appending an event.
CREATE FUNCTION public.lab_job_spec_breaker_reset_v1(p_spec text,p_model text,p_route text,p_reason text)
RETURNS jsonb LANGUAGE plpgsql SECURITY DEFINER SET search_path=pg_catalog AS $reset1020$
BEGIN
 IF NOT EXISTS(SELECT FROM public.lab_job_spec_slots WHERE spec_sha256=p_spec AND model=p_model AND route=p_route) THEN
  RAISE EXCEPTION 'lab_job_spec_route_unknown';
 END IF;
 INSERT INTO public.lab_job_spec_events(spec_sha256,event,model,route,reason) VALUES(p_spec,'breaker_reset',p_model,p_route,p_reason);
 RETURN jsonb_build_object('status','reset','spec_sha256',p_spec,'model',p_model,'route',p_route);
END $reset1020$;

CREATE FUNCTION public.lab_job_spec_state_v1(p_spec text) RETURNS jsonb
LANGUAGE sql STABLE SECURITY DEFINER SET search_path=pg_catalog AS $state1020$
 SELECT jsonb_build_object(
  'spec_sha256',s.spec_sha256,'batch_id',s.batch_id,'slot_count',s.slot_count,
  'max_spend_microusd',s.max_spend_microusd,'expires_at',s.expires_at,
  'enabled',s.expires_at>clock_timestamp()
            AND NOT EXISTS(SELECT FROM public.lab_job_spec_events e WHERE e.spec_sha256=s.spec_sha256 AND e.event='disabled'),
  'per_spec_cap_microusd',public.lab_job_spec_cap_v1('per_spec'),
  'daily_cap_microusd',public.lab_job_spec_cap_v1('daily'))
 FROM public.lab_job_specs s WHERE s.spec_sha256=p_spec
$state1020$;

-- Only the job's lease holder records usage, once, for its own completed OpenRouter call; the
-- generation id must be the receipt's provider id. total_cost_microusd is the /generation readback as
-- the provider reported it; the receipt's cost_microusd (reconciled by 746) stays the billing source.
CREATE FUNCTION public.collection_record_call_usage_v2(p_job uuid,p_lease text,p_request text,p_usage jsonb)
RETURNS jsonb LANGUAGE plpgsql SECURITY DEFINER SET search_path=pg_catalog AS $usage1020$
DECLARE
 row_v2 public.collection_call_usage_v2;
BEGIN
 IF NOT EXISTS(SELECT 1 FROM public.collection_jobs WHERE job_id=p_job AND lease_token_hash=p_lease)
 THEN RAISE EXCEPTION 'invalid_collection_lease'; END IF;
 IF jsonb_typeof(p_usage) IS DISTINCT FROM 'object' OR EXISTS(SELECT FROM jsonb_object_keys(p_usage) k WHERE k NOT IN (
   'generation_id','prompt_tokens','cached_prompt_tokens','completion_tokens','reasoning_tokens',
   'finish_reason','native_finish_reason','provider_name','total_cost_microusd'))
 THEN RAISE EXCEPTION 'collection_usage_invalid'; END IF;
 IF EXISTS(SELECT FROM jsonb_each(p_usage) e WHERE CASE
      WHEN e.key IN ('prompt_tokens','cached_prompt_tokens','completion_tokens','reasoning_tokens')
        THEN jsonb_typeof(e.value)<>'null' AND (jsonb_typeof(e.value)<>'number' OR e.value::text !~ '^[0-9]{1,9}$')
      WHEN e.key='total_cost_microusd'
        THEN jsonb_typeof(e.value)<>'null' AND (jsonb_typeof(e.value)<>'number' OR e.value::text !~ '^[0-9]{1,15}$')
      ELSE jsonb_typeof(e.value) NOT IN ('string','null') END)
    OR jsonb_typeof(p_usage->'generation_id') IS DISTINCT FROM 'string'
 THEN RAISE EXCEPTION 'collection_usage_invalid'; END IF;
 IF NOT EXISTS(SELECT 1 FROM public.collection_calls c JOIN public.collection_call_receipts r USING(job_id,request_id)
   WHERE c.job_id=p_job AND c.request_id=p_request AND c.provider='openrouter' AND r.http_status BETWEEN 200 AND 299
     AND r.provider_id=p_usage->>'generation_id')
 THEN RAISE EXCEPTION 'collection_usage_without_completed_call'; END IF;
 row_v2:=jsonb_populate_record(NULL::public.collection_call_usage_v2,
   p_usage||jsonb_build_object('job_id',p_job,'request_id',p_request));
 INSERT INTO public.collection_call_usage_v2(job_id,request_id,generation_id,prompt_tokens,cached_prompt_tokens,
   completion_tokens,reasoning_tokens,finish_reason,native_finish_reason,provider_name,total_cost_microusd)
 VALUES(p_job,p_request,row_v2.generation_id,row_v2.prompt_tokens,row_v2.cached_prompt_tokens,row_v2.completion_tokens,
   row_v2.reasoning_tokens,row_v2.finish_reason,row_v2.native_finish_reason,row_v2.provider_name,row_v2.total_cost_microusd)
 ON CONFLICT DO NOTHING;
 IF NOT EXISTS(SELECT 1 FROM public.collection_call_usage_v2 u WHERE u.job_id=p_job AND u.request_id=p_request
   AND (u.generation_id,u.prompt_tokens,u.cached_prompt_tokens,u.completion_tokens,u.reasoning_tokens,u.finish_reason,
        u.native_finish_reason,u.provider_name,u.total_cost_microusd)
   IS NOT DISTINCT FROM (row_v2.generation_id,row_v2.prompt_tokens,row_v2.cached_prompt_tokens,row_v2.completion_tokens,
        row_v2.reasoning_tokens,row_v2.finish_reason,row_v2.native_finish_reason,row_v2.provider_name,
        row_v2.total_cost_microusd))
 THEN RAISE EXCEPTION 'collection_usage_conflict'; END IF;
 RETURN jsonb_build_object('status','recorded');
END $usage1020$;

DO $functions1020$ DECLARE f regprocedure; t regclass; grantee text; functions regprocedure[];
 tables regclass[]:=ARRAY['public.lab_job_spec_caps','public.lab_job_specs','public.lab_job_spec_slots',
                          'public.lab_job_spec_events','public.collection_call_usage_v2']::regclass[];
BEGIN
 functions:=ARRAY[
  'public.lab_job_spec_cap_insert_guard_v1()'::regprocedure,
  'public.lab_job_spec_cap_v1(text)'::regprocedure,
  'public.lab_job_spec_day_commitment_v1(timestamptz)'::regprocedure,
  'public.lab_job_spec_register_v1(jsonb,jsonb)'::regprocedure,
  'public.lab_job_spec_disable_v1(text,text)'::regprocedure,
  'public.lab_job_spec_breaker_reset_v1(text,text,text,text)'::regprocedure,
  'public.lab_job_spec_state_v1(text)'::regprocedure,
  'public.collection_record_call_usage_v2(uuid,text,text,jsonb)'::regprocedure];
 FOREACH f IN ARRAY functions LOOP EXECUTE format('ALTER FUNCTION %s OWNER TO lab_arena_owner',f); END LOOP;
 -- Supabase and RDS default privileges differ: strip every non-owner grant, as 801 does.
 FOR grantee IN
  SELECT DISTINCT CASE WHEN a.grantee=0 THEN 'PUBLIC' ELSE quote_ident(pg_get_userbyid(a.grantee)) END
  FROM pg_class c, aclexplode(coalesce(c.relacl,acldefault('r',c.relowner))) a
  WHERE c.oid=ANY(tables) AND a.grantee<>c.relowner
 LOOP
  FOREACH t IN ARRAY tables LOOP EXECUTE format('REVOKE ALL ON TABLE %s FROM %s',t,grantee); END LOOP;
 END LOOP;
 IF EXISTS(SELECT FROM pg_class c, aclexplode(c.relacl) a WHERE c.oid=ANY(tables) AND a.grantee<>c.relowner)
 THEN RAISE EXCEPTION '1020 table privileges differ'; END IF;
 FOREACH f IN ARRAY functions LOOP
  FOR grantee IN
   SELECT DISTINCT CASE WHEN a.grantee=0 THEN 'PUBLIC' ELSE quote_ident(pg_get_userbyid(a.grantee)) END
   FROM pg_proc p, aclexplode(coalesce(p.proacl,acldefault('f',p.proowner))) a
   WHERE p.oid=f AND a.grantee<>p.proowner
  LOOP EXECUTE format('REVOKE ALL ON FUNCTION %s FROM %s',f,grantee); END LOOP;
  IF f<>'public.lab_job_spec_cap_insert_guard_v1()'::regprocedure THEN
   EXECUTE format('GRANT EXECUTE ON FUNCTION %s TO lab_arena_service',f);
   IF (SELECT proacl::text FROM pg_proc WHERE oid=f)
      IS DISTINCT FROM '{lab_arena_owner=X/lab_arena_owner,lab_arena_service=X/lab_arena_owner}'
   THEN RAISE EXCEPTION '1020 function privileges differ: %',f; END IF;
  ELSIF EXISTS(SELECT FROM pg_proc p, aclexplode(coalesce(p.proacl,acldefault('f',p.proowner))) a
               WHERE p.oid=f AND a.grantee<>p.proowner)
  THEN RAISE EXCEPTION '1020 trigger function privileges differ'; END IF;
 END LOOP;
 IF NOT (SELECT had_create FROM pg_temp.spec1020_acl) THEN REVOKE CREATE ON SCHEMA public FROM lab_arena_owner; END IF;
 IF (SELECT nspacl FROM pg_namespace WHERE nspname='public') IS DISTINCT FROM (SELECT nspacl FROM pg_temp.spec1020_acl)
 THEN RAISE EXCEPTION '1020 schema privileges changed'; END IF;
END $functions1020$;
NOTIFY pgrst,'reload schema';
COMMIT;
