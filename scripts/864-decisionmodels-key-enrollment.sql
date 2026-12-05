-- Decision Models miner-key enrollment. This stores encrypted enrollment
-- material only; no provider activation or paid readiness is implied.
-- The provider exposes inference but no API-key ownership or paid-USD proof.
BEGIN;
SET LOCAL lock_timeout='5s';
SET LOCAL statement_timeout='60s';

-- The hosted migration role has the grant option on the public schema, while
-- lab_arena_owner deliberately does not retain CREATE between migrations.
-- Transfer ownership only inside this transaction and restore the exact ACL
-- that was present before the migration. A mismatch fails closed.
CREATE TEMP TABLE collection_decisionmodels_schema_acl ON COMMIT DROP AS
SELECT nspacl,
       has_schema_privilege('lab_arena_owner','public','CREATE') AS had_create
FROM pg_namespace
WHERE nspname='public';

DO $schema_acl_preflight$
BEGIN
 IF (SELECT count(*) FROM pg_temp.collection_decisionmodels_schema_acl) <> 1 THEN
  RAISE EXCEPTION 'Decision Models enrollment could not snapshot public schema ACL'
    USING ERRCODE='55000';
 END IF;
END;
$schema_acl_preflight$;

DO $schema_acl_grant$
BEGIN
 IF NOT (SELECT s.had_create
           FROM pg_temp.collection_decisionmodels_schema_acl AS s) THEN
  GRANT CREATE ON SCHEMA public TO lab_arena_owner;
 END IF;
END;
$schema_acl_grant$;

DO $prereq864$
BEGIN
 IF to_regprocedure('public.lab_arena_append_only_v1()') IS NULL
  OR to_regrole('lab_arena_owner') IS NULL OR to_regrole('lab_arena_service') IS NULL THEN
  RAISE EXCEPTION 'Decision Models enrollment needs the Lab Arena roles and append-only trigger' USING ERRCODE='55000';
 END IF;
END;
$prereq864$;

CREATE TABLE IF NOT EXISTS public.collection_decisionmodels_keys (
  submission_id UUID PRIMARY KEY,
  sequence BIGSERIAL NOT NULL UNIQUE,
  miner_hotkey TEXT NOT NULL CHECK(miner_hotkey ~ '^[1-9A-HJ-NP-Za-km-z]+$' AND length(miner_hotkey) BETWEEN 46 AND 48),
  provider TEXT NOT NULL CHECK(provider='decisionmodels'),
  model TEXT NOT NULL CHECK(model='*' OR model ~ '^[a-z0-9][a-z0-9._-]{0,79}$'),
  region TEXT NOT NULL CHECK(region='eu'),
  task_scope TEXT NOT NULL CHECK(task_scope='live_gtm_research'),
  consent JSONB NOT NULL CHECK(jsonb_typeof(consent)='object'),
  consent_sha256 TEXT NOT NULL UNIQUE CHECK(consent_sha256 ~ '^sha256:[0-9a-f]{64}$'),
  envelope TEXT NOT NULL CHECK(envelope LIKE 'lov1.%' AND length(envelope) BETWEEN 37 AND 4100),
  spend_limit_microusd BIGINT NOT NULL CHECK(spend_limit_microusd BETWEEN 1 AND 10000000000),
  created_at TIMESTAMPTZ NOT NULL DEFAULT clock_timestamp()
);
CREATE INDEX IF NOT EXISTS collection_decisionmodels_keys_hotkey_idx
 ON public.collection_decisionmodels_keys(miner_hotkey,sequence DESC);

CREATE TABLE IF NOT EXISTS public.collection_decisionmodels_revocations (
  submission_id UUID PRIMARY KEY REFERENCES public.collection_decisionmodels_keys(submission_id),
  miner_hotkey TEXT NOT NULL CHECK(miner_hotkey ~ '^[1-9A-HJ-NP-Za-km-z]+$' AND length(miner_hotkey) BETWEEN 46 AND 48),
  reason TEXT NOT NULL CHECK(length(reason) BETWEEN 1 AND 200),
  revoked_at TIMESTAMPTZ NOT NULL DEFAULT clock_timestamp()
);

DO $tables864$
DECLARE t TEXT;
BEGIN
 FOREACH t IN ARRAY ARRAY['collection_decisionmodels_keys','collection_decisionmodels_revocations'] LOOP
  EXECUTE format('ALTER TABLE public.%I OWNER TO lab_arena_owner',t);
  EXECUTE format('ALTER TABLE public.%I ENABLE ROW LEVEL SECURITY',t);
  EXECUTE format('REVOKE ALL ON public.%I FROM PUBLIC,anon,authenticated,service_role,lab_arena_service',t);
  EXECUTE format('DROP TRIGGER IF EXISTS %I ON public.%I',t||'_append_only',t);
  EXECUTE format('CREATE TRIGGER %I BEFORE UPDATE OR DELETE ON public.%I FOR EACH ROW EXECUTE FUNCTION public.lab_arena_append_only_v1()',t||'_append_only',t);
  EXECUTE format('DROP TRIGGER IF EXISTS %I ON public.%I',t||'_no_truncate',t);
  EXECUTE format('CREATE TRIGGER %I BEFORE TRUNCATE ON public.%I FOR EACH STATEMENT EXECUTE FUNCTION public.lab_arena_append_only_v1()',t||'_no_truncate',t);
 END LOOP;
END;
$tables864$;

CREATE OR REPLACE FUNCTION public.collection_decisionmodels_register_v1(
 p_submission_id UUID,p_hotkey TEXT,p_provider TEXT,p_model TEXT,p_region TEXT,
 p_task_scope TEXT,p_consent JSONB,p_consent_sha256 TEXT,p_envelope TEXT,
 p_spend_limit_microusd BIGINT)
RETURNS JSONB LANGUAGE plpgsql SECURITY DEFINER SET search_path=pg_catalog AS $register864$
DECLARE prior public.collection_decisionmodels_keys;
BEGIN
 IF p_provider IS DISTINCT FROM 'decisionmodels' OR p_model IS NULL
    OR (p_model<>'*' AND p_model !~ '^[a-z0-9][a-z0-9._-]{0,79}$') OR p_region IS DISTINCT FROM 'eu'
    OR p_task_scope IS DISTINCT FROM 'live_gtm_research'
    OR p_hotkey IS NULL OR p_hotkey !~ '^[1-9A-HJ-NP-Za-km-z]+$'
    OR length(p_hotkey) NOT BETWEEN 46 AND 48
    OR p_envelope IS NULL OR p_envelope !~ '^lov1\.[A-Za-z0-9_-]+$'
    OR length(p_envelope) NOT BETWEEN 37 AND 4100
    OR p_consent IS NULL OR jsonb_typeof(p_consent->'document') IS DISTINCT FROM 'object'
    OR p_consent->'document'->>'scope' IS DISTINCT FROM 'leadpoet.decisionmodels_key.v1'
    OR p_consent->'document'->>'miner_hotkey' IS DISTINCT FROM p_hotkey
    OR p_consent->'document'->>'provider' IS DISTINCT FROM p_provider
    OR p_consent->'document'->>'model' IS DISTINCT FROM p_model
    OR p_consent->'document'->>'region' IS DISTINCT FROM p_region
    OR p_consent->'document'->>'task_scope' IS DISTINCT FROM p_task_scope
    OR p_consent->'document'->>'opt_in' IS DISTINCT FROM 'true'
    OR p_consent->'document'->>'spend_limit_microusd' IS DISTINCT FROM p_spend_limit_microusd::TEXT
    OR jsonb_typeof(p_consent->'signed_request') IS DISTINCT FROM 'object'
    OR p_consent->'signed_request'->>'schema_version' IS DISTINCT FROM 'leadpoet.lab_arena.signed_request.v1'
    OR p_consent->'signed_request'->>'scope' IS DISTINCT FROM 'lab_arena.collection.decisionmodels_register.v1'
    OR p_consent->'signed_request'->>'hotkey' IS DISTINCT FROM p_hotkey
    OR p_consent->'signed_request'->'body'->>'submission_id' IS DISTINCT FROM p_submission_id::TEXT
    OR (p_consent->'signed_request'->'body') ? 'envelope'
    OR p_consent->'signed_request'->>'body_sha256' IS NULL
    OR p_consent->'signed_request'->>'body_sha256' !~ '^sha256:[0-9a-f]{64}$'
    OR p_consent->'signed_request'->>'request_sha256' IS NULL
    OR p_consent->'signed_request'->>'request_sha256' !~ '^sha256:[0-9a-f]{64}$'
    OR p_consent->'signed_request'->>'signature' IS NULL
    OR p_consent->'signed_request'->>'signature' !~ '^0x[0-9a-f]{128}$'
    OR p_spend_limit_microusd IS NULL OR p_spend_limit_microusd NOT BETWEEN 1 AND 10000000000 THEN
  RAISE EXCEPTION 'decisionmodels enrollment invalid' USING ERRCODE='22023';
 END IF;
 PERFORM pg_advisory_xact_lock(hashtextextended('decisionmodels-enrollment:'||p_submission_id::text,0));
 SELECT * INTO prior FROM public.collection_decisionmodels_keys WHERE submission_id=p_submission_id;
 IF prior.submission_id IS NOT NULL THEN
  IF prior.miner_hotkey=p_hotkey AND prior.consent=p_consent AND prior.consent_sha256=p_consent_sha256
     AND prior.envelope=p_envelope AND prior.spend_limit_microusd=p_spend_limit_microusd THEN
   RETURN jsonb_build_object('status','exists','submission_id',p_submission_id,
     'miner_hotkey',prior.miner_hotkey,'consent_sha256',prior.consent_sha256,
     'spend_limit_microusd',prior.spend_limit_microusd,'created_at',prior.created_at,
     'status_detail',CASE WHEN EXISTS(SELECT 1 FROM public.collection_decisionmodels_revocations r WHERE r.submission_id=p_submission_id) THEN 'revoked' ELSE 'pending_provider_proof' END,
     'reason','provider_paid_usd_and_ownership_proof_required');
  END IF;
  RAISE EXCEPTION 'decisionmodels submission id conflict' USING ERRCODE='23505';
 END IF;
 INSERT INTO public.collection_decisionmodels_keys(
   submission_id,miner_hotkey,provider,model,region,task_scope,consent,consent_sha256,envelope,spend_limit_microusd)
 VALUES(p_submission_id,p_hotkey,p_provider,p_model,p_region,p_task_scope,p_consent,p_consent_sha256,p_envelope,p_spend_limit_microusd);
 RETURN jsonb_build_object('status','registered','submission_id',p_submission_id,'miner_hotkey',p_hotkey,
   'consent_sha256',p_consent_sha256,'spend_limit_microusd',p_spend_limit_microusd,
   'created_at',(SELECT created_at FROM public.collection_decisionmodels_keys WHERE submission_id=p_submission_id),
   'status_detail','pending_provider_proof','reason','provider_paid_usd_and_ownership_proof_required');
END;
$register864$;

CREATE OR REPLACE FUNCTION public.collection_decisionmodels_revoke_v1(p_submission_id UUID,p_hotkey TEXT)
RETURNS JSONB LANGUAGE plpgsql SECURITY DEFINER SET search_path=pg_catalog AS $revoke864$
DECLARE owner TEXT;
BEGIN
 PERFORM pg_advisory_xact_lock(hashtextextended('decisionmodels-enrollment:'||p_submission_id::text,0));
 SELECT miner_hotkey INTO owner FROM public.collection_decisionmodels_keys WHERE submission_id=p_submission_id;
 IF owner IS NULL THEN RETURN jsonb_build_object('status','unknown'); END IF;
 IF owner<>p_hotkey THEN RAISE EXCEPTION 'decisionmodels submission is not owned by hotkey' USING ERRCODE='42501'; END IF;
 INSERT INTO public.collection_decisionmodels_revocations(submission_id,miner_hotkey,reason)
 VALUES(p_submission_id,p_hotkey,'revoked_by_miner') ON CONFLICT DO NOTHING;
 RETURN jsonb_build_object('status','revoked','submission_id',p_submission_id);
END;
$revoke864$;

CREATE OR REPLACE FUNCTION public.collection_decisionmodels_statement_v1(p_hotkey TEXT)
RETURNS JSONB LANGUAGE sql STABLE SECURITY DEFINER SET search_path=pg_catalog AS $statement864$
 SELECT coalesce(jsonb_agg(jsonb_build_object(
   'submission_id',k.submission_id,'miner_hotkey',k.miner_hotkey,'provider',k.provider,
   'model',k.model,'region',k.region,'task_scope',k.task_scope,
   'consent_sha256',k.consent_sha256,'spend_limit_microusd',k.spend_limit_microusd,
   'created_at',k.created_at,'revoked_at',r.revoked_at,
   'status',CASE WHEN r.submission_id IS NULL THEN 'pending_provider_proof' ELSE 'revoked' END,
   'reason',CASE WHEN r.submission_id IS NULL THEN 'provider_paid_usd_and_ownership_proof_required' ELSE r.reason END
 ) ORDER BY k.sequence DESC),'[]'::jsonb)
 FROM public.collection_decisionmodels_keys k
 LEFT JOIN public.collection_decisionmodels_revocations r ON r.submission_id=k.submission_id
 WHERE k.miner_hotkey=p_hotkey;
$statement864$;

ALTER FUNCTION public.collection_decisionmodels_register_v1(UUID,TEXT,TEXT,TEXT,TEXT,TEXT,JSONB,TEXT,TEXT,BIGINT) OWNER TO lab_arena_owner;
ALTER FUNCTION public.collection_decisionmodels_revoke_v1(UUID,TEXT) OWNER TO lab_arena_owner;
ALTER FUNCTION public.collection_decisionmodels_statement_v1(TEXT) OWNER TO lab_arena_owner;
REVOKE ALL ON FUNCTION public.collection_decisionmodels_register_v1(UUID,TEXT,TEXT,TEXT,TEXT,TEXT,JSONB,TEXT,TEXT,BIGINT) FROM PUBLIC,anon,authenticated,service_role;
REVOKE ALL ON FUNCTION public.collection_decisionmodels_revoke_v1(UUID,TEXT) FROM PUBLIC,anon,authenticated,service_role;
REVOKE ALL ON FUNCTION public.collection_decisionmodels_statement_v1(TEXT) FROM PUBLIC,anon,authenticated,service_role;
GRANT EXECUTE ON FUNCTION public.collection_decisionmodels_register_v1(UUID,TEXT,TEXT,TEXT,TEXT,TEXT,JSONB,TEXT,TEXT,BIGINT) TO lab_arena_service;
GRANT EXECUTE ON FUNCTION public.collection_decisionmodels_revoke_v1(UUID,TEXT) TO lab_arena_service;
GRANT EXECUTE ON FUNCTION public.collection_decisionmodels_statement_v1(TEXT) TO lab_arena_service;
ALTER SEQUENCE public.collection_decisionmodels_keys_sequence_seq OWNER TO lab_arena_owner;

DO $schema_acl_restore$
DECLARE
 prior_acl aclitem[];
 prior_had_create BOOLEAN;
 current_acl aclitem[];
BEGIN
 SELECT s.nspacl,s.had_create
   INTO prior_acl,prior_had_create
   FROM pg_temp.collection_decisionmodels_schema_acl AS s;
 IF NOT prior_had_create THEN
  REVOKE CREATE ON SCHEMA public FROM lab_arena_owner;
 END IF;
 SELECT nspacl INTO current_acl
   FROM pg_namespace
  WHERE nspname='public';
 IF current_acl IS DISTINCT FROM prior_acl THEN
  RAISE EXCEPTION 'Decision Models enrollment changed public schema ACL'
    USING ERRCODE='55000';
 END IF;
END;
$schema_acl_restore$;

COMMIT;
