-- Evidence only. No current terms are authorized, no service may insert,
-- and this migration never changes funding, payout or provider cost records.
BEGIN;
SET LOCAL lock_timeout='5s';
SET LOCAL statement_timeout='60s';
SET LOCAL search_path=pg_catalog;
CREATE TEMP TABLE acceptance_acl ON COMMIT DROP AS
 SELECT nspacl,has_schema_privilege('lab_arena_owner','public','CREATE') had_create
 FROM pg_namespace WHERE nspname='public';
GRANT CREATE ON SCHEMA public TO lab_arena_owner;

-- Future approved terms require a separate reviewed activation on both sides.
-- The cutover prohibits reinterpreting jobs claimed before that approval.
CREATE TABLE IF NOT EXISTS public.collection_reimbursement_versions (
 terms_sha256 text PRIMARY KEY CHECK(terms_sha256 ~ '^sha256:[a-f0-9]{64}$'),
 effective_at timestamptz NOT NULL DEFAULT clock_timestamp()
);
CREATE TABLE IF NOT EXISTS public.collection_reimbursement_acceptances (
 job_id uuid PRIMARY KEY REFERENCES public.collection_jobs,
 registration_id uuid NOT NULL REFERENCES public.collection_registrations,
 miner_hotkey text NOT NULL,
 provider_key_id uuid NOT NULL REFERENCES public.collection_keys,
 provider text NOT NULL CHECK(provider='openrouter'),
 terms_sha256 text NOT NULL REFERENCES public.collection_reimbursement_versions,
 reward_rate_bps integer NOT NULL CHECK(reward_rate_bps BETWEEN 10000 AND 20000),
 max_reimbursement_microusd bigint NOT NULL CHECK(max_reimbursement_microusd>0),
 agreement_request_id text UNIQUE NOT NULL CHECK(length(agreement_request_id) BETWEEN 1 AND 128),
 agreement_sha256 text UNIQUE NOT NULL CHECK(agreement_sha256 ~ '^sha256:[a-f0-9]{64}$'),
 signed_at bigint NOT NULL CHECK(signed_at>0),
 accepted_at_unix_us bigint NOT NULL
);
DO $tables$
DECLARE t regclass;
BEGIN
 FOREACH t IN ARRAY ARRAY['public.collection_reimbursement_versions'::regclass,
                           'public.collection_reimbursement_acceptances'::regclass] LOOP
  EXECUTE format('ALTER TABLE %s OWNER TO lab_arena_owner',t);
  EXECUTE format('ALTER TABLE %s ENABLE ROW LEVEL SECURITY',t);
  EXECUTE format('REVOKE ALL ON %s FROM PUBLIC,anon,authenticated,service_role,lab_arena_service',t);
  IF NOT EXISTS(SELECT FROM pg_trigger WHERE tgrelid=t AND tgname='reimbursement_no_edits') THEN
   EXECUTE format('CREATE TRIGGER reimbursement_no_edits BEFORE UPDATE OR DELETE OR TRUNCATE ON %s
     FOR EACH STATEMENT EXECUTE FUNCTION public.lab_arena_append_only_v1()',t);
  END IF;
 END LOOP;
END $tables$;

-- The approved verifier must authenticate the exact signed bytes before this
-- write. Lock the same job as reserve_call. The existing native claim holds
-- the full budget at its locked rate; no second reservation or release.
CREATE OR REPLACE FUNCTION public.collection_guard_acceptance_v1()
RETURNS trigger LANGUAGE plpgsql SET search_path=pg_catalog AS $fn$
DECLARE j public.collection_jobs; accepted timestamptz;
BEGIN
 SELECT * INTO STRICT j FROM public.collection_jobs WHERE job_id=NEW.job_id FOR UPDATE;
 PERFORM FROM public.collection_keys k JOIN public.collection_registrations r USING(registration_id)
 WHERE k.key_id=j.openrouter_key_id AND k.provider=NEW.provider AND k.registration_id=j.registration_id
 AND k.miner_hotkey=j.miner_hotkey AND r.miner_hotkey=j.miner_hotkey AND r.mode='live'
 AND k.revoked_at IS NULL AND r.revoked_at IS NULL FOR UPDATE OF k,r;
 IF NOT FOUND THEN RAISE EXCEPTION 'inactive reimbursement grant'; END IF;
 accepted:=clock_timestamp();
 IF j.mode<>'live' OR j.batch_id !~ '^pool-[0-9a-f]{64}$' OR j.status<>'running'
    OR j.lease_expires_at<=accepted OR j.registration_id<>NEW.registration_id
    OR j.miner_hotkey<>NEW.miner_hotkey OR j.openrouter_key_id<>NEW.provider_key_id
    OR j.reward_rate_bps IS DISTINCT FROM NEW.reward_rate_bps
    OR NEW.max_reimbursement_microusd IS NULL OR NEW.max_reimbursement_microusd>ceil(j.budget_microusd::numeric*j.reward_rate_bps/10000)
    OR NEW.signed_at<extract(epoch FROM j.created_at) OR NEW.signed_at>=extract(epoch FROM accepted)
    OR NOT EXISTS(SELECT FROM public.collection_reimbursement_versions v
                  WHERE v.terms_sha256=NEW.terms_sha256 AND v.effective_at<=j.created_at)
    OR EXISTS(SELECT FROM public.collection_calls WHERE job_id=j.job_id)
 THEN RAISE EXCEPTION 'invalid prospective reimbursement binding'; END IF;
 NEW.accepted_at_unix_us:=(extract(epoch FROM accepted)*1000000)::bigint;
 RETURN NEW;
END $fn$;
ALTER FUNCTION public.collection_guard_acceptance_v1() OWNER TO lab_arena_owner;
REVOKE ALL ON FUNCTION public.collection_guard_acceptance_v1()
 FROM PUBLIC,anon,authenticated,service_role,lab_arena_service;
CREATE OR REPLACE TRIGGER reimbursement_before_dispatch BEFORE INSERT
 ON public.collection_reimbursement_acceptances FOR EACH ROW
 EXECUTE FUNCTION public.collection_guard_acceptance_v1();
-- Read the stored evidence only. Signature verification belongs to the
-- admission service, which has no database grant in this migration.
CREATE OR REPLACE FUNCTION public.collection_reimbursement_acceptance_v1(p_job uuid)
RETURNS jsonb LANGUAGE sql STABLE SECURITY INVOKER SET search_path=pg_catalog AS $body$
 SELECT (to_jsonb(a)-'signed_at') || jsonb_build_object(
   'schema','leadpoet.collection.job_reimbursement_acceptance.v1','status','accepted')
 FROM public.collection_reimbursement_acceptances a WHERE a.job_id=p_job
$body$;
ALTER FUNCTION public.collection_reimbursement_acceptance_v1(uuid) OWNER TO lab_arena_owner;
REVOKE ALL ON FUNCTION public.collection_reimbursement_acceptance_v1(uuid)
 FROM PUBLIC,anon,authenticated,service_role,lab_arena_service;
-- Reservation is the earliest dispatch boundary. A failed call still counts.
CREATE OR REPLACE FUNCTION public.collection_reimbursement_job_v1(p_job uuid)
RETURNS jsonb LANGUAGE sql STABLE SECURITY INVOKER SET search_path=pg_catalog AS $body$
 SELECT jsonb_build_object(
   'job_id',j.job_id,'registration_id',j.registration_id,'miner_hotkey',j.miner_hotkey,
   'provider','openrouter','provider_key_id',j.openrouter_key_id,
   'terms_sha256',a.terms_sha256,'reward_rate_bps',j.reward_rate_bps,
   'first_dispatch_at_unix_us',(SELECT (extract(epoch FROM min(c.created_at))*1000000)::bigint
                               FROM public.collection_calls c WHERE c.job_id=j.job_id))
 FROM public.collection_jobs j JOIN public.collection_reimbursement_acceptances a USING(job_id)
 WHERE j.job_id=p_job AND j.registration_id=a.registration_id AND j.openrouter_key_id=a.provider_key_id
   AND NOT EXISTS(SELECT FROM public.collection_calls c WHERE c.job_id=j.job_id
                  AND (c.provider<>'openrouter' OR c.key_id IS DISTINCT FROM a.provider_key_id))
$body$;
ALTER FUNCTION public.collection_reimbursement_job_v1(uuid) OWNER TO lab_arena_owner;
REVOKE ALL ON FUNCTION public.collection_reimbursement_job_v1(uuid)
 FROM PUBLIC,anon,authenticated,service_role,lab_arena_service;

DO $restore$
BEGIN
 IF NOT (SELECT had_create FROM pg_temp.acceptance_acl) THEN REVOKE CREATE ON SCHEMA public FROM lab_arena_owner; END IF;
 IF (SELECT nspacl FROM pg_namespace WHERE nspname='public') IS DISTINCT FROM (SELECT nspacl FROM pg_temp.acceptance_acl)
 THEN RAISE EXCEPTION 'schema privileges changed'; END IF;
END $restore$;
COMMIT;
