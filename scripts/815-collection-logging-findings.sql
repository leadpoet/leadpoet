-- A miner's signed collection terms say input and output logging is off on the
-- OpenRouter key they fund. The collection worker reads, for every call it makes
-- with a miner's key, whether OpenRouter stored that call's prompt and reply
-- (lab_arena/collection_logging.py). This script records a stored call and acts
-- on it:
--
--  * collection_report_logging_v1: the run's lease holder reports one of its
--    own miner-key OpenRouter calls. The finding is saved and every active
--    grant of that miner hotkey is revoked through the existing
--    collection_revoke_v1, so no later call is reserved against any of them.
--  * collection_logging_barred_v1: enrollment asks whether the hotkey, the
--    owner coldkey or the key itself has an open finding, and refuses it.
--
-- A finding holds no prompt, reply, key or credential: only the run, the call,
-- the grant and the key's stored fingerprint. Both tables are append-only. An
-- operator lifts a mistaken finding by inserting one collection_logging_clearances
-- row through the reviewed migration channel; the miner then enrolls again.
--
--  * collection_stored_prompt_guard: no path, the worker's finish or an
--    operator's recovery, marks a run accepted while one of its calls, or its
--    miner hotkey, has an open finding. That covers the miner's other runs
--    still in flight. Reward quotes are not touched: only accepted runs are
--    quoted.
--
-- Existing rewards and grants are preserved. The registration function checks
-- the bar inside its insert transaction. collection_jobs gains
-- one trigger.
BEGIN;
SET LOCAL lock_timeout='5s';
SET LOCAL statement_timeout='60s';
CREATE TEMP TABLE logging815_schema ON COMMIT DROP AS
  SELECT nspacl, pg_catalog.has_schema_privilege('lab_arena_owner','public','CREATE') AS had_create
  FROM pg_catalog.pg_namespace WHERE nspname='public';
GRANT CREATE ON SCHEMA public TO lab_arena_owner;

CREATE TABLE IF NOT EXISTS public.collection_logging_findings (
 job_id uuid NOT NULL,
 request_id text NOT NULL,
 registration_id uuid NOT NULL REFERENCES public.collection_registrations,
 key_id uuid NOT NULL REFERENCES public.collection_keys,
 miner_hotkey text NOT NULL,
 owner_coldkey text NOT NULL,
 fingerprint text NOT NULL CHECK(fingerprint ~ '^sha256:[0-9a-f]{64}$'),
 found_at timestamptz NOT NULL DEFAULT clock_timestamp(),
 PRIMARY KEY(job_id,request_id),
 FOREIGN KEY(job_id,request_id) REFERENCES public.collection_calls
);
CREATE TABLE IF NOT EXISTS public.collection_logging_clearances (
 job_id uuid NOT NULL,
 request_id text NOT NULL,
 reason text NOT NULL CHECK(length(reason) BETWEEN 1 AND 500),
 cleared_at timestamptz NOT NULL DEFAULT clock_timestamp(),
 PRIMARY KEY(job_id,request_id),
 FOREIGN KEY(job_id,request_id) REFERENCES public.collection_logging_findings
);
ALTER TABLE public.collection_logging_findings OWNER TO lab_arena_owner;
ALTER TABLE public.collection_logging_clearances OWNER TO lab_arena_owner;
ALTER TABLE public.collection_logging_findings ENABLE ROW LEVEL SECURITY;
ALTER TABLE public.collection_logging_clearances ENABLE ROW LEVEL SECURITY;
CREATE OR REPLACE TRIGGER collection_logging_findings_immutable BEFORE UPDATE OR DELETE
 ON public.collection_logging_findings FOR EACH ROW EXECUTE FUNCTION public.lab_arena_append_only_v1();
CREATE OR REPLACE TRIGGER collection_logging_clearances_immutable BEFORE UPDATE OR DELETE
 ON public.collection_logging_clearances FOR EACH ROW EXECUTE FUNCTION public.lab_arena_append_only_v1();

-- Only the run's lease holder reports, and only one of that run's own calls
-- made with a miner's OpenRouter key. The miner is the owner of the key that
-- paid for the call. Reporting the same call again changes nothing.
CREATE OR REPLACE FUNCTION public.collection_report_logging_v1(p_job uuid, p_lease text, p_request text, p_generation text)
 RETURNS jsonb LANGUAGE plpgsql SECURITY DEFINER SET search_path=pg_catalog AS $report815$
DECLARE paying public.collection_keys; granted public.collection_registrations; other record;
BEGIN
 IF NOT EXISTS(SELECT 1 FROM public.collection_jobs WHERE job_id=p_job AND lease_token_hash=p_lease)
 THEN RAISE EXCEPTION 'invalid_collection_lease'; END IF;
 -- Registration and acceptance share this lock. A finding takes it exclusively
 -- so both operations observe either the whole ban or the state before it.
 PERFORM pg_advisory_xact_lock(hashtextextended('collection_logging_findings',0));
 SELECT k.* INTO paying FROM public.collection_calls c
 JOIN public.collection_call_receipts r USING(job_id,request_id)
 JOIN public.collection_keys k ON k.key_id=c.key_id
 JOIN public.collection_jobs j ON j.job_id=c.job_id AND j.openrouter_key_id=k.key_id
  AND j.miner_hotkey=k.miner_hotkey AND j.registration_id=k.registration_id
 WHERE c.job_id=p_job AND c.request_id=p_request AND c.provider='openrouter' AND k.provider='openrouter'
  AND r.provider_id=p_generation AND p_generation ~ '^[A-Za-z0-9][A-Za-z0-9._:-]{0,199}$'
  AND r.http_status IN (0,200)
  -- Same indexed uniqueness proof as generation reconciliation (migration 746).
  AND (SELECT count(*) FROM public.collection_call_receipts WHERE provider_id=p_generation)=1;
 IF NOT FOUND THEN RAISE EXCEPTION 'collection_logging_without_miner_call'; END IF;
 SELECT * INTO STRICT granted FROM public.collection_registrations
  WHERE registration_id=paying.registration_id;
 INSERT INTO public.collection_logging_findings(job_id,request_id,registration_id,key_id,miner_hotkey,owner_coldkey,fingerprint)
 VALUES(p_job,p_request,granted.registration_id,paying.key_id,granted.miner_hotkey,granted.owner_coldkey,paying.fingerprint)
 ON CONFLICT DO NOTHING;
 IF NOT FOUND THEN
   -- A late retry after an operator clearance cannot revoke a subsequent grant.
   RETURN jsonb_build_object('status',CASE WHEN EXISTS(SELECT FROM public.collection_logging_clearances
      WHERE job_id=p_job AND request_id=p_request) THEN 'cleared' ELSE 'revoked' END,
      'registration_id',granted.registration_id);
 END IF;
 -- Every active grant of the miner, in one order: a miner who cannot be paid
 -- is not charged through another grant either.
 FOR other IN SELECT registration_id,mode FROM public.collection_registrations
  WHERE miner_hotkey=granted.miner_hotkey AND revoked_at IS NULL ORDER BY registration_id FOR UPDATE LOOP
  PERFORM public.collection_revoke_v1(other.registration_id,granted.miner_hotkey,other.mode);
 END LOOP;
 RETURN jsonb_build_object('status','revoked','registration_id',granted.registration_id);
END $report815$;

-- True while the hotkey, the owner or the key has a finding nobody cleared.
CREATE OR REPLACE FUNCTION public.collection_logging_barred_v1(p_hotkey text, p_owner text, p_fingerprint text)
 RETURNS boolean LANGUAGE sql STABLE SECURITY DEFINER SET search_path=pg_catalog AS $barred815$
 SELECT EXISTS(SELECT 1 FROM public.collection_logging_findings f
  WHERE (f.miner_hotkey=p_hotkey OR f.owner_coldkey=p_owner OR f.fingerprint=p_fingerprint)
  AND NOT EXISTS(SELECT 1 FROM public.collection_logging_clearances c
   WHERE c.job_id=f.job_id AND c.request_id=f.request_id))
$barred815$;

-- Check again within the registration transaction, after taking the shared
-- lock and before any replacement grant is revoked. Preserve every existing
-- consent check and the register RPC's ACL and return contract.
DO $register815$
DECLARE
 fn regprocedure := 'public.collection_register_v1(uuid,text,text,text,jsonb,bigint,jsonb,jsonb)'::regprocedure;
 definition text; prior jsonb;
 marker constant text := ' SELECT * INTO reg FROM public.collection_registrations WHERE registration_id=p_id;';
 guard constant text := $guard$ PERFORM pg_advisory_xact_lock_shared(hashtextextended('collection_logging_findings',0));
 IF public.collection_logging_barred_v1(p_hotkey,p_owner,p_openrouter->>'fingerprint') THEN
   RETURN jsonb_build_object('error','collection_logging_barred');
 END IF;
$guard$;
BEGIN
 SELECT pg_get_functiondef(p.oid),to_jsonb(p)-'prosrc' INTO STRICT definition,prior
 FROM pg_proc p WHERE p.oid=fn AND p.prosecdef AND p.proowner='lab_arena_owner'::regrole;
 IF position(guard || marker IN definition)=0 THEN
   IF cardinality(string_to_array(definition,marker))<>2 THEN RAISE EXCEPTION '815 unexpected register function'; END IF;
   EXECUTE replace(definition,marker,guard || marker);
 END IF;
 IF (SELECT to_jsonb(p)-'prosrc' FROM pg_proc p WHERE p.oid=fn) IS DISTINCT FROM prior THEN
   RAISE EXCEPTION '815 changed registration authority';
 END IF;
END $register815$;

-- Definer rights: whoever updates the run, the findings are read as their owner.
CREATE OR REPLACE FUNCTION public.collection_refuse_stored_prompt_v1() RETURNS trigger
 LANGUAGE plpgsql SECURITY DEFINER SET search_path=pg_catalog AS $guard815$
BEGIN
 IF NEW.status<>'accepted' OR (TG_OP='UPDATE' AND OLD.status IS NOT DISTINCT FROM NEW.status) THEN RETURN NEW; END IF;
 PERFORM pg_advisory_xact_lock_shared(hashtextextended('collection_logging_findings',0));
 IF EXISTS(
   SELECT FROM public.collection_logging_findings f
   WHERE (f.job_id=NEW.job_id OR f.miner_hotkey=NEW.miner_hotkey)
   AND NOT EXISTS(SELECT FROM public.collection_logging_clearances c
     WHERE c.job_id=f.job_id AND c.request_id=f.request_id))
 THEN RAISE EXCEPTION 'collection_prompt_stored'; END IF;
 RETURN NEW;
END $guard815$;
ALTER FUNCTION public.collection_report_logging_v1(uuid,text,text,text) OWNER TO lab_arena_owner;
ALTER FUNCTION public.collection_logging_barred_v1(text,text,text) OWNER TO lab_arena_owner;
ALTER FUNCTION public.collection_refuse_stored_prompt_v1() OWNER TO lab_arena_owner;
CREATE OR REPLACE TRIGGER collection_stored_prompt_guard BEFORE INSERT OR UPDATE OF status ON public.collection_jobs
 FOR EACH ROW EXECUTE FUNCTION public.collection_refuse_stored_prompt_v1();

-- Supabase and RDS can have different default table and function grants.
-- Restrict the new objects before granting the service its two RPCs. Nobody
-- but the owner may call the trigger function.
DO $logging_acl815$
DECLARE
  target text; grantee text; expected text;
  tables CONSTANT text[] := ARRAY['public.collection_logging_findings','public.collection_logging_clearances'];
  functions CONSTANT text[] := ARRAY['public.collection_report_logging_v1(uuid,text,text,text)',
                                     'public.collection_logging_barred_v1(text,text,text)',
                                     'public.collection_refuse_stored_prompt_v1()'];
  rpc CONSTANT text[] := functions[1:2];
BEGIN
  FOREACH target IN ARRAY tables LOOP
    FOR grantee IN
      SELECT DISTINCT CASE WHEN a.grantee=0 THEN 'PUBLIC' ELSE quote_ident(pg_get_userbyid(a.grantee)) END
      FROM pg_catalog.pg_class c, aclexplode(coalesce(c.relacl,acldefault('r',c.relowner))) a
      WHERE c.oid=target::regclass AND a.grantee<>c.relowner
    LOOP
      EXECUTE format('REVOKE ALL ON TABLE %s FROM %s', target, grantee);
    END LOOP;
    IF EXISTS (SELECT 1 FROM pg_catalog.pg_class c, aclexplode(c.relacl) AS a
               WHERE c.oid=target::regclass AND a.grantee<>c.relowner) THEN
      RAISE EXCEPTION 'collection logging815 table privileges differ' USING ERRCODE='55000';
    END IF;
  END LOOP;
  FOREACH target IN ARRAY functions LOOP
    FOR grantee IN
      SELECT DISTINCT CASE WHEN a.grantee=0 THEN 'PUBLIC' ELSE quote_ident(pg_get_userbyid(a.grantee)) END
      FROM pg_catalog.pg_proc p, aclexplode(coalesce(p.proacl,acldefault('f',p.proowner))) a
      WHERE p.oid=target::regprocedure AND a.grantee<>p.proowner
    LOOP
      EXECUTE format('REVOKE ALL ON FUNCTION %s FROM %s', target, grantee);
    END LOOP;
    expected := '{lab_arena_owner=X/lab_arena_owner}';
    IF target=ANY(rpc) THEN
      EXECUTE format('GRANT EXECUTE ON FUNCTION %s TO lab_arena_service', target);
      expected := '{lab_arena_owner=X/lab_arena_owner,lab_arena_service=X/lab_arena_owner}';
    END IF;
    IF (SELECT p.proacl::TEXT FROM pg_catalog.pg_proc p WHERE p.oid=target::regprocedure)
       IS DISTINCT FROM expected THEN
      RAISE EXCEPTION 'collection logging815 function privileges differ' USING ERRCODE='55000';
    END IF;
  END LOOP;
  IF NOT (SELECT had_create FROM pg_temp.logging815_schema) THEN
    REVOKE CREATE ON SCHEMA public FROM lab_arena_owner;
  END IF;
  IF (SELECT nspacl FROM pg_catalog.pg_namespace WHERE nspname='public')
     IS DISTINCT FROM (SELECT nspacl FROM pg_temp.logging815_schema) THEN
    RAISE EXCEPTION 'collection logging815 schema ACL changed' USING ERRCODE='55000';
  END IF;
END;
$logging_acl815$;
NOTIFY pgrst, 'reload schema';
COMMIT;
