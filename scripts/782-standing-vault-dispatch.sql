-- Only a new scoped envelope can use this path. Consume the existing reservation once.
BEGIN;
SET LOCAL search_path=pg_catalog;
SET LOCAL lock_timeout='5s';
SET LOCAL statement_timeout='60s';
CREATE TEMP TABLE vault782_acl ON COMMIT DROP AS
 SELECT nspacl,has_schema_privilege('lab_arena_owner','public','CREATE') had_create
 FROM pg_namespace WHERE nspname='public';
GRANT CREATE ON SCHEMA public TO lab_arena_owner;

-- The reservation and billing receipts are append-only. Attach a single-use marker to their
-- composite key. Keep the monetary values exclusively in the existing accounting rows.
CREATE TABLE public.collection_vault_dispatches (
 job_id uuid NOT NULL, request_id text NOT NULL, boot uuid NOT NULL, receipt jsonb,
 PRIMARY KEY (job_id,request_id),
 FOREIGN KEY (job_id,request_id) REFERENCES public.collection_calls(job_id,request_id)
);
ALTER TABLE public.collection_vault_dispatches OWNER TO lab_arena_owner;
ALTER TABLE public.collection_vault_dispatches ENABLE ROW LEVEL SECURITY;
REVOKE ALL ON public.collection_vault_dispatches FROM PUBLIC,anon,authenticated,service_role,lab_arena_service;

CREATE FUNCTION public.collection_vault_protocol_v1() RETURNS text
 LANGUAGE sql IMMUTABLE SECURITY DEFINER SET search_path=pg_catalog AS $$ SELECT 'native-reservation-v1'::text $$;

CREATE FUNCTION public.collection_consume_vault_call_v1(
 p_job uuid,p_lease text,p_request text,p_hash text,p_envelope_hash text,p_hotkey text,
 p_model text,p_route text,p_minimum bigint,p_boot uuid)
RETURNS jsonb LANGUAGE plpgsql SECURITY DEFINER SET search_path=pg_catalog AS $$
DECLARE j public.collection_jobs; k public.collection_keys; g public.collection_governed_jobs; observe_credit boolean;
BEGIN
 IF p_boot IS NULL OR p_minimum IS NULL OR p_minimum<1 THEN RETURN NULL; END IF;
 SELECT * INTO j FROM public.collection_jobs WHERE job_id=p_job AND mode='live' AND status='running'
   AND miner_hotkey=p_hotkey AND model=p_model AND lease_token_hash=p_lease
   AND lease_expires_at>clock_timestamp() FOR UPDATE;
 IF NOT FOUND THEN RETURN NULL; END IF;
 SELECT * INTO k FROM public.collection_keys WHERE key_id=j.openrouter_key_id AND registration_id=j.registration_id
   AND miner_hotkey=p_hotkey AND provider='openrouter' AND revoked_at IS NULL AND ciphertext_b64 LIKE 'lov1.%'
   AND encode(extensions.digest(convert_to(ciphertext_b64,'UTF8'),'sha256'),'hex')=p_envelope_hash FOR UPDATE;
 IF NOT FOUND OR NOT EXISTS (SELECT 1 FROM public.collection_registrations r WHERE r.registration_id=j.registration_id
   AND r.miner_hotkey=p_hotkey AND r.revoked_at IS NULL AND r.mode='live'
   AND r.consent#>>'{body,task_scope}'='sales_sandbox') THEN RETURN NULL; END IF;
 SELECT * INTO g FROM public.collection_governed_jobs WHERE job_id=p_job AND model=p_model AND route=p_route;
 IF NOT FOUND THEN RETURN NULL; END IF;
 PERFORM 1 FROM public.collection_calls c WHERE c.job_id=p_job AND c.request_id=p_request AND c.key_id=k.key_id AND c.provider='openrouter'
   AND c.request_hash=p_hash AND c.reserved_microusd>=p_minimum
   FOR UPDATE;
 IF NOT FOUND OR EXISTS (SELECT FROM public.collection_call_receipts r WHERE (r.job_id,r.request_id)=(p_job,p_request)) THEN RETURN NULL; END IF;
 SELECT NOT EXISTS(SELECT FROM public.collection_vault_dispatches d WHERE d.job_id=p_job)
   AND coalesce((public.collection_credential_v1(p_job,p_lease,'openrouter')->>'credit_due')::boolean,false)
   INTO observe_credit;
 INSERT INTO public.collection_vault_dispatches(job_id,request_id,boot) VALUES(p_job,p_request,p_boot) ON CONFLICT DO NOTHING;
 IF NOT FOUND THEN RETURN NULL; END IF;
 RETURN jsonb_build_object('authorized',true,'request_hash',p_hash,'boot',p_boot,'observe_credit',observe_credit);
END $$;

CREATE FUNCTION public.collection_vault_readback_v1(p_job uuid,p_request text,p_envelope_hash text,p_boot uuid,p_hash text)
RETURNS boolean LANGUAGE sql STABLE SECURITY DEFINER SET search_path=pg_catalog AS $$
 SELECT EXISTS(SELECT FROM public.collection_vault_dispatches d
 JOIN public.collection_calls c USING(job_id,request_id) JOIN public.collection_keys k ON k.key_id=c.key_id
 JOIN public.collection_registrations r USING(registration_id)
 WHERE d.job_id=p_job AND d.request_id=p_request AND d.boot=p_boot AND c.request_hash=p_hash
 AND r.revoked_at IS NULL AND k.revoked_at IS NULL
 AND encode(extensions.digest(convert_to(k.ciphertext_b64,'UTF8'),'sha256'),'hex')=p_envelope_hash);
$$;

CREATE FUNCTION public.collection_vault_billing_receipt_v1(p_job uuid,p_request text) RETURNS jsonb
 LANGUAGE sql STABLE SECURITY DEFINER SET search_path=pg_catalog AS $$
 SELECT d.receipt FROM public.collection_vault_dispatches d
 JOIN public.collection_calls c USING(job_id,request_id) JOIN public.collection_call_receipts r USING(job_id,request_id)
 JOIN public.collection_keys k ON k.key_id=c.key_id JOIN public.collection_registrations g USING(registration_id)
 WHERE d.job_id=p_job AND d.request_id=p_request AND k.revoked_at IS NULL AND g.revoked_at IS NULL
 AND r.cost_microusd IS NULL AND r.provider_id=d.receipt#>>'{document,generation_id}';
$$;

CREATE FUNCTION public.collection_record_vault_call_v1(p_job uuid,p_lease text,p_request text,
 p_hash text,p_provider_id text,p_cost bigint,p_status integer,p_receipt jsonb)
RETURNS jsonb LANGUAGE plpgsql SECURITY DEFINER SET search_path=pg_catalog AS $$
DECLARE c public.collection_calls; dispatch public.collection_vault_dispatches; result jsonb;
BEGIN
 SELECT * INTO STRICT c FROM public.collection_calls WHERE (job_id,request_id)=(p_job,p_request) FOR UPDATE;
 IF c.provider <> 'openrouter' OR NOT EXISTS (
   SELECT FROM public.collection_keys k WHERE k.key_id=c.key_id AND k.ciphertext_b64 LIKE 'lov1.%'
 ) THEN RAISE EXCEPTION 'standing_vault_wrong_key'; END IF;
 SELECT * INTO dispatch FROM public.collection_vault_dispatches WHERE (job_id,request_id)=(p_job,p_request);
 IF dispatch.boot IS NULL THEN
   IF p_receipt IS NOT NULL OR p_status IS DISTINCT FROM 0 OR p_provider_id IS NOT NULL OR coalesce(p_cost,0)<>0 THEN
     RAISE EXCEPTION 'standing_vault_not_dispatched'; END IF;
   -- This lock and receipt make a subsequent consume impossible. No paid sending path can yet have forwarded.
   p_cost:=0;
 ELSIF p_receipt IS NULL AND (p_status IS DISTINCT FROM 0 OR p_cost IS NOT NULL OR p_provider_id IS NOT NULL) THEN
   RAISE EXCEPTION 'standing_vault_unverified_settlement';
 END IF;
 IF p_receipt IS NOT NULL AND (
   jsonb_typeof(p_receipt)<>'object' OR pg_column_size(p_receipt)>8192
   OR dispatch.boot IS NULL OR p_receipt#>>'{document,boot_id}' IS DISTINCT FROM dispatch.boot::text
   OR p_receipt#>>'{document,standing_job}' IS DISTINCT FROM p_job::text
   OR p_receipt#>>'{document,standing_request}' IS DISTINCT FROM p_request
   OR p_receipt#>>'{document,provider}' IS DISTINCT FROM 'openrouter'
   OR p_receipt#>>'{document,request_sha256}' IS DISTINCT FROM c.request_hash
   OR (p_receipt#>>'{document,outcome}'='response' AND (
       p_receipt#>>'{document,response_sha256}' IS DISTINCT FROM p_hash
       OR p_receipt#>>'{document,response_status}' IS DISTINCT FROM p_status::text))
   OR (p_receipt#>>'{document,generation_id}' IS NOT NULL AND p_receipt#>>'{document,generation_id}' IS DISTINCT FROM p_provider_id)
 ) THEN
   RAISE EXCEPTION 'standing_vault_receipt_mismatch'; END IF;
 result:=public.collection_record_call_v1(p_job,p_lease,p_request,p_hash,p_provider_id,p_cost,p_status);
 IF p_receipt IS NOT NULL THEN
   UPDATE public.collection_vault_dispatches SET receipt=p_receipt WHERE (job_id,request_id)=(p_job,p_request)
   AND (receipt IS NULL OR receipt=p_receipt);
   IF NOT FOUND THEN RAISE EXCEPTION 'standing_vault_receipt_conflict'; END IF;
 END IF;
 RETURN result;
END $$;

DO $migration$
DECLARE fn regprocedure;
BEGIN
 FOREACH fn IN ARRAY ARRAY[
  'public.collection_vault_protocol_v1()'::regprocedure,
  'public.collection_vault_billing_receipt_v1(uuid,text)'::regprocedure,
  'public.collection_vault_readback_v1(uuid,text,text,uuid,text)'::regprocedure,
  'public.collection_consume_vault_call_v1(uuid,text,text,text,text,text,text,text,bigint,uuid)'::regprocedure,
  'public.collection_record_vault_call_v1(uuid,text,text,text,text,bigint,integer,jsonb)'::regprocedure
 ] LOOP
  EXECUTE format('ALTER FUNCTION %s OWNER TO lab_arena_owner',fn);
  EXECUTE format('REVOKE ALL ON FUNCTION %s FROM PUBLIC,anon,authenticated,service_role',fn);
  EXECUTE format('GRANT EXECUTE ON FUNCTION %s TO lab_arena_service',fn);
 END LOOP;
 IF NOT (SELECT had_create FROM vault782_acl) THEN REVOKE CREATE ON SCHEMA public FROM lab_arena_owner; END IF;
 IF (SELECT nspacl FROM pg_namespace WHERE nspname='public') IS DISTINCT FROM (SELECT nspacl FROM vault782_acl)
 THEN RAISE EXCEPTION 'standing_vault_schema_acl_changed'; END IF;
END $migration$;
COMMIT;
