-- Release miner reservations for provider refusals that were never billed.
--
-- A 403 or 429 is refused before generation. OpenRouter keeps no billable
-- generation for it, so the original account's lookup answers 404 and the
-- exact-cost settlement from 746 never runs. The reservation then stays in the
-- miner's unresolved total and signed cap indefinitely. After 24 hours, the
-- original account's 404 settles exactly that refusal at $0 through the same
-- append-only ledger. Every other status, including transport errors and 5xx,
-- keeps its reservation until an exact charge is proved.
BEGIN;
SET LOCAL lock_timeout='5s';
SET LOCAL statement_timeout='60s';
SET LOCAL search_path=pg_catalog;
CREATE TEMP TABLE pre877_acl ON COMMIT DROP AS
 SELECT nspacl,has_schema_privilege('lab_arena_owner','public','CREATE') AS had_create
 FROM pg_namespace WHERE nspname='public';
GRANT CREATE ON SCHEMA public TO lab_arena_owner;

CREATE FUNCTION public.collection_settle_unbilled_refusal_v1(p_job uuid,p_request text,p_generation text,
 p_response_hash text,p_lookup_hash text) RETURNS jsonb
LANGUAGE plpgsql SECURITY DEFINER SET search_path=pg_catalog AS $$
DECLARE j public.collection_jobs; r public.collection_call_receipts; key public.collection_keys; known bigint;
BEGIN
 IF p_lookup_hash IS NULL OR p_lookup_hash !~ '^[0-9a-f]{64}$' THEN
  RAISE EXCEPTION 'invalid generation lookup proof'; END IF;
 -- A concurrent sweep may already have settled this receipt.
 SELECT rc.cost_microusd INTO known FROM public.collection_call_receipts rc
  JOIN public.collection_generation_settlements s USING(job_id,request_id)
  WHERE rc.job_id=p_job AND rc.request_id=p_request AND rc.cost_microusd IS NOT NULL;
 IF FOUND THEN RETURN jsonb_build_object('status','settled','cost_microusd',known); END IF;
 -- Most missing generations are not refusals. Decide those without the claim lock.
 IF NOT EXISTS(SELECT FROM public.collection_call_receipts rc
               JOIN public.collection_calls c USING(job_id,request_id)
               JOIN public.collection_jobs jj ON jj.job_id=c.job_id
               WHERE c.job_id=p_job AND c.request_id=p_request AND c.provider='openrouter'
                 AND rc.cost_microusd IS NULL AND rc.http_status IN (403,429)
                 AND c.created_at<=statement_timestamp()-interval '24 hours'
                 AND jj.network='finney' AND jj.netuid=71 AND jj.status IN ('failed','rejected')) THEN
  RETURN jsonb_build_object('status','unresolved','reason','not_an_aged_refusal'); END IF;
 IF (SELECT count(*) FROM public.collection_call_receipts WHERE provider_id=p_generation)<>1 THEN
  RETURN jsonb_build_object('status','unresolved','reason','ambiguous_generation'); END IF;
 PERFORM pg_advisory_xact_lock(hashtextextended('collection_claim:finney:71',0));
 SELECT * INTO STRICT j FROM public.collection_jobs WHERE job_id=p_job AND status IN ('failed','rejected') FOR UPDATE;
 SELECT * INTO STRICT key FROM public.collection_keys WHERE key_id=j.openrouter_key_id AND registration_id=j.registration_id AND provider='openrouter' FOR UPDATE;
 SELECT rc.* INTO STRICT r FROM public.collection_call_receipts rc JOIN public.collection_calls c USING(job_id,request_id)
 WHERE c.job_id=p_job AND c.request_id=p_request AND c.key_id=key.key_id AND c.provider='openrouter'
   AND c.created_at<=statement_timestamp()-interval '24 hours' FOR UPDATE OF rc;
 IF r.cost_microusd IS NOT NULL THEN
  RETURN jsonb_build_object('status','settled','cost_microusd',r.cost_microusd); END IF;
 IF r.http_status NOT IN (403,429) OR r.provider_id IS NULL OR r.provider_id IS DISTINCT FROM p_generation
    OR r.response_hash IS DISTINCT FROM p_response_hash
    OR (SELECT count(*) FROM public.collection_call_receipts WHERE provider_id=p_generation)<>1 THEN
  RAISE EXCEPTION 'different or ambiguous original refusal'; END IF;
 INSERT INTO public.collection_generation_settlements(job_id,request_id,generation_id,original_response_hash,lookup_hash,cost_microusd)
 VALUES(p_job,p_request,p_generation,p_response_hash,p_lookup_hash,0);
 UPDATE public.collection_call_receipts SET cost_microusd=0 WHERE job_id=p_job AND request_id=p_request;
 RETURN jsonb_build_object('status','settled','cost_microusd',0);
END $$;

DO $$ DECLARE f regprocedure:='public.collection_settle_unbilled_refusal_v1(uuid,text,text,text,text)'::regprocedure; BEGIN
 EXECUTE format('ALTER FUNCTION %s OWNER TO lab_arena_owner',f);
 EXECUTE format('REVOKE ALL ON FUNCTION %s FROM PUBLIC,anon,authenticated,service_role,lab_arena_service',f);
 EXECUTE format('GRANT EXECUTE ON FUNCTION %s TO lab_arena_service',f);
 IF NOT(SELECT had_create FROM pg_temp.pre877_acl) THEN REVOKE CREATE ON SCHEMA public FROM lab_arena_owner; END IF;
 IF (SELECT nspacl FROM pg_namespace WHERE nspname='public') IS DISTINCT FROM (SELECT nspacl FROM pg_temp.pre877_acl)
 THEN RAISE EXCEPTION 'collection schema privileges changed'; END IF;
END $$;
NOTIFY pgrst,'reload schema';
COMMIT;
