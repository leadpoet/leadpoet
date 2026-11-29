-- Previously issued leases stay unchanged. Only new standing grants need a timely
-- authenticated worker or reservation before they may occupy a full two-hour lane.
BEGIN;
SET LOCAL search_path=pg_catalog;
SET LOCAL lock_timeout='5s';
SET LOCAL statement_timeout='45s';
SELECT pg_advisory_xact_lock(hashtextextended('collection_claim:finney:71',0));
CREATE TEMP TABLE startup_schema_acl ON COMMIT DROP AS
 SELECT nspacl,has_schema_privilege('lab_arena_owner','public','CREATE') had_create
 FROM pg_namespace WHERE nspname='public';
GRANT CREATE ON SCHEMA public TO lab_arena_owner;
ALTER TABLE public.collection_governed_jobs ADD COLUMN startup_expires_at timestamptz;
ALTER TABLE public.collection_governed_jobs ALTER COLUMN startup_expires_at
 SET DEFAULT clock_timestamp()+interval '5 minutes';
CREATE INDEX collection_pending_worker_start ON public.collection_governed_jobs(startup_expires_at)
 WHERE startup_expires_at IS NOT NULL AND finished_epoch IS NULL;

-- Private. Both callers hold the authenticated job row FOR UPDATE. PostgreSQL
-- reevaluates the guarded deadline if a competing transaction changed it.
CREATE FUNCTION public.collection_ack_worker_start_v1(p_job uuid) RETURNS boolean
 LANGUAGE plpgsql SECURITY DEFINER SET search_path=pg_catalog AS $$
BEGIN
 UPDATE public.collection_governed_jobs SET startup_expires_at=NULL
 WHERE job_id=p_job AND finished_epoch IS NULL AND startup_expires_at>clock_timestamp();
 IF FOUND THEN RETURN true; END IF;
 RETURN NOT EXISTS(SELECT FROM public.collection_governed_jobs WHERE job_id=p_job AND startup_expires_at IS NOT NULL);
END $$;

-- Keep the original STABLE credential reader for existing clients and vault
-- verification. The governed worker substitutes this POST at the same call site.
CREATE FUNCTION public.collection_working_credential_v1(p_job uuid,p_token_hash text,p_provider text) RETURNS jsonb
 LANGUAGE plpgsql SECURITY DEFINER SET search_path=pg_catalog AS $$
DECLARE credential jsonb;
BEGIN
 PERFORM FROM public.collection_jobs j WHERE j.job_id=p_job AND j.lease_token_hash=p_token_hash
   AND j.status='running' AND j.lease_expires_at>clock_timestamp() FOR UPDATE;
 IF NOT FOUND THEN RETURN NULL; END IF;
 credential:=public.collection_credential_v1(p_job,p_token_hash,p_provider);
 IF credential IS NULL OR NOT public.collection_ack_worker_start_v1(p_job) THEN RETURN NULL; END IF;
 RETURN credential;
END $$;

CREATE FUNCTION pg_temp.start_patch(f regprocedure,before_sql text,after_sql text) RETURNS void
 LANGUAGE plpgsql AS $$
DECLARE body text; saved jsonb;
BEGIN
 SELECT pg_get_functiondef(p.oid),to_jsonb(p)-'prosrc' INTO STRICT body,saved FROM pg_proc p WHERE p.oid=f AND p.prosecdef AND p.proowner='lab_arena_owner'::regrole;
 IF cardinality(string_to_array(body,before_sql))<>2 THEN RAISE EXCEPTION '787 unexpected predecessor: %',f; END IF;
 EXECUTE replace(body,before_sql,after_sql);
 IF (SELECT to_jsonb(p)-'prosrc' FROM pg_proc p WHERE p.oid=f) IS DISTINCT FROM saved THEN RAISE EXCEPTION '787 changed function authority'; END IF;
END $$;

DO $startup$
DECLARE expiry regprocedure:='public.collection_expire_worker_leases_v1(boolean,bigint)'::regprocedure;
 claim regprocedure:='public.collection_governed_claim_v1(uuid,text,text,text,text,jsonb,jsonb,jsonb,jsonb,text,text,bigint,jsonb)'::regprocedure;
 cred regprocedure:='public.collection_credential_v1(uuid,text,text)'::regprocedure;
 reserve_fn regprocedure:='public.collection_reserve_call_v1(uuid,text,text,text,text,bigint)'::regprocedure;
 marker text;
BEGIN
 marker:='job.lease_expires_at<=clock_timestamp()';
 PERFORM pg_temp.start_patch(claim,marker,marker||' OR EXISTS(SELECT FROM public.collection_governed_jobs g WHERE g.job_id=job.job_id AND g.startup_expires_at<=clock_timestamp())');
 marker:='AND k.revoked_at IS NULL;';
 PERFORM pg_temp.start_patch(cred,marker,$new$AND k.revoked_at IS NULL
 AND NOT EXISTS(SELECT FROM public.collection_governed_jobs g WHERE g.job_id=p_job AND g.startup_expires_at<=statement_timestamp());$new$);
 marker:=' INSERT INTO public.collection_calls(job_id,request_id,provider,key_id,request_hash,reserved_microusd)';
 PERFORM pg_temp.start_patch(reserve_fn,marker,$new$ IF NOT public.collection_ack_worker_start_v1(p_job) THEN RAISE EXCEPTION 'inactive_collection_lease'; END IF;
$new$||marker);
 marker:='WITH expired AS (';
 PERFORM pg_temp.start_patch(expiry,marker,$new$WITH due AS MATERIALIZED (
   SELECT j.job_id FROM public.collection_governed_jobs g JOIN public.collection_jobs j USING(job_id)
   WHERE g.finished_epoch IS NULL AND g.startup_expires_at<=clock_timestamp() AND j.status='running'
     AND NOT EXISTS(SELECT FROM public.collection_calls c WHERE c.job_id=j.job_id)
   FOR UPDATE OF j SKIP LOCKED
 ), abandoned AS (
   UPDATE public.collection_governed_jobs g SET finished_epoch=greatest(g.budget_epoch,
       coalesce(p_epoch,(SELECT max(epoch) FROM public.collection_epoch_capacity),g.budget_epoch))
   FROM due WHERE g.job_id=due.job_id AND g.startup_expires_at<=clock_timestamp() AND g.finished_epoch IS NULL RETURNING g.job_id
 ), expired AS ($new$);
 marker:='AND lease_expires_at<=clock_timestamp() AND (NOT p_pool_only OR batch_id LIKE ''pool-%'')';
 PERFORM pg_temp.start_patch(expiry,marker,'AND ((lease_expires_at<=clock_timestamp() AND (NOT p_pool_only OR batch_id LIKE ''pool-%'')) OR job_id IN (SELECT job_id FROM abandoned))');
 marker:='FROM expired e WHERE a.job_id=e.job_id';
 PERFORM pg_temp.start_patch(expiry,marker,marker||' AND NOT EXISTS(SELECT FROM abandoned b WHERE b.job_id=e.job_id)');
 ALTER FUNCTION public.collection_ack_worker_start_v1(uuid) OWNER TO lab_arena_owner;
 ALTER FUNCTION public.collection_working_credential_v1(uuid,text,text) OWNER TO lab_arena_owner;
 REVOKE ALL ON FUNCTION public.collection_ack_worker_start_v1(uuid),public.collection_working_credential_v1(uuid,text,text)
   FROM PUBLIC,anon,authenticated,service_role,lab_arena_service;
 GRANT EXECUTE ON FUNCTION public.collection_working_credential_v1(uuid,text,text) TO lab_arena_service;
 IF NOT (SELECT had_create FROM pg_temp.startup_schema_acl) THEN REVOKE CREATE ON SCHEMA public FROM lab_arena_owner; END IF;
 IF (SELECT nspacl FROM pg_namespace WHERE nspname='public') IS DISTINCT FROM (SELECT nspacl FROM pg_temp.startup_schema_acl)
 THEN RAISE EXCEPTION '787 changed existing schema privileges'; END IF;
END $startup$;
NOTIFY pgrst,'reload schema';
COMMIT;
