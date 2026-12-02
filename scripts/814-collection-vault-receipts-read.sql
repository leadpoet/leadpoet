-- Let a funding miner read the vault's signed receipts for their own lab calls.
-- Read-only: one function over existing rows, scoped to the signing hotkey.
-- A receipt carries hashes and provider request IDs, never a prompt or a reply.
BEGIN;
SET LOCAL search_path=pg_catalog;
SET LOCAL lock_timeout='5s';
SET LOCAL statement_timeout='60s';
CREATE TEMP TABLE vault814_acl ON COMMIT DROP AS
 SELECT nspacl,has_schema_privilege('lab_arena_owner','public','CREATE') AS had_create
 FROM pg_namespace WHERE nspname='public';
GRANT CREATE ON SCHEMA public TO lab_arena_owner;

-- One page, oldest job first, after the (p_job,p_request) row the caller read last.
-- A dispatched call that has no receipt yet is returned with a null receipt, so the
-- miner sees every call the vault was allowed to make. A resume row that is not the
-- caller's own job matches nothing.
CREATE FUNCTION public.collection_vault_receipts_v1(
 p_hotkey text,p_mode text,p_since bigint,p_job uuid,p_request text,p_limit integer)
RETURNS jsonb LANGUAGE sql STABLE SECURITY DEFINER SET search_path=pg_catalog AS $receipts814$
 WITH resume AS (
   SELECT j.created_at FROM public.collection_jobs j
   WHERE j.job_id=p_job AND j.miner_hotkey=p_hotkey AND j.mode=p_mode
 ), page AS (
   SELECT j.created_at AS job_created_at,d.job_id,d.request_id,j.scenario_id,j.model,c.provider,
          c.created_at AS reserved_at,d.receipt
   FROM public.collection_jobs j
   JOIN public.collection_vault_dispatches d ON d.job_id=j.job_id
   JOIN public.collection_calls c ON c.job_id=d.job_id AND c.request_id=d.request_id
   WHERE j.miner_hotkey=p_hotkey AND j.mode=p_mode AND j.created_at>=to_timestamp(p_since)
     AND (p_job IS NULL OR (
       j.created_at>=(SELECT created_at FROM resume)
       AND (j.created_at,d.job_id,d.request_id)>((SELECT created_at FROM resume),p_job,p_request)))
   ORDER BY j.created_at,d.job_id,d.request_id
   LIMIT least(greatest(coalesce(p_limit,1),1),200)
 )
 SELECT coalesce(jsonb_agg(jsonb_build_object(
   'job_id',job_id,'request_id',request_id,'scenario_id',scenario_id,'model',model,
   'provider',provider,'reserved_at',reserved_at,'receipt',receipt)
   ORDER BY job_created_at,job_id,request_id),'[]'::jsonb) FROM page;
$receipts814$;

DO $migration$
DECLARE fn regprocedure:='public.collection_vault_receipts_v1(text,text,bigint,uuid,text,integer)'::regprocedure;
BEGIN
 EXECUTE format('ALTER FUNCTION %s OWNER TO lab_arena_owner',fn);
 EXECUTE format('REVOKE ALL ON FUNCTION %s FROM PUBLIC,anon,authenticated,service_role',fn);
 EXECUTE format('GRANT EXECUTE ON FUNCTION %s TO lab_arena_service',fn);
 IF NOT (SELECT had_create FROM vault814_acl) THEN REVOKE CREATE ON SCHEMA public FROM lab_arena_owner; END IF;
 IF (SELECT nspacl FROM pg_namespace WHERE nspname='public') IS DISTINCT FROM (SELECT nspacl FROM vault814_acl)
 THEN RAISE EXCEPTION 'vault_receipts_schema_acl_changed'; END IF;
END $migration$;
NOTIFY pgrst, 'reload schema';
COMMIT;
