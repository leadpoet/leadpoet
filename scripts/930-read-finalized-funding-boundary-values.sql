-- A capacity refresh may outlive the live node's state for the boundary.
-- Return only the two public chain values from the original verified, exact anchor.
BEGIN;
SET LOCAL search_path = pg_catalog;
SET LOCAL lock_timeout = '5s';
SET LOCAL statement_timeout = '30s';

CREATE TEMP TABLE funding_boundary_schema_acl ON COMMIT DROP AS
 SELECT nspacl, has_schema_privilege('lab_arena_owner','public','CREATE') AS had_create
 FROM pg_namespace WHERE nspname='public';
GRANT CREATE ON SCHEMA public TO lab_arena_owner;

CREATE OR REPLACE FUNCTION public.collection_epoch_chain_values_v1(p_epoch bigint,p_boundary bigint,p_hash text)
RETURNS jsonb LANGUAGE sql STABLE STRICT SECURITY DEFINER SET search_path=pg_catalog AS $$
 SELECT jsonb_build_object('miner_alpha_rao', c.valuation->'miner_alpha_rao',
                           'tao_rao_per_alpha', c.valuation->'tao_rao_per_alpha')
 FROM public.collection_epoch_capacity c
 WHERE c.epoch=p_epoch AND c.boundary=p_boundary AND c.block_hash=p_hash
   AND c.valuation->>'block_hash'=p_hash AND c.valuation->>'block'=p_boundary::text
$$;
ALTER FUNCTION public.collection_epoch_chain_values_v1(bigint,bigint,text) OWNER TO lab_arena_owner;
REVOKE ALL ON FUNCTION public.collection_epoch_chain_values_v1(bigint,bigint,text)
 FROM PUBLIC,anon,authenticated,service_role,lab_arena_service;
GRANT EXECUTE ON FUNCTION public.collection_epoch_chain_values_v1(bigint,bigint,text) TO lab_arena_service;

DO $restore$
BEGIN
 IF NOT (SELECT had_create FROM pg_temp.funding_boundary_schema_acl) THEN
  REVOKE CREATE ON SCHEMA public FROM lab_arena_owner;
 END IF;
 IF (SELECT nspacl FROM pg_namespace WHERE nspname='public')
    IS DISTINCT FROM (SELECT nspacl FROM pg_temp.funding_boundary_schema_acl) THEN
  RAISE EXCEPTION 'unexpected schema privileges';
 END IF;
END
$restore$;
NOTIFY pgrst,'reload schema';
COMMIT;
