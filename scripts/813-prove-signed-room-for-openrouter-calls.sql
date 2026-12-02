-- Reuse the admission proof under the existing signed-key and job locks.
-- When the proof is inconclusive the native ledger excludes this job's own escrow.
BEGIN;
SET LOCAL search_path=pg_catalog;
SET LOCAL lock_timeout='4s';
SET LOCAL statement_timeout='30s';
SELECT pg_advisory_xact_lock(hashtextextended('collection_claim:finney:71',0));
CREATE TEMP TABLE reservation_schema_acl ON COMMIT DROP AS
 SELECT nspacl,has_schema_privilege('lab_arena_owner','public','CREATE') had_create
 FROM pg_namespace WHERE nspname='public';
GRANT CREATE ON SCHEMA public TO lab_arena_owner;

DO $upgrade$
DECLARE
 clipped regprocedure:='public.collection_clipped_signed_room_v1(uuid,bigint)'::regprocedure;
 reserve_fn regprocedure:='public.collection_reserve_call_v1(uuid,text,text,text,text,bigint)'::regprocedure;
 proof_source text; reserve_def text; reserve_attrs jsonb; clipped_attrs jsonb;
 wrapper text:='BEGIN RETURN public.collection_clipped_signed_room_v1(p_key,p_provider_room,NULL::uuid); END';
 old text:='public.collection_pool_available_v1(j.openrouter_key_id,j.job_id)<p_amount THEN';
 new text:=$condition$(CASE WHEN p_provider='openrouter' AND j.deepline_key_id IS NULL
       THEN public.collection_clipped_signed_room_v1(j.openrouter_key_id,p_amount,j.job_id)
       ELSE public.collection_pool_available_v1(j.openrouter_key_id,j.job_id) END)<p_amount THEN$condition$;
BEGIN
 SELECT prosrc,to_jsonb(p)-'prosrc' INTO STRICT proof_source,clipped_attrs FROM pg_proc p
 WHERE oid=clipped AND proowner='lab_arena_owner'::regrole AND NOT prosecdef AND provolatile='s';
 IF proof_source<>wrapper THEN
   IF encode(sha256(convert_to(proof_source,'UTF8')),'hex')<>
        '5ec28c702c1e17391738e0175f892c2924394e6e13552aa184e0fe1f55647c9a'
      OR to_regprocedure('public.collection_clipped_signed_room_v1(uuid,bigint,uuid)') IS NOT NULL
   THEN RAISE EXCEPTION 'unexpected clipped payer proof'; END IF;
   -- Keep one implementation. The bound includes all running job ceilings, so
   -- it holds for both calls. Only the exact fallback needs the job argument.
   proof_source:=replace(proof_source,'collection_pool_available_v1(p_key,NULL)',
                                     'collection_pool_available_v1(p_key,p_job)');
   EXECUTE format('CREATE FUNCTION public.collection_clipped_signed_room_v1(p_key uuid,p_provider_room bigint,p_job uuid)
       RETURNS bigint LANGUAGE plpgsql STABLE SECURITY INVOKER SET search_path=pg_catalog AS %L',proof_source);
   ALTER FUNCTION public.collection_clipped_signed_room_v1(uuid,bigint,uuid) OWNER TO lab_arena_owner;
   REVOKE ALL ON FUNCTION public.collection_clipped_signed_room_v1(uuid,bigint,uuid)
     FROM PUBLIC,anon,authenticated,service_role,lab_arena_service;
   EXECUTE format('CREATE OR REPLACE FUNCTION public.collection_clipped_signed_room_v1(p_key uuid,p_provider_room bigint)
       RETURNS bigint LANGUAGE plpgsql STABLE SECURITY INVOKER SET search_path=pg_catalog AS %L',wrapper);
 END IF;
 IF NOT EXISTS(SELECT FROM pg_proc WHERE oid='public.collection_clipped_signed_room_v1(uuid,bigint,uuid)'::regprocedure
       AND proowner='lab_arena_owner'::regrole AND NOT prosecdef AND provolatile='s'
       AND encode(sha256(convert_to(prosrc,'UTF8')),'hex')='4857860bce7b5279286f9d512f444701d476c4b069bad8cbadacc0feea1477bb')
    OR (SELECT to_jsonb(p)-'prosrc' FROM pg_proc p WHERE oid=clipped) IS DISTINCT FROM clipped_attrs
    OR EXISTS(SELECT FROM pg_proc p CROSS JOIN LATERAL aclexplode(coalesce(p.proacl,acldefault('f',p.proowner))) a
        WHERE p.oid='public.collection_clipped_signed_room_v1(uuid,bigint,uuid)'::regprocedure AND a.grantee<>p.proowner)
 THEN RAISE EXCEPTION 'unexpected private proof contract'; END IF;
 SELECT pg_get_functiondef(reserve_fn),to_jsonb(p)-'prosrc' INTO STRICT reserve_def,reserve_attrs FROM pg_proc p
 WHERE oid=reserve_fn AND proowner='lab_arena_owner'::regrole AND prosecdef;
 IF cardinality(string_to_array(reserve_def,old))+cardinality(string_to_array(reserve_def,new))<>3
 THEN RAISE EXCEPTION 'unexpected reserve call funding check'; END IF;
 IF strpos(reserve_def,old)>0 THEN EXECUTE replace(reserve_def,old,new); END IF;
 IF (SELECT to_jsonb(p)-'prosrc' FROM pg_proc p WHERE oid=reserve_fn) IS DISTINCT FROM reserve_attrs
 THEN RAISE EXCEPTION 'call reservation authority changed'; END IF;
 IF NOT (SELECT had_create FROM pg_temp.reservation_schema_acl) THEN REVOKE CREATE ON SCHEMA public FROM lab_arena_owner; END IF;
 IF (SELECT nspacl FROM pg_namespace WHERE nspname='public') IS DISTINCT FROM
    (SELECT nspacl FROM pg_temp.reservation_schema_acl) THEN RAISE EXCEPTION 'schema privileges changed'; END IF;
END $upgrade$;
COMMIT;
