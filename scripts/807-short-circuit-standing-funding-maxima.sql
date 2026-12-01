-- An exact balance cannot exceed either the signed cap or a known provider limit.
-- Only the aggregate maxima skip dominated grants. The final payer is still selected
-- and locked by the original governed claim, against the complete signed ledger.
BEGIN;
SET LOCAL search_path=pg_catalog;
SET LOCAL lock_timeout='4s';
SET LOCAL statement_timeout='30s';
SELECT pg_advisory_xact_lock(hashtextextended('collection_claim:finney:71',0));

CREATE TEMP TABLE funding_ceiling_authority ON COMMIT DROP AS
 SELECT nspacl,has_schema_privilege('lab_arena_owner','public','CREATE') had_create
 FROM pg_namespace WHERE nspname='public';
CREATE TEMP TABLE funding_ceiling_functions ON COMMIT DROP AS
 -- A default's internal parse tree can include its byte offset in the DDL.
 SELECT oid,to_jsonb(p)-ARRAY['prosrc','proargdefaults'] attributes,
        pg_get_expr(proargdefaults,0) defaults
 FROM pg_proc p WHERE oid IN ('public.collection_funding_grants_v1(integer)'::regprocedure,
                              'public.collection_funding_limits_v1(integer)'::regprocedure);
DO $guard$
BEGIN
 IF NOT EXISTS (SELECT FROM pg_proc WHERE oid='public.collection_funding_grants_v1(integer)'::regprocedure
     AND proowner='lab_arena_owner'::regrole AND prosecdef AND encode(sha256(convert_to(prosrc,'UTF8')),'hex')
       IN ('e57a32aaf5e16a18bf6702732d6563d972cf3e69084799608a336462d9246422','718a94f554da53f650d03dff9c4f23e57419b38f736bce96ac855706243493f8'))
 OR NOT EXISTS (SELECT FROM pg_proc WHERE oid='public.collection_funding_limits_v1(integer)'::regprocedure
     AND proowner='lab_arena_owner'::regrole AND prosecdef AND encode(sha256(convert_to(prosrc,'UTF8')),'hex')
       IN ('6671e4a13a9a071f3bf7713cb1cc5573a8b473fd50c490e12ffb1857ad13f821','efa715866de2a534ca32d0207140fac049d07b11fc5ce1d7cfe4d96e90ac5b9f'))
 OR EXISTS (SELECT FROM pg_proc WHERE oid=to_regprocedure('public.collection_funding_candidates_v1(integer)')
     AND (proowner<>'lab_arena_owner'::regrole OR prosecdef OR encode(sha256(convert_to(prosrc,'UTF8')),'hex')<>'157fcd65580ba2f317833d0f4430252df5091a8f007f13be2fd926fb89933227'))
 THEN RAISE EXCEPTION 'unexpected standing funding definitions'; END IF;
END
$guard$;
GRANT CREATE ON SCHEMA public TO lab_arena_owner;

-- Keep candidate membership identical for the maxima and the full per-route read.
CREATE OR REPLACE FUNCTION public.collection_funding_candidates_v1(p_priority integer)
 RETURNS TABLE(key_id uuid, priority integer, ceiling bigint, provider_room bigint, created_at timestamptz)
 LANGUAGE sql STABLE SECURITY INVOKER SET search_path=pg_catalog AS $candidates$
 SELECT k.key_id,(r.consent#>>'{body,priority}')::integer,
        least(k.daily_cap_microusd,balance.provider_room),balance.provider_room,r.created_at
 FROM public.collection_registrations r JOIN public.collection_keys k USING(registration_id)
 LEFT JOIN public.collection_provider_rooms_v1() balance ON balance.key_id=k.key_id
 WHERE r.mode='live' AND k.provider='openrouter' AND k.miner_hotkey=r.miner_hotkey
   AND r.revoked_at IS NULL AND k.revoked_at IS NULL AND r.consent#>>'{body,task_scope}'='sales_sandbox'
   AND (p_priority IS NULL OR (r.consent#>>'{body,priority}')::integer=p_priority)
   AND NOT EXISTS (SELECT FROM public.collection_calls c JOIN public.collection_call_receipts b USING(job_id,request_id)
       WHERE k.key_id=c.key_id AND b.http_status IN(401,402) AND c.created_at>statement_timestamp()-interval '1 hour')
$candidates$;
ALTER FUNCTION public.collection_funding_candidates_v1(integer) OWNER TO lab_arena_owner;
REVOKE ALL ON FUNCTION public.collection_funding_candidates_v1(integer)
 FROM PUBLIC,anon,authenticated,service_role,lab_arena_service;

CREATE OR REPLACE FUNCTION public.collection_funding_grants_v1(p_priority integer DEFAULT NULL)
 RETURNS TABLE(key_id uuid, priority integer, room bigint)
 LANGUAGE sql STABLE SECURITY DEFINER SET search_path=pg_catalog AS $grants$
 SELECT c.key_id,c.priority,least(public.collection_pool_available_v1(c.key_id,NULL),c.provider_room)
 FROM public.collection_funding_candidates_v1(p_priority) c
$grants$;

CREATE OR REPLACE FUNCTION public.collection_funding_limits_v1(p_priority integer DEFAULT NULL)
 RETURNS TABLE(all_grants bigint, normal_grants bigint)
 LANGUAGE sql STABLE SECURITY DEFINER SET search_path=pg_catalog AS $limits$
 WITH candidates AS MATERIALIZED (
   SELECT * FROM public.collection_funding_candidates_v1(p_priority)
 ), first_per_priority AS (
   SELECT DISTINCT ON(priority) key_id,priority,provider_room FROM candidates
   ORDER BY priority,ceiling DESC,created_at DESC,key_id
 ), known AS MATERIALIZED (
   SELECT c.key_id,c.priority,least(public.collection_pool_available_v1(c.key_id,NULL),c.provider_room) room
   FROM first_per_priority c
 ), rooms AS (
   SELECT priority,room FROM known
   UNION ALL
   SELECT c.priority,least(public.collection_pool_available_v1(c.key_id,NULL),c.provider_room)
   FROM candidates c JOIN known k USING(priority)
   WHERE c.key_id<>k.key_id AND c.ceiling>k.room
 )
 SELECT coalesce(max(room),0),coalesce(max(room) FILTER(WHERE priority=1),0) FROM rooms
$limits$;

DO $verify$
BEGIN
 IF EXISTS (SELECT FROM pg_temp.funding_ceiling_functions a JOIN pg_proc p ON p.oid=a.oid
    WHERE a.attributes IS DISTINCT FROM to_jsonb(p)-ARRAY['prosrc','proargdefaults']
       OR a.defaults IS DISTINCT FROM pg_get_expr(p.proargdefaults,0)) THEN RAISE EXCEPTION 'funding function authority changed'; END IF;
 IF EXISTS (SELECT FROM pg_proc p CROSS JOIN LATERAL aclexplode(coalesce(p.proacl,acldefault('f',p.proowner))) a
     WHERE p.oid='public.collection_funding_candidates_v1(integer)'::regprocedure AND a.grantee<>p.proowner)
 THEN RAISE EXCEPTION 'funding candidates must remain private to the owner'; END IF;
 IF NOT (SELECT had_create FROM pg_temp.funding_ceiling_authority) THEN REVOKE CREATE ON SCHEMA public FROM lab_arena_owner; END IF;
 IF (SELECT nspacl FROM pg_namespace WHERE nspname='public') IS DISTINCT FROM (SELECT nspacl FROM pg_temp.funding_ceiling_authority)
 THEN RAISE EXCEPTION 'schema privileges changed'; END IF;
END
$verify$;
COMMIT;
