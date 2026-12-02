-- A confirmed normal payer can have more signed room than its provider can supply.
-- Prove that the provider is the limiting factor without replaying a dense ledger.
BEGIN;
SET LOCAL search_path=pg_catalog;
SET LOCAL lock_timeout='4s';
SET LOCAL statement_timeout='30s';
SELECT pg_advisory_xact_lock(hashtextextended('collection_claim:finney:71',0));
CREATE TEMP TABLE clipped_payer_schema ON COMMIT DROP AS
 SELECT nspacl,has_schema_privilege('lab_arena_owner','public','CREATE') had_create
 FROM pg_namespace WHERE nspname='public';
GRANT CREATE ON SCHEMA public TO lab_arena_owner;

CREATE OR REPLACE FUNCTION public.collection_clipped_signed_room_v1(p_key uuid, p_provider_room bigint)
 RETURNS bigint LANGUAGE plpgsql STABLE SECURITY INVOKER SET search_path=pg_catalog AS $clipped$
DECLARE signed_cap bigint; bound numeric;
BEGIN
 IF p_provider_room>0 AND EXISTS (
    SELECT FROM public.collection_jobs WHERE openrouter_key_id=p_key OFFSET 1023 LIMIT 1
 ) THEN
   -- Deepline spending and prior tool credentials use additional native accounting.
   SELECT k.daily_cap_microusd INTO signed_cap FROM public.collection_keys k
   WHERE k.key_id=p_key AND k.provider='openrouter' AND k.revoked_at IS NULL
     AND k.daily_cap_microusd>=p_provider_room
     AND NOT EXISTS(SELECT FROM public.collection_keys t WHERE t.registration_id=k.registration_id AND t.provider='deepline')
     AND NOT EXISTS(SELECT FROM public.collection_jobs j WHERE j.openrouter_key_id=p_key AND j.deepline_key_id IS NOT NULL);
   IF FOUND AND EXISTS(SELECT FROM pg_proc f WHERE f.oid='public.collection_pool_available_v1(uuid,uuid)'::regprocedure
      AND encode(sha256(convert_to(f.prosrc,'UTF8')),'hex')='48c6115840127a93477780548cbbd48d7f025c1abf8c7d40b6d198708ef912d3') THEN
     -- Every known invoice is in the first sum. A current unpriced call is
     -- bounded by its reservation. A predecessor can enter both the standing
     -- unsettled index and the non-standing history scan, so cover it twice.
     -- For running jobs, max(spent, held) never exceeds spent plus the full cap.
     SELECT
       (SELECT coalesce(sum(greatest(r.cost_microusd,0)),0) FROM public.collection_call_receipts r)
       + (SELECT coalesce(sum(greatest(c.reserved_microusd,0)::numeric *
                CASE WHEN h.key_id=p_key THEN 1 ELSE 2 END),0)
          FROM public.collection_keys k JOIN public.collection_keys h
            ON h.provider=k.provider AND h.fingerprint=k.fingerprint
          JOIN public.collection_calls c ON c.key_id=h.key_id WHERE k.key_id=p_key)
       + (SELECT coalesce(sum(greatest(j.budget_microusd,0)),0)
          FROM public.collection_jobs j WHERE j.openrouter_key_id=p_key AND j.status='running')
     INTO bound;
     IF signed_cap::numeric - p_provider_room >= bound THEN RETURN p_provider_room; END IF;
   END IF;
 END IF;
 RETURN least(public.collection_pool_available_v1(p_key,NULL),p_provider_room);
END $clipped$;
ALTER FUNCTION public.collection_clipped_signed_room_v1(uuid,bigint) OWNER TO lab_arena_owner;
REVOKE ALL ON FUNCTION public.collection_clipped_signed_room_v1(uuid,bigint)
 FROM PUBLIC,anon,authenticated,service_role,lab_arena_service;

DO $patch$
DECLARE
 f regprocedure:='public.collection_governed_claim_v1(uuid,text,text,text,text,jsonb,jsonb,jsonb,jsonb,text,text,bigint,jsonb)'::regprocedure;
 body text; attrs jsonb;
 old text:=$old$   CROSS JOIN LATERAL (SELECT public.collection_pool_available_v1(o.key_id,NULL) AS available OFFSET 0) capacity
   JOIN standing_provider_rooms balance ON balance.key_id=o.key_id
   WHERE (r.consent#>>'{body,priority}')::integer=1$old$;
 new text:=$new$   JOIN standing_provider_rooms balance ON balance.key_id=o.key_id
   CROSS JOIN LATERAL (SELECT public.collection_clipped_signed_room_v1(o.key_id,balance.provider_room) AS available OFFSET 0) capacity
   WHERE (r.consent#>>'{body,priority}')::integer=1$new$;
BEGIN
 SELECT pg_get_functiondef(f),to_jsonb(p)-'prosrc' INTO STRICT body,attrs FROM pg_proc p
 WHERE p.oid=f AND p.proowner='lab_arena_owner'::regrole AND p.prosecdef;
 IF strpos(body,'uniform_payer_proof boolean := false;')=0
   OR strpos(body,'standing_preferred_payer AS MATERIALIZED')=0
   OR cardinality(string_to_array(body,old))+cardinality(string_to_array(body,new))<>3
 THEN RAISE EXCEPTION 'unexpected governed preferred payer contract'; END IF;
 IF strpos(body,old)>0 THEN EXECUTE replace(body,old,new); END IF;
 IF (SELECT to_jsonb(p)-'prosrc' FROM pg_proc p WHERE oid=f) IS DISTINCT FROM attrs
    OR EXISTS(SELECT FROM pg_proc p CROSS JOIN LATERAL aclexplode(coalesce(p.proacl,acldefault('f',p.proowner))) a
        WHERE p.oid='public.collection_clipped_signed_room_v1(uuid,bigint)'::regprocedure AND a.grantee<>p.proowner)
 THEN RAISE EXCEPTION 'standing payer authority changed'; END IF;
 IF NOT (SELECT had_create FROM pg_temp.clipped_payer_schema) THEN REVOKE CREATE ON SCHEMA public FROM lab_arena_owner; END IF;
 IF (SELECT nspacl FROM pg_namespace WHERE nspname='public') IS DISTINCT FROM
    (SELECT nspacl FROM pg_temp.clipped_payer_schema) THEN RAISE EXCEPTION 'schema privileges changed'; END IF;
END $patch$;
COMMIT;
