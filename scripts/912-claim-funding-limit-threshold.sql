-- Answer the governed claim's funding check up to the largest budget it compares.
--
-- collection_governed_claim_v1 reads collection_funding_limits_v1() before it
-- picks a slot (INC-1307). That read returns the exact largest grant room and
-- computes each grant's room with collection_pool_available_v1, which re-adds the
-- key's whole job and call history. Migration 807 skips grants whose ceiling
-- cannot beat the first grant's room. A key without a fresh credit reading has
-- its signed cap as its ceiling, so when every grant has the same cap and has
-- spent a little, nothing is skipped. On production (2026-12-10) 23 of 24 live
-- grants were in that state: the read took 654 ms against a claim mean of
-- 572-660 ms at 6.5 calls/s on a 4 vCPU instance at 70-99% CPU.
--
-- The claim compares the two values it reads (all_grants and normal_grants)
-- only against budgets of models in p_models, always as budget <= value, before
-- and after least(value, epoch limit). For E = the largest such budget,
-- least(value, E) answers every one of those comparisons the same way.
-- collection_funding_limits_at_least_v1(E) returns exactly
-- (least(all_grants, E), least(normal_grants, E)):
--   * It first reads the same grant that 807 reads first for each priority,
--     priority 1 before the others. When that grant's room reaches E, the
--     matching maximum is at least E, so E is the answer.
--   * Otherwise, or when E is missing or not positive, it reads the full
--     collection_funding_limits_v1() and clips the result to E.
-- Slot choice, payer choice, caps, prices, rewards and every funding read after
-- slot selection are unchanged. Line "SELECT all_grants INTO available FROM
-- public.collection_funding_limits_v1();" (811's cross-provider recheck) is
-- left as it is.
--
-- Only the funding read inside the claim changes. The claim's signature, owner,
-- SECURITY DEFINER, volatility, search_path and grants are verified unchanged.
-- The new function has the same owner, attributes and grants as
-- collection_funding_limits_v1(integer). No gateway deploy or restart is needed.
BEGIN;
SET LOCAL search_path=pg_catalog;
SET LOCAL lock_timeout='5s';
SET LOCAL statement_timeout='30s';
SELECT pg_advisory_xact_lock(hashtextextended('lab-arena-claim-control',0));
SELECT pg_advisory_xact_lock(hashtextextended('collection_claim:finney:71',0));

CREATE TEMP TABLE funding_threshold_acl_912 ON COMMIT DROP AS
 SELECT nspacl,has_schema_privilege('lab_arena_owner','public','CREATE') AS had_create
 FROM pg_namespace WHERE nspname='public';

DO $guard$
BEGIN
 IF NOT EXISTS (SELECT FROM pg_proc WHERE oid='public.collection_funding_limits_v1(integer)'::regprocedure
     AND proowner='lab_arena_owner'::regrole AND prosecdef AND provolatile='s'
     AND encode(sha256(convert_to(prosrc,'UTF8')),'hex')='efa715866de2a534ca32d0207140fac049d07b11fc5ce1d7cfe4d96e90ac5b9f')
 THEN RAISE EXCEPTION '912 expects the 807 standing funding maxima'; END IF;
 IF to_regprocedure('public.collection_funding_limits_at_least_v1(bigint)') IS NOT NULL
    AND NOT EXISTS (SELECT FROM pg_proc WHERE oid=to_regprocedure('public.collection_funding_limits_at_least_v1(bigint)')
      AND proowner='lab_arena_owner'::regrole)
 THEN RAISE EXCEPTION '912 found a foreign funding threshold function'; END IF;
END
$guard$;
GRANT CREATE ON SCHEMA public TO lab_arena_owner;

CREATE OR REPLACE FUNCTION public.collection_funding_limits_at_least_v1(p_enough bigint)
 RETURNS TABLE(all_grants bigint, normal_grants bigint)
 LANGUAGE plpgsql STABLE SECURITY DEFINER SET search_path=pg_catalog AS $limits$
DECLARE seed_priority integer;
BEGIN
 -- The shortcut repeats 807's seed order and room formula. If a later migration
 -- changes collection_funding_limits_v1, only the full read below is used, as
 -- 811's uniform-payer shortcut does. Both paths call the same candidates and
 -- per-key ledger functions, so those need no pin here.
 IF p_enough IS NOT NULL AND p_enough>0 AND EXISTS (
     SELECT FROM pg_catalog.pg_proc fn WHERE fn.oid='public.collection_funding_limits_v1(integer)'::regprocedure
       AND encode(sha256(convert_to(fn.prosrc,'UTF8')),'hex')='efa715866de2a534ca32d0207140fac049d07b11fc5ce1d7cfe4d96e90ac5b9f') THEN
   -- The first grant per priority, in 807's order, priority 1 first. OFFSET 0
   -- keeps the room filter outside the sort, so the ledger is read one seed at
   -- a time and LIMIT stops at the first that reaches the threshold. A STABLE
   -- function reads the caller's snapshot, as the full maxima below do.
   SELECT seed.priority INTO seed_priority FROM (
     SELECT * FROM (
       SELECT DISTINCT ON (c.priority) c.key_id,c.priority,c.ceiling,c.provider_room
       FROM public.collection_funding_candidates_v1(NULL) c
       ORDER BY c.priority,c.ceiling DESC,c.created_at DESC,c.key_id
     ) first_per_priority
     ORDER BY first_per_priority.priority IS DISTINCT FROM 1,first_per_priority.priority
     OFFSET 0
   ) seed
   WHERE seed.ceiling>=p_enough
     AND least(public.collection_pool_available_v1(seed.key_id,NULL),seed.provider_room)>=p_enough
   LIMIT 1;
   IF FOUND AND seed_priority=1 THEN
     all_grants:=p_enough; normal_grants:=p_enough; RETURN NEXT; RETURN;
   END IF;
   IF FOUND THEN
     -- Some grant reaches the threshold; priority 1 needs its exact maximum.
     RETURN QUERY SELECT p_enough,least(l.normal_grants,p_enough) FROM public.collection_funding_limits_v1() l;
     RETURN;
   END IF;
 END IF;
 RETURN QUERY SELECT CASE WHEN p_enough>0 THEN least(l.all_grants,p_enough) ELSE l.all_grants END,
                     CASE WHEN p_enough>0 THEN least(l.normal_grants,p_enough) ELSE l.normal_grants END
 FROM public.collection_funding_limits_v1() l;
END
$limits$;
ALTER FUNCTION public.collection_funding_limits_at_least_v1(bigint) OWNER TO lab_arena_owner;
REVOKE ALL ON FUNCTION public.collection_funding_limits_at_least_v1(bigint)
 FROM PUBLIC,anon,authenticated,service_role,lab_arena_service;

DO $patch$
DECLARE
 f regprocedure:='public.collection_governed_claim_v1(uuid,text,text,text,text,jsonb,jsonb,jsonb,jsonb,text,text,bigint,jsonb)'::regprocedure;
 body text; attrs jsonb;
 prior constant text:='ELSIF bill_rooms IS NULL THEN SELECT all_grants,normal_grants INTO available,normal_funds FROM public.collection_funding_limits_v1();';
 replacement constant text:=$new$ELSIF bill_rooms IS NULL THEN
       -- Every later comparison is budget <= available or normal_funds for a model in p_models (912).
       SELECT all_grants,normal_grants INTO available,normal_funds
       FROM public.collection_funding_limits_at_least_v1((
         SELECT CASE WHEN bool_and(coalesce(p_budgets->>budget.model,'') ~ '^[0-9]{1,18}$')
                     THEN max(CASE WHEN p_budgets->>budget.model ~ '^[0-9]{1,18}$' THEN (p_budgets->>budget.model)::bigint END) END
         FROM jsonb_array_elements_text(CASE WHEN jsonb_typeof(p_models)='array' THEN p_models ELSE '[]'::jsonb END) budget(model)));$new$;
BEGIN
 SELECT pg_get_functiondef(p.oid),to_jsonb(p)-'prosrc' INTO STRICT body,attrs
 FROM pg_proc p WHERE p.oid=f AND p.proowner='lab_arena_owner'::regrole AND p.prosecdef;
 IF strpos(body,replacement)=0 THEN
   IF cardinality(string_to_array(body,prior))<>2 THEN
     RAISE EXCEPTION 'unexpected governed claim funding read';
   END IF;
   EXECUTE replace(body,prior,replacement);
 END IF;
 IF (SELECT to_jsonb(p)-'prosrc' FROM pg_proc p WHERE p.oid=f) IS DISTINCT FROM attrs
 THEN RAISE EXCEPTION 'governed claim authority changed'; END IF;
END
$patch$;

DO $verify$
BEGIN
 IF (SELECT (to_jsonb(n)-ARRAY['oid','proname','prosrc','proargtypes','proargnames','proargmodes','proallargtypes',
             'prolang','pronargs','pronargdefaults','proargdefaults','proretset','prorettype','prosupport','prorows'])
          IS DISTINCT FROM (to_jsonb(o)-ARRAY['oid','proname','prosrc','proargtypes','proargnames','proargmodes','proallargtypes',
             'prolang','pronargs','pronargdefaults','proargdefaults','proretset','prorettype','prosupport','prorows'])
     FROM pg_proc n, pg_proc o
     WHERE n.oid='public.collection_funding_limits_at_least_v1(bigint)'::regprocedure
       AND o.oid='public.collection_funding_limits_v1(integer)'::regprocedure)
 THEN RAISE EXCEPTION 'funding threshold function must match the funding maxima authority'; END IF;
 IF NOT (SELECT had_create FROM pg_temp.funding_threshold_acl_912) THEN REVOKE CREATE ON SCHEMA public FROM lab_arena_owner; END IF;
 IF (SELECT nspacl FROM pg_namespace WHERE nspname='public') IS DISTINCT FROM
    (SELECT nspacl FROM pg_temp.funding_threshold_acl_912) THEN RAISE EXCEPTION 'schema privileges changed'; END IF;
END
$verify$;
COMMIT;
