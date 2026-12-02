-- In a previously paid one-model pack every slot has the same frozen cost cap.
-- The locked final payer proves that exact threshold even on a model-only preview.
BEGIN;
SET LOCAL search_path=pg_catalog;
SET LOCAL lock_timeout='4s';
SET LOCAL statement_timeout='30s';
SELECT pg_advisory_xact_lock(hashtextextended('collection_claim:finney:71',0));
DO $patch$
DECLARE
 f regprocedure := 'public.collection_governed_claim_v1(uuid,text,text,text,text,jsonb,jsonb,jsonb,jsonb,text,text,bigint,jsonb)'::regprocedure;
 definition text; attrs jsonb; original_acl aclitem[]; had_create boolean;
 declaration text := 'research_pool boolean :=';
 maximum text := 'IF bill_rooms IS NULL THEN SELECT all_grants,normal_grants INTO available,normal_funds FROM public.collection_funding_limits_v1();';
 chosen text := 'IF NOT FOUND THEN RETURN NULL; END IF;
 IF p_expected_model IS NULL THEN RETURN jsonb_build_object(''model'',generator); END IF;';
BEGIN
 SELECT pg_get_functiondef(f),to_jsonb(p)-'prosrc' INTO STRICT definition,attrs FROM pg_proc p
 WHERE p.oid=f AND p.proowner='lab_arena_owner'::regrole AND p.prosecdef;
 IF strpos(definition,'uniform_payer_proof boolean := false;')>0 THEN RETURN; END IF;
 -- The preliminary grant predicate and final selection must agree on grant
 -- membership and available room. Migration 807's only additional exclusion
 -- is ANY 401/402 on the key (including an anomalous non-OpenRouter bill).
 IF strpos(definition,'standing_preferred_payer AS MATERIALIZED')=0
    OR strpos(definition,'collection_unavailable_flash_v1')=0
    OR cardinality(string_to_array(definition,declaration))<>2
    OR cardinality(string_to_array(definition,maximum))<>2
    OR cardinality(string_to_array(definition,chosen))<>2 THEN
   RAISE EXCEPTION 'unexpected governed funding or payer selection contract';
 END IF;
 definition:=replace(definition,declaration,'uniform_payer_proof boolean := false;
 '||declaration);
 definition:=replace(definition,maximum,$branch$
     IF bill_rooms IS NULL AND NOT research_pool AND NOT (p_routes ? '_standing_route_parent')
        AND p_models <@ jsonb_build_array(p_models->>0)
        -- Fall back to the canonical maximum if a future migration changes
        -- either side of the preliminary eligibility contract.
        AND (SELECT count(*)=2 FROM pg_catalog.pg_proc fn
             JOIN (VALUES
               ('public.collection_funding_candidates_v1(integer)'::regprocedure,
                '157fcd65580ba2f317833d0f4430252df5091a8f007f13be2fd926fb89933227'),
               ('public.collection_funding_limits_v1(integer)'::regprocedure,
                'efa715866de2a534ca32d0207140fac049d07b11fc5ce1d7cfe4d96e90ac5b9f')
             ) required(id,digest) ON fn.oid=required.id
             WHERE encode(sha256(convert_to(fn.prosrc,'UTF8')),'hex')=required.digest)
        AND EXISTS(SELECT FROM public.collection_jobs verified
           WHERE verified.batch_id=p_batch AND verified.harness_commit=p_commit
             AND verified.mode='live' AND verified.status='accepted' AND verified.price_microusd>0
             AND verified.artifact_sha256 IS NOT NULL AND verified.model=p_models->>0
             AND verified.scenario_id=p_scenarios->>verified.slot::integer) THEN
       -- Availability is only a slot filter here. The epoch governor still caps
       -- it below. Within each rank, model, cap and normal-affordability sort
       -- key are identical, so normal_funds cannot change slot or payer order.
       uniform_payer_proof:=true;
       available:=(p_budgets->>(p_models->>0))::bigint;
       normal_funds:=0;
     ELSIF bill_rooms IS NULL THEN SELECT all_grants,normal_grants INTO available,normal_funds FROM public.collection_funding_limits_v1();$branch$);
 definition:=replace(definition,chosen,$decision$IF NOT FOUND THEN RETURN NULL; END IF;
 IF uniform_payer_proof AND EXISTS (
    SELECT FROM public.collection_calls charge JOIN public.collection_call_receipts bill USING(job_id,request_id)
    WHERE charge.key_id=enrollment.openrouter_key_id AND charge.provider<>'openrouter'
      AND bill.http_status IN (401,402) AND charge.created_at>statement_timestamp()-interval '1 hour'
 ) THEN
   -- Preserve the original preliminary maximum for historical or imported
   -- cross-provider declines. Never grant eligibility from a requested cap.
   SELECT all_grants INTO available FROM public.collection_funding_limits_v1();
   IF available<spending THEN RETURN NULL; END IF;
 END IF;
 IF p_expected_model IS NULL THEN RETURN jsonb_build_object('model',generator); END IF;$decision$);
 SELECT nspacl,has_schema_privilege('lab_arena_owner','public','CREATE') INTO original_acl,had_create
 FROM pg_namespace WHERE nspname='public';
 GRANT CREATE ON SCHEMA public TO lab_arena_owner;
 EXECUTE definition;
 IF NOT had_create THEN REVOKE CREATE ON SCHEMA public FROM lab_arena_owner; END IF;
 IF (SELECT to_jsonb(p)-'prosrc' FROM pg_proc p WHERE p.oid=f) IS DISTINCT FROM attrs OR
    (SELECT nspacl FROM pg_namespace WHERE nspname='public') IS DISTINCT FROM original_acl THEN
   RAISE EXCEPTION 'governed claim authority changed';
 END IF;
END $patch$;
COMMIT;
