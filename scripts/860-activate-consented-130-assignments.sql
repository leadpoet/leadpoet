-- Phase two permits new work only on separately signed 1.30x grants. Old jobs and payers
-- retain their original credentials, settled and outstanding bills, saved rate, export and weight proofs.
BEGIN;
SET LOCAL search_path=pg_catalog;
SET LOCAL lock_timeout='5s';
SET LOCAL statement_timeout='60s';
SELECT pg_advisory_xact_lock(hashtextextended('collection_claim:finney:71',0));
SELECT pg_advisory_xact_lock(hashtextextended('collection_pool_registration',0));

-- Patch verified predecessor fragments; preserve owner, security mode, ACLs and all existing rows.
CREATE TEMP TABLE prior_rate_acl ON COMMIT DROP AS SELECT nspacl,has_schema_privilege('lab_arena_owner','public','CREATE') had_create
 FROM pg_namespace WHERE nspname='public';
GRANT CREATE ON SCHEMA public TO lab_arena_owner;
CREATE OR REPLACE FUNCTION pg_temp.rate_patch(fn regprocedure, prior text, replacement text, matches integer DEFAULT 1) RETURNS void
LANGUAGE plpgsql AS $$
DECLARE source text; attrs jsonb;
BEGIN
 SELECT pg_get_functiondef(p.oid),to_jsonb(p)-'prosrc' INTO STRICT source,attrs FROM pg_proc p
 WHERE p.oid=fn AND p.proowner='lab_arena_owner'::regrole;
 IF strpos(source,prior)=0 AND cardinality(string_to_array(source,replacement))>=matches+1 THEN RETURN; END IF;
 IF strpos(replacement,prior)>0 AND cardinality(string_to_array(source,replacement))=matches+1
    AND cardinality(string_to_array(source,prior))=matches+1 THEN RETURN; END IF;
 IF cardinality(string_to_array(source,prior))<>matches+1 THEN RAISE EXCEPTION 'unexpected rate contract in % near %',fn,left(prior,96); END IF;
 EXECUTE replace(source,prior,replacement);
 IF (SELECT to_jsonb(p)-'prosrc' FROM pg_proc p WHERE p.oid=fn) IS DISTINCT FROM attrs
 THEN RAISE EXCEPTION 'function authority changed in %',fn; END IF;
END $$;

-- Only the reviewed claim boundary can retire earlier terms for new work. Do not cut over to an empty pool.
DO $funded$
BEGIN
 IF public.collection_pool_reward_rate_bps_v1()<>13000 THEN RAISE EXCEPTION 'phase one is not active'; END IF;
 IF strpos(pg_get_functiondef('public.collection_approved_job_price_v1()'::regprocedure),'prospective 13000 grants only')=0
 AND NOT EXISTS (
    SELECT FROM public.collection_funding_candidates_v1(NULL) f JOIN public.collection_keys k USING(key_id)
     JOIN public.collection_registrations r USING(registration_id)
    WHERE f.provider_room>0 AND r.consent#>>'{body,terms_sha256}'='sha256:ad3c7fc141272eb55170f846c3d1437d11e407be7335614df00b9b4233ae554d'
      AND least(f.provider_room,public.collection_pool_available_v1(f.key_id,NULL))>0)
 THEN RAISE EXCEPTION 'no provider-confirmed 13000 sandbox funding grant'; END IF;
END $funded$;

DO $activate_batch$
BEGIN
 IF EXISTS (SELECT FROM pg_constraint WHERE conrelid='public.collection_batches'::regclass AND conname='collection_batches_130_check') THEN
   ALTER TABLE public.collection_batches VALIDATE CONSTRAINT collection_batches_130_check;
   ALTER TABLE public.collection_batches DROP CONSTRAINT collection_batches_check;
   ALTER TABLE public.collection_batches RENAME CONSTRAINT collection_batches_130_check TO collection_batches_check;
 END IF;
 IF NOT EXISTS (SELECT FROM pg_constraint WHERE conrelid='public.collection_batches'::regclass AND conname='collection_batches_check'
    AND convalidated AND strpos(pg_get_constraintdef(oid),'sha256:03affa61e1a90eff54772813c20f1d0d18e20f642de9f2fd907a0b7ce3ba4198')>0)
 THEN RAISE EXCEPTION 'prospective research manifest constraint not prepared'; END IF;
END $activate_batch$;

-- Filter previews and both serialized payer choices. Balance and cap enforcement are unchanged.
SELECT pg_temp.rate_patch('public.collection_funding_candidates_v1(integer)',
 $old$r.consent#>>'{body,task_scope}'='sales_sandbox'$old$,
 $new$r.consent#>>'{body,task_scope}'='sales_sandbox' AND r.consent#>>'{body,terms_sha256}'='sha256:ad3c7fc141272eb55170f846c3d1437d11e407be7335614df00b9b4233ae554d'$new$);
SELECT pg_temp.rate_patch('public.collection_spare_grants_v1(bigint)',
 $old$r.consent#>>'{body,task_scope}'='sales_sandbox'$old$,
 $new$r.consent#>>'{body,task_scope}'='sales_sandbox' AND r.consent#>>'{body,terms_sha256}'='sha256:ad3c7fc141272eb55170f846c3d1437d11e407be7335614df00b9b4233ae554d'$new$);
DO $$ BEGIN IF to_regprocedure('public.collection_hint_lower_ranks_closed_v1()') IS NOT NULL THEN
PERFORM pg_temp.rate_patch('public.collection_hint_lower_ranks_closed_v1()',
 $old$r.consent#>>'{body,task_scope}'='sales_sandbox'$old$,
 $new$r.consent#>>'{body,task_scope}'='sales_sandbox' AND r.consent#>>'{body,terms_sha256}'='sha256:ad3c7fc141272eb55170f846c3d1437d11e407be7335614df00b9b4233ae554d'$new$);
END IF; END $$;
DO $$ BEGIN IF to_regprocedure('public.collection_governed_claim_v1(uuid,text,text,text,text,jsonb,jsonb,jsonb,jsonb,text,text,bigint,jsonb)') IS NOT NULL
 AND strpos(pg_get_functiondef(to_regprocedure('public.collection_governed_claim_v1(uuid,text,text,text,text,jsonb,jsonb,jsonb,jsonb,text,text,bigint,jsonb)')),'6ee1598780eecbb78cdc91bf88486b0920042239936eb5c84479806a6edc8322')>0
 AND (SELECT encode(sha256(convert_to(prosrc,'UTF8')),'hex') FROM pg_proc WHERE oid='public.collection_funding_candidates_v1(integer)'::regprocedure)='c05abd07b4176fe11b91f721d2a95029c792b6b5fe68e066f3c838c8f91bf3c0' THEN
PERFORM pg_temp.rate_patch('public.collection_governed_claim_v1(uuid,text,text,text,text,jsonb,jsonb,jsonb,jsonb,text,text,bigint,jsonb)',
 $old$6ee1598780eecbb78cdc91bf88486b0920042239936eb5c84479806a6edc8322$old$,
 $new$c05abd07b4176fe11b91f721d2a95029c792b6b5fe68e066f3c838c8f91bf3c0$new$);
END IF; END $$;
DO $$ BEGIN IF to_regprocedure('public.collection_hint_lower_ranks_closed_v1()') IS NOT NULL
 AND strpos(pg_get_functiondef(to_regprocedure('public.collection_hint_lower_ranks_closed_v1()')),'57db542009bf6e74a3d258097e514a22c8fbdeb594efa132166be97bc7c3a2bd')>0
 AND (SELECT encode(sha256(convert_to(prosrc,'UTF8')),'hex') FROM pg_proc WHERE oid='public.collection_spare_grants_v1(bigint)'::regprocedure)='3a5f36369065109dcb995f5307ba4b31d2c9fe02bbe51c2b4ad020f366a18b5d' THEN
PERFORM pg_temp.rate_patch('public.collection_hint_lower_ranks_closed_v1()',
 $old$57db542009bf6e74a3d258097e514a22c8fbdeb594efa132166be97bc7c3a2bd$old$,
 $new$3a5f36369065109dcb995f5307ba4b31d2c9fe02bbe51c2b4ad020f366a18b5d$new$);
END IF; END $$;
SELECT pg_temp.rate_patch('public.collection_governed_claim_v1(uuid,text,text,text,text,jsonb,jsonb,jsonb,jsonb,text,text,bigint,jsonb)',
 $old$r.consent#>>'{body,terms_sha256}' IN ('sha256:1655fcba4ba721aa1559c073e1430853450b1771ebf2dea7c74c5a74c4768df1','sha256:29c76e6f5d945c6e68821a331423395a3445d37c2f9d8943dab79433e8b608bc','sha256:ad3c7fc141272eb55170f846c3d1437d11e407be7335614df00b9b4233ae554d')$old$,
 $new$r.consent#>>'{body,terms_sha256}'='sha256:ad3c7fc141272eb55170f846c3d1437d11e407be7335614df00b9b4233ae554d'$new$,2);
SELECT pg_temp.rate_patch('public.collection_approved_job_price_v1()',
 $old$r.consent#>>'{body,terms_sha256}' IN ('sha256:1655fcba4ba721aa1559c073e1430853450b1771ebf2dea7c74c5a74c4768df1','sha256:29c76e6f5d945c6e68821a331423395a3445d37c2f9d8943dab79433e8b608bc','sha256:ad3c7fc141272eb55170f846c3d1437d11e407be7335614df00b9b4233ae554d')$old$,
 $new$r.consent#>>'{body,terms_sha256}'='sha256:ad3c7fc141272eb55170f846c3d1437d11e407be7335614df00b9b4233ae554d'$new$);
SELECT pg_temp.rate_patch('public.collection_governed_claim_v1(uuid,text,text,text,text,jsonb,jsonb,jsonb,jsonb,text,text,bigint,jsonb)',
 $old$(CASE WHEN EXISTS (SELECT FROM public.collection_registrations r WHERE r.mode='live' AND r.revoked_at IS NULL AND r.consent#>>'{body,terms_sha256}'='sha256:29c76e6f5d945c6e68821a331423395a3445d37c2f9d8943dab79433e8b608bc') THEN 15000 ELSE public.collection_pool_reward_rate_bps_v1() END)$old$,
 $new$13000$new$);

-- Recognize an existing frozen research job on replay, but never issue a new lease on the old pack.
SELECT pg_temp.rate_patch('public.collection_governed_claim_v1(uuid,text,text,text,text,jsonb,jsonb,jsonb,jsonb,text,text,bigint,jsonb)',
 $old$research_pool boolean := pooled AND p_terms_hash = 'sha256:3b6ed7b701f34933db3e7ff01597761584fe1b89e1fc8ad8496d3ecfbca5783d'$old$,
 $new$research_pool boolean := pooled AND p_terms_hash IN ('sha256:3b6ed7b701f34933db3e7ff01597761584fe1b89e1fc8ad8496d3ecfbca5783d','sha256:03affa61e1a90eff54772813c20f1d0d18e20f642de9f2fd907a0b7ce3ba4198')$new$);
SELECT pg_temp.rate_patch('public.collection_governed_claim_v1(uuid,text,text,text,text,jsonb,jsonb,jsonb,jsonb,text,text,bigint,jsonb)',
 $old$       'sha256:3b6ed7b701f34933db3e7ff01597761584fe1b89e1fc8ad8496d3ecfbca5783d')
      OR jsonb_typeof(p_models)$old$,
 $new$       'sha256:3b6ed7b701f34933db3e7ff01597761584fe1b89e1fc8ad8496d3ecfbca5783d','sha256:03affa61e1a90eff54772813c20f1d0d18e20f642de9f2fd907a0b7ce3ba4198')
      OR jsonb_typeof(p_models)$new$);
SELECT pg_temp.rate_patch('public.collection_governed_claim_v1(uuid,text,text,text,text,jsonb,jsonb,jsonb,jsonb,text,text,bigint,jsonb)',
 $old$ -- Existing leases above can finish while canonical release or operator holds block new work.$old$,
 $new$ IF research_pool AND p_terms_hash='sha256:3b6ed7b701f34933db3e7ff01597761584fe1b89e1fc8ad8496d3ecfbca5783d' THEN RETURN NULL; END IF;
 -- Existing leases above can finish while canonical release or operator holds block new work.$new$);
SELECT pg_temp.rate_patch('public.collection_governed_claim_v1(uuid,text,text,text,text,jsonb,jsonb,jsonb,jsonb,text,text,bigint,jsonb)',
 $old$/15000)::bigint);$old$,
 $new$/13000)::bigint);$new$,2);

-- Original independent OpenRouter/Deepline grant scopes and source profiles remain distinct.
SELECT pg_temp.rate_patch('public.collection_ranked_research_keys_v1(text,bigint,text)',
 $old$'sha256:9d6e2a8814e18514a78b1961ab6fa7de744b95f84f6e318a146cc06d8fd828fd'$old$,
 $new$'sha256:d90570e0c79bbd95aad10d3f6ebf8a3332d142e6ae57c9196df8b16e24279697'$new$);
SELECT pg_temp.rate_patch('public.collection_ranked_research_keys_v1(text,bigint,text)',
 $old$'sha256:eb5fb1e48f8634562b6527e1f4e75a9d80256da4da81e671bc74f3892c246c08'$old$,
 $new$'sha256:664a383f0a617dda765f29f57ca0b1b84a8893a726326d25939697695379a4fe'$new$);
SELECT pg_temp.rate_patch('public.collection_approved_job_price_v1()',
 $old$'sha256:3b6ed7b701f34933db3e7ff01597761584fe1b89e1fc8ad8496d3ecfbca5783d'$old$,
 $new$'sha256:03affa61e1a90eff54772813c20f1d0d18e20f642de9f2fd907a0b7ce3ba4198'$new$);
SELECT pg_temp.rate_patch('public.collection_approved_job_price_v1()',
 $old$'sha256:9d6e2a8814e18514a78b1961ab6fa7de744b95f84f6e318a146cc06d8fd828fd'$old$,
 $new$'sha256:d90570e0c79bbd95aad10d3f6ebf8a3332d142e6ae57c9196df8b16e24279697'$new$);
SELECT pg_temp.rate_patch('public.collection_approved_job_price_v1()',
 $old$'sha256:eb5fb1e48f8634562b6527e1f4e75a9d80256da4da81e671bc74f3892c246c08'$old$,
 $new$'sha256:664a383f0a617dda765f29f57ca0b1b84a8893a726326d25939697695379a4fe'$new$);
SELECT pg_temp.rate_patch('public.collection_approved_job_price_v1()',
 $old$NEW.reward_rate_bps:=15000;$old$,
 $new$NEW.reward_rate_bps:=13000; -- prospective 13000 grants only$new$);
SELECT pg_temp.rate_patch('public.collection_approved_job_price_v1()',
 $old$SELECT CASE WHEN r.consent#>>'{body,terms_sha256}'='sha256:29c76e6f5d945c6e68821a331423395a3445d37c2f9d8943dab79433e8b608bc' THEN 15000 ELSE public.collection_pool_reward_rate_bps_v1() END INTO STRICT NEW.reward_rate_bps FROM public.collection_registrations r WHERE r.registration_id=NEW.registration_id;$old$,
 $new$NEW.reward_rate_bps:=13000; -- signed sandbox grant checked above$new$);
DO $acl$
BEGIN
 IF NOT (SELECT had_create FROM prior_rate_acl) THEN REVOKE CREATE ON SCHEMA public FROM lab_arena_owner; END IF;
 IF (SELECT nspacl FROM pg_namespace WHERE nspname='public') IS DISTINCT FROM (SELECT nspacl FROM prior_rate_acl)
 THEN RAISE EXCEPTION 'schema authority changed'; END IF;
END $acl$;
NOTIFY pgrst,'reload schema';
COMMIT;
