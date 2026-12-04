-- Phase one opens 1.30x enrollment. Existing 1.50x grants and all prior jobs keep their agreed rate.
-- Stage compatible gateway/worker readers before this migration.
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

-- The current constraint continues validating existing traffic until 860. Build the
-- expanded check without scanning historical manifests under an exclusive table lock.
DO $prepare_batch$
DECLARE old text; expanded text; later text;
 high constant text:='sha256:3b6ed7b701f34933db3e7ff01597761584fe1b89e1fc8ad8496d3ecfbca5783d';
 low constant text:='sha256:03affa61e1a90eff54772813c20f1d0d18e20f642de9f2fd907a0b7ce3ba4198';
BEGIN
 SELECT pg_get_constraintdef(oid) INTO STRICT old FROM pg_constraint
 WHERE conrelid='public.collection_batches'::regclass AND conname='collection_batches_check' AND convalidated;
 IF strpos(old,low)>0 THEN RETURN; END IF;
 IF cardinality(string_to_array(old,quote_literal(high)||'::text'))<>2 OR strpos(old,'experiment_terms_hash = ANY (ARRAY[')=0
 THEN RAISE EXCEPTION 'unexpected standing manifest constraint'; END IF;
 expanded:=replace(old,quote_literal(high)||'::text',quote_literal(high)||'::text, '||quote_literal(low)||'::text');
 SELECT pg_get_constraintdef(oid) INTO later FROM pg_constraint WHERE conrelid='public.collection_batches'::regclass
 AND conname='collection_batches_130_check';
 IF later IS NULL THEN
   EXECUTE 'ALTER TABLE public.collection_batches ADD CONSTRAINT collection_batches_130_check '||expanded||' NOT VALID';
 ELSIF replace(later,' NOT VALID','')<>expanded THEN RAISE EXCEPTION 'prepared manifest constraint differs';
 END IF;
END $prepare_batch$;

-- Only the published terms can create a new grant. An exact historical request is still idempotent.
SELECT pg_temp.rate_patch('public.collection_register_v1(uuid,text,text,text,jsonb,bigint,jsonb,jsonb)',
 $old$p_consent#>>'{body,terms_sha256}'='sha256:29c76e6f5d945c6e68821a331423395a3445d37c2f9d8943dab79433e8b608bc'$old$,
 $new$p_consent#>>'{body,terms_sha256}'='sha256:ad3c7fc141272eb55170f846c3d1437d11e407be7335614df00b9b4233ae554d'$new$);
SELECT pg_temp.rate_patch('public.collection_register_v1(uuid,text,text,text,jsonb,bigint,jsonb,jsonb)',
 $old$p_consent#>>'{body,terms_sha256}'='sha256:3b6ed7b701f34933db3e7ff01597761584fe1b89e1fc8ad8496d3ecfbca5783d'$old$,
 $new$p_consent#>>'{body,terms_sha256}'='sha256:03affa61e1a90eff54772813c20f1d0d18e20f642de9f2fd907a0b7ce3ba4198'$new$);
SELECT pg_temp.rate_patch('public.collection_register_v1(uuid,text,text,text,jsonb,bigint,jsonb,jsonb)',
 $old$p_consent#>>'{body,terms_sha256}'='sha256:9d6e2a8814e18514a78b1961ab6fa7de744b95f84f6e318a146cc06d8fd828fd'$old$,
 $new$p_consent#>>'{body,terms_sha256}'='sha256:d90570e0c79bbd95aad10d3f6ebf8a3332d142e6ae57c9196df8b16e24279697'$new$);
SELECT pg_temp.rate_patch('public.collection_register_v1(uuid,text,text,text,jsonb,bigint,jsonb,jsonb)',
 $old$p_consent#>>'{body,terms_sha256}'='sha256:eb5fb1e48f8634562b6527e1f4e75a9d80256da4da81e671bc74f3892c246c08'$old$,
 $new$p_consent#>>'{body,terms_sha256}'='sha256:664a383f0a617dda765f29f57ca0b1b84a8893a726326d25939697695379a4fe'$new$);
SELECT pg_temp.rate_patch('public.collection_pool_reward_rate_bps_v1()',
 $old$SELECT 15000$old$,
 $new$SELECT 13000$new$);

-- Existing and future public HTML leases retain their own independently verified price.
SELECT pg_temp.rate_patch('public.collection_save_research_credit_v1(uuid,jsonb)',
 $old$r.consent#>>'{body,terms_sha256}'='sha256:eb5fb1e48f8634562b6527e1f4e75a9d80256da4da81e671bc74f3892c246c08'$old$,
 $new$r.consent#>>'{body,terms_sha256}' IN ('sha256:eb5fb1e48f8634562b6527e1f4e75a9d80256da4da81e671bc74f3892c246c08','sha256:664a383f0a617dda765f29f57ca0b1b84a8893a726326d25939697695379a4fe')$new$);
SELECT pg_temp.rate_patch('public.collection_research_price_v1(uuid,text,text)',
 $old$r.consent#>>'{body,terms_sha256}'='sha256:eb5fb1e48f8634562b6527e1f4e75a9d80256da4da81e671bc74f3892c246c08'$old$,
 $new$r.consent#>>'{body,terms_sha256}' IN ('sha256:eb5fb1e48f8634562b6527e1f4e75a9d80256da4da81e671bc74f3892c246c08','sha256:664a383f0a617dda765f29f57ca0b1b84a8893a726326d25939697695379a4fe')$new$);

-- Preserve the original single rounding across both payers; read the immutable job rate.
SELECT pg_temp.rate_patch('public.collection_job_payees_v1(public.collection_jobs)',
 $old$j.reward_rate_bps<>15000$old$,
 $new$j.reward_rate_bps IS NULL OR j.reward_rate_bps NOT IN (13000,15000)$new$);
SELECT pg_temp.rate_patch('public.collection_job_payees_v1(public.collection_jobs)',
 $old$generator_cost*15000$old$,
 $new$generator_cost*j.reward_rate_bps$new$);
SELECT pg_temp.rate_patch('public.collection_job_payees_v1(public.collection_jobs)',
 $old$(generator_cost+tool_cost)*15000$old$,
 $new$(generator_cost+tool_cost)*j.reward_rate_bps$new$);
SELECT pg_temp.rate_patch('public.collection_loss_limited_keys_v1(jsonb)',
 $old$j.reward_rate_bps IS DISTINCT FROM 15000$old$,
 $new$j.reward_rate_bps IS NULL OR j.reward_rate_bps NOT IN (13000,15000)$new$);
DO $acl$
BEGIN
 IF NOT (SELECT had_create FROM prior_rate_acl) THEN REVOKE CREATE ON SCHEMA public FROM lab_arena_owner; END IF;
 IF (SELECT nspacl FROM pg_namespace WHERE nspname='public') IS DISTINCT FROM (SELECT nspacl FROM prior_rate_acl)
 THEN RAISE EXCEPTION 'schema authority changed'; END IF;
END $acl$;
NOTIFY pgrst,'reload schema';
COMMIT;
