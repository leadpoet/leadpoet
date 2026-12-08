-- A change to the reward multiplier no longer makes funded sandbox keys ineligible.
--
-- Since 860, only grants signed on the 1.30x text could fund new work, so moving
-- the rate stranded every funded key signed at the old rate. Now every active
-- sandbox grant signed on a known standing text can fund work again, and each
-- run is stamped with the rate that grant agreed to:
--   * fixed-rate texts keep their signed rate (1.50x, 1.30x; no live grant is
--     on the 1.25x text and none can enroll on it);
--   * the published-rate text (c79aafad) earns the rate published by
--     collection_pool_reward_rate_bps_v1() when the run is authorized, if that
--     rate is a two-decimal multiplier from 1.00x to 2.00x.
-- That function stays the one place that sets the multiplier. A job keeps the
-- rate it was authorized at; later rate changes never touch it. Settlement checks
-- accept any rate from 1.00x to 2.00x instead of a fixed list. The epoch governor
-- converts remaining emissions at the highest rate a live grant can earn, so
-- spending never outruns emissions. Ranked evaluation waves still require a 1.30x
-- payer, as their frozen specs do. Payer order, priorities, spending limits,
-- provider balances, revocation, research scopes and earlier jobs are unchanged.
BEGIN;
SET LOCAL search_path=pg_catalog;
SET LOCAL lock_timeout='5s';
SET LOCAL statement_timeout='60s';
SELECT pg_advisory_xact_lock(hashtextextended('collection_claim:finney:71',0));
SELECT pg_advisory_xact_lock(hashtextextended('collection_pool_registration',0));
CREATE TEMP TABLE rate_free_acl ON COMMIT DROP AS
 SELECT nspacl,has_schema_privilege('lab_arena_owner','public','CREATE') had_create FROM pg_namespace WHERE nspname='public';
GRANT CREATE ON SCHEMA public TO lab_arena_owner;

CREATE OR REPLACE FUNCTION pg_temp.rate_free_patch(fn regprocedure, prior text, replacement text, matches integer DEFAULT 1) RETURNS void
LANGUAGE plpgsql AS $$
DECLARE source text; attrs jsonb;
BEGIN
 SELECT pg_get_functiondef(p.oid),to_jsonb(p)-'prosrc' INTO STRICT source,attrs FROM pg_proc p
 WHERE p.oid=fn AND p.proowner='lab_arena_owner'::regrole;
 IF strpos(source,prior)=0 AND cardinality(string_to_array(source,replacement))=matches+1 THEN RETURN; END IF;
 IF cardinality(string_to_array(source,prior))<>matches+1 THEN RAISE EXCEPTION 'unexpected rate contract in % near %',fn,left(prior,96); END IF;
 EXECUTE replace(source,prior,replacement);
 IF (SELECT to_jsonb(p)-'prosrc' FROM pg_proc p WHERE p.oid=fn) IS DISTINCT FROM attrs
 THEN RAISE EXCEPTION 'function authority changed in %',fn; END IF;
END $$;
-- Keep a pinned digest of a patched function current, as 860 did.
CREATE OR REPLACE FUNCTION pg_temp.rate_free_repin(fn regprocedure, pinned regprocedure, prior_digest text) RETURNS void
LANGUAGE plpgsql AS $$
DECLARE current_digest text;
BEGIN
 SELECT encode(sha256(convert_to(prosrc,'UTF8')),'hex') INTO STRICT current_digest FROM pg_proc WHERE oid=pinned;
 IF current_digest<>prior_digest THEN PERFORM pg_temp.rate_free_patch(fn,prior_digest,current_digest); END IF;
END $$;

-- The rate each standing grant earns on a run authorized now. NULL: not a sandbox funding grant.
CREATE OR REPLACE FUNCTION public.collection_standing_grant_rate_bps_v1(p_terms text) RETURNS integer
LANGUAGE sql STABLE SECURITY DEFINER SET search_path=pg_catalog AS $$
 SELECT CASE p_terms
  WHEN 'sha256:c79aafad66562b580590687bc50b5b133e7c51f0083bc8148f824c1698b2ab50' THEN
   (SELECT rate FROM public.collection_pool_reward_rate_bps_v1() rate WHERE rate BETWEEN 10000 AND 20000 AND rate%100=0)
  WHEN 'sha256:ad3c7fc141272eb55170f846c3d1437d11e407be7335614df00b9b4233ae554d' THEN 13000
  WHEN 'sha256:29c76e6f5d945c6e68821a331423395a3445d37c2f9d8943dab79433e8b608bc' THEN 15000
 END
$$;
-- The highest rate any live sandbox grant can earn now, for converting emissions into spend.
CREATE OR REPLACE FUNCTION public.collection_standing_max_rate_bps_v1() RETURNS integer
LANGUAGE sql STABLE SECURITY DEFINER SET search_path=pg_catalog AS $$
 SELECT greatest(public.collection_pool_reward_rate_bps_v1(),
   (SELECT max(public.collection_standing_grant_rate_bps_v1(r.consent#>>'{body,terms_sha256}'))
      FROM public.collection_registrations r
     WHERE r.mode='live' AND r.revoked_at IS NULL AND r.consent#>>'{body,task_scope}'='sales_sandbox'))
$$;
DO $own$
DECLARE fn regprocedure;
BEGIN
 FOREACH fn IN ARRAY ARRAY['public.collection_standing_grant_rate_bps_v1(text)'::regprocedure,
                           'public.collection_standing_max_rate_bps_v1()'::regprocedure] LOOP
  EXECUTE format('ALTER FUNCTION %s OWNER TO lab_arena_owner',fn);
  EXECUTE format('REVOKE ALL ON FUNCTION %s FROM PUBLIC,anon,authenticated,service_role',fn);
 END LOOP;
 IF public.collection_standing_grant_rate_bps_v1('sha256:c79aafad66562b580590687bc50b5b133e7c51f0083bc8148f824c1698b2ab50') IS NULL
 THEN RAISE EXCEPTION 'published rate out of range'; END IF;
END $own$;

-- Eligibility: any known standing text, not only the 1.30x one.
SELECT pg_temp.rate_free_patch('public.collection_funding_candidates_v1(integer)',
 $o$r.consent#>>'{body,task_scope}'='sales_sandbox' AND r.consent#>>'{body,terms_sha256}'='sha256:ad3c7fc141272eb55170f846c3d1437d11e407be7335614df00b9b4233ae554d'$o$,
 $n$r.consent#>>'{body,task_scope}'='sales_sandbox' AND public.collection_standing_grant_rate_bps_v1(r.consent#>>'{body,terms_sha256}') IS NOT NULL$n$);
SELECT pg_temp.rate_free_patch('public.collection_spare_grants_v1(bigint)',
 $o$r.consent#>>'{body,task_scope}'='sales_sandbox' AND r.consent#>>'{body,terms_sha256}'='sha256:ad3c7fc141272eb55170f846c3d1437d11e407be7335614df00b9b4233ae554d'$o$,
 $n$r.consent#>>'{body,task_scope}'='sales_sandbox' AND public.collection_standing_grant_rate_bps_v1(r.consent#>>'{body,terms_sha256}') IS NOT NULL$n$);
SELECT pg_temp.rate_free_patch('public.collection_hint_lower_ranks_closed_v1()',
 $o$r.consent#>>'{body,task_scope}'='sales_sandbox' AND r.consent#>>'{body,terms_sha256}'='sha256:ad3c7fc141272eb55170f846c3d1437d11e407be7335614df00b9b4233ae554d'$o$,
 $n$r.consent#>>'{body,task_scope}'='sales_sandbox' AND public.collection_standing_grant_rate_bps_v1(r.consent#>>'{body,terms_sha256}') IS NOT NULL$n$);
SELECT pg_temp.rate_free_patch('public.collection_governed_claim_v1(uuid,text,text,text,text,jsonb,jsonb,jsonb,jsonb,text,text,bigint,jsonb)',
 $o$AND r.consent#>>'{body,terms_sha256}'='sha256:ad3c7fc141272eb55170f846c3d1437d11e407be7335614df00b9b4233ae554d' AND capacity.available>=spending$o$,
 $n$AND public.collection_standing_grant_rate_bps_v1(r.consent#>>'{body,terms_sha256}') IS NOT NULL AND capacity.available>=spending$n$,2);
SELECT pg_temp.rate_free_patch('public.collection_governed_claim_v1(uuid,text,text,text,text,jsonb,jsonb,jsonb,jsonb,text,text,bigint,jsonb)',
 $o$AND r.consent#>>'{body,terms_sha256}'='sha256:ad3c7fc141272eb55170f846c3d1437d11e407be7335614df00b9b4233ae554d')) AND r.revoked_at IS NULL$o$,
 $n$AND public.collection_standing_grant_rate_bps_v1(r.consent#>>'{body,terms_sha256}')=13000)) AND r.revoked_at IS NULL$n$,2);
SELECT pg_temp.rate_free_patch('public.collection_governed_claim_v1(uuid,text,text,text,text,jsonb,jsonb,jsonb,jsonb,text,text,bigint,jsonb)',
 $o$     available:=least(available,
         trunc(greatest(0,gov_limit-public.collection_epoch_liability_v1(p_epoch))::numeric*10000/13000)::bigint);$o$,
 $n$     available:=least(available,
         trunc(greatest(0,gov_limit-public.collection_epoch_liability_v1(p_epoch))::numeric*10000/public.collection_standing_max_rate_bps_v1())::bigint);$n$);
SELECT pg_temp.rate_free_repin('public.collection_governed_claim_v1(uuid,text,text,text,text,jsonb,jsonb,jsonb,jsonb,text,text,bigint,jsonb)',
 'public.collection_funding_candidates_v1(integer)','c05abd07b4176fe11b91f721d2a95029c792b6b5fe68e066f3c838c8f91bf3c0');
SELECT pg_temp.rate_free_repin('public.collection_hint_lower_ranks_closed_v1()',
 'public.collection_spare_grants_v1(bigint)','3a5f36369065109dcb995f5307ba4b31d2c9fe02bbe51c2b4ad020f366a18b5d');

-- Each new run carries its grant's rate; an update keeps the rate it was authorized at.
SELECT pg_temp.rate_free_patch('public.collection_approved_job_price_v1()',
 $o$AND r.consent#>>'{body,task_scope}'='sales_sandbox' AND r.consent#>>'{body,terms_sha256}'='sha256:ad3c7fc141272eb55170f846c3d1437d11e407be7335614df00b9b4233ae554d'$o$,
 $n$AND r.consent#>>'{body,task_scope}'='sales_sandbox' AND public.collection_standing_grant_rate_bps_v1(r.consent#>>'{body,terms_sha256}') IS NOT NULL$n$);
SELECT pg_temp.rate_free_patch('public.collection_approved_job_price_v1()',
 $o$   NEW.reward_rate_bps:=13000; -- signed sandbox grant checked above$o$,
 $n$   IF TG_OP='UPDATE' AND OLD.reward_rate_bps IS NOT NULL THEN NEW.reward_rate_bps:=OLD.reward_rate_bps;
   ELSE SELECT public.collection_standing_grant_rate_bps_v1(r.consent#>>'{body,terms_sha256}') INTO STRICT NEW.reward_rate_bps
     FROM public.collection_registrations r WHERE r.registration_id=NEW.registration_id; -- signed sandbox grant checked above
   END IF;$n$);

-- New sandbox grants may sign the published-rate text.
SELECT pg_temp.rate_free_patch('public.collection_register_v1(uuid,text,text,text,jsonb,bigint,jsonb,jsonb)',
 $o$      AND p_consent#>>'{body,terms_sha256}'='sha256:ad3c7fc141272eb55170f846c3d1437d11e407be7335614df00b9b4233ae554d'
$o$,
 $n$      AND p_consent#>>'{body,terms_sha256}' IN ('sha256:ad3c7fc141272eb55170f846c3d1437d11e407be7335614df00b9b4233ae554d','sha256:c79aafad66562b580590687bc50b5b133e7c51f0083bc8148f824c1698b2ab50')
$n$);

-- Settlement and refill accept any rate from 1.00x to 2.00x.
SELECT pg_temp.rate_free_patch('public.collection_job_payees_v1(public.collection_jobs)',
 $o$OR j.reward_rate_bps NOT IN (13000,15000)$o$, $n$OR j.reward_rate_bps NOT BETWEEN 10000 AND 20000$n$);
SELECT pg_temp.rate_free_patch('public.collection_loss_limited_keys_v1(jsonb)',
 $o$WHEN j.reward_rate_bps IS NULL OR j.reward_rate_bps NOT IN (13000,15000) THEN NULL$o$,
 $n$WHEN j.reward_rate_bps IS NULL OR j.reward_rate_bps NOT BETWEEN 10000 AND 20000 THEN NULL$n$);
SELECT pg_temp.rate_free_patch('public.collection_worker_cohorts_v1(integer,timestamp with time zone)',
 $o$AND j.reward_rate_bps IN (12500,13000,15000)$o$, $n$AND j.reward_rate_bps BETWEEN 10000 AND 20000$n$);
SELECT pg_temp.rate_free_patch('public.collection_auto_refill_v1()',
 $o$OR rate IS DISTINCT FROM 13000 OR$o$, $n$OR rate IS NULL OR rate NOT BETWEEN 10000 AND 20000 OR$n$);

-- Every existing row already passed the narrower 13000/15000 check, so the wider
-- check is added without a table scan under the exclusive lock. New and updated
-- rows are checked. Postgres stores the new check as ... AND (((reward_rate_bps)::integer % 100) = 0).
DO $constraint$
BEGIN
 IF NOT EXISTS (SELECT FROM pg_constraint WHERE conrelid='public.collection_jobs'::regclass AND conname='collection_standing_job_rate'
     AND strpos(pg_get_constraintdef(oid),' % 100) = 0)')>0) THEN
   IF NOT EXISTS (SELECT FROM pg_constraint WHERE conrelid='public.collection_jobs'::regclass AND conname='collection_standing_job_rate'
       AND convalidated AND strpos(pg_get_constraintdef(oid),'ARRAY[13000, 15000]')>0) THEN RAISE EXCEPTION 'unexpected job rate constraint'; END IF;
   ALTER TABLE public.collection_jobs ADD CONSTRAINT collection_standing_job_rate_range CHECK (reward_rate_bps IS NULL OR
     (mode='live' AND batch_id ~ '^pool-[a-f0-9]{64}$' AND reward_rate_bps BETWEEN 10000 AND 20000 AND reward_rate_bps%100=0)) NOT VALID;
   ALTER TABLE public.collection_jobs DROP CONSTRAINT collection_standing_job_rate;
   ALTER TABLE public.collection_jobs RENAME CONSTRAINT collection_standing_job_rate_range TO collection_standing_job_rate;
 END IF;
END $constraint$;

DO $acl$
BEGIN
 IF NOT (SELECT had_create FROM pg_temp.rate_free_acl) THEN REVOKE CREATE ON SCHEMA public FROM lab_arena_owner; END IF;
 IF (SELECT nspacl FROM pg_namespace WHERE nspname='public') IS DISTINCT FROM (SELECT nspacl FROM pg_temp.rate_free_acl)
 THEN RAISE EXCEPTION 'schema authority changed'; END IF;
END $acl$;
NOTIFY pgrst,'reload schema';
COMMIT;
