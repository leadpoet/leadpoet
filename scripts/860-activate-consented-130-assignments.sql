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

-- An idempotent replay must not require the funding threshold a second time.
CREATE TEMP TABLE rate_activation_needed ON COMMIT DROP AS
 SELECT strpos(pg_get_functiondef('public.collection_approved_job_price_v1()'::regprocedure),'prospective 13000 grants only')=0 AS needed;
DO $offered$
BEGIN
 IF public.collection_pool_reward_rate_bps_v1()<>13000 THEN RAISE EXCEPTION 'phase one is not active'; END IF;
END $offered$;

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
-- This temporary view is also the read-only operator preview. Finney's original
-- funded cohort identifies the usage window even if a signed state's valuation
-- was observed later than the boundary block. Unknown bills keep their holds.
CREATE TEMP VIEW rate_cutover_readiness AS
WITH decision_clock AS MATERIALIZED (SELECT clock_timestamp() AS checked_at), current_epoch AS MATERIALIZED (
 SELECT epoch,validated_at FROM public.collection_epoch_capacity
 WHERE epoch=(SELECT max(epoch) FROM public.collection_epoch_capacity) AND validated_at>(SELECT checked_at FROM decision_clock)-interval '5 minutes'
), closed AS MATERIALIZED (
 SELECT w.epoch-1 AS source FROM current_epoch e JOIN public.lab_arena_accepted_weight_states w
   ON w.network='finney' AND w.netuid=71 AND w.epoch BETWEEN e.epoch-5 AND e.epoch
 WHERE w.state_doc#>>'{reward_basis,schema_version}'='leadpoet.collection.fixed_run_quotes.v1'
   AND w.state_doc#>>'{reward_basis,source_epoch}'=(w.epoch-1)::text
   AND coalesce(w.state_doc#>>'{signature,signature_b64}','')<>''
   AND EXISTS(SELECT FROM public.collection_governed_jobs g JOIN public.collection_jobs j USING(job_id)
     WHERE g.budget_epoch=w.epoch-1 AND j.deepline_key_id IS NULL AND j.mode='live' AND j.batch_id LIKE 'pool-%'
       AND j.status='accepted' AND j.price_microusd>0 AND j.artifact_sha256 IS NOT NULL)
 ORDER BY source DESC LIMIT 3
), job_spend AS MATERIALIZED (
 SELECT g.budget_epoch,j.status,j.lease_expires_at,j.budget_microusd,g.model,g.route,
   bill.known,bill.unpriced
 FROM closed e JOIN public.collection_governed_jobs g ON g.budget_epoch=e.source
 JOIN public.collection_jobs j USING(job_id)
 CROSS JOIN LATERAL (
    SELECT coalesce(sum(r.cost_microusd),0)::bigint known,
      coalesce(sum(c.reserved_microusd) FILTER(WHERE r.cost_microusd IS NULL),0)::bigint unpriced
    FROM public.collection_calls c LEFT JOIN public.collection_call_receipts r USING(job_id,request_id)
    WHERE c.job_id=j.job_id AND c.key_id=j.openrouter_key_id AND c.provider='openrouter'
 ) bill
 WHERE j.mode='live' AND j.deepline_key_id IS NULL AND j.batch_id LIKE 'pool-%'
), costs AS (
 SELECT budget_epoch,sum(known) known,sum(greatest(known+unpriced,CASE WHEN status='running' AND
    lease_expires_at>(SELECT checked_at FROM decision_clock) THEN budget_microusd ELSE 0 END)) exposure
 FROM job_spend GROUP BY budget_epoch
), signed_keys AS MATERIALIZED (
 SELECT k.key_id,c.priority,p.account,p.shared_room,p.observed_at,
   least(public.collection_clipped_signed_room_v1(k.key_id,c.provider_room),c.provider_room) room
 FROM public.collection_funding_candidates_v1(NULL) c JOIN public.collection_keys k USING(key_id)
 JOIN public.collection_registrations r USING(registration_id) JOIN public.collection_provider_credit p USING(key_id)
 WHERE r.consent#>>'{body,terms_sha256}'='sha256:ad3c7fc141272eb55170f846c3d1437d11e407be7335614df00b9b4233ae554d'
   AND c.provider_room>0 AND p.account IS NOT NULL AND p.observed_at>(SELECT checked_at FROM decision_clock)-interval '15 minutes'
), active_routes AS MATERIALIZED (
 SELECT j.model,j.route,count(*) OVER(PARTITION BY j.model) route_count FROM job_spend j
 WHERE j.status='accepted' AND EXISTS(SELECT FROM signed_keys WHERE room>0) GROUP BY j.model,j.route
), routable AS MATERIALIZED (
 SELECT public.collection_routable_packs_v1((SELECT jsonb_object_agg(model,route) FROM active_routes WHERE route_count=1)) eligible
 WHERE EXISTS (SELECT FROM active_routes)
), draw_caps AS MATERIALIZED (
 SELECT a.model,a.route,min((b.budgets->>a.model)::bigint) cap
 FROM active_routes a CROSS JOIN routable f JOIN public.collection_hint_slots_v1() h ON f.eligible ? h.batch_id
 JOIN public.collection_batches b ON b.batch_id=h.batch_id
 WHERE h.model=a.model AND (a.route_count=1 OR EXISTS(
   SELECT FROM public.collection_jobs original JOIN public.collection_governed_jobs g USING(job_id)
    WHERE original.batch_id=h.batch_id AND original.model=a.model AND g.route=a.route AND original.status='accepted'
      AND NOT EXISTS(SELECT FROM public.collection_route_backoff hot WHERE hot.model=a.model AND hot.route=a.route
                     AND hot.unavailable_until>(SELECT checked_at FROM decision_clock))))
 GROUP BY a.model,a.route
), priced_routes AS MATERIALIZED (
 SELECT d.*,public.collection_unpriced_route_funds_v1(jsonb_build_object(d.model,d.route),d.cap)->'allowed'->d.model allowed
 FROM draw_caps d WHERE d.cap>0
), usable AS MATERIALIZED (
 SELECT s.* FROM signed_keys s WHERE EXISTS(SELECT FROM priced_routes d WHERE s.room>=d.cap AND (d.allowed IS NULL OR d.allowed ? (s.key_id::text)))
), wallets AS MATERIALIZED (
 SELECT u.account,
    sum(u.room) FILTER(WHERE u.shared_room IS NULL) per_key,
    sum(u.room) FILTER(WHERE u.shared_room IS NOT NULL) shared_keys,
    sum(u.room) FILTER(WHERE u.priority=1 AND u.shared_room IS NULL) ordinary_per_key,
    sum(u.room) FILTER(WHERE u.priority=1 AND u.shared_room IS NOT NULL) ordinary_shared
 FROM usable u GROUP BY u.account
), wallet_bounds AS (
 SELECT w.*,greatest(0,b.account_room-public.collection_credit_debits_v1(a.keys,b.observed_at)) wallet_room,
    CASE WHEN a.shared_at IS NOT NULL THEN greatest(0,a.shared_limit-public.collection_credit_debits_v1(a.keys,a.shared_at)) END shared_cap
 FROM wallets w CROSS JOIN LATERAL (
   SELECT p.account_room,p.observed_at FROM public.collection_provider_credit p
    JOIN public.collection_keys k USING(key_id) WHERE p.account=w.account AND k.provider='openrouter'
    AND p.observed_at>(SELECT checked_at FROM decision_clock)-interval '15 minutes' ORDER BY p.observed_at DESC,p.key_id LIMIT 1
 ) b CROSS JOIN LATERAL (
   SELECT array_agg(p.key_id) keys,min(p.observed_at) FILTER(WHERE fresh.shared_room IS NOT NULL) shared_at,
          min(fresh.shared_room) shared_limit FROM public.collection_provider_credit p JOIN public.collection_keys k USING(key_id)
   LEFT JOIN usable fresh ON fresh.key_id=p.key_id WHERE p.account=w.account AND k.provider='openrouter'
 ) a
), effective AS (
 SELECT least(wallet_room,coalesce(per_key,0)+least(coalesce(shared_keys,0),shared_cap)) usable_room,
        least(wallet_room,coalesce(ordinary_per_key,0)+least(coalesce(ordinary_shared,0),shared_cap)) normal_room FROM wallet_bounds
)
SELECT (SELECT count(*) FROM costs) AS epoch_count,
       (SELECT array_agg(budget_epoch ORDER BY budget_epoch) FROM costs) AS source_epochs,
       (SELECT ceil(avg(known))::bigint FROM costs) AS mean_observed_microusd,
       (SELECT ceil(avg(exposure))::bigint FROM costs) AS required_microusd,
       (SELECT count(*) FROM signed_keys) AS observed_low_keys,(SELECT count(*) FROM usable) AS viable_keys,
       (SELECT count(*) FROM effective) AS provider_wallets,
       (SELECT coalesce(sum(usable_room),0)::bigint FROM effective) AS usable_microusd,
       (SELECT coalesce(sum(normal_room),0)::bigint FROM effective) AS normal_microusd,
       (SELECT coalesce(sum(usable_room-normal_room),0)::bigint FROM effective) AS reserve_marginal_microusd,
       (SELECT min(cap) FROM priced_routes) AS cheapest_draw_microusd,
       least((SELECT validated_at+interval '5 minutes' FROM current_epoch),
             (SELECT min(observed_at)+interval '15 minutes' FROM usable)) AS evidence_valid_until;

DO $acl$
BEGIN
 IF NOT (SELECT had_create FROM prior_rate_acl) THEN REVOKE CREATE ON SCHEMA public FROM lab_arena_owner; END IF;
 IF (SELECT nspacl FROM pg_namespace WHERE nspname='public') IS DISTINCT FROM (SELECT nspacl FROM prior_rate_acl)
 THEN RAISE EXCEPTION 'schema authority changed'; END IF;
END $acl$;
-- No local balance change may race the cutover. The admission and enrollment
-- transaction locks above already exclude new jobs. Serialize native wallet
-- refreshes and actual debit/hold updates only during the final readiness read.
DO $funded$
DECLARE proof record;
BEGIN
 IF NOT (SELECT needed FROM rate_activation_needed) THEN RETURN; END IF;
 LOCK TABLE public.collection_provider_credit,public.collection_key_cost_totals IN SHARE MODE;
 -- Existing grants can be revoked outside enrollment. Protect the original
 -- candidate keys until commit; new grants can only increase available capacity.
 PERFORM 1 FROM public.collection_keys k JOIN public.collection_registrations r USING(registration_id)
 WHERE k.provider='openrouter' AND r.mode='live' AND k.revoked_at IS NULL AND r.revoked_at IS NULL
   AND r.consent#>>'{body,terms_sha256}'='sha256:ad3c7fc141272eb55170f846c3d1437d11e407be7335614df00b9b4233ae554d'
 ORDER BY r.registration_id,k.key_id FOR SHARE OF r,k;
 SELECT * INTO STRICT proof FROM rate_cutover_readiness;
 IF proof.epoch_count<>3 OR coalesce(proof.required_microusd,0)<=0 OR proof.viable_keys<1
    OR proof.usable_microusd<proof.required_microusd
    OR proof.evidence_valid_until IS NULL OR proof.evidence_valid_until<=clock_timestamp() THEN
  RAISE EXCEPTION 'insufficient 13000 full-epoch funding: epochs %, usable %, required %, viable keys %',
    proof.epoch_count,proof.usable_microusd,proof.required_microusd,proof.viable_keys;
 END IF;
END $funded$;
NOTIFY pgrst,'reload schema';
COMMIT;
