-- Enable live_gtm_research standing pool scope (OpenRouter + Deepline at 1.50x settled spend).
-- Existing sales_sandbox grants, terms hashes, job records, charges and finalized rewards are untouched.
BEGIN;
SET LOCAL search_path=pg_catalog;
SET LOCAL lock_timeout='5s';
SET LOCAL statement_timeout='60s';
SELECT pg_advisory_xact_lock(hashtextextended('collection_claim:finney:71',0));
SELECT pg_advisory_xact_lock(hashtextextended('collection_pool_registration',0));

CREATE FUNCTION pg_temp.research_pool_patch(fn regprocedure, before_text text, after_text text)
 RETURNS void LANGUAGE plpgsql AS $$
DECLARE
 body text;
 prior jsonb;
 defaults text;
 retained integer := cardinality(string_to_array(after_text, before_text)) - 1;
BEGIN
 SELECT pg_get_functiondef(p.oid),
        to_jsonb(p)-ARRAY['prosrc','proargdefaults'],
        pg_get_expr(p.proargdefaults,0)
 INTO STRICT body, prior, defaults
 FROM pg_proc p
 WHERE p.oid=fn AND p.prosecdef AND p.proowner='lab_arena_owner'::regrole;

 IF cardinality(string_to_array(body, before_text))=2 AND strpos(body, after_text)=0 THEN
   EXECUTE replace(body, before_text, after_text);
 ELSIF cardinality(string_to_array(body, before_text))=retained+1
       AND cardinality(string_to_array(body, after_text))=2 THEN
   NULL; -- Exact already-applied state supports an idempotent migration retry.
 ELSE
   RAISE EXCEPTION '798 unexpected predecessor for %', fn;
 END IF;

 IF (SELECT to_jsonb(p)-ARRAY['prosrc','proargdefaults'] FROM pg_proc p WHERE p.oid=fn) IS DISTINCT FROM prior
    OR (SELECT pg_get_expr(p.proargdefaults,0) FROM pg_proc p WHERE p.oid=fn) IS DISTINCT FROM defaults THEN
   RAISE EXCEPTION '798 changed function authority for %', fn;
 END IF;
END $$;

DO $constraints_and_indexes$
DECLARE
 sales_terms constant text := 'sha256:1655fcba4ba721aa1559c073e1430853450b1771ebf2dea7c74c5a74c4768df1';
 research_terms constant text := 'sha256:3b6ed7b701f34933db3e7ff01597761584fe1b89e1fc8ad8496d3ecfbca5783d';
 batch_def text;
 idx_def text;
BEGIN
 SELECT pg_get_constraintdef(oid) INTO STRICT batch_def
 FROM pg_constraint
 WHERE conrelid='public.collection_batches'::regclass AND conname='collection_batches_check';

 IF position(research_terms IN batch_def)=0 THEN
   IF position(sales_terms IN batch_def)=0 THEN
     RAISE EXCEPTION '798 unexpected collection_batches_check definition';
   END IF;
   ALTER TABLE public.collection_batches DROP CONSTRAINT collection_batches_check;
   ALTER TABLE public.collection_batches ADD CONSTRAINT collection_batches_check CHECK (
    jsonb_typeof(models)='array' AND
    CASE WHEN batch_id ~ '^pool-[a-f0-9]{64}$' THEN mode='live'
         AND experiment_terms_hash IN (
           'sha256:1655fcba4ba721aa1559c073e1430853450b1771ebf2dea7c74c5a74c4768df1',
           'sha256:3b6ed7b701f34933db3e7ff01597761584fe1b89e1fc8ad8496d3ecfbca5783d'
         )
         AND jsonb_array_length(models)=jsonb_array_length(scenario_ids) AND jsonb_array_length(models) BETWEEN 1 AND 4096
         WHEN experiment_terms_hash IS NULL AND batch_id ~ '^dv-[a-f0-9]{64}$'
         THEN mode='live' AND jsonb_array_length(models) BETWEEN 1 AND 6
         WHEN experiment_terms_hash IS NULL THEN jsonb_array_length(models)=6
         ELSE mode IN ('pilot','live') AND batch_id ~ '^xp-[0-9a-f]{64}$' AND experiment_terms_hash ~ '^sha256:[0-9a-f]{64}$'
         AND jsonb_array_length(models)=jsonb_array_length(scenario_ids) AND jsonb_array_length(models) BETWEEN 1 AND 4096 END);
 END IF;

 SELECT indexdef INTO STRICT idx_def
 FROM pg_indexes
 WHERE schemaname='public' AND tablename='collection_registrations' AND indexname='collection_active_miner';

 IF position('live_gtm_research' IN idx_def)=0 THEN
   DROP INDEX public.collection_active_miner;
   CREATE UNIQUE INDEX collection_active_miner ON public.collection_registrations(miner_hotkey,mode)
    WHERE revoked_at IS NULL AND (mode <> 'live' OR coalesce(consent#>>'{body,task_scope}','') NOT IN ('sales_sandbox','live_gtm_research'));
 END IF;
END $constraints_and_indexes$;

DO $functions$
DECLARE
 reg regprocedure := 'public.collection_register_v1(uuid,text,text,text,jsonb,bigint,jsonb,jsonb)'::regprocedure;
 claim regprocedure := 'public.collection_governed_claim_v1(uuid,text,text,text,text,jsonb,jsonb,jsonb,jsonb,text,text,bigint,jsonb)'::regprocedure;
 guard regprocedure := 'public.collection_approved_job_price_v1()'::regprocedure;
 avail regprocedure := 'public.collection_pool_available_v1(uuid,uuid)'::regprocedure;
 reserve_fn regprocedure := 'public.collection_reserve_call_v1(uuid,text,text,text,text,bigint)'::regprocedure;
 bill_fn regprocedure := 'public.collection_verified_generator_bill_v1(uuid)'::regprocedure;
 statement_fn regprocedure := 'public.collection_statement_v1(text,text)'::regprocedure;
 consents_fn regprocedure := 'public.collection_training_consents_v1(text)'::regprocedure;
 vault_consume regprocedure := to_regprocedure('public.collection_consume_vault_call_v1(uuid,text,text,text,text,text,text,text,bigint,uuid)');
 reg_body text;
 claim_body text;
 headroom_block text := $headroom$IF research_pool THEN
       SELECT coalesce(max(room),0),coalesce(max(room) FILTER(WHERE priority=1),0)
       INTO available,normal_funds
       FROM (
         SELECT (r.consent#>>'{body,priority}')::integer priority,
           public.collection_pool_available_v1(o.key_id,NULL) room
         FROM public.collection_registrations r
         JOIN public.collection_keys o ON o.registration_id=r.registration_id AND o.provider='openrouter' AND o.miner_hotkey=r.miner_hotkey AND o.revoked_at IS NULL
         JOIN public.collection_keys d ON d.registration_id=r.registration_id AND d.provider='deepline' AND d.miner_hotkey=r.miner_hotkey AND d.revoked_at IS NULL
         WHERE r.mode='live' AND r.revoked_at IS NULL
           AND r.consent#>>'{body,task_scope}'='live_gtm_research'
           AND r.consent#>>'{body,terms_sha256}'=p_terms_hash
           AND NOT EXISTS (SELECT FROM public.collection_calls c JOIN public.collection_call_receipts rc USING(job_id,request_id)
              WHERE c.key_id IN (o.key_id,d.key_id) AND rc.http_status IN(401,402) AND c.created_at>statement_timestamp()-interval '1 hour')
       ) research_funds;
       available:=least(available,trunc(greatest(0,gov_limit-public.collection_epoch_liability_v1(p_epoch))::numeric*10000/15000)::bigint);
     END IF;
     $headroom$;
BEGIN
 -- 1. collection_register_v1: allow live_gtm_research consent + optional deepline key row.
 PERFORM pg_temp.research_pool_patch(
   reg,
   $old$coalesce(p_consent#>>'{body,task_scope}'='sales_sandbox',false)$old$,
   $new$coalesce(p_consent#>>'{body,task_scope}' IN ('sales_sandbox','live_gtm_research'),false)$new$
 );

 SELECT pg_get_functiondef(reg) INTO STRICT reg_body;
 IF strpos(reg_body, 'replaces_registration_id') > 0 THEN
   PERFORM pg_temp.research_pool_patch(
     reg,
     $old$IF p_mode IS DISTINCT FROM 'live' OR p_consent#>>'{body,task_scope}' IS DISTINCT FROM 'sales_sandbox'$old$,
     $new$IF p_mode IS DISTINCT FROM 'live' OR coalesce(p_consent#>>'{body,task_scope}','') NOT IN ('sales_sandbox','live_gtm_research')$new$
   );
   PERFORM pg_temp.research_pool_patch(
     reg,
     $old$AND mode='live' AND consent#>>'{body,task_scope}'='sales_sandbox' AND revoked_at IS NULL$old$,
     $new$AND mode='live' AND consent#>>'{body,task_scope}'=p_consent#>>'{body,task_scope}' AND revoked_at IS NULL$new$
   );
 END IF;

 IF strpos(reg_body, 'owner_coldkey IS DISTINCT FROM p_owner') > 0 THEN
   PERFORM pg_temp.research_pool_patch(
     reg,
     $old$AND (p_mode <> 'live' OR p_consent#>>'{body,task_scope}' IS DISTINCT FROM 'sales_sandbox'
          OR consent#>>'{body,task_scope}' IS DISTINCT FROM 'sales_sandbox' OR owner_coldkey IS DISTINCT FROM p_owner))$old$,
     $new$AND (p_mode <> 'live' OR coalesce(p_consent#>>'{body,task_scope}','') NOT IN ('sales_sandbox','live_gtm_research')
          OR coalesce(consent#>>'{body,task_scope}','') NOT IN ('sales_sandbox','live_gtm_research') OR owner_coldkey IS DISTINCT FROM p_owner))$new$
   );
 END IF;

 IF strpos(reg_body, 'replaces_registration_id') > 0 THEN
   PERFORM pg_temp.research_pool_patch(
     reg,
     $old$THEN RETURN jsonb_build_object('error','collection_consent_invalid'); END IF;
 ELSIF NOT coalesce(($old$,
     $new$THEN RETURN jsonb_build_object('error','collection_consent_invalid'); END IF;
 ELSIF p_consent#>>'{body,task_scope}'='live_gtm_research' THEN
   IF NOT coalesce(p_mode='live'
      AND p_consent->>'round_id'='finney:71:locked-collection:live'
      AND p_consent->>'scope'='lab_arena.collection.register.v1' AND p_consent->>'hotkey'=p_hotkey
      AND jsonb_typeof(p_consent->'body')='object'
      AND (p_consent->'body')-ARRAY['terms_sha256','task_scope','credentials_sha256','priority','spend_limit_microusd','replaces_registration_id']='{}'::jsonb
      AND p_consent#>>'{body,terms_sha256}'='sha256:3b6ed7b701f34933db3e7ff01597761584fe1b89e1fc8ad8496d3ecfbca5783d'
      AND p_consent#>>'{body,credentials_sha256}' ~ '^sha256:[a-f0-9]{64}$'
      AND jsonb_typeof(p_consent#>'{body,spend_limit_microusd}')='number'
      AND p_consent#>>'{body,spend_limit_microusd}'=p_cap::text AND p_cap BETWEEN 1 AND 10000000000
      AND jsonb_typeof(p_consent#>'{body,priority}')='number' AND p_consent#>>'{body,priority}' IN ('0','1')
      AND jsonb_typeof(p_openrouter)='object'
      AND (p_deepline IS NULL OR p_deepline='null'::jsonb OR jsonb_typeof(p_deepline)='object'),false)
   THEN RETURN jsonb_build_object('error','collection_consent_invalid'); END IF;
 ELSIF NOT coalesce(($new$
   );
 ELSE
   PERFORM pg_temp.research_pool_patch(
     reg,
     $old$THEN RETURN jsonb_build_object('error','collection_consent_invalid'); END IF;
 ELSIF NOT coalesce(($old$,
     $new$THEN RETURN jsonb_build_object('error','collection_consent_invalid'); END IF;
 ELSIF p_consent#>>'{body,task_scope}'='live_gtm_research' THEN
   IF NOT coalesce(p_mode='live'
      AND p_consent->>'round_id'='finney:71:locked-collection:live'
      AND p_consent->>'scope'='lab_arena.collection.register.v1' AND p_consent->>'hotkey'=p_hotkey
      AND jsonb_typeof(p_consent->'body')='object'
      AND (p_consent->'body')-ARRAY['terms_sha256','task_scope','credentials_sha256','priority','spend_limit_microusd']='{}'::jsonb
      AND p_consent#>>'{body,terms_sha256}'='sha256:3b6ed7b701f34933db3e7ff01597761584fe1b89e1fc8ad8496d3ecfbca5783d'
      AND p_consent#>>'{body,credentials_sha256}' ~ '^sha256:[a-f0-9]{64}$'
      AND jsonb_typeof(p_consent#>'{body,spend_limit_microusd}')='number'
      AND p_consent#>>'{body,spend_limit_microusd}'=p_cap::text AND p_cap BETWEEN 1 AND 10000000000
      AND jsonb_typeof(p_consent#>'{body,priority}')='number' AND p_consent#>>'{body,priority}' IN ('0','1')
      AND jsonb_typeof(p_openrouter)='object'
      AND (p_deepline IS NULL OR p_deepline='null'::jsonb OR jsonb_typeof(p_deepline)='object'),false)
   THEN RETURN jsonb_build_object('error','collection_consent_invalid'); END IF;
 ELSIF NOT coalesce(($new$
   );
 END IF;

 PERFORM pg_temp.research_pool_patch(
   reg,
   $old$p_openrouter->>'fingerprint',p_openrouter->>'ciphertext_b64');$old$,
   $new$p_openrouter->>'fingerprint',p_openrouter->>'ciphertext_b64');
 IF p_mode='live' AND p_consent#>>'{body,task_scope}'='live_gtm_research' AND jsonb_typeof(p_deepline)='object' THEN
   INSERT INTO public.collection_keys(key_id,registration_id,provider,miner_hotkey,submission_id,daily_cap_microusd,fingerprint,ciphertext_b64)
   VALUES((p_deepline->>'key_id')::uuid,p_id,'deepline',p_hotkey,'collection:'||p_id::text,p_cap,
          p_deepline->>'fingerprint',p_deepline->>'ciphertext_b64');
 END IF;$new$
 );

 SELECT pg_get_functiondef(reg) INTO STRICT reg_body;
 IF strpos(reg_body, 'provider_credit') > 0 THEN
   PERFORM pg_temp.research_pool_patch(
     reg,
     $old$IF p_mode='live' AND p_consent#>>'{body,task_scope}'='sales_sandbox' AND p_openrouter ? 'provider_credit' THEN$old$,
     $new$IF p_mode='live' AND p_consent#>>'{body,task_scope}' IN ('sales_sandbox','live_gtm_research') AND p_openrouter ? 'provider_credit' THEN$new$
   );
 END IF;

 -- 2. Shared lifetime pool accounting & billing across OpenRouter + Deepline for live_gtm_research jobs.
 PERFORM pg_temp.research_pool_patch(
   avail,
   $old$LEFT JOIN public.collection_calls c ON c.job_id=j.job_id AND c.key_id=p_key$old$,
   $new$LEFT JOIN public.collection_calls c ON c.job_id=j.job_id AND c.key_id IN (p_key,j.deepline_key_id)$new$
 );

 PERFORM pg_temp.research_pool_patch(
   reserve_fn,
   $old$IF p_provider<>'openrouter' OR public.collection_pool_available_v1(k.key_id,j.job_id)<p_amount THEN$old$,
   $new$IF (p_provider<>'openrouter' AND (p_provider<>'deepline' OR j.deepline_key_id IS NULL)) OR public.collection_pool_available_v1(j.openrouter_key_id,j.job_id)<p_amount THEN$new$
 );

 PERFORM pg_temp.research_pool_patch(
   bill_fn,
   $old$HAVING bool_and(c.provider='openrouter' AND c.key_id=j.openrouter_key_id$old$,
   $new$HAVING bool_and(((c.provider='openrouter' AND c.key_id=j.openrouter_key_id) OR (j.batch_id ~ '^pool-[a-f0-9]{64}$' AND j.deepline_key_id IS NOT NULL AND c.provider='deepline' AND c.key_id=j.deepline_key_id))$new$
 );

 PERFORM pg_temp.research_pool_patch(
   statement_fn,
   $old$CASE WHEN r.consent#>>'{body,task_scope}'='sales_sandbox' THEN$old$,
   $new$CASE WHEN r.consent#>>'{body,task_scope}' IN ('sales_sandbox','live_gtm_research') THEN$new$
 );

 PERFORM pg_temp.research_pool_patch(
   consents_fn,
   $old$CASE WHEN r.consent#>>'{body,task_scope}'='sales_sandbox' THEN$old$,
   $new$CASE WHEN r.consent#>>'{body,task_scope}' IN ('sales_sandbox','live_gtm_research') THEN$new$
 );

 IF vault_consume IS NOT NULL THEN
   PERFORM pg_temp.research_pool_patch(
     vault_consume,
     $old$AND r.consent#>>'{body,task_scope}'='sales_sandbox') THEN RETURN NULL; END IF;$old$,
     $new$AND r.consent#>>'{body,task_scope}' IN ('sales_sandbox','live_gtm_research')) THEN RETURN NULL; END IF;$new$
   );
 END IF;

 -- 3. collection_approved_job_price_v1: enforce live_gtm_research terms, research-* scenario, and 15000 bps rate.
 PERFORM pg_temp.research_pool_patch(
   guard,
   $old$IF NEW.batch_id ~ '^pool-[a-f0-9]{64}$' THEN
   IF NEW.mode<>'live' OR NEW.price_microusd<>0 OR NEW.deepline_key_id IS NOT NULL$old$,
   $new$IF NEW.batch_id ~ '^pool-[a-f0-9]{64}$' THEN
   IF NEW.deepline_key_id IS NOT NULL THEN
     IF NEW.mode<>'live' OR NEW.price_microusd<>0 OR NEW.scenario_id !~ '^research-[A-Za-z0-9_-]{1,96}$' OR NOT EXISTS(
      SELECT FROM public.collection_batches b JOIN public.collection_registrations r ON r.registration_id=NEW.registration_id
      JOIN public.collection_keys k ON k.registration_id=r.registration_id AND k.key_id=NEW.openrouter_key_id
      JOIN public.collection_keys d ON d.registration_id=r.registration_id AND d.key_id=NEW.deepline_key_id
      WHERE b.batch_id=NEW.batch_id AND b.mode='live' AND b.harness_commit=NEW.harness_commit
       AND b.experiment_terms_hash='sha256:3b6ed7b701f34933db3e7ff01597761584fe1b89e1fc8ad8496d3ecfbca5783d'
       AND b.scenario_ids->>(NEW.slot::int)=NEW.scenario_id AND b.models->>(NEW.slot::int)=NEW.model
       AND (b.budgets->>NEW.model)::bigint=NEW.budget_microusd AND b.prices->NEW.model='0'::jsonb
       AND r.mode='live' AND r.miner_hotkey=NEW.miner_hotkey
       AND k.provider='openrouter' AND k.miner_hotkey=r.miner_hotkey
       AND d.provider='deepline' AND d.miner_hotkey=r.miner_hotkey
       AND r.consent#>>'{body,task_scope}'='live_gtm_research' AND r.consent#>>'{body,terms_sha256}'=b.experiment_terms_hash
       AND r.revoked_at IS NULL AND k.revoked_at IS NULL AND d.revoked_at IS NULL AND public.collection_pool_active_v1()
     ) THEN RAISE EXCEPTION 'invalid standing-funded job'; END IF;
     NEW.reward_rate_bps:=15000;
     RETURN NEW;
   END IF;
   IF NEW.mode<>'live' OR NEW.price_microusd<>0 OR NEW.deepline_key_id IS NOT NULL$new$
 );

 -- 4. collection_governed_claim_v1: admit research-* scenarios under live_gtm_research terms and lease openrouter + deepline keys.
 PERFORM pg_temp.research_pool_patch(
   claim,
   $old$pooled boolean := p_batch ~ '^pool-[0-9a-f]{64}$';$old$,
   $new$pooled boolean := p_batch ~ '^pool-[0-9a-f]{64}$';
 research_pool boolean := pooled AND p_terms_hash = 'sha256:3b6ed7b701f34933db3e7ff01597761584fe1b89e1fc8ad8496d3ecfbca5783d';
 chosen_deepline uuid := NULL;$new$
 );

 SELECT pg_get_functiondef(claim) INTO STRICT claim_body;
 IF strpos(claim_body, 'collection_trainable_scenario_v1') > 0 THEN
   PERFORM pg_temp.research_pool_patch(
     claim,
     $old$AND NOT (pooled AND p_mode='live' AND public.collection_trainable_scenario_v1(s.id)))$old$,
     $new$AND NOT (pooled AND p_mode='live' AND CASE WHEN research_pool THEN s.id ~ '^research-[A-Za-z0-9_-]{1,96}$' ELSE public.collection_trainable_scenario_v1(s.id) END))$new$
   );
   PERFORM pg_temp.research_pool_patch(
     claim,
     $old$WHERE s.id IS NULL OR NOT public.collection_trainable_scenario_v1(s.id))$old$,
     $new$WHERE s.id IS NULL OR NOT (CASE WHEN research_pool THEN s.id ~ '^research-[A-Za-z0-9_-]{1,96}$' ELSE public.collection_trainable_scenario_v1(s.id) END))$new$
   );
 ELSE
   PERFORM pg_temp.research_pool_patch(
     claim,
     $old$AND NOT (pooled AND p_mode='live' AND s.id ~ '^P(7|8|9|10)-s[1-9][0-9]{0,7}$'))$old$,
     $new$AND NOT (pooled AND p_mode='live' AND CASE WHEN research_pool THEN s.id ~ '^research-[A-Za-z0-9_-]{1,96}$' ELSE s.id ~ '^P(7|8|9|10)-s[1-9][0-9]{0,7}$' END))$new$
   );
   PERFORM pg_temp.research_pool_patch(
     claim,
     $old$WHERE s.id IS NULL OR s.id !~ '^P(7|8|9|10)-s[1-9][0-9]{0,7}$')$old$,
     $new$WHERE s.id IS NULL OR NOT (CASE WHEN research_pool THEN s.id ~ '^research-[A-Za-z0-9_-]{1,96}$' ELSE s.id ~ '^P(7|8|9|10)-s[1-9][0-9]{0,7}$' END))$new$
   );
 END IF;

 PERFORM pg_temp.research_pool_patch(
   claim,
   $old$IF p_mode IS DISTINCT FROM 'live' OR p_terms_hash IS DISTINCT FROM
       'sha256:1655fcba4ba721aa1559c073e1430853450b1771ebf2dea7c74c5a74c4768df1'$old$,
   $new$IF p_mode IS DISTINCT FROM 'live' OR p_terms_hash NOT IN (
       'sha256:1655fcba4ba721aa1559c073e1430853450b1771ebf2dea7c74c5a74c4768df1',
       'sha256:3b6ed7b701f34933db3e7ff01597761584fe1b89e1fc8ad8496d3ecfbca5783d')$new$
 );

 SELECT pg_get_functiondef(claim) INTO STRICT claim_body;
 IF strpos(claim_body, 'collection_selected_slots') > 0 THEN
   PERFORM pg_temp.research_pool_patch(
     claim,
     $old$AND (NOT EXISTS (SELECT FROM public.collection_selected_slots)$old$,
     $new$AND (research_pool OR NOT EXISTS (SELECT FROM public.collection_selected_slots)$new$
   );
 END IF;

 IF strpos(claim_body, 'unpriced_route_funds_v1') > 0 THEN
   PERFORM pg_temp.research_pool_patch(
     claim,
     $old$bill_rooms:=public.collection_unpriced_route_funds_v1(p_routes);$old$,
     $new$bill_rooms:=CASE WHEN NOT research_pool THEN public.collection_unpriced_route_funds_v1(p_routes) END;$new$
   );
 END IF;

 IF strpos(claim_body, 'collection_phase_grant_map_v1') > 0 THEN
   PERFORM pg_temp.research_pool_patch(
     claim,
     $old$SELECT public.collection_phase_grant_map_v1(p_batch) INTO phase_rooms;$old$,
     $new$SELECT CASE WHEN NOT research_pool THEN public.collection_phase_grant_map_v1(p_batch) END INTO phase_rooms;$new$
   );
 END IF;

 IF strpos(claim_body, 'WITH held_routes AS MATERIALIZED (') > 0 THEN
   PERFORM pg_temp.research_pool_patch(
     claim,
     $old$WITH held_routes AS MATERIALIZED ($old$,
     headroom_block || $new$WITH held_routes AS MATERIALIZED ($new$
   );
 ELSE
   PERFORM pg_temp.research_pool_patch(
     claim,
     $old$SELECT candidate.slot INTO n FROM generate_series(0,jsonb_array_length(p_models)-1) AS candidate(slot)$old$,
     headroom_block || $new$SELECT candidate.slot INTO n FROM generate_series(0,jsonb_array_length(p_models)-1) AS candidate(slot)$new$
   );
 END IF;

 PERFORM pg_temp.research_pool_patch(
   claim,
   $old$ IF pooled THEN
   day_utc := (clock_timestamp() AT TIME ZONE 'UTC')::date;
   SELECT r.registration_id,r.miner_hotkey,o.key_id openrouter_key_id INTO enrollment$old$,
   $new$ IF pooled AND research_pool THEN
   day_utc := (clock_timestamp() AT TIME ZONE 'UTC')::date;
   SELECT r.registration_id,r.miner_hotkey,o.key_id openrouter_key_id,d.key_id deepline_key_id INTO enrollment
   FROM public.collection_registrations r
   JOIN public.collection_keys o ON o.registration_id=r.registration_id
   JOIN public.collection_keys d ON d.registration_id=r.registration_id
   CROSS JOIN LATERAL (SELECT public.collection_pool_available_v1(o.key_id,NULL) AS available OFFSET 0) capacity
   WHERE r.mode='live' AND o.provider='openrouter' AND o.miner_hotkey=r.miner_hotkey
     AND d.provider='deepline' AND d.miner_hotkey=r.miner_hotkey
     AND r.revoked_at IS NULL AND o.revoked_at IS NULL AND d.revoked_at IS NULL
     AND r.consent#>>'{body,task_scope}'='live_gtm_research'
     AND r.consent#>>'{body,terms_sha256}'=p_terms_hash
     AND capacity.available>=spending
     AND NOT EXISTS(SELECT FROM public.collection_calls declined JOIN public.collection_call_receipts rc USING(job_id,request_id)
       WHERE declined.key_id IN (o.key_id,d.key_id) AND rc.http_status IN (401,402)
         AND declined.created_at>statement_timestamp()-interval '1 hour')
   ORDER BY (r.consent#>>'{body,priority}')::int DESC,capacity.available DESC,r.created_at,r.registration_id
   LIMIT 1 FOR UPDATE OF r,o,d;
   IF FOUND THEN chosen_deepline := enrollment.deepline_key_id; END IF;
 ELSIF pooled THEN
   day_utc := (clock_timestamp() AT TIME ZONE 'UTC')::date;
   SELECT r.registration_id,r.miner_hotkey,o.key_id openrouter_key_id INTO enrollment$new$
 );

 PERFORM pg_temp.research_pool_patch(
   claim,
   $old$enrollment.openrouter_key_id,NULL,$old$,
   $new$enrollment.openrouter_key_id,chosen_deepline,$new$
 );
END $functions$;

NOTIFY pgrst,'reload schema';
COMMIT;
