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
         AND experiment_terms_hash IS NOT NULL AND experiment_terms_hash IN (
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
 vault_consume regprocedure := 'public.collection_consume_vault_call_v1(uuid,text,text,text,text,text,text,text,bigint,uuid)'::regprocedure;
 reg_body text;
 claim_body text;
 headroom_block text := $headroom$IF research_pool THEN
       SELECT coalesce(max(room),0),coalesce(max(room) FILTER(WHERE priority=1),0)
       INTO available,normal_funds
       FROM (
         SELECT (r.consent#>>'{body,priority}')::integer priority,
           least(public.collection_pool_available_v1(o.key_id,NULL),balance.provider_room) room
         FROM public.collection_registrations r
         JOIN public.collection_keys o ON o.registration_id=r.registration_id AND o.provider='openrouter' AND o.miner_hotkey=r.miner_hotkey AND o.revoked_at IS NULL
         JOIN public.collection_keys d ON d.registration_id=r.registration_id AND d.provider='deepline' AND d.miner_hotkey=r.miner_hotkey AND d.revoked_at IS NULL
         LEFT JOIN public.collection_provider_rooms_v1() balance ON balance.key_id=o.key_id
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
   -- Take the allocator lock before the per-hotkey lock or old registration
   -- row. Migration 800 uses the same order for sales replacements.
   PERFORM pg_temp.research_pool_patch(
     reg,
     $old$replacement_id uuid;
BEGIN$old$,
     $new$replacement_id uuid;
BEGIN
 IF p_mode='live' AND p_consent#>>'{body,task_scope}'='live_gtm_research'
    AND p_consent->'body' ? 'replaces_registration_id' THEN
  PERFORM pg_advisory_xact_lock(hashtextextended('collection_claim:finney:71',0));
 END IF;$new$
   );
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
      AND jsonb_typeof(p_deepline)='object'
      AND p_openrouter->>'ciphertext_b64' LIKE 'lov1.%' AND p_deepline->>'ciphertext_b64' LIKE 'lov1.%',false)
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
      AND jsonb_typeof(p_deepline)='object'
      AND p_openrouter->>'ciphertext_b64' LIKE 'lov1.%' AND p_deepline->>'ciphertext_b64' LIKE 'lov1.%',false)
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

 -- Return the original signed purpose only inside the authenticated private lease reader.
 PERFORM pg_temp.research_pool_patch(
   'public.collection_credential_v1(uuid,text,text)'::regprocedure,
   $old$'submission_id',k.submission_id,'ciphertext_b64',k.ciphertext_b64)$old$,
   $new$'submission_id',k.submission_id,'ciphertext_b64',k.ciphertext_b64)
     || CASE WHEN j.batch_id LIKE 'pool-%' AND j.deepline_key_id IS NOT NULL THEN
       jsonb_build_object('standing_consent',(SELECT consent FROM public.collection_registrations WHERE registration_id=j.registration_id))
       ELSE '{}'::jsonb END$new$
 );
 -- 2. Shared lifetime pool accounting & billing across OpenRouter + Deepline for live_gtm_research jobs.
 PERFORM pg_temp.research_pool_patch(
   avail,
   $old$LEFT JOIN public.collection_calls c ON c.job_id=j.job_id AND c.key_id=p_key$old$,
   $new$LEFT JOIN public.collection_calls c ON c.job_id=j.job_id AND c.key_id IN (p_key,j.deepline_key_id)$new$
 );

 PERFORM pg_temp.research_pool_patch(
   avail,
   -- Existing OpenRouter holds are independent. Match unresolved tool reservations
   -- by the Deepline key's fingerprint even if the replacement changes model keys.
   $old$k.daily_cap_microusd-historic.held-$old$,
   $new$k.daily_cap_microusd-historic.held-coalesce((
     WITH prior_tools AS MATERIALIZED (
       SELECT prior.key_id FROM public.collection_keys tool
       JOIN public.collection_keys prior ON prior.provider='deepline' AND prior.fingerprint=tool.fingerprint
            AND prior.key_id<>tool.key_id
       WHERE tool.registration_id=k.registration_id AND tool.provider='deepline'
     ), unknown_bills AS (
       SELECT c.reserved_microusd FROM prior_tools prior
       JOIN public.collection_calls c ON c.key_id=prior.key_id
       JOIN public.collection_unsettled_standing_calls u USING(job_id,request_id)
       UNION ALL
       SELECT c.reserved_microusd FROM prior_tools prior
       JOIN public.collection_calls c ON c.key_id=prior.key_id
       JOIN public.collection_jobs j USING(job_id)
       LEFT JOIN public.collection_call_receipts r USING(job_id,request_id)
       WHERE (j.mode<>'live' OR j.batch_id NOT LIKE 'pool-%') AND r.cost_microusd IS NULL
     )
     SELECT sum(reserved_microusd) FROM unknown_bills
   ),0)-$new$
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

 -- Direct service receipts cannot establish a research entitlement. Only the
 -- verified vault path binds the lease, native provider identity and wire bytes.
 PERFORM pg_temp.research_pool_patch(
   bill_fn,
   $old$AND count(*)=count(DISTINCT r.provider_id)$old$,
   $new$AND (j.deepline_key_id IS NULL OR j.batch_id !~ '^pool-[a-f0-9]{64}$' OR bool_and(EXISTS (
     SELECT FROM public.collection_vault_dispatches d
     WHERE (d.job_id,d.request_id)=(c.job_id,c.request_id)
       AND d.receipt->>'signature' ~ '^[a-f0-9]+$' AND d.receipt->>'public_key' ~ '^(02|03)[a-f0-9]{64}$'
       AND d.receipt#>>'{document,boot_id}'=d.boot::text
       AND d.receipt#>>'{document,standing_job}'=c.job_id::text
       AND d.receipt#>>'{document,standing_request}'=c.request_id
       AND d.receipt#>>'{document,provider}'=c.provider AND d.receipt#>>'{document,outcome}'='response'
       AND d.receipt#>>'{document,request_sha256}'=c.request_hash
       AND d.receipt#>>'{document,response_sha256}'=r.response_hash
       AND d.receipt#>>'{document,response_status}'=r.http_status::text
       AND (CASE WHEN c.provider='openrouter' THEN d.receipt#>>'{document,generation_id}'
                 WHEN c.provider='deepline' THEN d.receipt#>>'{document,deepline_request_id}' END)=r.provider_id
   )))
   AND count(*)=count(DISTINCT r.provider_id)$new$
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
   $new$IF p_mode IS DISTINCT FROM 'live' OR p_terms_hash IS NULL OR p_terms_hash NOT IN (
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
   LEFT JOIN public.collection_provider_rooms_v1() balance ON balance.key_id=o.key_id
   CROSS JOIN LATERAL (SELECT least(public.collection_pool_available_v1(o.key_id,NULL),balance.provider_room) AS available OFFSET 0) capacity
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
   IF NOT FOUND OR enrollment.registration_id::text IS DISTINCT FROM p_routes->>'_research_registration' THEN
     RETURN NULL; -- Only the highest-priority eligible grant may match the independent research license.
   END IF;
   chosen_deepline := enrollment.deepline_key_id;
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

-- Extend the existing terminal-job billing sweep to sealed research tools. The
-- original POST receipt and native ID must match, including after the job ends.
DO $late_bills$
DECLARE
 pending_fn regprocedure := 'public.collection_pending_billing_v1(uuid,text)'::regprocedure;
 subject_fn regprocedure := 'public.collection_billing_subject_v1(uuid,text)'::regprocedure;
 settle_fn regprocedure := 'public.collection_settle_generation_v1(uuid,text,text,text,text,bigint)'::regprocedure;
 vault_receipt regprocedure := 'public.collection_vault_billing_receipt_v1(uuid,text)'::regprocedure;
BEGIN
 PERFORM pg_temp.research_pool_patch(vault_receipt,
   $old$r.provider_id=d.receipt#>>'{document,generation_id}'$old$,
   $new$r.provider_id=CASE WHEN c.provider='deepline' THEN d.receipt#>>'{document,deepline_request_id}'
                            ELSE d.receipt#>>'{document,generation_id}' END$new$);
 PERFORM pg_temp.research_pool_patch(pending_fn,
   $old$OR (c.provider='judge' AND c.key_id IS NULL AND control.provider_id IS NOT NULL$old$,
   $new$OR (c.provider='deepline' AND c.key_id=j.deepline_key_id AND j.batch_id LIKE 'pool-%'
             AND public.collection_vault_billing_receipt_v1(c.job_id,c.request_id) IS NOT NULL)
         OR (c.provider='judge' AND c.key_id IS NULL AND control.provider_id IS NOT NULL$new$);
 PERFORM pg_temp.research_pool_patch(subject_fn,
   'k.key_id=c.key_id AND k.key_id=j.openrouter_key_id',
   $new$k.key_id=c.key_id AND (k.key_id=j.openrouter_key_id OR (c.provider='deepline'
       AND k.key_id=j.deepline_key_id AND j.batch_id LIKE 'pool-%' AND k.ciphertext_b64 LIKE 'lov1.%'))$new$);
 PERFORM pg_temp.research_pool_patch(subject_fn,
   'AND c.provider=''openrouter'' AND k.provider=c.provider',
   $new$AND (c.provider='openrouter' OR (c.provider='deepline' AND enrollment.consent#>>'{body,task_scope}'='live_gtm_research'
         AND (r.cost_microusd IS NOT NULL OR public.collection_vault_billing_receipt_v1(p_job,p_request) IS NOT NULL)))
   AND k.provider=c.provider$new$);
 PERFORM pg_temp.research_pool_patch(settle_fn,
   $old$SELECT * INTO STRICT key FROM public.collection_keys WHERE key_id=j.openrouter_key_id AND registration_id=j.registration_id AND provider='openrouter' FOR UPDATE;$old$,
   $new$SELECT k.* INTO STRICT key FROM public.collection_keys k JOIN public.collection_calls c ON c.key_id=k.key_id
   WHERE c.job_id=p_job AND c.request_id=p_request AND k.registration_id=j.registration_id AND k.provider=c.provider
     AND ((c.provider='openrouter' AND k.key_id=j.openrouter_key_id)
          OR (c.provider='deepline' AND k.key_id=j.deepline_key_id AND j.batch_id LIKE 'pool-%'
              AND k.ciphertext_b64 LIKE 'lov1.%' AND EXISTS (SELECT FROM public.collection_vault_dispatches d
                WHERE d.job_id=p_job AND d.request_id=p_request
                  AND d.receipt#>>'{document,deepline_request_id}'=p_generation
                  AND d.receipt#>>'{document,provider}'=c.provider AND d.receipt#>>'{document,boot_id}'=d.boot::text
                  AND d.receipt#>>'{document,request_sha256}'=c.request_hash
                  AND d.receipt#>>'{document,standing_job}'=p_job::text AND d.receipt#>>'{document,standing_request}'=p_request)))
   FOR UPDATE OF k;$new$);
 PERFORM pg_temp.research_pool_patch(settle_fn,
   $old$c.key_id=key.key_id AND c.provider='openrouter' FOR UPDATE OF rc$old$,
   $new$c.key_id=key.key_id AND c.provider=key.provider FOR UPDATE OF rc$new$);
END $late_bills$;

CREATE TEMP TABLE research_vault_schema_acl ON COMMIT DROP AS
 SELECT nspacl,has_schema_privilege('lab_arena_owner','public','CREATE') AS had_create
 FROM pg_namespace WHERE nspname='public';
GRANT CREATE ON SCHEMA public TO lab_arena_owner;
-- The research relay prices and reserves the frozen tool request before sending it.
-- Its authenticated vault callback consumes that exact reservation once.
CREATE OR REPLACE FUNCTION public.collection_consume_research_request_v1(
 p_job uuid,p_lease text,p_request text,p_boot uuid,p_envelope_hash text,p_hotkey text,p_hash text,
 p_registration uuid,p_batch text,p_scenario text,p_model text,p_route text,p_minimum bigint)
RETURNS jsonb LANGUAGE plpgsql SECURITY DEFINER SET search_path=pg_catalog AS $$
BEGIN
 IF p_boot IS NULL OR p_minimum IS NULL OR p_minimum<1 THEN RETURN NULL; END IF;
 IF p_route IS NOT NULL THEN
   PERFORM 1 FROM public.collection_jobs j JOIN public.collection_registrations r USING(registration_id)
   WHERE j.job_id=p_job AND j.batch_id=p_batch AND j.registration_id=p_registration AND j.model=p_model
     AND j.scenario_id=p_scenario AND j.deepline_key_id IS NOT NULL
     AND r.consent#>>'{body,task_scope}'='live_gtm_research';
   IF NOT FOUND THEN RETURN NULL; END IF;
   RETURN public.collection_consume_vault_call_v1(p_job,p_lease,p_request,p_hash,p_envelope_hash,
                                                   p_hotkey,p_model,p_route,p_minimum,p_boot);
 END IF;
 PERFORM 1 FROM public.collection_jobs j
 JOIN public.collection_governed_jobs g USING(job_id)
 JOIN public.collection_registrations r ON r.registration_id=j.registration_id
 JOIN public.collection_keys k ON k.key_id=j.deepline_key_id AND k.registration_id=r.registration_id
 JOIN public.collection_calls c ON c.job_id=j.job_id AND c.key_id=k.key_id
 WHERE j.job_id=p_job AND j.batch_id=p_batch AND j.scenario_id=p_scenario AND j.model=p_model
   AND j.registration_id=p_registration AND j.mode='live' AND j.status='running'
   AND j.lease_token_hash=p_lease AND j.lease_expires_at>clock_timestamp()
   AND r.consent#>>'{body,task_scope}'='live_gtm_research' AND r.revoked_at IS NULL
   AND j.miner_hotkey=p_hotkey AND r.miner_hotkey=p_hotkey AND k.miner_hotkey=p_hotkey
   AND k.provider='deepline' AND k.revoked_at IS NULL AND k.ciphertext_b64 LIKE 'lov1.%'
   AND encode(extensions.digest(convert_to(k.ciphertext_b64,'UTF8'),'sha256'),'hex')=p_envelope_hash
   AND c.request_id=p_request AND c.provider='deepline' AND c.request_hash=p_hash AND c.reserved_microusd>=p_minimum
 FOR UPDATE OF j,r,k,c;
 IF NOT FOUND OR EXISTS (SELECT FROM public.collection_call_receipts WHERE job_id=p_job AND request_id=p_request)
 THEN RETURN NULL; END IF;
 INSERT INTO public.collection_vault_dispatches(job_id,request_id,boot) VALUES(p_job,p_request,p_boot) ON CONFLICT DO NOTHING;
 IF NOT FOUND THEN RETURN NULL; END IF;
 RETURN jsonb_build_object('authorized',true,'request_hash',p_hash,'boot',p_boot);
END $$;
DO $vault$
DECLARE
 consume regprocedure := 'public.collection_consume_research_request_v1(uuid,text,text,uuid,text,text,text,uuid,text,text,text,text,bigint)'::regprocedure;
 record_fn regprocedure := 'public.collection_record_vault_call_v1(uuid,text,text,text,text,bigint,integer,jsonb)'::regprocedure;
BEGIN
 EXECUTE format('ALTER FUNCTION %s OWNER TO lab_arena_owner',consume);
 EXECUTE format('REVOKE ALL ON FUNCTION %s FROM PUBLIC,anon,authenticated,service_role',consume);
 EXECUTE format('GRANT EXECUTE ON FUNCTION %s TO lab_arena_service',consume);
 PERFORM pg_temp.research_pool_patch(record_fn,
    $old$IF c.provider <> 'openrouter' OR NOT EXISTS ($old$,
    $new$IF c.provider NOT IN ('openrouter','deepline') OR NOT EXISTS ($new$);
 PERFORM pg_temp.research_pool_patch(record_fn,
    $old$p_receipt#>>'{document,provider}' IS DISTINCT FROM 'openrouter'$old$,
    $new$p_receipt#>>'{document,provider}' IS DISTINCT FROM c.provider
   OR (c.provider='deepline' AND p_receipt#>>'{document,deepline_request_id}' IS DISTINCT FROM p_provider_id)$new$);
 IF NOT (SELECT had_create FROM pg_temp.research_vault_schema_acl) THEN
   REVOKE CREATE ON SCHEMA public FROM lab_arena_owner;
 END IF;
 IF (SELECT nspacl FROM pg_namespace WHERE nspname='public') IS DISTINCT FROM
    (SELECT nspacl FROM pg_temp.research_vault_schema_acl) THEN RAISE EXCEPTION '798 schema privileges changed'; END IF;
END $vault$;

NOTIFY pgrst,'reload schema';
COMMIT;
