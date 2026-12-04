-- Install the immutable roster only. Selecting draws remains an explicit queue-operator action.
BEGIN;
SET LOCAL search_path=pg_catalog;
SET LOCAL lock_timeout='4s';
SET LOCAL statement_timeout='60s';
SELECT pg_advisory_xact_lock(hashtextextended('lab-arena-claim-control',0));
SELECT pg_advisory_xact_lock(hashtextextended('collection_claim:finney:71',0));

CREATE OR REPLACE FUNCTION pg_temp.icp_patch(target regprocedure, marker text, replacement text, occurrences integer DEFAULT 1)
RETURNS void LANGUAGE plpgsql AS $$
DECLARE def text; attrs jsonb;
BEGIN
 SELECT pg_get_functiondef(p.oid),to_jsonb(p)-'prosrc' INTO STRICT def,attrs FROM pg_proc p
 WHERE oid=target AND proowner='lab_arena_owner'::regrole AND prosecdef;
 IF cardinality(string_to_array(def,replacement))=occurrences+1 THEN RETURN; END IF;
 IF cardinality(string_to_array(def,marker))<>occurrences+1 THEN RAISE EXCEPTION 'unexpected ICP predecessor %',target; END IF;
 EXECUTE replace(def,marker,replacement);
 IF (SELECT to_jsonb(p)-'prosrc' FROM pg_proc p WHERE oid=target) IS DISTINCT FROM attrs THEN
   RAISE EXCEPTION 'ICP function authority changed %',target;
 END IF;
END $$;

DO $study$
DECLARE
 pack constant text := 'pool-e1230b4a3b15ef6dbf9646881e33235e67ed1b9161f7d46541c4609034b3183d';
 mini constant text := 'thinkingmachines/inkling-2-mini';
 jev constant text := 'typesafe/jev-1.14';
 source constant text := 'f3c6b16503c38784c97c3c903fd92cdb0f9fc529';
 terms constant text := 'sha256:1655fcba4ba721aa1559c073e1430853450b1771ebf2dea7c74c5a74c4768df1';
 study_cases jsonb; study_models jsonb; caps jsonb:=jsonb_build_object(mini,500,jev,500);
 study_prices jsonb:=jsonb_build_object(mini,0,jev,0);
 routes jsonb:=jsonb_build_object(mini,'primeintellect/flex',jev,'typesafe/zdr');
 claim_fn regprocedure:='public.collection_governed_claim_v1(uuid,text,text,text,text,jsonb,jsonb,jsonb,jsonb,text,text,bigint,jsonb)'::regprocedure;
 consume_fn regprocedure:='public.collection_consume_vault_call_v1(uuid,text,text,text,text,text,text,text,bigint,uuid)'::regprocedure;
 reward_fn regprocedure:='public.collection_reward_job_guard_v1()'::regprocedure;
 bill_fn regprocedure:='public.collection_verified_generator_bill_v1(uuid)'::regprocedure;
 scope_expr text; marker text;
BEGIN
 SELECT jsonb_agg('ICP-s'||(n/2+1) ORDER BY n), jsonb_agg(CASE WHEN n%2=0 THEN mini ELSE jev END ORDER BY n)
 INTO study_cases,study_models FROM generate_series(0,95) AS slots(n);
 INSERT INTO public.collection_batches(batch_id,mode,harness_commit,scenario_ids,models,prices,budgets,experiment_terms_hash)
 VALUES(pack,'live',source,study_cases,study_models,study_prices,caps,terms) ON CONFLICT DO NOTHING;
 IF NOT EXISTS (SELECT FROM public.collection_batches b WHERE b.batch_id=pack AND
    (b.mode,b.harness_commit,b.scenario_ids,b.models,b.prices,b.budgets,b.experiment_terms_hash)=
    ('live',source,study_cases,study_models,study_prices,caps,terms)) THEN RAISE EXCEPTION 'ICP frozen roster differs'; END IF;

 -- The normal native claim compares every submitted array and budget against the immutable row.
 PERFORM pg_temp.icp_patch(claim_fn,'scenario text; job public.collection_jobs;',
   format('icp_wave boolean := p_batch=%L; scenario text; job public.collection_jobs;',pack));
 marker:=' IF jsonb_typeof(p_scenarios) IS DISTINCT FROM ''array''';
 PERFORM pg_temp.icp_patch(claim_fn,marker,format($guard$
 IF icp_wave AND (p_mode IS DISTINCT FROM 'live' OR p_commit IS DISTINCT FROM %L OR p_terms_hash IS DISTINCT FROM %L
     OR p_routes IS DISTINCT FROM %L::jsonb OR (p_expected_model IS NOT NULL AND p_expected_model NOT IN (%L,%L)))
 THEN RETURN jsonb_build_object('error','invalid_icp_measurement'); END IF;
$guard$,source,terms,routes,mini,jev)||marker);
 PERFORM pg_temp.icp_patch(claim_fn,'CASE WHEN research_pool THEN s.id',
   'CASE WHEN icp_wave THEN true WHEN research_pool THEN s.id',2);
 PERFORM pg_temp.icp_patch(claim_fn,'m.id NOT IN (''moonshotai/kimi-k3.1-pro''',
   'NOT icp_wave AND m.id NOT IN (''moonshotai/kimi-k3.1-pro''');
 PERFORM pg_temp.icp_patch(claim_fn,'(m.id=''thinkingmachines/inkling-2-mini'' AND p_routes',
   '(NOT icp_wave AND m.id=''thinkingmachines/inkling-2-mini'' AND p_routes');
 marker:='AND (research_pool OR NOT EXISTS (SELECT FROM public.collection_selected_slots)';
 PERFORM pg_temp.icp_patch(claim_fn,marker,
   'AND (NOT icp_wave OR EXISTS (SELECT FROM public.collection_selected_slots chosen WHERE chosen.batch_id=p_batch AND chosen.slot=candidate.slot AND chosen.draw_cap=500)) '||marker);
 marker:='AND r.revoked_at IS NULL AND o.revoked_at IS NULL AND r.consent#>>''{body,task_scope}''=''sales_sandbox''';
 PERFORM pg_temp.icp_patch(claim_fn,marker,
   'AND (NOT icp_wave OR o.ciphertext_b64 LIKE ''lov1.%'') '||marker,2);
 marker:=' IF p_expected_model IS NULL THEN RETURN jsonb_build_object(''model'',generator); END IF;';
 PERFORM pg_temp.icp_patch(claim_fn,marker,$guard$ IF icp_wave AND NOT EXISTS (
   SELECT FROM public.collection_selected_slots s WHERE s.batch_id=p_batch AND s.slot=n AND s.draw_cap=500
 ) THEN RETURN NULL; END IF;
$guard$||marker);

 marker:=' SELECT * INTO k FROM public.collection_keys WHERE key_id=j.openrouter_key_id';
 PERFORM pg_temp.icp_patch(consume_fn,marker,format($guard$
 IF (CASE WHEN j.batch_id=%L THEN p_request IS DISTINCT FROM ('icp-'||j.scenario_id)
         ELSE p_request LIKE 'icp-%%' OR p_model=%L OR (p_model=%L AND p_route='primeintellect/flex') END)
 THEN RETURN NULL; END IF;
$guard$,pack,jev,mini)||marker);
 -- Require the same signed original-call evidence as research; no direct-service receipt can earn a target.
 marker:='j.deepline_key_id IS NULL OR j.batch_id !~';
 PERFORM pg_temp.icp_patch(bill_fn,marker,format('(j.deepline_key_id IS NULL AND j.batch_id<>%L) OR j.batch_id !~',pack));
 marker:=' IF TG_OP<>''DELETE'' AND NEW.batch_id ~ ''^pool-'' AND NEW.status IN (''ready'',''accepted'') THEN';
 PERFORM pg_temp.icp_patch(reward_fn,marker,format($q$
 IF TG_OP<>'DELETE' AND NEW.quality->>'training_status'='evaluation_only' AND NEW.batch_id<>%L THEN
   RAISE EXCEPTION 'evaluation verdict belongs to the frozen ICP roster';
 END IF;
$q$,pack)||marker);
 marker:='NEW.quality->>''training_status'' IN (''accepted'',''code_rejected'')';
 PERFORM pg_temp.icp_patch(reward_fn,marker,format($q$CASE WHEN NEW.batch_id=%L THEN
   NEW.quality='{"training_status":"evaluation_only","payment_rule":"verified_actual_cost_v1"}'::jsonb
   AND (SELECT count(*)=1 AND bool_and(c.request_id='icp-'||NEW.scenario_id) FROM public.collection_calls c WHERE c.job_id=NEW.job_id)
 ELSE %s END$q$,pack,marker));

 SELECT pg_get_expr(conbin,conrelid) INTO STRICT scope_expr FROM pg_constraint
 WHERE conrelid='public.collection_jobs'::regclass AND conname='collection_synthetic_key_scope' AND contype='c';
 IF strpos(scope_expr,pack)=0 THEN
   ALTER TABLE public.collection_jobs DROP CONSTRAINT collection_synthetic_key_scope;
   EXECUTE format($q$ALTER TABLE public.collection_jobs ADD CONSTRAINT collection_synthetic_key_scope CHECK ((%s) OR
     (batch_id=%L AND mode='live' AND slot BETWEEN 0 AND 95 AND scenario_id='ICP-s'||(slot/2+1)::text AND
      model=CASE WHEN slot%%2=0 THEN %L ELSE %L END AND budget_microusd=500 AND deepline_key_id IS NULL)) NOT VALID$q$,
      scope_expr,pack,mini,jev);
 END IF;
END $study$;
COMMIT;

-- Validate with a weaker table lock after releasing the DDL lock.
ALTER TABLE public.collection_jobs VALIDATE CONSTRAINT collection_synthetic_key_scope;
