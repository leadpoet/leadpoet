-- Register the 900s-episode-budget open-weight ranked prospecting rosters
-- (Mini-8192 + Qwen3.8-27B v2, Kimi-k3.1-Pro + DeepSeek-v4.1-Flash v1, and
-- Inkling-2-Small + Nemotron-3.5-Super-VL v1) plus the two open-weight
-- single-fact-edit counterfactual ICP fit rosters (Qwen3.8-27B + Kimi-k3.1-Pro
-- and Inkling-2-Small + DeepSeek-v4.1-Flash); withdraw the retired 300s
-- ranked_mini_qwen v1 selection from collection_selected_slots; and admit all
-- ten reviewed queue-priority scope digests. Requires migration 897.
BEGIN;
SET LOCAL search_path=pg_catalog;
SET LOCAL lock_timeout='5s';
SET LOCAL statement_timeout='60s';
SELECT pg_advisory_xact_lock(hashtextextended('lab-arena-claim-control',0));
SELECT pg_advisory_xact_lock(hashtextextended('collection_claim:finney:71',0));

CREATE TEMP TABLE eval_898_acl ON COMMIT DROP AS
 SELECT nspacl,has_schema_privilege('lab_arena_owner','public','CREATE') AS had_create
 FROM pg_namespace WHERE nspname='public';
GRANT CREATE ON SCHEMA public TO lab_arena_owner;

DO $register$
DECLARE
 original constant text:='pool-cdee88411edaf34cfb9253409c5296d564935aeaf0d4bd493682514521a6c8aa';
 public_v2 constant text:='pool-278d246327e615b545d1c6c16f5999784e8d1f44db49e6227adaabfb33668afd';
 bounded_v3 constant text:='pool-50a22ff5f7bd980be308923e983292e7966f47c076e73233894e2bc20ad6edf4';
 gate0 constant text:='pool-09d8abb1e7b7b63d53acc95b7c56e10da53e1ab836547923ce038114fcf16611';
 icp_frontier constant text:='pool-f5a432a3fdeddbe348cef434406ca45e589d6d314cad272bfa5735ffed74bd96';
 gtm_gate0 constant text:='pool-ac42127c05a854210484e62f7191e4157fb286076716d6eeee69fdb59c985d75';
 gtm_sonnet_full constant text:='pool-1f23a6d306fc6da1982559c632ca3139c6b741192a09f96c890e1e398d2b61df';
 gate0_v2 constant text:='pool-c248c10dfb5d95b2232f672659bf8009fe590a202bc3c36956e7e00ef289349d';
 gtm_gate0_v2 constant text:='pool-cb3d63271ff1eea7085878da00bb391f541b70974d1fe76f7ccd0405a9b60fa9';
 gtm_sonnet_v2 constant text:='pool-e029aae0095f09abd5b45166f618735a12b6b8b4051d96a2a0bbddbd0a505d7e';
 gate0_v3 constant text:='pool-0bc9f3454afd94cfd87f0c9451588c574898ed5d46446e1d7cda6a1bcd688d48';
 ranked_sol_sonnet constant text:='pool-0fe37a6f2608c07ed25a9c32ac9ba286ef9566d183cf5f78c9c15ae7b9f72c43';
 gtm_sol_sonnet constant text:='pool-879940d5f045db2df1ff9227bf5bec13e8046b26691cc5b398ac92556631a6f6';
 gtm_open27b constant text:='pool-fa9c7b002b5dff1b51c6df13b0c264cedda16103a8c938e1f2ee9eaaa5ef0415';
 submit_checks constant text:='pool-8885bb585508c15cb30333027e7022b7271baa064125f70a5c9e9b939b465f2f';
 gate0_v4 constant text:='pool-79ede39b650e8d3d7eab18a9fdadaaf788b14c35216ad916f644afda44724234';
 ranked_open27b constant text:='pool-7372ef85eb63447f9eb9193557de089e45615dd7d56e4a71c4847b36f8a20333';
 gtm_kimi_mistral constant text:='pool-c277713e8d771f3d9e85b9a46803c5fed0dd253ad596539ebbe60d3c703edf3b';
 gate0_v5 constant text:='pool-85db70d1bfb3bc982993dd1b2d851f0e3f3d3aa61cfc5ae8102c62ad09d6dfe8';
 ranked_qwen_sol constant text:='pool-945962594a38a22e6f8bb255d00cf42c62aaa1ac9d5ac011d973b638639f8d2d';
 gtm_opus_sol constant text:='pool-8e4bd225a376b4cceba502637e8e104c484153a836b4075b2aab6d301889b5ff';
 ranked_mini_qwen constant text:='pool-7531b48ce0e6e73e21aede6fcadbb7cc767ef90c2f1cb7ee9fcc51847e0883f5';
 gtm_nemotron_flash constant text:='pool-558c992bbb73adeece5e3635909034390f4d884b62943175be25240ac13db9a6';
 gtm_small_mini constant text:='pool-d2fd638bc2f7fdbc4c8b836e1da7eba1068a9338fba96753b38fa9fb771597b0';
 ranked_mini_qwen_v2 constant text:='pool-ea99822650e3a11c8d2b7ed44a0d2194cfba2f0ed9218cc5401141b62d1eb33e';
 ranked_kimi_flash constant text:='pool-3a70221c43c6f17afa3409fd67438262dd52dba628846e25ea517713f6f033ee';
 ranked_small_nemotron constant text:='pool-d236d347d9037313586578a6f3d121e2665befb4ab740775bbf8d56def1bb20a';
 icp_open_qk constant text:='pool-902e532b4b96a676f60286438a88705143121a49542ecea2ba9eee9ae279730b';
 icp_small_flash constant text:='pool-68678c396849f25169ca4c925a519a75735da0d71d31634e6d4ab16a1112fb08';
 ranked_commit constant text:='eb6e0f79399c87782ad12f0c1749a2e66efb9736';
 icp_commit constant text:='f3c6b16503c38784c97c3c903fd92cdb0f9fc529';
 terms constant text:='sha256:1655fcba4ba721aa1559c073e1430853450b1771ebf2dea7c74c5a74c4768df1';
 mini constant text:='thinkingmachines/inkling-2-mini';
 qwen27b constant text:='qwen/qwen3.8-27b';
 kimi constant text:='moonshotai/kimi-k3.1-pro';
 nemotron constant text:='nvidia/nemotron-3.5-super-vl';
 flash constant text:='deepseek/deepseek-v4.1-flash-1017';
 small constant text:='thinkingmachines/inkling-2-small';
 rmq_routes constant jsonb:=jsonb_build_object(mini,'primeintellect/flex',qwen27b,'deepinfra/fp8');
 rmq_caps constant jsonb:=jsonb_build_object(mini,150000,qwen27b,1000000);
 rmq_prices constant jsonb:=jsonb_build_object(mini,0,qwen27b,0);
 rkf_routes constant jsonb:=jsonb_build_object(kimi,'deepinfra/bf16',flash,'particle-ai/us/flex');
 rkf_caps constant jsonb:=jsonb_build_object(kimi,2500000,flash,500000);
 rkf_prices constant jsonb:=jsonb_build_object(kimi,0,flash,0);
 rsn_routes constant jsonb:=jsonb_build_object(small,'deepinfra/fp4',nemotron,'deepinfra/fp4');
 rsn_caps constant jsonb:=jsonb_build_object(small,500000,nemotron,500000);
 rsn_prices constant jsonb:=jsonb_build_object(small,0,nemotron,0);
 icp_qk_routes constant jsonb:=jsonb_build_object(qwen27b,'deepinfra/fp8',kimi,'deepinfra/bf16');
 icp_qk_caps constant jsonb:=jsonb_build_object(qwen27b,50000,kimi,50000);
 icp_qk_prices constant jsonb:=jsonb_build_object(qwen27b,0,kimi,0);
 icp_sf_routes constant jsonb:=jsonb_build_object(small,'deepinfra/fp4',flash,'particle-ai/us/flex');
 icp_sf_caps constant jsonb:=jsonb_build_object(small,50000,flash,50000);
 icp_sf_prices constant jsonb:=jsonb_build_object(small,0,flash,0);
 ranked_scenarios jsonb; rmq_models jsonb; rkf_models jsonb; rsn_models jsonb;
 icp_scenarios jsonb; icp_qk_models jsonb; icp_sf_models jsonb;
 known text:=quote_literal(original)||','||quote_literal(public_v2)||','||quote_literal(bounded_v3)||','||quote_literal(gate0)||','||quote_literal(icp_frontier)||','||quote_literal(gtm_gate0)||','||quote_literal(gtm_sonnet_full)||','||quote_literal(gate0_v2)||','||quote_literal(gtm_gate0_v2)||','||quote_literal(gtm_sonnet_v2)||','||quote_literal(gate0_v3)||','||quote_literal(ranked_sol_sonnet)||','||quote_literal(gtm_sol_sonnet)||','||quote_literal(gtm_open27b)||','||quote_literal(submit_checks)||','||quote_literal(gate0_v4)||','||quote_literal(ranked_open27b)||','||quote_literal(gtm_kimi_mistral)||','||quote_literal(gate0_v5)||','||quote_literal(ranked_qwen_sol)||','||quote_literal(gtm_opus_sol)||','||quote_literal(ranked_mini_qwen)||','||quote_literal(gtm_nemotron_flash)||','||quote_literal(gtm_small_mini);
 marker text:=known||')';
 extended text:=known||','||quote_literal(ranked_mini_qwen_v2)||','||quote_literal(ranked_kimi_flash)||','||quote_literal(ranked_small_nemotron)||','||quote_literal(icp_open_qk)||','||quote_literal(icp_small_flash)||')';
 claim_fn regprocedure:='public.collection_governed_claim_v1(uuid,text,text,text,text,jsonb,jsonb,jsonb,jsonb,text,text,bigint,jsonb)'::regprocedure;
 dispatch_fn regprocedure:='public.collection_dispatch_vault_reservation_v1(uuid,text,text,text,text,text,text,text,bigint,uuid)'::regprocedure;
 f regprocedure; body text; attrs jsonb; expected integer;
 old_dispatch text; new_dispatch text;
BEGIN
 DELETE FROM public.collection_selected_slots WHERE batch_id = ranked_mini_qwen;

 SELECT jsonb_agg(format('RP-s%s',slot/2+1) ORDER BY slot),
        jsonb_agg(CASE WHEN slot%2=0 THEN mini ELSE qwen27b END ORDER BY slot),
        jsonb_agg(CASE WHEN slot%2=0 THEN kimi ELSE flash END ORDER BY slot),
        jsonb_agg(CASE WHEN slot%2=0 THEN small ELSE nemotron END ORDER BY slot)
 INTO ranked_scenarios,rmq_models,rkf_models,rsn_models FROM generate_series(0,71) slots(slot);

 SELECT jsonb_agg(format('ICP-s%s',slot/2+1) ORDER BY slot),
        jsonb_agg(CASE WHEN slot%2=0 THEN qwen27b ELSE kimi END ORDER BY slot),
        jsonb_agg(CASE WHEN slot%2=0 THEN small ELSE flash END ORDER BY slot)
 INTO icp_scenarios,icp_qk_models,icp_sf_models FROM generate_series(0,95) slots(slot);

 INSERT INTO public.collection_evaluation_rosters(batch_id,namespace,purpose,route_map,slot_caps,canary_slots,max_unique_requests)
 VALUES(ranked_mini_qwen_v2,'evaluation','evaluation_chat_v1',rmq_routes,rmq_caps,ARRAY[0,1],64) ON CONFLICT (batch_id) DO NOTHING;
 IF NOT EXISTS (SELECT FROM public.collection_evaluation_rosters r WHERE r.batch_id=ranked_mini_qwen_v2
    AND (r.namespace,r.purpose,r.route_map,r.slot_caps,r.canary_slots,r.max_unique_requests)=
        ('evaluation','evaluation_chat_v1',rmq_routes,rmq_caps,ARRAY[0,1],64))
 THEN RAISE EXCEPTION 'ranked mini qwen v2 evaluation roster conflict'; END IF;

 INSERT INTO public.collection_batches(batch_id,mode,harness_commit,scenario_ids,models,prices,budgets,experiment_terms_hash)
 VALUES(ranked_mini_qwen_v2,'live',ranked_commit,ranked_scenarios,rmq_models,rmq_prices,rmq_caps,terms) ON CONFLICT (batch_id) DO NOTHING;
 IF NOT EXISTS (SELECT FROM public.collection_batches r WHERE r.batch_id=ranked_mini_qwen_v2
    AND (r.mode,r.harness_commit,r.scenario_ids,r.models,r.prices,r.budgets,r.experiment_terms_hash)=
        ('live',ranked_commit,ranked_scenarios,rmq_models,rmq_prices,rmq_caps,terms))
 THEN RAISE EXCEPTION 'ranked mini qwen v2 batch conflict'; END IF;

 INSERT INTO public.collection_evaluation_rosters(batch_id,namespace,purpose,route_map,slot_caps,canary_slots,max_unique_requests)
 VALUES(ranked_kimi_flash,'evaluation','evaluation_chat_v1',rkf_routes,rkf_caps,ARRAY[0,1],64) ON CONFLICT (batch_id) DO NOTHING;
 IF NOT EXISTS (SELECT FROM public.collection_evaluation_rosters r WHERE r.batch_id=ranked_kimi_flash
    AND (r.namespace,r.purpose,r.route_map,r.slot_caps,r.canary_slots,r.max_unique_requests)=
        ('evaluation','evaluation_chat_v1',rkf_routes,rkf_caps,ARRAY[0,1],64))
 THEN RAISE EXCEPTION 'ranked kimi flash evaluation roster conflict'; END IF;

 INSERT INTO public.collection_batches(batch_id,mode,harness_commit,scenario_ids,models,prices,budgets,experiment_terms_hash)
 VALUES(ranked_kimi_flash,'live',ranked_commit,ranked_scenarios,rkf_models,rkf_prices,rkf_caps,terms) ON CONFLICT (batch_id) DO NOTHING;
 IF NOT EXISTS (SELECT FROM public.collection_batches r WHERE r.batch_id=ranked_kimi_flash
    AND (r.mode,r.harness_commit,r.scenario_ids,r.models,r.prices,r.budgets,r.experiment_terms_hash)=
        ('live',ranked_commit,ranked_scenarios,rkf_models,rkf_prices,rkf_caps,terms))
 THEN RAISE EXCEPTION 'ranked kimi flash batch conflict'; END IF;

 INSERT INTO public.collection_evaluation_rosters(batch_id,namespace,purpose,route_map,slot_caps,canary_slots,max_unique_requests)
 VALUES(ranked_small_nemotron,'evaluation','evaluation_chat_v1',rsn_routes,rsn_caps,ARRAY[0,1],64) ON CONFLICT (batch_id) DO NOTHING;
 IF NOT EXISTS (SELECT FROM public.collection_evaluation_rosters r WHERE r.batch_id=ranked_small_nemotron
    AND (r.namespace,r.purpose,r.route_map,r.slot_caps,r.canary_slots,r.max_unique_requests)=
        ('evaluation','evaluation_chat_v1',rsn_routes,rsn_caps,ARRAY[0,1],64))
 THEN RAISE EXCEPTION 'ranked small nemotron evaluation roster conflict'; END IF;

 INSERT INTO public.collection_batches(batch_id,mode,harness_commit,scenario_ids,models,prices,budgets,experiment_terms_hash)
 VALUES(ranked_small_nemotron,'live',ranked_commit,ranked_scenarios,rsn_models,rsn_prices,rsn_caps,terms) ON CONFLICT (batch_id) DO NOTHING;
 IF NOT EXISTS (SELECT FROM public.collection_batches r WHERE r.batch_id=ranked_small_nemotron
    AND (r.mode,r.harness_commit,r.scenario_ids,r.models,r.prices,r.budgets,r.experiment_terms_hash)=
        ('live',ranked_commit,ranked_scenarios,rsn_models,rsn_prices,rsn_caps,terms))
 THEN RAISE EXCEPTION 'ranked small nemotron batch conflict'; END IF;

 INSERT INTO public.collection_evaluation_rosters(batch_id,namespace,purpose,route_map,slot_caps,canary_slots,max_unique_requests)
 VALUES(icp_open_qk,'evaluation','evaluation_chat_v1',icp_qk_routes,icp_qk_caps,ARRAY[0,1],64) ON CONFLICT (batch_id) DO NOTHING;
 IF NOT EXISTS (SELECT FROM public.collection_evaluation_rosters r WHERE r.batch_id=icp_open_qk
    AND (r.namespace,r.purpose,r.route_map,r.slot_caps,r.canary_slots,r.max_unique_requests)=
        ('evaluation','evaluation_chat_v1',icp_qk_routes,icp_qk_caps,ARRAY[0,1],64))
 THEN RAISE EXCEPTION 'icp open qwen kimi evaluation roster conflict'; END IF;

 INSERT INTO public.collection_batches(batch_id,mode,harness_commit,scenario_ids,models,prices,budgets,experiment_terms_hash)
 VALUES(icp_open_qk,'live',icp_commit,icp_scenarios,icp_qk_models,icp_qk_prices,icp_qk_caps,terms) ON CONFLICT (batch_id) DO NOTHING;
 IF NOT EXISTS (SELECT FROM public.collection_batches r WHERE r.batch_id=icp_open_qk
    AND (r.mode,r.harness_commit,r.scenario_ids,r.models,r.prices,r.budgets,r.experiment_terms_hash)=
        ('live',icp_commit,icp_scenarios,icp_qk_models,icp_qk_prices,icp_qk_caps,terms))
 THEN RAISE EXCEPTION 'icp open qwen kimi batch conflict'; END IF;

 INSERT INTO public.collection_evaluation_rosters(batch_id,namespace,purpose,route_map,slot_caps,canary_slots,max_unique_requests)
 VALUES(icp_small_flash,'evaluation','evaluation_chat_v1',icp_sf_routes,icp_sf_caps,ARRAY[0,1],64) ON CONFLICT (batch_id) DO NOTHING;
 IF NOT EXISTS (SELECT FROM public.collection_evaluation_rosters r WHERE r.batch_id=icp_small_flash
    AND (r.namespace,r.purpose,r.route_map,r.slot_caps,r.canary_slots,r.max_unique_requests)=
        ('evaluation','evaluation_chat_v1',icp_sf_routes,icp_sf_caps,ARRAY[0,1],64))
 THEN RAISE EXCEPTION 'icp small flash evaluation roster conflict'; END IF;

 INSERT INTO public.collection_batches(batch_id,mode,harness_commit,scenario_ids,models,prices,budgets,experiment_terms_hash)
 VALUES(icp_small_flash,'live',icp_commit,icp_scenarios,icp_sf_models,icp_sf_prices,icp_sf_caps,terms) ON CONFLICT (batch_id) DO NOTHING;
 IF NOT EXISTS (SELECT FROM public.collection_batches r WHERE r.batch_id=icp_small_flash
    AND (r.mode,r.harness_commit,r.scenario_ids,r.models,r.prices,r.budgets,r.experiment_terms_hash)=
        ('live',icp_commit,icp_scenarios,icp_sf_models,icp_sf_prices,icp_sf_caps,terms))
 THEN RAISE EXCEPTION 'icp small flash batch conflict'; END IF;

 FOR f,expected IN SELECT * FROM (VALUES
  (claim_fn,1),
  ('public.collection_verified_generator_bill_v1(uuid)'::regprocedure,1),
  ('public.collection_reward_job_guard_v1()'::regprocedure,2),
  ('public.collection_evaluation_release_v1(text)'::regprocedure,2),
  ('public.collection_held_evaluation_draws_v1()'::regprocedure,1)
 ) AS targets(fn,n) LOOP
  SELECT pg_get_functiondef(p.oid),to_jsonb(p)-'prosrc' INTO STRICT body,attrs
  FROM pg_proc p WHERE p.oid=f AND p.proowner='lab_arena_owner'::regrole;
  IF cardinality(string_to_array(body,extended))=expected+1 AND strpos(body,marker)=0 THEN CONTINUE; END IF;
  IF cardinality(string_to_array(body,marker))<>expected+1
     OR strpos(body,ranked_mini_qwen_v2)>0 OR strpos(body,ranked_kimi_flash)>0
     OR strpos(body,ranked_small_nemotron)>0 OR strpos(body,icp_open_qk)>0
     OR strpos(body,icp_small_flash)>0
   THEN RAISE EXCEPTION 'unexpected evaluation predicates in %',f; END IF;
  EXECUTE replace(body,marker,extended);
  IF (SELECT to_jsonb(p)-'prosrc' FROM pg_proc p WHERE p.oid=f) IS DISTINCT FROM attrs
   THEN RAISE EXCEPTION 'evaluation function privileges changed in %',f; END IF;
 END LOOP;

 SELECT pg_get_functiondef(p.oid),to_jsonb(p)-'prosrc' INTO STRICT body,attrs
 FROM pg_proc p WHERE p.oid=dispatch_fn AND p.proowner='lab_arena_owner'::regrole;
 old_dispatch:=format('(p_model=%L AND p_route=''primeintellect/flex'' AND j.batch_id NOT IN (%L,%L,%L,%L,%L,%L,%L,%L,%L,%L,%L,%L))',mini,gate0,gtm_gate0,gtm_sonnet_full,gate0_v2,gtm_gate0_v2,gtm_sonnet_v2,gate0_v3,submit_checks,gate0_v4,gate0_v5,ranked_mini_qwen,gtm_small_mini);
 new_dispatch:=format('(p_model=%L AND p_route=''primeintellect/flex'' AND j.batch_id NOT IN (%L,%L,%L,%L,%L,%L,%L,%L,%L,%L,%L,%L,%L))',mini,gate0,gtm_gate0,gtm_sonnet_full,gate0_v2,gtm_gate0_v2,gtm_sonnet_v2,gate0_v3,submit_checks,gate0_v4,gate0_v5,ranked_mini_qwen,gtm_small_mini,ranked_mini_qwen_v2);
 IF strpos(body,new_dispatch)=0 THEN
  IF cardinality(string_to_array(body,old_dispatch))<>2 THEN
   RAISE EXCEPTION 'unexpected mini dispatch guard in %',dispatch_fn;
  END IF;
  EXECUTE replace(body,old_dispatch,new_dispatch);
  IF (SELECT to_jsonb(p)-'prosrc' FROM pg_proc p WHERE p.oid=dispatch_fn) IS DISTINCT FROM attrs
   THEN RAISE EXCEPTION 'dispatch function privileges changed'; END IF;
 END IF;

 SELECT pg_get_expr(conbin,conrelid) INTO STRICT body FROM pg_constraint
 WHERE conrelid='public.collection_jobs'::regclass AND conname='collection_synthetic_key_scope' AND contype='c';
 IF strpos(body,ranked_mini_qwen_v2)=0 THEN
  IF strpos(body,gtm_small_mini)=0 THEN RAISE EXCEPTION 'unexpected synthetic key scope predecessor'; END IF;
  ALTER TABLE public.collection_jobs DROP CONSTRAINT collection_synthetic_key_scope;
  EXECUTE format($c$ALTER TABLE public.collection_jobs ADD CONSTRAINT collection_synthetic_key_scope CHECK ((%s)
    OR (batch_id=%L AND mode='live' AND slot BETWEEN 0 AND 71 AND scenario_id='RP-s'||(slot/2+1)::text
        AND model=CASE WHEN slot%%2=0 THEN %L ELSE %L END AND budget_microusd=CASE WHEN slot%%2=0 THEN 150000 ELSE 1000000 END
        AND deepline_key_id IS NULL AND reward_rate_bps IS NOT DISTINCT FROM 13000)
    OR (batch_id=%L AND mode='live' AND slot BETWEEN 0 AND 71 AND scenario_id='RP-s'||(slot/2+1)::text
        AND model=CASE WHEN slot%%2=0 THEN %L ELSE %L END AND budget_microusd=CASE WHEN slot%%2=0 THEN 2500000 ELSE 500000 END
        AND deepline_key_id IS NULL AND reward_rate_bps IS NOT DISTINCT FROM 13000)
    OR (batch_id=%L AND mode='live' AND slot BETWEEN 0 AND 71 AND scenario_id='RP-s'||(slot/2+1)::text
        AND model=CASE WHEN slot%%2=0 THEN %L ELSE %L END AND budget_microusd=500000
        AND deepline_key_id IS NULL AND reward_rate_bps IS NOT DISTINCT FROM 13000)
    OR (batch_id=%L AND mode='live' AND slot BETWEEN 0 AND 95 AND scenario_id='ICP-s'||(slot/2+1)::text
        AND model=CASE WHEN slot%%2=0 THEN %L ELSE %L END AND budget_microusd=50000
        AND deepline_key_id IS NULL AND reward_rate_bps IS NOT DISTINCT FROM 13000)
    OR (batch_id=%L AND mode='live' AND slot BETWEEN 0 AND 95 AND scenario_id='ICP-s'||(slot/2+1)::text
        AND model=CASE WHEN slot%%2=0 THEN %L ELSE %L END AND budget_microusd=50000
        AND deepline_key_id IS NULL AND reward_rate_bps IS NOT DISTINCT FROM 13000)) NOT VALID$c$,
    body,
    ranked_mini_qwen_v2,mini,qwen27b,
    ranked_kimi_flash,kimi,flash,
    ranked_small_nemotron,small,nemotron,
    icp_open_qk,qwen27b,kimi,
    icp_small_flash,small,flash);
 END IF;

 IF to_regclass('arena_ops.approved_scopes') IS NOT NULL THEN
  INSERT INTO arena_ops.approved_scopes(scope_sha256,purpose,slot_count,max_spend_microusd) VALUES
   ('364f2231f69fef0bd407e5eb531d305902f8c1f6413eba550c2158435a580800',
    'SN71 Open-27B Ranked Prospecting v2 900s Mini-8192+Qwen3.8-27B canary (2 slots, RP-s1)',2,1150000),
   ('db5b8d8ce6a5fe28a2070b9ec4ccb7eae566fdd15d669fa1142e8a921a7cee7c',
    'SN71 Open-27B Ranked Prospecting v2 900s Mini-8192+Qwen3.8-27B remainder (70 slots, RP-s2..36)',70,40250000),
   ('69315046d9e40bfcab1b035940521c83022af81edae222c152a0ea230472cc22',
    'SN71 Open Ranked Prospecting v1 900s Kimi-k3.1-Pro+DeepSeek-v4.1-Flash canary (2 slots, RP-s1)',2,3000000),
   ('00d69fc76b78d82a8a0dfe7b8a548eeaa379ef40585674015e5ec430ab0945e5',
    'SN71 Open Ranked Prospecting v1 900s Kimi-k3.1-Pro+DeepSeek-v4.1-Flash remainder (70 slots, RP-s2..36)',70,105000000),
   ('908253e6da6f8028208977370d67f257afa36a2e25b317141a93cd5c3d887006',
    'SN71 Open Ranked Prospecting v1 900s Inkling-2-Small+Nemotron-3.5-Super-VL canary (2 slots, RP-s1)',2,1000000),
   ('3d9c1e88ee20f6ed70493e704d31be874e1fd365e2d18646c758ea5f2aa1a14e',
    'SN71 Open Ranked Prospecting v1 900s Inkling-2-Small+Nemotron-3.5-Super-VL remainder (70 slots, RP-s2..36)',70,35000000),
   ('9c5fa4919bc84e0f9211926b88fd65fdedb60799fbf961a4d3c6486015d2fe43',
    'SN71 Counterfactual ICP Fit Open Qwen3.8-27B+Kimi-k3.1-Pro canary (2 slots, ICP-s1)',2,100000),
   ('0bc76f8b2511f878fe9a5e4984706dbba324307a34763159b12d2709c750fc39',
    'SN71 Counterfactual ICP Fit Open Qwen3.8-27B+Kimi-k3.1-Pro remainder (94 slots, ICP-s2..48)',94,4700000),
   ('83d7fef390a312fbe2b064161989eb7f6c9ea53309e68472323489070e17e18e',
    'SN71 Counterfactual ICP Fit Standing Inkling-2-Small+DeepSeek-v4.1-Flash canary (2 slots, ICP-s1)',2,100000),
   ('ee764f220c2a90bef9a2afaf6f54c317be55d4577aaf06024c5c5b7ff89acdfc',
    'SN71 Counterfactual ICP Fit Standing Inkling-2-Small+DeepSeek-v4.1-Flash remainder (94 slots, ICP-s2..48)',94,4700000)
  ON CONFLICT (scope_sha256) DO NOTHING;

  IF (SELECT count(*) FROM arena_ops.approved_scopes
      WHERE enabled AND (scope_sha256,slot_count,max_spend_microusd) IN (
        ('364f2231f69fef0bd407e5eb531d305902f8c1f6413eba550c2158435a580800',2,1150000::bigint),
        ('db5b8d8ce6a5fe28a2070b9ec4ccb7eae566fdd15d669fa1142e8a921a7cee7c',70,40250000::bigint),
        ('69315046d9e40bfcab1b035940521c83022af81edae222c152a0ea230472cc22',2,3000000::bigint),
        ('00d69fc76b78d82a8a0dfe7b8a548eeaa379ef40585674015e5ec430ab0945e5',70,105000000::bigint),
        ('908253e6da6f8028208977370d67f257afa36a2e25b317141a93cd5c3d887006',2,1000000::bigint),
        ('3d9c1e88ee20f6ed70493e704d31be874e1fd365e2d18646c758ea5f2aa1a14e',70,35000000::bigint),
        ('9c5fa4919bc84e0f9211926b88fd65fdedb60799fbf961a4d3c6486015d2fe43',2,100000::bigint),
        ('0bc76f8b2511f878fe9a5e4984706dbba324307a34763159b12d2709c750fc39',94,4700000::bigint),
        ('83d7fef390a312fbe2b064161989eb7f6c9ea53309e68472323489070e17e18e',2,100000::bigint),
        ('ee764f220c2a90bef9a2afaf6f54c317be55d4577aaf06024c5c5b7ff89acdfc',94,4700000::bigint)))
     <> 10 THEN
   RAISE EXCEPTION 'approved 898 evaluation scopes differ';
  END IF;
 END IF;
END $register$;

CREATE OR REPLACE FUNCTION public.collection_consume_evaluation_request_v2(
 p_job uuid,p_lease text,p_request text,p_hash text,p_envelope_hash text,p_hotkey text,
 p_model text,p_route text,p_minimum bigint,p_boot uuid,p_scenario text,
 p_previous_transcript_prefix_sha256 text,p_previous_assistant_content_sha256 text)
RETURNS jsonb LANGUAGE sql VOLATILE SECURITY DEFINER SET search_path=pg_catalog AS $$
 SELECT public.collection_consume_evaluation_request_v1(p_job,p_lease,p_request,p_hash,
   p_envelope_hash,p_hotkey,p_model,p_route,p_minimum,p_boot,j.batch_id,p_scenario,
   p_previous_transcript_prefix_sha256,p_previous_assistant_content_sha256)
 FROM public.collection_jobs j WHERE j.job_id=p_job AND j.batch_id IN (
   'pool-cdee88411edaf34cfb9253409c5296d564935aeaf0d4bd493682514521a6c8aa',
   'pool-278d246327e615b545d1c6c16f5999784e8d1f44db49e6227adaabfb33668afd',
   'pool-09d8abb1e7b7b63d53acc95b7c56e10da53e1ab836547923ce038114fcf16611',
   'pool-f5a432a3fdeddbe348cef434406ca45e589d6d314cad272bfa5735ffed74bd96',
   'pool-ac42127c05a854210484e62f7191e4157fb286076716d6eeee69fdb59c985d75',
   'pool-1f23a6d306fc6da1982559c632ca3139c6b741192a09f96c890e1e398d2b61df',
   'pool-c248c10dfb5d95b2232f672659bf8009fe590a202bc3c36956e7e00ef289349d',
   'pool-cb3d63271ff1eea7085878da00bb391f541b70974d1fe76f7ccd0405a9b60fa9',
   'pool-e029aae0095f09abd5b45166f618735a12b6b8b4051d96a2a0bbddbd0a505d7e',
   'pool-0bc9f3454afd94cfd87f0c9451588c574898ed5d46446e1d7cda6a1bcd688d48',
   'pool-0fe37a6f2608c07ed25a9c32ac9ba286ef9566d183cf5f78c9c15ae7b9f72c43',
   'pool-879940d5f045db2df1ff9227bf5bec13e8046b26691cc5b398ac92556631a6f6',
   'pool-fa9c7b002b5dff1b51c6df13b0c264cedda16103a8c938e1f2ee9eaaa5ef0415',
   'pool-8885bb585508c15cb30333027e7022b7271baa064125f70a5c9e9b939b465f2f',
   'pool-79ede39b650e8d3d7eab18a9fdadaaf788b14c35216ad916f644afda44724234',
   'pool-7372ef85eb63447f9eb9193557de089e45615dd7d56e4a71c4847b36f8a20333',
   'pool-c277713e8d771f3d9e85b9a46803c5fed0dd253ad596539ebbe60d3c703edf3b',
   'pool-85db70d1bfb3bc982993dd1b2d851f0e3f3d3aa61cfc5ae8102c62ad09d6dfe8',
   'pool-945962594a38a22e6f8bb255d00cf42c62aaa1ac9d5ac011d973b638639f8d2d',
   'pool-8e4bd225a376b4cceba502637e8e104c484153a836b4075b2aab6d301889b5ff',
   'pool-7531b48ce0e6e73e21aede6fcadbb7cc767ef90c2f1cb7ee9fcc51847e0883f5',
   'pool-558c992bbb73adeece5e3635909034390f4d884b62943175be25240ac13db9a6',
   'pool-d2fd638bc2f7fdbc4c8b836e1da7eba1068a9338fba96753b38fa9fb771597b0',
   'pool-ea99822650e3a11c8d2b7ed44a0d2194cfba2f0ed9218cc5401141b62d1eb33e',
   'pool-3a70221c43c6f17afa3409fd67438262dd52dba628846e25ea517713f6f033ee',
   'pool-d236d347d9037313586578a6f3d121e2665befb4ab740775bbf8d56def1bb20a',
   'pool-902e532b4b96a676f60286438a88705143121a49542ecea2ba9eee9ae279730b',
   'pool-68678c396849f25169ca4c925a519a75735da0d71d31634e6d4ab16a1112fb08')
$$;
ALTER FUNCTION public.collection_consume_evaluation_request_v2(uuid,text,text,text,text,text,text,text,bigint,uuid,text,text,text) OWNER TO lab_arena_owner;
REVOKE ALL ON FUNCTION public.collection_consume_evaluation_request_v2(uuid,text,text,text,text,text,text,text,bigint,uuid,text,text,text)
 FROM PUBLIC,anon,authenticated,service_role;
GRANT EXECUTE ON FUNCTION public.collection_consume_evaluation_request_v2(uuid,text,text,text,text,text,text,text,bigint,uuid,text,text,text) TO lab_arena_service;

DO $restore_acl$
DECLARE state record;
BEGIN
 SELECT * INTO STRICT state FROM eval_898_acl;
 IF NOT state.had_create THEN REVOKE CREATE ON SCHEMA public FROM lab_arena_owner; END IF;
 IF (SELECT nspacl FROM pg_namespace WHERE nspname='public') IS DISTINCT FROM state.nspacl THEN
   RAISE EXCEPTION 'public schema privileges changed';
 END IF;
END $restore_acl$;
NOTIFY pgrst,'reload schema';
COMMIT;
ALTER TABLE public.collection_jobs VALIDATE CONSTRAINT collection_synthetic_key_scope;
