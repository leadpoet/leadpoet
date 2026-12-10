-- Register the P-panel component gap read price check: 40 units from Poet's four sandbox panels
-- (ten each of heldout-P8, V3-BRIEF-REVIEW-DEV, contact-P9 and contact-P10) at Poet commit 72ed44fa.
-- Slot 2n is Claude Sonnet 5.5 on google-vertex/global (2,000,000 micro-USD per job) and slot 2n+1 is
-- untuned Inkling-2-Mini on primeintellect/flex (150,000 micro-USD per job), on the same unit. Outputs
-- are evaluation only, with up to 64 requests per job. The generic evaluation guards admitted only
-- 72-, 96- and 160-slot rosters; they now also admit 80. Admits the canary and remainder
-- queue-priority scope digests. The 760-unit remainder stage is not registered here.
-- Requires migration 909.
BEGIN;
SET LOCAL search_path=pg_catalog;
SET LOCAL lock_timeout='5s';
SET LOCAL statement_timeout='60s';
SELECT pg_advisory_xact_lock(hashtextextended('lab-arena-claim-control',0));
SELECT pg_advisory_xact_lock(hashtextextended('collection_claim:finney:71',0));

CREATE TEMP TABLE eval_910_acl ON COMMIT DROP AS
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
 ranked_mini_qwen_v3 constant text:='pool-f24367a961d0d8bfd796cd3f9658bfdcffba0855432740cb210bb21b5535b7c8';
 ranked_kimi_flash_v2 constant text:='pool-2219de1e8ef1b6d279011be9a3ca41c3cba020079969443bab322f97f93c6748';
 ranked_small_nemotron_v2 constant text:='pool-8756a21a912daebcff87061d1a5bf66b85c225e7157a990d9be9f6c76959246e';
 submit_checks_v2 constant text:='pool-a0599b154360bbcf83801e5e77724d8f91f4850a85cd1576b55e0ed1d3e57945';
 ranked_mini_qwen_v4 constant text:='pool-eecc3652f1b9e6b13dcae3d9621c7c5c98cd6ebd1588d52e7dba8eb8f2f2400c';
 ranked_kimi_flash_v3 constant text:='pool-ade865f1c0c30f5375f96c41224b114085a360d08485cd562f6f0258de3dcc04';
 ranked_small_nemotron_v3 constant text:='pool-7d5a00261af76a0f2d5fc9d7e9ba6770a9c0d10e5d8ec8d3fc0e144504e98c26';
 gtm_mini_luna constant text:='pool-4c21987dc38a55826ff28a80b4f1ab50bf26a5c2d1afba64d6de61c3fba4a640';
 gtm_mini_off_luna constant text:='pool-d4c341533a85e6ead5bcf9f49288e5183638bdf363f1fd3d1f4043c0557371fb';
 submit_checks_v3 constant text:='pool-0a56f3dab21db42cf5e9e5cee26980dd7d75daad8ab895d3dc8565201cb84ca3';
 ranked_mini_qwen_v5 constant text:='pool-9adfd9ff37eb61ce071251137d1c0459d8759b12589e1c047158c447c35f9e13';
 icp_mini_luna constant text:='pool-6cfde0685cd7619321e069ca4aaa9af1b3a925bd8c08369fba34978f616b780d';
 ranked_mini_luna constant text:='pool-88a760d9767a3c4bdfa138934bb45a0686033b40476d3d3ef08ea9c362b8843c';
 qwen_submit_checks constant text:='pool-c9a95baecf6bafb4073e73ae5e41685f9d577ccc21c8d1b34f819abfeeeee411';

 p_panel_price_check constant text:='pool-959c74246bae25664e7bd492daa512059339e1fed3fc6c563a5d3f70114fb721';
 poet_commit constant text:='72ed44fa16d32900b12ee345972a1f7391830255';
 terms constant text:='sha256:1655fcba4ba721aa1559c073e1430853450b1771ebf2dea7c74c5a74c4768df1';
 sonnet constant text:='anthropic/claude-sonnet-5.5';
 mini constant text:='thinkingmachines/inkling-2-mini';
 pp_routes constant jsonb:=jsonb_build_object(sonnet,'google-vertex/global',mini,'primeintellect/flex');
 pp_caps constant jsonb:=jsonb_build_object(sonnet,3890000,mini,150000);
 pp_prices constant jsonb:=jsonb_build_object(sonnet,0,mini,0);
 -- One scenario per unit, in slot-pair order: collection_p_panel_spec.plan("price_check").
 pp_units constant jsonb:='["PH8-s40000053","PH8-s40000010","PH8-s40000070","PH8-s40000182","PH8-s40000056",
  "PH8-s40000107","PH8-s40000045","PH8-s40000131","PH8-s40000069","PH8-s40000028",
  "PBR-s1","PBR-s138","PBR-s44","PBR-s54","PBR-s189","PBR-s109","PBR-s89","PBR-s157","PBR-s39","PBR-s79",
  "PC9-s40000131","PC9-s40000097","PC9-s40000161","PC9-s40000085","PC9-s40000027",
  "PC9-s40000179","PC9-s40000108","PC9-s40000155","PC9-s40000121","PC9-s40000128",
  "PC10-s40000098","PC10-s40000182","PC10-s40000127","PC10-s40000128","PC10-s40000180",
  "PC10-s40000054","PC10-s40000000","PC10-s40000151","PC10-s40000109","PC10-s40000079"]'::jsonb;
 pp_scenarios jsonb; pp_models jsonb;
 known text:=quote_literal(original)||','||quote_literal(public_v2)||','||quote_literal(bounded_v3)||','||quote_literal(gate0)||','||quote_literal(icp_frontier)||','||quote_literal(gtm_gate0)||','||quote_literal(gtm_sonnet_full)||','||quote_literal(gate0_v2)||','||quote_literal(gtm_gate0_v2)||','||quote_literal(gtm_sonnet_v2)||','||quote_literal(gate0_v3)||','||quote_literal(ranked_sol_sonnet)||','||quote_literal(gtm_sol_sonnet)||','||quote_literal(gtm_open27b)||','||quote_literal(submit_checks)||','||quote_literal(gate0_v4)||','||quote_literal(ranked_open27b)||','||quote_literal(gtm_kimi_mistral)||','||quote_literal(gate0_v5)||','||quote_literal(ranked_qwen_sol)||','||quote_literal(gtm_opus_sol)||','||quote_literal(ranked_mini_qwen)||','||quote_literal(gtm_nemotron_flash)||','||quote_literal(gtm_small_mini)||','||quote_literal(ranked_mini_qwen_v2)||','||quote_literal(ranked_kimi_flash)||','||quote_literal(ranked_small_nemotron)||','||quote_literal(icp_open_qk)||','||quote_literal(icp_small_flash)||','||quote_literal(ranked_mini_qwen_v3)||','||quote_literal(ranked_kimi_flash_v2)||','||quote_literal(ranked_small_nemotron_v2)||','||quote_literal(submit_checks_v2)||','||quote_literal(ranked_mini_qwen_v4)||','||quote_literal(ranked_kimi_flash_v3)||','||quote_literal(ranked_small_nemotron_v3)||','||quote_literal(gtm_mini_luna)||','||quote_literal(gtm_mini_off_luna)||','||quote_literal(submit_checks_v3)||','||quote_literal(ranked_mini_qwen_v5)||','||quote_literal(icp_mini_luna)||','||quote_literal(ranked_mini_luna)||','||quote_literal(qwen_submit_checks);
 marker text:=known||')';
 extended text:=known||','||quote_literal(p_panel_price_check)||')';
 old_sizes constant text:='total NOT IN (72,96,160)';
 new_sizes constant text:='total NOT IN (72,80,96,160)';
 claim_fn regprocedure:='public.collection_governed_claim_v1(uuid,text,text,text,text,jsonb,jsonb,jsonb,jsonb,text,text,bigint,jsonb)'::regprocedure;
 dispatch_fn regprocedure:='public.collection_dispatch_vault_reservation_v1(uuid,text,text,text,text,text,text,text,bigint,uuid)'::regprocedure;
 f regprocedure; body text; attrs jsonb; expected integer;
 old_dispatch text; new_dispatch text;
BEGIN
 IF NOT EXISTS (SELECT FROM public.collection_evaluation_rosters WHERE batch_id=qwen_submit_checks)
 THEN RAISE EXCEPTION 'migration 910 requires migration 909'; END IF;

 SELECT jsonb_agg(pp_units->(slot/2) ORDER BY slot),
        jsonb_agg(CASE WHEN slot%2=0 THEN sonnet ELSE mini END ORDER BY slot)
 INTO pp_scenarios,pp_models FROM generate_series(0,79) slots(slot);
 IF jsonb_array_length(pp_units)<>40 OR jsonb_array_length(pp_scenarios)<>80
    OR (SELECT count(DISTINCT u) FROM jsonb_array_elements_text(pp_units) u)<>40
 THEN RAISE EXCEPTION 'p-panel price check units differ'; END IF;

 INSERT INTO public.collection_evaluation_rosters(batch_id,namespace,purpose,route_map,slot_caps,canary_slots,max_unique_requests)
 VALUES(p_panel_price_check,'evaluation','evaluation_chat_v1',pp_routes,pp_caps,ARRAY[0,1],64) ON CONFLICT (batch_id) DO NOTHING;
 IF NOT EXISTS (SELECT FROM public.collection_evaluation_rosters r WHERE r.batch_id=p_panel_price_check
    AND (r.namespace,r.purpose,r.route_map,r.slot_caps,r.canary_slots,r.max_unique_requests)=
        ('evaluation','evaluation_chat_v1',pp_routes,pp_caps,ARRAY[0,1],64))
 THEN RAISE EXCEPTION 'p-panel price check evaluation roster conflict'; END IF;

 INSERT INTO public.collection_batches(batch_id,mode,harness_commit,scenario_ids,models,prices,budgets,experiment_terms_hash)
 VALUES(p_panel_price_check,'live',poet_commit,pp_scenarios,pp_models,pp_prices,pp_caps,terms) ON CONFLICT (batch_id) DO NOTHING;
 IF NOT EXISTS (SELECT FROM public.collection_batches r WHERE r.batch_id=p_panel_price_check
    AND (r.mode,r.harness_commit,r.scenario_ids,r.models,r.prices,r.budgets,r.experiment_terms_hash)=
        ('live',poet_commit,pp_scenarios,pp_models,pp_prices,pp_caps,terms))
 THEN RAISE EXCEPTION 'p-panel price check batch conflict'; END IF;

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
  IF cardinality(string_to_array(body,marker))<>expected+1 OR strpos(body,p_panel_price_check)>0
   THEN RAISE EXCEPTION 'unexpected evaluation predicates in %',f; END IF;
  EXECUTE replace(body,marker,extended);
  IF (SELECT to_jsonb(p)-'prosrc' FROM pg_proc p WHERE p.oid=f) IS DISTINCT FROM attrs
   THEN RAISE EXCEPTION 'evaluation function privileges changed in %',f; END IF;
 END LOOP;

 -- The job guard and the request consumer read every roster's size from its batch. Admit 80 slots;
 -- an 80-slot roster keeps its registered max_unique_requests (64), as 72-slot rosters do.
 FOR f IN SELECT * FROM (VALUES
  ('public.collection_evaluation_job_guard_v1()'::regprocedure),
  ('public.collection_consume_evaluation_request_v1(uuid,text,text,text,text,text,text,text,bigint,uuid,text,text,text,text)'::regprocedure)
 ) AS targets(fn) LOOP
  SELECT pg_get_functiondef(p.oid),to_jsonb(p)-'prosrc' INTO STRICT body,attrs
  FROM pg_proc p WHERE p.oid=f AND p.proowner='lab_arena_owner'::regrole;
  IF cardinality(string_to_array(body,new_sizes))=2 AND strpos(body,old_sizes)=0 THEN CONTINUE; END IF;
  IF cardinality(string_to_array(body,old_sizes))<>2 OR strpos(body,new_sizes)>0
   THEN RAISE EXCEPTION 'unexpected evaluation roster sizes in %',f; END IF;
  EXECUTE replace(body,old_sizes,new_sizes);
  IF (SELECT to_jsonb(p)-'prosrc' FROM pg_proc p WHERE p.oid=f) IS DISTINCT FROM attrs
   THEN RAISE EXCEPTION 'evaluation function privileges changed in %',f; END IF;
 END LOOP;

 SELECT pg_get_functiondef(p.oid),to_jsonb(p)-'prosrc' INTO STRICT body,attrs
 FROM pg_proc p WHERE p.oid=dispatch_fn AND p.proowner='lab_arena_owner'::regrole;
 old_dispatch:=format('(p_model=%L AND p_route=''primeintellect/flex'' AND j.batch_id NOT IN (%L,%L,%L,%L,%L,%L,%L,%L,%L,%L,%L,%L,%L,%L,%L,%L,%L,%L,%L,%L,%L,%L))',mini,gate0,gtm_gate0,gtm_sonnet_full,gate0_v2,gtm_gate0_v2,gtm_sonnet_v2,gate0_v3,submit_checks,gate0_v4,gate0_v5,ranked_mini_qwen,gtm_small_mini,ranked_mini_qwen_v2,ranked_mini_qwen_v3,submit_checks_v2,ranked_mini_qwen_v4,gtm_mini_luna,gtm_mini_off_luna,submit_checks_v3,ranked_mini_qwen_v5,icp_mini_luna,ranked_mini_luna);
 new_dispatch:=format('(p_model=%L AND p_route=''primeintellect/flex'' AND j.batch_id NOT IN (%L,%L,%L,%L,%L,%L,%L,%L,%L,%L,%L,%L,%L,%L,%L,%L,%L,%L,%L,%L,%L,%L,%L))',mini,gate0,gtm_gate0,gtm_sonnet_full,gate0_v2,gtm_gate0_v2,gtm_sonnet_v2,gate0_v3,submit_checks,gate0_v4,gate0_v5,ranked_mini_qwen,gtm_small_mini,ranked_mini_qwen_v2,ranked_mini_qwen_v3,submit_checks_v2,ranked_mini_qwen_v4,gtm_mini_luna,gtm_mini_off_luna,submit_checks_v3,ranked_mini_qwen_v5,icp_mini_luna,ranked_mini_luna,p_panel_price_check);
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
 IF strpos(body,p_panel_price_check)=0 THEN
  IF strpos(body,qwen_submit_checks)=0 THEN RAISE EXCEPTION 'unexpected synthetic key scope predecessor'; END IF;
  ALTER TABLE public.collection_jobs DROP CONSTRAINT collection_synthetic_key_scope;
  EXECUTE format($c$ALTER TABLE public.collection_jobs ADD CONSTRAINT collection_synthetic_key_scope CHECK ((%s)
    OR (batch_id=%L AND mode='live' AND slot BETWEEN 0 AND 79 AND scenario_id ~ '^(PH8|PBR|PC9|PC10)-s[1-9][0-9]{0,7}$'
        AND model=CASE WHEN slot%%2=0 THEN %L ELSE %L END AND budget_microusd=CASE WHEN slot%%2=0 THEN 3890000 ELSE 150000 END
        AND deepline_key_id IS NULL AND reward_rate_bps IS NOT DISTINCT FROM 13000)) NOT VALID$c$,
    body,p_panel_price_check,sonnet,mini);
 END IF;

 IF to_regclass('arena_ops.approved_scopes') IS NOT NULL THEN
  INSERT INTO arena_ops.approved_scopes(scope_sha256,purpose,slot_count,max_spend_microusd) VALUES
   ('e854f9cfe545f5771b33282bed8bc152f7138b97a072152727c08e06c4b22e75',
    'SN71 P-panel component gap price check Sonnet-5.5+Inkling-2-Mini canary (2 slots, PH8-s40000053)',2,4040000),
   ('23f8519139c4444d1b3bbe284fa406eec3d3e1e94c22716615618148fe61d802',
    'SN71 P-panel component gap price check Sonnet-5.5+Inkling-2-Mini remainder (78 slots, 39 units)',78,157560000)
  ON CONFLICT (scope_sha256) DO NOTHING;

  IF (SELECT count(*) FROM arena_ops.approved_scopes
      WHERE enabled AND (scope_sha256,slot_count,max_spend_microusd) IN (
        ('e854f9cfe545f5771b33282bed8bc152f7138b97a072152727c08e06c4b22e75',2,4040000::bigint),
        ('23f8519139c4444d1b3bbe284fa406eec3d3e1e94c22716615618148fe61d802',78,157560000::bigint)))
     <> 2 THEN
   RAISE EXCEPTION 'approved 910 evaluation scopes differ';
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
   'pool-68678c396849f25169ca4c925a519a75735da0d71d31634e6d4ab16a1112fb08',
   'pool-f24367a961d0d8bfd796cd3f9658bfdcffba0855432740cb210bb21b5535b7c8',
   'pool-2219de1e8ef1b6d279011be9a3ca41c3cba020079969443bab322f97f93c6748',
   'pool-8756a21a912daebcff87061d1a5bf66b85c225e7157a990d9be9f6c76959246e',
   'pool-a0599b154360bbcf83801e5e77724d8f91f4850a85cd1576b55e0ed1d3e57945',
   'pool-eecc3652f1b9e6b13dcae3d9621c7c5c98cd6ebd1588d52e7dba8eb8f2f2400c',
   'pool-ade865f1c0c30f5375f96c41224b114085a360d08485cd562f6f0258de3dcc04',
   'pool-7d5a00261af76a0f2d5fc9d7e9ba6770a9c0d10e5d8ec8d3fc0e144504e98c26',
   'pool-4c21987dc38a55826ff28a80b4f1ab50bf26a5c2d1afba64d6de61c3fba4a640',
   'pool-d4c341533a85e6ead5bcf9f49288e5183638bdf363f1fd3d1f4043c0557371fb',
   'pool-0a56f3dab21db42cf5e9e5cee26980dd7d75daad8ab895d3dc8565201cb84ca3',
   'pool-9adfd9ff37eb61ce071251137d1c0459d8759b12589e1c047158c447c35f9e13',
   'pool-6cfde0685cd7619321e069ca4aaa9af1b3a925bd8c08369fba34978f616b780d',
   'pool-88a760d9767a3c4bdfa138934bb45a0686033b40476d3d3ef08ea9c362b8843c',
   'pool-c9a95baecf6bafb4073e73ae5e41685f9d577ccc21c8d1b34f819abfeeeee411',
   'pool-959c74246bae25664e7bd492daa512059339e1fed3fc6c563a5d3f70114fb721')
   -- Reasoning-off Mini jobs take only the frozen reasoning-off request, which the gateway
   -- binds to their batch through v1; the default Mini request may not reach them here.
   AND NOT (j.batch_id='pool-d4c341533a85e6ead5bcf9f49288e5183638bdf363f1fd3d1f4043c0557371fb' AND p_model='thinkingmachines/inkling-2-mini')
$$;
ALTER FUNCTION public.collection_consume_evaluation_request_v2(uuid,text,text,text,text,text,text,text,bigint,uuid,text,text,text) OWNER TO lab_arena_owner;
REVOKE ALL ON FUNCTION public.collection_consume_evaluation_request_v2(uuid,text,text,text,text,text,text,text,bigint,uuid,text,text,text)
 FROM PUBLIC,anon,authenticated,service_role;
GRANT EXECUTE ON FUNCTION public.collection_consume_evaluation_request_v2(uuid,text,text,text,text,text,text,text,bigint,uuid,text,text,text) TO lab_arena_service;

DO $restore_acl$
DECLARE state record;
BEGIN
 SELECT * INTO STRICT state FROM eval_910_acl;
 IF NOT state.had_create THEN REVOKE CREATE ON SCHEMA public FROM lab_arena_owner; END IF;
 IF (SELECT nspacl FROM pg_namespace WHERE nspname='public') IS DISTINCT FROM state.nspacl THEN
   RAISE EXCEPTION 'public schema privileges changed';
 END IF;
END $restore_acl$;
NOTIFY pgrst,'reload schema';
COMMIT;
ALTER TABLE public.collection_jobs VALIDATE CONSTRAINT collection_synthetic_key_scope;
