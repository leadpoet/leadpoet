-- Register the three GPT-6.2 Sol P-panel evaluation rosters and approve one canary per panel.
-- Evaluation only; inputs are made-up cases; outputs never enter a training store (each manifest
-- declares use=evaluation_only, inputs=synthetic, training=quarantined). Poet commit 72ed44fa,
-- Stage 1 unit IDs, 64 requests per job.
--
-- Sol arm (Poet-26B docs/component-gap-read.md, "Opus 5.5 and Sol arms on heldout-P8, contact-P9
-- and contact-P10", amended by Poet PR 569): GPT-6.2 Sol (azure, 300,000 micro-USD per job) once on
-- each of the 200 units of one panel per roster, the same units in the same order as migration 953's
-- Opus rosters, Stage 1 settings:
--   * sol_p10: contact-P10, action protocol v1;
--   * sol_p9: contact-P9, action protocol v1;
--   * sol_p8: heldout-P8, action protocol v2.
-- SAFETY RETENTION IS IN EFFECT on every Sol job: every Sol endpoint reports safety retention, so
-- these three rosters run under the one named exception to the lane's strict zero-retention filter
-- (lab_arena/collection_prices.py SAFETY_RETENTION_ROSTERS). Strict zero retention stays the default
-- for every other roster; every new exemption needs its own named decision and its own test.
-- Like 953's frontier rosters these 200-slot rosters keep 64 requests by name, and the gateway reaches
-- them only through the named-batch check (v1 consume with p_batch); the job-row list (v2 consume)
-- names none of them. Batches of 50 units follow, in the order contact-P10, contact-P9, heldout-P8,
-- each later batch migration sized against the shared $63.08 settled-charge bound of the frontier
-- arm ($82 of SN71 subnet emissions).
--
-- Admits three canary queue-priority scope digests, the first two units of each Sol roster (2 slots,
-- 600,000 micro-USD of caps each): 6 slots and 1,800,000 micro-USD of original caps in all, at most
-- 2.34 USD of SN71 subnet emissions at the 1.30x reward rate. Every other slot stays unapproved until a
-- later migration approves it. Requires 953.
BEGIN;
SET LOCAL search_path=pg_catalog;
SET LOCAL lock_timeout='5s';
SET LOCAL statement_timeout='60s';
SELECT pg_advisory_xact_lock(hashtextextended('lab-arena-claim-control',0));
SELECT pg_advisory_xact_lock(hashtextextended('collection_claim:finney:71',0));

DO $register$
DECLARE
 pp_opus_p10 constant text:='pool-adf8fdcbbc023017bf02ba7833da9dc72eb4534f0c93f34885b162600a541af0';
 pp_opus_p9 constant text:='pool-f9dd28043f3c83148989514df24fc07d75fbe0d34fe7ac1de3782b454042f581';
 pp_opus_p8 constant text:='pool-e263ab42a8c936d5b581ebc73f67d91dcc6fcfbe2adac1ec0d0232b23624683a';
 pp_pro_kimi_p9p10_off constant text:='pool-31e0dbb9839e216de5299f6282190fa93d97f735d53e5dd66ca2b40b861a03e8';
 pp_qwen_flash_p9p10_off constant text:='pool-63ecf2e71846f346e704d17c16f126e4cc6e35a655013b6a1be2a8379066d5e4';
 pp_mistral_nemotron_p9p10_off constant text:='pool-f987bbd42c4a391ba00f4bb2aebec70cbc948f55850abff81b93bb0fd201175d';
 pp_sol_p10 constant text:='pool-103d44ceb5164db9907715929798a3783192fc56c56188a345607fda3ca887c3';
 pp_sol_p9 constant text:='pool-f00e2fa7009f4cad753c9c3bf0b885f7c0e5ee04e537ae59bbb92e81387ccab8';
 pp_sol_p8 constant text:='pool-ccaa8ebf8a38a0b23f05eb02a6022f79de987bb033693da35bbd75ee5ddf8ca8';
 poet_commit constant text:='72ed44fa16d32900b12ee345972a1f7391830255';
 terms constant text:='sha256:1655fcba4ba721aa1559c073e1430853450b1771ebf2dea7c74c5a74c4768df1';
 sol constant text:='openai/gpt-6.2-sol';
 -- One scenario per unit, in slot order: collection_p_panel_spec.plan("sol_p10"), the same as "opus_p10".
 u_sol_p10 constant jsonb:='["PC10-s40000000","PC10-s40000001","PC10-s40000002","PC10-s40000003","PC10-s40000004","PC10-s40000005","PC10-s40000006","PC10-s40000007",
  "PC10-s40000008","PC10-s40000009","PC10-s40000010","PC10-s40000011","PC10-s40000012","PC10-s40000013","PC10-s40000014","PC10-s40000015",
  "PC10-s40000016","PC10-s40000017","PC10-s40000018","PC10-s40000019","PC10-s40000020","PC10-s40000021","PC10-s40000022","PC10-s40000023",
  "PC10-s40000024","PC10-s40000025","PC10-s40000026","PC10-s40000027","PC10-s40000028","PC10-s40000029","PC10-s40000030","PC10-s40000031",
  "PC10-s40000032","PC10-s40000033","PC10-s40000034","PC10-s40000035","PC10-s40000036","PC10-s40000037","PC10-s40000038","PC10-s40000039",
  "PC10-s40000040","PC10-s40000041","PC10-s40000042","PC10-s40000043","PC10-s40000044","PC10-s40000045","PC10-s40000046","PC10-s40000047",
  "PC10-s40000048","PC10-s40000049","PC10-s40000050","PC10-s40000051","PC10-s40000052","PC10-s40000053","PC10-s40000054","PC10-s40000055",
  "PC10-s40000056","PC10-s40000057","PC10-s40000058","PC10-s40000059","PC10-s40000060","PC10-s40000061","PC10-s40000062","PC10-s40000063",
  "PC10-s40000064","PC10-s40000065","PC10-s40000066","PC10-s40000067","PC10-s40000068","PC10-s40000069","PC10-s40000070","PC10-s40000071",
  "PC10-s40000072","PC10-s40000073","PC10-s40000074","PC10-s40000075","PC10-s40000076","PC10-s40000077","PC10-s40000078","PC10-s40000079",
  "PC10-s40000080","PC10-s40000081","PC10-s40000082","PC10-s40000083","PC10-s40000084","PC10-s40000085","PC10-s40000086","PC10-s40000087",
  "PC10-s40000088","PC10-s40000089","PC10-s40000090","PC10-s40000091","PC10-s40000092","PC10-s40000093","PC10-s40000094","PC10-s40000095",
  "PC10-s40000096","PC10-s40000097","PC10-s40000098","PC10-s40000099","PC10-s40000100","PC10-s40000101","PC10-s40000102","PC10-s40000103",
  "PC10-s40000104","PC10-s40000105","PC10-s40000106","PC10-s40000107","PC10-s40000108","PC10-s40000109","PC10-s40000110","PC10-s40000111",
  "PC10-s40000112","PC10-s40000113","PC10-s40000114","PC10-s40000115","PC10-s40000116","PC10-s40000117","PC10-s40000118","PC10-s40000119",
  "PC10-s40000120","PC10-s40000121","PC10-s40000122","PC10-s40000123","PC10-s40000124","PC10-s40000125","PC10-s40000126","PC10-s40000127",
  "PC10-s40000128","PC10-s40000129","PC10-s40000130","PC10-s40000131","PC10-s40000132","PC10-s40000133","PC10-s40000134","PC10-s40000135",
  "PC10-s40000136","PC10-s40000137","PC10-s40000138","PC10-s40000139","PC10-s40000140","PC10-s40000141","PC10-s40000142","PC10-s40000143",
  "PC10-s40000144","PC10-s40000145","PC10-s40000146","PC10-s40000147","PC10-s40000148","PC10-s40000149","PC10-s40000150","PC10-s40000151",
  "PC10-s40000152","PC10-s40000153","PC10-s40000154","PC10-s40000155","PC10-s40000156","PC10-s40000157","PC10-s40000158","PC10-s40000159",
  "PC10-s40000160","PC10-s40000161","PC10-s40000162","PC10-s40000163","PC10-s40000164","PC10-s40000165","PC10-s40000166","PC10-s40000167",
  "PC10-s40000168","PC10-s40000169","PC10-s40000170","PC10-s40000171","PC10-s40000172","PC10-s40000173","PC10-s40000174","PC10-s40000175",
  "PC10-s40000176","PC10-s40000177","PC10-s40000178","PC10-s40000179","PC10-s40000180","PC10-s40000181","PC10-s40000182","PC10-s40000183",
  "PC10-s40000184","PC10-s40000185","PC10-s40000186","PC10-s40000187","PC10-s40000188","PC10-s40000189","PC10-s40000190","PC10-s40000191",
  "PC10-s40000192","PC10-s40000193","PC10-s40000194","PC10-s40000195","PC10-s40000196","PC10-s40000197","PC10-s40000198","PC10-s40000199"]'::jsonb;
 -- One scenario per unit, in slot order: collection_p_panel_spec.plan("sol_p9"), the same as "opus_p9".
 u_sol_p9 constant jsonb:='["PC9-s40000000","PC9-s40000001","PC9-s40000002","PC9-s40000003","PC9-s40000004","PC9-s40000005","PC9-s40000006","PC9-s40000007",
  "PC9-s40000008","PC9-s40000009","PC9-s40000010","PC9-s40000011","PC9-s40000012","PC9-s40000013","PC9-s40000014","PC9-s40000015",
  "PC9-s40000016","PC9-s40000017","PC9-s40000018","PC9-s40000019","PC9-s40000020","PC9-s40000021","PC9-s40000022","PC9-s40000023",
  "PC9-s40000024","PC9-s40000025","PC9-s40000026","PC9-s40000027","PC9-s40000028","PC9-s40000029","PC9-s40000030","PC9-s40000031",
  "PC9-s40000032","PC9-s40000033","PC9-s40000034","PC9-s40000035","PC9-s40000036","PC9-s40000037","PC9-s40000038","PC9-s40000039",
  "PC9-s40000040","PC9-s40000041","PC9-s40000042","PC9-s40000043","PC9-s40000044","PC9-s40000045","PC9-s40000046","PC9-s40000047",
  "PC9-s40000048","PC9-s40000049","PC9-s40000050","PC9-s40000051","PC9-s40000052","PC9-s40000053","PC9-s40000054","PC9-s40000055",
  "PC9-s40000056","PC9-s40000057","PC9-s40000058","PC9-s40000059","PC9-s40000060","PC9-s40000061","PC9-s40000062","PC9-s40000063",
  "PC9-s40000064","PC9-s40000065","PC9-s40000066","PC9-s40000067","PC9-s40000068","PC9-s40000069","PC9-s40000070","PC9-s40000071",
  "PC9-s40000072","PC9-s40000073","PC9-s40000074","PC9-s40000075","PC9-s40000076","PC9-s40000077","PC9-s40000078","PC9-s40000079",
  "PC9-s40000080","PC9-s40000081","PC9-s40000082","PC9-s40000083","PC9-s40000084","PC9-s40000085","PC9-s40000086","PC9-s40000087",
  "PC9-s40000088","PC9-s40000089","PC9-s40000090","PC9-s40000091","PC9-s40000092","PC9-s40000093","PC9-s40000094","PC9-s40000095",
  "PC9-s40000096","PC9-s40000097","PC9-s40000098","PC9-s40000099","PC9-s40000100","PC9-s40000101","PC9-s40000102","PC9-s40000103",
  "PC9-s40000104","PC9-s40000105","PC9-s40000106","PC9-s40000107","PC9-s40000108","PC9-s40000109","PC9-s40000110","PC9-s40000111",
  "PC9-s40000112","PC9-s40000113","PC9-s40000114","PC9-s40000115","PC9-s40000116","PC9-s40000117","PC9-s40000118","PC9-s40000119",
  "PC9-s40000120","PC9-s40000121","PC9-s40000122","PC9-s40000123","PC9-s40000124","PC9-s40000125","PC9-s40000126","PC9-s40000127",
  "PC9-s40000128","PC9-s40000129","PC9-s40000130","PC9-s40000131","PC9-s40000132","PC9-s40000133","PC9-s40000134","PC9-s40000135",
  "PC9-s40000136","PC9-s40000137","PC9-s40000138","PC9-s40000139","PC9-s40000140","PC9-s40000141","PC9-s40000142","PC9-s40000143",
  "PC9-s40000144","PC9-s40000145","PC9-s40000146","PC9-s40000147","PC9-s40000148","PC9-s40000149","PC9-s40000150","PC9-s40000151",
  "PC9-s40000152","PC9-s40000153","PC9-s40000154","PC9-s40000155","PC9-s40000156","PC9-s40000157","PC9-s40000158","PC9-s40000159",
  "PC9-s40000160","PC9-s40000161","PC9-s40000162","PC9-s40000163","PC9-s40000164","PC9-s40000165","PC9-s40000166","PC9-s40000167",
  "PC9-s40000168","PC9-s40000169","PC9-s40000170","PC9-s40000171","PC9-s40000172","PC9-s40000173","PC9-s40000174","PC9-s40000175",
  "PC9-s40000176","PC9-s40000177","PC9-s40000178","PC9-s40000179","PC9-s40000180","PC9-s40000181","PC9-s40000182","PC9-s40000183",
  "PC9-s40000184","PC9-s40000185","PC9-s40000186","PC9-s40000187","PC9-s40000188","PC9-s40000189","PC9-s40000190","PC9-s40000191",
  "PC9-s40000192","PC9-s40000193","PC9-s40000194","PC9-s40000195","PC9-s40000196","PC9-s40000197","PC9-s40000198","PC9-s40000199"]'::jsonb;
 -- One scenario per unit, in slot order: collection_p_panel_spec.plan("sol_p8"), the same as "opus_p8".
 u_sol_p8 constant jsonb:='["PH8-s40000000","PH8-s40000001","PH8-s40000002","PH8-s40000003","PH8-s40000004","PH8-s40000005","PH8-s40000006","PH8-s40000007",
  "PH8-s40000008","PH8-s40000009","PH8-s40000010","PH8-s40000011","PH8-s40000012","PH8-s40000013","PH8-s40000014","PH8-s40000015",
  "PH8-s40000016","PH8-s40000017","PH8-s40000018","PH8-s40000019","PH8-s40000020","PH8-s40000021","PH8-s40000022","PH8-s40000023",
  "PH8-s40000024","PH8-s40000025","PH8-s40000026","PH8-s40000027","PH8-s40000028","PH8-s40000029","PH8-s40000030","PH8-s40000031",
  "PH8-s40000032","PH8-s40000033","PH8-s40000034","PH8-s40000035","PH8-s40000036","PH8-s40000037","PH8-s40000038","PH8-s40000039",
  "PH8-s40000040","PH8-s40000041","PH8-s40000042","PH8-s40000043","PH8-s40000044","PH8-s40000045","PH8-s40000046","PH8-s40000047",
  "PH8-s40000048","PH8-s40000049","PH8-s40000050","PH8-s40000051","PH8-s40000052","PH8-s40000053","PH8-s40000054","PH8-s40000055",
  "PH8-s40000056","PH8-s40000057","PH8-s40000058","PH8-s40000059","PH8-s40000060","PH8-s40000061","PH8-s40000062","PH8-s40000063",
  "PH8-s40000064","PH8-s40000065","PH8-s40000066","PH8-s40000067","PH8-s40000068","PH8-s40000069","PH8-s40000070","PH8-s40000071",
  "PH8-s40000072","PH8-s40000073","PH8-s40000074","PH8-s40000075","PH8-s40000076","PH8-s40000077","PH8-s40000078","PH8-s40000079",
  "PH8-s40000080","PH8-s40000081","PH8-s40000082","PH8-s40000083","PH8-s40000084","PH8-s40000085","PH8-s40000086","PH8-s40000087",
  "PH8-s40000088","PH8-s40000089","PH8-s40000090","PH8-s40000091","PH8-s40000092","PH8-s40000093","PH8-s40000094","PH8-s40000095",
  "PH8-s40000096","PH8-s40000097","PH8-s40000098","PH8-s40000099","PH8-s40000100","PH8-s40000101","PH8-s40000102","PH8-s40000103",
  "PH8-s40000104","PH8-s40000105","PH8-s40000106","PH8-s40000107","PH8-s40000108","PH8-s40000109","PH8-s40000110","PH8-s40000111",
  "PH8-s40000112","PH8-s40000113","PH8-s40000114","PH8-s40000115","PH8-s40000116","PH8-s40000117","PH8-s40000118","PH8-s40000119",
  "PH8-s40000120","PH8-s40000121","PH8-s40000122","PH8-s40000123","PH8-s40000124","PH8-s40000125","PH8-s40000126","PH8-s40000127",
  "PH8-s40000128","PH8-s40000129","PH8-s40000130","PH8-s40000131","PH8-s40000132","PH8-s40000133","PH8-s40000134","PH8-s40000135",
  "PH8-s40000136","PH8-s40000137","PH8-s40000138","PH8-s40000139","PH8-s40000140","PH8-s40000141","PH8-s40000142","PH8-s40000143",
  "PH8-s40000144","PH8-s40000145","PH8-s40000146","PH8-s40000147","PH8-s40000148","PH8-s40000149","PH8-s40000150","PH8-s40000151",
  "PH8-s40000152","PH8-s40000153","PH8-s40000154","PH8-s40000155","PH8-s40000156","PH8-s40000157","PH8-s40000158","PH8-s40000159",
  "PH8-s40000160","PH8-s40000161","PH8-s40000162","PH8-s40000163","PH8-s40000164","PH8-s40000165","PH8-s40000166","PH8-s40000167",
  "PH8-s40000168","PH8-s40000169","PH8-s40000170","PH8-s40000171","PH8-s40000172","PH8-s40000173","PH8-s40000174","PH8-s40000175",
  "PH8-s40000176","PH8-s40000177","PH8-s40000178","PH8-s40000179","PH8-s40000180","PH8-s40000181","PH8-s40000182","PH8-s40000183",
  "PH8-s40000184","PH8-s40000185","PH8-s40000186","PH8-s40000187","PH8-s40000188","PH8-s40000189","PH8-s40000190","PH8-s40000191",
  "PH8-s40000192","PH8-s40000193","PH8-s40000194","PH8-s40000195","PH8-s40000196","PH8-s40000197","PH8-s40000198","PH8-s40000199"]'::jsonb;
 r record; pp_scenarios jsonb; pp_models jsonb; pp_routes jsonb; pp_caps jsonb; pp_prices jsonb;
 -- 953 left this list closing each evaluation function's named-batch predicate; 954 appends the Sol rosters.
 marker text:=quote_literal(pp_opus_p10)||','||quote_literal(pp_opus_p9)||','||quote_literal(pp_opus_p8)||','||quote_literal(pp_pro_kimi_p9p10_off)||','||quote_literal(pp_qwen_flash_p9p10_off)||','||quote_literal(pp_mistral_nemotron_p9p10_off)||')';
 extended text:=quote_literal(pp_opus_p10)||','||quote_literal(pp_opus_p9)||','||quote_literal(pp_opus_p8)||','||quote_literal(pp_pro_kimi_p9p10_off)||','||quote_literal(pp_qwen_flash_p9p10_off)||','||quote_literal(pp_mistral_nemotron_p9p10_off)||','||quote_literal(pp_sol_p10)||','||quote_literal(pp_sol_p9)||','||quote_literal(pp_sol_p8)||')';
 consume_fn regprocedure:='public.collection_consume_evaluation_request_v1(uuid,text,text,text,text,text,text,text,bigint,uuid,text,text,text,text)'::regprocedure;
 v2_fn regprocedure:='public.collection_consume_evaluation_request_v2(uuid,text,text,text,text,text,text,text,bigint,uuid,text,text,text)'::regprocedure;
 multi_turn_953 text;
 multi_turn text;
 f regprocedure; body text; attrs jsonb; expected integer; scope text;
BEGIN
 IF NOT EXISTS (SELECT FROM public.collection_evaluation_rosters WHERE batch_id=pp_opus_p8)
 THEN RAISE EXCEPTION 'migration 954 requires migration 953'; END IF;
 multi_turn_953:=format('CASE WHEN total IN (96,160,200,600) AND b.batch_id NOT IN (%L,%L,%L) THEN 1',pp_opus_p10,pp_opus_p9,pp_opus_p8);
 multi_turn:=format('CASE WHEN total IN (96,160,200,600) AND b.batch_id NOT IN (%L,%L,%L,%L,%L,%L) THEN 1',
                    pp_opus_p10,pp_opus_p9,pp_opus_p8,pp_sol_p10,pp_sol_p9,pp_sol_p8);

 -- The same units as each panel's Opus roster, in the same order.
 FOR r IN SELECT * FROM (VALUES
  (pp_sol_p10,u_sol_p10,pp_opus_p10,'^PC10-s[1-9][0-9]{0,7}$'),
  (pp_sol_p9,u_sol_p9,pp_opus_p9,'^PC9-s[1-9][0-9]{0,7}$'),
  (pp_sol_p8,u_sol_p8,pp_opus_p8,'^PH8-s[1-9][0-9]{0,7}$')
 ) AS v(batch,units,opus_batch,pattern) LOOP
  IF jsonb_array_length(r.units)<>200
     OR (SELECT count(DISTINCT u) FROM jsonb_array_elements_text(r.units) u WHERE u ~ r.pattern)<>200
     OR (SELECT b.scenario_ids FROM public.collection_batches b WHERE b.batch_id=r.opus_batch) IS DISTINCT FROM r.units
  THEN RAISE EXCEPTION 'p-panel Sol units differ from the plan for %',r.batch; END IF;
  SELECT jsonb_agg(r.units->slot ORDER BY slot),jsonb_agg(sol ORDER BY slot)
  INTO pp_scenarios,pp_models FROM generate_series(0,199) slots(slot);
  pp_routes:=jsonb_build_object(sol,'azure');
  pp_caps:=jsonb_build_object(sol,300000);
  pp_prices:=jsonb_build_object(sol,0);

  INSERT INTO public.collection_evaluation_rosters(batch_id,namespace,purpose,route_map,slot_caps,canary_slots,max_unique_requests)
  VALUES(r.batch,'evaluation','evaluation_chat_v1',pp_routes,pp_caps,ARRAY[0,1],64) ON CONFLICT (batch_id) DO NOTHING;
  IF NOT EXISTS (SELECT FROM public.collection_evaluation_rosters e WHERE e.batch_id=r.batch
     AND (e.namespace,e.purpose,e.route_map,e.slot_caps,e.canary_slots,e.max_unique_requests)=
         ('evaluation','evaluation_chat_v1',pp_routes,pp_caps,ARRAY[0,1],64))
  THEN RAISE EXCEPTION 'p-panel evaluation roster conflict for %',r.batch; END IF;

  INSERT INTO public.collection_batches(batch_id,mode,harness_commit,scenario_ids,models,prices,budgets,experiment_terms_hash)
  VALUES(r.batch,'live',poet_commit,pp_scenarios,pp_models,pp_prices,pp_caps,terms) ON CONFLICT (batch_id) DO NOTHING;
  IF NOT EXISTS (SELECT FROM public.collection_batches b WHERE b.batch_id=r.batch
     AND (b.mode,b.harness_commit,b.scenario_ids,b.models,b.prices,b.budgets,b.experiment_terms_hash)=
         ('live',poet_commit,pp_scenarios,pp_models,pp_prices,pp_caps,terms))
  THEN RAISE EXCEPTION 'p-panel batch conflict for %',r.batch; END IF;
 END LOOP;

 FOR f,expected IN SELECT * FROM (VALUES
  ('public.collection_governed_claim_v1(uuid,text,text,text,text,jsonb,jsonb,jsonb,jsonb,text,text,bigint,jsonb)'::regprocedure,1),
  ('public.collection_verified_generator_bill_v1(uuid)'::regprocedure,1),
  ('public.collection_reward_job_guard_v1()'::regprocedure,2),
  ('public.collection_evaluation_release_v1(text)'::regprocedure,2),
  ('public.collection_held_evaluation_draws_v1()'::regprocedure,1)
 ) AS targets(fn,n) LOOP
  SELECT pg_get_functiondef(p.oid),to_jsonb(p)-'prosrc' INTO STRICT body,attrs
  FROM pg_proc p WHERE p.oid=f AND p.proowner='lab_arena_owner'::regrole;
  IF cardinality(string_to_array(body,extended))=expected+1 THEN CONTINUE; END IF;
  IF cardinality(string_to_array(body,marker))<>expected+1
     OR strpos(body,pp_sol_p10)>0 OR strpos(body,pp_sol_p9)>0 OR strpos(body,pp_sol_p8)>0
   THEN RAISE EXCEPTION 'unexpected evaluation predicates in %',f; END IF;
  EXECUTE replace(body,marker,extended);
  IF (SELECT to_jsonb(p)-'prosrc' FROM pg_proc p WHERE p.oid=f) IS DISTINCT FROM attrs
   THEN RAISE EXCEPTION 'evaluation function privileges changed in %',f; END IF;
 END LOOP;

 -- The Sol rosters hold 200 multi-turn slots, like 953's Opus rosters.
 SELECT pg_get_functiondef(p.oid),to_jsonb(p)-'prosrc' INTO STRICT body,attrs
 FROM pg_proc p WHERE p.oid=consume_fn AND p.proowner='lab_arena_owner'::regrole;
 IF strpos(body,multi_turn)=0 THEN
  IF cardinality(string_to_array(body,multi_turn_953))<>2 THEN
   RAISE EXCEPTION 'unexpected evaluation turn limit in %',consume_fn;
  END IF;
  EXECUTE replace(body,multi_turn_953,multi_turn);
  IF (SELECT to_jsonb(p)-'prosrc' FROM pg_proc p WHERE p.oid=consume_fn) IS DISTINCT FROM attrs
   THEN RAISE EXCEPTION 'evaluation function privileges changed in %',consume_fn; END IF;
 END IF;

 SELECT pg_get_expr(conbin,conrelid) INTO STRICT body FROM pg_constraint
 WHERE conrelid='public.collection_jobs'::regclass AND conname='collection_synthetic_key_scope' AND contype='c';
 IF strpos(body,pp_sol_p10)=0 THEN
  IF strpos(body,pp_mistral_nemotron_p9p10_off)=0 OR strpos(body,pp_sol_p9)>0 OR strpos(body,pp_sol_p8)>0
  THEN RAISE EXCEPTION 'unexpected synthetic key scope predecessor'; END IF;
  scope:=body;
  FOR r IN SELECT * FROM (VALUES
   (pp_sol_p10,'^PC10-s[1-9][0-9]{0,7}$'),
   (pp_sol_p9,'^PC9-s[1-9][0-9]{0,7}$'),
   (pp_sol_p8,'^PH8-s[1-9][0-9]{0,7}$')
  ) AS v(batch,pattern) LOOP
   scope:=format($c$(%s)
    OR (batch_id=%L AND mode='live' AND slot BETWEEN 0 AND 199 AND scenario_id ~ %L
        AND model=%L AND budget_microusd=300000
        AND deepline_key_id IS NULL AND reward_rate_bps IS NOT DISTINCT FROM 13000)$c$,
    scope,r.batch,r.pattern,sol);
  END LOOP;
  ALTER TABLE public.collection_jobs DROP CONSTRAINT collection_synthetic_key_scope;
  EXECUTE format('ALTER TABLE public.collection_jobs ADD CONSTRAINT collection_synthetic_key_scope CHECK (%s) NOT VALID',scope);
 END IF;

 -- No change to collection_consume_evaluation_request_v2: its job-row list must name none of these.
 SELECT pg_get_functiondef(v2_fn) INTO STRICT body;
 IF strpos(body,pp_sol_p10)>0 OR strpos(body,pp_sol_p9)>0 OR strpos(body,pp_sol_p8)>0 THEN
  RAISE EXCEPTION 'the job-row path names a named-batch P-panel roster';
 END IF;

 IF to_regclass('arena_ops.approved_scopes') IS NOT NULL THEN
  INSERT INTO arena_ops.approved_scopes(scope_sha256,purpose,slot_count,max_spend_microusd) VALUES
   ('4e2e33fb9d90fde65837424b59994ac1ff116f9065df50bf034625d671f9f4c5',
    'SN71 P-panel GPT-6.2-Sol contact-P10 canary, safety retention in effect, synthetic inputs, evaluation only (2 slots, PC10-s40000000, PC10-s40000001)',2,600000),
   ('80ffb0cbfa65af1839a7fdf8f0568b528182853fcc9e7053b056e6e107e94fe3',
    'SN71 P-panel GPT-6.2-Sol contact-P9 canary, safety retention in effect, synthetic inputs, evaluation only (2 slots, PC9-s40000000, PC9-s40000001)',2,600000),
   ('4435668c42a7cb606da9be4add37a719c010bd5450e3f81546d8657d5a8277cb',
    'SN71 P-panel GPT-6.2-Sol heldout-P8 (action protocol v2) canary, safety retention in effect, synthetic inputs, evaluation only (2 slots, PH8-s40000000, PH8-s40000001)',2,600000)
  ON CONFLICT (scope_sha256) DO NOTHING;

  IF (SELECT count(*) FROM arena_ops.approved_scopes
      WHERE enabled AND (scope_sha256,slot_count,max_spend_microusd) IN (
        ('4e2e33fb9d90fde65837424b59994ac1ff116f9065df50bf034625d671f9f4c5',2,600000::bigint),
        ('80ffb0cbfa65af1839a7fdf8f0568b528182853fcc9e7053b056e6e107e94fe3',2,600000::bigint),
        ('4435668c42a7cb606da9be4add37a719c010bd5450e3f81546d8657d5a8277cb',2,600000::bigint)))
     <> 3 THEN
   RAISE EXCEPTION 'approved 954 evaluation scopes differ';
  END IF;
 END IF;
END $register$;
NOTIFY pgrst,'reload schema';
COMMIT;
ALTER TABLE public.collection_jobs VALIDATE CONSTRAINT collection_synthetic_key_scope;
