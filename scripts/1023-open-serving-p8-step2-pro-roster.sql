-- Register DeepSeek V4 Pro's heldout-P8 roster for step 2 of the open serving screen (Poet-26B card
-- open-serving-confirm-2026-12-17, queue 92): serving_pro_nebius_p8 (DeepSeek V4 Pro, nebius/fp8, provider-default
-- reasoning), the route step 1 read contact-P10 on (1002, 1007, 1016). It runs once on each of Stage 1's 200 frozen
-- heldout-P8 units, in the order Stage 1's rerun and the Opus arm ran them, under action protocol v2 (cases v2
-- f11a1510..., harness 72ed44fa), so V4 Pro pairs unit by unit with Stage 1's stored Sonnet and Mini controls.
-- Evaluation only: no reply enters any training store, and reasoning-on outputs train nothing. Same settings as the
-- step 1 rosters: 64 requests and 8,192 output tokens per reply, 150,000 micro-USD per job, one slot per unit,
-- reward rate 13,000 bps.
--
-- Approves 28 scopes, 200 slots and 30,000,000 micro-USD of slot caps: the two-unit canary (the card's pilot units 1-2),
-- pilot units 3-10 one slot per scope (the card's concurrency-1 pilot), then units 11-200 in scopes of ten slots, as
-- 1016 and 1018 released nebius/fp8 after r2's 429s. The card caps the roster at $15.38 of provider charges (USD 20 of
-- subnet emissions at 1.30x), paid only through funded native SN71 claims. The SUBNET desk releases each scope only
-- after the heldout-P8 grader audit reads Checked, the live incentive and strict zero-retention checks pass, and the
-- staged offer file exists; it enforces the roster cap between receipts and reads the card's stop rule after each
-- scope. Approval spends nothing. Requires 993, 995, 1002, 1006, 1007, 1009, 1016 and 1018; appends to the
-- named-batch tail 1018 left. Retires nothing and disables no approval.
BEGIN;
SET LOCAL search_path=pg_catalog;
SET LOCAL lock_timeout='5s';
SET LOCAL statement_timeout='60s';
SELECT pg_advisory_xact_lock(hashtextextended('lab-arena-claim-control',0));
SELECT pg_advisory_xact_lock(hashtextextended('collection_claim:finney:71',0));

CREATE TEMP TABLE eval_1023_acl ON COMMIT DROP AS
 SELECT nspacl,has_schema_privilege('lab_arena_owner','public','CREATE') AS had_create
 FROM pg_namespace WHERE nspname='public';
GRANT CREATE ON SCHEMA public TO lab_arena_owner;

DO $register$
DECLARE
 fl8 constant text:='pool-fd7c1714db0a7f2fdc81ecbbaa4e0a78320b35205ad58234395d5fcd5543bceb';
 t2 constant text:='pool-7b62bb0bad4f3963ca8c75bda46d27476010582c84374d8b6fdda78edbe669b4';
 pp_serving_kimi_p9 constant text:='pool-e4741475a1c80069be0ae0767dd835b458b4683feab1feadbecef3f1bcf75d90';
 pp_serving_glm_p9 constant text:='pool-498df1f749e0c57dd7205d1ca4e50de43e41d0f90338b794c2a3835d709b3bb7';
 pp_serving_pro_p9 constant text:='pool-6ef1ab8dc639fb9d9049125484f25141598989e4215042b69ce97920b47d15bc';
 pp_serving_minimax_p9 constant text:='pool-5018aba61b46cca181699b536bbb60b81eae91a30916cd078e553ed0df5a2683';
 pp_serving_pro_nebius_p9 constant text:='pool-2c2247942dea6239ed08eeb114374b20a11c8aa5474218c1b3a387819d1ecef9';
 pp_serving_pro_coreweave_p9 constant text:='pool-32fa7e819634db998ccf7087e00ca91650528d1bef1716b2e3db734002172149';
 pp_serving_pro_parasail_p9 constant text:='pool-ea17c6a17947ea7b620998a630a5b766fb4651c94a7592f052362ed23cdf6b51';
 pp_serving_pro_pearl_p9 constant text:='pool-9df5748d8e8f0d3353d190f3ad7d511866d0292e621c16b63ffc0800be154ab8';
 pp_serving_kimi_p10 constant text:='pool-819ba58a5b25924049ada54cc994e18460be685379d93f8d0d41a31c8df4f514';
 pp_serving_pro_nebius_p10 constant text:='pool-a0e389b7a76ca3d2d8b0b35ffa90f42a9ef68d0cfd7c5dfc4c955ccd1d71fea1';
 pp_serving_glm53flash_p9 constant text:='pool-5878b8a90f01476cbfd4a0b44ef4dfcefbb7365728e9cc1e13b700bb71e34214';
 pp_serving_glm53flash_p10 constant text:='pool-88f21a6f2de4084745cd45aee65bb00676e3b2442dac1f9d9fa18ae2373ca9cd';
 pp_serving_kimi_p10_r2 constant text:='pool-710344aa8255c6f10c8c89131fbb56ede0953cc6897469c74824ee434d0b9f7b';
 pp_serving_pro_nebius_p10_r2 constant text:='pool-6fe098647b2c994bf9aa91c44d91568be99d1cec7684b863c94dfe56c5e4b68a';
 pp_serving_glm53flash_p9_r2 constant text:='pool-42ccead1932d17872068aaa5b977ec52722c7280348267726c7709663a00eaff';
 pp_serving_glm53flash_inceptron_p9 constant text:='pool-f88b23c8c239fee0f90f2bc6830454ef832e500264cf9672143a92d8ccd860fe';
 pp_serving_glm53flash_inceptron_p10 constant text:='pool-fca39d3b813ea9f77a973980c597999e9481dad47c75c115198194d34355ffb6';
 pp_serving_pro_nebius_p10_r3 constant text:='pool-640999a045b1e6a7a4391f1fd713f191c11a02ec3d7b398ccab4f0067f2659fb';
 pp_serving_kimi_p10_r3 constant text:='pool-50259ee5e9ae161d7841d8da84777054eaf333a523e58373a567e7d016716bfc';
 pp_serving_pro_nebius_p8 constant text:='pool-370ea8e2e2aeef2c5590ad78aea8506ac359c5e33194b45786402c21b094b544';
 poet_commit constant text:='72ed44fa16d32900b12ee345972a1f7391830255';
 terms constant text:='sha256:1655fcba4ba721aa1559c073e1430853450b1771ebf2dea7c74c5a74c4768df1';
 -- One scenario per unit, in slot order: Stage 1's 200 heldout-P8 units.
 units constant jsonb:='["PH8-s40000000","PH8-s40000001","PH8-s40000002","PH8-s40000003","PH8-s40000004","PH8-s40000005","PH8-s40000006","PH8-s40000007",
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
 ids text[]:=ARRAY[pp_serving_pro_nebius_p8];
 new_list text; old_list text;
 marker text; extended text; turn_marker text; turn_extended text;
 f regprocedure; body text; attrs jsonb; expected integer; scope text;
BEGIN
 IF (SELECT count(*) FROM public.collection_evaluation_rosters WHERE batch_id IN (pp_serving_kimi_p9,pp_serving_glm_p9,pp_serving_pro_p9,pp_serving_minimax_p9,pp_serving_pro_nebius_p9,pp_serving_pro_coreweave_p9,pp_serving_pro_parasail_p9,pp_serving_pro_pearl_p9,pp_serving_kimi_p10,pp_serving_pro_nebius_p10,pp_serving_glm53flash_p9,pp_serving_glm53flash_p10,pp_serving_kimi_p10_r2,pp_serving_pro_nebius_p10_r2,pp_serving_glm53flash_p9_r2,pp_serving_glm53flash_inceptron_p9,pp_serving_glm53flash_inceptron_p10,pp_serving_pro_nebius_p10_r3,pp_serving_kimi_p10_r3))<>19
 THEN RAISE EXCEPTION 'migration 1023 requires migrations 993, 995, 1002, 1006, 1007, 1009, 1016 and 1018'; END IF;
 SELECT string_agg(quote_literal(v),',' ORDER BY i) INTO STRICT old_list FROM unnest(ARRAY[pp_serving_kimi_p9,pp_serving_glm_p9,pp_serving_pro_p9,pp_serving_minimax_p9,pp_serving_pro_nebius_p9,pp_serving_pro_coreweave_p9,pp_serving_pro_parasail_p9,pp_serving_pro_pearl_p9,pp_serving_kimi_p10,pp_serving_pro_nebius_p10,pp_serving_glm53flash_p9,pp_serving_glm53flash_p10,pp_serving_kimi_p10_r2,pp_serving_pro_nebius_p10_r2,pp_serving_glm53flash_p9_r2,pp_serving_glm53flash_inceptron_p9,pp_serving_glm53flash_inceptron_p10,pp_serving_pro_nebius_p10_r3,pp_serving_kimi_p10_r3]) WITH ORDINALITY t(v,i);
 SELECT string_agg(quote_literal(v),',' ORDER BY i) INTO STRICT new_list FROM unnest(ids) WITH ORDINALITY t(v,i);
 -- 1018 left this tail on each evaluation function's named-batch list; this migration appends its roster.
 marker:=quote_literal(t2)||','||old_list||')';
 extended:=quote_literal(t2)||','||old_list||','||new_list||')';
 -- 1018 left this tail on the multi-turn list of collection_consume_evaluation_request_v1.
 turn_marker:=quote_literal(fl8)||','||old_list||') THEN 1 ELSE e.max_unique_requests END';
 turn_extended:=quote_literal(fl8)||','||old_list||','||new_list||') THEN 1 ELSE e.max_unique_requests END';
 -- One model per roster: one slot per unit, in the plan's unit order.
 FOR r IN SELECT * FROM (VALUES
  (pp_serving_pro_nebius_p8,'deepseek/deepseek-v4-pro-0813','nebius/fp8')
 ) AS v(batch,model,route) LOOP
  IF jsonb_array_length(units)<>200
     OR (SELECT count(DISTINCT u) FROM jsonb_array_elements_text(units) u WHERE u ~ '^PH8-s[1-9][0-9]{0,7}$')<>200
  THEN RAISE EXCEPTION 'p-panel units differ from the plan for %',r.batch; END IF;
  SELECT jsonb_agg(units->slot ORDER BY slot),jsonb_agg(r.model ORDER BY slot)
  INTO pp_scenarios,pp_models FROM generate_series(0,199) slots(slot);
  pp_routes:=jsonb_build_object(r.model,r.route);
  pp_caps:=jsonb_build_object(r.model,150000);
  pp_prices:=jsonb_build_object(r.model,0);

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

 -- Named batches: the claim, bill, reward guard, release (with its canary gate) and held-draw lists.
 FOR f,expected IN SELECT * FROM (VALUES
  ('public.collection_governed_claim_v1(uuid,text,text,text,text,jsonb,jsonb,jsonb,jsonb,text,text,bigint,jsonb)'::regprocedure,1),
  ('public.collection_verified_generator_bill_v1(uuid)'::regprocedure,1),
  ('public.collection_reward_job_guard_v1()'::regprocedure,2),
  ('public.collection_evaluation_release_v1(text)'::regprocedure,2),
  ('public.collection_held_evaluation_draws_v1()'::regprocedure,1)
 ) AS targets(fn,n) LOOP
  SELECT pg_get_functiondef(p.oid),to_jsonb(p)-'prosrc' INTO STRICT body,attrs
  FROM pg_proc p WHERE p.oid=f AND p.proowner='lab_arena_owner'::regrole;
  IF cardinality(string_to_array(body,extended))=expected+1 THEN
   IF EXISTS (SELECT FROM unnest(ids) v WHERE strpos(replace(body,extended,''),v)>0)
   THEN RAISE EXCEPTION 'extra step 2 predicate in %',f; END IF;
   CONTINUE;
  END IF;
  IF cardinality(string_to_array(body,marker))<>expected+1
     OR EXISTS (SELECT FROM unnest(ids) v WHERE strpos(body,v)>0)
   THEN RAISE EXCEPTION 'unexpected evaluation predicates in %',f; END IF;
  EXECUTE replace(body,marker,extended);
  IF (SELECT to_jsonb(p)-'prosrc' FROM pg_proc p WHERE p.oid=f) IS DISTINCT FROM attrs
   THEN RAISE EXCEPTION 'evaluation function privileges changed in %',f; END IF;
 END LOOP;

 -- This roster holds 200 multi-turn slots, like 973's rosters.
 f:='public.collection_consume_evaluation_request_v1(uuid,text,text,text,text,text,text,text,bigint,uuid,text,text,text,text)'::regprocedure;
 SELECT pg_get_functiondef(p.oid),to_jsonb(p)-'prosrc' INTO STRICT body,attrs
 FROM pg_proc p WHERE p.oid=f AND p.proowner='lab_arena_owner'::regrole;
 IF cardinality(string_to_array(body,turn_extended))<>2 THEN
  IF cardinality(string_to_array(body,turn_marker))<>2 OR EXISTS (SELECT FROM unnest(ids) v WHERE strpos(body,v)>0)
  THEN RAISE EXCEPTION 'unexpected evaluation turn limit in %',f; END IF;
  EXECUTE replace(body,turn_marker,turn_extended);
  IF (SELECT to_jsonb(p)-'prosrc' FROM pg_proc p WHERE p.oid=f) IS DISTINCT FROM attrs
   THEN RAISE EXCEPTION 'evaluation function privileges changed in %',f; END IF;
 END IF;

 SELECT pg_get_expr(conbin,conrelid) INTO STRICT body FROM pg_constraint
 WHERE conrelid='public.collection_jobs'::regclass AND conname='collection_synthetic_key_scope' AND contype='c';
 IF (SELECT count(*) FROM unnest(ids) v WHERE strpos(body,v)>0) NOT IN (0,1) OR strpos(body,pp_serving_kimi_p10_r3)=0
 THEN RAISE EXCEPTION 'unexpected synthetic key scope predecessor'; END IF;
 IF strpos(body,ids[1])=0 THEN
  scope:=body;
  FOR r IN SELECT * FROM (VALUES
   (pp_serving_pro_nebius_p8,'deepseek/deepseek-v4-pro-0813')
  ) AS v(batch,model) LOOP
   scope:=format($c$(%s)
    OR (batch_id=%L AND mode='live' AND slot BETWEEN 0 AND 199 AND scenario_id ~ '^PH8-s[1-9][0-9]{0,7}$'
        AND model=%L AND budget_microusd=150000
        AND deepline_key_id IS NULL AND reward_rate_bps IS NOT DISTINCT FROM 13000)$c$,
    scope,r.batch,r.model);
  END LOOP;
  ALTER TABLE public.collection_jobs DROP CONSTRAINT collection_synthetic_key_scope;
  EXECUTE format('ALTER TABLE public.collection_jobs ADD CONSTRAINT collection_synthetic_key_scope CHECK (%s) NOT VALID',scope);
 END IF;

 -- No change to collection_consume_evaluation_request_v2: its job-row list must name none of these.
 SELECT pg_get_functiondef(p.oid) INTO STRICT body FROM pg_proc p
  WHERE p.oid='public.collection_consume_evaluation_request_v2(uuid,text,text,text,text,text,text,text,bigint,uuid,text,text,text)'::regprocedure;
 IF EXISTS (SELECT FROM unnest(ids) v WHERE strpos(body,v)>0)
 THEN RAISE EXCEPTION 'the job-row path names a named-batch P-panel roster'; END IF;

 INSERT INTO arena_ops.approved_scopes(scope_sha256,purpose,slot_count,max_spend_microusd) VALUES
  ('ee1efc12f8b7567620ca1c7e560e182bec45933a503157981e186d63d96bbca1',
   'SN71 P-panel open-serving step 2 DeepSeek-V4-Pro nebius/fp8 provider-default heldout-P8 (action protocol v2) canary units 1-2 (2 slots, PH8-s40000000..PH8-s40000001)',2,300000),
  ('bd25719dfd1944c713f1a98cd319afd1ac161b88619ab043c346dd0876dcf3eb',
   'SN71 P-panel open-serving step 2 DeepSeek-V4-Pro nebius/fp8 provider-default heldout-P8 (action protocol v2) pilot unit 3 (1 slots, PH8-s40000002..PH8-s40000002)',1,150000),
  ('a959f4019c39e38cf46c613e8e940352dcab1809a0bcf83484b26d243af5caa1',
   'SN71 P-panel open-serving step 2 DeepSeek-V4-Pro nebius/fp8 provider-default heldout-P8 (action protocol v2) pilot unit 4 (1 slots, PH8-s40000003..PH8-s40000003)',1,150000),
  ('02373e440beef000a78ea41e626820458e405cd973935b2a731c139b43c4a30a',
   'SN71 P-panel open-serving step 2 DeepSeek-V4-Pro nebius/fp8 provider-default heldout-P8 (action protocol v2) pilot unit 5 (1 slots, PH8-s40000004..PH8-s40000004)',1,150000),
  ('82bc06a7973f73cf909deb8605ebd590ebed8539a13790a29159f0731d475cc2',
   'SN71 P-panel open-serving step 2 DeepSeek-V4-Pro nebius/fp8 provider-default heldout-P8 (action protocol v2) pilot unit 6 (1 slots, PH8-s40000005..PH8-s40000005)',1,150000),
  ('568c85096c718792307b7b0073e8f1fbdc5bc6b6bb29e5638308482c69205df4',
   'SN71 P-panel open-serving step 2 DeepSeek-V4-Pro nebius/fp8 provider-default heldout-P8 (action protocol v2) pilot unit 7 (1 slots, PH8-s40000006..PH8-s40000006)',1,150000),
  ('01cd3ef4643b833c276c7326d9f4d74b4ec051965b1a33db7f4cac9034a37d7f',
   'SN71 P-panel open-serving step 2 DeepSeek-V4-Pro nebius/fp8 provider-default heldout-P8 (action protocol v2) pilot unit 8 (1 slots, PH8-s40000007..PH8-s40000007)',1,150000),
  ('770475b7515a57a3252ade61f651b09eec70be09ae4a0fe894aa053662dbc9c1',
   'SN71 P-panel open-serving step 2 DeepSeek-V4-Pro nebius/fp8 provider-default heldout-P8 (action protocol v2) pilot unit 9 (1 slots, PH8-s40000008..PH8-s40000008)',1,150000),
  ('59e860dc983850931228456fed6f26764417b4b8ef399ca17587d1fd8a9faf74',
   'SN71 P-panel open-serving step 2 DeepSeek-V4-Pro nebius/fp8 provider-default heldout-P8 (action protocol v2) pilot unit 10 (1 slots, PH8-s40000009..PH8-s40000009)',1,150000),
  ('e1230e78eaeb439dbce6f667959c67d34a93faafc9878b440ccb5a83b48690f9',
   'SN71 P-panel open-serving step 2 DeepSeek-V4-Pro nebius/fp8 provider-default heldout-P8 (action protocol v2) units 11-20 (10 slots, PH8-s40000010..PH8-s40000019)',10,1500000),
  ('ee7937c5ea82f05d083359cd538b395b83c82f8a7a0b0bf5f09f5f332a88b72f',
   'SN71 P-panel open-serving step 2 DeepSeek-V4-Pro nebius/fp8 provider-default heldout-P8 (action protocol v2) units 21-30 (10 slots, PH8-s40000020..PH8-s40000029)',10,1500000),
  ('077f585f5dd8bb90ec7a4e3327f56f906d9da17f84ebdaf61b9b9f26697da07b',
   'SN71 P-panel open-serving step 2 DeepSeek-V4-Pro nebius/fp8 provider-default heldout-P8 (action protocol v2) units 31-40 (10 slots, PH8-s40000030..PH8-s40000039)',10,1500000),
  ('e70ee8f90be10b67248ebf81cfa9c181545b478dc66f248149b996b9f93a6a52',
   'SN71 P-panel open-serving step 2 DeepSeek-V4-Pro nebius/fp8 provider-default heldout-P8 (action protocol v2) units 41-50 (10 slots, PH8-s40000040..PH8-s40000049)',10,1500000),
  ('d516dd9e4b0c9c4e767c383b8858169fe1e2a14d998d06c26f56fa8c0bda8ebb',
   'SN71 P-panel open-serving step 2 DeepSeek-V4-Pro nebius/fp8 provider-default heldout-P8 (action protocol v2) units 51-60 (10 slots, PH8-s40000050..PH8-s40000059)',10,1500000),
  ('591f3066efbbe21853a3e29572245d61dfd1ab2e4f7a724d9647faedc07696d1',
   'SN71 P-panel open-serving step 2 DeepSeek-V4-Pro nebius/fp8 provider-default heldout-P8 (action protocol v2) units 61-70 (10 slots, PH8-s40000060..PH8-s40000069)',10,1500000),
  ('426aaa359b97e125c43fc0da50cb53bd51b09e2e010a2264be94d0a634ec668a',
   'SN71 P-panel open-serving step 2 DeepSeek-V4-Pro nebius/fp8 provider-default heldout-P8 (action protocol v2) units 71-80 (10 slots, PH8-s40000070..PH8-s40000079)',10,1500000),
  ('425196b885f9546c2fba909fbb786eb3ada05d1ca48f05311422b65d06c5c58a',
   'SN71 P-panel open-serving step 2 DeepSeek-V4-Pro nebius/fp8 provider-default heldout-P8 (action protocol v2) units 81-90 (10 slots, PH8-s40000080..PH8-s40000089)',10,1500000),
  ('c4ce7387e92cbdd4af054c30d655f1f4390ec717537a1a19c9d47b2c61fa550f',
   'SN71 P-panel open-serving step 2 DeepSeek-V4-Pro nebius/fp8 provider-default heldout-P8 (action protocol v2) units 91-100 (10 slots, PH8-s40000090..PH8-s40000099)',10,1500000),
  ('84c1dedd85ee04d00fca3199dce46678c4bf8a6686a4e7c75ca9d9c97ef78a26',
   'SN71 P-panel open-serving step 2 DeepSeek-V4-Pro nebius/fp8 provider-default heldout-P8 (action protocol v2) units 101-110 (10 slots, PH8-s40000100..PH8-s40000109)',10,1500000),
  ('7cb264d8ebbeb76f6d230ce6d4dd7bd509015657d79f380dca02930247805b7e',
   'SN71 P-panel open-serving step 2 DeepSeek-V4-Pro nebius/fp8 provider-default heldout-P8 (action protocol v2) units 111-120 (10 slots, PH8-s40000110..PH8-s40000119)',10,1500000),
  ('2cb63e2be256905e8b257c665c44255ce8c9e615ea5d41abd408e76b70516131',
   'SN71 P-panel open-serving step 2 DeepSeek-V4-Pro nebius/fp8 provider-default heldout-P8 (action protocol v2) units 121-130 (10 slots, PH8-s40000120..PH8-s40000129)',10,1500000),
  ('ed64c196359d0f967e7813ea294b04038c69564b46c8ec7e1db932824d7d364f',
   'SN71 P-panel open-serving step 2 DeepSeek-V4-Pro nebius/fp8 provider-default heldout-P8 (action protocol v2) units 131-140 (10 slots, PH8-s40000130..PH8-s40000139)',10,1500000),
  ('aace212b654bdf9a0011b2883611cedbee90773712ce0ccf7b6f46bf6f67938d',
   'SN71 P-panel open-serving step 2 DeepSeek-V4-Pro nebius/fp8 provider-default heldout-P8 (action protocol v2) units 141-150 (10 slots, PH8-s40000140..PH8-s40000149)',10,1500000),
  ('6a859c241502ac3c781b793b7af0fb6c56785d56ad54626f93a706b9302cde46',
   'SN71 P-panel open-serving step 2 DeepSeek-V4-Pro nebius/fp8 provider-default heldout-P8 (action protocol v2) units 151-160 (10 slots, PH8-s40000150..PH8-s40000159)',10,1500000),
  ('5ad790f47c3c49e8b5921e1654fdbefd06ce7d728bd11757b7955d5c8f6a949a',
   'SN71 P-panel open-serving step 2 DeepSeek-V4-Pro nebius/fp8 provider-default heldout-P8 (action protocol v2) units 161-170 (10 slots, PH8-s40000160..PH8-s40000169)',10,1500000),
  ('f3ae02d48ad4934bff1a11feb7254db88fb0e4746d03cd678a4e6c11e0c8a42a',
   'SN71 P-panel open-serving step 2 DeepSeek-V4-Pro nebius/fp8 provider-default heldout-P8 (action protocol v2) units 171-180 (10 slots, PH8-s40000170..PH8-s40000179)',10,1500000),
  ('3443de92b1ff28ca123212f398b925ee8b3a1a5ee60b34a701626f8010ed9157',
   'SN71 P-panel open-serving step 2 DeepSeek-V4-Pro nebius/fp8 provider-default heldout-P8 (action protocol v2) units 181-190 (10 slots, PH8-s40000180..PH8-s40000189)',10,1500000),
  ('d5ecb218e54081f30d0eab1c4dfd5366d14fca61ef3a72695702ab2f60b436a0',
   'SN71 P-panel open-serving step 2 DeepSeek-V4-Pro nebius/fp8 provider-default heldout-P8 (action protocol v2) units 191-200 (10 slots, PH8-s40000190..PH8-s40000199)',10,1500000)
 ON CONFLICT (scope_sha256) DO NOTHING;
 IF (SELECT count(*) FROM arena_ops.approved_scopes
     WHERE enabled AND (scope_sha256,purpose,slot_count,max_spend_microusd) IN (
       ('ee1efc12f8b7567620ca1c7e560e182bec45933a503157981e186d63d96bbca1','SN71 P-panel open-serving step 2 DeepSeek-V4-Pro nebius/fp8 provider-default heldout-P8 (action protocol v2) canary units 1-2 (2 slots, PH8-s40000000..PH8-s40000001)',2,300000::bigint),
       ('bd25719dfd1944c713f1a98cd319afd1ac161b88619ab043c346dd0876dcf3eb','SN71 P-panel open-serving step 2 DeepSeek-V4-Pro nebius/fp8 provider-default heldout-P8 (action protocol v2) pilot unit 3 (1 slots, PH8-s40000002..PH8-s40000002)',1,150000::bigint),
       ('a959f4019c39e38cf46c613e8e940352dcab1809a0bcf83484b26d243af5caa1','SN71 P-panel open-serving step 2 DeepSeek-V4-Pro nebius/fp8 provider-default heldout-P8 (action protocol v2) pilot unit 4 (1 slots, PH8-s40000003..PH8-s40000003)',1,150000::bigint),
       ('02373e440beef000a78ea41e626820458e405cd973935b2a731c139b43c4a30a','SN71 P-panel open-serving step 2 DeepSeek-V4-Pro nebius/fp8 provider-default heldout-P8 (action protocol v2) pilot unit 5 (1 slots, PH8-s40000004..PH8-s40000004)',1,150000::bigint),
       ('82bc06a7973f73cf909deb8605ebd590ebed8539a13790a29159f0731d475cc2','SN71 P-panel open-serving step 2 DeepSeek-V4-Pro nebius/fp8 provider-default heldout-P8 (action protocol v2) pilot unit 6 (1 slots, PH8-s40000005..PH8-s40000005)',1,150000::bigint),
       ('568c85096c718792307b7b0073e8f1fbdc5bc6b6bb29e5638308482c69205df4','SN71 P-panel open-serving step 2 DeepSeek-V4-Pro nebius/fp8 provider-default heldout-P8 (action protocol v2) pilot unit 7 (1 slots, PH8-s40000006..PH8-s40000006)',1,150000::bigint),
       ('01cd3ef4643b833c276c7326d9f4d74b4ec051965b1a33db7f4cac9034a37d7f','SN71 P-panel open-serving step 2 DeepSeek-V4-Pro nebius/fp8 provider-default heldout-P8 (action protocol v2) pilot unit 8 (1 slots, PH8-s40000007..PH8-s40000007)',1,150000::bigint),
       ('770475b7515a57a3252ade61f651b09eec70be09ae4a0fe894aa053662dbc9c1','SN71 P-panel open-serving step 2 DeepSeek-V4-Pro nebius/fp8 provider-default heldout-P8 (action protocol v2) pilot unit 9 (1 slots, PH8-s40000008..PH8-s40000008)',1,150000::bigint),
       ('59e860dc983850931228456fed6f26764417b4b8ef399ca17587d1fd8a9faf74','SN71 P-panel open-serving step 2 DeepSeek-V4-Pro nebius/fp8 provider-default heldout-P8 (action protocol v2) pilot unit 10 (1 slots, PH8-s40000009..PH8-s40000009)',1,150000::bigint),
       ('e1230e78eaeb439dbce6f667959c67d34a93faafc9878b440ccb5a83b48690f9','SN71 P-panel open-serving step 2 DeepSeek-V4-Pro nebius/fp8 provider-default heldout-P8 (action protocol v2) units 11-20 (10 slots, PH8-s40000010..PH8-s40000019)',10,1500000::bigint),
       ('ee7937c5ea82f05d083359cd538b395b83c82f8a7a0b0bf5f09f5f332a88b72f','SN71 P-panel open-serving step 2 DeepSeek-V4-Pro nebius/fp8 provider-default heldout-P8 (action protocol v2) units 21-30 (10 slots, PH8-s40000020..PH8-s40000029)',10,1500000::bigint),
       ('077f585f5dd8bb90ec7a4e3327f56f906d9da17f84ebdaf61b9b9f26697da07b','SN71 P-panel open-serving step 2 DeepSeek-V4-Pro nebius/fp8 provider-default heldout-P8 (action protocol v2) units 31-40 (10 slots, PH8-s40000030..PH8-s40000039)',10,1500000::bigint),
       ('e70ee8f90be10b67248ebf81cfa9c181545b478dc66f248149b996b9f93a6a52','SN71 P-panel open-serving step 2 DeepSeek-V4-Pro nebius/fp8 provider-default heldout-P8 (action protocol v2) units 41-50 (10 slots, PH8-s40000040..PH8-s40000049)',10,1500000::bigint),
       ('d516dd9e4b0c9c4e767c383b8858169fe1e2a14d998d06c26f56fa8c0bda8ebb','SN71 P-panel open-serving step 2 DeepSeek-V4-Pro nebius/fp8 provider-default heldout-P8 (action protocol v2) units 51-60 (10 slots, PH8-s40000050..PH8-s40000059)',10,1500000::bigint),
       ('591f3066efbbe21853a3e29572245d61dfd1ab2e4f7a724d9647faedc07696d1','SN71 P-panel open-serving step 2 DeepSeek-V4-Pro nebius/fp8 provider-default heldout-P8 (action protocol v2) units 61-70 (10 slots, PH8-s40000060..PH8-s40000069)',10,1500000::bigint),
       ('426aaa359b97e125c43fc0da50cb53bd51b09e2e010a2264be94d0a634ec668a','SN71 P-panel open-serving step 2 DeepSeek-V4-Pro nebius/fp8 provider-default heldout-P8 (action protocol v2) units 71-80 (10 slots, PH8-s40000070..PH8-s40000079)',10,1500000::bigint),
       ('425196b885f9546c2fba909fbb786eb3ada05d1ca48f05311422b65d06c5c58a','SN71 P-panel open-serving step 2 DeepSeek-V4-Pro nebius/fp8 provider-default heldout-P8 (action protocol v2) units 81-90 (10 slots, PH8-s40000080..PH8-s40000089)',10,1500000::bigint),
       ('c4ce7387e92cbdd4af054c30d655f1f4390ec717537a1a19c9d47b2c61fa550f','SN71 P-panel open-serving step 2 DeepSeek-V4-Pro nebius/fp8 provider-default heldout-P8 (action protocol v2) units 91-100 (10 slots, PH8-s40000090..PH8-s40000099)',10,1500000::bigint),
       ('84c1dedd85ee04d00fca3199dce46678c4bf8a6686a4e7c75ca9d9c97ef78a26','SN71 P-panel open-serving step 2 DeepSeek-V4-Pro nebius/fp8 provider-default heldout-P8 (action protocol v2) units 101-110 (10 slots, PH8-s40000100..PH8-s40000109)',10,1500000::bigint),
       ('7cb264d8ebbeb76f6d230ce6d4dd7bd509015657d79f380dca02930247805b7e','SN71 P-panel open-serving step 2 DeepSeek-V4-Pro nebius/fp8 provider-default heldout-P8 (action protocol v2) units 111-120 (10 slots, PH8-s40000110..PH8-s40000119)',10,1500000::bigint),
       ('2cb63e2be256905e8b257c665c44255ce8c9e615ea5d41abd408e76b70516131','SN71 P-panel open-serving step 2 DeepSeek-V4-Pro nebius/fp8 provider-default heldout-P8 (action protocol v2) units 121-130 (10 slots, PH8-s40000120..PH8-s40000129)',10,1500000::bigint),
       ('ed64c196359d0f967e7813ea294b04038c69564b46c8ec7e1db932824d7d364f','SN71 P-panel open-serving step 2 DeepSeek-V4-Pro nebius/fp8 provider-default heldout-P8 (action protocol v2) units 131-140 (10 slots, PH8-s40000130..PH8-s40000139)',10,1500000::bigint),
       ('aace212b654bdf9a0011b2883611cedbee90773712ce0ccf7b6f46bf6f67938d','SN71 P-panel open-serving step 2 DeepSeek-V4-Pro nebius/fp8 provider-default heldout-P8 (action protocol v2) units 141-150 (10 slots, PH8-s40000140..PH8-s40000149)',10,1500000::bigint),
       ('6a859c241502ac3c781b793b7af0fb6c56785d56ad54626f93a706b9302cde46','SN71 P-panel open-serving step 2 DeepSeek-V4-Pro nebius/fp8 provider-default heldout-P8 (action protocol v2) units 151-160 (10 slots, PH8-s40000150..PH8-s40000159)',10,1500000::bigint),
       ('5ad790f47c3c49e8b5921e1654fdbefd06ce7d728bd11757b7955d5c8f6a949a','SN71 P-panel open-serving step 2 DeepSeek-V4-Pro nebius/fp8 provider-default heldout-P8 (action protocol v2) units 161-170 (10 slots, PH8-s40000160..PH8-s40000169)',10,1500000::bigint),
       ('f3ae02d48ad4934bff1a11feb7254db88fb0e4746d03cd678a4e6c11e0c8a42a','SN71 P-panel open-serving step 2 DeepSeek-V4-Pro nebius/fp8 provider-default heldout-P8 (action protocol v2) units 171-180 (10 slots, PH8-s40000170..PH8-s40000179)',10,1500000::bigint),
       ('3443de92b1ff28ca123212f398b925ee8b3a1a5ee60b34a701626f8010ed9157','SN71 P-panel open-serving step 2 DeepSeek-V4-Pro nebius/fp8 provider-default heldout-P8 (action protocol v2) units 181-190 (10 slots, PH8-s40000180..PH8-s40000189)',10,1500000::bigint),
       ('d5ecb218e54081f30d0eab1c4dfd5366d14fca61ef3a72695702ab2f60b436a0','SN71 P-panel open-serving step 2 DeepSeek-V4-Pro nebius/fp8 provider-default heldout-P8 (action protocol v2) units 191-200 (10 slots, PH8-s40000190..PH8-s40000199)',10,1500000::bigint)))
    <> 28 THEN
  RAISE EXCEPTION 'approved 1023 evaluation scopes differ';
 END IF;
END $register$;

DO $restore_acl$
DECLARE state record;
BEGIN
 SELECT * INTO STRICT state FROM eval_1023_acl;
 IF NOT state.had_create THEN REVOKE CREATE ON SCHEMA public FROM lab_arena_owner; END IF;
 IF (SELECT nspacl FROM pg_namespace WHERE nspname='public') IS DISTINCT FROM state.nspacl THEN
   RAISE EXCEPTION 'public schema privileges changed';
 END IF;
END $restore_acl$;
NOTIFY pgrst,'reload schema';
COMMIT;
ALTER TABLE public.collection_jobs VALIDATE CONSTRAINT collection_synthetic_key_scope;
