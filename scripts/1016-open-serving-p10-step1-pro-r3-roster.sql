-- Register V4 Pro's third contact-P10 roster for open-serving step 1 (Poet-26B card open-serving-next-panels-2026-12-17):
-- serving_pro_nebius_p10_r3 (DeepSeek V4 Pro, nebius/fp8), identical to 1007's serving_pro_nebius_p10_r2 but for the
-- stage name. nebius/fp8 returned HTTP 429 to 16 of r2's jobs (slots 84, 100-105, 110-112, 114 and 116-120, December 18,
-- each interrupted mid-call after structured replies) and to the release gate's recovery probe, so r2's release reads
-- probe_failed_review and no later slot of it can lease. r2 retires (collection_p_panel_spec.RETIRED_STAGES; its jobs,
-- bills and reports stay) and its ten approvals are disabled, never deleted.
--
-- Approves 14 scopes on r3, 97 slots: the two-unit canary, which re-checks the route for 429s before anything else
-- (its units repeat r2's accepted canary units; they are reported beside and not paired); r2's 16 interrupted units,
-- the card's one retry on the same route; and the 79 units r2 never ran (slots 121-199), in scopes of at most ten slots
-- so nebius/fp8 sees few concurrent jobs. Evaluation only: no reply enters any training store, and reasoning-on outputs
-- train nothing. Same settings as 993, 995, 1002 and 1007: Poet commit 72ed44fa, the 200 contact-P10 units in bank
-- order, action protocol v1, 64 requests and 8,192 output tokens per reply, 150,000 micro-USD per job, one slot per unit.
--
-- The card caps step 1 at $12.00 of provider charges ($15.60 of subnet emissions), V4 Pro at $5.00 in settled charges.
-- The SUBNET desk releases each scope only after the live incentive and strict zero-retention checks and enforces the
-- roster caps between receipts; if the canary returns 429 again, V4 Pro stops as a delivery failure. Approval spends
-- nothing. Requires 993, 995, 1002, 1006, 1007 and 1009; appends to the named-batch tail 1009 left.
BEGIN;
SET LOCAL search_path=pg_catalog;
SET LOCAL lock_timeout='5s';
SET LOCAL statement_timeout='60s';
SELECT pg_advisory_xact_lock(hashtextextended('lab-arena-claim-control',0));
SELECT pg_advisory_xact_lock(hashtextextended('collection_claim:finney:71',0));

CREATE TEMP TABLE eval_1016_acl ON COMMIT DROP AS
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
 poet_commit constant text:='72ed44fa16d32900b12ee345972a1f7391830255';
 terms constant text:='sha256:1655fcba4ba721aa1559c073e1430853450b1771ebf2dea7c74c5a74c4768df1';
 -- One scenario per unit, in slot order; both step 1 stages run the same 200 contact-P10 units.
 units constant jsonb:='["PC10-s40000000","PC10-s40000001","PC10-s40000002","PC10-s40000003","PC10-s40000004","PC10-s40000005","PC10-s40000006","PC10-s40000007",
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
 r record; pp_scenarios jsonb; pp_models jsonb; pp_routes jsonb; pp_caps jsonb; pp_prices jsonb;
 ids text[]:=ARRAY[pp_serving_pro_nebius_p10_r3];
 new_list text; old_list text;
 marker text; extended text; turn_marker text; turn_extended text;
 f regprocedure; body text; attrs jsonb; expected integer; scope text;
BEGIN
 IF (SELECT count(*) FROM public.collection_evaluation_rosters WHERE batch_id IN (pp_serving_kimi_p9,pp_serving_glm_p9,pp_serving_pro_p9,pp_serving_minimax_p9,pp_serving_pro_nebius_p9,pp_serving_pro_coreweave_p9,pp_serving_pro_parasail_p9,pp_serving_pro_pearl_p9,pp_serving_kimi_p10,pp_serving_pro_nebius_p10,pp_serving_glm53flash_p9,pp_serving_glm53flash_p10,pp_serving_kimi_p10_r2,pp_serving_pro_nebius_p10_r2,pp_serving_glm53flash_p9_r2,pp_serving_glm53flash_inceptron_p9,pp_serving_glm53flash_inceptron_p10))<>17
 THEN RAISE EXCEPTION 'migration 1016 requires migrations 993, 995, 1002, 1006, 1007 and 1009'; END IF;
 SELECT string_agg(quote_literal(v),',' ORDER BY i) INTO STRICT old_list FROM unnest(ARRAY[pp_serving_kimi_p9,pp_serving_glm_p9,pp_serving_pro_p9,pp_serving_minimax_p9,pp_serving_pro_nebius_p9,pp_serving_pro_coreweave_p9,pp_serving_pro_parasail_p9,pp_serving_pro_pearl_p9,pp_serving_kimi_p10,pp_serving_pro_nebius_p10,pp_serving_glm53flash_p9,pp_serving_glm53flash_p10,pp_serving_kimi_p10_r2,pp_serving_pro_nebius_p10_r2,pp_serving_glm53flash_p9_r2,pp_serving_glm53flash_inceptron_p9,pp_serving_glm53flash_inceptron_p10]) WITH ORDINALITY t(v,i);
 SELECT string_agg(quote_literal(v),',' ORDER BY i) INTO STRICT new_list FROM unnest(ids) WITH ORDINALITY t(v,i);
 -- 1009 left this tail on each evaluation function's named-batch list; this migration appends its rosters.
 marker:=quote_literal(t2)||','||old_list||')';
 extended:=quote_literal(t2)||','||old_list||','||new_list||')';
 -- 1009 left this tail on the multi-turn list of collection_consume_evaluation_request_v1.
 turn_marker:=quote_literal(fl8)||','||old_list||') THEN 1 ELSE e.max_unique_requests END';
 turn_extended:=quote_literal(fl8)||','||old_list||','||new_list||') THEN 1 ELSE e.max_unique_requests END';

 -- One model per roster: one slot per unit, in the plan's unit order.
 FOR r IN SELECT * FROM (VALUES
  (pp_serving_pro_nebius_p10_r3,'deepseek/deepseek-v4-pro-0813','nebius/fp8')
 ) AS v(batch,model,route) LOOP
  IF jsonb_array_length(units)<>200
     OR (SELECT count(DISTINCT u) FROM jsonb_array_elements_text(units) u WHERE u ~ '^PC10-s[1-9][0-9]{0,7}$')<>200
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
   THEN RAISE EXCEPTION 'extra step 1 predicate in %',f; END IF;
   CONTINUE;
  END IF;
  IF cardinality(string_to_array(body,marker))<>expected+1
     OR EXISTS (SELECT FROM unnest(ids) v WHERE strpos(body,v)>0)
   THEN RAISE EXCEPTION 'unexpected evaluation predicates in %',f; END IF;
  EXECUTE replace(body,marker,extended);
  IF (SELECT to_jsonb(p)-'prosrc' FROM pg_proc p WHERE p.oid=f) IS DISTINCT FROM attrs
   THEN RAISE EXCEPTION 'evaluation function privileges changed in %',f; END IF;
 END LOOP;

 -- These rosters hold 200 multi-turn slots, like 973's rosters.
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
 IF (SELECT count(*) FROM unnest(ids) v WHERE strpos(body,v)>0) NOT IN (0,1) OR strpos(body,pp_serving_glm53flash_inceptron_p10)=0
 THEN RAISE EXCEPTION 'unexpected synthetic key scope predecessor'; END IF;
 IF strpos(body,ids[1])=0 THEN
  scope:=body;
  FOR r IN SELECT * FROM (VALUES
   (pp_serving_pro_nebius_p10_r3,'deepseek/deepseek-v4-pro-0813')
  ) AS v(batch,model) LOOP
   scope:=format($c$(%s)
    OR (batch_id=%L AND mode='live' AND slot BETWEEN 0 AND 199 AND scenario_id ~ '^PC10-s[1-9][0-9]{0,7}$'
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

 -- Supersede 1007's V4 Pro r2 roster: disable (never delete) all ten of its approvals.
 UPDATE arena_ops.approved_scopes SET enabled=false
  WHERE enabled AND (scope_sha256,slot_count,max_spend_microusd) IN (
    ('0cdbbd3be6560c2584ce67b4c5a695342d688e9bfe437aaa106eba92668a8b97',2,300000::bigint),
    ('4c73b9a1726471ae52d7156199df4304c424b9eceef355ba4db32ba9c3a8fff9',8,1200000::bigint),
    ('79a74077454f9c446b5a25f23c46d08ad8f80e786855cbb349ab8c958b4d20ff',25,3750000::bigint),
    ('04dbd67074ac23a25146ad8fed6adad54048d2085c1e2bf538f981db7c189781',25,3750000::bigint),
    ('5f468b30f18bd95a8faca389014182056f90735e635b53c58340f5da7593a4e1',25,3750000::bigint),
    ('85ed2bb2e2753864cfb15b3a1f0aedf5eb8babdbe9f7bd5ffdaf6238cbb247e4',25,3750000::bigint),
    ('cc03aeb81665e8ef59339636f5d3313059d6008488d84b2297ed860d06a43aad',25,3750000::bigint),
    ('011ad18a3edddd1b2b05b7d90c481698310d88218ff1ed1eeeea83c8f263d380',25,3750000::bigint),
    ('5e4fcf5aa32d551bf747ab1a59136f5f196cac5a589e57948c946479f43e9836',25,3750000::bigint),
    ('270d5bada66e65950c91c1b3a7f7c382b3e5e91c74818ce97d0a4a93d48f45ae',15,2250000::bigint))
    AND purpose LIKE 'SN71 P-panel open-serving step 1 DeepSeek-V4-Pro nebius/fp8 r2 %';
 IF (SELECT count(*) FROM arena_ops.approved_scopes WHERE NOT enabled
     AND purpose LIKE 'SN71 P-panel open-serving step 1 DeepSeek-V4-Pro nebius/fp8 r2 %')<>10
    OR EXISTS (SELECT FROM arena_ops.approved_scopes WHERE enabled
     AND purpose LIKE 'SN71 P-panel open-serving step 1 DeepSeek-V4-Pro nebius/fp8 r2 %')
 THEN RAISE EXCEPTION '1007 V4 Pro r2 approvals differ'; END IF;

 INSERT INTO arena_ops.approved_scopes(scope_sha256,purpose,slot_count,max_spend_microusd) VALUES
  ('670eb807a03b50c7383f0b18499a28704978c7247cff1a2bb304f5b95ce3e186',
   'SN71 P-panel open-serving step 1 DeepSeek-V4-Pro nebius/fp8 r3 provider-default contact-P10 canary units 1-2 (2 slots, PC10-s40000000..PC10-s40000001)',2,300000),
  ('e4df8f4202b8912d1440436b59e0a836620b5a6d8192d713ddb36024e3fec38f',
   'SN71 P-panel open-serving step 1 DeepSeek-V4-Pro nebius/fp8 r3 provider-default contact-P10 retry unit 85 (1 slots, PC10-s40000084..PC10-s40000084)',1,150000),
  ('5faa4b28d162b80f38ccfb044c963b14f6ea65ef27527f054911f97d71156519',
   'SN71 P-panel open-serving step 1 DeepSeek-V4-Pro nebius/fp8 r3 provider-default contact-P10 retry units 101-106 (6 slots, PC10-s40000100..PC10-s40000105)',6,900000),
  ('e105ee826f1b95edf1a89dc6feb1bffe0240eab9a8432e489d22e3094c2e2e6a',
   'SN71 P-panel open-serving step 1 DeepSeek-V4-Pro nebius/fp8 r3 provider-default contact-P10 retry units 111-113 (3 slots, PC10-s40000110..PC10-s40000112)',3,450000),
  ('700c7549c8655449d0fc3d21b9277fbfe330f95e81bb60f16d36b9369f2f2adb',
   'SN71 P-panel open-serving step 1 DeepSeek-V4-Pro nebius/fp8 r3 provider-default contact-P10 retry unit 115 (1 slots, PC10-s40000114..PC10-s40000114)',1,150000),
  ('c9b80d04c93d5ff19dca96907de66188014fff9eb31da3d6259de4a7370ec12f',
   'SN71 P-panel open-serving step 1 DeepSeek-V4-Pro nebius/fp8 r3 provider-default contact-P10 retry units 117-121 (5 slots, PC10-s40000116..PC10-s40000120)',5,750000),
  ('4e1ce03786be3ebd9e44ec01024daf8974f89214ff056e558d6f561e36341b00',
   'SN71 P-panel open-serving step 1 DeepSeek-V4-Pro nebius/fp8 r3 provider-default contact-P10 units 122-131 (10 slots, PC10-s40000121..PC10-s40000130)',10,1500000),
  ('3f215d6f1054af89b5f077e207d88f66f581f99a8ec91234aff4880d6701cb3c',
   'SN71 P-panel open-serving step 1 DeepSeek-V4-Pro nebius/fp8 r3 provider-default contact-P10 units 132-141 (10 slots, PC10-s40000131..PC10-s40000140)',10,1500000),
  ('7935e5dc9fa6b5043b4979c1c77d4e4882ae0ef257eb7436cc09ec1a1873ce11',
   'SN71 P-panel open-serving step 1 DeepSeek-V4-Pro nebius/fp8 r3 provider-default contact-P10 units 142-151 (10 slots, PC10-s40000141..PC10-s40000150)',10,1500000),
  ('ca7bb24bdc2c09eb1fbd4507c6e833f98a5a6dd0fb7fb4f2d2fd46651e898511',
   'SN71 P-panel open-serving step 1 DeepSeek-V4-Pro nebius/fp8 r3 provider-default contact-P10 units 152-161 (10 slots, PC10-s40000151..PC10-s40000160)',10,1500000),
  ('bca22dd8dc3345423f1e4d7d61792e412a49f03ba853769496cea780e20505c6',
   'SN71 P-panel open-serving step 1 DeepSeek-V4-Pro nebius/fp8 r3 provider-default contact-P10 units 162-171 (10 slots, PC10-s40000161..PC10-s40000170)',10,1500000),
  ('388cf71d32d4dc6d79e7461eaccb937962f7e65c988c1c97f8143942aa01daa5',
   'SN71 P-panel open-serving step 1 DeepSeek-V4-Pro nebius/fp8 r3 provider-default contact-P10 units 172-181 (10 slots, PC10-s40000171..PC10-s40000180)',10,1500000),
  ('e207ba402c707414cd2aeae405d9fafea65a681c87be245f063fcd6474b8c21b',
   'SN71 P-panel open-serving step 1 DeepSeek-V4-Pro nebius/fp8 r3 provider-default contact-P10 units 182-191 (10 slots, PC10-s40000181..PC10-s40000190)',10,1500000),
  ('5662a9859a6cd652b98a64b4d188a304bb2a7516f657f15130565fb031cb4702',
   'SN71 P-panel open-serving step 1 DeepSeek-V4-Pro nebius/fp8 r3 provider-default contact-P10 units 192-200 (9 slots, PC10-s40000191..PC10-s40000199)',9,1350000)
 ON CONFLICT (scope_sha256) DO NOTHING;
 IF (SELECT count(*) FROM arena_ops.approved_scopes
     WHERE enabled AND (scope_sha256,purpose,slot_count,max_spend_microusd) IN (
       ('670eb807a03b50c7383f0b18499a28704978c7247cff1a2bb304f5b95ce3e186','SN71 P-panel open-serving step 1 DeepSeek-V4-Pro nebius/fp8 r3 provider-default contact-P10 canary units 1-2 (2 slots, PC10-s40000000..PC10-s40000001)',2,300000::bigint),
       ('e4df8f4202b8912d1440436b59e0a836620b5a6d8192d713ddb36024e3fec38f','SN71 P-panel open-serving step 1 DeepSeek-V4-Pro nebius/fp8 r3 provider-default contact-P10 retry unit 85 (1 slots, PC10-s40000084..PC10-s40000084)',1,150000::bigint),
       ('5faa4b28d162b80f38ccfb044c963b14f6ea65ef27527f054911f97d71156519','SN71 P-panel open-serving step 1 DeepSeek-V4-Pro nebius/fp8 r3 provider-default contact-P10 retry units 101-106 (6 slots, PC10-s40000100..PC10-s40000105)',6,900000::bigint),
       ('e105ee826f1b95edf1a89dc6feb1bffe0240eab9a8432e489d22e3094c2e2e6a','SN71 P-panel open-serving step 1 DeepSeek-V4-Pro nebius/fp8 r3 provider-default contact-P10 retry units 111-113 (3 slots, PC10-s40000110..PC10-s40000112)',3,450000::bigint),
       ('700c7549c8655449d0fc3d21b9277fbfe330f95e81bb60f16d36b9369f2f2adb','SN71 P-panel open-serving step 1 DeepSeek-V4-Pro nebius/fp8 r3 provider-default contact-P10 retry unit 115 (1 slots, PC10-s40000114..PC10-s40000114)',1,150000::bigint),
       ('c9b80d04c93d5ff19dca96907de66188014fff9eb31da3d6259de4a7370ec12f','SN71 P-panel open-serving step 1 DeepSeek-V4-Pro nebius/fp8 r3 provider-default contact-P10 retry units 117-121 (5 slots, PC10-s40000116..PC10-s40000120)',5,750000::bigint),
       ('4e1ce03786be3ebd9e44ec01024daf8974f89214ff056e558d6f561e36341b00','SN71 P-panel open-serving step 1 DeepSeek-V4-Pro nebius/fp8 r3 provider-default contact-P10 units 122-131 (10 slots, PC10-s40000121..PC10-s40000130)',10,1500000::bigint),
       ('3f215d6f1054af89b5f077e207d88f66f581f99a8ec91234aff4880d6701cb3c','SN71 P-panel open-serving step 1 DeepSeek-V4-Pro nebius/fp8 r3 provider-default contact-P10 units 132-141 (10 slots, PC10-s40000131..PC10-s40000140)',10,1500000::bigint),
       ('7935e5dc9fa6b5043b4979c1c77d4e4882ae0ef257eb7436cc09ec1a1873ce11','SN71 P-panel open-serving step 1 DeepSeek-V4-Pro nebius/fp8 r3 provider-default contact-P10 units 142-151 (10 slots, PC10-s40000141..PC10-s40000150)',10,1500000::bigint),
       ('ca7bb24bdc2c09eb1fbd4507c6e833f98a5a6dd0fb7fb4f2d2fd46651e898511','SN71 P-panel open-serving step 1 DeepSeek-V4-Pro nebius/fp8 r3 provider-default contact-P10 units 152-161 (10 slots, PC10-s40000151..PC10-s40000160)',10,1500000::bigint),
       ('bca22dd8dc3345423f1e4d7d61792e412a49f03ba853769496cea780e20505c6','SN71 P-panel open-serving step 1 DeepSeek-V4-Pro nebius/fp8 r3 provider-default contact-P10 units 162-171 (10 slots, PC10-s40000161..PC10-s40000170)',10,1500000::bigint),
       ('388cf71d32d4dc6d79e7461eaccb937962f7e65c988c1c97f8143942aa01daa5','SN71 P-panel open-serving step 1 DeepSeek-V4-Pro nebius/fp8 r3 provider-default contact-P10 units 172-181 (10 slots, PC10-s40000171..PC10-s40000180)',10,1500000::bigint),
       ('e207ba402c707414cd2aeae405d9fafea65a681c87be245f063fcd6474b8c21b','SN71 P-panel open-serving step 1 DeepSeek-V4-Pro nebius/fp8 r3 provider-default contact-P10 units 182-191 (10 slots, PC10-s40000181..PC10-s40000190)',10,1500000::bigint),
       ('5662a9859a6cd652b98a64b4d188a304bb2a7516f657f15130565fb031cb4702','SN71 P-panel open-serving step 1 DeepSeek-V4-Pro nebius/fp8 r3 provider-default contact-P10 units 192-200 (9 slots, PC10-s40000191..PC10-s40000199)',9,1350000::bigint)))
    <> 14 THEN
  RAISE EXCEPTION 'approved 1016 evaluation scopes differ';
 END IF;
END $register$;

DO $restore_acl$
DECLARE state record;
BEGIN
 SELECT * INTO STRICT state FROM eval_1016_acl;
 IF NOT state.had_create THEN REVOKE CREATE ON SCHEMA public FROM lab_arena_owner; END IF;
 IF (SELECT nspacl FROM pg_namespace WHERE nspname='public') IS DISTINCT FROM state.nspacl THEN
   RAISE EXCEPTION 'public schema privileges changed';
 END IF;
END $restore_acl$;
NOTIFY pgrst,'reload schema';
COMMIT;
ALTER TABLE public.collection_jobs VALIDATE CONSTRAINT collection_synthetic_key_scope;
