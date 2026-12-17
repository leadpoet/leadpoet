-- Register GLM 5.3 Flash's contact headroom read (Poet-26B card glm-contact-headroom, Poet PR 1226): two single-model
-- rosters, serving_glm53flash_p9 on contact-P9 and serving_glm53flash_p10 on contact-P10, z-ai/glm-5.3-flash alone on
-- near-ai/fp8 at provider-default reasoning and temperature, and approve each roster's 200 units as a ten-unit pilot
-- (two-unit canary first) then blocks of 25 and a last block of 15. Evaluation only: no reply enters any training store,
-- and reasoning-on outputs train nothing. Same settings as 993, 995 and 1002: Poet commit 72ed44fa, Stage 1's 200
-- contact-P9 and 200 contact-P10 units in bank order (the units Sonnet, Mini, Kimi and V4 Pro ran), action protocol v1,
-- 64 requests and 8,192 output tokens per reply, one slot per unit, repeats 1.
--
-- near-ai/fp8 publishes fp8 and is in OpenRouter's strict zero-retention list with safety_retention false and status
-- 0, with structured output and token limits (December 17); the strict filter applies with no allowance. Its list price
-- is 0.08/0.50 USD per million tokens, which is the model's ceiling (ranked_campaign.PRICE_LIMITS).
--
-- The card caps the read at $4.60 of provider charges ($6.00 of subnet emissions), split per panel: each job is capped
-- at 11,500 micro-USD, so each roster holds at most 2,300,000 micro-USD of provider charges ($2.99 of subnet emissions
-- at 13,000 bps). The SUBNET desk releases each block only after a funded native claim clears the live incentive check.
--
-- Admits 20 queue-priority scope digests, 10 per roster: canary, pilot units 3-10, seven 25-unit blocks and the last
-- 15-unit block. 400 slots and 4,600,000 micro-USD of caps in all. Approval spends nothing. Requires 993, 995 and 1002.
BEGIN;
SET LOCAL search_path=pg_catalog;
SET LOCAL lock_timeout='5s';
SET LOCAL statement_timeout='60s';
SELECT pg_advisory_xact_lock(hashtextextended('lab-arena-claim-control',0));
SELECT pg_advisory_xact_lock(hashtextextended('collection_claim:finney:71',0));

CREATE TEMP TABLE eval_1006_acl ON COMMIT DROP AS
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
 poet_commit constant text:='72ed44fa16d32900b12ee345972a1f7391830255';
 terms constant text:='sha256:1655fcba4ba721aa1559c073e1430853450b1771ebf2dea7c74c5a74c4768df1';
 pp_serving_glm53flash_p9 constant text:='pool-5878b8a90f01476cbfd4a0b44ef4dfcefbb7365728e9cc1e13b700bb71e34214';
 pp_serving_glm53flash_p10 constant text:='pool-88f21a6f2de4084745cd45aee65bb00676e3b2442dac1f9d9fa18ae2373ca9cd';
 -- One scenario per unit, in slot order: Stage 1's 200 contact-P9 and 200 contact-P10 units, the ones
 -- Sonnet, Mini, Kimi and V4 Pro ran.
 units_p9 constant jsonb:='["PC9-s40000000","PC9-s40000001","PC9-s40000002","PC9-s40000003","PC9-s40000004","PC9-s40000005","PC9-s40000006","PC9-s40000007",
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
 units_p10 constant jsonb:='["PC10-s40000000","PC10-s40000001","PC10-s40000002","PC10-s40000003","PC10-s40000004","PC10-s40000005","PC10-s40000006","PC10-s40000007",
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
 ids text[]:=ARRAY[pp_serving_glm53flash_p9,pp_serving_glm53flash_p10];
 new_list text; old_list text;
 marker text; extended text; turn_marker text; turn_extended text;
 f regprocedure; body text; attrs jsonb; expected integer; scope text;
BEGIN
 IF (SELECT count(*) FROM public.collection_evaluation_rosters WHERE batch_id IN (pp_serving_kimi_p9,pp_serving_glm_p9,pp_serving_pro_p9,pp_serving_minimax_p9,pp_serving_pro_nebius_p9,pp_serving_pro_coreweave_p9,pp_serving_pro_parasail_p9,pp_serving_pro_pearl_p9,pp_serving_kimi_p10,pp_serving_pro_nebius_p10))<>10
 THEN RAISE EXCEPTION 'migration 1006 requires migrations 993, 995 and 1002'; END IF;
 SELECT string_agg(quote_literal(v),',' ORDER BY i) INTO STRICT old_list FROM unnest(ARRAY[pp_serving_kimi_p9,pp_serving_glm_p9,pp_serving_pro_p9,pp_serving_minimax_p9,pp_serving_pro_nebius_p9,pp_serving_pro_coreweave_p9,pp_serving_pro_parasail_p9,pp_serving_pro_pearl_p9,pp_serving_kimi_p10,pp_serving_pro_nebius_p10]) WITH ORDINALITY t(v,i);
 SELECT string_agg(quote_literal(v),',' ORDER BY i) INTO STRICT new_list FROM unnest(ids) WITH ORDINALITY t(v,i);
 -- 1002 left this tail on each evaluation function's named-batch list; this migration appends its rosters.
 marker:=quote_literal(t2)||','||old_list||')';
 extended:=quote_literal(t2)||','||old_list||','||new_list||')';
 -- 1002 left this tail on the multi-turn list of collection_consume_evaluation_request_v1.
 turn_marker:=quote_literal(fl8)||','||old_list||') THEN 1 ELSE e.max_unique_requests END';
 turn_extended:=quote_literal(fl8)||','||old_list||','||new_list||') THEN 1 ELSE e.max_unique_requests END';

 -- One model per roster: one slot per unit, in the plan's unit order.
 FOR r IN SELECT * FROM (VALUES
  (pp_serving_glm53flash_p9,'z-ai/glm-5.3-flash','near-ai/fp8',units_p9,'^PC9-s[1-9][0-9]{0,7}$'),
  (pp_serving_glm53flash_p10,'z-ai/glm-5.3-flash','near-ai/fp8',units_p10,'^PC10-s[1-9][0-9]{0,7}$')
 ) AS v(batch,model,route,units,pattern) LOOP
  IF jsonb_array_length(r.units)<>200
     OR (SELECT count(DISTINCT u) FROM jsonb_array_elements_text(r.units) u WHERE u ~ r.pattern)<>200
  THEN RAISE EXCEPTION 'p-panel units differ from the plan for %',r.batch; END IF;
  SELECT jsonb_agg(r.units->slot ORDER BY slot),jsonb_agg(r.model ORDER BY slot)
  INTO pp_scenarios,pp_models FROM generate_series(0,199) slots(slot);
  pp_routes:=jsonb_build_object(r.model,r.route);
  pp_caps:=jsonb_build_object(r.model,11500);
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
   THEN RAISE EXCEPTION 'extra GLM 5.3 Flash predicate in %',f; END IF;
   CONTINUE;
  END IF;
  IF cardinality(string_to_array(body,marker))<>expected+1
     OR EXISTS (SELECT FROM unnest(ids) v WHERE strpos(body,v)>0)
   THEN RAISE EXCEPTION 'unexpected evaluation predicates in %',f; END IF;
  EXECUTE replace(body,marker,extended);
  IF (SELECT to_jsonb(p)-'prosrc' FROM pg_proc p WHERE p.oid=f) IS DISTINCT FROM attrs
   THEN RAISE EXCEPTION 'evaluation function privileges changed in %',f; END IF;
 END LOOP;

 -- These rosters hold 200 multi-turn slots, like 1002's rosters.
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
 IF (SELECT count(*) FROM unnest(ids) v WHERE strpos(body,v)>0) NOT IN (0,2) OR strpos(body,pp_serving_pro_nebius_p10)=0
 THEN RAISE EXCEPTION 'unexpected synthetic key scope predecessor'; END IF;
 IF strpos(body,ids[1])=0 THEN
  scope:=body;
  FOR r IN SELECT * FROM (VALUES
   (pp_serving_glm53flash_p9,'z-ai/glm-5.3-flash','^PC9-s[1-9][0-9]{0,7}$'),
   (pp_serving_glm53flash_p10,'z-ai/glm-5.3-flash','^PC10-s[1-9][0-9]{0,7}$')
  ) AS v(batch,model,pattern) LOOP
   scope:=format($c$(%s)
    OR (batch_id=%L AND mode='live' AND slot BETWEEN 0 AND 199 AND scenario_id ~ %L
        AND model=%L AND budget_microusd=11500
        AND deepline_key_id IS NULL AND reward_rate_bps IS NOT DISTINCT FROM 13000)$c$,
    scope,r.batch,r.pattern,r.model);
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
  ('6c020751441b887dd9b2316323bb513b4e02ffadb048ccc4433df85b7e58450a',
   'SN71 P-panel GLM-5.3-Flash near-ai/fp8 provider-default contact-P9 pilot canary units 1-2 (2 slots, PC9-s40000000..PC9-s40000001)',2,23000),
  ('b0e0a5dbc60beeec74ac9f7e116b8d67f72d3d7e2d5f9c536811fee6580f7056',
   'SN71 P-panel GLM-5.3-Flash near-ai/fp8 provider-default contact-P9 pilot units 3-10 (8 slots, PC9-s40000002..PC9-s40000009)',8,92000),
  ('0c99d106cfce703e0d076e025f303de48fc1632bcab5f975ab7655b15008ea4b',
   'SN71 P-panel GLM-5.3-Flash near-ai/fp8 provider-default contact-P9 block units 11-35 (25 slots, PC9-s40000010..PC9-s40000034)',25,287500),
  ('1cbddb37d11561338e5ce587efa6f1e05763248d541d81ecec72e306f98c3492',
   'SN71 P-panel GLM-5.3-Flash near-ai/fp8 provider-default contact-P9 block units 36-60 (25 slots, PC9-s40000035..PC9-s40000059)',25,287500),
  ('ffa2f53a60d491f1a1d05884bd0f5020cf0f062b9aadbd60748a39b19fffd35a',
   'SN71 P-panel GLM-5.3-Flash near-ai/fp8 provider-default contact-P9 block units 61-85 (25 slots, PC9-s40000060..PC9-s40000084)',25,287500),
  ('15a097fb89db2686443641a77740cc53f0e931f3b3e91eeb3f7073ccca24538c',
   'SN71 P-panel GLM-5.3-Flash near-ai/fp8 provider-default contact-P9 block units 86-110 (25 slots, PC9-s40000085..PC9-s40000109)',25,287500),
  ('579bd17f266a7cf07dfbc2ea00d5673dd2ec23cdbec30c4d23b89873a45b0e9c',
   'SN71 P-panel GLM-5.3-Flash near-ai/fp8 provider-default contact-P9 block units 111-135 (25 slots, PC9-s40000110..PC9-s40000134)',25,287500),
  ('7f02b90bd5cc62cd277eed69aa0479cce6614325ae510fc52bb6d98ec828bbe2',
   'SN71 P-panel GLM-5.3-Flash near-ai/fp8 provider-default contact-P9 block units 136-160 (25 slots, PC9-s40000135..PC9-s40000159)',25,287500),
  ('b16ecffc3f3a6b2793d6b6b2ce98cd9ce535ebc5934ccd654dccc158520570ae',
   'SN71 P-panel GLM-5.3-Flash near-ai/fp8 provider-default contact-P9 block units 161-185 (25 slots, PC9-s40000160..PC9-s40000184)',25,287500),
  ('983f4aa816ad93001728d09eb4e64160de5828aef1fc1121ec8e6356f064a802',
   'SN71 P-panel GLM-5.3-Flash near-ai/fp8 provider-default contact-P9 block units 186-200 (15 slots, PC9-s40000185..PC9-s40000199)',15,172500),
  ('cc5d88570655c8e158fbeca6a658c5890d8d00113ca3446e03ff34b60a042e14',
   'SN71 P-panel GLM-5.3-Flash near-ai/fp8 provider-default contact-P10 pilot canary units 1-2 (2 slots, PC10-s40000000..PC10-s40000001)',2,23000),
  ('745427d97e294fe3f34ebb3dd0d5b8f23963e85231a111441017de868d16d442',
   'SN71 P-panel GLM-5.3-Flash near-ai/fp8 provider-default contact-P10 pilot units 3-10 (8 slots, PC10-s40000002..PC10-s40000009)',8,92000),
  ('56258203b2aa4b11370cd806220c96c77668a27e0e296b93c767b2446104ab0e',
   'SN71 P-panel GLM-5.3-Flash near-ai/fp8 provider-default contact-P10 block units 11-35 (25 slots, PC10-s40000010..PC10-s40000034)',25,287500),
  ('d61e632d57eb449fceeaab4256c9471d20821bafb0651ef8471ec87db3928d0c',
   'SN71 P-panel GLM-5.3-Flash near-ai/fp8 provider-default contact-P10 block units 36-60 (25 slots, PC10-s40000035..PC10-s40000059)',25,287500),
  ('dc2e2a86dd4bca398a4a6d5956cfe905d8a6bff7bed7f4644a202da33cfde207',
   'SN71 P-panel GLM-5.3-Flash near-ai/fp8 provider-default contact-P10 block units 61-85 (25 slots, PC10-s40000060..PC10-s40000084)',25,287500),
  ('c7d41eb7aa322858e2367e2cf184c5a95f105b04a551a5e02080e0dfad4eb21e',
   'SN71 P-panel GLM-5.3-Flash near-ai/fp8 provider-default contact-P10 block units 86-110 (25 slots, PC10-s40000085..PC10-s40000109)',25,287500),
  ('e91b7479e49711f0fa8b27da0e4d831e0cbec6ddd278b0ad0b980ddbd2d508c2',
   'SN71 P-panel GLM-5.3-Flash near-ai/fp8 provider-default contact-P10 block units 111-135 (25 slots, PC10-s40000110..PC10-s40000134)',25,287500),
  ('4ca7cf9fd1c8e87823272d2c35627b50d282fd134627e1ed11ee7bacf76613c8',
   'SN71 P-panel GLM-5.3-Flash near-ai/fp8 provider-default contact-P10 block units 136-160 (25 slots, PC10-s40000135..PC10-s40000159)',25,287500),
  ('6d49fd2acd622d32ef685e35d78569c877b526caa73cc94d00bd1b27ccb8944d',
   'SN71 P-panel GLM-5.3-Flash near-ai/fp8 provider-default contact-P10 block units 161-185 (25 slots, PC10-s40000160..PC10-s40000184)',25,287500),
  ('2c41eeed5ceff310f09f8d2ff4612ba82f875c9e04da222e49d931015b2b2980',
   'SN71 P-panel GLM-5.3-Flash near-ai/fp8 provider-default contact-P10 block units 186-200 (15 slots, PC10-s40000185..PC10-s40000199)',15,172500)
 ON CONFLICT (scope_sha256) DO NOTHING;
 IF (SELECT count(*) FROM arena_ops.approved_scopes
     WHERE enabled AND (scope_sha256,purpose,slot_count,max_spend_microusd) IN (
       ('6c020751441b887dd9b2316323bb513b4e02ffadb048ccc4433df85b7e58450a','SN71 P-panel GLM-5.3-Flash near-ai/fp8 provider-default contact-P9 pilot canary units 1-2 (2 slots, PC9-s40000000..PC9-s40000001)',2,23000::bigint),
       ('b0e0a5dbc60beeec74ac9f7e116b8d67f72d3d7e2d5f9c536811fee6580f7056','SN71 P-panel GLM-5.3-Flash near-ai/fp8 provider-default contact-P9 pilot units 3-10 (8 slots, PC9-s40000002..PC9-s40000009)',8,92000::bigint),
       ('0c99d106cfce703e0d076e025f303de48fc1632bcab5f975ab7655b15008ea4b','SN71 P-panel GLM-5.3-Flash near-ai/fp8 provider-default contact-P9 block units 11-35 (25 slots, PC9-s40000010..PC9-s40000034)',25,287500::bigint),
       ('1cbddb37d11561338e5ce587efa6f1e05763248d541d81ecec72e306f98c3492','SN71 P-panel GLM-5.3-Flash near-ai/fp8 provider-default contact-P9 block units 36-60 (25 slots, PC9-s40000035..PC9-s40000059)',25,287500::bigint),
       ('ffa2f53a60d491f1a1d05884bd0f5020cf0f062b9aadbd60748a39b19fffd35a','SN71 P-panel GLM-5.3-Flash near-ai/fp8 provider-default contact-P9 block units 61-85 (25 slots, PC9-s40000060..PC9-s40000084)',25,287500::bigint),
       ('15a097fb89db2686443641a77740cc53f0e931f3b3e91eeb3f7073ccca24538c','SN71 P-panel GLM-5.3-Flash near-ai/fp8 provider-default contact-P9 block units 86-110 (25 slots, PC9-s40000085..PC9-s40000109)',25,287500::bigint),
       ('579bd17f266a7cf07dfbc2ea00d5673dd2ec23cdbec30c4d23b89873a45b0e9c','SN71 P-panel GLM-5.3-Flash near-ai/fp8 provider-default contact-P9 block units 111-135 (25 slots, PC9-s40000110..PC9-s40000134)',25,287500::bigint),
       ('7f02b90bd5cc62cd277eed69aa0479cce6614325ae510fc52bb6d98ec828bbe2','SN71 P-panel GLM-5.3-Flash near-ai/fp8 provider-default contact-P9 block units 136-160 (25 slots, PC9-s40000135..PC9-s40000159)',25,287500::bigint),
       ('b16ecffc3f3a6b2793d6b6b2ce98cd9ce535ebc5934ccd654dccc158520570ae','SN71 P-panel GLM-5.3-Flash near-ai/fp8 provider-default contact-P9 block units 161-185 (25 slots, PC9-s40000160..PC9-s40000184)',25,287500::bigint),
       ('983f4aa816ad93001728d09eb4e64160de5828aef1fc1121ec8e6356f064a802','SN71 P-panel GLM-5.3-Flash near-ai/fp8 provider-default contact-P9 block units 186-200 (15 slots, PC9-s40000185..PC9-s40000199)',15,172500::bigint),
       ('cc5d88570655c8e158fbeca6a658c5890d8d00113ca3446e03ff34b60a042e14','SN71 P-panel GLM-5.3-Flash near-ai/fp8 provider-default contact-P10 pilot canary units 1-2 (2 slots, PC10-s40000000..PC10-s40000001)',2,23000::bigint),
       ('745427d97e294fe3f34ebb3dd0d5b8f23963e85231a111441017de868d16d442','SN71 P-panel GLM-5.3-Flash near-ai/fp8 provider-default contact-P10 pilot units 3-10 (8 slots, PC10-s40000002..PC10-s40000009)',8,92000::bigint),
       ('56258203b2aa4b11370cd806220c96c77668a27e0e296b93c767b2446104ab0e','SN71 P-panel GLM-5.3-Flash near-ai/fp8 provider-default contact-P10 block units 11-35 (25 slots, PC10-s40000010..PC10-s40000034)',25,287500::bigint),
       ('d61e632d57eb449fceeaab4256c9471d20821bafb0651ef8471ec87db3928d0c','SN71 P-panel GLM-5.3-Flash near-ai/fp8 provider-default contact-P10 block units 36-60 (25 slots, PC10-s40000035..PC10-s40000059)',25,287500::bigint),
       ('dc2e2a86dd4bca398a4a6d5956cfe905d8a6bff7bed7f4644a202da33cfde207','SN71 P-panel GLM-5.3-Flash near-ai/fp8 provider-default contact-P10 block units 61-85 (25 slots, PC10-s40000060..PC10-s40000084)',25,287500::bigint),
       ('c7d41eb7aa322858e2367e2cf184c5a95f105b04a551a5e02080e0dfad4eb21e','SN71 P-panel GLM-5.3-Flash near-ai/fp8 provider-default contact-P10 block units 86-110 (25 slots, PC10-s40000085..PC10-s40000109)',25,287500::bigint),
       ('e91b7479e49711f0fa8b27da0e4d831e0cbec6ddd278b0ad0b980ddbd2d508c2','SN71 P-panel GLM-5.3-Flash near-ai/fp8 provider-default contact-P10 block units 111-135 (25 slots, PC10-s40000110..PC10-s40000134)',25,287500::bigint),
       ('4ca7cf9fd1c8e87823272d2c35627b50d282fd134627e1ed11ee7bacf76613c8','SN71 P-panel GLM-5.3-Flash near-ai/fp8 provider-default contact-P10 block units 136-160 (25 slots, PC10-s40000135..PC10-s40000159)',25,287500::bigint),
       ('6d49fd2acd622d32ef685e35d78569c877b526caa73cc94d00bd1b27ccb8944d','SN71 P-panel GLM-5.3-Flash near-ai/fp8 provider-default contact-P10 block units 161-185 (25 slots, PC10-s40000160..PC10-s40000184)',25,287500::bigint),
       ('2c41eeed5ceff310f09f8d2ff4612ba82f875c9e04da222e49d931015b2b2980','SN71 P-panel GLM-5.3-Flash near-ai/fp8 provider-default contact-P10 block units 186-200 (15 slots, PC10-s40000185..PC10-s40000199)',15,172500::bigint)))
    <> 20 THEN
  RAISE EXCEPTION 'approved 1006 evaluation scopes differ';
 END IF;
END $register$;

DO $restore_acl$
DECLARE state record;
BEGIN
 SELECT * INTO STRICT state FROM eval_1006_acl;
 IF NOT state.had_create THEN REVOKE CREATE ON SCHEMA public FROM lab_arena_owner; END IF;
 IF (SELECT nspacl FROM pg_namespace WHERE nspname='public') IS DISTINCT FROM state.nspacl THEN
   RAISE EXCEPTION 'public schema privileges changed';
 END IF;
END $restore_acl$;
NOTIFY pgrst,'reload schema';
COMMIT;
ALTER TABLE public.collection_jobs VALIDATE CONSTRAINT collection_synthetic_key_scope;
