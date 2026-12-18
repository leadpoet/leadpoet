-- Retry the 13 failed slots of GLM 5.3 Flash's inceptron/fp8 contact-P10 roster (Poet-26B card glm-contact-headroom,
-- queue 101, serving_glm53flash_inceptron_p10, migration 1009, approvals 1013) once, on the same route:
-- serving_glm53flash_inceptron_p10_r2 (GLM 5.3 Flash, inceptron/fp8, provider-default reasoning), identical to
-- serving_glm53flash_inceptron_p10 but for the stage name (collection_p_panel_spec.GLM53_FLASH_RETRY_STAGES). Slots 71,
-- 75, 125-134 and 152 failed on December 18; the other 187 were accepted. The finished original roster retires
-- (collection_p_panel_spec.RETIRED_STAGES; 1025 counts it so in queue depth) and keeps its jobs, bills and reports: a
-- request binds to only one named stage per model, unit and route. It fails closed if that roster still has a running
-- job or if any of the 13 slots holds an accepted job. Same settings as 1009: Poet commit 72ed44fa, the 200 contact-P10 units in
-- bank order, action protocol v1, 64 requests and 8,192 output tokens per reply, 11,200 micro-USD per job
-- (GLM53_FLASH_RECOVERY_CAP_MICROUSD), one slot per unit, reward rate 13,000 bps. Evaluation only: no reply enters any
-- training store, and reasoning-on outputs train nothing.
--
-- Approves 5 scopes, 15 slots and 168,000 micro-USD of slot caps (218,400 micro-USD of subnet emissions at
-- 13,000 bps): the two-unit canary, which a roster's other slots need accepted before they open (888, 926; its units
-- repeat the original's accepted units 1-2, reported beside, not paired), then only the 13 failed units, one scope per
-- contiguous run (units 72, 76, 126-135 and 153).
-- With 1013's enabled approvals (4,592,000) and 1006's issued P9 canary (23,000), the card's approvals reach
-- 4,783,000 micro-USD of provider charges, 6.2179 USD of subnet emissions, above the card's 6.00 USD;
-- the SUBNET desk confirms the card's remaining room on settled spend before releasing a scope. Approval spends
-- nothing. Disables no approval (the original roster's are all issued). Requires 993, 995, 1002, 1006, 1007, 1009, 1013, 1016, 1018 and
-- 1023; appends to the named-batch tail 1023 left.
BEGIN;
SET LOCAL search_path=pg_catalog;
SET LOCAL lock_timeout='5s';
SET LOCAL statement_timeout='60s';
SELECT pg_advisory_xact_lock(hashtextextended('lab-arena-claim-control',0));
SELECT pg_advisory_xact_lock(hashtextextended('collection_claim:finney:71',0));

CREATE TEMP TABLE eval_1024_acl ON COMMIT DROP AS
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
 pp_serving_glm53flash_inceptron_p10_r2 constant text:='pool-b4cec8898a4fd1382ec08922d751a6721e70a690abde7000f3fd1d476fc5d822';
 poet_commit constant text:='72ed44fa16d32900b12ee345972a1f7391830255';
 terms constant text:='sha256:1655fcba4ba721aa1559c073e1430853450b1771ebf2dea7c74c5a74c4768df1';
 -- One scenario per unit, in slot order: the same 200 contact-P10 units as serving_glm53flash_inceptron_p10.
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
 ids text[]:=ARRAY[pp_serving_glm53flash_inceptron_p10_r2];
 new_list text; old_list text;
 marker text; extended text; turn_marker text; turn_extended text;
 f regprocedure; body text; attrs jsonb; expected integer; scope text;
BEGIN
 IF (SELECT count(*) FROM public.collection_evaluation_rosters WHERE batch_id IN (pp_serving_kimi_p9,pp_serving_glm_p9,pp_serving_pro_p9,pp_serving_minimax_p9,pp_serving_pro_nebius_p9,pp_serving_pro_coreweave_p9,pp_serving_pro_parasail_p9,pp_serving_pro_pearl_p9,pp_serving_kimi_p10,pp_serving_pro_nebius_p10,pp_serving_glm53flash_p9,pp_serving_glm53flash_p10,pp_serving_kimi_p10_r2,pp_serving_pro_nebius_p10_r2,pp_serving_glm53flash_p9_r2,pp_serving_glm53flash_inceptron_p9,pp_serving_glm53flash_inceptron_p10,pp_serving_pro_nebius_p10_r3,pp_serving_kimi_p10_r3,pp_serving_pro_nebius_p8))<>20
 THEN RAISE EXCEPTION 'migration 1024 requires migrations 993, 995, 1002, 1006, 1007, 1009, 1013, 1016, 1018 and 1023'; END IF;
 SELECT string_agg(quote_literal(v),',' ORDER BY i) INTO STRICT old_list FROM unnest(ARRAY[pp_serving_kimi_p9,pp_serving_glm_p9,pp_serving_pro_p9,pp_serving_minimax_p9,pp_serving_pro_nebius_p9,pp_serving_pro_coreweave_p9,pp_serving_pro_parasail_p9,pp_serving_pro_pearl_p9,pp_serving_kimi_p10,pp_serving_pro_nebius_p10,pp_serving_glm53flash_p9,pp_serving_glm53flash_p10,pp_serving_kimi_p10_r2,pp_serving_pro_nebius_p10_r2,pp_serving_glm53flash_p9_r2,pp_serving_glm53flash_inceptron_p9,pp_serving_glm53flash_inceptron_p10,pp_serving_pro_nebius_p10_r3,pp_serving_kimi_p10_r3,pp_serving_pro_nebius_p8]) WITH ORDINALITY t(v,i);
 SELECT string_agg(quote_literal(v),',' ORDER BY i) INTO STRICT new_list FROM unnest(ids) WITH ORDINALITY t(v,i);
 -- 1023 left this tail on each evaluation function's named-batch list; this migration appends its roster.
 marker:=quote_literal(t2)||','||old_list||')';
 extended:=quote_literal(t2)||','||old_list||','||new_list||')';
 -- 1023 left this tail on the multi-turn list of collection_consume_evaluation_request_v1.
 turn_marker:=quote_literal(fl8)||','||old_list||') THEN 1 ELSE e.max_unique_requests END';
 turn_extended:=quote_literal(fl8)||','||old_list||','||new_list||') THEN 1 ELSE e.max_unique_requests END';
 -- One model per roster: one slot per unit, in the plan's unit order.
 FOR r IN SELECT * FROM (VALUES
  (pp_serving_glm53flash_inceptron_p10_r2,'z-ai/glm-5.3-flash','inceptron/fp8')
 ) AS v(batch,model,route) LOOP
  IF jsonb_array_length(units)<>200
     OR (SELECT count(DISTINCT u) FROM jsonb_array_elements_text(units) u WHERE u ~ '^PC10-s[1-9][0-9]{0,7}$')<>200
  THEN RAISE EXCEPTION 'p-panel units differ from the plan for %',r.batch; END IF;
  SELECT jsonb_agg(units->slot ORDER BY slot),jsonb_agg(r.model ORDER BY slot)
  INTO pp_scenarios,pp_models FROM generate_series(0,199) slots(slot);
  pp_routes:=jsonb_build_object(r.model,r.route);
  pp_caps:=jsonb_build_object(r.model,11200);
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
   THEN RAISE EXCEPTION 'extra GLM 5.3 Flash retry predicate in %',f; END IF;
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
 IF (SELECT count(*) FROM unnest(ids) v WHERE strpos(body,v)>0) NOT IN (0,1) OR strpos(body,pp_serving_pro_nebius_p8)=0
 THEN RAISE EXCEPTION 'unexpected synthetic key scope predecessor'; END IF;
 IF strpos(body,ids[1])=0 THEN
  scope:=body;
  FOR r IN SELECT * FROM (VALUES
   (pp_serving_glm53flash_inceptron_p10_r2,'z-ai/glm-5.3-flash')
  ) AS v(batch,model) LOOP
   scope:=format($c$(%s)
    OR (batch_id=%L AND mode='live' AND slot BETWEEN 0 AND 199 AND scenario_id ~ '^PC10-s[1-9][0-9]{0,7}$'
        AND model=%L AND budget_microusd=11200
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

 -- Retire only a finished roster, and retry only units it never accepted: no job of the original roster may
 -- still be running, and none of the 13 slots may hold an accepted job.
 IF EXISTS (SELECT FROM public.collection_jobs WHERE batch_id=pp_serving_glm53flash_inceptron_p10
     AND status IN ('running','ready'))
 THEN RAISE EXCEPTION 'serving_glm53flash_inceptron_p10 still has a running job'; END IF;
 IF EXISTS (SELECT FROM public.collection_jobs WHERE batch_id=pp_serving_glm53flash_inceptron_p10
     AND status='accepted' AND slot IN (71,75,125,126,127,128,129,130,131,132,133,134,152))
 THEN RAISE EXCEPTION 'a GLM 5.3 Flash retry slot was already accepted'; END IF;
 -- The card's enabled GLM 5.3 Flash approvals are 1013's, unchanged since; this migration adds only the retry.
 IF (SELECT sum(max_spend_microusd) FROM arena_ops.approved_scopes WHERE enabled AND purpose LIKE 'SN71 P-panel GLM-5.3-Flash %')
    NOT IN (4592000,4592000+168000)
 THEN RAISE EXCEPTION 'GLM 5.3 Flash approvals differ from 1013'; END IF;
 INSERT INTO arena_ops.approved_scopes(scope_sha256,purpose,slot_count,max_spend_microusd) VALUES
  ('a27101c788cfd37c0510f454ec3a2adcfb2235f79abbd93c5f0739dbc1fc9534',
   'SN71 P-panel GLM-5.3-Flash inceptron/fp8 provider-default contact-P10 retry canary units 1-2 (2 slots, PC10-s40000000..PC10-s40000001)',2,22400),
  ('dbd9a89a0ac3439507dc61733654dee7f0f2a65d4476e32db3a66cc656bcb8b5',
   'SN71 P-panel GLM-5.3-Flash inceptron/fp8 provider-default contact-P10 retry unit 72 (1 slot, PC10-s40000071..PC10-s40000071)',1,11200),
  ('80b4aede8e82345a43cb034bc53ce4d675a92117bd9dc90efae570c4f9c404c4',
   'SN71 P-panel GLM-5.3-Flash inceptron/fp8 provider-default contact-P10 retry unit 76 (1 slot, PC10-s40000075..PC10-s40000075)',1,11200),
  ('aeccd16e80411c5338ab79edfffd4c8b90dabcbb7df874d09bc76d2ecbff3220',
   'SN71 P-panel GLM-5.3-Flash inceptron/fp8 provider-default contact-P10 retry units 126-135 (10 slots, PC10-s40000125..PC10-s40000134)',10,112000),
  ('2ef55abf659f71f011d5a6bb72d49a882f2716bb2dbf660f1fb8f28dcaaeb0b8',
   'SN71 P-panel GLM-5.3-Flash inceptron/fp8 provider-default contact-P10 retry unit 153 (1 slot, PC10-s40000152..PC10-s40000152)',1,11200)
 ON CONFLICT (scope_sha256) DO NOTHING;
 IF (SELECT count(*) FROM arena_ops.approved_scopes
     WHERE enabled AND (scope_sha256,purpose,slot_count,max_spend_microusd) IN (
       ('a27101c788cfd37c0510f454ec3a2adcfb2235f79abbd93c5f0739dbc1fc9534','SN71 P-panel GLM-5.3-Flash inceptron/fp8 provider-default contact-P10 retry canary units 1-2 (2 slots, PC10-s40000000..PC10-s40000001)',2,22400::bigint),
       ('dbd9a89a0ac3439507dc61733654dee7f0f2a65d4476e32db3a66cc656bcb8b5','SN71 P-panel GLM-5.3-Flash inceptron/fp8 provider-default contact-P10 retry unit 72 (1 slot, PC10-s40000071..PC10-s40000071)',1,11200::bigint),
       ('80b4aede8e82345a43cb034bc53ce4d675a92117bd9dc90efae570c4f9c404c4','SN71 P-panel GLM-5.3-Flash inceptron/fp8 provider-default contact-P10 retry unit 76 (1 slot, PC10-s40000075..PC10-s40000075)',1,11200::bigint),
       ('aeccd16e80411c5338ab79edfffd4c8b90dabcbb7df874d09bc76d2ecbff3220','SN71 P-panel GLM-5.3-Flash inceptron/fp8 provider-default contact-P10 retry units 126-135 (10 slots, PC10-s40000125..PC10-s40000134)',10,112000::bigint),
       ('2ef55abf659f71f011d5a6bb72d49a882f2716bb2dbf660f1fb8f28dcaaeb0b8','SN71 P-panel GLM-5.3-Flash inceptron/fp8 provider-default contact-P10 retry unit 153 (1 slot, PC10-s40000152..PC10-s40000152)',1,11200::bigint)))
    <> 5 THEN
  RAISE EXCEPTION 'approved 1024 evaluation scopes differ';
 END IF;
 IF (SELECT sum(max_spend_microusd) FROM arena_ops.approved_scopes WHERE enabled AND purpose LIKE 'SN71 P-panel GLM-5.3-Flash %')
    <> 4592000+168000 THEN RAISE EXCEPTION 'GLM 5.3 Flash approvals differ from 1013 plus the retry'; END IF;
END $register$;

DO $restore_acl$
DECLARE state record;
BEGIN
 SELECT * INTO STRICT state FROM eval_1024_acl;
 IF NOT state.had_create THEN REVOKE CREATE ON SCHEMA public FROM lab_arena_owner; END IF;
 IF (SELECT nspacl FROM pg_namespace WHERE nspname='public') IS DISTINCT FROM state.nspacl THEN
   RAISE EXCEPTION 'public schema privileges changed';
 END IF;
END $restore_acl$;
NOTIFY pgrst,'reload schema';
COMMIT;
ALTER TABLE public.collection_jobs VALIDATE CONSTRAINT collection_synthetic_key_scope;
