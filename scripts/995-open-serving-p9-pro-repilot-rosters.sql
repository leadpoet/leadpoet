-- Register DeepSeek V4 Pro's serving re-pilot (Poet card open-serving-p9-screen-2026-12-16): four single-model
-- contact-P9 rosters, one per fp8 route, and approve their ten-unit pilots; and approve the screen's next 25-unit blocks
-- for Kimi K3.1 Pro and GLM 5.4 on their 993 rosters. Evaluation only: no reply enters any training store, and
-- reasoning-on outputs train nothing. Same settings as 993: Poet commit 72ed44fa, Stage 1's 200 contact-P9 units in
-- order, action protocol v1, 64 requests and 8,192 output tokens per reply, provider-default reasoning, 150,000
-- micro-USD per job, one slot per unit, a two-unit canary.
--
-- V4 Pro's deepinfra/fp8 canary returned 429 at concurrency 1 (December 17), so the arm owner re-pilots it on
-- nebius/fp8, coreweave/fp8, parasail/fp8 and pearl-research/fp8, in that order, taking the first whose canary is
-- accepted with no 429. Each is in OpenRouter's strict zero-retention list with safety_retention false, status 0,
-- with structured output and token limits (December 17); the strict filter applies with no allowance. Each route
-- carries its own 1.32/3.96 USD-per-million ceiling (ranked_campaign.ROUTE_PRICE_LIMITS).
--
-- The grader audit is Checked (Poet-26B PR 1122). The arm owner bounds the screen at $7.69 of provider charges
-- ($10 of subnet emissions), with roster caps in settled charges, pilot included: Kimi $5.20, GLM $1.50 and V4 Pro
-- $0.85. The SUBNET desk enforces them between receipts and stops a model at its first serious error.
--
-- Admits 28 queue-priority scope digests: 12 for the re-pilot (each roster's canary, units 3-6 and units 7-10) and
-- 16 for Kimi's and GLM's 25-unit blocks over slots 10-199. 420 slots and 63,000,000 micro-USD of caps in all.
-- Approval spends nothing. Requires 993.
BEGIN;
SET LOCAL search_path=pg_catalog;
SET LOCAL lock_timeout='5s';
SET LOCAL statement_timeout='60s';
SELECT pg_advisory_xact_lock(hashtextextended('lab-arena-claim-control',0));
SELECT pg_advisory_xact_lock(hashtextextended('collection_claim:finney:71',0));

CREATE TEMP TABLE eval_995_acl ON COMMIT DROP AS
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
 poet_commit constant text:='72ed44fa16d32900b12ee345972a1f7391830255';
 terms constant text:='sha256:1655fcba4ba721aa1559c073e1430853450b1771ebf2dea7c74c5a74c4768df1';
 -- One scenario per unit, in slot order; every serving stage runs the same 200 contact-P9 units.
 units constant jsonb:='["PC9-s40000000","PC9-s40000001","PC9-s40000002","PC9-s40000003","PC9-s40000004","PC9-s40000005","PC9-s40000006","PC9-s40000007",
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
 r record; pp_scenarios jsonb; pp_models jsonb; pp_routes jsonb; pp_caps jsonb; pp_prices jsonb;
 ids text[]:=ARRAY[pp_serving_pro_nebius_p9,pp_serving_pro_coreweave_p9,pp_serving_pro_parasail_p9,pp_serving_pro_pearl_p9];
 new_list text; old_list text;
 marker text; extended text; turn_marker text; turn_extended text;
 f regprocedure; body text; attrs jsonb; expected integer; scope text;
BEGIN
 IF (SELECT count(*) FROM public.collection_evaluation_rosters WHERE batch_id IN (pp_serving_kimi_p9,pp_serving_glm_p9,pp_serving_pro_p9,pp_serving_minimax_p9))<>4
 THEN RAISE EXCEPTION 'migration 995 requires migration 993'; END IF;
 SELECT string_agg(quote_literal(v),',' ORDER BY i) INTO STRICT old_list FROM unnest(ARRAY[pp_serving_kimi_p9,pp_serving_glm_p9,pp_serving_pro_p9,pp_serving_minimax_p9]) WITH ORDINALITY t(v,i);
 SELECT string_agg(quote_literal(v),',' ORDER BY i) INTO STRICT new_list FROM unnest(ids) WITH ORDINALITY t(v,i);
 -- 993 left this tail on each evaluation function's named-batch list; this migration appends its rosters.
 marker:=quote_literal(t2)||','||old_list||')';
 extended:=quote_literal(t2)||','||old_list||','||new_list||')';
 -- 993 left this tail on the multi-turn list of collection_consume_evaluation_request_v1.
 turn_marker:=quote_literal(fl8)||','||old_list||') THEN 1 ELSE e.max_unique_requests END';
 turn_extended:=quote_literal(fl8)||','||old_list||','||new_list||') THEN 1 ELSE e.max_unique_requests END';

 -- One model per roster: one slot per unit, in the plan's unit order.
 FOR r IN SELECT * FROM (VALUES
  (pp_serving_pro_nebius_p9,'deepseek/deepseek-v4-pro-0813','nebius/fp8'),
  (pp_serving_pro_coreweave_p9,'deepseek/deepseek-v4-pro-0813','coreweave/fp8'),
  (pp_serving_pro_parasail_p9,'deepseek/deepseek-v4-pro-0813','parasail/fp8'),
  (pp_serving_pro_pearl_p9,'deepseek/deepseek-v4-pro-0813','pearl-research/fp8')
 ) AS v(batch,model,route) LOOP
  IF jsonb_array_length(units)<>200
     OR (SELECT count(DISTINCT u) FROM jsonb_array_elements_text(units) u WHERE u ~ '^PC9-s[1-9][0-9]{0,7}$')<>200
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
   THEN RAISE EXCEPTION 'extra re-pilot predicate in %',f; END IF;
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
 IF (SELECT count(*) FROM unnest(ids) v WHERE strpos(body,v)>0) NOT IN (0,4) OR strpos(body,pp_serving_minimax_p9)=0
 THEN RAISE EXCEPTION 'unexpected synthetic key scope predecessor'; END IF;
 IF strpos(body,ids[1])=0 THEN
  scope:=body;
  FOR r IN SELECT * FROM (VALUES
   (pp_serving_pro_nebius_p9,'deepseek/deepseek-v4-pro-0813'),
   (pp_serving_pro_coreweave_p9,'deepseek/deepseek-v4-pro-0813'),
   (pp_serving_pro_parasail_p9,'deepseek/deepseek-v4-pro-0813'),
   (pp_serving_pro_pearl_p9,'deepseek/deepseek-v4-pro-0813')
  ) AS v(batch,model) LOOP
   scope:=format($c$(%s)
    OR (batch_id=%L AND mode='live' AND slot BETWEEN 0 AND 199 AND scenario_id ~ '^PC9-s[1-9][0-9]{0,7}$'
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
  ('638da709031a66da05b23f390b11619c72a3d2d3e7991a0d633fc4b35197f241',
   'SN71 P-panel open-serving screen DeepSeek-V4-Pro nebius/fp8 provider-default contact-P9 canary re-pilot (2 slots, PC9-s40000000..PC9-s40000001)',2,300000),
  ('cd606ab2a0a065314de75c5fb47c1a6afdb281ac820ebea5be81cf6dfd76f548',
   'SN71 P-panel open-serving screen DeepSeek-V4-Pro nebius/fp8 provider-default contact-P9 re-pilot units 3-6 (4 slots, PC9-s40000002..PC9-s40000005)',4,600000),
  ('159cebd220417eaff297e9f5355fd09cee03cfe26f7982c31c5d0226b31563e6',
   'SN71 P-panel open-serving screen DeepSeek-V4-Pro nebius/fp8 provider-default contact-P9 re-pilot units 7-10 (4 slots, PC9-s40000006..PC9-s40000009)',4,600000),
  ('c3d7e25d41f95066c24017f35fa3a91e6739d684183ad0ab26185a6e22356a9e',
   'SN71 P-panel open-serving screen DeepSeek-V4-Pro coreweave/fp8 provider-default contact-P9 canary re-pilot (2 slots, PC9-s40000000..PC9-s40000001)',2,300000),
  ('b74b542807511befbe3f8cf573e79cdda19293ad246a044e5bf05c2844ae25f4',
   'SN71 P-panel open-serving screen DeepSeek-V4-Pro coreweave/fp8 provider-default contact-P9 re-pilot units 3-6 (4 slots, PC9-s40000002..PC9-s40000005)',4,600000),
  ('488804cc5ce366d9588bc6b99883567bed21e8173e370cd0809721317fc67679',
   'SN71 P-panel open-serving screen DeepSeek-V4-Pro coreweave/fp8 provider-default contact-P9 re-pilot units 7-10 (4 slots, PC9-s40000006..PC9-s40000009)',4,600000),
  ('6def326e384a1be0bc3e26d51988fcca65e3631d9c5f780c1da04cf2b8e3ea44',
   'SN71 P-panel open-serving screen DeepSeek-V4-Pro parasail/fp8 provider-default contact-P9 canary re-pilot (2 slots, PC9-s40000000..PC9-s40000001)',2,300000),
  ('b7d59e890c3bf79ab92f3c87249796c4d87f03fda65fbf102cb5742fbde1a9e7',
   'SN71 P-panel open-serving screen DeepSeek-V4-Pro parasail/fp8 provider-default contact-P9 re-pilot units 3-6 (4 slots, PC9-s40000002..PC9-s40000005)',4,600000),
  ('3c95704737bd2c21749e7ee9c30de9c7d484d49f0a82e528892dfff30f160978',
   'SN71 P-panel open-serving screen DeepSeek-V4-Pro parasail/fp8 provider-default contact-P9 re-pilot units 7-10 (4 slots, PC9-s40000006..PC9-s40000009)',4,600000),
  ('d23987473dc7f5740f0e46269d46531a8edb6ab5e1e2fe61bff4653cd0e6f4b3',
   'SN71 P-panel open-serving screen DeepSeek-V4-Pro pearl-research/fp8 provider-default contact-P9 canary re-pilot (2 slots, PC9-s40000000..PC9-s40000001)',2,300000),
  ('5b931bab9a95cbcf009304b7d5b04f59d90d6a31acc38b7437fd3710d3534a8d',
   'SN71 P-panel open-serving screen DeepSeek-V4-Pro pearl-research/fp8 provider-default contact-P9 re-pilot units 3-6 (4 slots, PC9-s40000002..PC9-s40000005)',4,600000),
  ('834d410ebfb5b94327d577be00824e7d7dcccb5d1c00c1a79bcbe05bdfed0d66',
   'SN71 P-panel open-serving screen DeepSeek-V4-Pro pearl-research/fp8 provider-default contact-P9 re-pilot units 7-10 (4 slots, PC9-s40000006..PC9-s40000009)',4,600000),
  ('3d0c2cc34b91afecd15493b0ad2644ec01ec3d83dbcb742c13699e31aeb51af7',
   'SN71 P-panel open-serving screen Kimi-K3.1-Pro deepinfra/bf16 provider-default contact-P9 block units 11-35 (25 slots, PC9-s40000010..PC9-s40000034)',25,3750000),
  ('97486457181c932ead98fa783b7a09df1b13d0440a68d90b396ce3ad5095bf78',
   'SN71 P-panel open-serving screen Kimi-K3.1-Pro deepinfra/bf16 provider-default contact-P9 block units 36-60 (25 slots, PC9-s40000035..PC9-s40000059)',25,3750000),
  ('37a7372903402989707832d5b3c58853208fa989fe26ef635269c71423914dd3',
   'SN71 P-panel open-serving screen Kimi-K3.1-Pro deepinfra/bf16 provider-default contact-P9 block units 61-85 (25 slots, PC9-s40000060..PC9-s40000084)',25,3750000),
  ('fd99709a97df262c562a642d9542cf6655fc732c278549266aeb738120cf3f41',
   'SN71 P-panel open-serving screen Kimi-K3.1-Pro deepinfra/bf16 provider-default contact-P9 block units 86-110 (25 slots, PC9-s40000085..PC9-s40000109)',25,3750000),
  ('3610c7036452a1a205e68ffcfe02efd8b44f5cfda39c7e8c8a48e051e40aa04e',
   'SN71 P-panel open-serving screen Kimi-K3.1-Pro deepinfra/bf16 provider-default contact-P9 block units 111-135 (25 slots, PC9-s40000110..PC9-s40000134)',25,3750000),
  ('d6e1dba3f91b145cdfeb062f1c27cb1a2fc1dd7c74a36ce935885aaa26a0f608',
   'SN71 P-panel open-serving screen Kimi-K3.1-Pro deepinfra/bf16 provider-default contact-P9 block units 136-160 (25 slots, PC9-s40000135..PC9-s40000159)',25,3750000),
  ('16c7482cf4f9feb2973a08e8dffa3394f9b4998011396f3404381210836bb2bf',
   'SN71 P-panel open-serving screen Kimi-K3.1-Pro deepinfra/bf16 provider-default contact-P9 block units 161-185 (25 slots, PC9-s40000160..PC9-s40000184)',25,3750000),
  ('6caa548bdb9be03b16bd079237e3c97812b5fe04961451158657480c847c0ba3',
   'SN71 P-panel open-serving screen Kimi-K3.1-Pro deepinfra/bf16 provider-default contact-P9 block units 186-200 (15 slots, PC9-s40000185..PC9-s40000199)',15,2250000),
  ('dda079654ec435b95f897281706d864fa4f61cfbfe697d49d31a4e8edc20bff4',
   'SN71 P-panel open-serving screen GLM-5.4 primeintellect provider-default contact-P9 block units 11-35 (25 slots, PC9-s40000010..PC9-s40000034)',25,3750000),
  ('496af67e6371fecbb4fe03960e908573ca64d5a2863ef82d73e161ffa61489d0',
   'SN71 P-panel open-serving screen GLM-5.4 primeintellect provider-default contact-P9 block units 36-60 (25 slots, PC9-s40000035..PC9-s40000059)',25,3750000),
  ('bc5e38fe1918fdbde2586099166d9f5d4123df25ba2558ba193ca2bdcec2a8ce',
   'SN71 P-panel open-serving screen GLM-5.4 primeintellect provider-default contact-P9 block units 61-85 (25 slots, PC9-s40000060..PC9-s40000084)',25,3750000),
  ('d43fae7096f25107b17a2a8e5d60eee7ec9ff3366f3f8771748806987115cb83',
   'SN71 P-panel open-serving screen GLM-5.4 primeintellect provider-default contact-P9 block units 86-110 (25 slots, PC9-s40000085..PC9-s40000109)',25,3750000),
  ('97b9adf705ff43c7d59804df945e3f38e62e1ab11e6ab42bd579dbe1b97009b9',
   'SN71 P-panel open-serving screen GLM-5.4 primeintellect provider-default contact-P9 block units 111-135 (25 slots, PC9-s40000110..PC9-s40000134)',25,3750000),
  ('c69b9a12a7014baf8a449ccec317e6f2f9d023bd2cf14ab6adcec3c70e107ec0',
   'SN71 P-panel open-serving screen GLM-5.4 primeintellect provider-default contact-P9 block units 136-160 (25 slots, PC9-s40000135..PC9-s40000159)',25,3750000),
  ('e96e6b3efa7873d8fc08ed0ed27d1940115cbaf3834c4c053cedd6ea128e1a69',
   'SN71 P-panel open-serving screen GLM-5.4 primeintellect provider-default contact-P9 block units 161-185 (25 slots, PC9-s40000160..PC9-s40000184)',25,3750000),
  ('d72fa8848fd4acd6736f9695d96957f668df497fe5a50d111db3a0cf304dd9fb',
   'SN71 P-panel open-serving screen GLM-5.4 primeintellect provider-default contact-P9 block units 186-200 (15 slots, PC9-s40000185..PC9-s40000199)',15,2250000)
 ON CONFLICT (scope_sha256) DO NOTHING;
 IF (SELECT count(*) FROM arena_ops.approved_scopes
     WHERE enabled AND (scope_sha256,purpose,slot_count,max_spend_microusd) IN (
       ('638da709031a66da05b23f390b11619c72a3d2d3e7991a0d633fc4b35197f241','SN71 P-panel open-serving screen DeepSeek-V4-Pro nebius/fp8 provider-default contact-P9 canary re-pilot (2 slots, PC9-s40000000..PC9-s40000001)',2,300000::bigint),
       ('cd606ab2a0a065314de75c5fb47c1a6afdb281ac820ebea5be81cf6dfd76f548','SN71 P-panel open-serving screen DeepSeek-V4-Pro nebius/fp8 provider-default contact-P9 re-pilot units 3-6 (4 slots, PC9-s40000002..PC9-s40000005)',4,600000::bigint),
       ('159cebd220417eaff297e9f5355fd09cee03cfe26f7982c31c5d0226b31563e6','SN71 P-panel open-serving screen DeepSeek-V4-Pro nebius/fp8 provider-default contact-P9 re-pilot units 7-10 (4 slots, PC9-s40000006..PC9-s40000009)',4,600000::bigint),
       ('c3d7e25d41f95066c24017f35fa3a91e6739d684183ad0ab26185a6e22356a9e','SN71 P-panel open-serving screen DeepSeek-V4-Pro coreweave/fp8 provider-default contact-P9 canary re-pilot (2 slots, PC9-s40000000..PC9-s40000001)',2,300000::bigint),
       ('b74b542807511befbe3f8cf573e79cdda19293ad246a044e5bf05c2844ae25f4','SN71 P-panel open-serving screen DeepSeek-V4-Pro coreweave/fp8 provider-default contact-P9 re-pilot units 3-6 (4 slots, PC9-s40000002..PC9-s40000005)',4,600000::bigint),
       ('488804cc5ce366d9588bc6b99883567bed21e8173e370cd0809721317fc67679','SN71 P-panel open-serving screen DeepSeek-V4-Pro coreweave/fp8 provider-default contact-P9 re-pilot units 7-10 (4 slots, PC9-s40000006..PC9-s40000009)',4,600000::bigint),
       ('6def326e384a1be0bc3e26d51988fcca65e3631d9c5f780c1da04cf2b8e3ea44','SN71 P-panel open-serving screen DeepSeek-V4-Pro parasail/fp8 provider-default contact-P9 canary re-pilot (2 slots, PC9-s40000000..PC9-s40000001)',2,300000::bigint),
       ('b7d59e890c3bf79ab92f3c87249796c4d87f03fda65fbf102cb5742fbde1a9e7','SN71 P-panel open-serving screen DeepSeek-V4-Pro parasail/fp8 provider-default contact-P9 re-pilot units 3-6 (4 slots, PC9-s40000002..PC9-s40000005)',4,600000::bigint),
       ('3c95704737bd2c21749e7ee9c30de9c7d484d49f0a82e528892dfff30f160978','SN71 P-panel open-serving screen DeepSeek-V4-Pro parasail/fp8 provider-default contact-P9 re-pilot units 7-10 (4 slots, PC9-s40000006..PC9-s40000009)',4,600000::bigint),
       ('d23987473dc7f5740f0e46269d46531a8edb6ab5e1e2fe61bff4653cd0e6f4b3','SN71 P-panel open-serving screen DeepSeek-V4-Pro pearl-research/fp8 provider-default contact-P9 canary re-pilot (2 slots, PC9-s40000000..PC9-s40000001)',2,300000::bigint),
       ('5b931bab9a95cbcf009304b7d5b04f59d90d6a31acc38b7437fd3710d3534a8d','SN71 P-panel open-serving screen DeepSeek-V4-Pro pearl-research/fp8 provider-default contact-P9 re-pilot units 3-6 (4 slots, PC9-s40000002..PC9-s40000005)',4,600000::bigint),
       ('834d410ebfb5b94327d577be00824e7d7dcccb5d1c00c1a79bcbe05bdfed0d66','SN71 P-panel open-serving screen DeepSeek-V4-Pro pearl-research/fp8 provider-default contact-P9 re-pilot units 7-10 (4 slots, PC9-s40000006..PC9-s40000009)',4,600000::bigint),
       ('3d0c2cc34b91afecd15493b0ad2644ec01ec3d83dbcb742c13699e31aeb51af7','SN71 P-panel open-serving screen Kimi-K3.1-Pro deepinfra/bf16 provider-default contact-P9 block units 11-35 (25 slots, PC9-s40000010..PC9-s40000034)',25,3750000::bigint),
       ('97486457181c932ead98fa783b7a09df1b13d0440a68d90b396ce3ad5095bf78','SN71 P-panel open-serving screen Kimi-K3.1-Pro deepinfra/bf16 provider-default contact-P9 block units 36-60 (25 slots, PC9-s40000035..PC9-s40000059)',25,3750000::bigint),
       ('37a7372903402989707832d5b3c58853208fa989fe26ef635269c71423914dd3','SN71 P-panel open-serving screen Kimi-K3.1-Pro deepinfra/bf16 provider-default contact-P9 block units 61-85 (25 slots, PC9-s40000060..PC9-s40000084)',25,3750000::bigint),
       ('fd99709a97df262c562a642d9542cf6655fc732c278549266aeb738120cf3f41','SN71 P-panel open-serving screen Kimi-K3.1-Pro deepinfra/bf16 provider-default contact-P9 block units 86-110 (25 slots, PC9-s40000085..PC9-s40000109)',25,3750000::bigint),
       ('3610c7036452a1a205e68ffcfe02efd8b44f5cfda39c7e8c8a48e051e40aa04e','SN71 P-panel open-serving screen Kimi-K3.1-Pro deepinfra/bf16 provider-default contact-P9 block units 111-135 (25 slots, PC9-s40000110..PC9-s40000134)',25,3750000::bigint),
       ('d6e1dba3f91b145cdfeb062f1c27cb1a2fc1dd7c74a36ce935885aaa26a0f608','SN71 P-panel open-serving screen Kimi-K3.1-Pro deepinfra/bf16 provider-default contact-P9 block units 136-160 (25 slots, PC9-s40000135..PC9-s40000159)',25,3750000::bigint),
       ('16c7482cf4f9feb2973a08e8dffa3394f9b4998011396f3404381210836bb2bf','SN71 P-panel open-serving screen Kimi-K3.1-Pro deepinfra/bf16 provider-default contact-P9 block units 161-185 (25 slots, PC9-s40000160..PC9-s40000184)',25,3750000::bigint),
       ('6caa548bdb9be03b16bd079237e3c97812b5fe04961451158657480c847c0ba3','SN71 P-panel open-serving screen Kimi-K3.1-Pro deepinfra/bf16 provider-default contact-P9 block units 186-200 (15 slots, PC9-s40000185..PC9-s40000199)',15,2250000::bigint),
       ('dda079654ec435b95f897281706d864fa4f61cfbfe697d49d31a4e8edc20bff4','SN71 P-panel open-serving screen GLM-5.4 primeintellect provider-default contact-P9 block units 11-35 (25 slots, PC9-s40000010..PC9-s40000034)',25,3750000::bigint),
       ('496af67e6371fecbb4fe03960e908573ca64d5a2863ef82d73e161ffa61489d0','SN71 P-panel open-serving screen GLM-5.4 primeintellect provider-default contact-P9 block units 36-60 (25 slots, PC9-s40000035..PC9-s40000059)',25,3750000::bigint),
       ('bc5e38fe1918fdbde2586099166d9f5d4123df25ba2558ba193ca2bdcec2a8ce','SN71 P-panel open-serving screen GLM-5.4 primeintellect provider-default contact-P9 block units 61-85 (25 slots, PC9-s40000060..PC9-s40000084)',25,3750000::bigint),
       ('d43fae7096f25107b17a2a8e5d60eee7ec9ff3366f3f8771748806987115cb83','SN71 P-panel open-serving screen GLM-5.4 primeintellect provider-default contact-P9 block units 86-110 (25 slots, PC9-s40000085..PC9-s40000109)',25,3750000::bigint),
       ('97b9adf705ff43c7d59804df945e3f38e62e1ab11e6ab42bd579dbe1b97009b9','SN71 P-panel open-serving screen GLM-5.4 primeintellect provider-default contact-P9 block units 111-135 (25 slots, PC9-s40000110..PC9-s40000134)',25,3750000::bigint),
       ('c69b9a12a7014baf8a449ccec317e6f2f9d023bd2cf14ab6adcec3c70e107ec0','SN71 P-panel open-serving screen GLM-5.4 primeintellect provider-default contact-P9 block units 136-160 (25 slots, PC9-s40000135..PC9-s40000159)',25,3750000::bigint),
       ('e96e6b3efa7873d8fc08ed0ed27d1940115cbaf3834c4c053cedd6ea128e1a69','SN71 P-panel open-serving screen GLM-5.4 primeintellect provider-default contact-P9 block units 161-185 (25 slots, PC9-s40000160..PC9-s40000184)',25,3750000::bigint),
       ('d72fa8848fd4acd6736f9695d96957f668df497fe5a50d111db3a0cf304dd9fb','SN71 P-panel open-serving screen GLM-5.4 primeintellect provider-default contact-P9 block units 186-200 (15 slots, PC9-s40000185..PC9-s40000199)',15,2250000::bigint)))
    <> 28 THEN
  RAISE EXCEPTION 'approved 995 evaluation scopes differ';
 END IF;
END $register$;

DO $restore_acl$
DECLARE state record;
BEGIN
 SELECT * INTO STRICT state FROM eval_995_acl;
 IF NOT state.had_create THEN REVOKE CREATE ON SCHEMA public FROM lab_arena_owner; END IF;
 IF (SELECT nspacl FROM pg_namespace WHERE nspname='public') IS DISTINCT FROM state.nspacl THEN
   RAISE EXCEPTION 'public schema privileges changed';
 END IF;
END $restore_acl$;
NOTIFY pgrst,'reload schema';
COMMIT;
ALTER TABLE public.collection_jobs VALIDATE CONSTRAINT collection_synthetic_key_scope;
