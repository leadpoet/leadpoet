-- Register the open-serving contact-P9 screen's four single-model P-panel rosters (Poet card
-- open-serving-p9-screen-2026-12-16, Poet-26B PR 1102) and approve only their ten-unit audit pilots.
-- Evaluation only: no reply enters any training store, and reasoning-on outputs train nothing. Poet commit
-- 72ed44fa, Stage 1's 200 contact-P9 unit IDs in order, action protocol v1, 64 requests and 8,192 output
-- tokens per reply, provider-default reasoning, 150,000 micro-USD per job, one slot per unit, as in 973:
--   * serving_kimi_p9: moonshotai/kimi-k3.1-pro on deepinfra/bf16 (bf16);
--   * serving_glm_p9: z-ai/glm-5.4 on primeintellect (precision unpublished; no fp8-or-better route is
--     zero-retention with structured output, and an unpublished precision goes ahead of mistral/nvfp4);
--   * serving_pro_p9: deepseek/deepseek-v4-pro-0813 on deepinfra/fp8 (fp8);
--   * serving_minimax_p9: minimax/minimax-m3 on parasail/fast (fp8).
-- Each route is in OpenRouter's strict zero-retention list with safety_retention false, status 0, with
-- structured output and token limits (December 16); the strict filter applies with no allowance.
--
-- Gavin approved testing open models with reasoning on as the serving model for contact decisions
-- ("Yes, test serving", December 16); LAB COORDINATOR bounded it to synthetic panels, zero-retention routes
-- and at most $10 of subnet emissions. The card caps the screen at $3.85 of provider charges; the pilot
-- caps each roster at $0.30 of settled charges ($1.20 in all), which the SUBNET desk enforces between receipts.
--
-- Admits twelve queue-priority scope digests, three per roster: the canary (slots 0-1, which the canary
-- gate runs first), then units 3-6 (slots 2-5) and units 7-10 (slots 6-9), 40 slots and 6,000,000 micro-USD
-- of caps in all. Approval spends nothing. Slots 10-199 stay unapproved until the grader audit is marked
-- Checked on the card. Requires 9ab6d22e (991).
BEGIN;
SET LOCAL search_path=pg_catalog;
SET LOCAL lock_timeout='5s';
SET LOCAL statement_timeout='60s';
SELECT pg_advisory_xact_lock(hashtextextended('lab-arena-claim-control',0));
SELECT pg_advisory_xact_lock(hashtextextended('collection_claim:finney:71',0));

CREATE TEMP TABLE eval_992_acl ON COMMIT DROP AS
 SELECT nspacl,has_schema_privilege('lab_arena_owner','public','CREATE') AS had_create
 FROM pg_namespace WHERE nspname='public';
GRANT CREATE ON SCHEMA public TO lab_arena_owner;

DO $register$
DECLARE
 fl8 constant text:='pool-fd7c1714db0a7f2fdc81ecbbaa4e0a78320b35205ad58234395d5fcd5543bceb';
 t1 constant text:='pool-19bc4d2455ac432bc0ba0c2d267a68ce08c7410465cc1d47483b3db954d2e384';
 t2 constant text:='pool-7b62bb0bad4f3963ca8c75bda46d27476010582c84374d8b6fdda78edbe669b4';
 mc8 constant text:='pool-9ab6d22e6430cd5a16ef6163479ab7bede151f1bc17e8a02864bcc849e50563b';
 pp_serving_kimi_p9 constant text:='pool-e4741475a1c80069be0ae0767dd835b458b4683feab1feadbecef3f1bcf75d90';
 pp_serving_glm_p9 constant text:='pool-498df1f749e0c57dd7205d1ca4e50de43e41d0f90338b794c2a3835d709b3bb7';
 pp_serving_pro_p9 constant text:='pool-6ef1ab8dc639fb9d9049125484f25141598989e4215042b69ce97920b47d15bc';
 pp_serving_minimax_p9 constant text:='pool-5018aba61b46cca181699b536bbb60b81eae91a30916cd078e553ed0df5a2683';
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
 ids text[]:=ARRAY[pp_serving_kimi_p9,pp_serving_glm_p9,pp_serving_pro_p9,pp_serving_minimax_p9];
 new_list text;
 marker text; extended text; turn_marker text; turn_extended text;
 f regprocedure; body text; attrs jsonb; expected integer; scope text;
BEGIN
 IF NOT EXISTS (SELECT FROM public.collection_evaluation_rosters WHERE batch_id=mc8)
 THEN RAISE EXCEPTION 'migration 992 requires migration 991'; END IF;
 SELECT string_agg(quote_literal(v),',' ORDER BY i) INTO STRICT new_list FROM unnest(ids) WITH ORDINALITY t(v,i);
 -- 977 left this tail on each evaluation function's named-batch list; this migration appends its rosters.
 marker:=quote_literal(fl8)||','||quote_literal(t1)||','||quote_literal(t2)||')';
 extended:=quote_literal(fl8)||','||quote_literal(t1)||','||quote_literal(t2)||','||new_list||')';
 -- 973 left this tail on the multi-turn list of collection_consume_evaluation_request_v1.
 turn_marker:=quote_literal(fl8)||') THEN 1 ELSE e.max_unique_requests END';
 turn_extended:=quote_literal(fl8)||','||new_list||') THEN 1 ELSE e.max_unique_requests END';

 -- One model per roster: one slot per unit, in the plan's unit order.
 FOR r IN SELECT * FROM (VALUES
  (pp_serving_kimi_p9,'moonshotai/kimi-k3.1-pro','deepinfra/bf16'),
  (pp_serving_glm_p9,'z-ai/glm-5.4','primeintellect'),
  (pp_serving_pro_p9,'deepseek/deepseek-v4-pro-0813','deepinfra/fp8'),
  (pp_serving_minimax_p9,'minimax/minimax-m3','parasail/fast')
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
   THEN RAISE EXCEPTION 'extra serving predicate in %',f; END IF;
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
 IF (SELECT count(*) FROM unnest(ids) v WHERE strpos(body,v)>0) NOT IN (0,4) OR strpos(body,mc8)=0
 THEN RAISE EXCEPTION 'unexpected synthetic key scope predecessor'; END IF;
 IF strpos(body,ids[1])=0 THEN
  scope:=body;
  FOR r IN SELECT * FROM (VALUES
   (pp_serving_kimi_p9,'moonshotai/kimi-k3.1-pro'),
   (pp_serving_glm_p9,'z-ai/glm-5.4'),
   (pp_serving_pro_p9,'deepseek/deepseek-v4-pro-0813'),
   (pp_serving_minimax_p9,'minimax/minimax-m3')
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
  ('afa43d972deec4b4a2c54318e6d0aa3f09ac441629151615fc982ad3d742f9e1',
   'SN71 P-panel open-serving screen Kimi-K3.1-Pro deepinfra/bf16 (bf16) provider-default contact-P9 canary (2 slots, PC9-s40000000..PC9-s40000001)',2,300000),
  ('f7c09eff2cc1bfacf20f0029640a329ba7a7e72e31c3d0dcb3a3815d4618a53c',
   'SN71 P-panel open-serving screen Kimi-K3.1-Pro deepinfra/bf16 (bf16) provider-default contact-P9 units 3-6 (4 slots, PC9-s40000002..PC9-s40000005)',4,600000),
  ('2fe251a300ca22e9ed508b3f0192646b0243885c4a1198223322e355518b4f53',
   'SN71 P-panel open-serving screen Kimi-K3.1-Pro deepinfra/bf16 (bf16) provider-default contact-P9 units 7-10 (4 slots, PC9-s40000006..PC9-s40000009)',4,600000),
  ('803beac446e5a855475ce1b21a75a6f0b0ea27d11c2db1b9275ecc7db5d24fb2',
   'SN71 P-panel open-serving screen GLM-5.4 primeintellect (precision unpublished) provider-default contact-P9 canary (2 slots, PC9-s40000000..PC9-s40000001)',2,300000),
  ('bea4eea99c86f144e7e229fda8627563f1cf1deb6e3c4fbedd4c2e72a5f7bf80',
   'SN71 P-panel open-serving screen GLM-5.4 primeintellect (precision unpublished) provider-default contact-P9 units 3-6 (4 slots, PC9-s40000002..PC9-s40000005)',4,600000),
  ('5e4519d9239d296313e4a312683af6f798c8107907912c496765ccaeb84ccb35',
   'SN71 P-panel open-serving screen GLM-5.4 primeintellect (precision unpublished) provider-default contact-P9 units 7-10 (4 slots, PC9-s40000006..PC9-s40000009)',4,600000),
  ('fd4ef96be1e812a2aa6481d440a777e8b1467bf9c8fdd8da80b0b224d19cf347',
   'SN71 P-panel open-serving screen DeepSeek-V4-Pro deepinfra/fp8 (fp8) provider-default contact-P9 canary (2 slots, PC9-s40000000..PC9-s40000001)',2,300000),
  ('6aa1419edad898e6591f260e45665518a03eec977fba3dce12aeddde59bfa810',
   'SN71 P-panel open-serving screen DeepSeek-V4-Pro deepinfra/fp8 (fp8) provider-default contact-P9 units 3-6 (4 slots, PC9-s40000002..PC9-s40000005)',4,600000),
  ('e53eaba5c3a01c64e32dbf20351f4e2c6d4d128642a7a7896ad1f68cfc4c51c1',
   'SN71 P-panel open-serving screen DeepSeek-V4-Pro deepinfra/fp8 (fp8) provider-default contact-P9 units 7-10 (4 slots, PC9-s40000006..PC9-s40000009)',4,600000),
  ('2e89b7c7041f4deb69256fae2653e969f3a166adefe58edbd72c19acd75141f5',
   'SN71 P-panel open-serving screen MiniMax-M3 parasail/fast (fp8) provider-default contact-P9 canary (2 slots, PC9-s40000000..PC9-s40000001)',2,300000),
  ('f498def761a1f4f822d013270472999bb6a9b84126a8d89f5cff005ec1c0d788',
   'SN71 P-panel open-serving screen MiniMax-M3 parasail/fast (fp8) provider-default contact-P9 units 3-6 (4 slots, PC9-s40000002..PC9-s40000005)',4,600000),
  ('27c47b0737a665c2b1871fe5632c2299dc5b2114f2677fa375ee0061ad353ae0',
   'SN71 P-panel open-serving screen MiniMax-M3 parasail/fast (fp8) provider-default contact-P9 units 7-10 (4 slots, PC9-s40000006..PC9-s40000009)',4,600000)
 ON CONFLICT (scope_sha256) DO NOTHING;
 IF (SELECT count(*) FROM arena_ops.approved_scopes
     WHERE enabled AND (scope_sha256,purpose,slot_count,max_spend_microusd) IN (
       ('afa43d972deec4b4a2c54318e6d0aa3f09ac441629151615fc982ad3d742f9e1','SN71 P-panel open-serving screen Kimi-K3.1-Pro deepinfra/bf16 (bf16) provider-default contact-P9 canary (2 slots, PC9-s40000000..PC9-s40000001)',2,300000::bigint),
       ('f7c09eff2cc1bfacf20f0029640a329ba7a7e72e31c3d0dcb3a3815d4618a53c','SN71 P-panel open-serving screen Kimi-K3.1-Pro deepinfra/bf16 (bf16) provider-default contact-P9 units 3-6 (4 slots, PC9-s40000002..PC9-s40000005)',4,600000::bigint),
       ('2fe251a300ca22e9ed508b3f0192646b0243885c4a1198223322e355518b4f53','SN71 P-panel open-serving screen Kimi-K3.1-Pro deepinfra/bf16 (bf16) provider-default contact-P9 units 7-10 (4 slots, PC9-s40000006..PC9-s40000009)',4,600000::bigint),
       ('803beac446e5a855475ce1b21a75a6f0b0ea27d11c2db1b9275ecc7db5d24fb2','SN71 P-panel open-serving screen GLM-5.4 primeintellect (precision unpublished) provider-default contact-P9 canary (2 slots, PC9-s40000000..PC9-s40000001)',2,300000::bigint),
       ('bea4eea99c86f144e7e229fda8627563f1cf1deb6e3c4fbedd4c2e72a5f7bf80','SN71 P-panel open-serving screen GLM-5.4 primeintellect (precision unpublished) provider-default contact-P9 units 3-6 (4 slots, PC9-s40000002..PC9-s40000005)',4,600000::bigint),
       ('5e4519d9239d296313e4a312683af6f798c8107907912c496765ccaeb84ccb35','SN71 P-panel open-serving screen GLM-5.4 primeintellect (precision unpublished) provider-default contact-P9 units 7-10 (4 slots, PC9-s40000006..PC9-s40000009)',4,600000::bigint),
       ('fd4ef96be1e812a2aa6481d440a777e8b1467bf9c8fdd8da80b0b224d19cf347','SN71 P-panel open-serving screen DeepSeek-V4-Pro deepinfra/fp8 (fp8) provider-default contact-P9 canary (2 slots, PC9-s40000000..PC9-s40000001)',2,300000::bigint),
       ('6aa1419edad898e6591f260e45665518a03eec977fba3dce12aeddde59bfa810','SN71 P-panel open-serving screen DeepSeek-V4-Pro deepinfra/fp8 (fp8) provider-default contact-P9 units 3-6 (4 slots, PC9-s40000002..PC9-s40000005)',4,600000::bigint),
       ('e53eaba5c3a01c64e32dbf20351f4e2c6d4d128642a7a7896ad1f68cfc4c51c1','SN71 P-panel open-serving screen DeepSeek-V4-Pro deepinfra/fp8 (fp8) provider-default contact-P9 units 7-10 (4 slots, PC9-s40000006..PC9-s40000009)',4,600000::bigint),
       ('2e89b7c7041f4deb69256fae2653e969f3a166adefe58edbd72c19acd75141f5','SN71 P-panel open-serving screen MiniMax-M3 parasail/fast (fp8) provider-default contact-P9 canary (2 slots, PC9-s40000000..PC9-s40000001)',2,300000::bigint),
       ('f498def761a1f4f822d013270472999bb6a9b84126a8d89f5cff005ec1c0d788','SN71 P-panel open-serving screen MiniMax-M3 parasail/fast (fp8) provider-default contact-P9 units 3-6 (4 slots, PC9-s40000002..PC9-s40000005)',4,600000::bigint),
       ('27c47b0737a665c2b1871fe5632c2299dc5b2114f2677fa375ee0061ad353ae0','SN71 P-panel open-serving screen MiniMax-M3 parasail/fast (fp8) provider-default contact-P9 units 7-10 (4 slots, PC9-s40000006..PC9-s40000009)',4,600000::bigint)))
    <> 12 THEN
  RAISE EXCEPTION 'approved 992 evaluation scopes differ';
 END IF;
END $register$;

DO $restore_acl$
DECLARE state record;
BEGIN
 SELECT * INTO STRICT state FROM eval_992_acl;
 IF NOT state.had_create THEN REVOKE CREATE ON SCHEMA public FROM lab_arena_owner; END IF;
 IF (SELECT nspacl FROM pg_namespace WHERE nspname='public') IS DISTINCT FROM state.nspacl THEN
   RAISE EXCEPTION 'public schema privileges changed';
 END IF;
END $restore_acl$;
NOTIFY pgrst,'reload schema';
COMMIT;
ALTER TABLE public.collection_jobs VALIDATE CONSTRAINT collection_synthetic_key_scope;
