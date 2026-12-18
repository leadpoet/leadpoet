-- Register Kimi's third contact-P10 roster for open-serving step 1 (Poet-26B card open-serving-next-panels-2026-12-17):
-- serving_kimi_p10_r3 (Kimi K3.1 Pro, deepinfra/bf16), identical to 1007's serving_kimi_p10_r2 but for the stage name.
-- deepinfra/bf16 returned HTTP 429 to 7 of r2's jobs (slots 127 and 135-140, December 18) and to the release gate's
-- recovery probe, so r2's release reads probe_failed_review and no later slot of it can lease, as 1016 found for V4 Pro.
-- r2 retires (collection_p_panel_spec.RETIRED_STAGES; its jobs, bills and reports stay). Its ten approvals and the
-- twenty of 1002's first rosters (retired since 1007 but still enabled) are disabled, never deleted.
--
-- Approves 9 scopes on r3, 68 slots: the two-unit canary, which re-checks the route for 429s first (its units repeat
-- r2's accepted canary units; reported beside, not paired); r2's 7 interrupted units, the card's one retry on the same
-- route; and the 59 units r2 never ran (slots 141-199), in scopes of at most ten slots, released one at a time. Evaluation
-- only: no reply enters any training store, and reasoning-on outputs train nothing. Same settings as 1002 and 1007: Poet
-- commit 72ed44fa, the 200 contact-P10 units in bank order, action protocol v1, 64 requests and 8,192 output tokens per
-- reply, 150,000 micro-USD per job, one slot per unit.
--
-- The card caps step 1 at $12.00 of provider charges ($15.60 of subnet emissions), Kimi at $7.00 in settled charges.
-- The SUBNET desk releases each scope only after the live incentive and strict zero-retention checks and enforces the
-- roster caps between receipts; if the canary returns 429 again, Kimi stops as a delivery failure. Approval spends
-- nothing. Requires 993, 995, 1002, 1006, 1007, 1009 and 1016; appends to the named-batch tail 1016 left.
BEGIN;
SET LOCAL search_path=pg_catalog;
SET LOCAL lock_timeout='5s';
SET LOCAL statement_timeout='60s';
SELECT pg_advisory_xact_lock(hashtextextended('lab-arena-claim-control',0));
SELECT pg_advisory_xact_lock(hashtextextended('collection_claim:finney:71',0));

CREATE TEMP TABLE eval_1018_acl ON COMMIT DROP AS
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
 ids text[]:=ARRAY[pp_serving_kimi_p10_r3];
 new_list text; old_list text;
 marker text; extended text; turn_marker text; turn_extended text;
 f regprocedure; body text; attrs jsonb; expected integer; scope text;
BEGIN
 IF (SELECT count(*) FROM public.collection_evaluation_rosters WHERE batch_id IN (pp_serving_kimi_p9,pp_serving_glm_p9,pp_serving_pro_p9,pp_serving_minimax_p9,pp_serving_pro_nebius_p9,pp_serving_pro_coreweave_p9,pp_serving_pro_parasail_p9,pp_serving_pro_pearl_p9,pp_serving_kimi_p10,pp_serving_pro_nebius_p10,pp_serving_glm53flash_p9,pp_serving_glm53flash_p10,pp_serving_kimi_p10_r2,pp_serving_pro_nebius_p10_r2,pp_serving_glm53flash_p9_r2,pp_serving_glm53flash_inceptron_p9,pp_serving_glm53flash_inceptron_p10,pp_serving_pro_nebius_p10_r3))<>18
 THEN RAISE EXCEPTION 'migration 1018 requires migrations 993, 995, 1002, 1006, 1007, 1009 and 1016'; END IF;
 SELECT string_agg(quote_literal(v),',' ORDER BY i) INTO STRICT old_list FROM unnest(ARRAY[pp_serving_kimi_p9,pp_serving_glm_p9,pp_serving_pro_p9,pp_serving_minimax_p9,pp_serving_pro_nebius_p9,pp_serving_pro_coreweave_p9,pp_serving_pro_parasail_p9,pp_serving_pro_pearl_p9,pp_serving_kimi_p10,pp_serving_pro_nebius_p10,pp_serving_glm53flash_p9,pp_serving_glm53flash_p10,pp_serving_kimi_p10_r2,pp_serving_pro_nebius_p10_r2,pp_serving_glm53flash_p9_r2,pp_serving_glm53flash_inceptron_p9,pp_serving_glm53flash_inceptron_p10,pp_serving_pro_nebius_p10_r3]) WITH ORDINALITY t(v,i);
 SELECT string_agg(quote_literal(v),',' ORDER BY i) INTO STRICT new_list FROM unnest(ids) WITH ORDINALITY t(v,i);
 -- 1016 left this tail on each evaluation function's named-batch list; this migration appends its rosters.
 marker:=quote_literal(t2)||','||old_list||')';
 extended:=quote_literal(t2)||','||old_list||','||new_list||')';
 -- 1016 left this tail on the multi-turn list of collection_consume_evaluation_request_v1.
 turn_marker:=quote_literal(fl8)||','||old_list||') THEN 1 ELSE e.max_unique_requests END';
 turn_extended:=quote_literal(fl8)||','||old_list||','||new_list||') THEN 1 ELSE e.max_unique_requests END';

 -- One model per roster: one slot per unit, in the plan's unit order.
 FOR r IN SELECT * FROM (VALUES
  (pp_serving_kimi_p10_r3,'moonshotai/kimi-k3.1-pro','deepinfra/bf16')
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
 IF (SELECT count(*) FROM unnest(ids) v WHERE strpos(body,v)>0) NOT IN (0,1) OR strpos(body,pp_serving_pro_nebius_p10_r3)=0
 THEN RAISE EXCEPTION 'unexpected synthetic key scope predecessor'; END IF;
 IF strpos(body,ids[1])=0 THEN
  scope:=body;
  FOR r IN SELECT * FROM (VALUES
   (pp_serving_kimi_p10_r3,'moonshotai/kimi-k3.1-pro')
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

 -- Supersede 1007's Kimi r2 roster and 1002's two first rosters: disable (never delete) all 30 of their approvals.
 UPDATE arena_ops.approved_scopes SET enabled=false
  WHERE enabled AND (scope_sha256,slot_count,max_spend_microusd) IN (
    ('e3ee9c50feeb7af2d97418af16e1ac3684df33a887f0164d4bcc2dea3031a5e6',2,300000::bigint),
    ('205b65f6e10fd4a2677ad16bad4235c753993437ad36394f4b2b115484ca1454',8,1200000::bigint),
    ('3a9333cb327ec1c7c9b22a7c5612f6b828232b0c4ae4006c48a99ca8a04f5cc6',25,3750000::bigint),
    ('6910209ab64b090ea126ece4daaa6af00d21153a106dfbdd9aa07109fcba5f15',25,3750000::bigint),
    ('2df92aafc669868be7c8c5260a8e17a0854b0e57c5d45daafd7cc76c0fa85905',25,3750000::bigint),
    ('1d6e482e1e5601cccbe547c1c525263c6eb11e9280e31c4316c8f62602f64e36',25,3750000::bigint),
    ('f25f749b51d96d795624409e19218d22961fe4605a5ca563a18ba1b9f64d6695',25,3750000::bigint),
    ('0d32cc05f9b8f59bd4156aa79d3c2d5432c96f79bd8d0795302c6b07e4859c45',25,3750000::bigint),
    ('4a9cc5411fd39ba1cbd3c42dc639e76307ad11d584d683a1205317ce7a62f1cb',25,3750000::bigint),
    ('244a7d0b64733b0a3fa009c776e8282c43cb7686fc8ff14c1b23d134ef358b41',15,2250000::bigint),
    ('0a9556a9f0c2bdb1a319a063e1c8ad2ccab71a2ffa1ffa8aec3aefaa5ec12c7d',2,300000::bigint),
    ('2a9cc85d2162d290e5c6bd76daf3432db6bc78b76f31cdeb572e912b6ee72967',8,1200000::bigint),
    ('1c303abb67db8b4f5dee9b2d2372118fd68d463658a77f8aa36ea77bde80812e',25,3750000::bigint),
    ('b6a52ce8d2ca60c0ec27edb893babe670e2e2bb278146cde1703d798e6214d02',25,3750000::bigint),
    ('baaa62eca827898f47616879862a0f0ec97befb443f0ad62c6145aaa8cf8e222',25,3750000::bigint),
    ('c8106bd9deb36717cc6b64a400635cfb9f4dacab871d0d45339d07a7f2b2f4c1',25,3750000::bigint),
    ('c403e297b90618d39aac15ea09b0c9cbd1b6508555e46b8a818c680b061152fc',25,3750000::bigint),
    ('1f3bea0d7fa7a61399f7068ebc8d5b5fe53624510e02f0165406e821f4486648',25,3750000::bigint),
    ('a4885260ec92da706f6f2099b790d1f87f2c034cbedcb446397b5a82a9d61b33',25,3750000::bigint),
    ('2c90d632367577a2de37e187e1cc1a5bcb59d353130e80e3087f6af948f80a11',15,2250000::bigint),
    ('5bda2596b062095e2712c7e884baf305a072852028913d1c7802e26abd835da5',2,300000::bigint),
    ('87f92bc8dd1c05f9e08069c63d5b460045fe430ffc5210fa2dd25bd4d93f5a15',8,1200000::bigint),
    ('0b87d9af09be9a5064b33b98dc8e517dae8a3f9e09dd2abebf4fe5e476e5c753',25,3750000::bigint),
    ('850c95f1c2af7d96a2648d0ea98b1299b162f52d93d92b09d069419e197cf55b',25,3750000::bigint),
    ('3d908f90bb94c5698d3b9648ccd60203affd1c064f855033de54d418724f4d30',25,3750000::bigint),
    ('1a39e5ec6f470e36b9349e535dc0d91c889e1047a9a947860fbf72b6b77f0d58',25,3750000::bigint),
    ('8eadfedbb05857fb09be27644b8ba69fb7ad3a4e6cf0bcd7d06ac0aa09e566fb',25,3750000::bigint),
    ('e78023c740389b25f66663d043ae927b6c2d494364ca458c6b1aa86e23dff0da',25,3750000::bigint),
    ('1d9fd52a9579973c2fb1f53186a3d98125cf1e78ae398d364a95c0b861bbe56a',25,3750000::bigint),
    ('1492f4143b3b109eb6a63fd0bc5635129a58049b93bbb86dab77356176f352fd',15,2250000::bigint))
    AND (purpose LIKE 'SN71 P-panel open-serving step 1 Kimi-K3.1-Pro deepinfra/bf16 r2 %'
      OR purpose LIKE 'SN71 P-panel open-serving step 1 Kimi-K3.1-Pro deepinfra/bf16 provider-default %'
      OR purpose LIKE 'SN71 P-panel open-serving step 1 DeepSeek-V4-Pro nebius/fp8 provider-default %');
 IF (SELECT count(*) FROM arena_ops.approved_scopes WHERE NOT enabled
     AND (purpose LIKE 'SN71 P-panel open-serving step 1 Kimi-K3.1-Pro deepinfra/bf16 r2 %'
       OR purpose LIKE 'SN71 P-panel open-serving step 1 Kimi-K3.1-Pro deepinfra/bf16 provider-default %'
       OR purpose LIKE 'SN71 P-panel open-serving step 1 DeepSeek-V4-Pro nebius/fp8 provider-default %'))<>30
    OR EXISTS (SELECT FROM arena_ops.approved_scopes WHERE enabled
     AND (purpose LIKE 'SN71 P-panel open-serving step 1 Kimi-K3.1-Pro deepinfra/bf16 r2 %'
       OR purpose LIKE 'SN71 P-panel open-serving step 1 Kimi-K3.1-Pro deepinfra/bf16 provider-default %'
       OR purpose LIKE 'SN71 P-panel open-serving step 1 DeepSeek-V4-Pro nebius/fp8 provider-default %'))
 THEN RAISE EXCEPTION 'superseded step 1 approvals differ'; END IF;

 INSERT INTO arena_ops.approved_scopes(scope_sha256,purpose,slot_count,max_spend_microusd) VALUES
  ('8962c79d4b8c91c74fc9938a68670bbb47bffc5e6af63f3a7d56f8d470d8e6e5',
   'SN71 P-panel open-serving step 1 Kimi-K3.1-Pro deepinfra/bf16 r3 provider-default contact-P10 canary units 1-2 (2 slots, PC10-s40000000..PC10-s40000001)',2,300000),
  ('a0c99510a22170fbba4b1e1812befeaab676c2a5b6e2a15f2a460a6f8db21d77',
   'SN71 P-panel open-serving step 1 Kimi-K3.1-Pro deepinfra/bf16 r3 provider-default contact-P10 retry unit 128 (1 slots, PC10-s40000127..PC10-s40000127)',1,150000),
  ('f8e3b52180c6f27570e495a1c40c3a1a57e3914a1f449cf44900b0b7e2b00c69',
   'SN71 P-panel open-serving step 1 Kimi-K3.1-Pro deepinfra/bf16 r3 provider-default contact-P10 retry units 136-141 (6 slots, PC10-s40000135..PC10-s40000140)',6,900000),
  ('062323ff81f24cd69cc3d8b0bd207e0e1273c711106a22aa7a66eda095ff95ac',
   'SN71 P-panel open-serving step 1 Kimi-K3.1-Pro deepinfra/bf16 r3 provider-default contact-P10 units 142-151 (10 slots, PC10-s40000141..PC10-s40000150)',10,1500000),
  ('2938da33e7bd40d368434212a3967075b94f6368c3051b3c12c4ab6313a52f27',
   'SN71 P-panel open-serving step 1 Kimi-K3.1-Pro deepinfra/bf16 r3 provider-default contact-P10 units 152-161 (10 slots, PC10-s40000151..PC10-s40000160)',10,1500000),
  ('3d8d5a32d0d1a1e2e6169f41e57fd7f38a8268b26d4bc7407b1f3add0fdf498b',
   'SN71 P-panel open-serving step 1 Kimi-K3.1-Pro deepinfra/bf16 r3 provider-default contact-P10 units 162-171 (10 slots, PC10-s40000161..PC10-s40000170)',10,1500000),
  ('2540d0aeaada98aa8fe5399690abbfa460625127fa53c36b5c07f812649da30e',
   'SN71 P-panel open-serving step 1 Kimi-K3.1-Pro deepinfra/bf16 r3 provider-default contact-P10 units 172-181 (10 slots, PC10-s40000171..PC10-s40000180)',10,1500000),
  ('e01ccb85b9b8b60832a4a41266391145186191f823c6dc3cbcfb1bd3844693a1',
   'SN71 P-panel open-serving step 1 Kimi-K3.1-Pro deepinfra/bf16 r3 provider-default contact-P10 units 182-191 (10 slots, PC10-s40000181..PC10-s40000190)',10,1500000),
  ('0d48e1955508296e85a231ae19c71e65830bdece0c0ca5f30fb84a0a32f829ad',
   'SN71 P-panel open-serving step 1 Kimi-K3.1-Pro deepinfra/bf16 r3 provider-default contact-P10 units 192-200 (9 slots, PC10-s40000191..PC10-s40000199)',9,1350000)
 ON CONFLICT (scope_sha256) DO NOTHING;
 IF (SELECT count(*) FROM arena_ops.approved_scopes
     WHERE enabled AND (scope_sha256,purpose,slot_count,max_spend_microusd) IN (
       ('8962c79d4b8c91c74fc9938a68670bbb47bffc5e6af63f3a7d56f8d470d8e6e5','SN71 P-panel open-serving step 1 Kimi-K3.1-Pro deepinfra/bf16 r3 provider-default contact-P10 canary units 1-2 (2 slots, PC10-s40000000..PC10-s40000001)',2,300000::bigint),
       ('a0c99510a22170fbba4b1e1812befeaab676c2a5b6e2a15f2a460a6f8db21d77','SN71 P-panel open-serving step 1 Kimi-K3.1-Pro deepinfra/bf16 r3 provider-default contact-P10 retry unit 128 (1 slots, PC10-s40000127..PC10-s40000127)',1,150000::bigint),
       ('f8e3b52180c6f27570e495a1c40c3a1a57e3914a1f449cf44900b0b7e2b00c69','SN71 P-panel open-serving step 1 Kimi-K3.1-Pro deepinfra/bf16 r3 provider-default contact-P10 retry units 136-141 (6 slots, PC10-s40000135..PC10-s40000140)',6,900000::bigint),
       ('062323ff81f24cd69cc3d8b0bd207e0e1273c711106a22aa7a66eda095ff95ac','SN71 P-panel open-serving step 1 Kimi-K3.1-Pro deepinfra/bf16 r3 provider-default contact-P10 units 142-151 (10 slots, PC10-s40000141..PC10-s40000150)',10,1500000::bigint),
       ('2938da33e7bd40d368434212a3967075b94f6368c3051b3c12c4ab6313a52f27','SN71 P-panel open-serving step 1 Kimi-K3.1-Pro deepinfra/bf16 r3 provider-default contact-P10 units 152-161 (10 slots, PC10-s40000151..PC10-s40000160)',10,1500000::bigint),
       ('3d8d5a32d0d1a1e2e6169f41e57fd7f38a8268b26d4bc7407b1f3add0fdf498b','SN71 P-panel open-serving step 1 Kimi-K3.1-Pro deepinfra/bf16 r3 provider-default contact-P10 units 162-171 (10 slots, PC10-s40000161..PC10-s40000170)',10,1500000::bigint),
       ('2540d0aeaada98aa8fe5399690abbfa460625127fa53c36b5c07f812649da30e','SN71 P-panel open-serving step 1 Kimi-K3.1-Pro deepinfra/bf16 r3 provider-default contact-P10 units 172-181 (10 slots, PC10-s40000171..PC10-s40000180)',10,1500000::bigint),
       ('e01ccb85b9b8b60832a4a41266391145186191f823c6dc3cbcfb1bd3844693a1','SN71 P-panel open-serving step 1 Kimi-K3.1-Pro deepinfra/bf16 r3 provider-default contact-P10 units 182-191 (10 slots, PC10-s40000181..PC10-s40000190)',10,1500000::bigint),
       ('0d48e1955508296e85a231ae19c71e65830bdece0c0ca5f30fb84a0a32f829ad','SN71 P-panel open-serving step 1 Kimi-K3.1-Pro deepinfra/bf16 r3 provider-default contact-P10 units 192-200 (9 slots, PC10-s40000191..PC10-s40000199)',9,1350000::bigint)))
    <> 9 THEN
  RAISE EXCEPTION 'approved 1018 evaluation scopes differ';
 END IF;
END $register$;

DO $restore_acl$
DECLARE state record;
BEGIN
 SELECT * INTO STRICT state FROM eval_1018_acl;
 IF NOT state.had_create THEN REVOKE CREATE ON SCHEMA public FROM lab_arena_owner; END IF;
 IF (SELECT nspacl FROM pg_namespace WHERE nspname='public') IS DISTINCT FROM state.nspacl THEN
   RAISE EXCEPTION 'public schema privileges changed';
 END IF;
END $restore_acl$;
NOTIFY pgrst,'reload schema';
COMMIT;
ALTER TABLE public.collection_jobs VALIDATE CONSTRAINT collection_synthetic_key_scope;
