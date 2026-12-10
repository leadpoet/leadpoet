-- Register six evaluation_chat_v1 email RL draft rosters, one model per roster, on the
-- synthetic briefs of Poet-26B node/email_rl_briefs.py (commit 36e6e911, PR 131). Prompts stay
-- private; lab_arena/email_rl_requests.json pins every frozen request hash.
--   * anchors block (600 briefs, ER-s1..600): Inkling-2-Mini (primeintellect/flex, reasoning off),
--     Kimi-K3.1-Pro (deepinfra/bf16), Mistral-Large-4 (mistral/zdr, in place of z-ai/glm-5.3,
--     which has no strict-ZDR evaluation route) and DeepSeek-V4.1-Flash (particle-ai/us/flex);
--   * closed_eval block (200 validation and test briefs, ER-s401..600): GPT-6 Luna and GPT-6.2
--     Sol (azure), evaluation only.
-- 50,000 micro-USD per job, 1.30x verified actual cost. Slot 0 is Poet's canary brief for the
-- cell and slot 1 the next brief, so each cell settles its own two canaries first. Allows
-- single-turn evaluation rosters of 200 and 600 slots and admits the twelve reviewed
-- queue-priority scope digests. Requires migration 910.
BEGIN;
SET LOCAL search_path=pg_catalog;
SET LOCAL lock_timeout='5s';
SET LOCAL statement_timeout='60s';
SELECT pg_advisory_xact_lock(hashtextextended('lab-arena-claim-control',0));
SELECT pg_advisory_xact_lock(hashtextextended('collection_claim:finney:71',0));

CREATE TEMP TABLE eval_911_acl ON COMMIT DROP AS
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

 email_mini constant text:='pool-05fada4d3bb1c354c2da553c52fbecd9934ef6dc89f8b07a0f599fb49e55b648';
 email_kimi constant text:='pool-7c66c7cfc67336663eb7595e9ed78bc7fa06423b1b76293692bdb21c038995d8';
 email_mistral constant text:='pool-e7594d5dae8e3b3bb106d9de79a4ee2ed9eb872ea3e9000b2168b2d781be0be8';
 email_flash constant text:='pool-2340ce2dc85676ef5b665576145191d9221e50657a4d8feed55425fe12d9ac8a';
 email_luna constant text:='pool-50646742adb42306a426d1dbc008bfe72f036f59b9c9e9a35cd5fca8a6070721';
 email_sol constant text:='pool-3b82e91511b113d6ff9db044f4884881830ea486571969be08ba820db07d7bb9';
 email_commit constant text:='36e6e911e62a3c00d07ad411f32ea8cbd111b7d1';
 terms constant text:='sha256:1655fcba4ba721aa1559c073e1430853450b1771ebf2dea7c74c5a74c4768df1';
 mini constant text:='thinkingmachines/inkling-2-mini';
 kimi constant text:='moonshotai/kimi-k3.1-pro';
 mistral constant text:='mistralai/mistral-large-4-0';
 flash constant text:='deepseek/deepseek-v4.1-flash-1017';
 luna constant text:='openai/gpt-6-luna';
 sol constant text:='openai/gpt-6.2-sol';
 cell record; cell_scenarios jsonb; cell_models jsonb; cell_routes jsonb; cell_caps jsonb; cell_prices jsonb;
 known text:=quote_literal(original)||','||quote_literal(public_v2)||','||quote_literal(bounded_v3)||','||quote_literal(gate0)||','||quote_literal(icp_frontier)||','||quote_literal(gtm_gate0)||','||quote_literal(gtm_sonnet_full)||','||quote_literal(gate0_v2)||','||quote_literal(gtm_gate0_v2)||','||quote_literal(gtm_sonnet_v2)||','||quote_literal(gate0_v3)||','||quote_literal(ranked_sol_sonnet)||','||quote_literal(gtm_sol_sonnet)||','||quote_literal(gtm_open27b)||','||quote_literal(submit_checks)||','||quote_literal(gate0_v4)||','||quote_literal(ranked_open27b)||','||quote_literal(gtm_kimi_mistral)||','||quote_literal(gate0_v5)||','||quote_literal(ranked_qwen_sol)||','||quote_literal(gtm_opus_sol)||','||quote_literal(ranked_mini_qwen)||','||quote_literal(gtm_nemotron_flash)||','||quote_literal(gtm_small_mini)||','||quote_literal(ranked_mini_qwen_v2)||','||quote_literal(ranked_kimi_flash)||','||quote_literal(ranked_small_nemotron)||','||quote_literal(icp_open_qk)||','||quote_literal(icp_small_flash)||','||quote_literal(ranked_mini_qwen_v3)||','||quote_literal(ranked_kimi_flash_v2)||','||quote_literal(ranked_small_nemotron_v2)||','||quote_literal(submit_checks_v2)||','||quote_literal(ranked_mini_qwen_v4)||','||quote_literal(ranked_kimi_flash_v3)||','||quote_literal(ranked_small_nemotron_v3)||','||quote_literal(gtm_mini_luna)||','||quote_literal(gtm_mini_off_luna)||','||quote_literal(submit_checks_v3)||','||quote_literal(ranked_mini_qwen_v5)||','||quote_literal(icp_mini_luna)||','||quote_literal(ranked_mini_luna)||','||quote_literal(qwen_submit_checks)||','||quote_literal(p_panel_price_check);
 marker text:=known||')';
 extended text:=known||','||quote_literal(email_mini)||','||quote_literal(email_kimi)||','||quote_literal(email_mistral)||','||quote_literal(email_flash)||','||quote_literal(email_luna)||','||quote_literal(email_sol)||')';
 claim_fn regprocedure:='public.collection_governed_claim_v1(uuid,text,text,text,text,jsonb,jsonb,jsonb,jsonb,text,text,bigint,jsonb)'::regprocedure;
 dispatch_fn regprocedure:='public.collection_dispatch_vault_reservation_v1(uuid,text,text,text,text,text,text,text,bigint,uuid)'::regprocedure;
 consume_fn regprocedure:='public.collection_consume_evaluation_request_v1(uuid,text,text,text,text,text,text,text,bigint,uuid,text,text,text,text)'::regprocedure;
 guard_fn regprocedure:='public.collection_evaluation_job_guard_v1()'::regprocedure;
 f regprocedure; body text; attrs jsonb; expected integer; old_text text; new_text text;
 old_dispatch text; new_dispatch text;
BEGIN
 IF NOT EXISTS (SELECT FROM public.collection_evaluation_rosters WHERE batch_id=p_panel_price_check)
 THEN RAISE EXCEPTION 'migration 911 requires migration 910'; END IF;

 FOR cell IN SELECT * FROM (VALUES
  (email_mini,mini,'primeintellect/flex',1,600,194),
  (email_kimi,kimi,'deepinfra/bf16',1,600,538),
  (email_mistral,mistral,'mistral/zdr',1,600,118),
  (email_flash,flash,'particle-ai/us/flex',1,600,35),
  (email_luna,luna,'azure',401,200,571),
  (email_sol,sol,'azure',401,200,491)
 ) AS cells(batch,model,route,base,briefs,canary) LOOP
  SELECT jsonb_agg('ER-s'||(CASE WHEN slot=0 THEN cell.canary ELSE cell.base+slot-1+(CASE WHEN cell.base+slot-1>=cell.canary THEN 1 ELSE 0 END) END)::text ORDER BY slot),
         jsonb_agg(cell.model ORDER BY slot)
  INTO cell_scenarios,cell_models FROM generate_series(0,cell.briefs-1) slots(slot);
  cell_routes:=jsonb_build_object(cell.model,cell.route);
  cell_caps:=jsonb_build_object(cell.model,50000);
  cell_prices:=jsonb_build_object(cell.model,0);

  INSERT INTO public.collection_evaluation_rosters(batch_id,namespace,purpose,route_map,slot_caps,canary_slots,max_unique_requests)
  VALUES(cell.batch,'evaluation','evaluation_chat_v1',cell_routes,cell_caps,ARRAY[0,1],64) ON CONFLICT (batch_id) DO NOTHING;
  IF NOT EXISTS (SELECT FROM public.collection_evaluation_rosters r WHERE r.batch_id=cell.batch
     AND (r.namespace,r.purpose,r.route_map,r.slot_caps,r.canary_slots,r.max_unique_requests)=
         ('evaluation','evaluation_chat_v1',cell_routes,cell_caps,ARRAY[0,1],64))
  THEN RAISE EXCEPTION 'email rl evaluation roster conflict for %',cell.batch; END IF;

  INSERT INTO public.collection_batches(batch_id,mode,harness_commit,scenario_ids,models,prices,budgets,experiment_terms_hash)
  VALUES(cell.batch,'live',email_commit,cell_scenarios,cell_models,cell_prices,cell_caps,terms) ON CONFLICT (batch_id) DO NOTHING;
  IF NOT EXISTS (SELECT FROM public.collection_batches r WHERE r.batch_id=cell.batch
     AND (r.mode,r.harness_commit,r.scenario_ids,r.models,r.prices,r.budgets,r.experiment_terms_hash)=
         ('live',email_commit,cell_scenarios,cell_models,cell_prices,cell_caps,terms))
  THEN RAISE EXCEPTION 'email rl batch conflict for %',cell.batch; END IF;
 END LOOP;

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
     OR strpos(body,email_mini)>0
     OR strpos(body,email_kimi)>0
     OR strpos(body,email_mistral)>0
     OR strpos(body,email_flash)>0
     OR strpos(body,email_luna)>0
     OR strpos(body,email_sol)>0
   THEN RAISE EXCEPTION 'unexpected evaluation predicates in %',f; END IF;
  EXECUTE replace(body,marker,extended);
  IF (SELECT to_jsonb(p)-'prosrc' FROM pg_proc p WHERE p.oid=f) IS DISTINCT FROM attrs
   THEN RAISE EXCEPTION 'evaluation function privileges changed in %',f; END IF;
 END LOOP;

 -- Email RL rosters are single-turn and hold 200 or 600 slots.
 FOR f,old_text,new_text,expected IN SELECT * FROM (VALUES
  (guard_fn,'total NOT IN (72,80,96,160)','total NOT IN (72,80,96,160,200,600)',1),
  (consume_fn,'total NOT IN (72,80,96,160)','total NOT IN (72,80,96,160,200,600)',1),
  (consume_fn,'CASE WHEN total IN (96,160) THEN 1','CASE WHEN total IN (96,160,200,600) THEN 1',1)
 ) AS sizes(fn,o,n,c) LOOP
  SELECT pg_get_functiondef(p.oid),to_jsonb(p)-'prosrc' INTO STRICT body,attrs
  FROM pg_proc p WHERE p.oid=f AND p.proowner='lab_arena_owner'::regrole;
  IF strpos(body,new_text)>0 AND strpos(replace(body,new_text,''),old_text)=0 THEN CONTINUE; END IF;
  IF cardinality(string_to_array(body,old_text))<>expected+1 THEN
   RAISE EXCEPTION 'unexpected evaluation roster sizes in %',f;
  END IF;
  EXECUTE replace(body,old_text,new_text);
  IF (SELECT to_jsonb(p)-'prosrc' FROM pg_proc p WHERE p.oid=f) IS DISTINCT FROM attrs
   THEN RAISE EXCEPTION 'evaluation function privileges changed in %',f; END IF;
 END LOOP;

 SELECT pg_get_functiondef(p.oid),to_jsonb(p)-'prosrc' INTO STRICT body,attrs
 FROM pg_proc p WHERE p.oid=dispatch_fn AND p.proowner='lab_arena_owner'::regrole;
 old_dispatch:=format('(p_model=%L AND p_route=''primeintellect/flex'' AND j.batch_id NOT IN (%L,%L,%L,%L,%L,%L,%L,%L,%L,%L,%L,%L,%L,%L,%L,%L,%L,%L,%L,%L,%L,%L,%L))',mini,gate0,gtm_gate0,gtm_sonnet_full,gate0_v2,gtm_gate0_v2,gtm_sonnet_v2,gate0_v3,submit_checks,gate0_v4,gate0_v5,ranked_mini_qwen,gtm_small_mini,ranked_mini_qwen_v2,ranked_mini_qwen_v3,submit_checks_v2,ranked_mini_qwen_v4,gtm_mini_luna,gtm_mini_off_luna,submit_checks_v3,ranked_mini_qwen_v5,icp_mini_luna,ranked_mini_luna,p_panel_price_check);
 new_dispatch:=format('(p_model=%L AND p_route=''primeintellect/flex'' AND j.batch_id NOT IN (%L,%L,%L,%L,%L,%L,%L,%L,%L,%L,%L,%L,%L,%L,%L,%L,%L,%L,%L,%L,%L,%L,%L,%L))',mini,gate0,gtm_gate0,gtm_sonnet_full,gate0_v2,gtm_gate0_v2,gtm_sonnet_v2,gate0_v3,submit_checks,gate0_v4,gate0_v5,ranked_mini_qwen,gtm_small_mini,ranked_mini_qwen_v2,ranked_mini_qwen_v3,submit_checks_v2,ranked_mini_qwen_v4,gtm_mini_luna,gtm_mini_off_luna,submit_checks_v3,ranked_mini_qwen_v5,icp_mini_luna,ranked_mini_luna,p_panel_price_check,email_mini);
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
 IF strpos(body,email_mini)=0 THEN
  IF strpos(body,p_panel_price_check)=0 THEN RAISE EXCEPTION 'unexpected synthetic key scope predecessor'; END IF;
  ALTER TABLE public.collection_jobs DROP CONSTRAINT collection_synthetic_key_scope;
  EXECUTE format($c$ALTER TABLE public.collection_jobs ADD CONSTRAINT collection_synthetic_key_scope CHECK ((%s)

    OR (batch_id=%L AND mode='live' AND slot BETWEEN 0 AND 599
        AND scenario_id='ER-s'||(CASE WHEN slot=0 THEN 194 ELSE 1+slot-1+(CASE WHEN 1+slot-1>=194 THEN 1 ELSE 0 END) END)::text
        AND model=%L AND budget_microusd=50000
        AND deepline_key_id IS NULL AND reward_rate_bps IS NOT DISTINCT FROM 13000)
    OR (batch_id=%L AND mode='live' AND slot BETWEEN 0 AND 599
        AND scenario_id='ER-s'||(CASE WHEN slot=0 THEN 538 ELSE 1+slot-1+(CASE WHEN 1+slot-1>=538 THEN 1 ELSE 0 END) END)::text
        AND model=%L AND budget_microusd=50000
        AND deepline_key_id IS NULL AND reward_rate_bps IS NOT DISTINCT FROM 13000)
    OR (batch_id=%L AND mode='live' AND slot BETWEEN 0 AND 599
        AND scenario_id='ER-s'||(CASE WHEN slot=0 THEN 118 ELSE 1+slot-1+(CASE WHEN 1+slot-1>=118 THEN 1 ELSE 0 END) END)::text
        AND model=%L AND budget_microusd=50000
        AND deepline_key_id IS NULL AND reward_rate_bps IS NOT DISTINCT FROM 13000)
    OR (batch_id=%L AND mode='live' AND slot BETWEEN 0 AND 599
        AND scenario_id='ER-s'||(CASE WHEN slot=0 THEN 35 ELSE 1+slot-1+(CASE WHEN 1+slot-1>=35 THEN 1 ELSE 0 END) END)::text
        AND model=%L AND budget_microusd=50000
        AND deepline_key_id IS NULL AND reward_rate_bps IS NOT DISTINCT FROM 13000)
    OR (batch_id=%L AND mode='live' AND slot BETWEEN 0 AND 199
        AND scenario_id='ER-s'||(CASE WHEN slot=0 THEN 571 ELSE 401+slot-1+(CASE WHEN 401+slot-1>=571 THEN 1 ELSE 0 END) END)::text
        AND model=%L AND budget_microusd=50000
        AND deepline_key_id IS NULL AND reward_rate_bps IS NOT DISTINCT FROM 13000)
    OR (batch_id=%L AND mode='live' AND slot BETWEEN 0 AND 199
        AND scenario_id='ER-s'||(CASE WHEN slot=0 THEN 491 ELSE 401+slot-1+(CASE WHEN 401+slot-1>=491 THEN 1 ELSE 0 END) END)::text
        AND model=%L AND budget_microusd=50000
        AND deepline_key_id IS NULL AND reward_rate_bps IS NOT DISTINCT FROM 13000)) NOT VALID$c$,
    body,email_mini,mini,email_kimi,kimi,email_mistral,mistral,email_flash,flash,email_luna,luna,email_sol,sol);
 END IF;

 IF to_regclass('arena_ops.approved_scopes') IS NOT NULL THEN
  INSERT INTO arena_ops.approved_scopes(scope_sha256,purpose,slot_count,max_spend_microusd) VALUES
   ('9837fec083ee95a07f12907c1a8e0f78b158bfd7b73c682a24664e65995f0678',
    'SN71 Email RL untuned Inkling-2-Mini (reasoning off) canary (2 slots: ER-s194, then ER-s1)',2,100000),
   ('52586a45489134665a285046aab668b81846e9e3c2b9bca39e8fdf12e0ec3d5d',
    'SN71 Email RL untuned Inkling-2-Mini (reasoning off) remainder (598 slots)',598,29900000),
   ('b531ced0dda5876ca513174f6476f238d9cd56bb96a23b0419b03934333217ed',
    'SN71 Email RL Kimi-K3.1-Pro anchor canary (2 slots: ER-s538, then ER-s1)',2,100000),
   ('75aafa1ef6f0aa0dc61e4e11174b94b027cc7665662ecf53c512c622d1b2f52b',
    'SN71 Email RL Kimi-K3.1-Pro anchor remainder (598 slots)',598,29900000),
   ('10db0db10cf9c07c0c341e6438bba5710bc2553f07a955ed0f1add59da048df8',
    'SN71 Email RL Mistral-Large-4 anchor (for GLM-5.3) canary (2 slots: ER-s118, then ER-s1)',2,100000),
   ('33ac461a175cbd977d68ecddf5af87f1d140f99873f1bd011eed1ed85938f887',
    'SN71 Email RL Mistral-Large-4 anchor (for GLM-5.3) remainder (598 slots)',598,29900000),
   ('13e8c61325fc8df36b4966c1baa00cb1b08f4a59efe7aea33df3d107c6d4d47b',
    'SN71 Email RL DeepSeek-V4.1-Flash anchor canary (2 slots: ER-s35, then ER-s1)',2,100000),
   ('32bac156e48c84bdabeafd4419eaf975ec820e1cefebf0abcfb331500c4b0114',
    'SN71 Email RL DeepSeek-V4.1-Flash anchor remainder (598 slots)',598,29900000),
   ('385f5b02c7d554c52e39fe582c4d3ea3832c4395fba9259a8d7923bfeaca8939',
    'SN71 Email RL GPT-6 Luna evaluation-only canary (2 slots: ER-s571, then ER-s401)',2,100000),
   ('0f2ad605e49efa0446cd7051fa234d3c0e5448bbf897c8930d034e7dd434527b',
    'SN71 Email RL GPT-6 Luna evaluation-only remainder (198 slots)',198,9900000),
   ('29432fe170191253b97c149cde0bd87291edc95731c37a152dfdad472824dc90',
    'SN71 Email RL GPT-6.2 Sol evaluation-only canary (2 slots: ER-s491, then ER-s401)',2,100000),
   ('58035b51acefe6e02707a53c6f2a46ebea1c17069bb634f86efa9002c85ec648',
    'SN71 Email RL GPT-6.2 Sol evaluation-only remainder (198 slots)',198,9900000)
  ON CONFLICT (scope_sha256) DO NOTHING;

  IF (SELECT count(*) FROM arena_ops.approved_scopes
      WHERE enabled AND (scope_sha256,slot_count,max_spend_microusd) IN (
        ('9837fec083ee95a07f12907c1a8e0f78b158bfd7b73c682a24664e65995f0678',2,100000::bigint),
        ('52586a45489134665a285046aab668b81846e9e3c2b9bca39e8fdf12e0ec3d5d',598,29900000::bigint),
        ('b531ced0dda5876ca513174f6476f238d9cd56bb96a23b0419b03934333217ed',2,100000::bigint),
        ('75aafa1ef6f0aa0dc61e4e11174b94b027cc7665662ecf53c512c622d1b2f52b',598,29900000::bigint),
        ('10db0db10cf9c07c0c341e6438bba5710bc2553f07a955ed0f1add59da048df8',2,100000::bigint),
        ('33ac461a175cbd977d68ecddf5af87f1d140f99873f1bd011eed1ed85938f887',598,29900000::bigint),
        ('13e8c61325fc8df36b4966c1baa00cb1b08f4a59efe7aea33df3d107c6d4d47b',2,100000::bigint),
        ('32bac156e48c84bdabeafd4419eaf975ec820e1cefebf0abcfb331500c4b0114',598,29900000::bigint),
        ('385f5b02c7d554c52e39fe582c4d3ea3832c4395fba9259a8d7923bfeaca8939',2,100000::bigint),
        ('0f2ad605e49efa0446cd7051fa234d3c0e5448bbf897c8930d034e7dd434527b',198,9900000::bigint),
        ('29432fe170191253b97c149cde0bd87291edc95731c37a152dfdad472824dc90',2,100000::bigint),
        ('58035b51acefe6e02707a53c6f2a46ebea1c17069bb634f86efa9002c85ec648',198,9900000::bigint)))
     <> 12 THEN
   RAISE EXCEPTION 'approved 911 evaluation scopes differ';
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
   'pool-959c74246bae25664e7bd492daa512059339e1fed3fc6c563a5d3f70114fb721',
   'pool-05fada4d3bb1c354c2da553c52fbecd9934ef6dc89f8b07a0f599fb49e55b648',
   'pool-7c66c7cfc67336663eb7595e9ed78bc7fa06423b1b76293692bdb21c038995d8',
   'pool-e7594d5dae8e3b3bb106d9de79a4ee2ed9eb872ea3e9000b2168b2d781be0be8',
   'pool-2340ce2dc85676ef5b665576145191d9221e50657a4d8feed55425fe12d9ac8a',
   'pool-50646742adb42306a426d1dbc008bfe72f036f59b9c9e9a35cd5fca8a6070721',
   'pool-3b82e91511b113d6ff9db044f4884881830ea486571969be08ba820db07d7bb9')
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
 SELECT * INTO STRICT state FROM eval_911_acl;
 IF NOT state.had_create THEN REVOKE CREATE ON SCHEMA public FROM lab_arena_owner; END IF;
 IF (SELECT nspacl FROM pg_namespace WHERE nspname='public') IS DISTINCT FROM state.nspacl THEN
   RAISE EXCEPTION 'public schema privileges changed';
 END IF;
END $restore_acl$;
NOTIFY pgrst,'reload schema';
COMMIT;
ALTER TABLE public.collection_jobs VALIDATE CONSTRAINT collection_synthetic_key_scope;
