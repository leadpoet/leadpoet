-- Register the strict-schema v3 Gate 0 ranked prospecting roster (Mini + Sol),
-- the direct Sol + Sonnet bounded-action ranked prospecting roster, the direct
-- Sol + Sonnet GTM workflow roster, and the open-weight Qwen3.8-27B +
-- DeepSeek-v4-Pro GTM workflow teacher roster; withdraw the retired v2 ranked
-- canary selection from collection_selected_slots; and admit the eight reviewed
-- queue-priority scope digests.
BEGIN;
SET LOCAL search_path=pg_catalog;
SET LOCAL lock_timeout='5s';
SET LOCAL statement_timeout='60s';
SELECT pg_advisory_xact_lock(hashtextextended('lab-arena-claim-control',0));
SELECT pg_advisory_xact_lock(hashtextextended('collection_claim:finney:71',0));

CREATE TEMP TABLE eval_892_acl ON COMMIT DROP AS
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
 gtm_sonnet constant text:='pool-1f23a6d306fc6da1982559c632ca3139c6b741192a09f96c890e1e398d2b61df';
 gate0_v2 constant text:='pool-c248c10dfb5d95b2232f672659bf8009fe590a202bc3c36956e7e00ef289349d';
 gtm_gate0_v2 constant text:='pool-cb3d63271ff1eea7085878da00bb391f541b70974d1fe76f7ccd0405a9b60fa9';
 gtm_sonnet_v2 constant text:='pool-e029aae0095f09abd5b45166f618735a12b6b8b4051d96a2a0bbddbd0a505d7e';
 gate0_v3 constant text:='pool-0bc9f3454afd94cfd87f0c9451588c574898ed5d46446e1d7cda6a1bcd688d48';
 ranked_sol_sonnet constant text:='pool-0fe37a6f2608c07ed25a9c32ac9ba286ef9566d183cf5f78c9c15ae7b9f72c43';
 gtm_sol_sonnet constant text:='pool-879940d5f045db2df1ff9227bf5bec13e8046b26691cc5b398ac92556631a6f6';
 gtm_open27b constant text:='pool-fa9c7b002b5dff1b51c6df13b0c264cedda16103a8c938e1f2ee9eaaa5ef0415';
 ranked_commit constant text:='eb6e0f79399c87782ad12f0c1749a2e66efb9736';
 gtm_commit constant text:='4201777e66e812221986fb4ea0f5ba58d15e9cd0';
 terms constant text:='sha256:1655fcba4ba721aa1559c073e1430853450b1771ebf2dea7c74c5a74c4768df1';
 mini constant text:='thinkingmachines/inkling-2-mini';
 sol constant text:='openai/gpt-6.2-sol';
 sonnet constant text:='anthropic/claude-sonnet-5.5';
 qwen27b constant text:='qwen/qwen3.8-27b';
 deepseek_pro constant text:='deepseek/deepseek-v4-pro-0813';
 gate0_routes constant jsonb:=jsonb_build_object(mini,'primeintellect/flex',sol,'azure');
 gate0_caps constant jsonb:=jsonb_build_object(mini,150000,sol,3890000);
 gate0_prices constant jsonb:=jsonb_build_object(mini,0,sol,0);
 rss_routes constant jsonb:=jsonb_build_object(sol,'azure',sonnet,'google-vertex/global');
 rss_caps constant jsonb:=jsonb_build_object(sol,3890000,sonnet,3890000);
 rss_prices constant jsonb:=jsonb_build_object(sol,0,sonnet,0);
 gtm_ss_routes constant jsonb:=jsonb_build_object(sol,'azure',sonnet,'google-vertex/global');
 gtm_ss_caps constant jsonb:=jsonb_build_object(sol,50000,sonnet,50000);
 gtm_ss_prices constant jsonb:=jsonb_build_object(sol,0,sonnet,0);
 gtm_o27_routes constant jsonb:=jsonb_build_object(qwen27b,'deepinfra/fp8',deepseek_pro,'deepinfra/fp8');
 gtm_o27_caps constant jsonb:=jsonb_build_object(qwen27b,50000,deepseek_pro,50000);
 gtm_o27_prices constant jsonb:=jsonb_build_object(qwen27b,0,deepseek_pro,0);
 ranked_scenarios jsonb; gate0_models jsonb; rss_models jsonb;
 gtm_scenarios jsonb; gtm_ss_models jsonb; gtm_o27_models jsonb;
 marker text:=quote_literal(original)||','||quote_literal(public_v2)||','||quote_literal(bounded_v3)||','||quote_literal(gate0)||','||quote_literal(icp_frontier)||','||quote_literal(gtm_gate0)||','||quote_literal(gtm_sonnet)||','||quote_literal(gate0_v2)||','||quote_literal(gtm_gate0_v2)||','||quote_literal(gtm_sonnet_v2)||')';
 extended text:=quote_literal(original)||','||quote_literal(public_v2)||','||quote_literal(bounded_v3)||','||quote_literal(gate0)||','||quote_literal(icp_frontier)||','||quote_literal(gtm_gate0)||','||quote_literal(gtm_sonnet)||','||quote_literal(gate0_v2)||','||quote_literal(gtm_gate0_v2)||','||quote_literal(gtm_sonnet_v2)||','||quote_literal(gate0_v3)||','||quote_literal(ranked_sol_sonnet)||','||quote_literal(gtm_sol_sonnet)||','||quote_literal(gtm_open27b)||')';
 claim_fn regprocedure:='public.collection_governed_claim_v1(uuid,text,text,text,text,jsonb,jsonb,jsonb,jsonb,text,text,bigint,jsonb)'::regprocedure;
 dispatch_fn regprocedure:='public.collection_dispatch_vault_reservation_v1(uuid,text,text,text,text,text,text,text,bigint,uuid)'::regprocedure;
 f regprocedure; body text; attrs jsonb; expected integer;
 old_dispatch text; new_dispatch text;
BEGIN
 DELETE FROM public.collection_selected_slots WHERE batch_id = gate0_v2;

 SELECT jsonb_agg(format('RP-s%s',slot/2+1) ORDER BY slot),
        jsonb_agg(CASE WHEN slot%2=0 THEN mini ELSE sol END ORDER BY slot),
        jsonb_agg(CASE WHEN slot%2=0 THEN sol ELSE sonnet END ORDER BY slot)
 INTO ranked_scenarios,gate0_models,rss_models FROM generate_series(0,71) slots(slot);

 SELECT jsonb_agg(format('GTM-s%s',slot/2+1) ORDER BY slot),
        jsonb_agg(CASE WHEN slot%2=0 THEN sol ELSE sonnet END ORDER BY slot),
        jsonb_agg(CASE WHEN slot%2=0 THEN qwen27b ELSE deepseek_pro END ORDER BY slot)
 INTO gtm_scenarios,gtm_ss_models,gtm_o27_models FROM generate_series(0,159) slots(slot);

 INSERT INTO public.collection_evaluation_rosters(batch_id,namespace,purpose,route_map,slot_caps,canary_slots,max_unique_requests)
 VALUES(gate0_v3,'evaluation','evaluation_chat_v1',gate0_routes,gate0_caps,ARRAY[0,1],64) ON CONFLICT (batch_id) DO NOTHING;
 IF NOT EXISTS (SELECT FROM public.collection_evaluation_rosters r WHERE r.batch_id=gate0_v3
    AND (r.namespace,r.purpose,r.route_map,r.slot_caps,r.canary_slots,r.max_unique_requests)=
        ('evaluation','evaluation_chat_v1',gate0_routes,gate0_caps,ARRAY[0,1],64))
 THEN RAISE EXCEPTION 'gate0 v3 evaluation roster conflict'; END IF;

 INSERT INTO public.collection_batches(batch_id,mode,harness_commit,scenario_ids,models,prices,budgets,experiment_terms_hash)
 VALUES(gate0_v3,'live',ranked_commit,ranked_scenarios,gate0_models,gate0_prices,gate0_caps,terms) ON CONFLICT (batch_id) DO NOTHING;
 IF NOT EXISTS (SELECT FROM public.collection_batches r WHERE r.batch_id=gate0_v3
    AND (r.mode,r.harness_commit,r.scenario_ids,r.models,r.prices,r.budgets,r.experiment_terms_hash)=
        ('live',ranked_commit,ranked_scenarios,gate0_models,gate0_prices,gate0_caps,terms))
 THEN RAISE EXCEPTION 'gate0 v3 batch conflict'; END IF;

 INSERT INTO public.collection_evaluation_rosters(batch_id,namespace,purpose,route_map,slot_caps,canary_slots,max_unique_requests)
 VALUES(ranked_sol_sonnet,'evaluation','evaluation_chat_v1',rss_routes,rss_caps,ARRAY[0,1],64) ON CONFLICT (batch_id) DO NOTHING;
 IF NOT EXISTS (SELECT FROM public.collection_evaluation_rosters r WHERE r.batch_id=ranked_sol_sonnet
    AND (r.namespace,r.purpose,r.route_map,r.slot_caps,r.canary_slots,r.max_unique_requests)=
        ('evaluation','evaluation_chat_v1',rss_routes,rss_caps,ARRAY[0,1],64))
 THEN RAISE EXCEPTION 'ranked sol sonnet evaluation roster conflict'; END IF;

 INSERT INTO public.collection_batches(batch_id,mode,harness_commit,scenario_ids,models,prices,budgets,experiment_terms_hash)
 VALUES(ranked_sol_sonnet,'live',ranked_commit,ranked_scenarios,rss_models,rss_prices,rss_caps,terms) ON CONFLICT (batch_id) DO NOTHING;
 IF NOT EXISTS (SELECT FROM public.collection_batches r WHERE r.batch_id=ranked_sol_sonnet
    AND (r.mode,r.harness_commit,r.scenario_ids,r.models,r.prices,r.budgets,r.experiment_terms_hash)=
        ('live',ranked_commit,ranked_scenarios,rss_models,rss_prices,rss_caps,terms))
 THEN RAISE EXCEPTION 'ranked sol sonnet batch conflict'; END IF;

 INSERT INTO public.collection_evaluation_rosters(batch_id,namespace,purpose,route_map,slot_caps,canary_slots,max_unique_requests)
 VALUES(gtm_sol_sonnet,'evaluation','evaluation_chat_v1',gtm_ss_routes,gtm_ss_caps,ARRAY[0,1],64) ON CONFLICT (batch_id) DO NOTHING;
 IF NOT EXISTS (SELECT FROM public.collection_evaluation_rosters r WHERE r.batch_id=gtm_sol_sonnet
    AND (r.namespace,r.purpose,r.route_map,r.slot_caps,r.canary_slots,r.max_unique_requests)=
        ('evaluation','evaluation_chat_v1',gtm_ss_routes,gtm_ss_caps,ARRAY[0,1],64))
 THEN RAISE EXCEPTION 'gtm sol sonnet evaluation roster conflict'; END IF;

 INSERT INTO public.collection_batches(batch_id,mode,harness_commit,scenario_ids,models,prices,budgets,experiment_terms_hash)
 VALUES(gtm_sol_sonnet,'live',gtm_commit,gtm_scenarios,gtm_ss_models,gtm_ss_prices,gtm_ss_caps,terms) ON CONFLICT (batch_id) DO NOTHING;
 IF NOT EXISTS (SELECT FROM public.collection_batches r WHERE r.batch_id=gtm_sol_sonnet
    AND (r.mode,r.harness_commit,r.scenario_ids,r.models,r.prices,r.budgets,r.experiment_terms_hash)=
        ('live',gtm_commit,gtm_scenarios,gtm_ss_models,gtm_ss_prices,gtm_ss_caps,terms))
 THEN RAISE EXCEPTION 'gtm sol sonnet batch conflict'; END IF;

 INSERT INTO public.collection_evaluation_rosters(batch_id,namespace,purpose,route_map,slot_caps,canary_slots,max_unique_requests)
 VALUES(gtm_open27b,'evaluation','evaluation_chat_v1',gtm_o27_routes,gtm_o27_caps,ARRAY[0,1],64) ON CONFLICT (batch_id) DO NOTHING;
 IF NOT EXISTS (SELECT FROM public.collection_evaluation_rosters r WHERE r.batch_id=gtm_open27b
    AND (r.namespace,r.purpose,r.route_map,r.slot_caps,r.canary_slots,r.max_unique_requests)=
        ('evaluation','evaluation_chat_v1',gtm_o27_routes,gtm_o27_caps,ARRAY[0,1],64))
 THEN RAISE EXCEPTION 'gtm open27b evaluation roster conflict'; END IF;

 INSERT INTO public.collection_batches(batch_id,mode,harness_commit,scenario_ids,models,prices,budgets,experiment_terms_hash)
 VALUES(gtm_open27b,'live',gtm_commit,gtm_scenarios,gtm_o27_models,gtm_o27_prices,gtm_o27_caps,terms) ON CONFLICT (batch_id) DO NOTHING;
 IF NOT EXISTS (SELECT FROM public.collection_batches r WHERE r.batch_id=gtm_open27b
    AND (r.mode,r.harness_commit,r.scenario_ids,r.models,r.prices,r.budgets,r.experiment_terms_hash)=
        ('live',gtm_commit,gtm_scenarios,gtm_o27_models,gtm_o27_prices,gtm_o27_caps,terms))
 THEN RAISE EXCEPTION 'gtm open27b batch conflict'; END IF;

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
     OR strpos(body,gate0_v3)>0 OR strpos(body,ranked_sol_sonnet)>0
     OR strpos(body,gtm_sol_sonnet)>0 OR strpos(body,gtm_open27b)>0
   THEN RAISE EXCEPTION 'unexpected evaluation predicates in %',f; END IF;
  EXECUTE replace(body,marker,extended);
  IF (SELECT to_jsonb(p)-'prosrc' FROM pg_proc p WHERE p.oid=f) IS DISTINCT FROM attrs
   THEN RAISE EXCEPTION 'evaluation function privileges changed in %',f; END IF;
 END LOOP;

 SELECT pg_get_functiondef(p.oid),to_jsonb(p)-'prosrc' INTO STRICT body,attrs
 FROM pg_proc p WHERE p.oid=dispatch_fn AND p.proowner='lab_arena_owner'::regrole;
 old_dispatch:=format('(p_model=%L AND p_route=''primeintellect/flex'' AND j.batch_id NOT IN (%L,%L,%L,%L,%L,%L))',mini,gate0,gtm_gate0,gtm_sonnet,gate0_v2,gtm_gate0_v2,gtm_sonnet_v2);
 new_dispatch:=format('(p_model=%L AND p_route=''primeintellect/flex'' AND j.batch_id NOT IN (%L,%L,%L,%L,%L,%L,%L))',mini,gate0,gtm_gate0,gtm_sonnet,gate0_v2,gtm_gate0_v2,gtm_sonnet_v2,gate0_v3);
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
 IF strpos(body,gate0_v3)=0 THEN
  IF strpos(body,gtm_sonnet_v2)=0 THEN RAISE EXCEPTION 'unexpected synthetic key scope predecessor'; END IF;
  ALTER TABLE public.collection_jobs DROP CONSTRAINT collection_synthetic_key_scope;
  EXECUTE format($c$ALTER TABLE public.collection_jobs ADD CONSTRAINT collection_synthetic_key_scope CHECK ((%s)
    OR (batch_id=%L AND mode='live' AND slot BETWEEN 0 AND 71 AND scenario_id='RP-s'||(slot/2+1)::text
        AND model=CASE WHEN slot%%2=0 THEN %L ELSE %L END AND budget_microusd=CASE WHEN slot%%2=0 THEN 150000 ELSE 3890000 END
        AND deepline_key_id IS NULL AND reward_rate_bps IS NOT DISTINCT FROM 13000)
    OR (batch_id=%L AND mode='live' AND slot BETWEEN 0 AND 71 AND scenario_id='RP-s'||(slot/2+1)::text
        AND model=CASE WHEN slot%%2=0 THEN %L ELSE %L END AND budget_microusd=3890000
        AND deepline_key_id IS NULL AND reward_rate_bps IS NOT DISTINCT FROM 13000)
    OR (batch_id=%L AND mode='live' AND slot BETWEEN 0 AND 159 AND scenario_id='GTM-s'||(slot/2+1)::text
        AND model=CASE WHEN slot%%2=0 THEN %L ELSE %L END AND budget_microusd=50000
        AND deepline_key_id IS NULL AND reward_rate_bps IS NOT DISTINCT FROM 13000)
    OR (batch_id=%L AND mode='live' AND slot BETWEEN 0 AND 159 AND scenario_id='GTM-s'||(slot/2+1)::text
        AND model=CASE WHEN slot%%2=0 THEN %L ELSE %L END AND budget_microusd=50000
        AND deepline_key_id IS NULL AND reward_rate_bps IS NOT DISTINCT FROM 13000)) NOT VALID$c$,
    body,gate0_v3,mini,sol,ranked_sol_sonnet,sol,sonnet,gtm_sol_sonnet,sol,sonnet,gtm_open27b,qwen27b,deepseek_pro);
 END IF;

 IF to_regclass('arena_ops.approved_scopes') IS NOT NULL THEN
  INSERT INTO arena_ops.approved_scopes(scope_sha256,purpose,slot_count,max_spend_microusd) VALUES
   ('0478d5318054529d4154734f502ed7901e9d23c213063d0d6cc5857828518b23',
    'SN71 Gate 0 Ranked Prospecting v3 strict Mini+Sol canary (2 slots, RP-s1)',2,4040000),
   ('0bd49716d2324687f1f79b2cac307254d3e7299540786669273e0268540cc182',
    'SN71 Gate 0 Ranked Prospecting v3 strict Mini+Sol remainder (70 slots, RP-s2..36)',70,141400000),
   ('af07819a9d441b23088f6907698ca9b2d9e9ec827a574e39edb7a710ebcb5dc1',
    'SN71 Frontier Ranked Prospecting v1 strict Sol+Sonnet canary (2 slots, RP-s1)',2,7780000),
   ('41bfb3f745b72677e212cc273db9fe15ebfccdd519ceb48dfb985006a6b3bbb7',
    'SN71 Frontier Ranked Prospecting v1 strict Sol+Sonnet remainder (70 slots, RP-s2..36)',70,272300000),
   ('76b16510ee5c640badac50baca897a7720dc6bee0329721ee7c1d6a8f5a2c546',
    'SN71 GTM Workflows Frontier Sol+Sonnet canary (2 slots, GTM-s1)',2,100000),
   ('510a3bd9be6e1d03d492d8127b5ab0318f31a5cc236388363cfbab5f188348b0',
    'SN71 GTM Workflows Frontier Sol+Sonnet remainder (158 slots, GTM-s2..80)',158,7900000),
   ('bfc66a4422d4278a37e3acc9b827d53b70cd7d12b80893fa0658bb533960ea42',
    'SN71 GTM Workflows Open-27B Qwen3.8-27B+DeepSeek-v4-Pro canary (2 slots, GTM-s1)',2,100000),
   ('eb4ffb3804a3c738ed965c6b21a541ff6dbe49a0a8140cf491499d2f3ef99747',
    'SN71 GTM Workflows Open-27B Qwen3.8-27B+DeepSeek-v4-Pro remainder (158 slots, GTM-s2..80)',158,7900000)
  ON CONFLICT (scope_sha256) DO NOTHING;

  IF (SELECT count(*) FROM arena_ops.approved_scopes
      WHERE enabled AND (scope_sha256,slot_count,max_spend_microusd) IN (
        ('0478d5318054529d4154734f502ed7901e9d23c213063d0d6cc5857828518b23',2,4040000::bigint),
        ('0bd49716d2324687f1f79b2cac307254d3e7299540786669273e0268540cc182',70,141400000::bigint),
        ('af07819a9d441b23088f6907698ca9b2d9e9ec827a574e39edb7a710ebcb5dc1',2,7780000::bigint),
        ('41bfb3f745b72677e212cc273db9fe15ebfccdd519ceb48dfb985006a6b3bbb7',70,272300000::bigint),
        ('76b16510ee5c640badac50baca897a7720dc6bee0329721ee7c1d6a8f5a2c546',2,100000::bigint),
        ('510a3bd9be6e1d03d492d8127b5ab0318f31a5cc236388363cfbab5f188348b0',158,7900000::bigint),
        ('bfc66a4422d4278a37e3acc9b827d53b70cd7d12b80893fa0658bb533960ea42',2,100000::bigint),
        ('eb4ffb3804a3c738ed965c6b21a541ff6dbe49a0a8140cf491499d2f3ef99747',158,7900000::bigint)))
     <> 8 THEN
   RAISE EXCEPTION 'approved 892 evaluation scopes differ';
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
   'pool-fa9c7b002b5dff1b51c6df13b0c264cedda16103a8c938e1f2ee9eaaa5ef0415')
$$;
ALTER FUNCTION public.collection_consume_evaluation_request_v2(uuid,text,text,text,text,text,text,text,bigint,uuid,text,text,text) OWNER TO lab_arena_owner;
REVOKE ALL ON FUNCTION public.collection_consume_evaluation_request_v2(uuid,text,text,text,text,text,text,text,bigint,uuid,text,text,text)
 FROM PUBLIC,anon,authenticated,service_role;
GRANT EXECUTE ON FUNCTION public.collection_consume_evaluation_request_v2(uuid,text,text,text,text,text,text,text,bigint,uuid,text,text,text) TO lab_arena_service;

DO $restore_acl$
DECLARE state record;
BEGIN
 SELECT * INTO STRICT state FROM eval_892_acl;
 IF NOT state.had_create THEN REVOKE CREATE ON SCHEMA public FROM lab_arena_owner; END IF;
 IF (SELECT nspacl FROM pg_namespace WHERE nspname='public') IS DISTINCT FROM state.nspacl THEN
   RAISE EXCEPTION 'public schema privileges changed';
 END IF;
END $restore_acl$;
NOTIFY pgrst,'reload schema';
COMMIT;
ALTER TABLE public.collection_jobs VALIDATE CONSTRAINT collection_synthetic_key_scope;
