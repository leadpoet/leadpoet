-- Register the strict-schema v5 Gate 0 ranked prospecting roster (Mini 8192
-- output tokens + Sol with behavioral canary settlement), the matched
-- Qwen3.8-27B + Sol bounded ranked prospecting roster, and the direct Sol +
-- Claude Opus 5.5 GTM workflow frontier ceiling roster; withdraw the retired
-- v4 Gate 0, v1 Open-27B, and v1 submit-checks ranked canary selections from
-- collection_selected_slots; and admit the six reviewed queue-priority scope
-- digests. Requires migration 894.
BEGIN;
SET LOCAL search_path=pg_catalog;
SET LOCAL lock_timeout='5s';
SET LOCAL statement_timeout='60s';
SELECT pg_advisory_xact_lock(hashtextextended('lab-arena-claim-control',0));
SELECT pg_advisory_xact_lock(hashtextextended('collection_claim:finney:71',0));

CREATE TEMP TABLE eval_895_acl ON COMMIT DROP AS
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
 submit_checks constant text:='pool-8885bb585508c15cb30333027e7022b7271baa064125f70a5c9e9b939b465f2f';
 gate0_v4 constant text:='pool-79ede39b650e8d3d7eab18a9fdadaaf788b14c35216ad916f644afda44724234';
 ranked_open27b constant text:='pool-7372ef85eb63447f9eb9193557de089e45615dd7d56e4a71c4847b36f8a20333';
 gtm_kimi_mistral constant text:='pool-c277713e8d771f3d9e85b9a46803c5fed0dd253ad596539ebbe60d3c703edf3b';
 gate0_v5 constant text:='pool-85db70d1bfb3bc982993dd1b2d851f0e3f3d3aa61cfc5ae8102c62ad09d6dfe8';
 ranked_qwen_sol constant text:='pool-945962594a38a22e6f8bb255d00cf42c62aaa1ac9d5ac011d973b638639f8d2d';
 gtm_opus_sol constant text:='pool-8e4bd225a376b4cceba502637e8e104c484153a836b4075b2aab6d301889b5ff';
 ranked_commit constant text:='eb6e0f79399c87782ad12f0c1749a2e66efb9736';
 gtm_commit constant text:='4201777e66e812221986fb4ea0f5ba58d15e9cd0';
 terms constant text:='sha256:1655fcba4ba721aa1559c073e1430853450b1771ebf2dea7c74c5a74c4768df1';
 mini constant text:='thinkingmachines/inkling-2-mini';
 sol constant text:='openai/gpt-6.2-sol';
 opus constant text:='anthropic/claude-opus-5.5';
 qwen27b constant text:='qwen/qwen3.8-27b';
 gate0_routes constant jsonb:=jsonb_build_object(mini,'primeintellect/flex',sol,'azure');
 gate0_caps constant jsonb:=jsonb_build_object(mini,150000,sol,3890000);
 gate0_prices constant jsonb:=jsonb_build_object(mini,0,sol,0);
 rqs_routes constant jsonb:=jsonb_build_object(qwen27b,'deepinfra/fp8',sol,'azure');
 rqs_caps constant jsonb:=jsonb_build_object(qwen27b,1000000,sol,3890000);
 rqs_prices constant jsonb:=jsonb_build_object(qwen27b,0,sol,0);
 gtm_os_routes constant jsonb:=jsonb_build_object(sol,'azure',opus,'google-vertex/global');
 gtm_os_caps constant jsonb:=jsonb_build_object(sol,50000,opus,50000);
 gtm_os_prices constant jsonb:=jsonb_build_object(sol,0,opus,0);
 ranked_scenarios jsonb; gate0_models jsonb; rqs_models jsonb;
 gtm_scenarios jsonb; gtm_os_models jsonb;
 known text:=quote_literal(original)||','||quote_literal(public_v2)||','||quote_literal(bounded_v3)||','||quote_literal(gate0)||','||quote_literal(icp_frontier)||','||quote_literal(gtm_gate0)||','||quote_literal(gtm_sonnet)||','||quote_literal(gate0_v2)||','||quote_literal(gtm_gate0_v2)||','||quote_literal(gtm_sonnet_v2)||','||quote_literal(gate0_v3)||','||quote_literal(ranked_sol_sonnet)||','||quote_literal(gtm_sol_sonnet)||','||quote_literal(gtm_open27b)||','||quote_literal(submit_checks)||','||quote_literal(gate0_v4)||','||quote_literal(ranked_open27b)||','||quote_literal(gtm_kimi_mistral);
 marker text:=known||')';
 extended text:=known||','||quote_literal(gate0_v5)||','||quote_literal(ranked_qwen_sol)||','||quote_literal(gtm_opus_sol)||')';
 claim_fn regprocedure:='public.collection_governed_claim_v1(uuid,text,text,text,text,jsonb,jsonb,jsonb,jsonb,text,text,bigint,jsonb)'::regprocedure;
 dispatch_fn regprocedure:='public.collection_dispatch_vault_reservation_v1(uuid,text,text,text,text,text,text,text,bigint,uuid)'::regprocedure;
 release_fn regprocedure:='public.collection_evaluation_release_v1(text)'::regprocedure;
 old_unknown constant text:='SELECT bool_or(r.cost_microusd IS NULL) AS unknown,';
 new_unknown constant text:='SELECT bool_or(r.cost_microusd IS NULL AND NOT (c.provider=''openrouter'' AND r.http_status IN (403,429))) AS unknown,';
 f regprocedure; body text; attrs jsonb; expected integer;
 old_dispatch text; new_dispatch text;
BEGIN
 DELETE FROM public.collection_selected_slots WHERE batch_id IN (gate0_v4, ranked_open27b, submit_checks);

 SELECT jsonb_agg(format('RP-s%s',slot/2+1) ORDER BY slot),
        jsonb_agg(CASE WHEN slot%2=0 THEN mini ELSE sol END ORDER BY slot),
        jsonb_agg(CASE WHEN slot%2=0 THEN qwen27b ELSE sol END ORDER BY slot)
 INTO ranked_scenarios,gate0_models,rqs_models FROM generate_series(0,71) slots(slot);

 SELECT jsonb_agg(format('GTM-s%s',slot/2+1) ORDER BY slot),
        jsonb_agg(CASE WHEN slot%2=0 THEN sol ELSE opus END ORDER BY slot)
 INTO gtm_scenarios,gtm_os_models FROM generate_series(0,159) slots(slot);

 INSERT INTO public.collection_evaluation_rosters(batch_id,namespace,purpose,route_map,slot_caps,canary_slots,max_unique_requests)
 VALUES(gate0_v5,'evaluation','evaluation_chat_v1',gate0_routes,gate0_caps,ARRAY[0,1],64) ON CONFLICT (batch_id) DO NOTHING;
 IF NOT EXISTS (SELECT FROM public.collection_evaluation_rosters r WHERE r.batch_id=gate0_v5
    AND (r.namespace,r.purpose,r.route_map,r.slot_caps,r.canary_slots,r.max_unique_requests)=
        ('evaluation','evaluation_chat_v1',gate0_routes,gate0_caps,ARRAY[0,1],64))
 THEN RAISE EXCEPTION 'gate0 v5 evaluation roster conflict'; END IF;

 INSERT INTO public.collection_batches(batch_id,mode,harness_commit,scenario_ids,models,prices,budgets,experiment_terms_hash)
 VALUES(gate0_v5,'live',ranked_commit,ranked_scenarios,gate0_models,gate0_prices,gate0_caps,terms) ON CONFLICT (batch_id) DO NOTHING;
 IF NOT EXISTS (SELECT FROM public.collection_batches r WHERE r.batch_id=gate0_v5
    AND (r.mode,r.harness_commit,r.scenario_ids,r.models,r.prices,r.budgets,r.experiment_terms_hash)=
        ('live',ranked_commit,ranked_scenarios,gate0_models,gate0_prices,gate0_caps,terms))
 THEN RAISE EXCEPTION 'gate0 v5 batch conflict'; END IF;

 INSERT INTO public.collection_evaluation_rosters(batch_id,namespace,purpose,route_map,slot_caps,canary_slots,max_unique_requests)
 VALUES(ranked_qwen_sol,'evaluation','evaluation_chat_v1',rqs_routes,rqs_caps,ARRAY[0,1],64) ON CONFLICT (batch_id) DO NOTHING;
 IF NOT EXISTS (SELECT FROM public.collection_evaluation_rosters r WHERE r.batch_id=ranked_qwen_sol
    AND (r.namespace,r.purpose,r.route_map,r.slot_caps,r.canary_slots,r.max_unique_requests)=
        ('evaluation','evaluation_chat_v1',rqs_routes,rqs_caps,ARRAY[0,1],64))
 THEN RAISE EXCEPTION 'ranked qwen sol evaluation roster conflict'; END IF;

 INSERT INTO public.collection_batches(batch_id,mode,harness_commit,scenario_ids,models,prices,budgets,experiment_terms_hash)
 VALUES(ranked_qwen_sol,'live',ranked_commit,ranked_scenarios,rqs_models,rqs_prices,rqs_caps,terms) ON CONFLICT (batch_id) DO NOTHING;
 IF NOT EXISTS (SELECT FROM public.collection_batches r WHERE r.batch_id=ranked_qwen_sol
    AND (r.mode,r.harness_commit,r.scenario_ids,r.models,r.prices,r.budgets,r.experiment_terms_hash)=
        ('live',ranked_commit,ranked_scenarios,rqs_models,rqs_prices,rqs_caps,terms))
 THEN RAISE EXCEPTION 'ranked qwen sol batch conflict'; END IF;

 INSERT INTO public.collection_evaluation_rosters(batch_id,namespace,purpose,route_map,slot_caps,canary_slots,max_unique_requests)
 VALUES(gtm_opus_sol,'evaluation','evaluation_chat_v1',gtm_os_routes,gtm_os_caps,ARRAY[0,1],64) ON CONFLICT (batch_id) DO NOTHING;
 IF NOT EXISTS (SELECT FROM public.collection_evaluation_rosters r WHERE r.batch_id=gtm_opus_sol
    AND (r.namespace,r.purpose,r.route_map,r.slot_caps,r.canary_slots,r.max_unique_requests)=
        ('evaluation','evaluation_chat_v1',gtm_os_routes,gtm_os_caps,ARRAY[0,1],64))
 THEN RAISE EXCEPTION 'gtm opus sol evaluation roster conflict'; END IF;

 INSERT INTO public.collection_batches(batch_id,mode,harness_commit,scenario_ids,models,prices,budgets,experiment_terms_hash)
 VALUES(gtm_opus_sol,'live',gtm_commit,gtm_scenarios,gtm_os_models,gtm_os_prices,gtm_os_caps,terms) ON CONFLICT (batch_id) DO NOTHING;
 IF NOT EXISTS (SELECT FROM public.collection_batches r WHERE r.batch_id=gtm_opus_sol
    AND (r.mode,r.harness_commit,r.scenario_ids,r.models,r.prices,r.budgets,r.experiment_terms_hash)=
        ('live',gtm_commit,gtm_scenarios,gtm_os_models,gtm_os_prices,gtm_os_caps,terms))
 THEN RAISE EXCEPTION 'gtm opus sol batch conflict'; END IF;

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
     OR strpos(body,gate0_v5)>0 OR strpos(body,ranked_qwen_sol)>0
     OR strpos(body,gtm_opus_sol)>0
   THEN RAISE EXCEPTION 'unexpected evaluation predicates in %',f; END IF;
  EXECUTE replace(body,marker,extended);
  IF (SELECT to_jsonb(p)-'prosrc' FROM pg_proc p WHERE p.oid=f) IS DISTINCT FROM attrs
   THEN RAISE EXCEPTION 'evaluation function privileges changed in %',f; END IF;
 END LOOP;

 SELECT pg_get_functiondef(p.oid),to_jsonb(p)-'prosrc' INTO STRICT body,attrs
 FROM pg_proc p WHERE p.oid=release_fn AND p.proowner='lab_arena_owner'::regrole;
 IF strpos(body,new_unknown)=0 THEN
  IF cardinality(string_to_array(body,old_unknown))<>2 THEN
   RAISE EXCEPTION 'unexpected unknown-bill predicate in %',release_fn;
  END IF;
  EXECUTE replace(body,old_unknown,new_unknown);
  IF (SELECT to_jsonb(p)-'prosrc' FROM pg_proc p WHERE p.oid=release_fn) IS DISTINCT FROM attrs
   THEN RAISE EXCEPTION 'release function privileges changed'; END IF;
 END IF;

 SELECT pg_get_functiondef(p.oid),to_jsonb(p)-'prosrc' INTO STRICT body,attrs
 FROM pg_proc p WHERE p.oid=dispatch_fn AND p.proowner='lab_arena_owner'::regrole;
 old_dispatch:=format('(p_model=%L AND p_route=''primeintellect/flex'' AND j.batch_id NOT IN (%L,%L,%L,%L,%L,%L,%L,%L,%L))',mini,gate0,gtm_gate0,gtm_sonnet,gate0_v2,gtm_gate0_v2,gtm_sonnet_v2,gate0_v3,submit_checks,gate0_v4);
 new_dispatch:=format('(p_model=%L AND p_route=''primeintellect/flex'' AND j.batch_id NOT IN (%L,%L,%L,%L,%L,%L,%L,%L,%L,%L))',mini,gate0,gtm_gate0,gtm_sonnet,gate0_v2,gtm_gate0_v2,gtm_sonnet_v2,gate0_v3,submit_checks,gate0_v4,gate0_v5);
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
 IF strpos(body,gate0_v5)=0 THEN
  IF strpos(body,gtm_kimi_mistral)=0 THEN RAISE EXCEPTION 'unexpected synthetic key scope predecessor'; END IF;
  ALTER TABLE public.collection_jobs DROP CONSTRAINT collection_synthetic_key_scope;
  EXECUTE format($c$ALTER TABLE public.collection_jobs ADD CONSTRAINT collection_synthetic_key_scope CHECK ((%s)
    OR (batch_id=%L AND mode='live' AND slot BETWEEN 0 AND 71 AND scenario_id='RP-s'||(slot/2+1)::text
        AND model=CASE WHEN slot%%2=0 THEN %L ELSE %L END AND budget_microusd=CASE WHEN slot%%2=0 THEN 150000 ELSE 3890000 END
        AND deepline_key_id IS NULL AND reward_rate_bps IS NOT DISTINCT FROM 13000)
    OR (batch_id=%L AND mode='live' AND slot BETWEEN 0 AND 71 AND scenario_id='RP-s'||(slot/2+1)::text
        AND model=CASE WHEN slot%%2=0 THEN %L ELSE %L END AND budget_microusd=CASE WHEN slot%%2=0 THEN 1000000 ELSE 3890000 END
        AND deepline_key_id IS NULL AND reward_rate_bps IS NOT DISTINCT FROM 13000)
    OR (batch_id=%L AND mode='live' AND slot BETWEEN 0 AND 159 AND scenario_id='GTM-s'||(slot/2+1)::text
        AND model=CASE WHEN slot%%2=0 THEN %L ELSE %L END AND budget_microusd=50000
        AND deepline_key_id IS NULL AND reward_rate_bps IS NOT DISTINCT FROM 13000)) NOT VALID$c$,
    body,gate0_v5,mini,sol,ranked_qwen_sol,qwen27b,sol,gtm_opus_sol,sol,opus);
 END IF;

 IF to_regclass('arena_ops.approved_scopes') IS NOT NULL THEN
  INSERT INTO arena_ops.approved_scopes(scope_sha256,purpose,slot_count,max_spend_microusd) VALUES
   ('1d721dca85e036d4f586801337dac8e3b0b907d9691ebd3ccf602317e33f5f86',
    'SN71 Gate 0 Ranked Prospecting v5 strict Mini-8192+Sol canary (2 slots, RP-s1)',2,4040000),
   ('1bfb1210050566d812fa1929a84443d6a6b7f9907230b147242905f6c0f5a13f',
    'SN71 Gate 0 Ranked Prospecting v5 strict Mini-8192+Sol remainder (70 slots, RP-s2..36)',70,141400000),
   ('f251e9ee6884eede915daf7c4762fd4f93a09d60a5348a94cfc319adba387a81',
    'SN71 Open-27B Ranked Prospecting v1 strict Qwen3.8-27B+Sol canary (2 slots, RP-s1)',2,4890000),
   ('0d08a7b0f256fe02b0eedfbada7ddaa653b4cbe5d0ba9adf170faf769a3ce51c',
    'SN71 Open-27B Ranked Prospecting v1 strict Qwen3.8-27B+Sol remainder (70 slots, RP-s2..36)',70,171150000),
   ('50624873a8c20dccb65c3873a26464ea3162eabdbf2e701b909e8f8e193eb01d',
    'SN71 GTM Workflows Frontier Sol+Opus 5.5 canary (2 slots, GTM-s1)',2,100000),
   ('369158f90526ec6a62739ee1424f90f7ce2641607d78a0cbc90f2145a72546a2',
    'SN71 GTM Workflows Frontier Sol+Opus 5.5 remainder (158 slots, GTM-s2..80)',158,7900000)
  ON CONFLICT (scope_sha256) DO NOTHING;

  IF (SELECT count(*) FROM arena_ops.approved_scopes
      WHERE enabled AND (scope_sha256,slot_count,max_spend_microusd) IN (
        ('1d721dca85e036d4f586801337dac8e3b0b907d9691ebd3ccf602317e33f5f86',2,4040000::bigint),
        ('1bfb1210050566d812fa1929a84443d6a6b7f9907230b147242905f6c0f5a13f',70,141400000::bigint),
        ('f251e9ee6884eede915daf7c4762fd4f93a09d60a5348a94cfc319adba387a81',2,4890000::bigint),
        ('0d08a7b0f256fe02b0eedfbada7ddaa653b4cbe5d0ba9adf170faf769a3ce51c',70,171150000::bigint),
        ('50624873a8c20dccb65c3873a26464ea3162eabdbf2e701b909e8f8e193eb01d',2,100000::bigint),
        ('369158f90526ec6a62739ee1424f90f7ce2641607d78a0cbc90f2145a72546a2',158,7900000::bigint)))
     <> 6 THEN
   RAISE EXCEPTION 'approved 895 evaluation scopes differ';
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
   'pool-8e4bd225a376b4cceba502637e8e104c484153a836b4075b2aab6d301889b5ff')
$$;
ALTER FUNCTION public.collection_consume_evaluation_request_v2(uuid,text,text,text,text,text,text,text,bigint,uuid,text,text,text) OWNER TO lab_arena_owner;
REVOKE ALL ON FUNCTION public.collection_consume_evaluation_request_v2(uuid,text,text,text,text,text,text,text,bigint,uuid,text,text,text)
 FROM PUBLIC,anon,authenticated,service_role;
GRANT EXECUTE ON FUNCTION public.collection_consume_evaluation_request_v2(uuid,text,text,text,text,text,text,text,bigint,uuid,text,text,text) TO lab_arena_service;

DO $restore_acl$
DECLARE state record;
BEGIN
 SELECT * INTO STRICT state FROM eval_895_acl;
 IF NOT state.had_create THEN REVOKE CREATE ON SCHEMA public FROM lab_arena_owner; END IF;
 IF (SELECT nspacl FROM pg_namespace WHERE nspname='public') IS DISTINCT FROM state.nspacl THEN
   RAISE EXCEPTION 'public schema privileges changed';
 END IF;
END $restore_acl$;
NOTIFY pgrst,'reload schema';
COMMIT;
ALTER TABLE public.collection_jobs VALIDATE CONSTRAINT collection_synthetic_key_scope;
