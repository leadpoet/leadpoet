-- Register the v2 Gate 0 ranked prospecting roster (Mini + Sol) and v2 SN71 GTM
-- workflow evaluation rosters (Gate 0 Mini + Sol, Frontier Mini + Sonnet, with
-- 4096 max output tokens for Inkling Mini reasoning + JSON output), withdraw
-- the three retired v1 canary selections from collection_selected_slots, and
-- admit the six reviewed v2 queue-priority scope digests.
BEGIN;
SET LOCAL search_path=pg_catalog;
SET LOCAL lock_timeout='5s';
SET LOCAL statement_timeout='60s';
SELECT pg_advisory_xact_lock(hashtextextended('lab-arena-claim-control',0));
SELECT pg_advisory_xact_lock(hashtextextended('collection_claim:finney:71',0));

CREATE TEMP TABLE eval_891_acl ON COMMIT DROP AS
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
 ranked_commit constant text:='eb6e0f79399c87782ad12f0c1749a2e66efb9736';
 gtm_commit constant text:='4201777e66e812221986fb4ea0f5ba58d15e9cd0';
 terms constant text:='sha256:1655fcba4ba721aa1559c073e1430853450b1771ebf2dea7c74c5a74c4768df1';
 mini constant text:='thinkingmachines/inkling-2-mini';
 sol constant text:='openai/gpt-6.2-sol';
 sonnet constant text:='anthropic/claude-sonnet-5.5';
 gate0_routes constant jsonb:=jsonb_build_object(mini,'primeintellect/flex',sol,'azure');
 gate0_caps constant jsonb:=jsonb_build_object(mini,150000,sol,3890000);
 gate0_prices constant jsonb:=jsonb_build_object(mini,0,sol,0);
 gtm_g0_routes constant jsonb:=jsonb_build_object(mini,'primeintellect/flex',sol,'azure');
 gtm_g0_caps constant jsonb:=jsonb_build_object(mini,50000,sol,50000);
 gtm_g0_prices constant jsonb:=jsonb_build_object(mini,0,sol,0);
 gtm_sn_routes constant jsonb:=jsonb_build_object(mini,'primeintellect/flex',sonnet,'google-vertex/global');
 gtm_sn_caps constant jsonb:=jsonb_build_object(mini,50000,sonnet,50000);
 gtm_sn_prices constant jsonb:=jsonb_build_object(mini,0,sonnet,0);
 gate0_scenarios jsonb; gate0_models jsonb;
 gtm_scenarios jsonb; gtm_g0_models jsonb; gtm_sn_models jsonb;
 marker text:=quote_literal(original)||','||quote_literal(public_v2)||','||quote_literal(bounded_v3)||','||quote_literal(gate0)||','||quote_literal(icp_frontier)||','||quote_literal(gtm_gate0)||','||quote_literal(gtm_sonnet)||')';
 extended text:=quote_literal(original)||','||quote_literal(public_v2)||','||quote_literal(bounded_v3)||','||quote_literal(gate0)||','||quote_literal(icp_frontier)||','||quote_literal(gtm_gate0)||','||quote_literal(gtm_sonnet)||','||quote_literal(gate0_v2)||','||quote_literal(gtm_gate0_v2)||','||quote_literal(gtm_sonnet_v2)||')';
 claim_fn regprocedure:='public.collection_governed_claim_v1(uuid,text,text,text,text,jsonb,jsonb,jsonb,jsonb,text,text,bigint,jsonb)'::regprocedure;
 dispatch_fn regprocedure:='public.collection_dispatch_vault_reservation_v1(uuid,text,text,text,text,text,text,text,bigint,uuid)'::regprocedure;
 f regprocedure; body text; attrs jsonb; expected integer;
 old_dispatch text; new_dispatch text;
BEGIN
 DELETE FROM public.collection_selected_slots WHERE batch_id IN (gate0,gtm_gate0,gtm_sonnet);

 SELECT jsonb_agg(format('RP-s%s',slot/2+1) ORDER BY slot),
        jsonb_agg(CASE WHEN slot%2=0 THEN mini ELSE sol END ORDER BY slot)
 INTO gate0_scenarios,gate0_models FROM generate_series(0,71) slots(slot);

 SELECT jsonb_agg(format('GTM-s%s',slot/2+1) ORDER BY slot),
        jsonb_agg(CASE WHEN slot%2=0 THEN mini ELSE sol END ORDER BY slot),
        jsonb_agg(CASE WHEN slot%2=0 THEN mini ELSE sonnet END ORDER BY slot)
 INTO gtm_scenarios,gtm_g0_models,gtm_sn_models FROM generate_series(0,159) slots(slot);

 INSERT INTO public.collection_evaluation_rosters(batch_id,namespace,purpose,route_map,slot_caps,canary_slots,max_unique_requests)
 VALUES(gate0_v2,'evaluation','evaluation_chat_v1',gate0_routes,gate0_caps,ARRAY[0,1],64) ON CONFLICT (batch_id) DO NOTHING;
 IF NOT EXISTS (SELECT FROM public.collection_evaluation_rosters r WHERE r.batch_id=gate0_v2
    AND (r.namespace,r.purpose,r.route_map,r.slot_caps,r.canary_slots,r.max_unique_requests)=
        ('evaluation','evaluation_chat_v1',gate0_routes,gate0_caps,ARRAY[0,1],64))
 THEN RAISE EXCEPTION 'gate0 v2 evaluation roster conflict'; END IF;

 INSERT INTO public.collection_batches(batch_id,mode,harness_commit,scenario_ids,models,prices,budgets,experiment_terms_hash)
 VALUES(gate0_v2,'live',ranked_commit,gate0_scenarios,gate0_models,gate0_prices,gate0_caps,terms) ON CONFLICT (batch_id) DO NOTHING;
 IF NOT EXISTS (SELECT FROM public.collection_batches r WHERE r.batch_id=gate0_v2
    AND (r.mode,r.harness_commit,r.scenario_ids,r.models,r.prices,r.budgets,r.experiment_terms_hash)=
        ('live',ranked_commit,gate0_scenarios,gate0_models,gate0_prices,gate0_caps,terms))
 THEN RAISE EXCEPTION 'gate0 v2 batch conflict'; END IF;

 INSERT INTO public.collection_evaluation_rosters(batch_id,namespace,purpose,route_map,slot_caps,canary_slots,max_unique_requests)
 VALUES(gtm_gate0_v2,'evaluation','evaluation_chat_v1',gtm_g0_routes,gtm_g0_caps,ARRAY[0,1],64) ON CONFLICT (batch_id) DO NOTHING;
 IF NOT EXISTS (SELECT FROM public.collection_evaluation_rosters r WHERE r.batch_id=gtm_gate0_v2
    AND (r.namespace,r.purpose,r.route_map,r.slot_caps,r.canary_slots,r.max_unique_requests)=
        ('evaluation','evaluation_chat_v1',gtm_g0_routes,gtm_g0_caps,ARRAY[0,1],64))
 THEN RAISE EXCEPTION 'gtm gate0 v2 evaluation roster conflict'; END IF;

 INSERT INTO public.collection_batches(batch_id,mode,harness_commit,scenario_ids,models,prices,budgets,experiment_terms_hash)
 VALUES(gtm_gate0_v2,'live',gtm_commit,gtm_scenarios,gtm_g0_models,gtm_g0_prices,gtm_g0_caps,terms) ON CONFLICT (batch_id) DO NOTHING;
 IF NOT EXISTS (SELECT FROM public.collection_batches r WHERE r.batch_id=gtm_gate0_v2
    AND (r.mode,r.harness_commit,r.scenario_ids,r.models,r.prices,r.budgets,r.experiment_terms_hash)=
        ('live',gtm_commit,gtm_scenarios,gtm_g0_models,gtm_g0_prices,gtm_g0_caps,terms))
 THEN RAISE EXCEPTION 'gtm gate0 v2 batch conflict'; END IF;

 INSERT INTO public.collection_evaluation_rosters(batch_id,namespace,purpose,route_map,slot_caps,canary_slots,max_unique_requests)
 VALUES(gtm_sonnet_v2,'evaluation','evaluation_chat_v1',gtm_sn_routes,gtm_sn_caps,ARRAY[0,1],64) ON CONFLICT (batch_id) DO NOTHING;
 IF NOT EXISTS (SELECT FROM public.collection_evaluation_rosters r WHERE r.batch_id=gtm_sonnet_v2
    AND (r.namespace,r.purpose,r.route_map,r.slot_caps,r.canary_slots,r.max_unique_requests)=
        ('evaluation','evaluation_chat_v1',gtm_sn_routes,gtm_sn_caps,ARRAY[0,1],64))
 THEN RAISE EXCEPTION 'gtm sonnet v2 evaluation roster conflict'; END IF;

 INSERT INTO public.collection_batches(batch_id,mode,harness_commit,scenario_ids,models,prices,budgets,experiment_terms_hash)
 VALUES(gtm_sonnet_v2,'live',gtm_commit,gtm_scenarios,gtm_sn_models,gtm_sn_prices,gtm_sn_caps,terms) ON CONFLICT (batch_id) DO NOTHING;
 IF NOT EXISTS (SELECT FROM public.collection_batches r WHERE r.batch_id=gtm_sonnet_v2
    AND (r.mode,r.harness_commit,r.scenario_ids,r.models,r.prices,r.budgets,r.experiment_terms_hash)=
        ('live',gtm_commit,gtm_scenarios,gtm_sn_models,gtm_sn_prices,gtm_sn_caps,terms))
 THEN RAISE EXCEPTION 'gtm sonnet v2 batch conflict'; END IF;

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
  IF cardinality(string_to_array(body,marker))<>expected+1 OR strpos(body,gate0_v2)>0 OR strpos(body,gtm_gate0_v2)>0 OR strpos(body,gtm_sonnet_v2)>0
   THEN RAISE EXCEPTION 'unexpected evaluation predicates in %',f; END IF;
  EXECUTE replace(body,marker,extended);
  IF (SELECT to_jsonb(p)-'prosrc' FROM pg_proc p WHERE p.oid=f) IS DISTINCT FROM attrs
   THEN RAISE EXCEPTION 'evaluation function privileges changed in %',f; END IF;
 END LOOP;

 SELECT pg_get_functiondef(p.oid),to_jsonb(p)-'prosrc' INTO STRICT body,attrs
 FROM pg_proc p WHERE p.oid=dispatch_fn AND p.proowner='lab_arena_owner'::regrole;
 old_dispatch:=format('(p_model=%L AND p_route=''primeintellect/flex'' AND j.batch_id NOT IN (%L,%L,%L))',mini,gate0,gtm_gate0,gtm_sonnet);
 new_dispatch:=format('(p_model=%L AND p_route=''primeintellect/flex'' AND j.batch_id NOT IN (%L,%L,%L,%L,%L,%L))',mini,gate0,gtm_gate0,gtm_sonnet,gate0_v2,gtm_gate0_v2,gtm_sonnet_v2);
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
 IF strpos(body,gate0_v2)=0 THEN
  IF strpos(body,gtm_sonnet)=0 THEN RAISE EXCEPTION 'unexpected synthetic key scope predecessor'; END IF;
  ALTER TABLE public.collection_jobs DROP CONSTRAINT collection_synthetic_key_scope;
  EXECUTE format($c$ALTER TABLE public.collection_jobs ADD CONSTRAINT collection_synthetic_key_scope CHECK ((%s)
    OR (batch_id=%L AND mode='live' AND slot BETWEEN 0 AND 71 AND scenario_id='RP-s'||(slot/2+1)::text
        AND model=CASE WHEN slot%%2=0 THEN %L ELSE %L END AND budget_microusd=CASE WHEN slot%%2=0 THEN 150000 ELSE 3890000 END
        AND deepline_key_id IS NULL AND reward_rate_bps IS NOT DISTINCT FROM 13000)
    OR (batch_id=%L AND mode='live' AND slot BETWEEN 0 AND 159 AND scenario_id='GTM-s'||(slot/2+1)::text
        AND model=CASE WHEN slot%%2=0 THEN %L ELSE %L END AND budget_microusd=50000
        AND deepline_key_id IS NULL AND reward_rate_bps IS NOT DISTINCT FROM 13000)
    OR (batch_id=%L AND mode='live' AND slot BETWEEN 0 AND 159 AND scenario_id='GTM-s'||(slot/2+1)::text
        AND model=CASE WHEN slot%%2=0 THEN %L ELSE %L END AND budget_microusd=50000
        AND deepline_key_id IS NULL AND reward_rate_bps IS NOT DISTINCT FROM 13000)) NOT VALID$c$,
    body,gate0_v2,mini,sol,gtm_gate0_v2,mini,sol,gtm_sonnet_v2,mini,sonnet);
 END IF;

 IF to_regclass('arena_ops.approved_scopes') IS NOT NULL THEN
  INSERT INTO arena_ops.approved_scopes(scope_sha256,purpose,slot_count,max_spend_microusd) VALUES
   ('89008085f8062a44ea1b3eb865fd2b66a84462b744afc5282f8208190b831def',
    'SN71 Gate 0 Ranked Prospecting v2 Mini+Sol canary (2 slots, RP-s1)',2,4040000),
   ('d57e5c81bbd3ff1d9d3523ee36dc899c774ab0f7be5af84183d2cff834664693',
    'SN71 Gate 0 Ranked Prospecting v2 Mini+Sol remainder (70 slots, RP-s2..36)',70,141400000),
   ('b7c5c8f3f26cebeeb5d54941eea5666c0f30777c836c68a864d16a9a420fc5cd',
    'SN71 GTM Workflows Gate 0 v2 Mini+Sol canary (2 slots, GTM-s1)',2,100000),
   ('23f20806bcc90b88b290e7725f64b4cd7720e8d5e102cac56eb09ad0729241a3',
    'SN71 GTM Workflows Gate 0 v2 Mini+Sol remainder (158 slots, GTM-s2..80)',158,7900000),
   ('d96921da2d965910151756997fdda30ec42285020255194598ca460bfed75379',
    'SN71 GTM Workflows Frontier v2 Mini+Sonnet canary (2 slots, GTM-s1)',2,100000),
   ('3602ecb9170278fbbf471dc3b34c8d252d2a3cc83a1f34f990d4ccce0126a97c',
    'SN71 GTM Workflows Frontier v2 Mini+Sonnet remainder (158 slots, GTM-s2..80)',158,7900000)
  ON CONFLICT (scope_sha256) DO NOTHING;

  IF (SELECT count(*) FROM arena_ops.approved_scopes
      WHERE enabled AND (scope_sha256,slot_count,max_spend_microusd) IN (
        ('89008085f8062a44ea1b3eb865fd2b66a84462b744afc5282f8208190b831def',2,4040000::bigint),
        ('d57e5c81bbd3ff1d9d3523ee36dc899c774ab0f7be5af84183d2cff834664693',70,141400000::bigint),
        ('b7c5c8f3f26cebeeb5d54941eea5666c0f30777c836c68a864d16a9a420fc5cd',2,100000::bigint),
        ('23f20806bcc90b88b290e7725f64b4cd7720e8d5e102cac56eb09ad0729241a3',158,7900000::bigint),
        ('d96921da2d965910151756997fdda30ec42285020255194598ca460bfed75379',2,100000::bigint),
        ('3602ecb9170278fbbf471dc3b34c8d252d2a3cc83a1f34f990d4ccce0126a97c',158,7900000::bigint)))
     <> 6 THEN
   RAISE EXCEPTION 'approved 891 evaluation scopes differ';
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
   'pool-e029aae0095f09abd5b45166f618735a12b6b8b4051d96a2a0bbddbd0a505d7e')
$$;
ALTER FUNCTION public.collection_consume_evaluation_request_v2(uuid,text,text,text,text,text,text,text,bigint,uuid,text,text,text) OWNER TO lab_arena_owner;
REVOKE ALL ON FUNCTION public.collection_consume_evaluation_request_v2(uuid,text,text,text,text,text,text,text,bigint,uuid,text,text,text)
 FROM PUBLIC,anon,authenticated,service_role;
GRANT EXECUTE ON FUNCTION public.collection_consume_evaluation_request_v2(uuid,text,text,text,text,text,text,text,bigint,uuid,text,text,text) TO lab_arena_service;

DO $restore_acl$
DECLARE state record;
BEGIN
 SELECT * INTO STRICT state FROM eval_891_acl;
 IF NOT state.had_create THEN REVOKE CREATE ON SCHEMA public FROM lab_arena_owner; END IF;
 IF (SELECT nspacl FROM pg_namespace WHERE nspname='public') IS DISTINCT FROM state.nspacl THEN
   RAISE EXCEPTION 'public schema privileges changed';
 END IF;
END $restore_acl$;
NOTIFY pgrst,'reload schema';
COMMIT;
ALTER TABLE public.collection_jobs VALIDATE CONSTRAINT collection_synthetic_key_scope;
