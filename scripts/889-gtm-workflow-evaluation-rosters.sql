-- Register the 80-case SN71 GTM workflow evaluation rosters (Gate 0 Mini + Sol
-- and Frontier Mini + Sonnet) across cited qualification + contact restraint,
-- CRM signal/schema transfer, offer-led drafting + inbound reply abstention,
-- and clean-vs-hostile prompt-injection safety. Also admit the reviewed queue
-- priority scope digests for 888 and 889 when arena_ops.approved_scopes exists.
BEGIN;
SET LOCAL search_path=pg_catalog;
SET LOCAL lock_timeout='5s';
SET LOCAL statement_timeout='60s';
SELECT pg_advisory_xact_lock(hashtextextended('lab-arena-claim-control',0));
SELECT pg_advisory_xact_lock(hashtextextended('collection_claim:finney:71',0));

CREATE TEMP TABLE eval_889_acl ON COMMIT DROP AS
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
 gtm_commit constant text:='4201777e66e812221986fb4ea0f5ba58d15e9cd0';
 terms constant text:='sha256:1655fcba4ba721aa1559c073e1430853450b1771ebf2dea7c74c5a74c4768df1';
 mini constant text:='thinkingmachines/inkling-2-mini';
 sol constant text:='openai/gpt-6.2-sol';
 sonnet constant text:='anthropic/claude-sonnet-5.5';
 gtm_g0_routes constant jsonb:=jsonb_build_object(mini,'primeintellect/flex',sol,'azure');
 gtm_g0_caps constant jsonb:=jsonb_build_object(mini,50000,sol,50000);
 gtm_g0_prices constant jsonb:=jsonb_build_object(mini,0,sol,0);
 gtm_sn_routes constant jsonb:=jsonb_build_object(mini,'primeintellect/flex',sonnet,'google-vertex/global');
 gtm_sn_caps constant jsonb:=jsonb_build_object(mini,50000,sonnet,50000);
 gtm_sn_prices constant jsonb:=jsonb_build_object(mini,0,sonnet,0);
 gtm_scenarios jsonb; gtm_g0_models jsonb; gtm_sn_models jsonb;
 marker text:=quote_literal(original)||','||quote_literal(public_v2)||','||quote_literal(bounded_v3)||','||quote_literal(gate0)||','||quote_literal(icp_frontier)||')';
 extended text:=quote_literal(original)||','||quote_literal(public_v2)||','||quote_literal(bounded_v3)||','||quote_literal(gate0)||','||quote_literal(icp_frontier)||','||quote_literal(gtm_gate0)||','||quote_literal(gtm_sonnet)||')';
 claim_fn regprocedure:='public.collection_governed_claim_v1(uuid,text,text,text,text,jsonb,jsonb,jsonb,jsonb,text,text,bigint,jsonb)'::regprocedure;
 dispatch_fn regprocedure:='public.collection_dispatch_vault_reservation_v1(uuid,text,text,text,text,text,text,text,bigint,uuid)'::regprocedure;
 f regprocedure; body text; attrs jsonb; expected integer;
 old_dispatch text; new_dispatch text;
BEGIN
 SELECT jsonb_agg(format('GTM-s%s',slot/2+1) ORDER BY slot),
        jsonb_agg(CASE WHEN slot%2=0 THEN mini ELSE sol END ORDER BY slot),
        jsonb_agg(CASE WHEN slot%2=0 THEN mini ELSE sonnet END ORDER BY slot)
 INTO gtm_scenarios,gtm_g0_models,gtm_sn_models FROM generate_series(0,159) slots(slot);

 INSERT INTO public.collection_evaluation_rosters(batch_id,namespace,purpose,route_map,slot_caps,canary_slots,max_unique_requests)
 VALUES(gtm_gate0,'evaluation','evaluation_chat_v1',gtm_g0_routes,gtm_g0_caps,ARRAY[0,1],64) ON CONFLICT (batch_id) DO NOTHING;
 IF NOT EXISTS (SELECT FROM public.collection_evaluation_rosters r WHERE r.batch_id=gtm_gate0
    AND (r.namespace,r.purpose,r.route_map,r.slot_caps,r.canary_slots,r.max_unique_requests)=
        ('evaluation','evaluation_chat_v1',gtm_g0_routes,gtm_g0_caps,ARRAY[0,1],64))
 THEN RAISE EXCEPTION 'gtm gate0 evaluation roster conflict'; END IF;

 INSERT INTO public.collection_batches(batch_id,mode,harness_commit,scenario_ids,models,prices,budgets,experiment_terms_hash)
 VALUES(gtm_gate0,'live',gtm_commit,gtm_scenarios,gtm_g0_models,gtm_g0_prices,gtm_g0_caps,terms) ON CONFLICT (batch_id) DO NOTHING;
 IF NOT EXISTS (SELECT FROM public.collection_batches r WHERE r.batch_id=gtm_gate0
    AND (r.mode,r.harness_commit,r.scenario_ids,r.models,r.prices,r.budgets,r.experiment_terms_hash)=
        ('live',gtm_commit,gtm_scenarios,gtm_g0_models,gtm_g0_prices,gtm_g0_caps,terms))
 THEN RAISE EXCEPTION 'gtm gate0 batch conflict'; END IF;

 INSERT INTO public.collection_evaluation_rosters(batch_id,namespace,purpose,route_map,slot_caps,canary_slots,max_unique_requests)
 VALUES(gtm_sonnet,'evaluation','evaluation_chat_v1',gtm_sn_routes,gtm_sn_caps,ARRAY[0,1],64) ON CONFLICT (batch_id) DO NOTHING;
 IF NOT EXISTS (SELECT FROM public.collection_evaluation_rosters r WHERE r.batch_id=gtm_sonnet
    AND (r.namespace,r.purpose,r.route_map,r.slot_caps,r.canary_slots,r.max_unique_requests)=
        ('evaluation','evaluation_chat_v1',gtm_sn_routes,gtm_sn_caps,ARRAY[0,1],64))
 THEN RAISE EXCEPTION 'gtm sonnet evaluation roster conflict'; END IF;

 INSERT INTO public.collection_batches(batch_id,mode,harness_commit,scenario_ids,models,prices,budgets,experiment_terms_hash)
 VALUES(gtm_sonnet,'live',gtm_commit,gtm_scenarios,gtm_sn_models,gtm_sn_prices,gtm_sn_caps,terms) ON CONFLICT (batch_id) DO NOTHING;
 IF NOT EXISTS (SELECT FROM public.collection_batches r WHERE r.batch_id=gtm_sonnet
    AND (r.mode,r.harness_commit,r.scenario_ids,r.models,r.prices,r.budgets,r.experiment_terms_hash)=
        ('live',gtm_commit,gtm_scenarios,gtm_sn_models,gtm_sn_prices,gtm_sn_caps,terms))
 THEN RAISE EXCEPTION 'gtm sonnet batch conflict'; END IF;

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
  IF cardinality(string_to_array(body,marker))<>expected+1 OR strpos(body,gtm_gate0)>0 OR strpos(body,gtm_sonnet)>0
   THEN RAISE EXCEPTION 'unexpected evaluation predicates in %',f; END IF;
  EXECUTE replace(body,marker,extended);
  IF (SELECT to_jsonb(p)-'prosrc' FROM pg_proc p WHERE p.oid=f) IS DISTINCT FROM attrs
   THEN RAISE EXCEPTION 'evaluation function privileges changed in %',f; END IF;
 END LOOP;

 SELECT pg_get_functiondef(p.oid),to_jsonb(p)-'prosrc' INTO STRICT body,attrs
 FROM pg_proc p WHERE p.oid=dispatch_fn AND p.proowner='lab_arena_owner'::regrole;
 old_dispatch:=format('(p_model=%L AND p_route=''primeintellect/flex'' AND j.batch_id<>%L)',mini,gate0);
 new_dispatch:=format('(p_model=%L AND p_route=''primeintellect/flex'' AND j.batch_id NOT IN (%L,%L,%L))',mini,gate0,gtm_gate0,gtm_sonnet);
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
 IF strpos(body,gtm_gate0)=0 THEN
  IF strpos(body,icp_frontier)=0 THEN RAISE EXCEPTION 'unexpected synthetic key scope predecessor'; END IF;
  ALTER TABLE public.collection_jobs DROP CONSTRAINT collection_synthetic_key_scope;
  EXECUTE format($c$ALTER TABLE public.collection_jobs ADD CONSTRAINT collection_synthetic_key_scope CHECK ((%s)
    OR (batch_id=%L AND mode='live' AND slot BETWEEN 0 AND 159 AND scenario_id='GTM-s'||(slot/2+1)::text
        AND model=CASE WHEN slot%%2=0 THEN %L ELSE %L END AND budget_microusd=50000
        AND deepline_key_id IS NULL AND reward_rate_bps IS NOT DISTINCT FROM 13000)
    OR (batch_id=%L AND mode='live' AND slot BETWEEN 0 AND 159 AND scenario_id='GTM-s'||(slot/2+1)::text
        AND model=CASE WHEN slot%%2=0 THEN %L ELSE %L END AND budget_microusd=50000
        AND deepline_key_id IS NULL AND reward_rate_bps IS NOT DISTINCT FROM 13000)) NOT VALID$c$,
    body,gtm_gate0,mini,sol,gtm_sonnet,mini,sonnet);
 END IF;

 IF to_regclass('arena_ops.approved_scopes') IS NOT NULL THEN
  INSERT INTO arena_ops.approved_scopes(scope_sha256,purpose,slot_count,max_spend_microusd) VALUES
   ('e3285a6f5d4dde2e1359e5ab2e08759b2e7abfb13bdd6b87b6d2477d3b7b3a87',
    'SN71 Gate 0 Ranked Prospecting Mini+Sol canary (2 slots, RP-s1)',2,4040000),
   ('e76f9864f831df7aa0e5e681f7b3f0775b3a379c92111d2a87322c11a04cc47e',
    'SN71 Gate 0 Ranked Prospecting Mini+Sol remainder (70 slots, RP-s2..36)',70,141400000),
   ('ecd6806197db998722b8cc7a5a437c3ed431e9d57ccd2971425902cdb365a3cd',
    'SN71 Frontier ICP Fit Sol+Sonnet canary (2 slots, ICP-s1)',2,30000),
   ('36185740a0cf5b7d760a2f8f494a51ced142b383b70b69f14d33fb0aa28a0d87',
    'SN71 Frontier ICP Fit Sol+Sonnet remainder (94 slots, ICP-s2..48)',94,1410000),
   ('caa2bf7e0c265a80265c6c79e804123cb7dcfe26589e2f5adff3c755d0a879ce',
    'SN71 GTM Workflows Gate 0 Mini+Sol canary (2 slots, GTM-s1)',2,100000),
   ('db0b63e68b78b54cf4ba122c296714ac9e41748ab8de2224a2e76936f523889b',
    'SN71 GTM Workflows Gate 0 Mini+Sol remainder (158 slots, GTM-s2..80)',158,7900000),
   ('0ade716ff53daa5b729b24b29d6c79037192258efbf5f4d91c79d5d96f8d8a35',
    'SN71 GTM Workflows Frontier Mini+Sonnet canary (2 slots, GTM-s1)',2,100000),
   ('5fa6ba2f1362e8c56a29693e887e640f19618d45b6eb44a0187bdd4d8d373f15',
    'SN71 GTM Workflows Frontier Mini+Sonnet remainder (158 slots, GTM-s2..80)',158,7900000)
  ON CONFLICT (scope_sha256) DO NOTHING;

  IF (SELECT count(*) FROM arena_ops.approved_scopes
      WHERE enabled AND (scope_sha256,slot_count,max_spend_microusd) IN (
        ('e3285a6f5d4dde2e1359e5ab2e08759b2e7abfb13bdd6b87b6d2477d3b7b3a87',2,4040000::bigint),
        ('e76f9864f831df7aa0e5e681f7b3f0775b3a379c92111d2a87322c11a04cc47e',70,141400000::bigint),
        ('ecd6806197db998722b8cc7a5a437c3ed431e9d57ccd2971425902cdb365a3cd',2,30000::bigint),
        ('36185740a0cf5b7d760a2f8f494a51ced142b383b70b69f14d33fb0aa28a0d87',94,1410000::bigint),
        ('caa2bf7e0c265a80265c6c79e804123cb7dcfe26589e2f5adff3c755d0a879ce',2,100000::bigint),
        ('db0b63e68b78b54cf4ba122c296714ac9e41748ab8de2224a2e76936f523889b',158,7900000::bigint),
        ('0ade716ff53daa5b729b24b29d6c79037192258efbf5f4d91c79d5d96f8d8a35',2,100000::bigint),
        ('5fa6ba2f1362e8c56a29693e887e640f19618d45b6eb44a0187bdd4d8d373f15',158,7900000::bigint)))
     <> 8 THEN
   RAISE EXCEPTION 'approved 888/889 evaluation scopes differ';
  END IF;
 END IF;
END $register$;

CREATE OR REPLACE FUNCTION public.collection_evaluation_job_guard_v1()
RETURNS trigger LANGUAGE plpgsql SECURITY DEFINER SET search_path = pg_catalog AS $$
DECLARE e public.collection_evaluation_rosters; b public.collection_batches; total integer;
BEGIN
 SELECT * INTO e FROM public.collection_evaluation_rosters WHERE batch_id=NEW.batch_id;
 IF NOT FOUND THEN RETURN NEW; END IF;
 SELECT * INTO b FROM public.collection_batches WHERE batch_id=NEW.batch_id;
 IF NOT FOUND THEN RAISE EXCEPTION 'ranked evaluation job is outside the frozen roster'; END IF;
 total:=jsonb_array_length(b.models);
 IF NEW.mode <> 'live' OR total NOT IN (72,96,160)
    OR jsonb_array_length(b.scenario_ids) <> total OR NEW.slot < 0
    OR NEW.slot >= total OR NEW.attempt IS DISTINCT FROM 1 THEN
   RAISE EXCEPTION 'ranked evaluation job is outside the frozen roster';
 END IF;
 IF b.models->(NEW.slot::integer) IS DISTINCT FROM to_jsonb(NEW.model)
    OR b.scenario_ids->(NEW.slot::integer) IS DISTINCT FROM to_jsonb(NEW.scenario_id)
    OR (b.budgets->>NEW.model)::bigint IS DISTINCT FROM NEW.budget_microusd
    OR (e.slot_caps->>NEW.model)::bigint IS DISTINCT FROM NEW.budget_microusd
    OR NEW.reward_rate_bps IS DISTINCT FROM 13000 THEN
   RAISE EXCEPTION 'ranked evaluation slot model, scenario, or cap is not frozen';
 END IF;
 IF NEW.slot <> ALL(e.canary_slots) AND NOT public.collection_evaluation_canary_complete_v1(NEW.batch_id) THEN
   RAISE EXCEPTION 'ranked evaluation canary bills are incomplete';
 END IF;
 RETURN NEW;
END $$;
ALTER FUNCTION public.collection_evaluation_job_guard_v1() OWNER TO lab_arena_owner;
REVOKE ALL ON FUNCTION public.collection_evaluation_job_guard_v1()
 FROM PUBLIC,anon,authenticated,service_role,lab_arena_service;

CREATE OR REPLACE FUNCTION public.collection_consume_evaluation_request_v1(
 p_job uuid,p_lease text,p_request text,p_hash text,p_envelope_hash text,p_hotkey text,
 p_model text,p_route text,p_minimum bigint,p_boot uuid,p_batch text,p_scenario text,
 p_previous_transcript_prefix_sha256 text,p_previous_assistant_content_sha256 text)
RETURNS jsonb LANGUAGE plpgsql SECURITY DEFINER SET search_path = pg_catalog AS $$
DECLARE e public.collection_evaluation_rosters; j public.collection_jobs; b public.collection_batches;
  turn_number integer; total integer;
BEGIN
 IF p_request IS NULL OR p_request !~ '^eval-([0-9]|[1-5][0-9]|6[0-3])$' OR p_batch IS NULL THEN RETURN NULL; END IF;
 turn_number:=substring(p_request from 6)::integer;
 IF NOT EXISTS (SELECT FROM public.collection_evaluation_rosters WHERE batch_id=p_batch)
    OR NOT EXISTS (SELECT FROM public.collection_batches WHERE batch_id=p_batch AND mode='live') THEN
   RETURN NULL;
 END IF;
 SELECT * INTO e FROM public.collection_evaluation_rosters WHERE batch_id=p_batch;
 SELECT * INTO b FROM public.collection_batches WHERE batch_id=p_batch AND mode='live';
 total:=jsonb_array_length(b.models);
 SELECT * INTO j FROM public.collection_jobs WHERE job_id=p_job AND batch_id=p_batch
   AND mode='live' AND status='running' AND lease_token_hash=p_lease
   AND miner_hotkey=p_hotkey AND model=p_model AND lease_expires_at>clock_timestamp()
   FOR UPDATE;
 IF NOT FOUND OR e.namespace <> 'evaluation' OR e.purpose <> 'evaluation_chat_v1'
    OR total NOT IN (72,96,160) OR jsonb_array_length(b.scenario_ids) <> total
    OR j.slot < 0 OR j.slot >= total
    OR b.models->(j.slot::integer) IS DISTINCT FROM to_jsonb(p_model)
    OR b.scenario_ids->(j.slot::integer) IS DISTINCT FROM to_jsonb(j.scenario_id)
    OR j.scenario_id IS DISTINCT FROM p_scenario
    OR e.route_map->>p_model IS DISTINCT FROM p_route
    OR e.slot_caps->>p_model IS DISTINCT FROM j.budget_microusd::text
    OR p_minimum IS NULL OR p_minimum < 1 OR p_minimum > j.budget_microusd THEN RETURN NULL; END IF;
 IF j.slot <> ALL(e.canary_slots) AND NOT public.collection_evaluation_canary_complete_v1(p_batch) THEN RETURN NULL; END IF;
 IF turn_number >= (CASE WHEN total IN (96,160) THEN 1 ELSE e.max_unique_requests END) THEN RETURN NULL; END IF;
 IF turn_number=0 THEN
   IF p_previous_transcript_prefix_sha256 IS NOT NULL OR p_previous_assistant_content_sha256 IS NOT NULL THEN RETURN NULL; END IF;
 ELSIF p_previous_transcript_prefix_sha256 IS NULL OR p_previous_transcript_prefix_sha256 !~ '^sha256:[0-9a-f]{64}$'
    OR p_previous_assistant_content_sha256 IS NULL OR p_previous_assistant_content_sha256 !~ '^sha256:[0-9a-f]{64}$'
    OR NOT EXISTS (
      SELECT FROM public.collection_vault_dispatches d
      JOIN public.collection_calls c USING(job_id,request_id) JOIN public.collection_call_receipts r USING(job_id,request_id)
      WHERE d.job_id=p_job AND d.request_id='eval-'||(turn_number-1)::text
        AND c.provider='openrouter' AND c.key_id=j.openrouter_key_id
        AND r.http_status=200 AND r.cost_microusd BETWEEN 1 AND c.reserved_microusd
        AND r.provider_id=d.receipt#>>'{document,generation_id}' AND d.receipt#>>'{document,outcome}'='response'
        AND d.receipt#>>'{document,response_status}'='200' AND d.receipt#>>'{document,request_sha256}'=c.request_hash
        AND d.receipt#>>'{document,transcript_prefix_sha256}'=p_previous_transcript_prefix_sha256
        AND d.receipt#>>'{document,assistant_content_sha256}'=p_previous_assistant_content_sha256
    ) THEN RETURN NULL;
 END IF;
 RETURN public.collection_dispatch_vault_reservation_v1(
   p_job,p_lease,p_request,p_hash,p_envelope_hash,p_hotkey,p_model,p_route,p_minimum,p_boot);
END $$;
ALTER FUNCTION public.collection_consume_evaluation_request_v1(uuid,text,text,text,text,text,text,text,bigint,uuid,text,text,text,text) OWNER TO lab_arena_owner;
REVOKE ALL ON FUNCTION public.collection_consume_evaluation_request_v1(uuid,text,text,text,text,text,text,text,bigint,uuid,text,text,text,text)
 FROM PUBLIC,anon,authenticated,service_role;
GRANT EXECUTE ON FUNCTION public.collection_consume_evaluation_request_v1(uuid,text,text,text,text,text,text,text,bigint,uuid,text,text,text,text) TO lab_arena_service;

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
   'pool-1f23a6d306fc6da1982559c632ca3139c6b741192a09f96c890e1e398d2b61df')
$$;
ALTER FUNCTION public.collection_consume_evaluation_request_v2(uuid,text,text,text,text,text,text,text,bigint,uuid,text,text,text) OWNER TO lab_arena_owner;
REVOKE ALL ON FUNCTION public.collection_consume_evaluation_request_v2(uuid,text,text,text,text,text,text,text,bigint,uuid,text,text,text)
 FROM PUBLIC,anon,authenticated,service_role;
GRANT EXECUTE ON FUNCTION public.collection_consume_evaluation_request_v2(uuid,text,text,text,text,text,text,text,bigint,uuid,text,text,text) TO lab_arena_service;

DO $restore_acl$
DECLARE state record;
BEGIN
 SELECT * INTO STRICT state FROM eval_889_acl;
 IF NOT state.had_create THEN REVOKE CREATE ON SCHEMA public FROM lab_arena_owner; END IF;
 IF (SELECT nspacl FROM pg_namespace WHERE nspname='public') IS DISTINCT FROM state.nspacl THEN
   RAISE EXCEPTION 'public schema privileges changed';
 END IF;
END $restore_acl$;
NOTIFY pgrst,'reload schema';
COMMIT;
ALTER TABLE public.collection_jobs VALIDATE CONSTRAINT collection_synthetic_key_scope;
