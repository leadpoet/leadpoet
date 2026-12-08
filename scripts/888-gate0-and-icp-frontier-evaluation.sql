-- Register the Gate 0 Mini + Sol bounded-action campaign roster and the Sol +
-- Sonnet ZDR frontier ICP roster on the generic evaluation namespace. Preserves
-- all existing batch IDs, slot caps, canary checks and historical evidence.
BEGIN;
SET LOCAL search_path=pg_catalog;
SET LOCAL lock_timeout='5s';
SET LOCAL statement_timeout='60s';
SELECT pg_advisory_xact_lock(hashtextextended('lab-arena-claim-control',0));
SELECT pg_advisory_xact_lock(hashtextextended('collection_claim:finney:71',0));

CREATE TEMP TABLE eval_888_acl ON COMMIT DROP AS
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
 ranked_commit constant text:='eb6e0f79399c87782ad12f0c1749a2e66efb9736';
 icp_commit constant text:='f3c6b16503c38784c97c3c903fd92cdb0f9fc529';
 terms constant text:='sha256:1655fcba4ba721aa1559c073e1430853450b1771ebf2dea7c74c5a74c4768df1';
 mini constant text:='thinkingmachines/inkling-2-mini';
 sol constant text:='openai/gpt-6.2-sol';
 sonnet constant text:='anthropic/claude-sonnet-5.5';
 opus constant text:='anthropic/claude-opus-5.5';
 gate0_routes constant jsonb:=jsonb_build_object(mini,'primeintellect/flex',sol,'azure');
 gate0_caps constant jsonb:=jsonb_build_object(mini,150000,sol,3890000);
 gate0_prices constant jsonb:=jsonb_build_object(mini,0,sol,0);
 icp_routes constant jsonb:=jsonb_build_object(sol,'azure',sonnet,'google-vertex/global');
 icp_caps constant jsonb:=jsonb_build_object(sol,15000,sonnet,15000);
 icp_prices constant jsonb:=jsonb_build_object(sol,0,sonnet,0);
 gate0_scenarios jsonb; gate0_models jsonb;
 icp_scenarios jsonb; icp_models jsonb;
 marker text:=quote_literal(original)||','||quote_literal(public_v2)||','||quote_literal(bounded_v3)||')';
 extended text:=quote_literal(original)||','||quote_literal(public_v2)||','||quote_literal(bounded_v3)||','||quote_literal(gate0)||','||quote_literal(icp_frontier)||')';
 claim_fn regprocedure:='public.collection_governed_claim_v1(uuid,text,text,text,text,jsonb,jsonb,jsonb,jsonb,text,text,bigint,jsonb)'::regprocedure;
 dispatch_fn regprocedure:='public.collection_dispatch_vault_reservation_v1(uuid,text,text,text,text,text,text,text,bigint,uuid)'::regprocedure;
 f regprocedure; body text; attrs jsonb; expected integer;
 old_guard text; new_guard text; old_mini text; new_mini text; old_dispatch text; new_dispatch text;
BEGIN
 SELECT jsonb_agg(format('RP-s%s',slot/2+1) ORDER BY slot),
        jsonb_agg(CASE WHEN slot%2=0 THEN mini ELSE sol END ORDER BY slot)
 INTO gate0_scenarios,gate0_models FROM generate_series(0,71) slots(slot);

 INSERT INTO public.collection_evaluation_rosters(batch_id,namespace,purpose,route_map,slot_caps,canary_slots,max_unique_requests)
 VALUES(gate0,'evaluation','evaluation_chat_v1',gate0_routes,gate0_caps,ARRAY[0,1],64) ON CONFLICT (batch_id) DO NOTHING;
 IF NOT EXISTS (SELECT FROM public.collection_evaluation_rosters r WHERE r.batch_id=gate0
    AND (r.namespace,r.purpose,r.route_map,r.slot_caps,r.canary_slots,r.max_unique_requests)=
        ('evaluation','evaluation_chat_v1',gate0_routes,gate0_caps,ARRAY[0,1],64))
 THEN RAISE EXCEPTION 'gate0 evaluation roster conflict'; END IF;

 INSERT INTO public.collection_batches(batch_id,mode,harness_commit,scenario_ids,models,prices,budgets,experiment_terms_hash)
 VALUES(gate0,'live',ranked_commit,gate0_scenarios,gate0_models,gate0_prices,gate0_caps,terms) ON CONFLICT (batch_id) DO NOTHING;
 IF NOT EXISTS (SELECT FROM public.collection_batches r WHERE r.batch_id=gate0
    AND (r.mode,r.harness_commit,r.scenario_ids,r.models,r.prices,r.budgets,r.experiment_terms_hash)=
        ('live',ranked_commit,gate0_scenarios,gate0_models,gate0_prices,gate0_caps,terms))
 THEN RAISE EXCEPTION 'gate0 batch conflict'; END IF;

 SELECT jsonb_agg(format('ICP-s%s',slot/2+1) ORDER BY slot),
        jsonb_agg(CASE WHEN slot%2=0 THEN sol ELSE sonnet END ORDER BY slot)
 INTO icp_scenarios,icp_models FROM generate_series(0,95) slots(slot);

 INSERT INTO public.collection_evaluation_rosters(batch_id,namespace,purpose,route_map,slot_caps,canary_slots,max_unique_requests)
 VALUES(icp_frontier,'evaluation','evaluation_chat_v1',icp_routes,icp_caps,ARRAY[0,1],64) ON CONFLICT (batch_id) DO NOTHING;
 IF NOT EXISTS (SELECT FROM public.collection_evaluation_rosters r WHERE r.batch_id=icp_frontier
    AND (r.namespace,r.purpose,r.route_map,r.slot_caps,r.canary_slots,r.max_unique_requests)=
        ('evaluation','evaluation_chat_v1',icp_routes,icp_caps,ARRAY[0,1],64))
 THEN RAISE EXCEPTION 'icp frontier evaluation roster conflict'; END IF;

 INSERT INTO public.collection_batches(batch_id,mode,harness_commit,scenario_ids,models,prices,budgets,experiment_terms_hash)
 VALUES(icp_frontier,'live',icp_commit,icp_scenarios,icp_models,icp_prices,icp_caps,terms) ON CONFLICT (batch_id) DO NOTHING;
 IF NOT EXISTS (SELECT FROM public.collection_batches r WHERE r.batch_id=icp_frontier
    AND (r.mode,r.harness_commit,r.scenario_ids,r.models,r.prices,r.budgets,r.experiment_terms_hash)=
        ('live',icp_commit,icp_scenarios,icp_models,icp_prices,icp_caps,terms))
 THEN RAISE EXCEPTION 'icp frontier batch conflict'; END IF;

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
  IF cardinality(string_to_array(body,marker))<>expected+1 OR strpos(body,gate0)>0 OR strpos(body,icp_frontier)>0
   THEN RAISE EXCEPTION 'unexpected evaluation predicates in %',f; END IF;
  EXECUTE replace(body,marker,extended);
  IF (SELECT to_jsonb(p)-'prosrc' FROM pg_proc p WHERE p.oid=f) IS DISTINCT FROM attrs
   THEN RAISE EXCEPTION 'evaluation function privileges changed in %',f; END IF;
 END LOOP;

 -- Read commit, route_map and allowed models from the registered immutable roster
 -- and allow Inkling Mini on its pinned evaluation route inside ranked_wave.
 SELECT pg_get_functiondef(p.oid),to_jsonb(p)-'prosrc' INTO STRICT body,attrs
 FROM pg_proc p WHERE p.oid=claim_fn AND p.proowner='lab_arena_owner'::regrole;
 old_guard:=format($g$IF ranked_wave AND (p_mode IS DISTINCT FROM 'live' OR p_commit IS DISTINCT FROM %L OR p_terms_hash IS DISTINCT FROM %L
     OR p_routes IS DISTINCT FROM %L::jsonb OR (p_expected_model IS NOT NULL AND p_expected_model NOT IN (%L,%L)))
 THEN RETURN jsonb_build_object('error','invalid_ranked_measurement'); END IF;$g$,
   ranked_commit,terms,jsonb_build_object(opus,'google-vertex/global',sonnet,'google-vertex/global')::text,sonnet,opus);
 new_guard:=format($g$IF ranked_wave AND (p_mode IS DISTINCT FROM 'live' OR p_terms_hash IS DISTINCT FROM %L
     OR NOT EXISTS (SELECT FROM public.collection_evaluation_rosters er JOIN public.collection_batches eb USING(batch_id)
                    WHERE er.batch_id=p_batch AND eb.harness_commit=p_commit AND er.route_map=p_routes
                      AND (p_expected_model IS NULL OR er.route_map ? p_expected_model)))
 THEN RETURN jsonb_build_object('error','invalid_ranked_measurement'); END IF;$g$,terms);
 IF strpos(body,new_guard)=0 THEN
  IF cardinality(string_to_array(body,old_guard))<>2 THEN
   RAISE EXCEPTION 'unexpected ranked_wave guard in %',claim_fn;
  END IF;
  body:=replace(body,old_guard,new_guard);
 END IF;
 old_mini:='(NOT icp_wave AND m.id=''thinkingmachines/inkling-2-mini'' AND p_routes';
 new_mini:='(NOT (icp_wave OR ranked_wave) AND m.id=''thinkingmachines/inkling-2-mini'' AND p_routes';
 IF strpos(body,new_mini)=0 THEN
  IF cardinality(string_to_array(body,old_mini))<>2 THEN
   RAISE EXCEPTION 'unexpected mini route guard in %',claim_fn;
  END IF;
  body:=replace(body,old_mini,new_mini);
 END IF;
 EXECUTE body;
 IF (SELECT to_jsonb(p)-'prosrc' FROM pg_proc p WHERE p.oid=claim_fn) IS DISTINCT FROM attrs
  THEN RAISE EXCEPTION 'claim function privileges changed'; END IF;

 SELECT pg_get_functiondef(p.oid),to_jsonb(p)-'prosrc' INTO STRICT body,attrs
 FROM pg_proc p WHERE p.oid=dispatch_fn AND p.proowner='lab_arena_owner'::regrole;
 old_dispatch:=format('(p_model=%L AND p_route=''primeintellect/flex'')',mini);
 new_dispatch:=format('(p_model=%L AND p_route=''primeintellect/flex'' AND j.batch_id<>%L)',mini,gate0);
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
 IF strpos(body,gate0)=0 THEN
  IF strpos(body,bounded_v3)=0 THEN RAISE EXCEPTION 'unexpected synthetic key scope predecessor'; END IF;
  ALTER TABLE public.collection_jobs DROP CONSTRAINT collection_synthetic_key_scope;
  EXECUTE format($c$ALTER TABLE public.collection_jobs ADD CONSTRAINT collection_synthetic_key_scope CHECK ((%s)
    OR (batch_id=%L AND mode='live' AND slot BETWEEN 0 AND 71 AND scenario_id='RP-s'||(slot/2+1)::text
        AND model=CASE WHEN slot%%2=0 THEN %L ELSE %L END AND budget_microusd=CASE WHEN slot%%2=0 THEN 150000 ELSE 3890000 END
        AND deepline_key_id IS NULL AND reward_rate_bps IS NOT DISTINCT FROM 13000)
    OR (batch_id=%L AND mode='live' AND slot BETWEEN 0 AND 95 AND scenario_id='ICP-s'||(slot/2+1)::text
        AND model=CASE WHEN slot%%2=0 THEN %L ELSE %L END AND budget_microusd=15000
        AND deepline_key_id IS NULL AND reward_rate_bps IS NOT DISTINCT FROM 13000)) NOT VALID$c$,
    body,gate0,mini,sol,icp_frontier,sol,sonnet);
 END IF;
END $register$;

CREATE OR REPLACE FUNCTION public.collection_evaluation_canary_complete_v1(p_batch text)
RETURNS boolean LANGUAGE plpgsql STABLE SECURITY DEFINER SET search_path = pg_catalog AS $$
DECLARE complete boolean; b public.collection_batches;
BEGIN
 SELECT * INTO b FROM public.collection_batches WHERE batch_id=p_batch;
 IF NOT FOUND THEN RETURN false; END IF;
 SELECT bool_and(
   j.job_id IS NOT NULL
   AND j.status='accepted'
   AND j.finished_at IS NOT NULL
   AND j.artifact_sha256 IS NOT NULL
   AND j.quality IS NOT DISTINCT FROM jsonb_build_object(
     'training_status','evaluation_only','payment_rule','verified_actual_cost_v1')
   AND j.model IS NOT DISTINCT FROM (b.models->>(s.slot::integer))
   AND j.scenario_id IS NOT DISTINCT FROM (b.scenario_ids->>(s.slot::integer))
   AND public.collection_verified_generator_bill_v1(j.job_id) IS NOT NULL
 ) INTO complete
 FROM (VALUES (0::bigint),(1::bigint)) AS s(slot)
 LEFT JOIN public.collection_jobs j
   ON j.batch_id=p_batch AND j.slot=s.slot;
 RETURN coalesce(complete,false);
END $$;
ALTER FUNCTION public.collection_evaluation_canary_complete_v1(text) OWNER TO lab_arena_owner;
REVOKE ALL ON FUNCTION public.collection_evaluation_canary_complete_v1(text)
 FROM PUBLIC,anon,authenticated,service_role,lab_arena_service;

CREATE OR REPLACE FUNCTION public.collection_evaluation_job_guard_v1()
RETURNS trigger LANGUAGE plpgsql SECURITY DEFINER SET search_path = pg_catalog AS $$
DECLARE e public.collection_evaluation_rosters; b public.collection_batches; total integer;
BEGIN
 SELECT * INTO e FROM public.collection_evaluation_rosters WHERE batch_id=NEW.batch_id;
 IF NOT FOUND THEN RETURN NEW; END IF;
 SELECT * INTO b FROM public.collection_batches WHERE batch_id=NEW.batch_id;
 IF NOT FOUND THEN RAISE EXCEPTION 'ranked evaluation job is outside the frozen roster'; END IF;
 total:=jsonb_array_length(b.models);
 IF NEW.mode <> 'live' OR total NOT IN (72,96)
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
    OR total NOT IN (72,96) OR jsonb_array_length(b.scenario_ids) <> total
    OR j.slot < 0 OR j.slot >= total
    OR b.models->(j.slot::integer) IS DISTINCT FROM to_jsonb(p_model)
    OR b.scenario_ids->(j.slot::integer) IS DISTINCT FROM to_jsonb(j.scenario_id)
    OR j.scenario_id IS DISTINCT FROM p_scenario
    OR e.route_map->>p_model IS DISTINCT FROM p_route
    OR e.slot_caps->>p_model IS DISTINCT FROM j.budget_microusd::text
    OR p_minimum IS NULL OR p_minimum < 1 OR p_minimum > j.budget_microusd THEN RETURN NULL; END IF;
 IF j.slot <> ALL(e.canary_slots) AND NOT public.collection_evaluation_canary_complete_v1(p_batch) THEN RETURN NULL; END IF;
 IF turn_number >= (CASE WHEN total = 96 THEN 1 ELSE e.max_unique_requests END) THEN RETURN NULL; END IF;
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
   'pool-f5a432a3fdeddbe348cef434406ca45e589d6d314cad272bfa5735ffed74bd96')
$$;
ALTER FUNCTION public.collection_consume_evaluation_request_v2(uuid,text,text,text,text,text,text,text,bigint,uuid,text,text,text) OWNER TO lab_arena_owner;
REVOKE ALL ON FUNCTION public.collection_consume_evaluation_request_v2(uuid,text,text,text,text,text,text,text,bigint,uuid,text,text,text)
 FROM PUBLIC,anon,authenticated,service_role;
GRANT EXECUTE ON FUNCTION public.collection_consume_evaluation_request_v2(uuid,text,text,text,text,text,text,text,bigint,uuid,text,text,text) TO lab_arena_service;

DO $restore_acl$
DECLARE state record;
BEGIN
 SELECT * INTO STRICT state FROM eval_888_acl;
 IF NOT state.had_create THEN REVOKE CREATE ON SCHEMA public FROM lab_arena_owner; END IF;
 IF (SELECT nspacl FROM pg_namespace WHERE nspname='public') IS DISTINCT FROM state.nspacl THEN
   RAISE EXCEPTION 'public schema privileges changed';
 END IF;
END $restore_acl$;
NOTIFY pgrst,'reload schema';
COMMIT;
ALTER TABLE public.collection_jobs VALIDATE CONSTRAINT collection_synthetic_key_scope;
