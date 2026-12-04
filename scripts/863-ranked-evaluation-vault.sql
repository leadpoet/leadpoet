-- Generic measured-vault admission for one owner-approved evaluation roster.
-- The provider request policy, case bank and immutable allocation are outside
-- the measured image. This migration creates no selected draws or funded jobs.
BEGIN;
SET LOCAL search_path = pg_catalog;
SET LOCAL lock_timeout = '5s';
SET LOCAL statement_timeout = '60s';
SELECT pg_advisory_xact_lock(hashtextextended('collection_claim:finney:71', 0));

CREATE TEMP TABLE ranked_schema_acl ON COMMIT DROP AS
 SELECT nspacl,has_schema_privilege('lab_arena_owner','public','CREATE') AS had_create
 FROM pg_namespace WHERE nspname='public';
GRANT CREATE ON SCHEMA public TO lab_arena_owner;

CREATE TABLE IF NOT EXISTS public.collection_evaluation_rosters (
 batch_id text PRIMARY KEY CHECK (batch_id ~ '^pool-[0-9a-f]{64}$'),
 namespace text NOT NULL CHECK (namespace = 'evaluation'),
 purpose text NOT NULL CHECK (purpose = 'evaluation_chat_v1'),
 route_map jsonb NOT NULL CHECK (jsonb_typeof(route_map) = 'object'),
 slot_caps jsonb NOT NULL CHECK (jsonb_typeof(slot_caps) = 'object'),
 canary_slots integer[] NOT NULL CHECK (
   cardinality(canary_slots) = 2 AND canary_slots[1] = 0 AND canary_slots[2] = 1
 ),
 max_unique_requests integer NOT NULL CHECK (max_unique_requests = 64),
 created_at timestamptz NOT NULL DEFAULT clock_timestamp()
);
ALTER TABLE public.collection_evaluation_rosters OWNER TO lab_arena_owner;
ALTER TABLE public.collection_evaluation_rosters ENABLE ROW LEVEL SECURITY;
REVOKE ALL ON public.collection_evaluation_rosters FROM PUBLIC,anon,authenticated,service_role,lab_arena_service;

-- The row is the owner-approved data-only policy. It is intentionally separate
-- from the measured vault and can be replaced by a future roster migration.
INSERT INTO public.collection_evaluation_rosters
 (batch_id,namespace,purpose,route_map,slot_caps,canary_slots,max_unique_requests)
 VALUES (
  'pool-cdee88411edaf34cfb9253409c5296d564935aeaf0d4bd493682514521a6c8aa',
  'evaluation', 'evaluation_chat_v1',
  '{"anthropic/claude-opus-5.5":"google-vertex/global","anthropic/claude-sonnet-5.5":"google-vertex/global"}'::jsonb,
  '{"anthropic/claude-opus-5.5":7770000,"anthropic/claude-sonnet-5.5":3890000}'::jsonb,
  ARRAY[0,1], 64
 )
 ON CONFLICT (batch_id) DO NOTHING;
DO $roster_check$
BEGIN
 IF NOT EXISTS (
   SELECT FROM public.collection_evaluation_rosters
   WHERE batch_id='pool-cdee88411edaf34cfb9253409c5296d564935aeaf0d4bd493682514521a6c8aa'
     AND namespace='evaluation' AND purpose='evaluation_chat_v1'
     AND route_map='{"anthropic/claude-opus-5.5":"google-vertex/global","anthropic/claude-sonnet-5.5":"google-vertex/global"}'::jsonb
     AND slot_caps='{"anthropic/claude-opus-5.5":7770000,"anthropic/claude-sonnet-5.5":3890000}'::jsonb
     AND canary_slots=ARRAY[0,1] AND max_unique_requests=64
 ) THEN RAISE EXCEPTION 'ranked evaluation roster differs from the owner-approved preimage'; END IF;
END $roster_check$;

DROP TRIGGER IF EXISTS collection_evaluation_roster_immutable ON public.collection_evaluation_rosters;
CREATE TRIGGER collection_evaluation_roster_immutable
 BEFORE UPDATE OR DELETE ON public.collection_evaluation_rosters
 FOR EACH ROW EXECUTE FUNCTION public.lab_arena_append_only_v1();

CREATE OR REPLACE FUNCTION public.collection_evaluation_canary_complete_v1(p_batch text)
RETURNS boolean LANGUAGE plpgsql STABLE SECURITY DEFINER SET search_path = pg_catalog AS $$
DECLARE complete boolean;
BEGIN
 -- Both fixed canary slots must be paid, accepted evidence jobs. A rejected
 -- or failed job, a swapped slot, or an unresolved native call cannot open
 -- the remainder.
 SELECT bool_and(
   j.job_id IS NOT NULL
   AND j.status='accepted'
   AND j.finished_at IS NOT NULL
   AND j.artifact_sha256 IS NOT NULL
   AND j.quality IS NOT DISTINCT FROM jsonb_build_object(
     'training_status','evaluation_only','payment_rule','verified_actual_cost_v1')
   AND j.model IS NOT DISTINCT FROM (CASE WHEN s.slot % 2 = 0
       THEN 'anthropic/claude-sonnet-5.5' ELSE 'anthropic/claude-opus-5.5' END)
   AND j.scenario_id IS NOT DISTINCT FROM format('RP-s%s',(s.slot / 2) + 1)
   AND public.collection_verified_generator_bill_v1(j.job_id) IS NOT NULL
 ) INTO complete
 FROM (VALUES (0::bigint),(1::bigint)) AS s(slot)
 LEFT JOIN public.collection_jobs j
   ON j.batch_id=p_batch AND j.slot=s.slot;
 RETURN coalesce(complete,false);
END $$;

-- Extend the installed allocator in place. Its normal credit, lease, rank and
-- epoch accounting remain authoritative. Changes abort on a different predecessor.
CREATE OR REPLACE FUNCTION pg_temp.ranked_patch(fn regprocedure, marker text, replacement text, occurrences integer DEFAULT 1)
RETURNS void LANGUAGE plpgsql AS $$
DECLARE definition text; authority jsonb;
BEGIN
 SELECT pg_get_functiondef(oid),to_jsonb(p)-'prosrc' INTO STRICT definition,authority
 FROM pg_proc p WHERE oid=fn AND proowner='lab_arena_owner'::regrole AND prosecdef;
 IF cardinality(string_to_array(definition,replacement))=occurrences+1 THEN RETURN; END IF;
 IF cardinality(string_to_array(definition,marker))<>occurrences+1 THEN
   RAISE EXCEPTION 'unexpected evaluation predecessor in % near %',fn,left(marker,80);
 END IF;
 EXECUTE replace(definition,marker,replacement);
 IF (SELECT to_jsonb(p)-'prosrc' FROM pg_proc p WHERE oid=fn) IS DISTINCT FROM authority THEN
   RAISE EXCEPTION 'evaluation function authority changed in %',fn;
 END IF;
END $$;

DO $allocator$
DECLARE
 pack constant text := 'pool-cdee88411edaf34cfb9253409c5296d564935aeaf0d4bd493682514521a6c8aa';
 icp constant text := 'pool-e1230b4a3b15ef6dbf9646881e33235e67ed1b9161f7d46541c4609034b3183d';
 sonnet constant text := 'anthropic/claude-sonnet-5.5';
 opus constant text := 'anthropic/claude-opus-5.5';
 source constant text := 'eb6e0f79399c87782ad12f0c1749a2e66efb9736';
 terms constant text := 'sha256:1655fcba4ba721aa1559c073e1430853450b1771ebf2dea7c74c5a74c4768df1';
 claim regprocedure:='public.collection_governed_claim_v1(uuid,text,text,text,text,jsonb,jsonb,jsonb,jsonb,text,text,bigint,jsonb)'::regprocedure;
 reward regprocedure:='public.collection_reward_job_guard_v1()'::regprocedure;
 bill regprocedure:='public.collection_verified_generator_bill_v1(uuid)'::regprocedure;
 scenarios_doc jsonb; models_doc jsonb;
 prices_doc jsonb:=jsonb_build_object(sonnet,0,opus,0);
 policy public.collection_evaluation_rosters; marker text; current_scope text;
BEGIN
 SELECT * INTO STRICT policy FROM public.collection_evaluation_rosters WHERE batch_id=pack;
 SELECT jsonb_agg(format('RP-s%s',slot/2+1) ORDER BY slot),
        jsonb_agg(CASE WHEN slot%2=0 THEN sonnet ELSE opus END ORDER BY slot)
 INTO scenarios_doc,models_doc FROM generate_series(0,71) slots(slot);
 INSERT INTO public.collection_batches(batch_id,mode,harness_commit,scenario_ids,models,prices,budgets,experiment_terms_hash)
 VALUES(pack,'live',source,scenarios_doc,models_doc,prices_doc,policy.slot_caps,terms) ON CONFLICT DO NOTHING;
 IF NOT EXISTS (SELECT FROM public.collection_batches b WHERE b.batch_id=pack AND
     (b.mode,b.harness_commit,b.scenario_ids,b.models,b.prices,b.budgets,b.experiment_terms_hash)=
     ('live',source,scenarios_doc,models_doc,prices_doc,policy.slot_caps,terms)) THEN RAISE EXCEPTION 'ranked batch differs'; END IF;

 marker:='scenario text; job public.collection_jobs;';
 PERFORM pg_temp.ranked_patch(claim,marker,format('ranked_wave boolean := p_batch=%L; ',pack)||marker);
 marker:=' IF jsonb_typeof(p_scenarios) IS DISTINCT FROM ''array''';
 PERFORM pg_temp.ranked_patch(claim,marker,format($guard$
 IF ranked_wave AND (p_mode IS DISTINCT FROM 'live' OR p_commit IS DISTINCT FROM %L OR p_terms_hash IS DISTINCT FROM %L
     OR p_routes IS DISTINCT FROM %L::jsonb OR (p_expected_model IS NOT NULL AND p_expected_model NOT IN (%L,%L)))
 THEN RETURN jsonb_build_object('error','invalid_ranked_measurement'); END IF;
$guard$,source,terms,policy.route_map,sonnet,opus)||marker);
 PERFORM pg_temp.ranked_patch(claim,'CASE WHEN icp_wave THEN true WHEN research_pool',
   'CASE WHEN (icp_wave OR ranked_wave) THEN true WHEN research_pool',2);
 PERFORM pg_temp.ranked_patch(claim,'NOT icp_wave AND m.id NOT IN','NOT (icp_wave OR ranked_wave) AND m.id NOT IN');
 marker:='AND (NOT icp_wave OR EXISTS (SELECT FROM public.collection_selected_slots chosen';
 PERFORM pg_temp.ranked_patch(claim,marker,$guard$AND (NOT ranked_wave OR (
     EXISTS (SELECT FROM public.collection_selected_slots chosen WHERE chosen.batch_id=p_batch AND chosen.slot=candidate.slot
       AND chosen.draw_cap=(p_budgets->>(p_models->>candidate.slot))::bigint)
     AND (candidate.slot<2 OR public.collection_evaluation_canary_complete_v1(p_batch)))) $guard$||marker);
 marker:=' IF p_expected_model IS NULL THEN RETURN jsonb_build_object(''model'',generator); END IF;';
 PERFORM pg_temp.ranked_patch(claim,marker,$guard$ IF ranked_wave AND (
     NOT EXISTS (SELECT FROM public.collection_selected_slots chosen WHERE chosen.batch_id=p_batch AND chosen.slot=n
       AND chosen.draw_cap=(p_budgets->>generator)::bigint)
     OR (n>=2 AND NOT public.collection_evaluation_canary_complete_v1(p_batch))) THEN RETURN NULL; END IF;
$guard$||marker);
 PERFORM pg_temp.ranked_patch(claim,'AND (NOT icp_wave OR o.ciphertext_b64 LIKE ''lov1.%'')',
   $guard$AND (NOT icp_wave OR o.ciphertext_b64 LIKE 'lov1.%')
     AND (NOT ranked_wave OR (o.ciphertext_b64 LIKE 'lov1.%'
       AND r.consent#>>'{body,terms_sha256}'='sha256:ad3c7fc141272eb55170f846c3d1437d11e407be7335614df00b9b4233ae554d'))$guard$,2);
 marker:=format('j.deepline_key_id IS NULL AND j.batch_id<>%L',icp);
 PERFORM pg_temp.ranked_patch(bill,marker,format('j.deepline_key_id IS NULL AND j.batch_id NOT IN (%L,%L)',icp,pack));
 marker:=format('NEW.quality->>''training_status''=''evaluation_only'' AND NEW.batch_id<>%L',icp);
 PERFORM pg_temp.ranked_patch(reward,marker,format('NEW.quality->>''training_status''=''evaluation_only'' AND NEW.batch_id NOT IN (%L,%L)',icp,pack));
 marker:=' ELSE NEW.quality->>''training_status'' IN (''accepted'',''code_rejected'') END';
 PERFORM pg_temp.ranked_patch(reward,marker,format($guard$
 WHEN NEW.batch_id=%L THEN NEW.quality='{"training_status":"evaluation_only","payment_rule":"verified_actual_cost_v1"}'::jsonb
   AND (SELECT count(*) BETWEEN 1 AND 64 AND bool_and(c.request_id ~ '^eval-([0-9]|[1-5][0-9]|6[0-3])$' AND c.key_id IS NOT NULL)
        FROM public.collection_calls c WHERE c.job_id=NEW.job_id)
   AND public.collection_verified_generator_bill_v1(NEW.job_id) IS NOT NULL
$guard$,pack)||marker);
 SELECT pg_get_expr(conbin,conrelid) INTO STRICT current_scope FROM pg_constraint
 WHERE conrelid='public.collection_jobs'::regclass AND conname='collection_synthetic_key_scope' AND contype='c';
 IF strpos(current_scope,pack)=0 THEN
   ALTER TABLE public.collection_jobs DROP CONSTRAINT collection_synthetic_key_scope;
   EXECUTE format($guard$ALTER TABLE public.collection_jobs ADD CONSTRAINT collection_synthetic_key_scope CHECK ((%s) OR
     (batch_id=%L AND mode='live' AND slot BETWEEN 0 AND 71 AND scenario_id='RP-s'||(slot/2+1)::text
      AND model=CASE WHEN slot%%2=0 THEN %L ELSE %L END AND budget_microusd=CASE WHEN slot%%2=0 THEN 3890000 ELSE 7770000 END
      AND deepline_key_id IS NULL AND reward_rate_bps IS NOT DISTINCT FROM 13000)) NOT VALID$guard$,current_scope,pack,sonnet,opus);
 END IF;
END $allocator$;

-- Admit the provider-inference consent as one explicit OpenRouter shape at
-- enrollment. Legacy sales-sandbox grants remain byte-for-byte governed by
-- their existing allowlist; no other task scope or provider is widened.
DO $provider_registration$
DECLARE reg regprocedure:='public.collection_register_v1(uuid,text,text,text,jsonb,bigint,jsonb,jsonb)'::regprocedure;
BEGIN
 PERFORM pg_temp.ranked_patch(reg,
 $old$AND (p_consent->'body')-ARRAY['terms_sha256','task_scope','credentials_sha256','priority','spend_limit_microusd','replaces_registration_id']='{}'::jsonb
      AND p_consent#>>'{body,terms_sha256}'='sha256:ad3c7fc141272eb55170f846c3d1437d11e407be7335614df00b9b4233ae554d'$old$,
 $new$AND (
       (p_consent->'body')-ARRAY['terms_sha256','task_scope','credentials_sha256','priority','spend_limit_microusd','replaces_registration_id']='{}'::jsonb
       OR (
        (p_consent->'body')-ARRAY['terms_sha256','task_scope','credentials_sha256','priority','spend_limit_microusd','replaces_registration_id','provider_inference_consent_sha256','provider_inference_consent']='{}'::jsonb
        AND p_consent->'body' ?& ARRAY['provider_inference_consent_sha256','provider_inference_consent']
        AND p_consent#>>'{body,provider_inference_consent_sha256}' ~ '^sha256:[a-f0-9]{64}$'
        AND jsonb_typeof(p_consent#>'{body,provider_inference_consent}')='object'
        AND (p_consent#>'{body,provider_inference_consent}')-ARRAY['scope','miner_hotkey','provider','model','region','task_scope','opt_in','spend_limit_microusd']='{}'::jsonb
        AND p_consent#>'{body,provider_inference_consent}' ?& ARRAY['scope','miner_hotkey','provider','model','region','task_scope','opt_in','spend_limit_microusd']
        AND p_openrouter->>'ciphertext_b64' LIKE 'lov1.%'
        AND p_consent#>>'{body,provider_inference_consent_sha256}'=(
          SELECT 'sha256:'||encode(extensions.digest(convert_to(
            '{'||string_agg(to_json(key)::text||':'||value::text,',' ORDER BY key COLLATE "C")||'}','UTF8'),'sha256'),'hex')
          FROM jsonb_each(CASE WHEN jsonb_typeof(p_consent#>'{body,provider_inference_consent}')='object'
            THEN p_consent#>'{body,provider_inference_consent}' ELSE '{}'::jsonb END))
        AND p_consent#>>'{body,provider_inference_consent,scope}'='leadpoet.provider_inference.v1'
        AND p_consent#>>'{body,provider_inference_consent,miner_hotkey}'=p_hotkey
        AND p_consent#>>'{body,provider_inference_consent,provider}'='openrouter'
        AND jsonb_typeof(p_consent#>'{body,provider_inference_consent,model}')='string'
        AND p_consent#>>'{body,provider_inference_consent,model}' ~ '^(\*|[A-Za-z0-9][A-Za-z0-9._/-]{0,159})$'
        AND p_consent#>>'{body,provider_inference_consent,region}'='global'
        AND p_consent#>>'{body,provider_inference_consent,task_scope}'='sales_sandbox'
        AND p_consent#>'{body,provider_inference_consent,opt_in}'='true'::jsonb
        AND jsonb_typeof(p_consent#>'{body,provider_inference_consent,spend_limit_microusd}')='number'
        AND p_consent#>>'{body,provider_inference_consent,spend_limit_microusd}'=p_cap::text
       )
      )
      AND p_consent#>>'{body,terms_sha256}'='sha256:ad3c7fc141272eb55170f846c3d1437d11e407be7335614df00b9b4233ae554d'$new$,
 1);
END $provider_registration$;

-- Keep a single implementation for the atomic reservation and key validation.
-- Only owner-controlled admission functions can invoke the inner dispatcher.
DO $dispatch$
BEGIN
 IF to_regprocedure('public.collection_dispatch_vault_reservation_v1(uuid,text,text,text,text,text,text,text,bigint,uuid)') IS NULL THEN
   ALTER FUNCTION public.collection_consume_vault_call_v1(uuid,text,text,text,text,text,text,text,bigint,uuid)
     RENAME TO collection_dispatch_vault_reservation_v1;
 END IF;
END $dispatch$;
REVOKE ALL ON FUNCTION public.collection_dispatch_vault_reservation_v1(uuid,text,text,text,text,text,text,text,bigint,uuid)
 FROM PUBLIC,anon,authenticated,service_role,lab_arena_service;
CREATE OR REPLACE FUNCTION public.collection_consume_vault_call_v1(
 p_job uuid,p_lease text,p_request text,p_hash text,p_envelope_hash text,p_hotkey text,
 p_model text,p_route text,p_minimum bigint,p_boot uuid)
RETURNS jsonb LANGUAGE plpgsql SECURITY DEFINER SET search_path=pg_catalog AS $$
BEGIN
 IF p_request LIKE 'eval-%' OR p_request LIKE 'inference-%' OR EXISTS (
   SELECT FROM public.collection_jobs j JOIN public.collection_evaluation_rosters r USING(batch_id) WHERE j.job_id=p_job
 ) THEN RETURN NULL; END IF;
 RETURN public.collection_dispatch_vault_reservation_v1(
   p_job,p_lease,p_request,p_hash,p_envelope_hash,p_hotkey,p_model,p_route,p_minimum,p_boot);
END $$;
ALTER FUNCTION public.collection_consume_vault_call_v1(uuid,text,text,text,text,text,text,text,bigint,uuid) OWNER TO lab_arena_owner;
REVOKE ALL ON FUNCTION public.collection_consume_vault_call_v1(uuid,text,text,text,text,text,text,text,bigint,uuid)
 FROM PUBLIC,anon,authenticated,service_role;
GRANT EXECUTE ON FUNCTION public.collection_consume_vault_call_v1(uuid,text,text,text,text,text,text,text,bigint,uuid) TO lab_arena_service;

CREATE OR REPLACE FUNCTION public.collection_evaluation_job_guard_v1()
RETURNS trigger LANGUAGE plpgsql SECURITY DEFINER SET search_path = pg_catalog AS $$
DECLARE e public.collection_evaluation_rosters; b public.collection_batches;
BEGIN
 SELECT * INTO e FROM public.collection_evaluation_rosters WHERE batch_id=NEW.batch_id;
 IF NOT FOUND THEN RETURN NEW; END IF;
 SELECT * INTO b FROM public.collection_batches WHERE batch_id=NEW.batch_id;
 IF NOT FOUND OR NEW.mode <> 'live' OR jsonb_array_length(b.models) <> 72
    OR jsonb_array_length(b.scenario_ids) <> 72 OR NEW.slot < 0
    OR NEW.slot >= 72 OR NEW.attempt IS DISTINCT FROM 1 THEN
   RAISE EXCEPTION 'ranked evaluation job is outside the frozen roster';
 END IF;
 IF NEW.model IS DISTINCT FROM (CASE WHEN NEW.slot % 2 = 0
       THEN 'anthropic/claude-sonnet-5.5' ELSE 'anthropic/claude-opus-5.5' END)
    OR NEW.scenario_id IS DISTINCT FROM format('RP-s%s',(NEW.slot / 2) + 1)
    OR b.models->(NEW.slot::integer) IS DISTINCT FROM to_jsonb(NEW.model)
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

CREATE OR REPLACE FUNCTION public.collection_evaluation_governed_guard_v1()
RETURNS trigger LANGUAGE plpgsql SECURITY DEFINER SET search_path = pg_catalog AS $$
DECLARE roster public.collection_evaluation_rosters; j public.collection_jobs;
BEGIN
 SELECT r.* INTO roster FROM public.collection_evaluation_rosters r
 JOIN public.collection_jobs x ON x.batch_id=r.batch_id WHERE x.job_id=NEW.job_id;
 IF NOT FOUND THEN RETURN NEW; END IF;
 SELECT * INTO j FROM public.collection_jobs WHERE job_id=NEW.job_id;
 IF NEW.model IS DISTINCT FROM j.model OR NEW.route IS DISTINCT FROM roster.route_map->>NEW.model
    OR NEW.route IS NULL OR NEW.route !~ '^[a-z0-9._/-]{1,100}$' THEN
   RAISE EXCEPTION 'ranked evaluation route differs from the frozen roster';
 END IF;
 RETURN NEW;
END $$;

CREATE OR REPLACE FUNCTION public.collection_evaluation_settlement_guard_v1()
RETURNS trigger LANGUAGE plpgsql SECURITY DEFINER SET search_path = pg_catalog AS $$
BEGIN
 IF EXISTS (SELECT FROM public.collection_evaluation_rosters WHERE batch_id=NEW.batch_id)
    AND NEW.status IN ('accepted','rejected')
    AND NEW.quality IS DISTINCT FROM jsonb_build_object(
      'training_status','evaluation_only','payment_rule','verified_actual_cost_v1') THEN
   RAISE EXCEPTION 'ranked evaluation jobs cannot enter training settlement';
 END IF;
 RETURN NEW;
END $$;

DROP TRIGGER IF EXISTS collection_evaluation_job_guard ON public.collection_jobs;
CREATE TRIGGER collection_evaluation_job_guard
 BEFORE INSERT ON public.collection_jobs
 FOR EACH ROW EXECUTE FUNCTION public.collection_evaluation_job_guard_v1();
DROP TRIGGER IF EXISTS collection_evaluation_settlement_guard ON public.collection_jobs;
CREATE TRIGGER collection_evaluation_settlement_guard
 BEFORE UPDATE OF status,quality ON public.collection_jobs
 FOR EACH ROW EXECUTE FUNCTION public.collection_evaluation_settlement_guard_v1();
DROP TRIGGER IF EXISTS collection_evaluation_governed_guard ON public.collection_governed_jobs;
CREATE TRIGGER collection_evaluation_governed_guard
 BEFORE INSERT ON public.collection_governed_jobs
 FOR EACH ROW EXECUTE FUNCTION public.collection_evaluation_governed_guard_v1();

CREATE OR REPLACE FUNCTION public.collection_consume_evaluation_request_v1(
 p_job uuid,p_lease text,p_request text,p_hash text,p_envelope_hash text,p_hotkey text,
 p_model text,p_route text,p_minimum bigint,p_boot uuid,p_batch text,p_scenario text,
 p_previous_transcript_prefix_sha256 text,p_previous_assistant_content_sha256 text)
RETURNS jsonb LANGUAGE plpgsql SECURITY DEFINER SET search_path = pg_catalog AS $$
DECLARE e public.collection_evaluation_rosters; j public.collection_jobs; b public.collection_batches;
  turn_number integer;
BEGIN
 IF p_request IS NULL OR p_request !~ '^eval-([0-9]|[1-5][0-9]|6[0-3])$' OR p_batch IS NULL THEN RETURN NULL; END IF;
 turn_number:=substring(p_request from 6)::integer;
 IF NOT EXISTS (SELECT FROM public.collection_evaluation_rosters WHERE batch_id=p_batch)
    OR NOT EXISTS (SELECT FROM public.collection_batches WHERE batch_id=p_batch AND mode='live') THEN
   RETURN NULL;
 END IF;
 SELECT * INTO e FROM public.collection_evaluation_rosters WHERE batch_id=p_batch;
 SELECT * INTO b FROM public.collection_batches WHERE batch_id=p_batch AND mode='live';
 SELECT * INTO j FROM public.collection_jobs WHERE job_id=p_job AND batch_id=p_batch
   AND mode='live' AND status='running' AND lease_token_hash=p_lease
   AND miner_hotkey=p_hotkey AND model=p_model AND lease_expires_at>clock_timestamp()
   FOR UPDATE;
 IF NOT FOUND OR e.namespace <> 'evaluation' OR e.purpose <> 'evaluation_chat_v1'
    OR jsonb_array_length(b.models) <> 72 OR jsonb_array_length(b.scenario_ids) <> 72
    OR j.slot < 0 OR j.slot >= 72
    OR j.model IS DISTINCT FROM (CASE WHEN j.slot % 2 = 0
       THEN 'anthropic/claude-sonnet-5.5' ELSE 'anthropic/claude-opus-5.5' END)
    OR j.scenario_id IS DISTINCT FROM format('RP-s%s',(j.slot / 2) + 1)
    OR b.models->(j.slot::integer) IS DISTINCT FROM to_jsonb(p_model)
    OR b.scenario_ids->(j.slot::integer) IS DISTINCT FROM to_jsonb(j.scenario_id)
    OR j.scenario_id IS DISTINCT FROM p_scenario
    OR e.route_map->>p_model IS DISTINCT FROM p_route
    OR e.slot_caps->>p_model IS DISTINCT FROM j.budget_microusd::text
    OR p_minimum IS NULL OR p_minimum < 1 OR p_minimum > j.budget_microusd THEN RETURN NULL; END IF;
 IF j.slot <> ALL(e.canary_slots) AND NOT public.collection_evaluation_canary_complete_v1(p_batch) THEN RETURN NULL; END IF;
 IF turn_number >= e.max_unique_requests THEN RETURN NULL; END IF;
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
 -- Reuse the canonical encrypted-key, reservation, single-dispatch and bill path.
 RETURN public.collection_dispatch_vault_reservation_v1(
   p_job,p_lease,p_request,p_hash,p_envelope_hash,p_hotkey,p_model,p_route,p_minimum,p_boot);
END $$;

-- Generic provider inference is admitted only through the authenticated
-- gateway claim below.  It deliberately reuses the existing live-job,
-- encrypted-key, native reservation, and single-use dispatch authorities;
-- it does not create a provider, payer, reward, or retention path.
CREATE OR REPLACE FUNCTION public.collection_consume_provider_inference_v1(p_claim jsonb)
RETURNS jsonb LANGUAGE plpgsql SECURITY DEFINER SET search_path=pg_catalog AS $$
DECLARE
 j public.collection_jobs;
 r public.collection_registrations;
 k public.collection_keys;
 g public.collection_governed_jobs;
 c public.collection_calls;
 dispatch jsonb;
 v_job_id uuid;
 v_boot uuid;
 v_request text;
 v_request_hash text;
 v_envelope_hash text;
 v_provider_route text;
 v_max_charge bigint;
 v_spend_limit bigint;
 v_reserved_total bigint;
BEGIN
 IF jsonb_typeof(p_claim) IS DISTINCT FROM 'object'
    OR jsonb_typeof(p_claim->'liability') IS DISTINCT FROM 'object'
    OR jsonb_typeof(p_claim->'consent') IS DISTINCT FROM 'object'
    OR p_claim->>'namespace' IS DISTINCT FROM 'provider_inference'
    OR p_claim->>'purpose' IS DISTINCT FROM 'provider_inference_v1'
    OR p_claim->>'provider' IS DISTINCT FROM 'openrouter'
    OR p_claim->>'method' IS DISTINCT FROM 'POST'
    OR p_claim->>'route' IS DISTINCT FROM '/api/v1/chat/completions'
    OR p_claim->>'opt_in' IS DISTINCT FROM 'true'
    OR p_claim->>'workflow' IS NULL
     OR p_claim->>'task_scope' IS DISTINCT FROM 'sales_sandbox'
     OR p_claim->>'region' IS DISTINCT FROM 'global'
    OR p_claim->>'request' IS NULL
    OR p_claim->>'request' !~ '^inference-[A-Za-z0-9][A-Za-z0-9._:-]{0,127}$'
    OR p_claim->>'miner_hotkey' IS NULL
    OR p_claim->>'miner_hotkey' !~ '^[1-9A-HJ-NP-Za-km-z]{46,48}$'
    OR p_claim->>'consent_sha256' !~ '^sha256:[0-9a-f]{64}$'
    OR p_claim->>'envelope_hash' !~ '^sha256:[0-9a-f]{64}$'
    OR p_claim->>'request_hash' !~ '^sha256:[0-9a-f]{64}$'
    OR p_claim#>>'{liability,provider_route}' IS NULL
    OR p_claim#>>'{liability,provider_route}' !~ '^[a-z0-9][a-z0-9._/-]{0,127}$'
    OR p_claim#>>'{liability,max_charge_microusd}' !~ '^[1-9][0-9]{0,11}$'
 THEN RETURN NULL; END IF;

 v_request:=p_claim->>'request';
 v_request_hash:=substring(p_claim->>'request_hash' from 8);
 v_envelope_hash:=substring(p_claim->>'envelope_hash' from 8);
 v_provider_route:=p_claim#>>'{liability,provider_route}';
 BEGIN
   v_job_id:=(p_claim->>'job')::uuid;
   v_boot:=(p_claim->>'boot')::uuid;
   v_max_charge:=(p_claim#>>'{liability,max_charge_microusd}')::bigint;
 EXCEPTION WHEN invalid_text_representation OR numeric_value_out_of_range THEN
   RETURN NULL;
 END;
 IF v_job_id IS NULL OR v_boot IS NULL OR v_max_charge<1 THEN RETURN NULL; END IF;

 -- Registration rows store the signed consent JSON, not a separate consent
 -- digest column. The measured gateway independently binds consent_sha256 to
 -- that canonical consent; this exact hash plus full public metadata check
 -- prevents SQL from accepting a different scope, model, or payer.
 IF p_claim->'consent'->>'provider' IS DISTINCT FROM 'openrouter'
    OR p_claim->'consent'->>'miner_hotkey' IS DISTINCT FROM p_claim->>'miner_hotkey'
    OR p_claim->'consent'->>'task_scope' IS DISTINCT FROM p_claim->>'task_scope'
     OR p_claim->'consent'->>'model' NOT IN (p_claim->>'model','*')
     OR p_claim->'consent'->>'region' IS DISTINCT FROM 'global'
    OR (p_claim->'consent'->>'opt_in') IS DISTINCT FROM 'true'
 THEN RETURN NULL; END IF;

 SELECT x.* INTO j FROM public.collection_jobs x
  WHERE x.job_id=v_job_id AND x.mode='live' AND x.status='running'
   AND x.batch_id=p_claim->>'workflow'
   AND x.miner_hotkey=p_claim->>'miner_hotkey'
   AND x.model=p_claim->>'model'
   AND x.lease_token_hash=p_claim->>'lease'
   AND x.lease_expires_at>clock_timestamp()
 FOR UPDATE;
 IF NOT FOUND OR j.batch_id='pool-e1230b4a3b15ef6dbf9646881e33235e67ed1b9161f7d46541c4609034b3183d'
    OR EXISTS (SELECT FROM public.collection_evaluation_rosters e WHERE e.batch_id=j.batch_id)
 THEN RETURN NULL; END IF;

 -- Only a real, currently selected subnet slot may use this authority.
 IF NOT EXISTS (
   SELECT FROM public.collection_selected_slots s
   WHERE s.batch_id=j.batch_id AND s.slot=j.slot AND coalesce(s.draw_cap,0)>=v_max_charge
 ) THEN RETURN NULL; END IF;

 SELECT * INTO r FROM public.collection_registrations
 WHERE registration_id=j.registration_id AND miner_hotkey=j.miner_hotkey
   AND mode='live' AND revoked_at IS NULL FOR UPDATE;
 IF NOT FOUND
    OR r.consent#>>'{body,task_scope}' IS DISTINCT FROM p_claim->>'task_scope'
    OR r.consent#>>'{body,provider_inference_consent_sha256}' IS DISTINCT FROM p_claim->>'consent_sha256'
    OR r.consent#>'{body,provider_inference_consent}' IS DISTINCT FROM p_claim->'consent'
 THEN RETURN NULL; END IF;

 BEGIN
    v_spend_limit:=(r.consent#>>'{body,spend_limit_microusd}')::bigint;
 EXCEPTION WHEN invalid_text_representation OR numeric_value_out_of_range THEN
   RETURN NULL;
 END;
 IF v_spend_limit IS NULL OR v_spend_limit<v_max_charge THEN RETURN NULL; END IF;

 SELECT * INTO k FROM public.collection_keys
 WHERE key_id=j.openrouter_key_id AND registration_id=r.registration_id
   AND miner_hotkey=j.miner_hotkey AND provider='openrouter' AND revoked_at IS NULL
   AND ciphertext_b64 LIKE 'lov1.%'
    AND encode(extensions.digest(convert_to(ciphertext_b64,'UTF8'),'sha256'),'hex')=v_envelope_hash
 FOR UPDATE;
 IF NOT FOUND OR k.daily_cap_microusd<v_max_charge OR k.daily_cap_microusd<>v_spend_limit THEN RETURN NULL; END IF;

 SELECT * INTO g FROM public.collection_governed_jobs
  WHERE job_id=j.job_id AND model=j.model AND route=v_provider_route;
 IF NOT FOUND OR g.route IS NULL THEN RETURN NULL; END IF;

 SELECT * INTO c FROM public.collection_calls
  WHERE job_id=j.job_id AND request_id=v_request AND provider='openrouter'
    AND key_id=k.key_id AND request_hash=v_request_hash
    AND reserved_microusd>=v_max_charge
 FOR UPDATE;
 IF NOT FOUND OR EXISTS (SELECT FROM public.collection_call_receipts x
                          WHERE (x.job_id,x.request_id)=(j.job_id,v_request)) THEN RETURN NULL; END IF;

 SELECT coalesce(sum(coalesce(rx.cost_microusd,x.reserved_microusd)),0) INTO v_reserved_total
 FROM public.collection_calls x
 LEFT JOIN public.collection_call_receipts rx USING(job_id,request_id)
 WHERE x.key_id=k.key_id;
 IF v_reserved_total>v_spend_limit THEN RETURN NULL; END IF;

 dispatch:=public.collection_dispatch_vault_reservation_v1(
   j.job_id,p_claim->>'lease',v_request,v_request_hash,v_envelope_hash,
   p_claim->>'miner_hotkey',j.model,v_provider_route,v_max_charge,v_boot);
 IF dispatch IS NULL OR dispatch->>'authorized' IS DISTINCT FROM 'true'
    OR dispatch->>'request_hash' IS DISTINCT FROM v_request_hash
    OR dispatch->>'boot' IS DISTINCT FROM v_boot::text THEN RETURN NULL; END IF;
 RETURN jsonb_build_object('authorized',true,'boot',v_boot,'request_hash',v_request_hash);
END $$;

DO $acl$
DECLARE f regprocedure;
BEGIN
 FOREACH f IN ARRAY ARRAY[
  'public.collection_evaluation_canary_complete_v1(text)'::regprocedure,
  'public.collection_evaluation_job_guard_v1()'::regprocedure,
  'public.collection_evaluation_governed_guard_v1()'::regprocedure,
  'public.collection_evaluation_settlement_guard_v1()'::regprocedure,
  'public.collection_consume_evaluation_request_v1(uuid,text,text,text,text,text,text,text,bigint,uuid,text,text,text,text)'::regprocedure,
  'public.collection_consume_provider_inference_v1(jsonb)'::regprocedure
 ] LOOP
  EXECUTE format('ALTER FUNCTION %s OWNER TO lab_arena_owner',f);
  EXECUTE format('REVOKE ALL ON FUNCTION %s FROM PUBLIC,anon,authenticated,service_role,lab_arena_service',f);
 END LOOP;
 GRANT EXECUTE ON FUNCTION public.collection_consume_evaluation_request_v1(uuid,text,text,text,text,text,text,text,bigint,uuid,text,text,text,text)
  TO lab_arena_service;
 GRANT EXECUTE ON FUNCTION public.collection_consume_provider_inference_v1(jsonb) TO lab_arena_service;
 ALTER TABLE public.collection_evaluation_rosters ENABLE ROW LEVEL SECURITY;
END $acl$;
NOTIFY pgrst,'reload schema';
DO $restore$
BEGIN
 IF NOT (SELECT had_create FROM pg_temp.ranked_schema_acl) THEN REVOKE CREATE ON SCHEMA public FROM lab_arena_owner; END IF;
 IF (SELECT nspacl FROM pg_temp.ranked_schema_acl) IS DISTINCT FROM (SELECT nspacl FROM pg_namespace WHERE nspname='public') THEN
   RAISE EXCEPTION 'public schema grants changed';
 END IF;
END $restore$;
COMMIT;
ALTER TABLE public.collection_jobs VALIDATE CONSTRAINT collection_synthetic_key_scope;
