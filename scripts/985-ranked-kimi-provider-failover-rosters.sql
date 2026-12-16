-- Register two explicitly routed Kimi failover rosters.
--
-- These rosters are narrow recovery measurements for the five v2 Kimi slots
-- that received an upstream HTTP 429. They never replay a v2 job and they
-- cannot issue a target slot until that failed v2 refusal is present. Only
-- one alternate provider may have an active or accepted target at a time.
BEGIN;
SET LOCAL search_path=pg_catalog;
SET LOCAL lock_timeout='5s';
SET LOCAL statement_timeout='60s';
SELECT pg_advisory_xact_lock(hashtextextended('lab-arena-claim-control',0));
SELECT pg_advisory_xact_lock(hashtextextended('collection_claim:finney:71',0));

CREATE TEMP TABLE eval_985_acl ON COMMIT DROP AS
 SELECT nspacl,has_schema_privilege('lab_arena_owner','public','CREATE') AS had_create
 FROM pg_namespace WHERE nspname='public';
GRANT CREATE ON SCHEMA public TO lab_arena_owner;

DO $register$
DECLARE
  v2 constant text := 'pool-c19195adda52fb71b1750193e0eead358c99bf2e0b730ff6aab415a9fec1d16e';
  v3 constant text := 'pool-4be62dd206c5afc41f9b2dfb0515361fa49f88175f184d7fb37d2b604daa1721';
  v4 constant text := 'pool-c676ce74efb3dbdd73dd395974889e4b3a9cc197944d2f572b0ddb5ee96ea7ae';
  harness constant text := 'eb6e0f79399c87782ad12f0c1749a2e66efb9736';
  terms constant text := 'sha256:1655fcba4ba721aa1559c073e1430853450b1771ebf2dea7c74c5a74c4768df1';
  kimi constant text := 'moonshotai/kimi-k3.1-pro';
  sonnet_model constant text := 'anthropic/claude-sonnet-5.5';
  scenarios jsonb;
  models_json jsonb;
  routes3 jsonb := jsonb_build_object(kimi,'inference-net/mxfp4',sonnet_model,'google-vertex/global');
  routes4 jsonb := jsonb_build_object(kimi,'nebius/fp4',sonnet_model,'google-vertex/global');
  caps jsonb := jsonb_build_object(kimi,2500000,sonnet_model,3890000);
  prices_json jsonb := jsonb_build_object(kimi,0,sonnet_model,0);
  scope record;
  old_marker text;
  new_marker text;
  body text;
  attrs jsonb;
  f regprocedure;
  expected integer;
BEGIN
  IF NOT EXISTS (SELECT FROM public.collection_evaluation_rosters WHERE batch_id=v2)
  THEN RAISE EXCEPTION 'migration 984 must be installed first'; END IF;

  SELECT jsonb_agg(format('RP-s%s',slot/2+1) ORDER BY slot),
         jsonb_agg(CASE WHEN slot%2=0 THEN kimi ELSE sonnet_model END ORDER BY slot)
    INTO scenarios,models_json
    FROM generate_series(0,71) AS slots(slot);

  INSERT INTO public.collection_evaluation_rosters(batch_id,namespace,purpose,route_map,slot_caps,canary_slots,max_unique_requests)
  VALUES
    (v3,'evaluation','evaluation_chat_v1',routes3,caps,ARRAY[0,1],64),
    (v4,'evaluation','evaluation_chat_v1',routes4,caps,ARRAY[0,1],64)
  ON CONFLICT (batch_id) DO NOTHING;
  IF EXISTS (SELECT FROM public.collection_evaluation_rosters r
             WHERE r.batch_id IN (v3,v4)
               AND (r.namespace,r.purpose,r.canary_slots,r.max_unique_requests,r.route_map,r.slot_caps)
                 IS DISTINCT FROM ('evaluation','evaluation_chat_v1',ARRAY[0,1],64,
                   CASE WHEN r.batch_id=v3 THEN routes3 ELSE routes4 END,caps))
  THEN RAISE EXCEPTION 'Kimi failover roster conflict'; END IF;

  INSERT INTO public.collection_batches(batch_id,mode,harness_commit,scenario_ids,models,prices,budgets,experiment_terms_hash)
  VALUES
    (v3,'live',harness,scenarios,models_json,prices_json,caps,terms),
    (v4,'live',harness,scenarios,models_json,prices_json,caps,terms)
  ON CONFLICT (batch_id) DO NOTHING;
  IF EXISTS (SELECT FROM public.collection_batches b
             WHERE b.batch_id IN (v3,v4)
               AND (b.mode,b.harness_commit,b.scenario_ids,b.experiment_terms_hash,b.models,b.prices,b.budgets)
                 IS DISTINCT FROM ('live',harness,scenarios,terms,models_json,prices_json,caps))
  THEN RAISE EXCEPTION 'Kimi failover batch conflict'; END IF;

  -- Extend the finite signed allow-lists from migration 984. The exact marker
  -- catches a stale or partially applied predecessor before changing a guard.
  old_marker := quote_literal('pool-cb959e5e53354895fe17245e42483d9a609f3e0289da4c82eead5db3f38b707c')||','||
                quote_literal('pool-421f3f266207fe4d3d7d0d8db992be6531d522ff778a2ff7da97da16f5f88675')||','||
                quote_literal(v2);
  new_marker := old_marker||','||quote_literal(v3)||','||quote_literal(v4);
  FOR f,expected IN SELECT * FROM (VALUES
    ('public.collection_governed_claim_v1(uuid,text,text,text,text,jsonb,jsonb,jsonb,jsonb,text,text,bigint,jsonb)'::regprocedure,1),
    ('public.collection_verified_generator_bill_v1(uuid)'::regprocedure,1),
    ('public.collection_reward_job_guard_v1()'::regprocedure,2),
    ('public.collection_evaluation_release_v1(text)'::regprocedure,2),
    ('public.collection_consume_evaluation_request_v2(uuid,text,text,text,text,text,text,text,bigint,uuid,text,text,text)'::regprocedure,1),
    ('public.collection_held_evaluation_draws_v1()'::regprocedure,1)
  ) AS target(fn,n) LOOP
    SELECT pg_get_functiondef(p.oid),to_jsonb(p)-'prosrc' INTO STRICT body,attrs
      FROM pg_proc p WHERE p.oid=f AND p.proowner='lab_arena_owner'::regrole;
    IF cardinality(string_to_array(body,old_marker))<>expected+1
    THEN RAISE EXCEPTION 'unexpected 984 predicate predecessor in %',f; END IF;
    IF cardinality(string_to_array(body,new_marker))=expected+1 THEN CONTINUE; END IF;
    IF strpos(body,v3)>0 OR strpos(body,v4)>0 THEN RAISE EXCEPTION 'partial 985 predicate in %',f; END IF;
    EXECUTE replace(body,old_marker,new_marker);
    IF (SELECT to_jsonb(p)-'prosrc' FROM pg_proc p WHERE p.oid=f) IS DISTINCT FROM attrs
    THEN RAISE EXCEPTION 'evaluation function privileges changed in %',f; END IF;
  END LOOP;

  -- Keep all Kimi recovery jobs serialized, including these alternate routes.
  SELECT pg_get_functiondef(p.oid),to_jsonb(p)-'prosrc' INTO STRICT body,attrs
    FROM pg_proc p WHERE p.oid='public.collection_evaluation_release_v1(text)'::regprocedure
      AND p.proowner='lab_arena_owner'::regrole;
  old_marker := format('IF p_batch IN (%L,%L) AND model=%L','pool-cb959e5e53354895fe17245e42483d9a609f3e0289da4c82eead5db3f38b707c',v2,kimi);
  new_marker := format('IF p_batch IN (%L,%L,%L,%L) AND model=%L','pool-cb959e5e53354895fe17245e42483d9a609f3e0289da4c82eead5db3f38b707c',v2,v3,v4,kimi);
  IF strpos(body,new_marker)=0 THEN
    IF cardinality(string_to_array(body,old_marker))<>2 THEN RAISE EXCEPTION 'unexpected serialized Kimi predecessor'; END IF;
    body := replace(body,old_marker,new_marker);
    EXECUTE body;
    IF (SELECT to_jsonb(p)-'prosrc' FROM pg_proc p WHERE p.oid='public.collection_evaluation_release_v1(text)'::regprocedure) IS DISTINCT FROM attrs
    THEN RAISE EXCEPTION 'release function privileges changed'; END IF;
  END IF;

  IF to_regclass('arena_ops.approved_scopes') IS NOT NULL THEN
    FOR scope IN SELECT * FROM (VALUES
      ('7e8b42ffb16198690cab1859237ae346361d78754421056424279ac1da5cb4a5','SN71 ranked Kimi failover v3 canary, two slots',2,6390000),
      ('493e8f1ef1020e95183a607417a4223c20f390944d983d33b040642999eea600','SN71 ranked Kimi failover v3 target RP-s18',1,2500000),
      ('ef3098c8fb5c625f6128d00edd936371e08a6ffe85862aa73ad3daabe9a7839f','SN71 ranked Kimi failover v3 target RP-s19',1,2500000),
      ('a1f1a9a1913b6b78c629f93a31e849ac33dcc2158b5b894c9cd485bba242146e','SN71 ranked Kimi failover v3 target RP-s34',1,2500000),
      ('b267e12a9b82bd5c2a67bf1957692828d1a12a3f4831d7bcb0b05dd8b4e29b32','SN71 ranked Kimi failover v3 target RP-s35',1,2500000),
      ('6b514cb212908a9c9f0fd0b76886246d245cbac292b448d22c47e88f525b2528','SN71 ranked Kimi failover v3 target RP-s36',1,2500000),
      ('407f182e70278e4e504a014b39341d74167ff670ff0580c135cffe67bad0bf0c','SN71 ranked Kimi failover v4 canary, two slots',2,6390000),
      ('c244f3e84742148130af6a0c23886c7db1cd7b73c02619e2aa1a39173d82b5dc','SN71 ranked Kimi failover v4 target RP-s18',1,2500000),
      ('c633bfb90102dccb926dc1785c850e69984e1ea69d2fd9641ad9f4b173026d1e','SN71 ranked Kimi failover v4 target RP-s19',1,2500000),
      ('4e2054776b50ac51957d1eed586f2ba4166f4950a817bd57587381a6255f99c7','SN71 ranked Kimi failover v4 target RP-s34',1,2500000),
      ('a4f4f5e06a51c9604a5aae9020b3253c7bd59e5fce7c7d836c23d14ff6372c31','SN71 ranked Kimi failover v4 target RP-s35',1,2500000),
      ('3f48a7dd6868b3e996fc740900a99ad1031b093cbf80a731f204ede83de45492','SN71 ranked Kimi failover v4 target RP-s36',1,2500000)
    ) AS approved(digest,description,n,cap) LOOP
      INSERT INTO arena_ops.approved_scopes(scope_sha256,purpose,slot_count,max_spend_microusd)
      VALUES(scope.digest,scope.description,scope.n,scope.cap) ON CONFLICT(scope_sha256) DO NOTHING;
      IF NOT EXISTS (SELECT FROM arena_ops.approved_scopes a WHERE a.enabled AND a.scope_sha256=scope.digest
                     AND (a.slot_count,a.max_spend_microusd)=(scope.n,scope.cap))
      THEN RAISE EXCEPTION 'Kimi failover scope conflict'; END IF;
    END LOOP;
  END IF;

  SELECT pg_get_expr(conbin,conrelid) INTO STRICT body FROM pg_constraint
   WHERE conrelid='public.collection_jobs'::regclass AND conname='collection_synthetic_key_scope' AND contype='c';
  IF strpos(body,v3)=0 THEN
    ALTER TABLE public.collection_jobs DROP CONSTRAINT collection_synthetic_key_scope;
    EXECUTE format($constraint$ALTER TABLE public.collection_jobs ADD CONSTRAINT collection_synthetic_key_scope CHECK ((%s)
      OR (batch_id IN (%L,%L) AND mode='live' AND slot IN (0,1,34,36,66,68,70) AND scenario_id='RP-s'||(slot/2+1)::text
          AND model=CASE WHEN slot%%2=0 THEN %L ELSE %L END AND budget_microusd=CASE WHEN slot%%2=0 THEN 2500000 ELSE 3890000 END
          AND deepline_key_id IS NULL AND reward_rate_bps IS NOT DISTINCT FROM 13000)
    ) NOT VALID$constraint$,body,v3,v4,kimi,sonnet_model);
  END IF;
END $register$;

-- Queue-selection guard for target retries. Canaries remain independent. A
-- target may be selected only after the corresponding v2 job failed with a
-- zero or unpriced OpenRouter 429, and only while neither alternate has an active or
-- accepted copy of that target.
CREATE OR REPLACE FUNCTION public.collection_kimi_failover_selection_guard_v1()
RETURNS trigger LANGUAGE plpgsql SECURITY DEFINER SET search_path=pg_catalog AS $guard$
DECLARE
  v2 constant text := 'pool-c19195adda52fb71b1750193e0eead358c99bf2e0b730ff6aab415a9fec1d16e';
  v3 constant text := 'pool-4be62dd206c5afc41f9b2dfb0515361fa49f88175f184d7fb37d2b604daa1721';
  v4 constant text := 'pool-c676ce74efb3dbdd73dd395974889e4b3a9cc197944d2f572b0ddb5ee96ea7ae';
  kimi constant text := 'moonshotai/kimi-k3.1-pro';
BEGIN
  -- The priority RPC holds the shared claim lock. Require an actual
  -- throttle before allowing a second provider to take over a selection.
  IF NEW.slot NOT IN (34,36,66,68,70) THEN
    RAISE EXCEPTION 'not a Kimi failover target';
  END IF;
  IF EXISTS (
    SELECT FROM public.collection_selected_slots s
    LEFT JOIN public.collection_jobs j USING(batch_id,slot)
    WHERE s.batch_id IN (v3,v4) AND s.batch_id<>NEW.batch_id AND s.slot=NEW.slot
      AND NOT EXISTS (
        SELECT FROM public.collection_calls c JOIN public.collection_call_receipts r USING(job_id,request_id)
        WHERE c.job_id=j.job_id AND j.status='failed' AND c.provider='openrouter'
          AND r.http_status=429 AND coalesce(r.cost_microusd,0)=0 AND r.provider_id IS NOT NULL
      )
  ) THEN RAISE EXCEPTION 'Kimi failover target already selected'; END IF;
  IF NOT EXISTS (
    SELECT FROM public.collection_jobs j
    JOIN public.collection_calls c USING(job_id)
    JOIN public.collection_call_receipts r USING(job_id,request_id)
    WHERE j.batch_id=v2 AND j.slot=NEW.slot AND j.model=kimi AND j.status='failed'
      AND j.scenario_id='RP-s'||(NEW.slot/2+1)::text AND c.provider='openrouter'
      AND r.http_status=429 AND coalesce(r.cost_microusd,0)=0 AND r.provider_id IS NOT NULL
  ) THEN RAISE EXCEPTION 'Kimi failover target requires matching v2 HTTP 429 source'; END IF;
  RETURN NEW;
END $guard$;
ALTER FUNCTION public.collection_kimi_failover_selection_guard_v1() OWNER TO lab_arena_owner;
REVOKE ALL ON FUNCTION public.collection_kimi_failover_selection_guard_v1() FROM PUBLIC,anon,authenticated,service_role,lab_arena_service;
DROP TRIGGER IF EXISTS collection_kimi_failover_selection_guard ON public.collection_selected_slots;
CREATE TRIGGER collection_kimi_failover_selection_guard
  BEFORE INSERT OR UPDATE OF batch_id,slot ON public.collection_selected_slots
  FOR EACH ROW WHEN (NEW.slot NOT IN (0,1) AND NEW.batch_id IN (
    'pool-4be62dd206c5afc41f9b2dfb0515361fa49f88175f184d7fb37d2b604daa1721',
    'pool-c676ce74efb3dbdd73dd395974889e4b3a9cc197944d2f572b0ddb5ee96ea7ae'))
  EXECUTE FUNCTION public.collection_kimi_failover_selection_guard_v1();

DO $restore_acl$
DECLARE state record;
BEGIN
 SELECT * INTO STRICT state FROM eval_985_acl;
 IF NOT state.had_create THEN REVOKE CREATE ON SCHEMA public FROM lab_arena_owner; END IF;
 IF (SELECT nspacl FROM pg_namespace WHERE nspname='public') IS DISTINCT FROM state.nspacl THEN
   RAISE EXCEPTION 'public schema privileges changed';
 END IF;
END $restore_acl$;
NOTIFY pgrst,'reload schema';
COMMIT;
ALTER TABLE public.collection_jobs VALIDATE CONSTRAINT collection_synthetic_key_scope;
