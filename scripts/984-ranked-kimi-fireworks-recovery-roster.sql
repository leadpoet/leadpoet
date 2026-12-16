-- Register the second Kimi/Sonnet recovery roster after the DeepInfra canary
-- hit a provider rate limit. The v1 roster and all historical rows remain
-- immutable and continue to be accepted by the guards.
--
-- This migration only registers the new roster and its two signed queue
-- scopes. It does not dispatch jobs.
BEGIN;
SET LOCAL search_path=pg_catalog;
SET LOCAL lock_timeout='5s';
SET LOCAL statement_timeout='60s';
SELECT pg_advisory_xact_lock(hashtextextended('lab-arena-claim-control',0));
SELECT pg_advisory_xact_lock(hashtextextended('collection_claim:finney:71',0));

CREATE TEMP TABLE eval_984_acl ON COMMIT DROP AS
 SELECT nspacl,has_schema_privilege('lab_arena_owner','public','CREATE') AS had_create
 FROM pg_namespace WHERE nspname='public';
GRANT CREATE ON SCHEMA public TO lab_arena_owner;

DO $register$
DECLARE
  v1 constant text := 'pool-cb959e5e53354895fe17245e42483d9a609f3e0289da4c82eead5db3f38b707c';
  v2 constant text := 'pool-c19195adda52fb71b1750193e0eead358c99bf2e0b730ff6aab415a9fec1d16e';
  harness constant text := 'eb6e0f79399c87782ad12f0c1749a2e66efb9736';
  terms constant text := 'sha256:1655fcba4ba721aa1559c073e1430853450b1771ebf2dea7c74c5a74c4768df1';
  kimi constant text := 'moonshotai/kimi-k3.1-pro';
  sonnet_model constant text := 'anthropic/claude-sonnet-5.5';
  scenarios jsonb;
  models_json jsonb;
  routes jsonb := jsonb_build_object(kimi,'fireworks',sonnet_model,'google-vertex/global');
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
  IF NOT EXISTS (SELECT FROM public.collection_evaluation_rosters WHERE batch_id=v1)
  THEN RAISE EXCEPTION 'migration 983 must be installed first'; END IF;

  SELECT jsonb_agg(format('RP-s%s',slot/2+1) ORDER BY slot),
         jsonb_agg(CASE WHEN slot%2=0 THEN kimi ELSE sonnet_model END ORDER BY slot)
    INTO scenarios,models_json
    FROM generate_series(0,71) AS slots(slot);

  INSERT INTO public.collection_evaluation_rosters(batch_id,namespace,purpose,route_map,slot_caps,canary_slots,max_unique_requests)
  VALUES (v2,'evaluation','evaluation_chat_v1',routes,caps,ARRAY[0,1],64)
  ON CONFLICT (batch_id) DO NOTHING;
  IF EXISTS (SELECT FROM public.collection_evaluation_rosters r
             WHERE r.batch_id=v2
               AND (r.namespace,r.purpose,r.canary_slots,r.max_unique_requests,r.route_map,r.slot_caps)
                 IS DISTINCT FROM ('evaluation','evaluation_chat_v1',ARRAY[0,1],64,routes,caps))
  THEN RAISE EXCEPTION 'v2 recovery roster conflict'; END IF;

  INSERT INTO public.collection_batches(batch_id,mode,harness_commit,scenario_ids,models,prices,budgets,experiment_terms_hash)
  VALUES (v2,'live',harness,scenarios,models_json,prices_json,caps,terms)
  ON CONFLICT (batch_id) DO NOTHING;
  IF EXISTS (SELECT FROM public.collection_batches b
             WHERE b.batch_id=v2
               AND (b.mode,b.harness_commit,b.scenario_ids,b.experiment_terms_hash,b.models,b.prices,b.budgets)
                 IS DISTINCT FROM ('live',harness,scenarios,terms,models_json,prices_json,caps))
  THEN RAISE EXCEPTION 'v2 recovery batch conflict'; END IF;

  -- Extend the finite allow-lists without rebuilding them. The v1 and small
  -- recovery registrations are the exact predecessor established by 983.
  old_marker := quote_literal(v1)||','||quote_literal('pool-421f3f266207fe4d3d7d0d8db992be6531d522ff778a2ff7da97da16f5f88675');
  new_marker := old_marker||','||quote_literal(v2);
  FOR f,expected IN SELECT * FROM (VALUES
    ('public.collection_governed_claim_v1(uuid,text,text,text,text,jsonb,jsonb,jsonb,jsonb,text,text,bigint,jsonb)'::regprocedure,1),
    ('public.collection_verified_generator_bill_v1(uuid)'::regprocedure,1),
    ('public.collection_reward_job_guard_v1()'::regprocedure,2),
    ('public.collection_evaluation_release_v1(text)'::regprocedure,2),
    ('public.collection_held_evaluation_draws_v1()'::regprocedure,1)
  ) AS target(fn,n) LOOP
    SELECT pg_get_functiondef(p.oid),to_jsonb(p)-'prosrc' INTO STRICT body,attrs
      FROM pg_proc p WHERE p.oid=f AND p.proowner='lab_arena_owner'::regrole;
    IF cardinality(string_to_array(body,old_marker))<>expected+1
    THEN RAISE EXCEPTION 'unexpected predecessor in %',f; END IF;
    IF cardinality(string_to_array(body,new_marker))=expected+1 THEN CONTINUE; END IF;
    IF strpos(body,v2)>0 THEN RAISE EXCEPTION 'partial v2 predicate in %',f; END IF;
    EXECUTE replace(body,old_marker,new_marker);
    IF (SELECT to_jsonb(p)-'prosrc' FROM pg_proc p WHERE p.oid=f) IS DISTINCT FROM attrs
    THEN RAISE EXCEPTION 'evaluation function privileges changed in %',f; END IF;
  END LOOP;

  -- Keep the serialized Kimi lane for both recovery versions.
  SELECT pg_get_functiondef(p.oid),to_jsonb(p)-'prosrc' INTO STRICT body,attrs
    FROM pg_proc p
   WHERE p.oid='public.collection_evaluation_release_v1(text)'::regprocedure
     AND p.proowner='lab_arena_owner'::regrole;
  IF strpos(body,format('IF p_batch IN (%L,%L) AND model=%L',v1,v2,kimi))=0 THEN
    IF cardinality(string_to_array(body,format('IF p_batch=%L AND model=%L',v1,kimi)))<>2
    THEN RAISE EXCEPTION 'unexpected serialized recovery predecessor'; END IF;
    EXECUTE replace(body,format('IF p_batch=%L AND model=%L',v1,kimi),
                    format('IF p_batch IN (%L,%L) AND model=%L',v1,v2,kimi));
    IF (SELECT to_jsonb(p)-'prosrc' FROM pg_proc p WHERE p.oid='public.collection_evaluation_release_v1(text)'::regprocedure) IS DISTINCT FROM attrs
    THEN RAISE EXCEPTION 'release function privileges changed'; END IF;
  END IF;

  -- Add v2 to the final consume allow-list.
  SELECT pg_get_functiondef(p.oid),to_jsonb(p)-'prosrc' INTO STRICT body,attrs
    FROM pg_proc p
   WHERE p.oid='public.collection_consume_evaluation_request_v2(uuid,text,text,text,text,text,text,text,bigint,uuid,text,text,text)'::regprocedure
     AND p.proowner='lab_arena_owner'::regrole;
  old_marker := quote_literal(v1)||','||quote_literal('pool-421f3f266207fe4d3d7d0d8db992be6531d522ff778a2ff7da97da16f5f88675');
  IF strpos(body,quote_literal(v2))=0 THEN
    IF cardinality(string_to_array(body,old_marker))<>2 THEN RAISE EXCEPTION 'unexpected consume predecessor'; END IF;
    EXECUTE replace(body,old_marker,old_marker||','||quote_literal(v2));
    IF (SELECT to_jsonb(p)-'prosrc' FROM pg_proc p WHERE p.oid='public.collection_consume_evaluation_request_v2(uuid,text,text,text,text,text,text,text,bigint,uuid,text,text,text)'::regprocedure) IS DISTINCT FROM attrs
    THEN RAISE EXCEPTION 'consume wrapper privileges changed'; END IF;
  END IF;

  IF to_regclass('arena_ops.approved_scopes') IS NOT NULL THEN
    FOR scope IN SELECT * FROM (VALUES
      ('93cf3da73d1cbd2be939331a2ae885e6865b022888fd5b15d0c67418a796bc54','SN71 ranked Kimi/Sonnet v2 recovery canary, two slots',2,6390000),
      ('cc4c5fe078518b37c0f175a70621c0947ac0bb7fea4dba392f71d788f85df1e3','SN71 ranked Kimi/Sonnet v2 recovery remainder, 35 targeted slots',35,100010000)
    ) AS approved(digest,description,n,cap) LOOP
      INSERT INTO arena_ops.approved_scopes(scope_sha256,purpose,slot_count,max_spend_microusd)
      VALUES (scope.digest,scope.description,scope.n,scope.cap) ON CONFLICT (scope_sha256) DO NOTHING;
      IF NOT EXISTS (SELECT FROM arena_ops.approved_scopes a WHERE a.enabled AND a.scope_sha256=scope.digest
                   AND (a.slot_count,a.max_spend_microusd)=(scope.n,scope.cap))
      THEN RAISE EXCEPTION 'v2 recovery scope conflict'; END IF;
    END LOOP;
  END IF;

  SELECT pg_get_expr(conbin,conrelid) INTO STRICT body FROM pg_constraint
   WHERE conrelid='public.collection_jobs'::regclass AND conname='collection_synthetic_key_scope' AND contype='c';
  IF strpos(body,v2)=0 THEN
    ALTER TABLE public.collection_jobs DROP CONSTRAINT collection_synthetic_key_scope;
    EXECUTE format($constraint$ALTER TABLE public.collection_jobs
      ADD CONSTRAINT collection_synthetic_key_scope CHECK ((%s)
        OR (batch_id=%L AND mode='live' AND slot BETWEEN 0 AND 71
            AND scenario_id='RP-s'||(slot/2+1)::text
            AND model=CASE WHEN slot%%2=0 THEN %L ELSE %L END
            AND budget_microusd=CASE WHEN slot%%2=0 THEN 2500000 ELSE 3890000 END
            AND deepline_key_id IS NULL AND reward_rate_bps IS NOT DISTINCT FROM 13000)
      ) NOT VALID$constraint$,
      body,v2,kimi,sonnet_model);
  END IF;
END $register$;

DO $restore_acl$
DECLARE state record;
BEGIN
 SELECT * INTO STRICT state FROM eval_984_acl;
 IF NOT state.had_create THEN REVOKE CREATE ON SCHEMA public FROM lab_arena_owner; END IF;
 IF (SELECT nspacl FROM pg_namespace WHERE nspname='public') IS DISTINCT FROM state.nspacl THEN
   RAISE EXCEPTION 'public schema privileges changed';
 END IF;
END $restore_acl$;
NOTIFY pgrst,'reload schema';
COMMIT;
ALTER TABLE public.collection_jobs VALIDATE CONSTRAINT collection_synthetic_key_scope;
