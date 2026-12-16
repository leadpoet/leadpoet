-- Register versioned recovery rosters for the failed ranked probes.
--
-- Register separate receipts for the opening pairs and the missing draws.
-- No jobs are dispatched here. All original attempts and bills are preserved.
BEGIN;
SET LOCAL search_path=pg_catalog;
SET LOCAL lock_timeout='5s';
SET LOCAL statement_timeout='60s';
SELECT pg_advisory_xact_lock(hashtextextended('lab-arena-claim-control',0));
SELECT pg_advisory_xact_lock(hashtextextended('collection_claim:finney:71',0));

CREATE TEMP TABLE eval_983_acl ON COMMIT DROP AS
 SELECT nspacl,has_schema_privilege('lab_arena_owner','public','CREATE') AS had_create
 FROM pg_namespace WHERE nspname='public';
GRANT CREATE ON SCHEMA public TO lab_arena_owner;

DO $register$
DECLARE
  sonnet constant text := 'pool-cb959e5e53354895fe17245e42483d9a609f3e0289da4c82eead5db3f38b707c';
  small constant text := 'pool-421f3f266207fe4d3d7d0d8db992be6531d522ff778a2ff7da97da16f5f88675';
  harness constant text := 'eb6e0f79399c87782ad12f0c1749a2e66efb9736';
  terms constant text := 'sha256:1655fcba4ba721aa1559c073e1430853450b1771ebf2dea7c74c5a74c4768df1';
  kimi constant text := 'moonshotai/kimi-k3.1-pro';
  sonnet_model constant text := 'anthropic/claude-sonnet-5.5';
  small_model constant text := 'thinkingmachines/inkling-2-small';
  nemotron constant text := 'nvidia/nemotron-3.5-super-vl';
  scenarios jsonb;
  kimi_models jsonb;
  small_models jsonb;
  kimi_routes jsonb := jsonb_build_object(kimi,'deepinfra/bf16',sonnet_model,'google-vertex/global');
  small_routes jsonb := jsonb_build_object(small_model,'deepinfra/fp4',nemotron,'deepinfra/fp4');
  kimi_caps jsonb := jsonb_build_object(kimi,2500000,sonnet_model,3890000);
  small_caps jsonb := jsonb_build_object(small_model,500000,nemotron,500000);
  pair_prices jsonb := jsonb_build_object(kimi,0,sonnet_model,0);
  small_prices jsonb := jsonb_build_object(small_model,0,nemotron,0);
  scope record;
  old_marker text;
  new_marker text;
  body text;
  attrs jsonb;
  f regprocedure;
  expected integer;
BEGIN
  IF NOT EXISTS (SELECT FROM public.collection_evaluation_rosters
                 WHERE batch_id='pool-7d5a00261af76a0f2d5fc9d7e9ba6770a9c0d10e5d8ec8d3fc0e144504e98c26')
  THEN RAISE EXCEPTION 'migration 905 must be installed first'; END IF;

  SELECT jsonb_agg(format('RP-s%s',slot/2+1) ORDER BY slot),
         jsonb_agg(CASE WHEN slot%2=0 THEN kimi ELSE sonnet_model END ORDER BY slot),
         jsonb_agg(CASE WHEN slot%2=0 THEN small_model ELSE nemotron END ORDER BY slot)
    INTO scenarios,kimi_models,small_models
    FROM generate_series(0,71) AS slots(slot);

  INSERT INTO public.collection_evaluation_rosters(batch_id,namespace,purpose,route_map,slot_caps,canary_slots,max_unique_requests)
  VALUES
    (sonnet,'evaluation','evaluation_chat_v1',kimi_routes,kimi_caps,ARRAY[0,1],64),
    (small,'evaluation','evaluation_chat_v1',small_routes,small_caps,ARRAY[0,1],64)
  ON CONFLICT (batch_id) DO NOTHING;

  IF EXISTS (SELECT FROM public.collection_evaluation_rosters r
             WHERE r.batch_id IN (sonnet,small)
               AND (r.namespace,r.purpose,r.canary_slots,r.max_unique_requests,r.route_map,r.slot_caps)
                 IS DISTINCT FROM ('evaluation','evaluation_chat_v1',ARRAY[0,1],64,
                   CASE WHEN r.batch_id=sonnet THEN kimi_routes ELSE small_routes END,
                   CASE WHEN r.batch_id=sonnet THEN kimi_caps ELSE small_caps END))
  THEN RAISE EXCEPTION 'recovery roster conflict'; END IF;

  INSERT INTO public.collection_batches(batch_id,mode,harness_commit,scenario_ids,models,prices,budgets,experiment_terms_hash)
  VALUES
    (sonnet,'live',harness,scenarios,kimi_models,pair_prices,kimi_caps,terms),
    (small,'live',harness,scenarios,small_models,small_prices,small_caps,terms)
  ON CONFLICT (batch_id) DO NOTHING;

  IF EXISTS (SELECT FROM public.collection_batches b
             WHERE b.batch_id IN (sonnet,small)
               AND (b.mode,b.harness_commit,b.scenario_ids,b.experiment_terms_hash,b.models,b.prices,b.budgets)
                 IS DISTINCT FROM ('live',harness,scenarios,terms,
                    CASE WHEN b.batch_id=sonnet THEN kimi_models ELSE small_models END,
                    CASE WHEN b.batch_id=sonnet THEN pair_prices ELSE small_prices END,
                    CASE WHEN b.batch_id=sonnet THEN kimi_caps ELSE small_caps END))
  THEN RAISE EXCEPTION 'recovery batch conflict'; END IF;

  -- Extend the finite release and settlement predicates without rebuilding
  -- them.  The exact predecessor marker makes reruns safe and catches drift.
  old_marker := quote_literal('pool-ade865f1c0c30f5375f96c41224b114085a360d08485cd562f6f0258de3dcc04')||','||
                quote_literal('pool-7d5a00261af76a0f2d5fc9d7e9ba6770a9c0d10e5d8ec8d3fc0e144504e98c26');
  new_marker := old_marker||','||quote_literal(sonnet)||','||quote_literal(small);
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
    THEN RAISE EXCEPTION 'unexpected predicate predecessor in %',f; END IF;
    IF cardinality(string_to_array(body,new_marker))=expected+1 THEN CONTINUE; END IF;
    IF strpos(body,sonnet)>0 OR strpos(body,small)>0
    THEN RAISE EXCEPTION 'partial recovery predicate in %',f; END IF;
    EXECUTE replace(body,old_marker,new_marker);
    IF (SELECT to_jsonb(p)-'prosrc' FROM pg_proc p WHERE p.oid=f) IS DISTINCT FROM attrs
    THEN RAISE EXCEPTION 'evaluation function privileges changed in %',f; END IF;
  END LOOP;

  SELECT pg_get_functiondef(p.oid),to_jsonb(p)-'prosrc' INTO STRICT body,attrs
    FROM pg_proc p
   WHERE p.oid='public.collection_evaluation_release_v1(text)'::regprocedure
     AND p.proowner='lab_arena_owner'::regrole;
  -- Kimi's recovery probe is serialized per arm. A running or ready Kimi
  -- recovery job blocks its next claim, containing provider rate limits.
  IF strpos(body,'serialized_recovery')=0 THEN
    IF cardinality(string_to_array(body,'   RETURN NEXT;'))<>2
    THEN RAISE EXCEPTION 'unexpected release return'; END IF;
    EXECUTE replace(body,'   RETURN NEXT;',format($pace$   IF p_batch=%L AND model=%L AND cardinality(eligible_slots)>0 THEN
     IF pending>0 THEN
       eligible_slots:='{}';
       reason:='serialized_recovery';
     ELSE
       eligible_slots:=eligible_slots[1:1];
     END IF;
   END IF;
   RETURN NEXT;$pace$,sonnet,kimi));
    IF (SELECT to_jsonb(p)-'prosrc' FROM pg_proc p WHERE p.oid='public.collection_evaluation_release_v1(text)'::regprocedure) IS DISTINCT FROM attrs
    THEN RAISE EXCEPTION 'release function privileges changed'; END IF;
  END IF;

  -- The consume wrapper is the final batch allow-list.  Keep it closed so a
  -- malformed batch cannot consume a signed evaluation request.
  SELECT pg_get_functiondef(p.oid),to_jsonb(p)-'prosrc' INTO STRICT body,attrs
    FROM pg_proc p
   WHERE p.oid='public.collection_consume_evaluation_request_v2(uuid,text,text,text,text,text,text,text,bigint,uuid,text,text,text)'::regprocedure
     AND p.proowner='lab_arena_owner'::regrole;
  IF (strpos(body,quote_literal(sonnet))=0) <> (strpos(body,quote_literal(small))=0)
  THEN RAISE EXCEPTION 'partial recovery consume wrapper'; END IF;
  IF strpos(body,quote_literal(sonnet))=0 THEN
    old_marker:=quote_literal('pool-7d5a00261af76a0f2d5fc9d7e9ba6770a9c0d10e5d8ec8d3fc0e144504e98c26');
    IF cardinality(string_to_array(body,old_marker))<>2 OR strpos(body,small)>0
    THEN RAISE EXCEPTION 'unexpected consume wrapper predecessor'; END IF;
    EXECUTE replace(body,old_marker,old_marker||','||quote_literal(sonnet)||','||quote_literal(small));
    IF (SELECT to_jsonb(p)-'prosrc' FROM pg_proc p WHERE p.oid='public.collection_consume_evaluation_request_v2(uuid,text,text,text,text,text,text,text,bigint,uuid,text,text,text)'::regprocedure) IS DISTINCT FROM attrs
    THEN RAISE EXCEPTION 'consume wrapper privileges changed'; END IF;
  END IF;

  IF to_regclass('arena_ops.approved_scopes') IS NOT NULL THEN
    FOR scope IN SELECT * FROM (VALUES
      ('ff0621c7cb60ab24c6972536087f441df2d89e01df12801e73dc259bf99b3a6a','SN71 ranked Kimi/Sonnet recovery canary, two slots',2,6390000),
      ('bed7384bdbe80fde0cf1e21142d3f488af4b52cd246deb2c99ce210ef9afb327','SN71 ranked Kimi/Sonnet recovery remainder, 35 targeted slots',35,100010000),
      ('a61aaa9d46df99dfbb7049edb47ac6392f3f4dfdf36ed5b0fc71f386e3788168','SN71 ranked Small/Nemotron recovery canary, two slots',2,1000000),
      ('1091bf76069e83db3bc6f28a935147eddb6534e27c5e7b8e97c8130de7b5fb26','SN71 ranked Small/Nemotron recovery remainder, 15 targeted slots',15,7500000)
    ) AS approved(digest,description,n,cap) LOOP
      INSERT INTO arena_ops.approved_scopes(scope_sha256,purpose,slot_count,max_spend_microusd)
      VALUES (scope.digest,scope.description,scope.n,scope.cap) ON CONFLICT (scope_sha256) DO NOTHING;
      IF NOT EXISTS (SELECT FROM arena_ops.approved_scopes a WHERE a.enabled AND a.scope_sha256=scope.digest
                   AND (a.slot_count,a.max_spend_microusd)=(scope.n,scope.cap))
      THEN RAISE EXCEPTION 'recovery scope conflict'; END IF;
    END LOOP;
  END IF;

  SELECT pg_get_expr(conbin,conrelid) INTO STRICT body
    FROM pg_constraint
   WHERE conrelid='public.collection_jobs'::regclass
     AND conname='collection_synthetic_key_scope' AND contype='c';
  IF (strpos(body,sonnet)=0) <> (strpos(body,small)=0)
  THEN RAISE EXCEPTION 'partial recovery constraint'; END IF;
  IF strpos(body,sonnet)=0 THEN
    ALTER TABLE public.collection_jobs DROP CONSTRAINT collection_synthetic_key_scope;
    EXECUTE format($constraint$ALTER TABLE public.collection_jobs
      ADD CONSTRAINT collection_synthetic_key_scope CHECK ((%s)
        OR (batch_id=%L AND mode='live' AND slot BETWEEN 0 AND 71
            AND scenario_id='RP-s'||(slot/2+1)::text
            AND model=CASE WHEN slot%%2=0 THEN %L ELSE %L END
            AND budget_microusd=CASE WHEN slot%%2=0 THEN 2500000 ELSE 3890000 END
            AND deepline_key_id IS NULL AND reward_rate_bps IS NOT DISTINCT FROM 13000)
        OR (batch_id=%L AND mode='live' AND slot BETWEEN 0 AND 71
            AND scenario_id='RP-s'||(slot/2+1)::text
            AND model=CASE WHEN slot%%2=0 THEN %L ELSE %L END
            AND budget_microusd=500000
            AND deepline_key_id IS NULL AND reward_rate_bps IS NOT DISTINCT FROM 13000))
      NOT VALID$constraint$,
      body,sonnet,kimi,sonnet_model,small,small_model,nemotron);
  END IF;
END $register$;

DO $restore_acl$
DECLARE state record;
BEGIN
 SELECT * INTO STRICT state FROM eval_983_acl;
 IF NOT state.had_create THEN REVOKE CREATE ON SCHEMA public FROM lab_arena_owner; END IF;
 IF (SELECT nspacl FROM pg_namespace WHERE nspname='public') IS DISTINCT FROM state.nspacl THEN
   RAISE EXCEPTION 'public schema privileges changed';
 END IF;
END $restore_acl$;
NOTIFY pgrst,'reload schema';
COMMIT;
ALTER TABLE public.collection_jobs VALIDATE CONSTRAINT collection_synthetic_key_scope;
