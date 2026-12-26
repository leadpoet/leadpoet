-- Poet 919. Enable only EC000 slots 0 and 1 for separate supervised selection.
-- Review a547959244a9120de105bab77ebb59403e5872faf3ffb8ad9be3647faff3ab58
-- Private roster ae97f4606285b7526894e23fb3f3dbeff35afa7e61e10d43d88553d0cce393bd
-- Intake de3210be0ec6cb510d06b482391845d090e6e10ee45df579b1f11aa03fa8213d
-- Disabled registration 1240 SHA256 06fc76c4ad593883d17afd72a319b10f51cfe557e17df73758fc9458cd3e1149
-- No later pilot positions, main scopes, selections, leases or payments.
BEGIN;
SET LOCAL search_path=pg_catalog;
SET LOCAL lock_timeout='5s';
SET LOCAL statement_timeout='60s';
SELECT pg_advisory_xact_lock(hashtextextended('lab-arena-claim-control',0));
SELECT pg_advisory_xact_lock(hashtextextended('collection_refill:finney:71',0));
SELECT pg_advisory_xact_lock(hashtextextended('collection_claim:finney:71',0));

DO $opening$
DECLARE
  label constant text := 'Muse EC (glimmer-economic-complexity-2026-12-26) ';
  original constant text := '4c38e7e7fe06213bbd85167d0282113aebb3a1b9';
  first_batch constant text := 'pool-25516413404a1190b78ea3b88333fb2083119f31382572f5fc07e59df3821b4a';
  opening constant text := '9cb37e94404b5d62521721e8b4aee8f8b29f67c50a820ade142cc2a115934916';
  model_id constant text := 'meta/muse-glimmer-1.5';
  caps constant jsonb := jsonb_build_object(model_id,22500);
  batches text[];
  scopes text[];
  guard regprocedure;
  expected integer;
  body text;
BEGIN
  PERFORM 1 FROM arena_ops.approved_scopes WHERE starts_with(purpose,label)
    ORDER BY scope_sha256 FOR UPDATE;
  SELECT array_agg(a.scope_sha256 ORDER BY i, part.ord) INTO scopes
    FROM generate_series(0,129) AS block(i)
    CROSS JOIN (VALUES (1,'canary',2),(2,'held',18)) AS part(ord,kind,n)
    JOIN arena_ops.approved_scopes a
      ON a.purpose=label||'EC'||lpad(i::text,3,'0')||' '||part.kind
     AND a.slot_count=part.n AND a.max_spend_microusd=part.n*22500;
  IF (SELECT count(*) FROM arena_ops.approved_scopes WHERE starts_with(purpose,label))<>260
     OR cardinality(scopes) IS DISTINCT FROM 260 OR scopes[1] IS DISTINCT FROM opening
     OR encode(sha256(convert_to(array_to_string(scopes,','),'UTF8')),'hex') IS DISTINCT FROM
        '94689aec8ac1bc93390eabb5d840b734013b6f1b21c438379df93b1894830d2e'
     OR EXISTS (SELECT FROM arena_ops.approved_scopes WHERE scope_sha256=ANY(scopes)
                AND enabled AND scope_sha256<>opening)
  THEN RAISE EXCEPTION 'EC original scopes differ'; END IF;

  SELECT array_agg(batch_id ORDER BY (scenario_ids->>0) COLLATE "C") INTO batches
    FROM public.collection_batches WHERE (scenario_ids->>0) ~ '^EC[0-9]{3}-s1$';
  IF cardinality(batches) IS DISTINCT FROM 130 OR batches[1] IS DISTINCT FROM first_batch
     OR encode(sha256(convert_to(array_to_string(batches,','),'UTF8')),'hex') IS DISTINCT FROM
        'c95e880052e66763ba85861b50e4f7568830a5978c131aa659b9982931737267'
     OR (SELECT count(*) FROM unnest(batches) WITH ORDINALITY AS x(bid,n)
         JOIN public.collection_batches b ON b.batch_id=x.bid
         JOIN public.collection_evaluation_rosters r ON r.batch_id=x.bid
         WHERE r.namespace='evaluation' AND r.purpose='evaluation_chat_v1'
           AND r.canary_slots=ARRAY[0,1] AND r.slot_caps=caps AND r.max_unique_requests=64
           AND r.route_map=jsonb_build_object(model_id,'deepinfra/fp4')
           AND b.harness_commit=original AND b.mode='live' AND b.budgets=caps
           AND b.prices=jsonb_build_object(model_id,0)
           AND b.experiment_terms_hash='sha256:1655fcba4ba721aa1559c073e1430853450b1771ebf2dea7c74c5a74c4768df1'
           AND b.models=to_jsonb(array_fill(model_id,ARRAY[20]))
           AND b.scenario_ids=(SELECT jsonb_agg('EC'||lpad((x.n-1)::text,3,'0')||'-s'||i ORDER BY i)
                              FROM generate_series(1,20) i))<>130
  THEN RAISE EXCEPTION 'EC original batches or routes differ'; END IF;

  -- The disabled registration commits before validation. Check the completed
  -- constraint, restricted selection and original priority implementation again.
  SELECT pg_get_expr(conbin,conrelid) INTO body FROM pg_constraint
   WHERE conrelid='public.collection_jobs'::regclass
     AND conname='collection_synthetic_key_scope' AND contype='c' AND convalidated;
  IF body IS NULL OR EXISTS (SELECT FROM unnest(batches) v WHERE cardinality(string_to_array(body,v))<>2)
     OR NOT EXISTS (SELECT FROM public.collection_selected_slots)
     OR NOT EXISTS (SELECT FROM pg_proc p
       WHERE p.oid='arena_ops.prioritize_registered_draws(text,boolean)'::regprocedure
         AND p.proowner='lab_arena_owner'::regrole AND p.prosecdef AND p.proconfig=ARRAY['search_path=pg_catalog']
         AND encode(sha256(convert_to(p.prosrc,'UTF8')),'hex')='b6ed7e317025b210df07acc94c44ffdd52d2e2d29a00906c808a983ca48dd936')
  THEN RAISE EXCEPTION 'EC registration or priority guard incomplete'; END IF;

  -- Preserve the exact roster membership installed by 1240. No v2 admission.
  FOR guard,expected IN VALUES
    ('public.collection_governed_claim_v1(uuid,text,text,text,text,jsonb,jsonb,jsonb,jsonb,text,text,bigint,jsonb)'::regprocedure,1),
    ('public.collection_verified_generator_bill_v1(uuid)'::regprocedure,1),
    ('public.collection_reward_job_guard_v1()'::regprocedure,2),
    ('public.collection_evaluation_release_v1(text)'::regprocedure,2),
    ('public.collection_held_evaluation_draws_v1()'::regprocedure,1),
    ('public.collection_evaluation_job_guard_v1()'::regprocedure,1),
    ('public.collection_consume_evaluation_request_v1(uuid,text,text,text,text,text,text,text,bigint,uuid,text,text,text,text)'::regprocedure,2),
    ('public.collection_consume_evaluation_request_v2(uuid,text,text,text,text,text,text,text,bigint,uuid,text,text,text)'::regprocedure,0)
  LOOP
    SELECT p.prosrc INTO STRICT body FROM pg_proc p
     WHERE p.oid=guard AND p.proowner='lab_arena_owner'::regrole;
    IF EXISTS (SELECT FROM unnest(batches) v WHERE cardinality(string_to_array(body,v))<>1+expected)
    THEN RAISE EXCEPTION 'EC native admission differs in %',guard; END IF;
  END LOOP;

  IF EXISTS (SELECT FROM arena_ops.priority_audit WHERE scope_sha256=ANY(scopes))
     OR EXISTS (SELECT FROM public.collection_selected_slots WHERE batch_id=ANY(batches))
     OR EXISTS (SELECT FROM public.collection_jobs WHERE batch_id=ANY(batches))
     OR EXISTS (SELECT FROM public.collection_standing_route_slots
                 WHERE source_batch=ANY(batches) OR successor_batch=ANY(batches))
  THEN RAISE EXCEPTION 'EC already has activity'; END IF;

  UPDATE arena_ops.approved_scopes SET enabled=true
   WHERE scope_sha256=opening AND purpose=label||'EC000 canary' AND NOT enabled;
  IF (SELECT array_agg(scope_sha256) FROM arena_ops.approved_scopes
      WHERE starts_with(purpose,label) AND enabled) IS DISTINCT FROM ARRAY[opening]
     OR NOT EXISTS (SELECT FROM arena_ops.approved_scopes WHERE scope_sha256=opening AND enabled
                    AND slot_count=2 AND max_spend_microusd=45000)
  THEN RAISE EXCEPTION 'EC opening did not isolate two slots'; END IF;
END $opening$;
COMMIT;
