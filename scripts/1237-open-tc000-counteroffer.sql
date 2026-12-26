-- Poet 909. Enable only TC000 slots 0 and 1 for separate supervised selection.
-- Review a825cea4f0787ac45cb20c21c9487dee60a828a0da345dac339e6795c2994793
-- Private roster 346837fe0c85a717825a4a69476f68af9bdde5cde258468aa8db5dfbad67b1ac
-- Intake 6a5dcaf240b13bce82f7579adff4d3e985aa2dd9f82efabfe119aa1fdb847647
-- Disabled registration 1236 SHA256 02c405d9ba2128280bfb790b9dcae0f1effd191db19c2c5cf5a501e49b00d99c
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
  label constant text := 'Muse TC (glimmer-counteroffer-2026-12-26) ';
  original constant text := '935b87c91731c8b27e750722e0e0f2af83da9685';
  first_batch constant text := 'pool-9c1b95e83fb2728eee4decc259785439f870992657f5feb1d4304ce203a12d35';
  opening constant text := '59b07be06f2d9a494e6cd36f77936e340bff5f32c315d9d0e33ce8877c9483a2';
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
    FROM generate_series(0,65) AS block(i)
    CROSS JOIN (VALUES (1,'canary',2),(2,'held',18)) AS part(ord,kind,n)
    JOIN arena_ops.approved_scopes a
      ON a.purpose=label||'TC'||lpad(i::text,3,'0')||' '||part.kind
     AND a.slot_count=part.n AND a.max_spend_microusd=part.n*22500;
  IF (SELECT count(*) FROM arena_ops.approved_scopes WHERE starts_with(purpose,label))<>132
     OR cardinality(scopes) IS DISTINCT FROM 132 OR scopes[1] IS DISTINCT FROM opening
     OR encode(sha256(convert_to(array_to_string(scopes,','),'UTF8')),'hex') IS DISTINCT FROM
        '1e24dae500e542082f9133bf83a20b5b42f7d357f7e0a23d717c5625f97b3a5f'
     OR EXISTS (SELECT FROM arena_ops.approved_scopes WHERE scope_sha256=ANY(scopes)
                AND enabled AND scope_sha256<>opening)
  THEN RAISE EXCEPTION 'TC original scopes differ'; END IF;

  SELECT array_agg(batch_id ORDER BY (scenario_ids->>0) COLLATE "C") INTO batches
    FROM public.collection_batches WHERE (scenario_ids->>0) ~ '^TC[0-9]{3}-s1$';
  IF cardinality(batches) IS DISTINCT FROM 66 OR batches[1] IS DISTINCT FROM first_batch
     OR encode(sha256(convert_to(array_to_string(batches,','),'UTF8')),'hex') IS DISTINCT FROM
        'f73dd8767b69287bf04405ee1a6639c9f715d51dec35645cd81450f27edb6f07'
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
           AND b.scenario_ids=(SELECT jsonb_agg('TC'||lpad((x.n-1)::text,3,'0')||'-s'||i ORDER BY i)
                              FROM generate_series(1,20) i))<>66
  THEN RAISE EXCEPTION 'TC original batches or routes differ'; END IF;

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
  THEN RAISE EXCEPTION 'TC registration or priority guard incomplete'; END IF;

  -- Preserve the exact roster membership installed by 1236. No v2 admission.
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
    THEN RAISE EXCEPTION 'TC native admission differs in %',guard; END IF;
  END LOOP;

  IF EXISTS (SELECT FROM arena_ops.priority_audit WHERE scope_sha256=ANY(scopes))
     OR EXISTS (SELECT FROM public.collection_selected_slots WHERE batch_id=ANY(batches))
     OR EXISTS (SELECT FROM public.collection_jobs WHERE batch_id=ANY(batches))
     OR EXISTS (SELECT FROM public.collection_standing_route_slots
                 WHERE source_batch=ANY(batches) OR successor_batch=ANY(batches))
  THEN RAISE EXCEPTION 'TC already has activity'; END IF;

  UPDATE arena_ops.approved_scopes SET enabled=true
   WHERE scope_sha256=opening AND purpose=label||'TC000 canary' AND NOT enabled;
  IF (SELECT array_agg(scope_sha256) FROM arena_ops.approved_scopes
      WHERE starts_with(purpose,label) AND enabled) IS DISTINCT FROM ARRAY[opening]
     OR NOT EXISTS (SELECT FROM arena_ops.approved_scopes WHERE scope_sha256=opening AND enabled
                    AND slot_count=2 AND max_spend_microusd=45000)
  THEN RAISE EXCEPTION 'TC opening did not isolate two slots'; END IF;
END $opening$;
COMMIT;
