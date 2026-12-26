-- Muse BN (glimmer-missing-terms-2026-12-26). Enable only the 180 excluded pilot positions, 18 windows.
-- Review 8268a2f4d71c4ddc1799973ebea6f663c889ef578a296c4342c6784ad15680b9
-- Private roster 20c95b751ba05680cc0a423f1933edf7028be0261905c2d67ac07bd231ff4435
-- Disabled registration SHA256 eafe102dc5df91a0ada148ae0b84311eeb61bba31fb69c86526a3867de4d28d4
-- No main position, selection, lease or payment.
BEGIN;
SET LOCAL search_path=pg_catalog;
SET LOCAL lock_timeout='5s';
SET LOCAL statement_timeout='60s';
SELECT pg_advisory_xact_lock(hashtextextended('lab-arena-claim-control',0));
SELECT pg_advisory_xact_lock(hashtextextended('collection_refill:finney:71',0));
SELECT pg_advisory_xact_lock(hashtextextended('collection_claim:finney:71',0));

DO $release$
DECLARE
  label constant text := 'Muse BN (glimmer-missing-terms-2026-12-26) ';
  source_commit constant text := '48d576c2aa0f108cd4a50c19356a342625ca87d3';
  model_id constant text := 'meta/muse-glimmer-1.5';
  slot_cap constant bigint := 22500;
  caps constant jsonb := jsonb_build_object(model_id,slot_cap);
  batches text[];
  scopes text[];
  chosen text[];
  guard regprocedure;
  expected integer;
  body text;
BEGIN
  PERFORM 1 FROM arena_ops.approved_scopes WHERE starts_with(purpose,label) ORDER BY scope_sha256 FOR UPDATE;
  SELECT array_agg(a.scope_sha256 ORDER BY i, part.ord) INTO scopes
    FROM generate_series(0,57-1) AS block(i)
    CROSS JOIN (VALUES (1,'canary',2),(2,'held',18)) AS part(ord,kind,n)
    JOIN arena_ops.approved_scopes a
      ON a.purpose=label||'BN'||lpad(i::text,3,'0')||' '||part.kind
     AND a.slot_count=part.n AND a.max_spend_microusd=part.n*slot_cap;
  chosen := scopes[1:18];
  IF (SELECT count(*) FROM arena_ops.approved_scopes WHERE starts_with(purpose,label))<>114
     OR cardinality(scopes) IS DISTINCT FROM 114
     OR encode(sha256(convert_to(array_to_string(scopes,','),'UTF8')),'hex') IS DISTINCT FROM '92cdb3eefdc0cdb8380abb6317a46ecc1fc06a67e371a83fff81778c00668983'
     OR encode(sha256(convert_to(array_to_string(scopes[1:18],','),'UTF8')),'hex') IS DISTINCT FROM '91446e9693ac190c1d6dd5ff9df98ba23d61759719a9198d1b7aecf84eb18e4a'
     OR encode(sha256(convert_to(array_to_string(scopes[18+1:],','),'UTF8')),'hex') IS DISTINCT FROM 'd7c083181fb9f52a444eef04d55817beaa635971c9409afc9ac06eb141248e2f'
     OR (SELECT sum(slot_count) FROM arena_ops.approved_scopes WHERE scope_sha256=ANY(chosen)) IS DISTINCT FROM 180
  THEN RAISE EXCEPTION 'BN original scopes differ'; END IF;
  IF (SELECT count(*) FROM arena_ops.approved_scopes WHERE starts_with(purpose,label) AND enabled
        AND scope_sha256<>ALL(chosen))<>0
     OR (SELECT count(*) FROM arena_ops.approved_scopes WHERE scope_sha256=ANY(scopes[1:0]) AND enabled)<>0
     OR (SELECT count(*) FROM arena_ops.approved_scopes WHERE scope_sha256=ANY(chosen) AND enabled)
        NOT IN (0,cardinality(chosen))
  THEN RAISE EXCEPTION 'BN stage differs'; END IF;

  SELECT array_agg(batch_id ORDER BY (scenario_ids->>0) COLLATE "C") INTO batches
    FROM public.collection_batches WHERE (scenario_ids->>0) ~ '^BN[0-9]{3}-s1$';
  IF cardinality(batches) IS DISTINCT FROM 57
     OR encode(sha256(convert_to(array_to_string(batches,','),'UTF8')),'hex') IS DISTINCT FROM '7e00798cd839c5791801cce3f40492fd15809523f9a1fee9254f78fe94479bd3'
     OR (SELECT count(*) FROM unnest(batches) WITH ORDINALITY AS x(bid,n)
         JOIN public.collection_batches b ON b.batch_id=x.bid
         JOIN public.collection_evaluation_rosters r ON r.batch_id=x.bid
         WHERE r.namespace='evaluation' AND r.purpose='evaluation_chat_v1'
           AND r.canary_slots=ARRAY[0,1] AND r.slot_caps=caps AND r.max_unique_requests=64
           AND r.route_map=jsonb_build_object(model_id,'deepinfra/fp4')
           AND b.harness_commit=source_commit AND b.mode='live' AND b.budgets=caps
           AND b.prices=jsonb_build_object(model_id,0) AND b.experiment_terms_hash='sha256:1655fcba4ba721aa1559c073e1430853450b1771ebf2dea7c74c5a74c4768df1'
           AND b.models=to_jsonb(array_fill(model_id,ARRAY[20]))
           AND b.scenario_ids=(SELECT jsonb_agg('BN'||lpad((x.n-1)::text,3,'0')||'-s'||i ORDER BY i)
                              FROM generate_series(1,20) i))<>57
  THEN RAISE EXCEPTION 'BN original batches or routes differ'; END IF;

  SELECT pg_get_expr(conbin,conrelid) INTO body FROM pg_constraint
   WHERE conrelid='public.collection_jobs'::regclass
     AND conname='collection_synthetic_key_scope' AND contype='c' AND convalidated;
  IF body IS NULL OR EXISTS (SELECT FROM unnest(batches) v WHERE cardinality(string_to_array(body,v))<>2)
     OR NOT EXISTS (SELECT FROM public.collection_selected_slots)
     OR EXISTS (SELECT FROM public.collection_standing_route_slots
                 WHERE source_batch=ANY(batches) OR successor_batch=ANY(batches))
     OR NOT EXISTS (SELECT FROM pg_proc p
       WHERE p.oid='arena_ops.prioritize_registered_draws(text,boolean)'::regprocedure
         AND p.proowner='lab_arena_owner'::regrole AND p.prosecdef AND p.proconfig=ARRAY['search_path=pg_catalog']
         AND encode(sha256(convert_to(p.prosrc,'UTF8')),'hex')='b6ed7e317025b210df07acc94c44ffdd52d2e2d29a00906c808a983ca48dd936')
  THEN RAISE EXCEPTION 'BN registration or priority guard incomplete'; END IF;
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
    SELECT p.prosrc INTO STRICT body FROM pg_proc p WHERE p.oid=guard AND p.proowner='lab_arena_owner'::regrole;
    IF EXISTS (SELECT FROM unnest(batches) v WHERE cardinality(string_to_array(body,v))<>1+expected)
    THEN RAISE EXCEPTION 'BN native admission differs in %',guard; END IF;
  END LOOP;

  IF EXISTS (SELECT FROM arena_ops.priority_audit WHERE scope_sha256=ANY(scopes))
     OR EXISTS (SELECT FROM public.collection_selected_slots WHERE batch_id=ANY(batches))
     OR EXISTS (SELECT FROM public.collection_jobs WHERE batch_id=ANY(batches))
  THEN RAISE EXCEPTION 'BN already has activity'; END IF;

  UPDATE arena_ops.approved_scopes SET enabled=true WHERE scope_sha256=ANY(chosen) AND NOT enabled;
  IF (SELECT array_agg(scope_sha256 ORDER BY array_position(scopes,scope_sha256)) FROM arena_ops.approved_scopes
      WHERE starts_with(purpose,label) AND enabled) IS DISTINCT FROM scopes[1:18]
  THEN RAISE EXCEPTION 'BN new approval inventory differs'; END IF;
END $release$;
COMMIT;
