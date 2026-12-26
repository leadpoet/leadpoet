-- Poet 909. TC001 to TC005 slots 2 through 19 only.
-- Transport proof 460df8032cd4f44a7e302f0238152d1fde9a3c972bc286496393ffb47923da24
-- Require independent review and current coverage before separate selection.
-- No main scopes, new requests, retries, training changes or selections.
-- Review a825cea4f0787ac45cb20c21c9487dee60a828a0da345dac339e6795c2994793
-- Private roster 346837fe0c85a717825a4a69476f68af9bdde5cde258468aa8db5dfbad67b1ac
-- Intake 6a5dcaf240b13bce82f7579adff4d3e985aa2dd9f82efabfe119aa1fdb847647
-- Disabled registration 1236 SHA256 02c405d9ba2128280bfb790b9dcae0f1effd191db19c2c5cf5a501e49b00d99c
BEGIN;
SET LOCAL search_path=pg_catalog;
SET LOCAL lock_timeout='5s';
SET LOCAL statement_timeout='60s';
SELECT pg_advisory_xact_lock(hashtextextended('lab-arena-claim-control',0));
SELECT pg_advisory_xact_lock(hashtextextended('collection_refill:finney:71',0));
SELECT pg_advisory_xact_lock(hashtextextended('collection_claim:finney:71',0));

DO $release$
DECLARE
  label constant text := 'Muse TC (glimmer-counteroffer-2026-12-26) ';
  original constant text := '935b87c91731c8b27e750722e0e0f2af83da9685';
  first_batch constant text := 'pool-9c1b95e83fb2728eee4decc259785439f870992657f5feb1d4304ce203a12d35';
  opening constant text := '59b07be06f2d9a494e6cd36f77936e340bff5f32c315d9d0e33ce8877c9483a2';
  model_id constant text := 'meta/muse-glimmer-1.5';
  caps constant jsonb := jsonb_build_object(model_id,22500);
  prior_scopes constant text[] := ARRAY[
    '59b07be06f2d9a494e6cd36f77936e340bff5f32c315d9d0e33ce8877c9483a2',
    'bd46edf20cd87084ae34c52b75f0aef609aea893d80c96253c1170c91fc6a86e',
    'b4726cf5067b394045c07d8713c00856d3d2240682b827146a2c275b88e8496c',
    '4cceaa197a1b4911c37baf19c348c42115cbf1810a5999cf4f6f8d1aaa661d7e',
    '7b9539a7150fee24f2d54660bb7c92d6ffbbc717834adf954d713bf785054802',
    '3f28fe218ec404e106e4353d5535b2e5f8986cb2fad79efc47a665eff4342807',
    '8612b94d6213413b1f198391938cdcb5af2fa376a88a1b7d1c7daa8518bd8b6e'];
  next_scopes constant text[] := ARRAY[
    '25c8f674440f8068138680a3960e9162e0411844d88c2418d110b00be664717b',
    'dfc8ebd7eac7596b0e7bf0ad7c75c17c3e5267264003a85597eb2da7d940363a',
    '340326f3c7d22d8692cba5e86d91ed6994f93b7b0f249ea571bcf2c8b21ed48e',
    'e624833e4db22dc7811c312997f41765f2d7f9c241f840046c1083a41451b71b',
    'b5274d26a091a5b1b0a529673b6f31c8ac166ccc05b51384e0f4064b2d92602e'];
  slot_cap constant integer := 22500;
  verified_receipts constant text := '25db477a108d6ca197af4e7dd43f0178a1d90fd0568a4992504975e203c1bc86';
  verified_provider constant bigint := 62499;
  verified_target constant bigint := 81263;
  signed_jobs bigint; signed_slots bigint; generations bigint;
  provider_sum bigint; target_sum bigint; signed_digest text;
  observed text[];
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
                AND enabled AND scope_sha256<>ALL(prior_scopes||next_scopes))
     OR (SELECT count(*) FROM arena_ops.approved_scopes WHERE enabled AND scope_sha256=ANY(prior_scopes))<>cardinality(prior_scopes)
     OR (SELECT count(*) FROM arena_ops.approved_scopes WHERE enabled AND scope_sha256=ANY(next_scopes)) NOT IN (0,cardinality(next_scopes))
     OR NOT ((prior_scopes||next_scopes) <@ scopes)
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

  observed := batches[1:6];
  IF EXISTS (SELECT FROM public.collection_standing_route_slots
              WHERE source_batch=ANY(batches) OR successor_batch=ANY(batches))
  THEN RAISE EXCEPTION 'TC unexpected route transfer'; END IF;
  IF cardinality(observed) IS DISTINCT FROM 6
     OR (SELECT count(*) FROM arena_ops.priority_audit a JOIN arena_ops.approved_scopes s USING(scope_sha256)
         WHERE s.purpose LIKE label||'%')<>cardinality(prior_scopes)
     OR (SELECT count(DISTINCT scope_sha256) FROM arena_ops.priority_audit a
         JOIN arena_ops.approved_scopes s USING(scope_sha256)
         WHERE scope_sha256=ANY(prior_scopes) AND a.applied AND a.slot_count=s.slot_count
           AND a.changed_count=s.slot_count AND a.action_counts=jsonb_build_object('add',s.slot_count))<>cardinality(prior_scopes)
     OR (SELECT count(*) FROM public.collection_selected_slots WHERE batch_id=ANY(batches))<>30
     OR (SELECT count(*) FROM public.collection_selected_slots j JOIN public.collection_batches b USING(batch_id)
         WHERE j.batch_id=ANY(observed) AND j.work_rank=0 AND j.draw_cap=slot_cap
          AND j.slot BETWEEN 0 AND CASE WHEN j.batch_id=first_batch THEN 19 ELSE 1 END)<>30
     OR EXISTS (SELECT FROM unnest(observed) t(bid) WHERE public.collection_evaluation_canary_complete_v1(bid) IS NOT TRUE)
     OR (SELECT count(*) FROM public.collection_jobs WHERE batch_id=ANY(batches))<>30
     OR (SELECT count(*) FROM public.collection_calls JOIN public.collection_jobs USING(job_id) WHERE batch_id=ANY(batches))<>30
     OR (SELECT count(*) FROM public.collection_vault_dispatches JOIN public.collection_jobs USING(job_id) WHERE batch_id=ANY(batches))<>30
     OR (SELECT count(*) FROM public.collection_call_receipts JOIN public.collection_jobs USING(job_id) WHERE batch_id=ANY(batches))<>30
  THEN RAISE EXCEPTION 'TC requires only the approved original activity'; END IF;

    SELECT count(DISTINCT j.job_id),count(DISTINCT (j.batch_id,j.slot)),count(DISTINCT bill.provider_id),
           sum(bill.cost_microusd),sum(j.price_microusd),
           encode(sha256(convert_to(string_agg(encode(sha256(convert_to(d.receipt::text,'UTF8')),'hex'),
                    ',' ORDER BY j.batch_id COLLATE "C",j.slot),'UTF8')),'hex')
      INTO signed_jobs,signed_slots,generations,provider_sum,target_sum,signed_digest
      FROM public.collection_jobs j JOIN public.collection_batches b USING(batch_id)
      JOIN public.collection_calls c USING(job_id)
      JOIN public.collection_vault_dispatches d USING(job_id,request_id)
      JOIN public.collection_call_receipts bill USING(job_id,request_id)
     WHERE j.batch_id=ANY(observed) AND j.slot BETWEEN 0 AND CASE WHEN j.batch_id=first_batch THEN 19 ELSE 1 END AND j.attempt=1
       AND j.mode='live' AND j.network='finney' AND j.netuid=71 AND j.harness_commit=original AND j.model=model_id
       AND j.scenario_id=b.scenario_ids->>(j.slot::integer)
       AND j.status='accepted' AND j.finished_at IS NOT NULL AND j.artifact_sha256 IS NOT NULL
       AND j.quality='{"training_status":"evaluation_only","payment_rule":"verified_actual_cost_v1"}'::jsonb
       AND j.deepline_key_id IS NULL AND j.budget_microusd=slot_cap AND j.reward_rate_bps=13000
       AND c.request_id='eval-0' AND c.provider='openrouter' AND c.key_id=j.openrouter_key_id
       AND c.reserved_microusd BETWEEN 1 AND slot_cap
       AND bill.http_status=200 AND bill.cost_microusd BETWEEN 1 AND c.reserved_microusd
       AND public.collection_verified_generator_bill_v1(j.job_id)
           =jsonb_build_object('calls',1,'cost_microusd',bill.cost_microusd)
       AND j.price_microusd=public.collection_pool_target_v1(j.job_id)
       AND j.price_microusd=(bill.cost_microusd*j.reward_rate_bps+9999)/10000
       AND length(d.receipt->>'signature')>0 AND length(d.receipt->>'public_key')>0
       AND d.receipt#>>'{document,boot_id}'=d.boot::text
       AND d.receipt#>>'{document,standing_job}'=j.job_id::text
       AND d.receipt#>>'{document,standing_request}'=c.request_id
       AND d.receipt#>>'{document,provider}'=c.provider
       AND d.receipt#>>'{document,outcome}'='response'
       AND d.receipt#>>'{document,request_sha256}'=c.request_hash
       AND d.receipt#>>'{document,response_sha256}'=bill.response_hash
       AND d.receipt#>>'{document,response_status}'=bill.http_status::text
       AND d.receipt#>>'{document,generation_id}'=bill.provider_id;
  IF signed_jobs<>30 OR signed_slots<>30 OR generations<>30
     OR signed_digest IS DISTINCT FROM verified_receipts
     OR provider_sum IS DISTINCT FROM verified_provider OR target_sum IS DISTINCT FROM verified_target
  THEN RAISE EXCEPTION 'TC signed evidence, bill or target differs'; END IF;
  UPDATE arena_ops.approved_scopes SET enabled=true
   WHERE starts_with(purpose,label) AND scope_sha256=ANY(next_scopes) AND NOT enabled;
  IF (SELECT count(*) FROM arena_ops.approved_scopes WHERE starts_with(purpose,label) AND enabled)
       <>cardinality(prior_scopes||next_scopes)
     OR (SELECT sum(slot_count) FROM arena_ops.approved_scopes WHERE enabled AND scope_sha256=ANY(next_scopes))
          IS DISTINCT FROM 90::bigint
     OR (SELECT sum(max_spend_microusd) FROM arena_ops.approved_scopes WHERE enabled AND scope_sha256=ANY(next_scopes))
          IS DISTINCT FROM 2025000::numeric
  THEN RAISE EXCEPTION 'TC pilot approval inventory differs'; END IF;
END $release$;
COMMIT;
