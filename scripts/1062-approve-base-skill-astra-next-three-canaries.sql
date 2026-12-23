-- Requested effort low; effective provider effort remains unverified.
-- Poet-26B card 205: enable only G01330, G02330 and G03330 slots 0-1.
-- Requires G00330 slots 0-9 to retain the exact independently pinned
-- accepted, billed and signed receipt set. No selection, job or cap changes.
BEGIN;
SET LOCAL search_path=pg_catalog;
SET LOCAL lock_timeout='5s';
SET LOCAL statement_timeout='60s';
SELECT pg_advisory_xact_lock(hashtextextended('lab-arena-claim-control',0));
SELECT pg_advisory_xact_lock(hashtextextended('collection_claim:finney:71',0));

DO $release$
DECLARE
  -- Prefix, batch suffix, canary receipt, remainder receipt, total slots.
  astra constant text[][] := ARRAY[
    ['G00330','dcee2b0b','55b09e4675ffc9cd0556521b7619a06f8a75101d7b7909d71b08b5f162b9367e','8c2da5130e7cd8c17c3dca4e54a7f949d7900a7aa0bad0cbacc2bd0a6178f619','10'],
    ['G01330','f4fc4ac2','3c91b387a506ad17c69310aca9efe44298bb23300c51fab7b8f1e75afda2eb10','0d8f877cd6cebd177274224e3827ae15311e92d663f648374be11faf02d36fb3','18'],
    ['G02330','bc20ab81','a510e8b7f0230b1e9bcee74cc0d5de1e24ecb888e8944ce120dce705a15d1927','903976dfe81e8fee77bae07ec996019c521628587734b1eb5f26c44559aab8a6','20'],
    ['G03330','919b4a24','f6a17b85b36d0a189b87ebf0f19ff94286c4ee459f6a1f7d95e680d92509c6d3','24f7046230e8aa28eacfbcd9ba5e22d0af996db0fcd67875463f501de96884ee','20']
  ];
  target_batch constant text := 'pool-dcee2b0be81c20beae92f54cf323ccd292e9f9a0d55bb79cee415bb062864f72';
  model constant text := 'openai/gpt-6.3-astra';
  registered constant text := 'SN71 base-skill GPT-6.3 Astra low %';
  pinned_receipts constant text[] := ARRAY[
    '0f0b008e95de58e1093888626dc350481daa081b6ca416ef3a08fce7d4ee4ea8',
    '7b71cfbd0b9c51b14feadde5a34126e4c7ef63eefb1ba4dd4cfb0958f1ab37d5',
    '2b6f5efaa8f42408e3c03f00219822cb4c039bc9c9d5539cdd3250eee03fcd1e',
    'f07f36e5869f93ae1dfb71679e934cd1618240032a44c63f2de1331e95f9dd2d',
    '677d83bec739b4b0c231f544e76eec4a88b2256775958f9069f35de5b9c76ad5',
    '54baf6bc3b427bebdc9d8f3b4896cbb692d936b8e9d60d5676ea88db4d22b42a',
    '240c6918ee930b2f6ccd4edbc2feaf7060bb3a634068fb68f8a1ca3081657c50',
    '414dc48edac438756161c0e116202b18c5710502daa15c2d16149c5b5fdfff1b',
    '60baec95f3c565842d58e49e7a2bf4414506bf10f579cabbcea0610eb7604689',
    '72efead1ef3a4b583488860886fe06028e7310d401406e3adb6df660f70a1d82'
  ];
  astra_batches text[];
  new_canary_receipts text[] := ARRAY[
    '3c91b387a506ad17c69310aca9efe44298bb23300c51fab7b8f1e75afda2eb10',
    'a510e8b7f0230b1e9bcee74cc0d5de1e24ecb888e8944ce120dce705a15d1927',
    'f6a17b85b36d0a189b87ebf0f19ff94286c4ee459f6a1f7d95e680d92509c6d3'
  ];
  expected_prior_enabled text[] := ARRAY[
    '55b09e4675ffc9cd0556521b7619a06f8a75101d7b7909d71b08b5f162b9367e',
    '8c2da5130e7cd8c17c3dca4e54a7f949d7900a7aa0bad0cbacc2bd0a6178f619'
  ];
  already_enabled text[];
  signed_receipts text[];
  matched integer;
  signed_jobs integer;
  signed_slots integer;
  i integer;
BEGIN
  IF to_regclass('arena_ops.approved_scopes') IS NULL
     OR to_regclass('arena_ops.priority_audit') IS NULL
     OR to_regprocedure('public.collection_verified_generator_bill_v1(uuid)') IS NULL
  THEN RAISE EXCEPTION 'migration 1062 requires the evaluation and queue gates'; END IF;

  -- Lock and validate the complete immutable registration from migration 1056.
  PERFORM 1 FROM arena_ops.approved_scopes WHERE purpose LIKE registered ORDER BY scope_sha256 FOR UPDATE;
  IF (SELECT count(*) FROM arena_ops.approved_scopes WHERE purpose LIKE registered) <> 8 THEN
    RAISE EXCEPTION 'migration 1062 requires the exact migration 1056 receipt set';
  END IF;
  FOR i IN SELECT generate_subscripts(astra,1) LOOP
    IF NOT EXISTS (
      SELECT FROM arena_ops.approved_scopes a
       WHERE a.scope_sha256=astra[i][3]
         AND (a.purpose,a.slot_count,a.max_spend_microusd) =
             (format('SN71 base-skill GPT-6.3 Astra low %s %s canary, slots 0-1',astra[i][1],astra[i][2]),
              2,2880000)
    ) OR NOT EXISTS (
      SELECT FROM arena_ops.approved_scopes a
       WHERE a.scope_sha256=astra[i][4]
         AND (a.purpose,a.slot_count,a.max_spend_microusd) =
             (format('SN71 base-skill GPT-6.3 Astra low %s %s remainder, slots 2-%s',
                     astra[i][1],astra[i][2],astra[i][5]::integer-1),
              astra[i][5]::integer-2,(astra[i][5]::integer-2)*1440000)
    ) THEN
      RAISE EXCEPTION 'migration 1062 GPT-6.3 Astra receipt drift for %',astra[i][1];
    END IF;
  END LOOP;

  IF cardinality(pinned_receipts)<>10 THEN
    RAISE EXCEPTION 'migration 1062 requires ten independently pinned G00330 receipts';
  END IF;
  astra_batches := ARRAY[
    'pool-dcee2b0be81c20beae92f54cf323ccd292e9f9a0d55bb79cee415bb062864f72',
    'pool-f4fc4ac205cc198de03a367da15a808841aad42f948bb861f91f2ba08b18410f',
    'pool-bc20ab81f5e5eb8d7b7ee74443ff231811bacc98ea32bd2034ee53dfe497ac37',
    'pool-919b4a245773c7c22e2f6ab626cbd3a5afc6fa8ce125e3e7c2096d7a50b7fd7a'
  ];

  -- Recheck each immutable roster and cap before opening any new first pair.
  FOR i IN SELECT generate_subscripts(astra,1) LOOP
    IF NOT EXISTS (
      SELECT FROM public.collection_evaluation_rosters
       WHERE batch_id=astra_batches[i] AND namespace='evaluation' AND purpose='evaluation_chat_v1'
         AND route_map=jsonb_build_object(model,'openai')
         AND slot_caps=jsonb_build_object(model,1440000)
         AND canary_slots=ARRAY[0,1] AND max_unique_requests=64
    ) OR NOT EXISTS (
      SELECT FROM public.collection_batches b
       WHERE b.batch_id=astra_batches[i] AND b.mode='live'
         AND b.harness_commit='0c811aa95e6a515f3fbe0f718ee97390d91d47b8'
         AND b.scenario_ids=(SELECT jsonb_agg(format('%s-s%s',astra[i][1],n) ORDER BY n)
                               FROM generate_series(1,astra[i][5]::integer) AS slots(n))
         AND b.models=(SELECT jsonb_agg(model ORDER BY n)
                         FROM generate_series(1,astra[i][5]::integer) AS slots(n))
         AND b.prices=jsonb_build_object(model,0)
         AND b.budgets=jsonb_build_object(model,1440000)
         AND b.experiment_terms_hash='sha256:1655fcba4ba721aa1559c073e1430853450b1771ebf2dea7c74c5a74c4768df1'
    ) THEN
      RAISE EXCEPTION 'migration 1062 GPT-6.3 Astra roster, route or cap drift for %',astra[i][1];
    END IF;
  END LOOP;

  SELECT array_agg(scope_sha256 ORDER BY scope_sha256) INTO already_enabled
    FROM arena_ops.approved_scopes WHERE purpose LIKE registered AND enabled;
  IF already_enabled IS DISTINCT FROM expected_prior_enabled THEN
    RAISE EXCEPTION 'migration 1062 requires only the two completed G00330 scopes enabled';
  END IF;

  -- The next three blocks must have no earlier selection, job, preview or apply audit.
  IF EXISTS (SELECT FROM public.collection_selected_slots WHERE batch_id=ANY(astra_batches[2:4]))
     OR EXISTS (SELECT FROM public.collection_jobs WHERE batch_id=ANY(astra_batches[2:4]))
     OR EXISTS (SELECT FROM arena_ops.priority_audit WHERE scope_sha256 = ANY(ARRAY[
          astra[2][3],astra[2][4],astra[3][3],astra[3][4],astra[4][3],astra[4][4]]::text[])) THEN
    RAISE EXCEPTION 'migration 1062 found prior G01330, G02330 or G03330 activity';
  END IF;

  -- G00330 must retain all ten exact selected slots and no other Astra selections.
  SELECT count(*) INTO matched FROM public.collection_selected_slots
   WHERE batch_id=astra_batches[1] AND slot BETWEEN 0 AND 9 AND work_rank=0 AND draw_cap=1440000;
  IF matched<>10 OR (SELECT count(*) FROM public.collection_selected_slots WHERE batch_id=ANY(astra_batches))<>10 THEN
    RAISE EXCEPTION 'migration 1062 requires the exact ten G00330 selections';
  END IF;
  IF (SELECT count(*) FROM public.collection_jobs WHERE batch_id=ANY(astra_batches))<>10
     OR EXISTS (SELECT FROM public.collection_jobs j
                 WHERE j.batch_id=ANY(astra_batches)
                   AND (j.batch_id<>astra_batches[1] OR j.slot NOT BETWEEN 0 AND 9 OR j.attempt IS DISTINCT FROM 1)) THEN
    RAISE EXCEPTION 'migration 1062 found unexpected GPT-6.3 Astra job activity';
  END IF;

  -- Both native priority audits must account for exactly the canary and remainder.
  IF (SELECT count(*) FROM arena_ops.priority_audit a
       JOIN arena_ops.approved_scopes s USING(scope_sha256) WHERE s.purpose LIKE registered)<>2
     OR NOT EXISTS (SELECT FROM arena_ops.priority_audit
                     WHERE scope_sha256=astra[1][3] AND applied AND slot_count=2 AND changed_count=2
                       AND action_counts='{"add":2}'::jsonb)
     OR NOT EXISTS (SELECT FROM arena_ops.priority_audit
                     WHERE scope_sha256=astra[1][4] AND applied AND slot_count=8 AND changed_count=8
                       AND action_counts='{"add":8}'::jsonb) THEN
    RAISE EXCEPTION 'migration 1062 requires the exact two G00330 applied selections';
  END IF;

  -- Require exactly ten accepted, finished, billed jobs, one signed native
  -- response receipt per slot, and the ordered JSONB digest set from the audit.
  IF (SELECT count(*) FROM public.collection_vault_dispatches d
       JOIN public.collection_jobs j USING(job_id) WHERE j.batch_id=target_batch)<>10
     OR (SELECT count(*) FROM public.collection_calls c
          JOIN public.collection_jobs j USING(job_id) WHERE j.batch_id=target_batch)<>10
     OR (SELECT count(*) FROM public.collection_call_receipts r
          JOIN public.collection_jobs j USING(job_id) WHERE j.batch_id=target_batch)<>10 THEN
    RAISE EXCEPTION 'migration 1062 requires one call, response receipt and dispatch per G00330 job';
  END IF;
  SELECT count(DISTINCT j.job_id),count(DISTINCT j.slot),
         array_agg(encode(sha256(convert_to(d.receipt::text,'UTF8')),'hex') ORDER BY j.slot)
    INTO signed_jobs,signed_slots,signed_receipts
    FROM public.collection_jobs j
    JOIN public.collection_vault_dispatches d ON d.job_id=j.job_id AND d.request_id='eval-0'
    JOIN public.collection_calls c ON (c.job_id,c.request_id)=(d.job_id,d.request_id)
    JOIN public.collection_call_receipts r ON (r.job_id,r.request_id)=(d.job_id,d.request_id)
   WHERE j.batch_id=target_batch AND j.slot BETWEEN 0 AND 9 AND j.attempt=1
     AND j.status='accepted' AND j.finished_at IS NOT NULL AND j.artifact_sha256 IS NOT NULL
     AND j.quality IS NOT DISTINCT FROM '{"training_status":"evaluation_only","payment_rule":"verified_actual_cost_v1"}'::jsonb
     AND j.model IS NOT DISTINCT FROM (SELECT b.models->>(j.slot::integer)
                                        FROM public.collection_batches b WHERE b.batch_id=target_batch)
     AND j.scenario_id IS NOT DISTINCT FROM (SELECT b.scenario_ids->>(j.slot::integer)
                                              FROM public.collection_batches b WHERE b.batch_id=target_batch)
     AND public.collection_verified_generator_bill_v1(j.job_id) IS NOT NULL
     AND d.receipt IS NOT NULL AND length(coalesce(d.receipt->>'signature',''))>0
     AND length(coalesce(d.receipt->>'public_key',''))>0
     AND d.receipt#>>'{document,standing_job}'=j.job_id::text
     AND d.receipt#>>'{document,standing_request}'=d.request_id
     AND d.receipt#>>'{document,provider}'=c.provider
     AND d.receipt#>>'{document,outcome}'='response'
     AND d.receipt#>>'{document,request_sha256}'=c.request_hash
     AND d.receipt#>>'{document,response_sha256}'=r.response_hash
     AND d.receipt#>>'{document,response_status}'=r.http_status::text
     AND d.receipt#>>'{document,generation_id}'=r.provider_id
     AND c.provider='openrouter' AND c.key_id=j.openrouter_key_id
     AND r.http_status=200 AND r.cost_microusd IS NOT NULL AND r.provider_id IS NOT NULL;
  IF signed_jobs<>10 OR signed_slots<>10 OR signed_receipts IS DISTINCT FROM pinned_receipts THEN
    RAISE EXCEPTION 'migration 1062 G00330 signed receipt set differs from the ten pinned audit receipts';
  END IF;

  UPDATE arena_ops.approved_scopes a SET enabled=true
    FROM generate_subscripts(astra,1) AS s(idx)
   WHERE s.idx BETWEEN 2 AND 4 AND NOT a.enabled AND a.scope_sha256=astra[s.idx][3]
     AND a.purpose=format('SN71 base-skill GPT-6.3 Astra low %s %s canary, slots 0-1',
                          astra[s.idx][1],astra[s.idx][2])
     AND a.slot_count=2 AND a.max_spend_microusd=2880000;
  SELECT array_agg(scope_sha256 ORDER BY scope_sha256) INTO already_enabled
    FROM arena_ops.approved_scopes WHERE purpose LIKE registered AND enabled;
  IF already_enabled IS DISTINCT FROM ARRAY[
       astra[2][3],astra[1][3],astra[1][4],astra[3][3],astra[4][3]]::text[] THEN
    RAISE EXCEPTION 'migration 1062 did not enable exactly the three requested canary pairs';
  END IF;
END $release$;
COMMIT;
