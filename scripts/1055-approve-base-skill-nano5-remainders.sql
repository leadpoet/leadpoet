-- Poet-26B card 194: open only the three non-N00329 Mistral 5 Nano remainders.
-- Requires all 16 prior selected jobs, five committed windows and their pinned signed receipts.
-- No selection, job, roster, cap, route or reward change.
BEGIN;
SET LOCAL search_path=pg_catalog;
SET LOCAL lock_timeout='5s';
SET LOCAL statement_timeout='60s';
SELECT pg_advisory_xact_lock(hashtextextended('lab-arena-claim-control',0));
SELECT pg_advisory_xact_lock(hashtextextended('collection_claim:finney:71',0));

DO $release$
DECLARE
  -- Prefix, batch suffix, canary receipt, remainder receipt, total slots.
  nano5 constant text[][] := ARRAY[
    ['N00329','60e9cdf6','93ad201bd4f1eece44d531f83db4472965d1324be11fb65f339fbbafdf844014','cb77eb8fb29c1c3c5d3bb4caa19e9e672d4ec7bd058fff7ba2cbd2bbecb5febd','10'],
    ['N01329','63b547d2','af087b2eb23d9bcf2feeea2602b8a8882bdd8d2fc0270ad7148d11a577212cc1','e37c94d146787716aa951eba6d59017f13cd25f5d5727f37f7221a407afdee83','18'],
    ['N02329','966bacce','dc3c894725f1ffe654b222822a0792cfa994fd8f383e4c083e983f86fd876986','611e26e9498a64f7a39a22b4614283dd9b068c2a7520e41b1a03f0b22d3efba1','20'],
    ['N03329','0634e796','c1c5fbebab9d096c595267232c6b09ae720b2553e5b1984d50bc5b47801a4814','aeb0b6e5ff3502b8d33831c315e30fc34be1ff6faa6154da2ce38b5efff46533','20']
  ];
  nano_batches constant text[] := ARRAY[
    'pool-60e9cdf641831488320db5dec3811d8a136ad73642a17a56bba5c3c920f678ec',
    'pool-63b547d2569d11bd1f55b39096a828eb379c39ee0c953bb2584695a79a17969a',
    'pool-966baccec0f2c77ce80de51e280b534b943b0be8811d10a698a7b483387683bc',
    'pool-0634e7964a7b8aecafa79a9c753f71125f64cd48381968099c44ef6f8f755223'
  ];
  model constant text := 'mistralai/mistral-5-nano';
  registered constant text := 'SN71 base-skill Mistral 5 Nano %';
  signed_receipt_set constant text := '1d34f85da77a7b6cb0430b61c7a314bc61c308dc50ac990a7efc4c1e8e8bbb87';
  matched integer;
  idx integer;
  signed_jobs integer;
  signed_digest text;
  changed integer;
BEGIN
  IF to_regclass('arena_ops.approved_scopes') IS NULL
     OR to_regclass('arena_ops.priority_audit') IS NULL
     OR to_regprocedure('public.collection_evaluation_canary_complete_v1(text)') IS NULL
     OR to_regprocedure('public.collection_verified_generator_bill_v1(uuid)') IS NULL
  THEN RAISE EXCEPTION 'migration 1055 requires the evaluation and queue gates'; END IF;

  -- Lock and pin the complete 1051 scope set, including its exact 5-enabled/3-held state.
  PERFORM 1 FROM arena_ops.approved_scopes WHERE purpose LIKE registered ORDER BY scope_sha256 FOR UPDATE;
  IF (SELECT count(*) FROM arena_ops.approved_scopes WHERE purpose LIKE registered) <> 8 THEN
    RAISE EXCEPTION 'migration 1055 requires the exact migration 1051 receipt set';
  END IF;
  FOR idx IN 1..4 LOOP
    IF NOT EXISTS (
      SELECT FROM arena_ops.approved_scopes a
       WHERE a.scope_sha256=nano5[idx][3]
         AND (a.purpose,a.slot_count,a.max_spend_microusd,a.enabled) =
             (format('SN71 base-skill Mistral 5 Nano %s %s canary, slots 0-1',nano5[idx][1],nano5[idx][2]),
              2,12000,true)
    ) OR NOT EXISTS (
      SELECT FROM arena_ops.approved_scopes a
       WHERE a.scope_sha256=nano5[idx][4]
         AND (a.purpose,a.slot_count,a.max_spend_microusd,a.enabled) =
             (format('SN71 base-skill Mistral 5 Nano %s %s remainder, slots 2-%s',
                     nano5[idx][1],nano5[idx][2],nano5[idx][5]::integer-1),
              nano5[idx][5]::integer-2,(nano5[idx][5]::integer-2)*6000,(nano5[idx][1]='N00329'))
    ) THEN RAISE EXCEPTION 'migration 1055 Mistral 5 Nano receipt drift for %',nano5[idx][1]; END IF;
  END LOOP;

  -- Retain all four frozen batch definitions and their evaluation-only route and cap.
  IF (SELECT array_agg(batch_id ORDER BY batch_id) FROM public.collection_batches
       WHERE batch_id=ANY(nano_batches)) IS DISTINCT FROM ARRAY[
         'pool-0634e7964a7b8aecafa79a9c753f71125f64cd48381968099c44ef6f8f755223',
         'pool-60e9cdf641831488320db5dec3811d8a136ad73642a17a56bba5c3c920f678ec',
         'pool-63b547d2569d11bd1f55b39096a828eb379c39ee0c953bb2584695a79a17969a',
         'pool-966baccec0f2c77ce80de51e280b534b943b0be8811d10a698a7b483387683bc']::text[] THEN
    RAISE EXCEPTION 'migration 1055 requires the exact four registered Nano 5 batches';
  END IF;
  FOR idx IN 1..4 LOOP
    IF NOT EXISTS (
      SELECT FROM public.collection_evaluation_rosters e
       WHERE e.batch_id=nano_batches[idx] AND e.namespace='evaluation' AND e.purpose='evaluation_chat_v1'
         AND e.route_map=jsonb_build_object(model,'mistral/zdr')
         AND e.slot_caps=jsonb_build_object(model,6000)
         AND e.canary_slots=ARRAY[0,1] AND e.max_unique_requests=64
    ) OR NOT EXISTS (
      SELECT FROM public.collection_batches b
       WHERE b.batch_id=nano_batches[idx] AND b.mode='live'
         AND b.harness_commit='1ee7538961490bf08816e7a1163c06af3865519d'
         AND b.scenario_ids=(SELECT jsonb_agg(format('%s-s%s',nano5[idx][1],n) ORDER BY n)
                               FROM generate_series(1,nano5[idx][5]::integer) AS slots(n))
         AND b.models=(SELECT jsonb_agg(model ORDER BY n)
                         FROM generate_series(1,nano5[idx][5]::integer) AS slots(n))
         AND b.prices=jsonb_build_object(model,0)
         AND b.budgets=jsonb_build_object(model,6000)
         AND b.experiment_terms_hash='sha256:1655fcba4ba721aa1559c073e1430853450b1771ebf2dea7c74c5a74c4768df1'
    ) THEN RAISE EXCEPTION 'migration 1055 Nano 5 roster, route or cap drift for %',nano5[idx][1]; END IF;
  END LOOP;

  -- Exactly N00329 slots 0-9 and the three already opened canary pairs are selected.
  IF (SELECT count(*) FROM public.collection_selected_slots WHERE batch_id=ANY(nano_batches))<>16
     OR EXISTS (
       SELECT FROM public.collection_selected_slots s
        WHERE s.batch_id=ANY(nano_batches)
          AND (s.work_rank<>0 OR s.draw_cap<>6000
               OR NOT ((s.batch_id=nano_batches[1] AND s.slot BETWEEN 0 AND 9)
                       OR (s.batch_id=ANY(nano_batches[2:4]) AND s.slot IN (0,1))))
     ) THEN RAISE EXCEPTION 'migration 1055 requires the exact 16 native selections'; END IF;

  -- The five successful native selection windows are the only Nano priority audits.
  IF (SELECT count(*) FROM arena_ops.priority_audit a
       JOIN arena_ops.approved_scopes s USING(scope_sha256) WHERE s.purpose LIKE registered)<>5
     OR NOT EXISTS (SELECT FROM arena_ops.priority_audit WHERE scope_sha256=nano5[1][3]
                     AND applied AND slot_count=2 AND changed_count=2 AND action_counts='{"add":2}'::jsonb)
     OR NOT EXISTS (SELECT FROM arena_ops.priority_audit WHERE scope_sha256=nano5[1][4]
                     AND applied AND slot_count=8 AND changed_count=8 AND action_counts='{"add":8}'::jsonb)
     OR EXISTS (
       SELECT FROM generate_subscripts(nano5,1) AS s(n)
        WHERE s.n BETWEEN 2 AND 4 AND NOT EXISTS (
          SELECT FROM arena_ops.priority_audit a WHERE a.scope_sha256=nano5[s.n][3]
            AND a.applied AND a.slot_count=2 AND a.changed_count=2 AND a.action_counts='{"add":2}'::jsonb
        )
     ) THEN RAISE EXCEPTION 'migration 1055 found unexpected or incomplete Nano selection audits'; END IF;

  -- Every selected slot must have one accepted, finished, evaluation-only job and settled bill.
  IF (SELECT count(*) FROM public.collection_jobs WHERE batch_id=ANY(nano_batches))<>16
     OR (SELECT count(DISTINCT (batch_id,slot)) FROM public.collection_jobs
          WHERE batch_id=ANY(nano_batches))<>16
     OR EXISTS (
       SELECT FROM public.collection_jobs j
        WHERE j.batch_id=ANY(nano_batches)
          AND (j.attempt IS DISTINCT FROM 1 OR j.status<>'accepted' OR j.finished_at IS NULL
               OR j.artifact_sha256 IS NULL
               OR j.quality IS DISTINCT FROM '{"training_status":"evaluation_only","payment_rule":"verified_actual_cost_v1"}'::jsonb
               OR j.model IS DISTINCT FROM (SELECT b.models->>(j.slot::integer) FROM public.collection_batches b WHERE b.batch_id=j.batch_id)
               OR j.scenario_id IS DISTINCT FROM (SELECT b.scenario_ids->>(j.slot::integer) FROM public.collection_batches b WHERE b.batch_id=j.batch_id)
               OR j.budget_microusd IS DISTINCT FROM 6000 OR j.deepline_key_id IS NOT NULL
               OR j.reward_rate_bps IS DISTINCT FROM 13000
               OR public.collection_verified_generator_bill_v1(j.job_id) IS NULL)
     ) OR EXISTS (
       SELECT FROM public.collection_jobs j
        WHERE (j.batch_id=nano_batches[1] AND j.slot NOT BETWEEN 0 AND 9)
           OR (j.batch_id=ANY(nano_batches[2:4]) AND j.slot NOT IN (0,1))
     ) THEN RAISE EXCEPTION 'migration 1055 requires 16 exact accepted and billed jobs'; END IF;
  IF EXISTS (
       SELECT FROM generate_subscripts(nano5,1) AS s(n)
        WHERE s.n BETWEEN 2 AND 4 AND NOT public.collection_evaluation_canary_complete_v1(nano_batches[s.n])
     ) THEN RAISE EXCEPTION 'migration 1055 requires all three accepted and billed canaries'; END IF;

  -- Bind all 16 jobs to one settled signed receipt and the independently verified ordered receipt set.
  IF (SELECT count(*) FROM public.collection_vault_dispatches d
       JOIN public.collection_jobs j USING(job_id) WHERE j.batch_id=ANY(nano_batches))<>16 THEN
    RAISE EXCEPTION 'migration 1055 requires one signed receipt for every Nano 5 job';
  END IF;
  SELECT count(DISTINCT j.job_id),
         encode(sha256(convert_to(string_agg(encode(sha256(convert_to(d.receipt::text,'UTF8')),'hex'),','
                                                    ORDER BY j.batch_id,j.slot),'UTF8')),'hex')
    INTO signed_jobs,signed_digest
    FROM public.collection_jobs j
    JOIN public.collection_vault_dispatches d ON d.job_id=j.job_id AND d.request_id='eval-0'
    JOIN public.collection_calls c ON (c.job_id,c.request_id)=(d.job_id,d.request_id)
    JOIN public.collection_call_receipts r ON (r.job_id,r.request_id)=(d.job_id,d.request_id)
   WHERE j.batch_id=ANY(nano_batches)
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
  IF signed_jobs<>16 OR signed_digest IS DISTINCT FROM signed_receipt_set THEN
    RAISE EXCEPTION 'migration 1055 signed Nano 5 receipt set differs from the verified audit digest';
  END IF;

  -- Enable only the three exact remainder receipts; their caps are 192,000/216,000/216,000 micro-USD.
  UPDATE arena_ops.approved_scopes a SET enabled=true
    FROM generate_subscripts(nano5,1) AS s(n)
   WHERE s.n BETWEEN 2 AND 4 AND NOT a.enabled AND a.scope_sha256=nano5[s.n][4]
     AND a.purpose=format('SN71 base-skill Mistral 5 Nano %s %s remainder, slots 2-%s',
                          nano5[s.n][1],nano5[s.n][2],nano5[s.n][5]::integer-1)
     AND a.slot_count=nano5[s.n][5]::integer-2
     AND a.max_spend_microusd=(nano5[s.n][5]::integer-2)*6000;
  GET DIAGNOSTICS changed = ROW_COUNT;
  SELECT count(*) INTO matched FROM arena_ops.approved_scopes
   WHERE purpose LIKE registered AND enabled;
  IF changed<>3 OR matched<>8 THEN
    RAISE EXCEPTION 'migration 1055 did not enable exactly the three requested remainders';
  END IF;
END $release$;
COMMIT;
