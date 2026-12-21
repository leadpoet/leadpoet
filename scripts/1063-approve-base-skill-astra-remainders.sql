-- Requested effort low; effective provider effort remains unverified.
-- Poet-26B card 205: open only the G01330, G02330 and G03330 remainders.
-- Requires ten G00330 jobs and all three accepted canary pairs, with one
-- attempt per slot and the independently verified signed 16-receipt digest.
-- No selection, job, roster, route, cap or reward change.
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
  astra_batches constant text[] := ARRAY[
    'pool-dcee2b0be81c20beae92f54cf323ccd292e9f9a0d55bb79cee415bb062864f72',
    'pool-f4fc4ac205cc198de03a367da15a808841aad42f948bb861f91f2ba08b18410f',
    'pool-bc20ab81f5e5eb8d7b7ee74443ff231811bacc98ea32bd2034ee53dfe497ac37',
    'pool-919b4a245773c7c22e2f6ab626cbd3a5afc6fa8ce125e3e7c2096d7a50b7fd7a'
  ];
  model constant text := 'openai/gpt-6.3-astra';
  registered constant text := 'SN71 base-skill GPT-6.3 Astra low %';
  signed_receipt_set constant text := 'fac3b558938b650810895cdac4aab3003d1f492c72daa4b3d01af5c626607572';
  expected_prior_enabled constant text[] := ARRAY[
    '3c91b387a506ad17c69310aca9efe44298bb23300c51fab7b8f1e75afda2eb10',
    '55b09e4675ffc9cd0556521b7619a06f8a75101d7b7909d71b08b5f162b9367e',
    '8c2da5130e7cd8c17c3dca4e54a7f949d7900a7aa0bad0cbacc2bd0a6178f619',
    'a510e8b7f0230b1e9bcee74cc0d5de1e24ecb888e8944ce120dce705a15d1927',
    'f6a17b85b36d0a189b87ebf0f19ff94286c4ee459f6a1f7d95e680d92509c6d3'
  ];
  already_enabled text[];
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
  THEN RAISE EXCEPTION 'migration 1063 requires the evaluation and queue gates'; END IF;

  -- Lock and validate all eight exact registration receipts from migration 1056.
  PERFORM 1 FROM arena_ops.approved_scopes WHERE purpose LIKE registered ORDER BY scope_sha256 FOR UPDATE;
  IF (SELECT count(*) FROM arena_ops.approved_scopes WHERE purpose LIKE registered) <> 8 THEN
    RAISE EXCEPTION 'migration 1063 requires the exact migration 1056 receipt set';
  END IF;
  FOR idx IN 1..4 LOOP
    IF NOT EXISTS (
      SELECT FROM arena_ops.approved_scopes a
       WHERE a.scope_sha256=astra[idx][3]
         AND (a.purpose,a.slot_count,a.max_spend_microusd) =
             (format('SN71 base-skill GPT-6.3 Astra low %s %s canary, slots 0-1',astra[idx][1],astra[idx][2]),
              2,2880000)
    ) OR NOT EXISTS (
      SELECT FROM arena_ops.approved_scopes a
       WHERE a.scope_sha256=astra[idx][4]
         AND (a.purpose,a.slot_count,a.max_spend_microusd) =
             (format('SN71 base-skill GPT-6.3 Astra low %s %s remainder, slots 2-%s',
                     astra[idx][1],astra[idx][2],astra[idx][5]::integer-1),
              astra[idx][5]::integer-2,(astra[idx][5]::integer-2)*1440000)
    ) THEN RAISE EXCEPTION 'migration 1063 GPT-6.3 Astra receipt drift for %',astra[idx][1]; END IF;
  END LOOP;
  IF (SELECT array_agg(batch_id ORDER BY batch_id) FROM public.collection_batches
       WHERE batch_id=ANY(astra_batches)) IS DISTINCT FROM ARRAY[
         'pool-919b4a245773c7c22e2f6ab626cbd3a5afc6fa8ce125e3e7c2096d7a50b7fd7a',
         'pool-bc20ab81f5e5eb8d7b7ee74443ff231811bacc98ea32bd2034ee53dfe497ac37',
         'pool-dcee2b0be81c20beae92f54cf323ccd292e9f9a0d55bb79cee415bb062864f72',
         'pool-f4fc4ac205cc198de03a367da15a808841aad42f948bb861f91f2ba08b18410f']::text[] THEN
    RAISE EXCEPTION 'migration 1063 requires the exact four registered Astra batches';
  END IF;
  FOR idx IN 1..4 LOOP
    IF NOT EXISTS (
      SELECT FROM public.collection_evaluation_rosters e
       WHERE e.batch_id=astra_batches[idx] AND e.namespace='evaluation' AND e.purpose='evaluation_chat_v1'
         AND e.route_map=jsonb_build_object(model,'openai')
         AND e.slot_caps=jsonb_build_object(model,1440000)
         AND e.canary_slots=ARRAY[0,1] AND e.max_unique_requests=64
    ) OR NOT EXISTS (
      SELECT FROM public.collection_batches b
       WHERE b.batch_id=astra_batches[idx] AND b.mode='live'
         AND b.harness_commit='0c811aa95e6a515f3fbe0f718ee97390d91d47b8'
         AND b.scenario_ids=(SELECT jsonb_agg(format('%s-s%s',astra[idx][1],n) ORDER BY n)
                               FROM generate_series(1,astra[idx][5]::integer) AS slots(n))
         AND b.models=(SELECT jsonb_agg(model ORDER BY n)
                         FROM generate_series(1,astra[idx][5]::integer) AS slots(n))
         AND b.prices=jsonb_build_object(model,0)
         AND b.budgets=jsonb_build_object(model,1440000)
         AND b.experiment_terms_hash='sha256:1655fcba4ba721aa1559c073e1430853450b1771ebf2dea7c74c5a74c4768df1'
    ) THEN RAISE EXCEPTION 'migration 1063 Astra roster, route or cap drift for %',astra[idx][1]; END IF;
  END LOOP;

  -- Migration 1062 must be the sole opening: five canary scopes and G00330's remainder.
  SELECT array_agg(scope_sha256 ORDER BY scope_sha256) INTO already_enabled
    FROM arena_ops.approved_scopes WHERE purpose LIKE registered AND enabled;
  IF already_enabled IS DISTINCT FROM expected_prior_enabled THEN
    RAISE EXCEPTION 'migration 1063 requires only the five released Astra scopes enabled';
  END IF;

  -- Keep the original ten G00330 decisions and exactly slots 0-1 for the three next pairs.
  IF (SELECT count(*) FROM public.collection_selected_slots WHERE batch_id=ANY(astra_batches))<>16
     OR EXISTS (
       SELECT FROM public.collection_selected_slots s
        WHERE s.batch_id=ANY(astra_batches)
          AND (s.work_rank<>0 OR s.draw_cap<>1440000
               OR NOT ((s.batch_id=astra_batches[1] AND s.slot BETWEEN 0 AND 9)
                       OR (s.batch_id=ANY(astra_batches[2:4]) AND s.slot IN (0,1))))
     ) THEN RAISE EXCEPTION 'migration 1063 requires the exact 16 native selections'; END IF;

  -- These five applied priority audits are the only selection windows in this cohort.
  IF (SELECT count(*) FROM arena_ops.priority_audit a
       JOIN arena_ops.approved_scopes s USING(scope_sha256) WHERE s.purpose LIKE registered)<>5
     OR NOT EXISTS (SELECT FROM arena_ops.priority_audit WHERE scope_sha256=astra[1][3]
                     AND applied AND slot_count=2 AND changed_count=2 AND action_counts='{"add":2}'::jsonb)
     OR NOT EXISTS (SELECT FROM arena_ops.priority_audit WHERE scope_sha256=astra[1][4]
                     AND applied AND slot_count=8 AND changed_count=8 AND action_counts='{"add":8}'::jsonb)
     OR EXISTS (
       SELECT FROM generate_subscripts(astra,1) AS s(n)
        WHERE s.n BETWEEN 2 AND 4 AND NOT EXISTS (
          SELECT FROM arena_ops.priority_audit a WHERE a.scope_sha256=astra[s.n][3]
            AND a.applied AND a.slot_count=2 AND a.changed_count=2 AND a.action_counts='{"add":2}'::jsonb
        )
     ) THEN RAISE EXCEPTION 'migration 1063 found unexpected or incomplete Astra selection audits'; END IF;

  -- Exactly one accepted, finished, billed, evaluation-only job per selected slot.
  IF (SELECT count(*) FROM public.collection_jobs WHERE batch_id=ANY(astra_batches))<>16
     OR (SELECT count(DISTINCT (batch_id,slot)) FROM public.collection_jobs
          WHERE batch_id=ANY(astra_batches))<>16
     OR EXISTS (
       SELECT FROM public.collection_jobs j
        WHERE j.batch_id=ANY(astra_batches)
          AND (j.attempt IS DISTINCT FROM 1 OR j.status<>'accepted' OR j.finished_at IS NULL
               OR j.artifact_sha256 IS NULL
               OR j.quality IS DISTINCT FROM '{"training_status":"evaluation_only","payment_rule":"verified_actual_cost_v1"}'::jsonb
               OR j.model IS DISTINCT FROM (SELECT b.models->>(j.slot::integer)
                                              FROM public.collection_batches b WHERE b.batch_id=j.batch_id)
               OR j.scenario_id IS DISTINCT FROM (SELECT b.scenario_ids->>(j.slot::integer)
                                                    FROM public.collection_batches b WHERE b.batch_id=j.batch_id)
               OR j.budget_microusd IS DISTINCT FROM 1440000 OR j.deepline_key_id IS NOT NULL
               OR j.reward_rate_bps IS DISTINCT FROM 13000
               OR public.collection_verified_generator_bill_v1(j.job_id) IS NULL)
     ) OR EXISTS (
       SELECT FROM public.collection_jobs j
        WHERE (j.batch_id=astra_batches[1] AND j.slot NOT BETWEEN 0 AND 9)
           OR (j.batch_id=ANY(astra_batches[2:4]) AND j.slot NOT IN (0,1))
     ) THEN RAISE EXCEPTION 'migration 1063 requires 16 exact accepted and billed jobs'; END IF;
  IF EXISTS (
       SELECT FROM generate_subscripts(astra,1) AS s(n)
        WHERE s.n BETWEEN 2 AND 4 AND NOT public.collection_evaluation_canary_complete_v1(astra_batches[s.n])
     ) THEN RAISE EXCEPTION 'migration 1063 requires all three accepted and billed canary pairs'; END IF;

  -- Bind all sixteen jobs to one settled signed receipt and the verified ordered digest.
  IF (SELECT count(*) FROM public.collection_vault_dispatches d
       JOIN public.collection_jobs j USING(job_id) WHERE j.batch_id=ANY(astra_batches))<>16
     OR (SELECT count(*) FROM public.collection_calls c
          JOIN public.collection_jobs j USING(job_id) WHERE j.batch_id=ANY(astra_batches))<>16
     OR (SELECT count(*) FROM public.collection_call_receipts r
          JOIN public.collection_jobs j USING(job_id) WHERE j.batch_id=ANY(astra_batches))<>16 THEN
    RAISE EXCEPTION 'migration 1063 requires one call, response receipt and dispatch per Astra job';
  END IF;
  SELECT count(DISTINCT j.job_id),
         encode(sha256(convert_to(string_agg(encode(sha256(convert_to(d.receipt::text,'UTF8')),'hex'),','
                                                    ORDER BY j.batch_id,j.slot),'UTF8')),'hex')
    INTO signed_jobs,signed_digest
    FROM public.collection_jobs j
    JOIN public.collection_vault_dispatches d ON d.job_id=j.job_id AND d.request_id='eval-0'
    JOIN public.collection_calls c ON (c.job_id,c.request_id)=(d.job_id,d.request_id)
    JOIN public.collection_call_receipts r ON (r.job_id,r.request_id)=(d.job_id,d.request_id)
   WHERE j.batch_id=ANY(astra_batches)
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
    RAISE EXCEPTION 'migration 1063 signed Astra receipt set differs from the verified audit digest';
  END IF;

  -- Enable only the three exact remainder receipts; caps are 23.04, 25.92 and 25.92 USD.
  UPDATE arena_ops.approved_scopes a SET enabled=true
    FROM generate_subscripts(astra,1) AS s(n)
   WHERE s.n BETWEEN 2 AND 4 AND NOT a.enabled AND a.scope_sha256=astra[s.n][4]
     AND a.purpose=format('SN71 base-skill GPT-6.3 Astra low %s %s remainder, slots 2-%s',
                          astra[s.n][1],astra[s.n][2],astra[s.n][5]::integer-1)
     AND a.slot_count=astra[s.n][5]::integer-2
     AND a.max_spend_microusd=(astra[s.n][5]::integer-2)*1440000;
  GET DIAGNOSTICS changed = ROW_COUNT;
  SELECT array_agg(scope_sha256 ORDER BY scope_sha256) INTO already_enabled
    FROM arena_ops.approved_scopes WHERE purpose LIKE registered AND enabled;
  IF changed<>3 OR already_enabled IS DISTINCT FROM ARRAY[
       '0d8f877cd6cebd177274224e3827ae15311e92d663f648374be11faf02d36fb3',
       '24f7046230e8aa28eacfbcd9ba5e22d0af996db0fcd67875463f501de96884ee',
       '3c91b387a506ad17c69310aca9efe44298bb23300c51fab7b8f1e75afda2eb10',
       '55b09e4675ffc9cd0556521b7619a06f8a75101d7b7909d71b08b5f162b9367e',
       '8c2da5130e7cd8c17c3dca4e54a7f949d7900a7aa0bad0cbacc2bd0a6178f619',
       '903976dfe81e8fee77bae07ec996019c521628587734b1eb5f26c44559aab8a6',
       'a510e8b7f0230b1e9bcee74cc0d5de1e24ecb888e8944ce120dce705a15d1927',
       'f6a17b85b36d0a189b87ebf0f19ff94286c4ee459f6a1f7d95e680d92509c6d3']::text[] THEN
    RAISE EXCEPTION 'migration 1063 did not enable exactly the three requested Astra remainders';
  END IF;
END $release$;
COMMIT;
