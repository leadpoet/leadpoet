-- Poet-26B card 128: open only MQ6327 and MV6327's 18-slot remainders.
-- Requires the exact 1034 registration, the 1036 opening pairs, and each
-- accepted, settled, signed opening pair pinned below. No selection or job creation.
BEGIN;
SET LOCAL search_path=pg_catalog;
SET LOCAL lock_timeout='5s';
SET LOCAL statement_timeout='60s';
SELECT pg_advisory_xact_lock(hashtextextended('lab-arena-claim-control',0));
SELECT pg_advisory_xact_lock(hashtextextended('collection_claim:finney:71',0));

DO $release$
DECLARE
  -- Prefix, batch, canary scope, remainder scope, ordered signed-receipt digest.
  glimmer constant text[][] := ARRAY[
    ['MQ6327','pool-7a3b1bd025bf2869b35a1c0ad77cb6a7708558017146800d322244cf72405b7b',
     '4102d68bb6ec252180b6653d567105789c82ee4f09f4525f03830658ec25e11b',
     'd5488a31b636a0bb7d2fd02bfb1af5ebe0019bb6af0ed40841b220abd23bc15e',
     'cf97690ea43e819acac3f8ba559ed249be7ecb01941bc48355f0e0f2aac2c5be'],
    ['MV6327','pool-2503f0af57651a2ed381415ffa499676848cb9cf516f5961be1330356f165bf5',
     '24d74623c8d6eafffec417d799f5c659922c9eefb9ae91ef1b4961533d013798',
     'bd83568f2d2f797344edaf08984093a933918faba6466e0199e2216bbc8ab771',
     '8598761a38c7efc0343aecacd54ae19aba545d2cdef1567a8396c31044a04ec2']
  ];
  model constant text := 'meta/muse-glimmer-1.5';
  registered constant text := 'SN71 base-skill Muse Glimmer %';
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
  THEN RAISE EXCEPTION 'migration 1045 requires the evaluation and queue gates'; END IF;

  -- Pin the 1034 scope inventory and the exact 1036 opening-only state.
  PERFORM 1 FROM arena_ops.approved_scopes
   WHERE purpose LIKE registered ORDER BY scope_sha256 FOR UPDATE;
  IF (SELECT count(*) FROM arena_ops.approved_scopes WHERE purpose LIKE registered)<>30
     OR (SELECT count(*) FROM arena_ops.approved_scopes
          WHERE purpose LIKE registered AND enabled)<>16
     OR (SELECT count(*) FROM arena_ops.approved_scopes
          WHERE purpose LIKE registered AND enabled
            AND split_part(purpose,' ',5)='M00327')<>2
     OR (SELECT count(*) FROM arena_ops.approved_scopes
          WHERE purpose LIKE registered AND enabled
            AND split_part(purpose,' ',5)<>'M00327'
            AND purpose LIKE '% canary, slots 0-1')<>14
     OR EXISTS (
       SELECT FROM arena_ops.approved_scopes
        WHERE purpose LIKE registered AND enabled
          AND split_part(purpose,' ',5)<>'M00327'
          AND purpose LIKE '% remainder, slots 2-%'
     ) THEN RAISE EXCEPTION 'migration 1045 requires the exact 1036 Glimmer opening state'; END IF;

  FOR idx IN 1..2 LOOP
    IF NOT EXISTS (
      SELECT FROM arena_ops.approved_scopes a
       WHERE a.scope_sha256=glimmer[idx][3]
         AND (a.purpose,a.slot_count,a.max_spend_microusd,a.enabled)=
             (format('SN71 base-skill Muse Glimmer %s %s canary, slots 0-1',
                     glimmer[idx][1],substr(glimmer[idx][2],6,8)),2,90000,true)
    ) OR NOT EXISTS (
      SELECT FROM arena_ops.approved_scopes a
       WHERE a.scope_sha256=glimmer[idx][4]
         AND (a.purpose,a.slot_count,a.max_spend_microusd,a.enabled)=
             (format('SN71 base-skill Muse Glimmer %s %s remainder, slots 2-19',
                     glimmer[idx][1],substr(glimmer[idx][2],6,8)),18,810000,false)
    ) THEN RAISE EXCEPTION 'migration 1045 Glimmer scope drift for %',glimmer[idx][1]; END IF;
  END LOOP;

  -- Keep both registered batch definitions and their evaluation-only route and cap exact.
  IF (SELECT array_agg(batch_id ORDER BY batch_id) FROM public.collection_batches
       WHERE batch_id=ANY(ARRAY[glimmer[1][2],glimmer[2][2]])) IS DISTINCT FROM ARRAY[
         'pool-2503f0af57651a2ed381415ffa499676848cb9cf516f5961be1330356f165bf5',
         'pool-7a3b1bd025bf2869b35a1c0ad77cb6a7708558017146800d322244cf72405b7b']::text[]
     OR EXISTS (
       SELECT FROM generate_subscripts(glimmer,1) AS s(n)
        WHERE NOT EXISTS (
          SELECT FROM public.collection_evaluation_rosters e
           WHERE e.batch_id=glimmer[s.n][2] AND e.namespace='evaluation'
             AND e.purpose='evaluation_chat_v1'
             AND e.route_map=jsonb_build_object(model,'deepinfra/fp4')
             AND e.slot_caps=jsonb_build_object(model,45000)
             AND e.canary_slots=ARRAY[0,1] AND e.max_unique_requests=64
        ) OR NOT EXISTS (
          SELECT FROM public.collection_batches b
           WHERE b.batch_id=glimmer[s.n][2] AND b.mode='live'
             AND b.harness_commit='552b72640014e1106f6c563c2c34b93495130264'
             AND b.scenario_ids=(SELECT jsonb_agg(format('%s-s%s',glimmer[s.n][1],n) ORDER BY n)
                                   FROM generate_series(1,20) AS slots(n))
             AND b.models=(SELECT jsonb_agg(model ORDER BY n)
                             FROM generate_series(1,20) AS slots(n))
             AND b.prices=jsonb_build_object(model,0)
             AND b.budgets=jsonb_build_object(model,45000)
             AND b.experiment_terms_hash='sha256:1655fcba4ba721aa1559c073e1430853450b1771ebf2dea7c74c5a74c4768df1'
        )
     ) THEN RAISE EXCEPTION 'migration 1045 requires the exact MQ6327 and MV6327 registered batches'; END IF;

  -- The target opening pairs must be the only audits and selections for these batches.
  IF (SELECT count(*) FROM arena_ops.priority_audit a
       WHERE a.scope_sha256=ANY(ARRAY[
         glimmer[1][3],glimmer[1][4],glimmer[2][3],glimmer[2][4]]))<>2
     OR EXISTS (
       SELECT FROM generate_subscripts(glimmer,1) AS s(n)
        WHERE NOT EXISTS (
          SELECT FROM arena_ops.priority_audit a WHERE a.scope_sha256=glimmer[s.n][3]
            AND a.applied AND a.slot_count=2 AND a.changed_count=2
            AND a.action_counts='{"add":2}'::jsonb
        )
     ) OR (SELECT count(*) FROM public.collection_selected_slots
             WHERE batch_id=ANY(ARRAY[glimmer[1][2],glimmer[2][2]]))<>4
     OR (SELECT count(DISTINCT (batch_id,slot)) FROM public.collection_selected_slots
          WHERE batch_id=ANY(ARRAY[glimmer[1][2],glimmer[2][2]]))<>4
     OR EXISTS (
       SELECT FROM public.collection_selected_slots s
        WHERE s.batch_id=ANY(ARRAY[glimmer[1][2],glimmer[2][2]])
          AND (s.work_rank<>0 OR s.draw_cap<>45000 OR s.slot NOT IN (0,1))
     ) THEN RAISE EXCEPTION 'migration 1045 requires the exact two Glimmer opening selections'; END IF;

  -- Every opening slot must be accepted, finished, evaluation-only and settled.
  IF (SELECT count(*) FROM public.collection_jobs
       WHERE batch_id=ANY(ARRAY[glimmer[1][2],glimmer[2][2]]))<>4
     OR (SELECT count(DISTINCT (batch_id,slot)) FROM public.collection_jobs
          WHERE batch_id=ANY(ARRAY[glimmer[1][2],glimmer[2][2]]))<>4
     OR EXISTS (
       SELECT FROM public.collection_jobs j
        WHERE j.batch_id=ANY(ARRAY[glimmer[1][2],glimmer[2][2]])
          AND (j.slot NOT IN (0,1) OR j.attempt IS DISTINCT FROM 1
               OR j.status<>'accepted' OR j.finished_at IS NULL
               OR j.artifact_sha256 IS NULL
               OR j.quality IS DISTINCT FROM '{"training_status":"evaluation_only","payment_rule":"verified_actual_cost_v1"}'::jsonb
               OR j.model IS DISTINCT FROM (SELECT b.models->>(j.slot::integer)
                                              FROM public.collection_batches b WHERE b.batch_id=j.batch_id)
               OR j.scenario_id IS DISTINCT FROM (SELECT b.scenario_ids->>(j.slot::integer)
                                                   FROM public.collection_batches b WHERE b.batch_id=j.batch_id)
               OR j.budget_microusd IS DISTINCT FROM 45000 OR j.deepline_key_id IS NOT NULL
               OR j.reward_rate_bps IS DISTINCT FROM 13000
               OR public.collection_verified_generator_bill_v1(j.job_id) IS NULL)
     ) OR EXISTS (
       SELECT FROM generate_subscripts(glimmer,1) AS s(n)
        WHERE NOT public.collection_evaluation_canary_complete_v1(glimmer[s.n][2])
     ) THEN RAISE EXCEPTION 'migration 1045 requires four accepted and settled Glimmer canary jobs'; END IF;

  -- Each job must have one pinned OpenRouter receipt; bind its ordered pair to the audit digest.
  IF (SELECT count(*) FROM public.collection_vault_dispatches d
       JOIN public.collection_jobs j USING(job_id)
       WHERE j.batch_id=ANY(ARRAY[glimmer[1][2],glimmer[2][2]]))<>4 THEN
    RAISE EXCEPTION 'migration 1045 requires one signed receipt for every Glimmer canary job';
  END IF;
  FOR idx IN 1..2 LOOP
    SELECT count(DISTINCT j.job_id),
           encode(sha256(convert_to(string_agg(encode(sha256(convert_to(d.receipt::text,'UTF8')),'hex'),','
                                                      ORDER BY j.slot),'UTF8')),'hex')
      INTO signed_jobs,signed_digest
      FROM public.collection_jobs j
      JOIN public.collection_vault_dispatches d ON d.job_id=j.job_id AND d.request_id='eval-0'
      JOIN public.collection_calls c ON (c.job_id,c.request_id)=(d.job_id,d.request_id)
      JOIN public.collection_call_receipts r ON (r.job_id,r.request_id)=(d.job_id,d.request_id)
     WHERE j.batch_id=glimmer[idx][2] AND j.slot IN (0,1)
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
    IF signed_jobs<>2 OR signed_digest IS DISTINCT FROM glimmer[idx][5] THEN
      RAISE EXCEPTION 'migration 1045 signed Glimmer receipt pair differs from the verified audit digest for %',
                      glimmer[idx][1];
    END IF;
  END LOOP;

  -- Enable only the two exact 18-slot remainders, each capped at 810,000 micro-USD.
  UPDATE arena_ops.approved_scopes a SET enabled=true
    FROM generate_subscripts(glimmer,1) AS s(n)
   WHERE NOT a.enabled AND a.scope_sha256=glimmer[s.n][4]
     AND a.purpose=format('SN71 base-skill Muse Glimmer %s %s remainder, slots 2-19',
                          glimmer[s.n][1],substr(glimmer[s.n][2],6,8))
     AND a.slot_count=18 AND a.max_spend_microusd=810000;
  GET DIAGNOSTICS changed = ROW_COUNT;
  SELECT count(*) INTO matched FROM arena_ops.approved_scopes
   WHERE enabled AND scope_sha256=ANY(ARRAY[glimmer[1][4],glimmer[2][4]]);
  IF changed<>2 OR matched<>2
     OR (SELECT count(*) FROM arena_ops.approved_scopes
          WHERE purpose LIKE registered AND enabled)<>18 THEN
    RAISE EXCEPTION 'migration 1045 did not enable exactly the MQ6327 and MV6327 remainders';
  END IF;
END $release$;
COMMIT;
