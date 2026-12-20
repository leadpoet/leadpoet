-- Poet-26B card 177: enable only the F01328, F02328 and F03328 canary pairs.
-- Requires F00328 slots 0-9 to be the exact independently verified signed set.
-- No selection, job, remainder, cap, roster, route or reward change. Requires 1040-1042.
BEGIN;
SET LOCAL search_path=pg_catalog;
SET LOCAL lock_timeout='5s';
SET LOCAL statement_timeout='60s';
SELECT pg_advisory_xact_lock(hashtextextended('lab-arena-claim-control',0));
SELECT pg_advisory_xact_lock(hashtextextended('collection_claim:finney:71',0));

DO $release$
DECLARE
  -- Prefix, batch suffix, canary receipt, remainder receipt, total slots.
  flash5 constant text[][] := ARRAY[
    ['F00328','300adb9c','da7ec4064e399a0b306e837e7bcbc27e3500f4258822e703dc0b240d83bc584a','ff3ef3e8b3810a1c645788c32d59539832d9b604437930673797239acab391f5','10'],
    ['F01328','823c19a6','5af4f51d6e055cca7a9a1aa8a3350fc77603cf2c95b55151a3e4c7ee49fcec95','ecaf6586fabb0cfe6757f09f2958405892835e62f490735a5640c4a8b07833cd','18'],
    ['F02328','428c599f','72385d22f58121c7da2cd0679047cb8471e09143a2fda253f44a082f4aafcf35','157a56faae82953fcf70482eb4f7bb4d1c9fcb5f48f18cdd03cc36f8f20f2030','20'],
    ['F03328','9d8ffe49','27052a26decc350f43a89ec00bd01163c5a5f2f142d4d8a056868d79a4ad18d2','56bb95b295d4d4aadd0422ab6d44dc603b296af3de62f867bde427f63713188c','20']
  ];
  target_batch constant text := 'pool-300adb9c520f1b6ba50a4f377939f2aac20e1e440418fc457adaf60387931bff';
  model constant text := 'mistralai/mistral-5-flash';
  registered constant text := 'SN71 base-skill Mistral 5 Flash %';
  signed_receipt_set constant text := 'c43425ab9afed9352792470ce8fc05dc54d22d1e33dde3e5704a4bd3b4c85789';
  matched integer;
  i integer;
  signed_jobs integer;
  signed_digest text;
  flash_batches text[];
  already_enabled text[];
BEGIN
  IF to_regclass('arena_ops.approved_scopes') IS NULL
     OR to_regclass('arena_ops.priority_audit') IS NULL
     OR to_regprocedure('public.collection_evaluation_canary_complete_v1(text)') IS NULL
     OR to_regprocedure('public.collection_verified_generator_bill_v1(uuid)') IS NULL
  THEN RAISE EXCEPTION 'migration 1043 requires the evaluation and queue gates'; END IF;

  PERFORM 1 FROM arena_ops.approved_scopes WHERE purpose LIKE registered ORDER BY scope_sha256 FOR UPDATE;
  IF (SELECT count(*) FROM arena_ops.approved_scopes WHERE purpose LIKE registered) <> 8 THEN
    RAISE EXCEPTION 'migration 1043 requires the exact migration 1040 receipt set';
  END IF;
  -- Verify every frozen 1040 receipt, purpose, size, cap and enabled state.
  FOR i IN SELECT generate_subscripts(flash5,1) LOOP
    IF NOT EXISTS (
      SELECT FROM arena_ops.approved_scopes a
       WHERE a.scope_sha256=flash5[i][3]
         AND (a.purpose,a.slot_count,a.max_spend_microusd,a.enabled) =
             (format('SN71 base-skill Mistral 5 Flash %s %s canary, slots 0-1',flash5[i][1],flash5[i][2]),
              2,24000,(flash5[i][1]='F00328'))
    ) OR NOT EXISTS (
      SELECT FROM arena_ops.approved_scopes a
       WHERE a.scope_sha256=flash5[i][4]
         AND (a.purpose,a.slot_count,a.max_spend_microusd,a.enabled) =
             (format('SN71 base-skill Mistral 5 Flash %s %s remainder, slots 2-%s',
                     flash5[i][1],flash5[i][2],flash5[i][5]::integer-1),
              flash5[i][5]::integer-2,(flash5[i][5]::integer-2)*12000,(flash5[i][1]='F00328'))
    ) THEN
      RAISE EXCEPTION 'migration 1043 Mistral 5 Flash receipt drift for %',flash5[i][1];
    END IF;
  END LOOP;

  SELECT array_agg(batch_id ORDER BY batch_id) INTO flash_batches
    FROM public.collection_batches
   WHERE batch_id IN (
     'pool-300adb9c520f1b6ba50a4f377939f2aac20e1e440418fc457adaf60387931bff',
     'pool-823c19a64caa4544de5d58283ed1f8285ea3ec3ef74306dc3c5249096046d749',
     'pool-428c599f754c9511bdeca9860ded99fcbac69c3f1b33189b5ab0b89085ea948e',
     'pool-9d8ffe49e4a176beb48521f9048831535c08ec5f4e64a5e4107aed12806e9ae3');
  IF cardinality(flash_batches)<>4 THEN RAISE EXCEPTION 'migration 1043 requires all four Flash 5 batches'; END IF;
  IF NOT EXISTS (
       SELECT FROM public.collection_evaluation_rosters
        WHERE batch_id=target_batch AND namespace='evaluation' AND purpose='evaluation_chat_v1'
          AND route_map=jsonb_build_object(model,'mistral/zdr')
          AND slot_caps=jsonb_build_object(model,12000)
          AND canary_slots=ARRAY[0,1] AND max_unique_requests=64
     ) OR NOT EXISTS (
       SELECT FROM public.collection_batches b
        WHERE b.batch_id=target_batch AND b.mode='live'
          AND b.harness_commit='9f3206401fc7b8b9fbc7b36252556dc762637755'
          AND b.scenario_ids=(SELECT jsonb_agg(format('F00328-s%s',n) ORDER BY n)
                                FROM generate_series(1,10) AS slots(n))
          AND b.models=(SELECT jsonb_agg(model ORDER BY n) FROM generate_series(1,10) AS slots(n))
          AND b.prices=jsonb_build_object(model,0)
          AND b.budgets=jsonb_build_object(model,12000)
          AND b.experiment_terms_hash='sha256:1655fcba4ba721aa1559c073e1430853450b1771ebf2dea7c74c5a74c4768df1'
     ) THEN
    RAISE EXCEPTION 'migration 1043 F00328 roster, route or cap drift';
  END IF;
  SELECT array_agg(scope_sha256 ORDER BY scope_sha256) INTO already_enabled
    FROM arena_ops.approved_scopes WHERE purpose LIKE registered AND enabled;
  IF already_enabled IS DISTINCT FROM ARRAY[
       'da7ec4064e399a0b306e837e7bcbc27e3500f4258822e703dc0b240d83bc584a',
       'ff3ef3e8b3810a1c645788c32d59539832d9b604437930673797239acab391f5']::text[] THEN
    RAISE EXCEPTION 'migration 1043 requires only the two completed F00328 windows enabled';
  END IF;

  -- F00328 must retain exactly its ten native selections at the frozen cap.
  SELECT count(*) INTO matched FROM public.collection_selected_slots
   WHERE batch_id=target_batch AND slot BETWEEN 0 AND 9 AND work_rank=0 AND draw_cap=12000;
  IF matched<>10 OR (SELECT count(*) FROM public.collection_selected_slots WHERE batch_id=ANY(flash_batches))<>10 THEN
    RAISE EXCEPTION 'migration 1043 requires only the ten F00328 selections';
  END IF;
  IF NOT public.collection_evaluation_canary_complete_v1(target_batch) THEN
    RAISE EXCEPTION 'migration 1043 F00328 canary is incomplete';
  END IF;
  IF (SELECT count(*) FROM public.collection_jobs WHERE batch_id=ANY(flash_batches))<>10
     OR EXISTS (
       SELECT FROM public.collection_jobs j
        WHERE j.batch_id=ANY(flash_batches)
          AND (j.batch_id<>target_batch OR j.slot NOT BETWEEN 0 AND 9 OR j.attempt IS DISTINCT FROM 1
               OR j.status<>'accepted' OR j.finished_at IS NULL OR j.artifact_sha256 IS NULL
               OR j.quality IS DISTINCT FROM '{"training_status":"evaluation_only","payment_rule":"verified_actual_cost_v1"}'::jsonb
               OR j.model IS DISTINCT FROM (SELECT b.models->>(j.slot::integer) FROM public.collection_batches b WHERE b.batch_id=target_batch)
               OR j.scenario_id IS DISTINCT FROM (SELECT b.scenario_ids->>(j.slot::integer) FROM public.collection_batches b WHERE b.batch_id=target_batch)
               OR public.collection_verified_generator_bill_v1(j.job_id) IS NULL)
     ) OR (SELECT count(DISTINCT slot) FROM public.collection_jobs WHERE batch_id=target_batch)<>10 THEN
    RAISE EXCEPTION 'migration 1043 requires ten exact accepted and billed F00328 jobs';
  END IF;

  -- The first pair and remainder must be the only applied Flash receipts.
  IF (SELECT count(*) FROM arena_ops.priority_audit a
       JOIN arena_ops.approved_scopes s USING(scope_sha256) WHERE s.purpose LIKE registered)<>2
     OR NOT EXISTS (SELECT FROM arena_ops.priority_audit WHERE scope_sha256=flash5[1][3]
                     AND applied AND slot_count=2 AND changed_count=2 AND action_counts='{"add":2}'::jsonb)
     OR NOT EXISTS (SELECT FROM arena_ops.priority_audit WHERE scope_sha256=flash5[1][4]
                     AND applied AND slot_count=8 AND changed_count=8 AND action_counts='{"add":8}'::jsonb) THEN
    RAISE EXCEPTION 'migration 1043 found unexpected Flash selection, job or audit activity';
  END IF;

  -- Require ten bound, settled signed receipts and the independently verified ordered set digest.
  IF (SELECT count(*) FROM public.collection_vault_dispatches d
       JOIN public.collection_jobs j USING(job_id) WHERE j.batch_id=target_batch)<>10 THEN
    RAISE EXCEPTION 'migration 1043 requires one signed vault receipt per F00328 job';
  END IF;
  SELECT count(DISTINCT j.job_id),
         encode(sha256(convert_to(string_agg(encode(sha256(convert_to(d.receipt::text,'UTF8')),'hex'),','
                                                    ORDER BY j.slot),'UTF8')),'hex')
    INTO signed_jobs,signed_digest
    FROM public.collection_jobs j
    JOIN public.collection_vault_dispatches d ON d.job_id=j.job_id AND d.request_id='eval-0'
    JOIN public.collection_calls c ON (c.job_id,c.request_id)=(d.job_id,d.request_id)
    JOIN public.collection_call_receipts r ON (r.job_id,r.request_id)=(d.job_id,d.request_id)
   WHERE j.batch_id=target_batch AND j.slot BETWEEN 0 AND 9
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
  IF signed_jobs<>10 OR signed_digest IS DISTINCT FROM signed_receipt_set THEN
    RAISE EXCEPTION 'migration 1043 signed F00328 receipt set differs from the verified audit digest';
  END IF;

  UPDATE arena_ops.approved_scopes a SET enabled=true
    FROM generate_subscripts(flash5,1) AS s(idx)
   WHERE s.idx BETWEEN 2 AND 4 AND NOT a.enabled AND a.scope_sha256=flash5[s.idx][3]
     AND a.purpose=format('SN71 base-skill Mistral 5 Flash %s %s canary, slots 0-1',
                          flash5[s.idx][1],flash5[s.idx][2])
     AND a.slot_count=2 AND a.max_spend_microusd=24000;
  SELECT count(*) INTO matched FROM arena_ops.approved_scopes a
   WHERE a.enabled AND a.scope_sha256=ANY(ARRAY[flash5[2][3],flash5[3][3],flash5[4][3]]::text[]);
  IF matched<>3 OR (SELECT count(*) FROM arena_ops.approved_scopes WHERE purpose LIKE registered AND enabled)<>5 THEN
    RAISE EXCEPTION 'migration 1043 did not enable exactly the three requested canary pairs';
  END IF;
END $release$;
COMMIT;
