-- Requested effort low. Effective provider effort remains unverified.
-- Poet-26B card 205, G00330: open slots 2-9 only after its signed canary settles.
-- Requires 1056 registration, 1057 first-pair approval, exact applied selection,
-- and the existing accepted-and-billed canary gate. No selection or job changes.
BEGIN;
SET LOCAL search_path=pg_catalog;
SET LOCAL lock_timeout='5s';
SET LOCAL statement_timeout='60s';
SELECT pg_advisory_xact_lock(hashtextextended('lab-arena-claim-control',0));
SELECT pg_advisory_xact_lock(hashtextextended('collection_claim:finney:71',0));

DO $release$
DECLARE
  target_batch constant text := 'pool-dcee2b0be81c20beae92f54cf323ccd292e9f9a0d55bb79cee415bb062864f72';
  first_receipt constant text := '55b09e4675ffc9cd0556521b7619a06f8a75101d7b7909d71b08b5f162b9367e';
  remainder_receipt constant text := '8c2da5130e7cd8c17c3dca4e54a7f949d7900a7aa0bad0cbacc2bd0a6178f619';
  model constant text := 'openai/gpt-6.3-astra';
  registered constant text := 'SN71 base-skill GPT-6.3 Astra low %';
  astra_batches constant text[] := ARRAY[
    'pool-dcee2b0be81c20beae92f54cf323ccd292e9f9a0d55bb79cee415bb062864f72',
    'pool-f4fc4ac205cc198de03a367da15a808841aad42f948bb861f91f2ba08b18410f',
    'pool-bc20ab81f5e5eb8d7b7ee74443ff231811bacc98ea32bd2034ee53dfe497ac37',
    'pool-919b4a245773c7c22e2f6ab626cbd3a5afc6fa8ce125e3e7c2096d7a50b7fd7a'
  ];
  matched integer;
  signed_jobs integer;
BEGIN
  IF to_regclass('arena_ops.approved_scopes') IS NULL
     OR to_regclass('arena_ops.priority_audit') IS NULL
     OR to_regprocedure('public.collection_evaluation_canary_complete_v1(text)') IS NULL
  THEN RAISE EXCEPTION 'migration 1061 requires the evaluation and queue gates'; END IF;

  -- Hold all Astra receipts and selection accounting while checking the gate.
  PERFORM 1 FROM arena_ops.approved_scopes WHERE purpose LIKE registered ORDER BY scope_sha256 FOR UPDATE;
  IF (SELECT count(*) FROM arena_ops.approved_scopes WHERE purpose LIKE registered) <> 8 THEN
    RAISE EXCEPTION 'migration 1061 requires the exact migration 1056 receipt set';
  END IF;
  IF NOT EXISTS (
       SELECT FROM arena_ops.approved_scopes
        WHERE scope_sha256=first_receipt
          AND purpose='SN71 base-skill GPT-6.3 Astra low G00330 dcee2b0b canary, slots 0-1'
          AND slot_count=2 AND max_spend_microusd=2880000 AND enabled
     ) OR NOT EXISTS (
       SELECT FROM arena_ops.approved_scopes
        WHERE scope_sha256=remainder_receipt
          AND purpose='SN71 base-skill GPT-6.3 Astra low G00330 dcee2b0b remainder, slots 2-9'
          AND slot_count=8 AND max_spend_microusd=11520000 AND NOT enabled
     ) THEN
    RAISE EXCEPTION 'migration 1061 first pair or untouched remainder receipt differs';
  END IF;
  IF (SELECT count(*) FROM arena_ops.approved_scopes WHERE purpose LIKE registered AND enabled) <> 1
     OR EXISTS (SELECT FROM arena_ops.approved_scopes
                 WHERE purpose LIKE registered AND enabled AND scope_sha256<>first_receipt) THEN
    RAISE EXCEPTION 'migration 1061 found another enabled GPT-6.3 Astra low scope';
  END IF;

  -- Keep the original immutable study and per-slot cap intact.
  IF NOT EXISTS (
       SELECT FROM public.collection_evaluation_rosters
        WHERE batch_id=target_batch AND namespace='evaluation' AND purpose='evaluation_chat_v1'
          AND route_map=jsonb_build_object(model,'openai')
          AND slot_caps=jsonb_build_object(model,1440000)
          AND canary_slots=ARRAY[0,1] AND max_unique_requests=64
     ) OR NOT EXISTS (
       SELECT FROM public.collection_batches b
        WHERE b.batch_id=target_batch AND b.mode='live'
          AND b.harness_commit='0c811aa95e6a515f3fbe0f718ee97390d91d47b8'
          AND b.scenario_ids=(SELECT jsonb_agg(format('G00330-s%s',n) ORDER BY n)
                                FROM generate_series(1,10) AS slots(n))
          AND b.models=(SELECT jsonb_agg(model ORDER BY n) FROM generate_series(1,10) AS slots(n))
          AND b.prices=jsonb_build_object(model,0)
          AND b.budgets=jsonb_build_object(model,1440000)
          AND b.experiment_terms_hash='sha256:1655fcba4ba721aa1559c073e1430853450b1771ebf2dea7c74c5a74c4768df1'
     ) THEN
    RAISE EXCEPTION 'migration 1061 G00330 roster, route or cap drift';
  END IF;

  -- Only the two exact canary slots may be selected or have a job in any Astra block.
  SELECT count(*) INTO matched FROM public.collection_selected_slots
   WHERE batch_id=ANY(astra_batches)
     AND batch_id=target_batch AND slot IN (0,1) AND work_rank=0 AND draw_cap=1440000;
  IF matched<>2 OR (SELECT count(*) FROM public.collection_selected_slots WHERE batch_id=ANY(astra_batches))<>2 THEN
    RAISE EXCEPTION 'migration 1061 requires only the exact G00330 canary selection';
  END IF;

  -- The native priority audit must prove exactly one committed 0-1 selection.
  IF (SELECT count(*) FROM arena_ops.priority_audit a
       JOIN arena_ops.approved_scopes s USING(scope_sha256) WHERE s.purpose LIKE registered)<>1
     OR NOT EXISTS (
       SELECT FROM arena_ops.priority_audit
        WHERE scope_sha256=first_receipt AND applied AND slot_count=2 AND changed_count=2
          AND action_counts='{"add":2}'::jsonb
     ) THEN
    RAISE EXCEPTION 'migration 1061 requires the exact committed G00330 first-pair selection';
  END IF;

  -- Use the shared accepted, finished, artifact and settled-bill gate, and require
  -- its two jobs to retain their matching signed vault receipts.
  IF NOT public.collection_evaluation_canary_complete_v1(target_batch) THEN
    RAISE EXCEPTION 'migration 1061 G00330 canary has not completed';
  END IF;
  IF EXISTS (SELECT FROM public.collection_jobs
              WHERE batch_id=ANY(astra_batches)
                AND (batch_id<>target_batch OR slot NOT IN (0,1) OR attempt<>1))
     OR (SELECT count(*) FROM public.collection_jobs WHERE batch_id=ANY(astra_batches))<>2 THEN
    RAISE EXCEPTION 'migration 1061 found unexpected GPT-6.3 Astra low job activity';
  END IF;
  SELECT count(DISTINCT j.job_id) INTO signed_jobs
    FROM public.collection_jobs j
    JOIN public.collection_vault_dispatches d ON d.job_id=j.job_id AND d.request_id='eval-0'
    JOIN public.collection_calls c ON (c.job_id,c.request_id)=(d.job_id,d.request_id)
    JOIN public.collection_call_receipts r ON (r.job_id,r.request_id)=(d.job_id,d.request_id)
   WHERE j.batch_id=target_batch AND j.slot IN (0,1)
     AND d.receipt IS NOT NULL AND length(coalesce(d.receipt->>'signature',''))>0
     AND length(coalesce(d.receipt->>'public_key',''))>0
     -- Pin the complete JSONB receipts after trust.verify_signed against the
     -- attested vault identity. A changed signature, key or document fails.
     AND encode(sha256(convert_to(d.receipt::text,'UTF8')),'hex')=CASE j.slot
          WHEN 0 THEN '0f0b008e95de58e1093888626dc350481daa081b6ca416ef3a08fce7d4ee4ea8'
          WHEN 1 THEN '7b71cfbd0b9c51b14feadde5a34126e4c7ef63eefb1ba4dd4cfb0958f1ab37d5'
         END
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
  IF signed_jobs<>2 THEN RAISE EXCEPTION 'migration 1061 requires both signed G00330 canary receipts'; END IF;

  UPDATE arena_ops.approved_scopes
     SET enabled=true
   WHERE scope_sha256=remainder_receipt AND NOT enabled
     AND purpose='SN71 base-skill GPT-6.3 Astra low G00330 dcee2b0b remainder, slots 2-9'
     AND slot_count=8 AND max_spend_microusd=11520000;
  SELECT count(*) INTO matched FROM arena_ops.approved_scopes
   WHERE purpose LIKE registered AND enabled;
  IF matched<>2 OR NOT EXISTS (
       SELECT FROM arena_ops.approved_scopes
        WHERE scope_sha256=remainder_receipt AND enabled AND slot_count=8 AND max_spend_microusd=11520000
     ) THEN
    RAISE EXCEPTION 'migration 1061 did not enable exactly the G00330 remainder';
  END IF;
END $release$;
COMMIT;
