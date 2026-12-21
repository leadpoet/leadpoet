-- Poet-26B card 194, N00329: open slots 2-9 only after its signed canary settles.
-- Requires 1051 registration, 1052 first-pair approval, exact applied selection,
-- and the existing accepted-and-billed canary gate. No selection or job changes.
BEGIN;
SET LOCAL search_path=pg_catalog;
SET LOCAL lock_timeout='5s';
SET LOCAL statement_timeout='60s';
SELECT pg_advisory_xact_lock(hashtextextended('lab-arena-claim-control',0));
SELECT pg_advisory_xact_lock(hashtextextended('collection_claim:finney:71',0));

DO $release$
DECLARE
  target_batch constant text := 'pool-60e9cdf641831488320db5dec3811d8a136ad73642a17a56bba5c3c920f678ec';
  first_receipt constant text := '93ad201bd4f1eece44d531f83db4472965d1324be11fb65f339fbbafdf844014';
  remainder_receipt constant text := 'cb77eb8fb29c1c3c5d3bb4caa19e9e672d4ec7bd058fff7ba2cbd2bbecb5febd';
  model constant text := 'mistralai/mistral-5-nano';
  registered constant text := 'SN71 base-skill Mistral 5 Nano %';
  nano_batches constant text[] := ARRAY[
    'pool-60e9cdf641831488320db5dec3811d8a136ad73642a17a56bba5c3c920f678ec',
    'pool-63b547d2569d11bd1f55b39096a828eb379c39ee0c953bb2584695a79a17969a',
    'pool-966baccec0f2c77ce80de51e280b534b943b0be8811d10a698a7b483387683bc',
    'pool-0634e7964a7b8aecafa79a9c753f71125f64cd48381968099c44ef6f8f755223'
  ];
  matched integer;
  signed_jobs integer;
BEGIN
  IF to_regclass('arena_ops.approved_scopes') IS NULL
     OR to_regclass('arena_ops.priority_audit') IS NULL
     OR to_regprocedure('public.collection_evaluation_canary_complete_v1(text)') IS NULL
  THEN RAISE EXCEPTION 'migration 1053 requires the evaluation and queue gates'; END IF;

  -- Hold all Nano receipts and selection accounting while checking the gate.
  PERFORM 1 FROM arena_ops.approved_scopes WHERE purpose LIKE registered ORDER BY scope_sha256 FOR UPDATE;
  IF (SELECT count(*) FROM arena_ops.approved_scopes WHERE purpose LIKE registered) <> 8 THEN
    RAISE EXCEPTION 'migration 1053 requires the exact migration 1051 receipt set';
  END IF;
  IF NOT EXISTS (
       SELECT FROM arena_ops.approved_scopes
        WHERE scope_sha256=first_receipt
          AND purpose='SN71 base-skill Mistral 5 Nano N00329 60e9cdf6 canary, slots 0-1'
          AND slot_count=2 AND max_spend_microusd=12000 AND enabled
     ) OR NOT EXISTS (
       SELECT FROM arena_ops.approved_scopes
        WHERE scope_sha256=remainder_receipt
          AND purpose='SN71 base-skill Mistral 5 Nano N00329 60e9cdf6 remainder, slots 2-9'
          AND slot_count=8 AND max_spend_microusd=48000 AND NOT enabled
     ) THEN
    RAISE EXCEPTION 'migration 1053 first pair or untouched remainder receipt differs';
  END IF;
  IF (SELECT count(*) FROM arena_ops.approved_scopes WHERE purpose LIKE registered AND enabled) <> 1
     OR EXISTS (SELECT FROM arena_ops.approved_scopes
                 WHERE purpose LIKE registered AND enabled AND scope_sha256<>first_receipt) THEN
    RAISE EXCEPTION 'migration 1053 found another enabled Mistral 5 Nano scope';
  END IF;

  -- Keep the original immutable study and per-slot cap intact.
  IF NOT EXISTS (
       SELECT FROM public.collection_evaluation_rosters
        WHERE batch_id=target_batch AND namespace='evaluation' AND purpose='evaluation_chat_v1'
          AND route_map=jsonb_build_object(model,'mistral/zdr')
          AND slot_caps=jsonb_build_object(model,6000)
          AND canary_slots=ARRAY[0,1] AND max_unique_requests=64
     ) OR NOT EXISTS (
       SELECT FROM public.collection_batches b
        WHERE b.batch_id=target_batch AND b.mode='live'
          AND b.harness_commit='1ee7538961490bf08816e7a1163c06af3865519d'
          AND b.scenario_ids=(SELECT jsonb_agg(format('N00329-s%s',n) ORDER BY n)
                                FROM generate_series(1,10) AS slots(n))
          AND b.models=(SELECT jsonb_agg(model ORDER BY n) FROM generate_series(1,10) AS slots(n))
          AND b.prices=jsonb_build_object(model,0)
          AND b.budgets=jsonb_build_object(model,6000)
          AND b.experiment_terms_hash='sha256:1655fcba4ba721aa1559c073e1430853450b1771ebf2dea7c74c5a74c4768df1'
     ) THEN
    RAISE EXCEPTION 'migration 1053 N00329 roster, route or cap drift';
  END IF;

  -- Only the two exact canary slots may be selected or have a job in any Nano block.
  SELECT count(*) INTO matched FROM public.collection_selected_slots
   WHERE batch_id=ANY(nano_batches)
     AND batch_id=target_batch AND slot IN (0,1) AND work_rank=0 AND draw_cap=6000;
  IF matched<>2 OR (SELECT count(*) FROM public.collection_selected_slots WHERE batch_id=ANY(nano_batches))<>2 THEN
    RAISE EXCEPTION 'migration 1053 requires only the exact N00329 canary selection';
  END IF;

  -- The native priority audit must prove exactly one committed 0-1 selection.
  IF (SELECT count(*) FROM arena_ops.priority_audit a
       JOIN arena_ops.approved_scopes s USING(scope_sha256) WHERE s.purpose LIKE registered)<>1
     OR NOT EXISTS (
       SELECT FROM arena_ops.priority_audit
        WHERE scope_sha256=first_receipt AND applied AND slot_count=2 AND changed_count=2
          AND action_counts='{"add":2}'::jsonb
     ) THEN
    RAISE EXCEPTION 'migration 1053 requires the exact committed N00329 first-pair selection';
  END IF;

  -- Use the shared accepted, finished, artifact and settled-bill gate, and require
  -- its two jobs to retain their matching signed vault receipts.
  IF NOT public.collection_evaluation_canary_complete_v1(target_batch) THEN
    RAISE EXCEPTION 'migration 1053 N00329 canary has not completed';
  END IF;
  IF EXISTS (SELECT FROM public.collection_jobs
              WHERE batch_id=ANY(nano_batches)
                AND (batch_id<>target_batch OR slot NOT IN (0,1) OR attempt<>1))
     OR (SELECT count(*) FROM public.collection_jobs WHERE batch_id=ANY(nano_batches))<>2 THEN
    RAISE EXCEPTION 'migration 1053 found unexpected Mistral 5 Nano job activity';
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
          WHEN 0 THEN '457b75933967fce59acee904fe00f5c5e2001de3706e8ad17d02ef272c7fbe4b'
          WHEN 1 THEN '2a52dcec13e1d362db1008b250776846552a5bfccc52cb76aab0489fe88d5572'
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
  IF signed_jobs<>2 THEN RAISE EXCEPTION 'migration 1053 requires both signed N00329 canary receipts'; END IF;

  UPDATE arena_ops.approved_scopes
     SET enabled=true
   WHERE scope_sha256=remainder_receipt AND NOT enabled
     AND purpose='SN71 base-skill Mistral 5 Nano N00329 60e9cdf6 remainder, slots 2-9'
     AND slot_count=8 AND max_spend_microusd=48000;
  SELECT count(*) INTO matched FROM arena_ops.approved_scopes
   WHERE purpose LIKE registered AND enabled;
  IF matched<>2 OR NOT EXISTS (
       SELECT FROM arena_ops.approved_scopes
        WHERE scope_sha256=remainder_receipt AND enabled AND slot_count=8 AND max_spend_microusd=48000
     ) THEN
    RAISE EXCEPTION 'migration 1053 did not enable exactly the N00329 remainder';
  END IF;
END $release$;
COMMIT;
