-- 756: accept only the six new positions of original block 02.
-- All 60 responses from block 01 were independently checked.
-- Audit 230f4b67ca19ab415135851dd7563f78077e9e07aea3cf0edfcc1b8b8838be31
-- Intake 4a7cff9ce50808c2482c36ece011dcd0226021ca5f516c1069b76d355e869c78
BEGIN;
SET LOCAL search_path=pg_catalog;
SET LOCAL lock_timeout='5s';
SET LOCAL statement_timeout='60s';
SELECT pg_advisory_xact_lock(hashtextextended('lab-arena-claim-control',0));
SELECT pg_advisory_xact_lock(hashtextextended('collection_claim:finney:71',0));

-- The operator separately verifies signatures, commercial review, current
-- route and funded claims. No request selection or later block here.
DO $release$
DECLARE
  arm record;
  bid text;
  prior text;
  target text;
  opened text[];
  model_id text;
  slot_cap integer;
  source_commit constant text := '52e296ecb331fcdc5e8918bb8eed6ebf5257ea55';
  signed_jobs bigint; signed_slots bigint; generations bigint;
  provider_sum bigint; target_sum bigint; signed_digest text;
BEGIN
  PERFORM 1 FROM arena_ops.approved_scopes
    WHERE purpose LIKE 'Precedence pair (precedence-pairs-2026-12-25) %'
    ORDER BY scope_sha256 FOR UPDATE;
  IF (SELECT count(*) FROM arena_ops.approved_scopes
           WHERE purpose LIKE 'Precedence pair (precedence-pairs-2026-12-25) %')<>36
     OR EXISTS (SELECT FROM arena_ops.approved_scopes
          WHERE purpose LIKE 'Precedence pair (precedence-pairs-2026-12-25) %'
            AND split_part(purpose,' ',4) NOT IN ('VPM00','VPG00','VPN00','VPM01','VPG01','VPN01','VPM02','VPG02','VPN02') AND enabled)
     OR (SELECT count(*) FROM arena_ops.approved_scopes
          WHERE purpose LIKE 'Precedence pair (precedence-pairs-2026-12-25) %' AND enabled) NOT IN (12,15)
  THEN RAISE EXCEPTION '756 wrong window inventory'; END IF;
  IF (SELECT count(*) FROM arena_ops.approved_scopes
      WHERE purpose LIKE 'Precedence pair (precedence-pairs-2026-12-25) %'
       AND split_part(purpose,' ',4) IN ('VPM00','VPG00','VPN00') AND enabled)<>6
  THEN RAISE EXCEPTION '756 original history differs'; END IF;
  FOR arm IN SELECT * FROM (VALUES
    ('VPM01', 'pool-fdcf8669086b4f6f69ddcbbb23f04877659fe43dbbfbd58076d849d5b0c103d8',
     '72b577d750e3729d4c63b2ba8b4a2c1f8c9db5ccc4532ef543d645497f778c1c',
     '6f8c91692c31443a4adeaa5ff927e7d0b701d9913a5f0049c941a918c6523166',
     'pool-f044969e545a0743506395a2ead24386e9aa834c59f12bdfdec24d4752cb2a61',
     '4bd9aa4beddfacddc2f18101a60a33b61a4c2db0458415817d31299818a44921',
     'ba9bdbba426a0d35e655a906e825207385d5e3b51bddb3c5c5621a0216a654ee',
     'thinkingmachines/inkling-2-mini', 'primeintellect/flex', 3000,
     'c2f345ba567b4b0f746bef26d2026286f123b75deb133d9eff6c1002a7ec44ac', 4395, 5721),
    ('VPG01', 'pool-9da6cf8ac4570e37b5974cc98cb3413fe63dba3e113a1c7e08fa79412c4d6864',
     'b76168d0a2a56fba75817a449a4e65e0942c0b476f414b8d28a71b34cd495cc5',
     '28ff5b3057c4fc88260bc8db0da891e87568c22dc10d11f9ff8479e61591ff0d',
     'pool-60c9c5fc027ac6ebd25d672d26ba937a6f61f9ad9f6c904d190821f4e2f6dfd4',
     'bb4ed91f7cca87ac9ac2f349127f78ba660989f74e83c5d7ca48e9b8326d5942',
     'e19c511f272687f60364b6258ef59fde3f3028a2027d7cdec4d3452a067e1206',
     'meta/muse-glimmer-1.5', 'deepinfra/fp4', 22500,
     '7fbad88d820d91db46e54e6d4cebb0b3caf31d3490431e08057d7557aec5e09d', 12402, 16131),
    ('VPN01', 'pool-7182fa3322c4498e2051975d5ae272e5fa29dcfd678fdcb8a16a61ae30ce1078',
     '0caf3af1c92d4adbf09bbe43393aba38313ff69cf1beb06126e45ab52a94400a',
     'f38aa768ac1f2d8ad6fa6936851aa158aa9a303662ef28c0f1f7df083d53ddb4',
     'pool-3e3cf74a65c5bef3a64d2da6fa99acf752e7df80aa93a28d60877d5dbf707b21',
     '2937ed02d6c2c8271cc67d58ab8f014e9a0ee751ad8e28e0a61409e8b047b1f2',
     'b6b666aa2d30588c5057041c923998769d8c1a5f42bad12cfdc489a008786b8b',
     'mistralai/mistral-5-nano', 'mistral/zdr', 3100,
     '22b65284782024474a295e6d503823731a7f0b0de29ee72329a2080f085e9946', 1599, 2088)
  ) AS expected(prefix,batch,opening,remaining,next_batch,next_scope,next_hold,model,route,cap,signed_hash,cost,price)
  LOOP
    bid:=arm.batch;
    prior:=arm.opening;
    target:=arm.remaining;
    opened:=ARRAY[bid];
    model_id:=arm.model;
    slot_cap:=arm.cap;
    IF NOT EXISTS (SELECT FROM arena_ops.approved_scopes WHERE scope_sha256=prior AND enabled
            AND purpose=format('Precedence pair (precedence-pairs-2026-12-25) %s canary',arm.prefix)
            AND slot_count=2 AND max_spend_microusd=2*slot_cap)
       OR NOT EXISTS (SELECT FROM arena_ops.approved_scopes WHERE scope_sha256=target AND enabled
            AND purpose=format('Precedence pair (precedence-pairs-2026-12-25) %s held',arm.prefix)
            AND slot_count=18 AND max_spend_microusd=18*slot_cap)
       OR NOT EXISTS (SELECT FROM public.collection_evaluation_rosters
            WHERE batch_id=bid AND canary_slots=ARRAY[0,1]
            AND slot_caps=jsonb_build_object(model_id,slot_cap)
            AND route_map=jsonb_build_object(model_id,arm.route))
       OR EXISTS (SELECT FROM public.collection_standing_route_slots
            WHERE source_batch=bid OR successor_batch=bid)
    THEN RAISE EXCEPTION '756 roster or scope differs'; END IF;
    IF (SELECT count(*) FROM arena_ops.priority_audit WHERE scope_sha256 IN (prior,target))<>2
       OR NOT EXISTS (SELECT FROM arena_ops.priority_audit WHERE scope_sha256=prior AND applied
            AND slot_count=2 AND changed_count=2 AND action_counts='{"add":2}'::jsonb)
       OR NOT EXISTS (SELECT FROM arena_ops.priority_audit WHERE scope_sha256=target AND applied
            AND slot_count=18 AND changed_count=18 AND action_counts='{"add":18}'::jsonb)
       OR (SELECT count(*) FROM public.collection_selected_slots WHERE batch_id=bid)<>20
       OR (SELECT count(*) FROM public.collection_selected_slots WHERE batch_id=bid
             AND slot BETWEEN 0 AND 19 AND work_rank=0 AND draw_cap=slot_cap)<>20
       OR public.collection_evaluation_canary_complete_v1(bid) IS NOT TRUE
       OR (SELECT count(*) FROM public.collection_jobs WHERE batch_id=bid)<>20
       OR (SELECT count(*) FROM public.collection_calls JOIN public.collection_jobs USING(job_id)
            WHERE batch_id=bid)<>20
       OR (SELECT count(*) FROM public.collection_vault_dispatches JOIN public.collection_jobs USING(job_id)
            WHERE batch_id=bid)<>20
       OR (SELECT count(*) FROM public.collection_call_receipts JOIN public.collection_jobs USING(job_id)
            WHERE batch_id=bid)<>20
    THEN RAISE EXCEPTION '756 needs the complete paired block'; END IF;

    SELECT count(DISTINCT j.job_id),count(DISTINCT (j.batch_id,j.slot)),count(DISTINCT bill.provider_id),
           sum(bill.cost_microusd),sum(j.price_microusd),
           encode(sha256(convert_to(string_agg(encode(sha256(convert_to(d.receipt::text,'UTF8')),'hex'),
                    ',' ORDER BY j.batch_id COLLATE "C",j.slot),'UTF8')),'hex')
      INTO signed_jobs,signed_slots,generations,provider_sum,target_sum,signed_digest
      FROM public.collection_jobs j JOIN public.collection_batches b USING(batch_id)
      JOIN public.collection_calls c USING(job_id)
      JOIN public.collection_vault_dispatches d USING(job_id,request_id)
      JOIN public.collection_call_receipts bill USING(job_id,request_id)
     WHERE j.batch_id=ANY(opened) AND j.slot BETWEEN 0 AND 19 AND j.attempt=1
       AND j.mode='live' AND j.harness_commit=source_commit AND j.model=model_id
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
    IF signed_jobs<>20 OR signed_slots<>20 OR generations<>20
       OR signed_digest IS DISTINCT FROM arm.signed_hash
       OR provider_sum IS DISTINCT FROM arm.cost::bigint
       OR target_sum IS DISTINCT FROM arm.price::bigint
    THEN RAISE EXCEPTION 'Precedence #756 signed evidence, bill or target differs'; END IF;


    IF NOT EXISTS (SELECT FROM arena_ops.approved_scopes WHERE scope_sha256=arm.next_scope
           AND purpose=format('Precedence pair (precedence-pairs-2026-12-25) %s02 canary',left(arm.prefix,3))
           AND slot_count=2 AND max_spend_microusd=2*slot_cap)
       OR NOT EXISTS (SELECT FROM arena_ops.approved_scopes WHERE scope_sha256=arm.next_hold AND NOT enabled
           AND purpose=format('Precedence pair (precedence-pairs-2026-12-25) %s02 held',left(arm.prefix,3))
           AND slot_count=18 AND max_spend_microusd=18*slot_cap)
       OR NOT EXISTS (SELECT FROM public.collection_evaluation_rosters r
           JOIN public.collection_batches b USING(batch_id) WHERE r.batch_id=arm.next_batch
           AND r.canary_slots=ARRAY[0,1] AND r.slot_caps=jsonb_build_object(model_id,slot_cap)
           AND r.route_map=jsonb_build_object(model_id,arm.route) AND b.harness_commit=source_commit
           AND b.mode='live' AND b.budgets=r.slot_caps AND jsonb_array_length(b.scenario_ids)=20
           AND b.scenario_ids->>0=left(arm.prefix,3)||'02-s1')
       OR EXISTS (SELECT FROM public.collection_standing_route_slots
           WHERE source_batch=arm.next_batch OR successor_batch=arm.next_batch)
       OR EXISTS (SELECT FROM public.collection_selected_slots WHERE batch_id=arm.next_batch)
       OR EXISTS (SELECT FROM public.collection_jobs WHERE batch_id=arm.next_batch)
       OR EXISTS (SELECT FROM arena_ops.priority_audit WHERE scope_sha256 IN (arm.next_scope,arm.next_hold))
    THEN RAISE EXCEPTION '756 next scope or activity differs'; END IF;
    UPDATE arena_ops.approved_scopes SET enabled=true WHERE scope_sha256=arm.next_scope AND NOT enabled;
  END LOOP;
  IF (SELECT count(*) FROM arena_ops.approved_scopes WHERE enabled
       AND purpose LIKE 'Precedence pair (precedence-pairs-2026-12-25) %')<>15
  THEN RAISE EXCEPTION '756 next opening missing'; END IF;
END $release$;
COMMIT;
