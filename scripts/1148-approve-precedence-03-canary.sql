-- 756. Only the original canary grants of block 03. No automated selection.
-- Independent review 0b601ad3d42017843836465957345e35d38167328d0cae983dbe6963f9645369
-- Native intake 33d2b663ddfd60ce5df72ccb2160674cbb05209c421ffd72cb39c142264bd589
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
  IF (SELECT count(*) FROM arena_ops.approved_scopes WHERE purpose LIKE 'Precedence pair (precedence-pairs-2026-12-25) %')<>36
     OR EXISTS (SELECT FROM arena_ops.approved_scopes
          WHERE purpose LIKE 'Precedence pair (precedence-pairs-2026-12-25) %' AND enabled AND split_part(purpose,' ',4) NOT IN ('VPM00','VPG00','VPN00','VPM01','VPG01','VPN01','VPM02','VPG02','VPN02','VPM03','VPG03','VPN03'))
     OR (SELECT count(*) FROM arena_ops.approved_scopes
          WHERE purpose LIKE 'Precedence pair (precedence-pairs-2026-12-25) %' AND enabled) NOT IN (18,21)
     OR (SELECT count(*) FROM arena_ops.approved_scopes
          WHERE purpose LIKE 'Precedence pair (precedence-pairs-2026-12-25) %' AND enabled AND split_part(purpose,' ',4) IN ('VPM00','VPG00','VPN00','VPM01','VPG01','VPN01'))<>12
  THEN RAISE EXCEPTION '756 wrong window inventory'; END IF;
  FOR arm IN SELECT * FROM (VALUES
    ('VPM02', 'pool-f044969e545a0743506395a2ead24386e9aa834c59f12bdfdec24d4752cb2a61',
     '4bd9aa4beddfacddc2f18101a60a33b61a4c2db0458415817d31299818a44921',
     'ba9bdbba426a0d35e655a906e825207385d5e3b51bddb3c5c5621a0216a654ee',
     'pool-b9c6bb8ca65656d3f23382a23924dbe7b0129da3b3864bf226e92140201c68cf',
     '2273400b9552dbca0a52d3d84aeb8a0a04e2649a8786e4b65259ad15c53aaff8',
     '96e195abf750b4160a973431e8b7be03653d015e6f01be1a69ebd2c6de8b500e',
     'thinkingmachines/inkling-2-mini', 'primeintellect/flex', 3000,
     '405f6dbee5e18033290d14f4a88ea469c30af2c6e941c2a8a0b8218579cbde0a', 4325, 5632),
    ('VPG02', 'pool-60c9c5fc027ac6ebd25d672d26ba937a6f61f9ad9f6c904d190821f4e2f6dfd4',
     'bb4ed91f7cca87ac9ac2f349127f78ba660989f74e83c5d7ca48e9b8326d5942',
     'e19c511f272687f60364b6258ef59fde3f3028a2027d7cdec4d3452a067e1206',
     'pool-e03e0914d5a4b692dbdf6daf2a55649dc5f9369f83d699a1ac113b432bba45b5',
     'e12cc0fdaa811b2ddf2589de7aff0fcf84d6e590c210997b3e92fff3e738cfc9',
     'a8d5851c31574ecd607a4dc6a2e64b50368bd0759cbda4e3c88244aa514974ed',
     'meta/muse-glimmer-1.5', 'deepinfra/fp4', 22500,
     '10a8dfcd455bc9fc813a2ad641ad3d08ca122f29603a7a03224e3f513d3c1bf1', 12092, 15729),
    ('VPN02', 'pool-3e3cf74a65c5bef3a64d2da6fa99acf752e7df80aa93a28d60877d5dbf707b21',
     '2937ed02d6c2c8271cc67d58ab8f014e9a0ee751ad8e28e0a61409e8b047b1f2',
     'b6b666aa2d30588c5057041c923998769d8c1a5f42bad12cfdc489a008786b8b',
     'pool-4469e9079d0a9fd56ce8b554d73cba19637e3298bc1ef3828efb88f6dea4fd80',
     'f3db5bfd28530d3efef93d5f09e546edbf0e9bd3c8f78630051c798f0472b401',
     'f9f644eefc999394a769efa3d9c39fd335987aaf6b37459e2ecc0b99ef731a66',
     'mistralai/mistral-5-nano', 'mistral/zdr', 3100,
     '34e23a491496acb99f1a0d38a1a62ac87c8b6f45cd31a11a98216bd2dc0bfa4c', 1693, 2211)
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
           AND purpose=format('Precedence pair (precedence-pairs-2026-12-25) %s03 canary',left(arm.prefix,3))
           AND slot_count=2 AND max_spend_microusd=2*slot_cap)
       OR NOT EXISTS (SELECT FROM arena_ops.approved_scopes WHERE scope_sha256=arm.next_hold AND NOT enabled
           AND purpose=format('Precedence pair (precedence-pairs-2026-12-25) %s03 held',left(arm.prefix,3))
           AND slot_count=18 AND max_spend_microusd=18*slot_cap)
       OR NOT EXISTS (SELECT FROM public.collection_evaluation_rosters r
           JOIN public.collection_batches b USING(batch_id) WHERE r.batch_id=arm.next_batch
           AND r.canary_slots=ARRAY[0,1] AND r.slot_caps=jsonb_build_object(model_id,slot_cap)
           AND r.route_map=jsonb_build_object(model_id,arm.route) AND b.harness_commit=source_commit
           AND b.mode='live' AND b.budgets=r.slot_caps AND jsonb_array_length(b.scenario_ids)=20
           AND b.scenario_ids->>0=left(arm.prefix,3)||'03-s1')
       OR EXISTS (SELECT FROM public.collection_standing_route_slots
           WHERE source_batch=arm.next_batch OR successor_batch=arm.next_batch)
       OR EXISTS (SELECT FROM public.collection_selected_slots WHERE batch_id=arm.next_batch)
       OR EXISTS (SELECT FROM public.collection_jobs WHERE batch_id=arm.next_batch)
       OR EXISTS (SELECT FROM arena_ops.priority_audit WHERE scope_sha256 IN (arm.next_scope,arm.next_hold))
    THEN RAISE EXCEPTION '756 next scope or activity differs'; END IF;
    UPDATE arena_ops.approved_scopes SET enabled=true WHERE scope_sha256=arm.next_scope AND NOT enabled;
  END LOOP;
  IF (SELECT count(*) FROM arena_ops.approved_scopes WHERE enabled
       AND purpose LIKE 'Precedence pair (precedence-pairs-2026-12-25) %')<>21
  THEN RAISE EXCEPTION '756 next opening missing'; END IF;
END $release$;
COMMIT;
