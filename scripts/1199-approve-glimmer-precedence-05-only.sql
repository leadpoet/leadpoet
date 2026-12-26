-- 756. Apply instead of 1194. The three original independent checks still apply.
-- Only the two VPG05 views may open. No new Mini or Nano work.
-- Independent review 64b684d1483c327a97f3c2b03e33c6426b83c3e17b65d255ccd10fb6eebed79a
-- Native intake dceae86be042850ca2d6770e91eec49ff179fa6fe65519d122d1eb895712a2a3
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
          WHERE purpose LIKE 'Precedence pair (precedence-pairs-2026-12-25) %' AND enabled AND split_part(purpose,' ',4) NOT IN ('VPM00','VPG00','VPN00','VPM01','VPG01','VPN01','VPM02','VPG02','VPN02','VPM03','VPG03','VPN03','VPM04','VPG04','VPN04','VPG05'))
     OR (SELECT count(*) FROM arena_ops.approved_scopes
          WHERE purpose LIKE 'Precedence pair (precedence-pairs-2026-12-25) %' AND enabled) NOT IN (30,31)
     OR (SELECT count(*) FROM arena_ops.approved_scopes
          WHERE purpose LIKE 'Precedence pair (precedence-pairs-2026-12-25) %' AND enabled AND split_part(purpose,' ',4) IN ('VPM00','VPG00','VPN00','VPM01','VPG01','VPN01','VPM02','VPG02','VPN02','VPM03','VPG03','VPN03'))<>24
  THEN RAISE EXCEPTION '756 wrong window inventory'; END IF;
  FOR arm IN SELECT * FROM (VALUES
    ('VPM04', 'pool-f2bbbcafbadffe15c2979e5ebc665f988ec802e7856feb190994c3bd3c2f1a7a',
     '4fa6260b2e92ee11a84bc9e1fc023b1796458b0aa62a30e8d153c21205fc89dd',
     '3da945da2fd0d0f8a1ebf8d34dc7e7dc2b84f4bc19b3c017b65ff46d381f23b0',
     'pool-c130c8c99ed74ca56e439b2441c7444ef527097e897824875916edf79757a355',
     '3eeb83aa355a44199f2321701b92e4f62da8948334e332f272762d0b1048275e',
     '4bb0d2c938196173da9fecbc9459e093493411d56edec5ad9f82a1aa5c460495',
     'thinkingmachines/inkling-2-mini', 'primeintellect/flex', 3000,
     'f929b11e984cce72e334b9d841a80dac45062a88204ef0edb3dc5309287f1205', 4078, 5309),
    ('VPG04', 'pool-bbc01c056e494e6c8e86b8617a135e031f5709d65f6b6724a334939163a420cd',
     '0a9c5bead6b22a65ab3e5cff121ba15db5d2f0f567f257ee41f87bc6ce7669bd',
     'e398491344115aae597d883ba3daee0021750f0279b0fe7b454dfc5861b64562',
     'pool-7d251cd7d58e8ef08aee84b444f6fb209bfdb39c75fa87297d62d45b276eae8b',
     'dd82462459a3af309107b6a58eca136a21532be6a28eee0663e81858fec0dc59',
     'b8b4b53b16ba2c145e6f049f79c5f3906399f276818dce9246bbde562ad8986f',
     'meta/muse-glimmer-1.5', 'deepinfra/fp4', 22500,
     '728ccad1078ace7e5f87a2a5de50681c34894b98e50745e40a0f79f11c156c89', 12085, 15718),
    ('VPN04', 'pool-ed56dd9cd8b33093c9e3e0c2b020b3909c4b4ba8e39e3986548017201475572c',
     'f8c4fd329b5b6113c55f19af0f06bc13fd4286441bb37f6f107996dd37d2bcff',
     '33e55b020fb04c6d7e08e0e1c3873ea92c782d5ba5b08d102c055efe3a7e25b3',
     'pool-33095a1be70c407b210fcad845e6d8b501ac3b3cde2de12a8b71f62690ee7e1e',
     '7575a76a2cb7b8318d4600f726587e986e68780e27a34c76d4745e20e4f205b3',
     '328cd58b431f98e5d797772819cc34ff29441542402e0d7b738ffb4b7293935a',
     'mistralai/mistral-5-nano', 'mistral/zdr', 3100,
     '2fe6928f9885da02f152122d3c125dcfe61c343aa17dec5db9d713bc00b1fb3e', 1694, 2212)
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
           AND purpose=format('Precedence pair (precedence-pairs-2026-12-25) %s05 canary',left(arm.prefix,3))
           AND slot_count=2 AND max_spend_microusd=2*slot_cap)
       OR NOT EXISTS (SELECT FROM arena_ops.approved_scopes WHERE scope_sha256=arm.next_hold AND NOT enabled
           AND purpose=format('Precedence pair (precedence-pairs-2026-12-25) %s05 held',left(arm.prefix,3))
           AND slot_count=18 AND max_spend_microusd=18*slot_cap)
       OR NOT EXISTS (SELECT FROM public.collection_evaluation_rosters r
           JOIN public.collection_batches b USING(batch_id) WHERE r.batch_id=arm.next_batch
           AND r.canary_slots=ARRAY[0,1] AND r.slot_caps=jsonb_build_object(model_id,slot_cap)
           AND r.route_map=jsonb_build_object(model_id,arm.route) AND b.harness_commit=source_commit
           AND b.mode='live' AND b.budgets=r.slot_caps AND jsonb_array_length(b.scenario_ids)=20
           AND b.scenario_ids->>0=left(arm.prefix,3)||'05-s1')
       OR EXISTS (SELECT FROM public.collection_standing_route_slots
           WHERE source_batch=arm.next_batch OR successor_batch=arm.next_batch)
       OR EXISTS (SELECT FROM public.collection_selected_slots WHERE batch_id=arm.next_batch)
       OR EXISTS (SELECT FROM public.collection_jobs WHERE batch_id=arm.next_batch)
       OR EXISTS (SELECT FROM arena_ops.priority_audit WHERE scope_sha256 IN (arm.next_scope,arm.next_hold))
    THEN RAISE EXCEPTION '756 next scope or activity differs'; END IF;
    IF arm.prefix='VPG04' AND model_id='meta/muse-glimmer-1.5' THEN
      UPDATE arena_ops.approved_scopes SET enabled=true WHERE scope_sha256=arm.next_scope AND NOT enabled;
    END IF;
  END LOOP;
  IF (SELECT count(*) FROM arena_ops.approved_scopes WHERE enabled
       AND purpose LIKE 'Precedence pair (precedence-pairs-2026-12-25) %')<>31
  THEN RAISE EXCEPTION '756 next opening missing'; END IF;
END $release$;
COMMIT;
