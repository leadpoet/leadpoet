-- 756. Only the original held grants of block 04. No automated selection.
-- Independent review baf8e03058da3d0734230836801a64733eedd56ace7d7cd973cbb989cf6b2429
-- Native intake 55244f592be40a61a26e9bdcae6d94383e2680fef5189e0f604935b997085fa4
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
          WHERE purpose LIKE 'Precedence pair (precedence-pairs-2026-12-25) %' AND enabled AND split_part(purpose,' ',4) NOT IN ('VPM00','VPG00','VPN00','VPM01','VPG01','VPN01','VPM02','VPG02','VPN02','VPM03','VPG03','VPN03','VPM04','VPG04','VPN04'))
     OR (SELECT count(*) FROM arena_ops.approved_scopes
          WHERE purpose LIKE 'Precedence pair (precedence-pairs-2026-12-25) %' AND enabled) NOT IN (27,30)
     OR (SELECT count(*) FROM arena_ops.approved_scopes
          WHERE purpose LIKE 'Precedence pair (precedence-pairs-2026-12-25) %' AND enabled AND split_part(purpose,' ',4) IN ('VPM00','VPG00','VPN00','VPM01','VPG01','VPN01','VPM02','VPG02','VPN02','VPM03','VPG03','VPN03'))<>24
  THEN RAISE EXCEPTION '756 wrong window inventory'; END IF;
  FOR arm IN SELECT * FROM (VALUES
    ('VPM04', 'pool-f2bbbcafbadffe15c2979e5ebc665f988ec802e7856feb190994c3bd3c2f1a7a',
     '4fa6260b2e92ee11a84bc9e1fc023b1796458b0aa62a30e8d153c21205fc89dd',
     '3da945da2fd0d0f8a1ebf8d34dc7e7dc2b84f4bc19b3c017b65ff46d381f23b0',
     'thinkingmachines/inkling-2-mini', 'primeintellect/flex', 3000,
     '033ac816b2a653afe13cbefca82faa872baff33ab0c72e57a60c47506489e771', 372, 484),
    ('VPG04', 'pool-bbc01c056e494e6c8e86b8617a135e031f5709d65f6b6724a334939163a420cd',
     '0a9c5bead6b22a65ab3e5cff121ba15db5d2f0f567f257ee41f87bc6ce7669bd',
     'e398491344115aae597d883ba3daee0021750f0279b0fe7b454dfc5861b64562',
     'meta/muse-glimmer-1.5', 'deepinfra/fp4', 22500,
     '4392db3f5bd0a92eaf5ac798111168a3a14ae2f8f091dabd0e5c5e0969f788c8', 1174, 1527),
    ('VPN04', 'pool-ed56dd9cd8b33093c9e3e0c2b020b3909c4b4ba8e39e3986548017201475572c',
     'f8c4fd329b5b6113c55f19af0f06bc13fd4286441bb37f6f107996dd37d2bcff',
     '33e55b020fb04c6d7e08e0e1c3873ea92c782d5ba5b08d102c055efe3a7e25b3',
     'mistralai/mistral-5-nano', 'mistral/zdr', 3100,
     '20ca65fdc17ef2cce603e1796aefca5033be51b78fb6bfc1045cf8b93d7423c9', 139, 181)
  ) AS expected(prefix,batch,opening,remaining,model,route,cap,signed_hash,cost,price)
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
       OR NOT EXISTS (SELECT FROM arena_ops.approved_scopes WHERE scope_sha256=target
            AND purpose=format('Precedence pair (precedence-pairs-2026-12-25) %s held',arm.prefix)
            AND slot_count=18 AND max_spend_microusd=18*slot_cap)
       OR NOT EXISTS (SELECT FROM public.collection_evaluation_rosters
            WHERE batch_id=bid AND canary_slots=ARRAY[0,1]
            AND slot_caps=jsonb_build_object(model_id,slot_cap)
            AND route_map=jsonb_build_object(model_id,arm.route))
       OR EXISTS (SELECT FROM public.collection_standing_route_slots
            WHERE source_batch=bid OR successor_batch=bid)
    THEN RAISE EXCEPTION '756 roster or scope differs'; END IF;
    IF (SELECT count(*) FROM arena_ops.priority_audit WHERE scope_sha256 IN (prior,target))<>1
       OR NOT EXISTS (SELECT FROM arena_ops.priority_audit WHERE scope_sha256=prior AND applied
            AND slot_count=2 AND changed_count=2 AND action_counts='{"add":2}'::jsonb)
       OR (SELECT count(*) FROM public.collection_selected_slots WHERE batch_id=bid)<>2
       OR (SELECT count(*) FROM public.collection_selected_slots WHERE batch_id=bid
             AND slot IN (0,1) AND work_rank=0 AND draw_cap=slot_cap)<>2
       OR public.collection_evaluation_canary_complete_v1(bid) IS NOT TRUE
       OR (SELECT count(*) FROM public.collection_jobs WHERE batch_id=bid)<>2
       OR (SELECT count(*) FROM public.collection_calls JOIN public.collection_jobs USING(job_id)
            WHERE batch_id=bid)<>2
       OR (SELECT count(*) FROM public.collection_vault_dispatches JOIN public.collection_jobs USING(job_id)
            WHERE batch_id=bid)<>2
       OR (SELECT count(*) FROM public.collection_call_receipts JOIN public.collection_jobs USING(job_id)
            WHERE batch_id=bid)<>2
    THEN RAISE EXCEPTION '756 requires only the original opening'; END IF;

    SELECT count(DISTINCT j.job_id),count(DISTINCT (j.batch_id,j.slot)),count(DISTINCT bill.provider_id),
           sum(bill.cost_microusd),sum(j.price_microusd),
           encode(sha256(convert_to(string_agg(encode(sha256(convert_to(d.receipt::text,'UTF8')),'hex'),
                    ',' ORDER BY j.batch_id COLLATE "C",j.slot),'UTF8')),'hex')
      INTO signed_jobs,signed_slots,generations,provider_sum,target_sum,signed_digest
      FROM public.collection_jobs j JOIN public.collection_batches b USING(batch_id)
      JOIN public.collection_calls c USING(job_id)
      JOIN public.collection_vault_dispatches d USING(job_id,request_id)
      JOIN public.collection_call_receipts bill USING(job_id,request_id)
     WHERE j.batch_id=ANY(opened) AND j.slot BETWEEN 0 AND 1 AND j.attempt=1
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
    IF signed_jobs<>2 OR signed_slots<>2 OR generations<>2
       OR signed_digest IS DISTINCT FROM arm.signed_hash
       OR provider_sum IS DISTINCT FROM arm.cost::bigint
       OR target_sum IS DISTINCT FROM arm.price::bigint
    THEN RAISE EXCEPTION 'Precedence #756 signed evidence, bill or target differs'; END IF;

    UPDATE arena_ops.approved_scopes SET enabled=true WHERE scope_sha256=target AND NOT enabled;
    IF (SELECT count(*) FROM arena_ops.approved_scopes WHERE scope_sha256 IN (prior,target) AND enabled)<>2
    THEN RAISE EXCEPTION '756 missing release'; END IF;
  END LOOP;
END $release$;
COMMIT;
