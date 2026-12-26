-- Poet 880. After 34 signed, independently reviewed results, enable only 126 original draws.
-- Private evidence verification SHA256 f14ae8da7bb57f0e356db6368fed3a04ed5c4c61020bfc95635d22d12815df06
-- No selection, funding change, claim, new draw or cross-study approval.
BEGIN;
SET LOCAL search_path=pg_catalog;
SET LOCAL lock_timeout='5s';
SET LOCAL statement_timeout='60s';
SELECT pg_advisory_xact_lock(hashtextextended('lab-arena-claim-control',0));
SELECT pg_advisory_xact_lock(hashtextextended('collection_refill:finney:71',0));
SELECT pg_advisory_xact_lock(hashtextextended('collection_claim:finney:71',0));

DO $opening$
DECLARE
  study constant text := 'Muse SP (glimmer-stakeholder-positioning-2026-12-26) ';
  previous constant text[] := ARRAY[
    '800ea6358cbf63d8d0269f66eb760867c75432ec69c97dab32852095099298d5',
    'fec00d9eab1f89acd801dfb4088e1a8571aec635d4fb686d7c3fff390a73087a',
    'bea44fc15df277767def59718ba2b518e58dae32f743b2153a6b13c0bb77d90d',
    '3196b2356fad602a65c422d97c0af4da0d81fc64f4908f70ee9c912e730a6e8f',
    '80985daf4cfe77fcb4b6ed3d8c96d14ee76658eaecc4c153b08c006713f8ff86',
    '6a92c54d8d20a5fa8cec608bdba9c0d971df6b6182a73956123c5091d1adbd7b',
    '8e573a7f871059c87ff98ba933adc215e89e9ec50deab2ad98a8c12f8965c252',
    'a5a97e08979effe46953eaf601b01b48a311f87105e47283f4a2fe508621bf66',
    'dc309fc772e65032105e08ab9568f47c741cdfebcdaa0be26a012dc884ad0d90'];
  next_scopes constant text[] := ARRAY[
    'e3fae84ac40e5b6e034f126bf490bc4e5cb1d8c3a8c38debed59474d37b6fd70',
    'fc486e0808c02a43aeb72cbe808618851a5b0cb372784f2f3eb2232d1b3ed93e',
    '927202be1c61986780e1e406dfd9dba27d10ec612e0dc36507710eb5e13e4ae2',
    '632349c3b431db2af7eeb92856a6a35479eeca3987cafe265588e1e4cecdedec',
    'a8986e64007a840f85ec1acb16c9c697473a16962e2731973b2bfcf6b3f38397',
    '3ca5bd954562b14b79292c9dc78eeff71af1da48a098de96abd6b49a97c0628d',
    'e455cd05d7ff8b3d9faf7bb5e8206aa76549fa3c5b22d54d75faa2994a49a13d'];
  source_commit constant text := '304a6bd07fac49464acc17e318ec6b319f9c41e0';
  signed_jobs bigint; signed_slots bigint; generations bigint;
  provider_sum bigint; target_sum bigint; signed_digest text;
  changed integer;
  slot_cap constant integer := 22500;
  model_id constant text := 'meta/muse-glimmer-1.5';
  batches text[];
  inventory text;
BEGIN
  PERFORM 1 FROM arena_ops.approved_scopes WHERE purpose LIKE study||'%'
    ORDER BY scope_sha256 FOR UPDATE;
  -- Commit the exact ordered prefix, batch, opening and remainder receipt
  -- identities from the private review. A changed sibling blocks this opening.
  WITH labels AS (
    SELECT 'SP'||lpad(i::text,3,'0') AS label FROM generate_series(0,127) AS seq(i)
  )
  SELECT array_agg(b.batch_id ORDER BY label COLLATE "C"),
         encode(sha256(convert_to(string_agg(label||'|'||b.batch_id||'|'||
           c.scope_sha256||'|'||h.scope_sha256, E'\n' ORDER BY label COLLATE "C"),'UTF8')), 'hex')
    INTO batches,inventory
    FROM labels
    JOIN arena_ops.approved_scopes c ON c.purpose=study||label||' canary'
    JOIN arena_ops.approved_scopes h ON h.purpose=study||label||' held'
    JOIN public.collection_batches b ON b.scenario_ids->>0=label||'-s1'
    JOIN public.collection_evaluation_rosters e USING(batch_id)
    WHERE c.slot_count=2 AND c.max_spend_microusd=45000
      AND h.slot_count=18 AND h.max_spend_microusd=405000
      AND b.mode='live' AND b.harness_commit='304a6bd07fac49464acc17e318ec6b319f9c41e0'
      AND b.experiment_terms_hash='sha256:1655fcba4ba721aa1559c073e1430853450b1771ebf2dea7c74c5a74c4768df1'
      AND b.prices=jsonb_build_object(model_id,0)
      AND b.budgets=jsonb_build_object(model_id,22500)
      AND b.scenario_ids=(SELECT jsonb_agg(label||'-s'||j::text ORDER BY j) FROM generate_series(1,20) j)
      AND b.models=to_jsonb(array_fill(model_id,ARRAY[20]))
      AND e.namespace='evaluation' AND e.purpose='evaluation_chat_v1'
      AND e.route_map=jsonb_build_object(model_id,'deepinfra/fp4')
      AND e.slot_caps=b.budgets AND e.canary_slots=ARRAY[0,1] AND e.max_unique_requests=64;

  IF cardinality(batches) IS DISTINCT FROM 128
     OR inventory IS DISTINCT FROM '99e025829d1df9d91539e467f0646648cc47b92fa7055bcf693b0ef0bcd1a003'
     OR (SELECT count(*) FROM arena_ops.approved_scopes WHERE purpose LIKE study||'%')<>256
     OR EXISTS (SELECT FROM public.collection_batches b WHERE b.batch_id<>ALL(batches)
         AND (b.scenario_ids->>0)=ANY(ARRAY(SELECT 'SP'||lpad(n::text,3,'0')||'-s1'
                                            FROM generate_series(0,127) n)))
     OR NOT EXISTS (SELECT FROM pg_constraint WHERE conrelid='public.collection_jobs'::regclass
                    AND conname='collection_synthetic_key_scope' AND contype='c' AND convalidated)
     OR EXISTS (SELECT FROM public.collection_standing_route_slots
          WHERE source_batch=ANY(batches) OR successor_batch=ANY(batches))
     OR (SELECT count(*) FROM arena_ops.approved_scopes WHERE scope_sha256=ANY(previous) AND enabled)<>9
     OR EXISTS (SELECT FROM arena_ops.approved_scopes WHERE purpose LIKE study||'%' AND enabled
                AND scope_sha256<>ALL(previous||next_scopes))
     OR (SELECT count(*) FROM arena_ops.approved_scopes WHERE scope_sha256=ANY(next_scopes) AND enabled)
          NOT IN (0,7)
     OR (SELECT count(*) FROM arena_ops.priority_audit JOIN arena_ops.approved_scopes USING(scope_sha256)
          WHERE purpose LIKE study||'%')<>9
     OR (SELECT count(DISTINCT p.scope_sha256) FROM arena_ops.priority_audit p
          JOIN arena_ops.approved_scopes a USING(scope_sha256) WHERE p.scope_sha256=ANY(previous)
           AND p.applied AND p.slot_count=a.slot_count AND p.changed_count=a.slot_count
           AND p.action_counts=jsonb_build_object('add',a.slot_count))<>9
     OR (SELECT count(*) FROM public.collection_selected_slots WHERE batch_id=ANY(batches))<>34
     OR (SELECT count(*) FROM public.collection_jobs WHERE batch_id=ANY(batches))<>34
     OR (SELECT count(*) FROM public.collection_calls JOIN public.collection_jobs USING(job_id)
          WHERE batch_id=ANY(batches))<>34
     OR (SELECT count(*) FROM public.collection_vault_dispatches JOIN public.collection_jobs USING(job_id)
          WHERE batch_id=ANY(batches))<>34
     OR (SELECT count(*) FROM public.collection_call_receipts JOIN public.collection_jobs USING(job_id)
          WHERE batch_id=ANY(batches))<>34
     OR EXISTS (SELECT FROM unnest(batches[1:8]) AS t(bid)
                 WHERE public.collection_evaluation_canary_complete_v1(bid) IS NOT TRUE)
  THEN RAISE EXCEPTION 'SP prior windows or inventory differ'; END IF;

    SELECT count(DISTINCT j.job_id),count(DISTINCT (j.batch_id,j.slot)),count(DISTINCT bill.provider_id),
           sum(bill.cost_microusd),sum(j.price_microusd),
           encode(sha256(convert_to(string_agg(encode(sha256(convert_to(d.receipt::text,'UTF8')),'hex'),
                    ',' ORDER BY j.batch_id COLLATE "C",j.slot),'UTF8')),'hex')
      INTO signed_jobs,signed_slots,generations,provider_sum,target_sum,signed_digest
      FROM public.collection_jobs j JOIN public.collection_batches b USING(batch_id)
      JOIN public.collection_calls c USING(job_id)
      JOIN public.collection_vault_dispatches d USING(job_id,request_id)
      JOIN public.collection_call_receipts bill USING(job_id,request_id)
     JOIN public.collection_selected_slots s ON s.batch_id=j.batch_id AND s.slot=j.slot
     WHERE j.batch_id=ANY(batches[1:8]) AND (j.slot BETWEEN 0 AND 1 OR j.batch_id=batches[1] AND j.slot BETWEEN 2 AND 19)
       AND s.work_rank=0 AND s.draw_cap=slot_cap AND j.attempt=1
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
  IF signed_jobs<>34 OR signed_slots<>34 OR generations<>34
     OR signed_digest IS DISTINCT FROM '782f375e722c09195f37506767cc50d873a9ac4a78dc9f1446393d624402e14a'
     OR provider_sum IS DISTINCT FROM 51757::bigint OR target_sum IS DISTINCT FROM 67301::bigint
  THEN RAISE EXCEPTION 'SP signed evidence, provider bill or target changed'; END IF;

  UPDATE arena_ops.approved_scopes SET enabled=true
   WHERE scope_sha256=ANY(next_scopes) AND NOT enabled AND purpose LIKE study||'%';
  GET DIAGNOSTICS changed=ROW_COUNT;
  IF changed NOT IN (0,7) OR (SELECT count(*) FROM arena_ops.approved_scopes
        WHERE purpose LIKE study||'%' AND enabled)<>16
     OR (SELECT sum(slot_count) FROM arena_ops.approved_scopes WHERE enabled AND scope_sha256=ANY(next_scopes))
          IS DISTINCT FROM 126::bigint
     OR (SELECT sum(max_spend_microusd) FROM arena_ops.approved_scopes
           WHERE enabled AND scope_sha256=ANY(next_scopes)) IS DISTINCT FROM 2835000::numeric
  THEN RAISE EXCEPTION 'SP release count or cap differs'; END IF;
END $opening$;
COMMIT;
