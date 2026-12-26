-- Poet 907. After 28 signed, independently reviewed results, enable only 72 original draws.
-- Private evidence verification SHA256 65cd7a9e39110ac5aeefc381691ab1007c3d8da7e617de7a79fcbd86c691a6fe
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
  study constant text := 'Muse CL (glimmer-contract-read-2026-12-26) ';
  previous constant text[] := ARRAY[
    '16ff8750e560a5fe609ffe55aaf5401ad26dbff35e376cd5ebb64533a25912d4',
    '4ba8a162ff933d694d1d63e93fde1fb086409111089f33219b336b6a4dcdbb5d',
    'f30a073bf4c001c14f728da64121989b7983fe7edfc695984fe086a561a6a83d',
    '0c0cbedab15fcd85df605f134fdaaa690dbb535f374ded54c2f8002d2d8c6a44',
    '796a386003edabd732d2dce1b1394c1008fe0e24e58be9cf18d922a76eeeea57',
    'a7bf71aa0b507fd55ff3597e11e6c1587bfae92ed94640d9bd06536d903d414e'];
  next_scopes constant text[] := ARRAY[
    '45c38586e6d2650cbefb7bd1bba331c7cf98ae0e64eb5f0f070b8f0393b33aab',
    'f259820270126faef5ddb726dfe093897af9d0fcf023cbe0923e09518be20f91',
    '3954f0ac0f998cc55905552fb50fcf3caf4b3e8184daba9cad68850a7d5a2e75',
    '3ba1beb86cafcd6cf88d24dfe147377ad45927efe87b9b6712a41466514c4918'];
  source_commit constant text := '550c40c6083b0065059005cc69735e53f9ecd516';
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
    SELECT 'CL'||lpad(i::text,3,'0') AS label FROM generate_series(0,29) AS seq(i)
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
      AND b.mode='live' AND b.harness_commit='550c40c6083b0065059005cc69735e53f9ecd516'
      AND b.experiment_terms_hash='sha256:1655fcba4ba721aa1559c073e1430853450b1771ebf2dea7c74c5a74c4768df1'
      AND b.prices=jsonb_build_object(model_id,0)
      AND b.budgets=jsonb_build_object(model_id,22500)
      AND b.scenario_ids=(SELECT jsonb_agg(label||'-s'||j::text ORDER BY j) FROM generate_series(1,20) j)
      AND b.models=to_jsonb(array_fill(model_id,ARRAY[20]))
      AND e.namespace='evaluation' AND e.purpose='evaluation_chat_v1'
      AND e.route_map=jsonb_build_object(model_id,'deepinfra/fp4')
      AND e.slot_caps=b.budgets AND e.canary_slots=ARRAY[0,1] AND e.max_unique_requests=64;

  IF cardinality(batches) IS DISTINCT FROM 30
     OR inventory IS DISTINCT FROM '08e2289aaeaea7dd1932ef19f75f7928185949f6faa0b9067a6b7d909e40377d'
     OR (SELECT count(*) FROM arena_ops.approved_scopes WHERE purpose LIKE study||'%')<>60
     OR EXISTS (SELECT FROM public.collection_batches b WHERE b.batch_id<>ALL(batches)
         AND (b.scenario_ids->>0)=ANY(ARRAY(SELECT 'CL'||lpad(n::text,3,'0')||'-s1'
                                            FROM generate_series(0,29) n)))
     OR NOT EXISTS (SELECT FROM pg_constraint WHERE conrelid='public.collection_jobs'::regclass
                    AND conname='collection_synthetic_key_scope' AND contype='c' AND convalidated)
     OR EXISTS (SELECT FROM public.collection_standing_route_slots
          WHERE source_batch=ANY(batches) OR successor_batch=ANY(batches))
     OR (SELECT count(*) FROM arena_ops.approved_scopes WHERE scope_sha256=ANY(previous) AND enabled)<>6
     OR EXISTS (SELECT FROM arena_ops.approved_scopes WHERE purpose LIKE study||'%' AND enabled
                AND scope_sha256<>ALL(previous||next_scopes))
     OR (SELECT count(*) FROM arena_ops.approved_scopes WHERE scope_sha256=ANY(next_scopes) AND enabled)
          NOT IN (0,4)
     OR (SELECT count(*) FROM arena_ops.priority_audit JOIN arena_ops.approved_scopes USING(scope_sha256)
          WHERE purpose LIKE study||'%')<>6
     OR (SELECT count(DISTINCT p.scope_sha256) FROM arena_ops.priority_audit p
          JOIN arena_ops.approved_scopes a USING(scope_sha256) WHERE p.scope_sha256=ANY(previous)
           AND p.applied AND p.slot_count=a.slot_count AND p.changed_count=a.slot_count
           AND p.action_counts=jsonb_build_object('add',a.slot_count))<>6
     OR (SELECT count(*) FROM public.collection_selected_slots WHERE batch_id=ANY(batches))<>28
     OR (SELECT count(*) FROM public.collection_jobs WHERE batch_id=ANY(batches))<>28
     OR (SELECT count(*) FROM public.collection_calls JOIN public.collection_jobs USING(job_id)
          WHERE batch_id=ANY(batches))<>28
     OR (SELECT count(*) FROM public.collection_vault_dispatches JOIN public.collection_jobs USING(job_id)
          WHERE batch_id=ANY(batches))<>28
     OR (SELECT count(*) FROM public.collection_call_receipts JOIN public.collection_jobs USING(job_id)
          WHERE batch_id=ANY(batches))<>28
     OR EXISTS (SELECT FROM unnest(batches[1:5]) AS t(bid)
                 WHERE public.collection_evaluation_canary_complete_v1(bid) IS NOT TRUE)
  THEN RAISE EXCEPTION 'CL prior windows or inventory differ'; END IF;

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
     WHERE j.batch_id=ANY(batches[1:5]) AND (j.slot BETWEEN 0 AND 1 OR j.batch_id=batches[1] AND j.slot BETWEEN 2 AND 19)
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
  IF signed_jobs<>28 OR signed_slots<>28 OR generations<>28
     OR signed_digest IS DISTINCT FROM '2c174e0e7ecfb11ed2509bf624df2b6a29d0d2afab1c9169fb163607565fb89c'
     OR provider_sum IS DISTINCT FROM 45938::bigint OR target_sum IS DISTINCT FROM 59733::bigint
  THEN RAISE EXCEPTION 'CL signed evidence, provider bill or target changed'; END IF;

  UPDATE arena_ops.approved_scopes SET enabled=true
   WHERE scope_sha256=ANY(next_scopes) AND NOT enabled AND purpose LIKE study||'%';
  GET DIAGNOSTICS changed=ROW_COUNT;
  IF changed NOT IN (0,4) OR (SELECT count(*) FROM arena_ops.approved_scopes
        WHERE purpose LIKE study||'%' AND enabled)<>10
     OR (SELECT sum(slot_count) FROM arena_ops.approved_scopes WHERE enabled AND scope_sha256=ANY(next_scopes))
          IS DISTINCT FROM 72::bigint
     OR (SELECT sum(max_spend_microusd) FROM arena_ops.approved_scopes
           WHERE enabled AND scope_sha256=ANY(next_scopes)) IS DISTINCT FROM 1620000::numeric
  THEN RAISE EXCEPTION 'CL release count or cap differs'; END IF;
END $opening$;
COMMIT;
