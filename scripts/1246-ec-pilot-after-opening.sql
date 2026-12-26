-- Poet 919, release only the next 36 original positions following 2 verified originals.
-- Signed native export 0f40d767077b23e051ee52db1d99b40b19529f72bccd12d550bca55b92cbb464
-- No selection, retries, unapproved scopes or payments.
-- Review a547959244a9120de105bab77ebb59403e5872faf3ffb8ad9be3647faff3ab58
-- Intake de3210be0ec6cb510d06b482391845d090e6e10ee45df579b1f11aa03fa8213d
BEGIN;
SET LOCAL search_path=pg_catalog;
SET LOCAL lock_timeout='5s';
SET LOCAL statement_timeout='60s';
SELECT pg_advisory_xact_lock(hashtextextended('lab-arena-claim-control',0));
SELECT pg_advisory_xact_lock(hashtextextended('collection_refill:finney:71',0));
SELECT pg_advisory_xact_lock(hashtextextended('collection_claim:finney:71',0));

DO $release$
DECLARE
  label constant text := 'Muse EC (glimmer-economic-complexity-2026-12-26) ';
  source_commit constant text := '4c38e7e7fe06213bbd85167d0282113aebb3a1b9';
  opening constant text := '9cb37e94404b5d62521721e8b4aee8f8b29f67c50a820ade142cc2a115934916';
  model_id constant text := 'meta/muse-glimmer-1.5';
  caps constant jsonb := jsonb_build_object(model_id,22500);
  prior_scopes constant text[] := ARRAY[
    '9cb37e94404b5d62521721e8b4aee8f8b29f67c50a820ade142cc2a115934916'];
  next_scopes constant text[] := ARRAY[
    'c393804b5598e685b8ad44e15f0821edd3d5ba1ed3df7d52c7d516a3fc33b5be',
    'e59fae1050bf11907177b8823d182bbfa9c726587bded7353f40b673cd35a737',
    '148fcc6deaafbc75427893f77a6892b8ce7dfad6e13c4a67e6389c906f0dfb4c',
    '22f44500119eb1dc7b04e64839d7627dd52ec652da3bb3ed8c7e350071d5ad3e',
    '881c4aa0ba680433230b963a78d47808bcf56854b951dee25b498f96d083a4e5',
    '37d43cdaa070b7a3e7e1063b9b94c2ee58ab330e769946cd6439e255127ae9d9',
    '4fa6def80099e22ddfcca6cbe0c840d1cb7a05aaa82e94c8db6ce9ed64877fb2',
    'e49e918ae6551eada0f4d4ade0a8be9888edcfaca241d608b4181fec9bbbf9e5',
    '1d4027deb3668f722690efe4d3a958bb12b0eac310fcc97d891b99d9d28d1007',
    '141f18ac84ac0a976188a48e543c546a182ffdedb3967ef3aecb46bf40b476cd'];
  ids text[];
  observed text[];
  signed_jobs bigint; signed_slots bigint; generations bigint;
  provider_sum bigint; target_sum bigint; signed_digest text;
  slot_cap constant integer := 22500;
  verified_receipts constant text := 'd60d5534ee3d7197b163cc6f761d2b875f59bd2da0197ab21abceee49e2c023f';
  verified_provider constant bigint := 6435;
  verified_target constant bigint := 8367;
  scope_pin text;
  batches_pin text;
BEGIN
  PERFORM 1 FROM arena_ops.approved_scopes WHERE purpose LIKE label||'%'
      ORDER BY scope_sha256 FOR UPDATE;
  SELECT encode(sha256(convert_to(string_agg(
      split_part(purpose,' ',4)||':'||split_part(purpose,' ',5)||':'||scope_sha256||':'||
      slot_count::text||':'||max_spend_microusd::text,'|' ORDER BY purpose COLLATE "C"),'UTF8')),'hex')
    INTO scope_pin FROM arena_ops.approved_scopes WHERE purpose LIKE label||'%';
  IF scope_pin IS DISTINCT FROM '6076751ccfc17b1aa93dcfda577073b73394408bf6dfec59fa306ef346563309'
     OR NOT EXISTS (SELECT FROM arena_ops.approved_scopes WHERE scope_sha256=opening
                    AND enabled AND purpose=label||'EC000 canary' AND slot_count=2 AND max_spend_microusd=45000)
     OR EXISTS (SELECT FROM arena_ops.approved_scopes WHERE purpose LIKE label||'%'
                AND (enabled AND scope_sha256<>ALL(prior_scopes||next_scopes) OR purpose !~ ' EC[0-9]{3} (canary|held)$'))
  THEN RAISE EXCEPTION 'EC approval inventory differs'; END IF;

  IF (SELECT count(*) FROM arena_ops.approved_scopes WHERE scope_sha256=ANY(prior_scopes) AND enabled)<>cardinality(prior_scopes)
     OR (SELECT count(*) FROM arena_ops.approved_scopes WHERE scope_sha256=ANY(next_scopes) AND enabled) NOT IN (0,cardinality(next_scopes))
     OR (SELECT sum(slot_count) FROM arena_ops.approved_scopes WHERE scope_sha256=ANY(next_scopes))<>36
     OR (SELECT count(*) FROM arena_ops.approved_scopes WHERE purpose LIKE label||'%' AND scope_sha256=ANY(next_scopes))<>cardinality(next_scopes)
  THEN RAISE EXCEPTION 'EC phase differs'; END IF;

  WITH registered AS (
    SELECT b.*,left(b.scenario_ids->>0,5) AS prefix
    FROM public.collection_batches b JOIN public.collection_evaluation_rosters r USING(batch_id)
    WHERE b.scenario_ids->>0 ~ '^EC[0-9]{3}-s1$'
      AND b.mode='live' AND b.harness_commit=source_commit
      AND b.experiment_terms_hash='sha256:1655fcba4ba721aa1559c073e1430853450b1771ebf2dea7c74c5a74c4768df1'
      AND r.namespace='evaluation' AND r.purpose='evaluation_chat_v1'
      AND r.route_map=jsonb_build_object(model_id,'deepinfra/fp4') AND r.slot_caps=caps
      AND r.canary_slots=ARRAY[0,1] AND r.max_unique_requests=64
      AND b.budgets=caps AND b.prices=jsonb_build_object(model_id,0)
      AND b.models=to_jsonb(array_fill(model_id,ARRAY[20]))
  )
  SELECT array_agg(batch_id),encode(sha256(convert_to(
        string_agg(prefix||':'||batch_id,'|' ORDER BY prefix COLLATE "C"),'UTF8')),'hex')
    INTO ids,batches_pin FROM registered
   WHERE scenario_ids=(SELECT jsonb_agg(prefix||'-s'||i::text ORDER BY i) FROM generate_series(1,20) AS s(i));
  IF batches_pin IS DISTINCT FROM '569caca176c0b5ab428ce788932fd18281d39eb54c92226f79eb9a6ce693132a'
     OR (SELECT count(*) FROM public.collection_batches WHERE scenario_ids->>0 ~ '^EC[0-9]{3}-s1$')<>130
     OR NOT EXISTS (SELECT FROM pg_constraint WHERE conrelid='public.collection_jobs'::regclass
                    AND conname='collection_synthetic_key_scope' AND contype='c' AND convalidated)
     OR NOT EXISTS (SELECT FROM public.collection_selected_slots)
     OR EXISTS (SELECT FROM public.collection_standing_route_slots
                WHERE source_batch=ANY(ids) OR successor_batch=ANY(ids))
  THEN RAISE EXCEPTION 'EC roster or transfer differs'; END IF;

  SELECT array_agg(batch_id) INTO observed FROM public.collection_batches
   WHERE batch_id=ANY(ids) AND left(scenario_ids->>0,5)=ANY(ARRAY['EC000']);
  IF cardinality(observed)<>1
     OR (SELECT count(*) FROM arena_ops.priority_audit a JOIN arena_ops.approved_scopes s USING(scope_sha256)
         WHERE s.purpose LIKE label||'%')<>cardinality(prior_scopes)
     OR (SELECT count(DISTINCT scope_sha256) FROM arena_ops.priority_audit a
         JOIN arena_ops.approved_scopes s USING(scope_sha256)
         WHERE scope_sha256=ANY(prior_scopes) AND a.applied AND a.slot_count=s.slot_count
           AND a.changed_count=s.slot_count AND a.action_counts=jsonb_build_object('add',s.slot_count))<>cardinality(prior_scopes)
     OR (SELECT count(*) FROM public.collection_selected_slots WHERE batch_id=ANY(ids))<>2
     OR (SELECT count(*) FROM public.collection_selected_slots j JOIN public.collection_batches b USING(batch_id)
         WHERE j.batch_id=ANY(observed) AND j.work_rank=0 AND j.draw_cap=slot_cap
          AND j.slot BETWEEN 0 AND 1)<>2
     OR EXISTS (SELECT FROM unnest(observed) t(bid) WHERE public.collection_evaluation_canary_complete_v1(bid) IS NOT TRUE)
     OR (SELECT count(*) FROM public.collection_jobs WHERE batch_id=ANY(ids))<>2
     OR (SELECT count(*) FROM public.collection_calls JOIN public.collection_jobs USING(job_id) WHERE batch_id=ANY(ids))<>2
     OR (SELECT count(*) FROM public.collection_vault_dispatches JOIN public.collection_jobs USING(job_id) WHERE batch_id=ANY(ids))<>2
     OR (SELECT count(*) FROM public.collection_call_receipts JOIN public.collection_jobs USING(job_id) WHERE batch_id=ANY(ids))<>2
  THEN RAISE EXCEPTION 'EC requires only the approved original activity'; END IF;

    SELECT count(DISTINCT j.job_id),count(DISTINCT (j.batch_id,j.slot)),count(DISTINCT bill.provider_id),
           sum(bill.cost_microusd),sum(j.price_microusd),
           encode(sha256(convert_to(string_agg(encode(sha256(convert_to(d.receipt::text,'UTF8')),'hex'),
                    ',' ORDER BY j.batch_id COLLATE "C",j.slot),'UTF8')),'hex')
      INTO signed_jobs,signed_slots,generations,provider_sum,target_sum,signed_digest
      FROM public.collection_jobs j JOIN public.collection_batches b USING(batch_id)
      JOIN public.collection_calls c USING(job_id)
      JOIN public.collection_vault_dispatches d USING(job_id,request_id)
      JOIN public.collection_call_receipts bill USING(job_id,request_id)
     WHERE j.batch_id=ANY(observed) AND j.slot BETWEEN 0 AND 1 AND j.attempt=1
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
     OR signed_digest IS DISTINCT FROM verified_receipts
     OR provider_sum IS DISTINCT FROM verified_provider OR target_sum IS DISTINCT FROM verified_target
  THEN RAISE EXCEPTION 'EC signed evidence, bill or target differs'; END IF;
  UPDATE arena_ops.approved_scopes SET enabled=true WHERE scope_sha256=ANY(next_scopes) AND NOT enabled;
  IF (SELECT count(*) FROM arena_ops.approved_scopes WHERE purpose LIKE label||'%' AND enabled)<>cardinality(prior_scopes||next_scopes)
  THEN RAISE EXCEPTION 'EC new approval inventory differs'; END IF;
END $release$;
COMMIT;
