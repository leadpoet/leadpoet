-- 135. Exact original first-step audit, after two independently checked returns.
-- Private review SHA256 7e4d9364d1ca61544d460f001ca09a017f2cdbd07cdfde5fca95a902164e5d6f
-- Lossless intake SHA256 ad58149eda1230096aeebba9aeaa2882029e6bdc5beb305df9fcbcb6e2ee5adc
-- No selection, lookup, scored study, second step, new cap or training.
BEGIN;
SET LOCAL search_path=pg_catalog;
SET LOCAL lock_timeout='5s';
SET LOCAL statement_timeout='60s';
SELECT pg_advisory_xact_lock(hashtextextended('lab-arena-claim-control',0));
SELECT pg_advisory_xact_lock(hashtextextended('collection_claim:finney:71',0));

DO $release$
DECLARE
  bid constant text := 'pool-5d62f997ff2e69135444662352e1efd68812a80ee955c9709415bd2bca3c4ae0';
  opened constant text[] := ARRAY[bid];
  prior constant text := '0aeb9e0cd4de110f7090929654dab26bb3d481cbf1df4e6127b351cb43dc7c6e';
  target constant text := 'a588adc34ce6f5654f1683b09547e843cc5afd8dfb46843c92bd748532e2bdd6';
  model_id constant text := 'thinkingmachines/inkling-2-mini';
  source_commit constant text := 'b6b76836ad8fc3e73d6c3f1c17fa278b80c79c18';
  slot_cap constant integer := 5200;
  signed_set_sha256 constant text := 'd7c9cd4ead7797fd0596b01dfbb75bbb7d909de8d036c4982d24a5b383e9a349';
  provider_total constant integer := 827;
  target_total constant integer := 1076;
  signed_jobs bigint; signed_slots bigint; generations bigint;
  provider_sum bigint; target_sum bigint; signed_digest text;
BEGIN
  PERFORM 1 FROM arena_ops.approved_scopes WHERE scope_sha256 IN (prior,target)
    ORDER BY scope_sha256 FOR UPDATE;
  IF (SELECT count(*) FROM arena_ops.approved_scopes WHERE purpose LIKE
         'Withheld facts (base-skill-withheld-facts-2026-12-19) %')<>2
     OR NOT EXISTS (SELECT FROM arena_ops.approved_scopes WHERE scope_sha256=prior AND enabled
          AND purpose='Withheld facts (base-skill-withheld-facts-2026-12-19) WF135 canary'
          AND slot_count=2 AND max_spend_microusd=10400)
     OR NOT EXISTS (SELECT FROM arena_ops.approved_scopes WHERE scope_sha256=target
          AND purpose='Withheld facts (base-skill-withheld-facts-2026-12-19) WF135 held'
          AND slot_count=8 AND max_spend_microusd=41600)
     OR NOT EXISTS (SELECT FROM public.collection_evaluation_rosters
          WHERE batch_id=bid AND canary_slots=ARRAY[0,1]
          AND slot_caps=jsonb_build_object(model_id,slot_cap)
          AND route_map=jsonb_build_object(model_id,'primeintellect/flex'))
     OR EXISTS (SELECT FROM public.collection_standing_route_slots
          WHERE source_batch=bid OR successor_batch=bid)
  THEN RAISE EXCEPTION '135 registration drift'; END IF;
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
  THEN RAISE EXCEPTION '135 requires only the original opening'; END IF;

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
     OR signed_digest IS DISTINCT FROM signed_set_sha256
     OR provider_sum IS DISTINCT FROM provider_total::bigint
     OR target_sum IS DISTINCT FROM target_total::bigint
  THEN RAISE EXCEPTION 'Withheld #135 signed evidence, bill or target differs'; END IF;

  UPDATE arena_ops.approved_scopes SET enabled=true WHERE scope_sha256=target AND NOT enabled;
  IF (SELECT count(*) FROM arena_ops.approved_scopes WHERE scope_sha256 IN (prior,target) AND enabled)<>2
  THEN RAISE EXCEPTION '135 missing release'; END IF;
END $release$;
COMMIT;
