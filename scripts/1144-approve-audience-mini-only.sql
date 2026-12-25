-- 757. Nano failed the disclosure check. Hold all remaining Nano slots.
-- Check both pairs but enable only the 18 remaining Mini requests on block 01.
-- Independent stop 5fddb36553ef7dd7849382efa988a16d65576c401742e09cb09c393d5936e96e
-- Native audit 902d0ec4e7bf54e6c7feb17f24db8fb3406b743d3ac9326c76e4bd8a87b980b0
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
  source_commit constant text := '2656fc9e458790ebd1b20d0c38585326c1fa2cb2';
  signed_jobs bigint; signed_slots bigint; generations bigint;
  provider_sum bigint; target_sum bigint; signed_digest text;
BEGIN
  PERFORM 1 FROM arena_ops.approved_scopes
    WHERE purpose LIKE 'Audience scope (audience-scope-2026-12-25) %'
    ORDER BY scope_sha256 FOR UPDATE;
  IF (SELECT count(*) FROM arena_ops.approved_scopes
           WHERE purpose LIKE 'Audience scope (audience-scope-2026-12-25) %')<>48
     OR EXISTS (SELECT FROM arena_ops.approved_scopes
          WHERE purpose LIKE 'Audience scope (audience-scope-2026-12-25) %'
            AND split_part(purpose,' ',4) NOT IN ('ASM00','ASN00','ASM01','ASN01') AND enabled)
     OR (SELECT count(*) FROM arena_ops.approved_scopes
          WHERE purpose LIKE 'Audience scope (audience-scope-2026-12-25) %' AND enabled) NOT IN (6,7)
  THEN RAISE EXCEPTION '757 wrong window inventory'; END IF;
  IF (SELECT count(*) FROM arena_ops.approved_scopes
      WHERE purpose LIKE 'Audience scope (audience-scope-2026-12-25) %'
       AND split_part(purpose,' ',4) IN ('ASM00','ASN00') AND enabled)<>4
  THEN RAISE EXCEPTION '757 original history differs'; END IF;
  FOR arm IN SELECT * FROM (VALUES
    ('ASM01', 'pool-f9d045ae42c70dc58ed42b229b9c6cb81afae4b141c2d76a20a3b47bf9a2924c',
     '0b9addd3eb7027d084f8e78615fbc3f7a29e80d55e1f7c58a4983cf5f3c47bc3',
     '790cc12a9572436f33380c7b579b69ae96f60ba019c3d02e7e83612a7943226f',
     'thinkingmachines/inkling-2-mini', 'primeintellect/flex', 3000,
     '76cf8bdf4144e14946db842ba487f0795670967efa8dcad1be53bad32eef51d6', 987, 1284),
    ('ASN01', 'pool-356587f723e4c124974ae69daf1ff72c5a9b2efb96597c4901f3cbe827c57549',
     '624aa7ef827b58f552be812d9f7bd202604ce25fab7630eff13c7366d5009e24',
     '4f3352917f98f8841df22c43273a414f74ff339397b7d34504c09a2ad73461b4',
     'mistralai/mistral-5-nano', 'mistral/zdr', 3100,
     '25754419d0fcec14b89334d086a46f6b4b10f5fcb85f2f89381c0ae8bd415ae5', 983, 1279)
  ) AS expected(prefix,batch,opening,remaining,model,route,cap,signed_hash,cost,price)
  LOOP
    bid:=arm.batch;
    prior:=arm.opening;
    target:=arm.remaining;
    opened:=ARRAY[bid];
    model_id:=arm.model;
    slot_cap:=arm.cap;
    IF NOT EXISTS (SELECT FROM arena_ops.approved_scopes WHERE scope_sha256=prior AND enabled
            AND purpose=format('Audience scope (audience-scope-2026-12-25) %s canary',arm.prefix)
            AND slot_count=2 AND max_spend_microusd=2*slot_cap)
       OR NOT EXISTS (SELECT FROM arena_ops.approved_scopes WHERE scope_sha256=target
            AND purpose=format('Audience scope (audience-scope-2026-12-25) %s held',arm.prefix)
            AND slot_count=18 AND max_spend_microusd=18*slot_cap)
       OR NOT EXISTS (SELECT FROM public.collection_evaluation_rosters
            WHERE batch_id=bid AND canary_slots=ARRAY[0,1]
            AND slot_caps=jsonb_build_object(model_id,slot_cap)
            AND route_map=jsonb_build_object(model_id,arm.route))
       OR EXISTS (SELECT FROM public.collection_standing_route_slots
            WHERE source_batch=bid OR successor_batch=bid)
    THEN RAISE EXCEPTION '757 roster or scope differs'; END IF;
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
    THEN RAISE EXCEPTION '757 requires only the original opening'; END IF;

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
    THEN RAISE EXCEPTION 'Audience #757 signed evidence, bill or target differs'; END IF;


    IF arm.prefix='ASM01' AND model_id='thinkingmachines/inkling-2-mini' THEN
      UPDATE arena_ops.approved_scopes SET enabled=true WHERE scope_sha256=target AND NOT enabled;
    ELSIF arm.prefix<>'ASN01' OR EXISTS
       (SELECT FROM arena_ops.approved_scopes WHERE scope_sha256=target AND enabled)
    THEN RAISE EXCEPTION '757 failed route must stay stopped'; END IF;
  END LOOP;
  IF (SELECT count(*) FROM arena_ops.approved_scopes
       WHERE purpose LIKE 'Audience scope (audience-scope-2026-12-25) %' AND enabled)<>7
     OR NOT EXISTS (SELECT FROM arena_ops.approved_scopes
       WHERE purpose='Audience scope (audience-scope-2026-12-25) ASM01 held'
       AND enabled AND slot_count=18 AND max_spend_microusd=54000)
  THEN RAISE EXCEPTION '757 Mini-only release missing'; END IF;
END $release$;
COMMIT;
