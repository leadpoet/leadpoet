-- 757. Only the original canary grants of block 04. No automated selection.
-- Independent review ff3a7688b58920aed42df8eed91bebc289d5e716c94b3ed2175a88460ad29ddd
-- Native intake ff6973a412cb7c0d3f0cea6c55d63d7c4e91f7259fbaee0ad540aefd04ab4e50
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
  IF (SELECT count(*) FROM arena_ops.approved_scopes WHERE purpose LIKE 'Audience scope (audience-scope-2026-12-25) %')<>48
     OR EXISTS (SELECT FROM arena_ops.approved_scopes
          WHERE purpose LIKE 'Audience scope (audience-scope-2026-12-25) %' AND enabled AND split_part(purpose,' ',4) NOT IN ('ASM00','ASM01','ASM02','ASM03','ASM04','ASN00','ASN01'))
     OR (SELECT count(*) FROM arena_ops.approved_scopes
          WHERE purpose LIKE 'Audience scope (audience-scope-2026-12-25) %' AND enabled) NOT IN (11,12)
     OR (SELECT count(*) FROM arena_ops.approved_scopes
          WHERE purpose LIKE 'Audience scope (audience-scope-2026-12-25) %' AND enabled AND split_part(purpose,' ',4) IN ('ASM00','ASM01','ASM02'))<>6
     OR NOT EXISTS (SELECT FROM arena_ops.approved_scopes
         WHERE purpose='Audience scope (audience-scope-2026-12-25) ASN01 canary' AND enabled)
     OR (SELECT count(*) FROM arena_ops.approved_scopes
         WHERE purpose LIKE 'Audience scope (audience-scope-2026-12-25) ASN00 %' AND enabled)<>2
     OR EXISTS (SELECT FROM public.collection_batches b JOIN public.collection_selected_slots s USING(batch_id)
         WHERE b.scenario_ids->>0 LIKE 'ASN%-s1' AND (b.scenario_ids->>0 NOT IN ('ASN00-s1','ASN01-s1')
           OR (b.scenario_ids->>0='ASN01-s1' AND s.slot>=2)))
  THEN RAISE EXCEPTION '757 wrong window inventory'; END IF;
  FOR arm IN SELECT * FROM (VALUES
    ('ASM03', 'pool-1a2c00f97050a39db17aaaa3d2165b608cca6ca50b9f75e24baf0d6bb5cb40de',
     '89f12df419dfe72c426b1277365f1b62ce8ebf1634680d0bc4991a3bf64c20ac',
     '76bb9cf5a827f607427c51fc1d1fe4572b4dddac51ea1b669eb96fb0a7e6436a',
     'pool-74769bc4a919a194594c205ad4fbaaddb73a299b0990944d2b9da73e9e8300a2',
     '5d1fb843565132563138e5b2c58a65598852f5404797f478cc176fa23077c13c',
     '79ab205e86e4773edeb9fc982acda554ef8ae618a4a3d536d6906edf60dceb29',
     'thinkingmachines/inkling-2-mini', 'primeintellect/flex', 3000,
     '892530278eb8370865bad8bb7012eec96f5acf0e6225b8823609718ce22e37db', 11523, 14989)
  ) AS expected(prefix,batch,opening,remaining,next_batch,next_scope,next_hold,model,route,cap,signed_hash,cost,price)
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
       OR NOT EXISTS (SELECT FROM arena_ops.approved_scopes WHERE scope_sha256=target AND enabled
            AND purpose=format('Audience scope (audience-scope-2026-12-25) %s held',arm.prefix)
            AND slot_count=18 AND max_spend_microusd=18*slot_cap)
       OR NOT EXISTS (SELECT FROM public.collection_evaluation_rosters
            WHERE batch_id=bid AND canary_slots=ARRAY[0,1]
            AND slot_caps=jsonb_build_object(model_id,slot_cap)
            AND route_map=jsonb_build_object(model_id,arm.route))
       OR EXISTS (SELECT FROM public.collection_standing_route_slots
            WHERE source_batch=bid OR successor_batch=bid)
    THEN RAISE EXCEPTION '757 roster or scope differs'; END IF;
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
    THEN RAISE EXCEPTION '757 needs the complete paired block'; END IF;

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
    THEN RAISE EXCEPTION 'Audience #757 signed evidence, bill or target differs'; END IF;


    IF NOT EXISTS (SELECT FROM arena_ops.approved_scopes WHERE scope_sha256=arm.next_scope
           AND purpose=format('Audience scope (audience-scope-2026-12-25) %s04 canary',left(arm.prefix,3))
           AND slot_count=2 AND max_spend_microusd=2*slot_cap)
       OR NOT EXISTS (SELECT FROM arena_ops.approved_scopes WHERE scope_sha256=arm.next_hold AND NOT enabled
           AND purpose=format('Audience scope (audience-scope-2026-12-25) %s04 held',left(arm.prefix,3))
           AND slot_count=18 AND max_spend_microusd=18*slot_cap)
       OR NOT EXISTS (SELECT FROM public.collection_evaluation_rosters r
           JOIN public.collection_batches b USING(batch_id) WHERE r.batch_id=arm.next_batch
           AND r.canary_slots=ARRAY[0,1] AND r.slot_caps=jsonb_build_object(model_id,slot_cap)
           AND r.route_map=jsonb_build_object(model_id,arm.route) AND b.harness_commit=source_commit
           AND b.mode='live' AND b.budgets=r.slot_caps AND jsonb_array_length(b.scenario_ids)=20
           AND b.scenario_ids->>0=left(arm.prefix,3)||'04-s1')
       OR EXISTS (SELECT FROM public.collection_standing_route_slots
           WHERE source_batch=arm.next_batch OR successor_batch=arm.next_batch)
       OR EXISTS (SELECT FROM public.collection_selected_slots WHERE batch_id=arm.next_batch)
       OR EXISTS (SELECT FROM public.collection_jobs WHERE batch_id=arm.next_batch)
       OR EXISTS (SELECT FROM arena_ops.priority_audit WHERE scope_sha256 IN (arm.next_scope,arm.next_hold))
    THEN RAISE EXCEPTION '757 next scope or activity differs'; END IF;
    UPDATE arena_ops.approved_scopes SET enabled=true WHERE scope_sha256=arm.next_scope AND NOT enabled;
  END LOOP;
  IF (SELECT count(*) FROM arena_ops.approved_scopes WHERE enabled
       AND purpose LIKE 'Audience scope (audience-scope-2026-12-25) %')<>12
  THEN RAISE EXCEPTION '757 next opening missing'; END IF;
END $release$;
COMMIT;
