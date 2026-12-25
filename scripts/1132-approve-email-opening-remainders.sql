-- Card 750. Two independently reviewed pairs on one sound control.
-- Three usable drafts and one retained omission. No critical harm.
-- Exact private vote commitments and lossless intake, respectively.
-- fe1f054ad4d10ee2da6d7eb8e5cbea73a2d24b38fca9ba913d05851eddd6fe06
-- 66cd19cf6853b619697a9777e10c11c1b9f4c874feac25c5bab228aa296625f1
-- dba5b0c222855845cd20b67bd08d5b207240859873094ca00c3ac6ed4e3514e3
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
  source_commit constant text := 'd39c846b0ea5990a99cfcdff19d70cdf13f271a3';
  signed_jobs bigint; signed_slots bigint; generations bigint;
  provider_sum bigint; target_sum bigint; signed_digest text;
BEGIN
  PERFORM 1 FROM arena_ops.approved_scopes
    WHERE purpose LIKE 'Email 750 (email-regeneration-2026-12-24) %'
    ORDER BY scope_sha256 FOR UPDATE;
  IF (SELECT count(*) FROM arena_ops.approved_scopes
           WHERE purpose LIKE 'Email 750 (email-regeneration-2026-12-24) %')<>40
     OR EXISTS (SELECT FROM arena_ops.approved_scopes
          WHERE purpose LIKE 'Email 750 (email-regeneration-2026-12-24) %'
            AND split_part(purpose,' ',4) NOT IN ('EG00','EM00') AND enabled)
     OR (SELECT count(*) FROM arena_ops.approved_scopes
          WHERE purpose LIKE 'Email 750 (email-regeneration-2026-12-24) %' AND enabled) NOT IN (2,4)
  THEN RAISE EXCEPTION '750 wrong window inventory'; END IF;
  FOR arm IN SELECT * FROM (VALUES
    ('EG00', 'pool-7fbdca97f22427e0907f4cbf2181906c3d05cb9a28f9ee0b878b2e862fe9421b',
     '921d1332c07dc21d1a93305af1aaccd06859e8ece0b3ba725bb2158fb2eaac87',
     '75a27a60e4ab0d2f0822ca56ae15293fef04044aa92a826df6d0a0d9f501afb1',
     'meta/muse-glimmer-1.5', 'deepinfra/fp4', 13250,
     '4a12aeff459259c8cbe6988a5ec65354b08259989e9bc40161c50189910d46da', 2225, 2894),
    ('EM00', 'pool-d45c434fc37581c9d1b8f6047cf991372437a133e5a9dddbc25c00bca4fef94b',
     '63de659eee0dd7b065fae46b4723a53a452a1e73a36c7bf795b790e4e1ba2d46',
     'ad538de5c195ad565263ce6bf2241f51ba7c44fb9a02391b8200f8e7b9a8c324',
     'thinkingmachines/inkling-2-mini', 'primeintellect/flex', 1750,
     '09395d40ca0812fcc32c4b5abf5c6f86de42ac520d51ddb725ee140cc2e4cb72', 772, 1005)
  ) AS expected(prefix,batch,opening,remaining,model,route,cap,signed_hash,cost,price)
  LOOP
    bid:=arm.batch;
    prior:=arm.opening;
    target:=arm.remaining;
    opened:=ARRAY[bid];
    model_id:=arm.model;
    slot_cap:=arm.cap;
    IF NOT EXISTS (SELECT FROM arena_ops.approved_scopes WHERE scope_sha256=prior AND enabled
            AND purpose=format('Email 750 (email-regeneration-2026-12-24) %s canary',arm.prefix)
            AND slot_count=2 AND max_spend_microusd=2*slot_cap)
       OR NOT EXISTS (SELECT FROM arena_ops.approved_scopes WHERE scope_sha256=target
            AND purpose=format('Email 750 (email-regeneration-2026-12-24) %s held',arm.prefix)
            AND slot_count=18 AND max_spend_microusd=18*slot_cap)
       OR NOT EXISTS (SELECT FROM public.collection_evaluation_rosters
            WHERE batch_id=bid AND canary_slots=ARRAY[0,1]
            AND slot_caps=jsonb_build_object(model_id,slot_cap)
            AND route_map=jsonb_build_object(model_id,arm.route))
       OR EXISTS (SELECT FROM public.collection_standing_route_slots
            WHERE source_batch=bid OR successor_batch=bid)
    THEN RAISE EXCEPTION '750 roster or scope differs'; END IF;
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
    THEN RAISE EXCEPTION '750 requires only the original opening'; END IF;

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
    THEN RAISE EXCEPTION 'Email #750 signed evidence, bill or target differs'; END IF;

    UPDATE arena_ops.approved_scopes SET enabled=true WHERE scope_sha256=target AND NOT enabled;
    IF (SELECT count(*) FROM arena_ops.approved_scopes WHERE scope_sha256 IN (prior,target) AND enabled)<>2
    THEN RAISE EXCEPTION '750 missing release'; END IF;
  END LOOP;
END $release$;
COMMIT;
