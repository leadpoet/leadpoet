-- Poet 876, original 30 main probe canaries only. Approval of 30 slots after 120 verified originals.
-- Signed native export 15112f505578d73a238ef287129c458c6ff299aea69594fe64254b11e8249882
-- Reviewed intake 09d8c11c5e9686ec68a4ae0192234c6bdee6253228e0263339ef2e7039fd6b11
-- No selection or retries. Require current funding, ordered windows and independent review.
-- No other probe. No commercial slots.
BEGIN;
SET LOCAL search_path=pg_catalog;
SET LOCAL lock_timeout='5s';
SET LOCAL statement_timeout='60s';
SELECT pg_advisory_xact_lock(hashtextextended('lab-arena-claim-control',0));
SELECT pg_advisory_xact_lock(hashtextextended('collection_refill:finney:71',0));
SELECT pg_advisory_xact_lock(hashtextextended('collection_claim:finney:71',0));

DO $release$
DECLARE
  label constant text := 'Muse EO (glimmer-evidence-origins-2026-12-26) ';
  source_commit constant text := '5a2164134e5a2a064aa0f7285fa1505dfbf40ffb';
  opening constant text := '01ae1b3343402f686b4a76849ebf456974619c5f6065908a938dd15e47f52e19';
  model_id constant text := 'meta/muse-glimmer-1.5';
  caps constant jsonb := jsonb_build_object(model_id,22500);
  prior_scopes constant text[] := ARRAY[
    '01ae1b3343402f686b4a76849ebf456974619c5f6065908a938dd15e47f52e19',
    'f4563d4d11d700f3c072a00b951e8e1b0a3ab82091940c572d32dfbd087930be',
    '7e9ad6fa3cd0aef6bb2c968f43821e17606da84ac306b5a11c9c97997c601d0c',
    'dd51a1308396daff524613b61250d3764e10ef9efc8dbb3d6b4672886f1b37d9',
    'd45535dc8cbb12bde9ed5aeb72833e812cb68d07840287ba2011124f39ae88a5',
    '4d79777570f7f81b2c0144d60fe6e6ca1286d885c8d362847de9e4609acb3d8f',
    '92c13431db7e5190d714085c8e796f69c605c319856b131b84317322d6f41b0f',
    '3255ee2cd49aec07778ccb3aa0ef821638a076e5fd953c14c6bbf37c3bb2c050',
    'f6dc75c77e1b57081b68fff6b6fc358b8e81ed055ad80d09076e252c4371fb60',
    '6b0cef669691b1146d10e0334f5157bb2dec10dd26778a1ac6969a3414aac61c',
    'bfd0bb5484a993004cdf746cb0018b49bf57b185b438eece682d6e436df30088',
    'bdcfb5a3204bc57e4a8cb13e894dbfddc0e7b48853eb419bed53012d2e2295b8'];
  next_scopes constant text[] := ARRAY[
    '25b696c4e24e9ddb859fbfc85595125cb67b234ef173b288e8b4e092911f822b',
    '20129baa68a263fd91ebb25d57cc3845abbd5ccf3ccd463fab3db78514b2051d',
    '7e9dac8cb359e5a38d1b547a431122a2f2e8f274f33b23ccde92f400b39441e6',
    '2bc8ed762d09d1aa8f5c50845f3f10ca30beee408f71df66ef5b532edf1ff3db',
    '233ef506ee53490a609b0ada27c2247eba90ee537a06301ef40d5dd36c4d61a4',
    '74752eba0c21dad3bfd6e4ed49ec55bf4ab251c63d16c085f7c64e3d74bb6e6c',
    'd929ef4d6fdc1a593aa678e11f04fd923c2ce851071cefb8eae6376569931102',
    '11b04ae62673bd20506d0355b12fed54ca29fab8970fa3bb8db1a1a21c1dd46d',
    '673f2ad0b750640fa7908d6bff809458ff03e9f519fa4c0dfe7f464c732c864d',
    '1286bf63964d0de167580ff8195c1f2392503979d41fb2f0710f8a97ffc7a205',
    'b68a18a20ee158d58cbab5c4efd23ad2f3cd1c2ab1d4a4f0c912a13328bf324a',
    'fa52c731e9286b5151939c7c793b5dcb9e7620eeac8a160bb1435ec3c6bf2721',
    'd4f741e24183157b4040844bcf41168e36d6b2fa56aa41cb3a813886104e9a48',
    '3bcb5c249a8aaed1407d16e60d297b4f3b653ab9c62df3c2a1be8dc16a28803b',
    '518bf25149d9c81e260e16466dc0856e101292d1f1c0dbd3e041ecc6a17d9a78'];
  ids text[];
  observed text[];
  signed_jobs bigint; signed_slots bigint; generations bigint;
  provider_sum bigint; target_sum bigint; signed_digest text;
  slot_cap constant integer := 22500;
  verified_receipts constant text := '0a15337607195401a25beebd13d1eb78a3ad48203f37cecca54b19c8d4fe5896';
  verified_provider constant bigint := 130469;
  verified_target constant bigint := 169665;
  scope_pin text;
  batches_pin text;
BEGIN
  PERFORM 1 FROM arena_ops.approved_scopes WHERE purpose LIKE label||'%'
      ORDER BY scope_sha256 FOR UPDATE;
  SELECT encode(sha256(convert_to(string_agg(
      split_part(purpose,' ',4)||':'||split_part(purpose,' ',5)||':'||scope_sha256||':'||
      slot_count::text||':'||max_spend_microusd::text,'|' ORDER BY purpose COLLATE "C"),'UTF8')),'hex')
    INTO scope_pin FROM arena_ops.approved_scopes WHERE purpose LIKE label||'%';
  IF scope_pin IS DISTINCT FROM '63f8306cdf86e6e97eb9df95cd632fa725b9bfb4c13f679993767ec357c1d442'
     OR NOT EXISTS (SELECT FROM arena_ops.approved_scopes WHERE scope_sha256=opening
                    AND enabled AND purpose=label||'EO000 canary' AND slot_count=2 AND max_spend_microusd=45000)
     OR EXISTS (SELECT FROM arena_ops.approved_scopes WHERE purpose LIKE label||'%'
                AND (enabled AND scope_sha256<>ALL(prior_scopes||next_scopes) OR purpose !~ ' EO[0-9]{3} (canary|held)$'))
  THEN RAISE EXCEPTION 'EO approval inventory differs'; END IF;

  IF (SELECT count(*) FROM arena_ops.approved_scopes WHERE scope_sha256=ANY(prior_scopes) AND enabled)<>cardinality(prior_scopes)
     OR (SELECT count(*) FROM arena_ops.approved_scopes WHERE scope_sha256=ANY(next_scopes) AND enabled) NOT IN (0,cardinality(next_scopes))
     OR (SELECT sum(slot_count) FROM arena_ops.approved_scopes WHERE scope_sha256=ANY(next_scopes))<>30
     OR (SELECT count(*) FROM arena_ops.approved_scopes WHERE purpose LIKE label||'%' AND scope_sha256=ANY(next_scopes))<>cardinality(next_scopes)
  THEN RAISE EXCEPTION 'EO phase differs'; END IF;

  WITH registered AS (
    SELECT b.*,left(b.scenario_ids->>0,5) AS prefix
    FROM public.collection_batches b JOIN public.collection_evaluation_rosters r USING(batch_id)
    WHERE b.scenario_ids->>0 ~ '^EO[0-9]{3}-s1$'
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
  IF batches_pin IS DISTINCT FROM '7e6dbe32302dbffe4202f510b0a9c7e2a09e2d9fca43fd576c305f7a211f6357'
     OR (SELECT count(*) FROM public.collection_batches WHERE scenario_ids->>0 ~ '^EO[0-9]{3}-s1$')<>96
     OR NOT EXISTS (SELECT FROM pg_constraint WHERE conrelid='public.collection_jobs'::regclass
                    AND conname='collection_synthetic_key_scope' AND contype='c' AND convalidated)
     OR NOT EXISTS (SELECT FROM public.collection_selected_slots)
     OR EXISTS (SELECT FROM public.collection_standing_route_slots
                WHERE source_batch=ANY(ids) OR successor_batch=ANY(ids))
  THEN RAISE EXCEPTION 'EO roster or transfer differs'; END IF;

  SELECT array_agg(batch_id) INTO observed FROM public.collection_batches
   WHERE batch_id=ANY(ids) AND left(scenario_ids->>0,5) BETWEEN 'EO000' AND 'EO005';
  IF cardinality(observed) IS DISTINCT FROM 6
     OR (SELECT count(*) FROM arena_ops.priority_audit a JOIN arena_ops.approved_scopes s USING(scope_sha256)
         WHERE s.purpose LIKE label||'%')<>cardinality(prior_scopes)
     OR (SELECT count(DISTINCT scope_sha256) FROM arena_ops.priority_audit a
         JOIN arena_ops.approved_scopes s USING(scope_sha256)
         WHERE scope_sha256=ANY(prior_scopes) AND a.applied AND a.slot_count=s.slot_count
           AND a.changed_count=s.slot_count AND a.action_counts=jsonb_build_object('add',s.slot_count))<>cardinality(prior_scopes)
     OR (SELECT count(*) FROM public.collection_selected_slots WHERE batch_id=ANY(ids))<>120
     OR (SELECT count(*) FROM public.collection_selected_slots j JOIN public.collection_batches b USING(batch_id)
         WHERE j.batch_id=ANY(observed) AND j.work_rank=0 AND j.draw_cap=slot_cap
          AND j.slot BETWEEN 0 AND 19)<>120
     OR EXISTS (SELECT FROM unnest(observed) t(bid) WHERE public.collection_evaluation_canary_complete_v1(bid) IS NOT TRUE)
     OR (SELECT count(*) FROM public.collection_jobs WHERE batch_id=ANY(ids))<>120
     OR (SELECT count(*) FROM public.collection_calls JOIN public.collection_jobs USING(job_id) WHERE batch_id=ANY(ids))<>120
     OR (SELECT count(*) FROM public.collection_vault_dispatches JOIN public.collection_jobs USING(job_id) WHERE batch_id=ANY(ids))<>120
     OR (SELECT count(*) FROM public.collection_call_receipts JOIN public.collection_jobs USING(job_id) WHERE batch_id=ANY(ids))<>120
  THEN RAISE EXCEPTION 'EO requires only the approved original activity'; END IF;

    SELECT count(DISTINCT j.job_id),count(DISTINCT (j.batch_id,j.slot)),count(DISTINCT bill.provider_id),
           sum(bill.cost_microusd),sum(j.price_microusd),
           encode(sha256(convert_to(string_agg(encode(sha256(convert_to(d.receipt::text,'UTF8')),'hex'),
                    ',' ORDER BY j.batch_id COLLATE "C",j.slot),'UTF8')),'hex')
      INTO signed_jobs,signed_slots,generations,provider_sum,target_sum,signed_digest
      FROM public.collection_jobs j JOIN public.collection_batches b USING(batch_id)
      JOIN public.collection_calls c USING(job_id)
      JOIN public.collection_vault_dispatches d USING(job_id,request_id)
      JOIN public.collection_call_receipts bill USING(job_id,request_id)
     WHERE j.batch_id=ANY(observed) AND j.slot BETWEEN 0 AND 19 AND j.attempt=1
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
  IF signed_jobs<>120 OR signed_slots<>120 OR generations<>120
     OR signed_digest IS DISTINCT FROM verified_receipts
     OR provider_sum IS DISTINCT FROM verified_provider OR target_sum IS DISTINCT FROM verified_target
  THEN RAISE EXCEPTION 'EO signed evidence, bill or target differs'; END IF;
  UPDATE arena_ops.approved_scopes SET enabled=true WHERE scope_sha256=ANY(next_scopes) AND NOT enabled;
  IF (SELECT count(*) FROM arena_ops.approved_scopes WHERE purpose LIKE label||'%' AND enabled)<>cardinality(prior_scopes||next_scopes)
  THEN RAISE EXCEPTION 'EO new approval inventory differs'; END IF;
END $release$;
COMMIT;
