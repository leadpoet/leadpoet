-- Muse RG (glimmer-commitment-rights-2026-12-26). Enable the 2560 main positions after 320 verified pilot originals.
-- Review 9147dda9dc2f4dbb1e6e6ac2fbc602e5717628517ef9732f8659d7fc5caf90ec
-- Private roster 78ec137b418eaed882c9699164f02613e85aec1a1e5df8f6712a99ba020376fe
-- Disabled registration SHA256 607f70d2d6faa89b7ba12ebbc656fc29cc7e7ed0f8048a358483ff3c7f4ad9ed
-- Signed native export 94e027e5127e457f12a58582c62c0b4157d6f57fc92f8a30c08b6efa294ebb3c
-- No selection, retry, unapproved scope or payment.
BEGIN;
SET LOCAL search_path=pg_catalog;
SET LOCAL lock_timeout='5s';
SET LOCAL statement_timeout='60s';
SELECT pg_advisory_xact_lock(hashtextextended('lab-arena-claim-control',0));
SELECT pg_advisory_xact_lock(hashtextextended('collection_refill:finney:71',0));
SELECT pg_advisory_xact_lock(hashtextextended('collection_claim:finney:71',0));

DO $release$
DECLARE
  label constant text := 'Muse RG (glimmer-commitment-rights-2026-12-26) ';
  source_commit constant text := 'dddfab6e4575eede384293b9408c4dca0ef38c47';
  model_id constant text := 'meta/muse-glimmer-1.5';
  slot_cap constant bigint := 22500;
  caps constant jsonb := jsonb_build_object(model_id,slot_cap);
  batches text[];
  scopes text[];
  chosen text[];
  guard regprocedure;
  expected integer;
  body text;
  verified_receipts constant text := 'cd37fc7676dd08a930876cdd255b4eaebec5e0ec6b974f0e968fb99f239a8a88';
  verified_provider constant bigint := 743161;
  verified_target constant bigint := 966251;
  pilot text[];
  signed_jobs bigint; signed_slots bigint; generations bigint; provider_sum bigint; target_sum bigint;
  signed_digest text;
BEGIN
  PERFORM 1 FROM arena_ops.approved_scopes WHERE starts_with(purpose,label) ORDER BY scope_sha256 FOR UPDATE;
  SELECT array_agg(a.scope_sha256 ORDER BY i, part.ord) INTO scopes
    FROM generate_series(0,144-1) AS block(i)
    CROSS JOIN (VALUES (1,'canary',2),(2,'held',18)) AS part(ord,kind,n)
    JOIN arena_ops.approved_scopes a
      ON a.purpose=label||'RG'||lpad(i::text,3,'0')||' '||part.kind
     AND a.slot_count=part.n AND a.max_spend_microusd=part.n*slot_cap;
  chosen := scopes[33:];
  IF (SELECT count(*) FROM arena_ops.approved_scopes WHERE starts_with(purpose,label))<>288
     OR cardinality(scopes) IS DISTINCT FROM 288
     OR encode(sha256(convert_to(array_to_string(scopes,','),'UTF8')),'hex') IS DISTINCT FROM '47093ba4938f2c1ac019863be9fa50f7cd22aa8bcfbc6041cc7eb9b0ceefaedb'
     OR encode(sha256(convert_to(array_to_string(scopes[1:32],','),'UTF8')),'hex') IS DISTINCT FROM '9d531bbb0baaaa9c6d30768353405f814559a2a86b5466a9414ea414edf37ac6'
     OR encode(sha256(convert_to(array_to_string(scopes[32+1:],','),'UTF8')),'hex') IS DISTINCT FROM '449a8f54bc937bfe5851ac9dc4342e2ebdd6cfe38a7cbf0f53be5f9652e3b073'
     OR (SELECT sum(slot_count) FROM arena_ops.approved_scopes WHERE scope_sha256=ANY(chosen)) IS DISTINCT FROM 2560
  THEN RAISE EXCEPTION 'RG original scopes differ'; END IF;
  IF (SELECT count(*) FROM arena_ops.approved_scopes WHERE starts_with(purpose,label) AND enabled
        AND scope_sha256<>ALL(chosen))<>32
     OR (SELECT count(*) FROM arena_ops.approved_scopes WHERE scope_sha256=ANY(scopes[1:32]) AND enabled)<>32
     OR (SELECT count(*) FROM arena_ops.approved_scopes WHERE scope_sha256=ANY(chosen) AND enabled)
        NOT IN (0,cardinality(chosen))
  THEN RAISE EXCEPTION 'RG stage differs'; END IF;

  SELECT array_agg(batch_id ORDER BY (scenario_ids->>0) COLLATE "C") INTO batches
    FROM public.collection_batches WHERE (scenario_ids->>0) ~ '^RG[0-9]{3}-s1$';
  IF cardinality(batches) IS DISTINCT FROM 144
     OR encode(sha256(convert_to(array_to_string(batches,','),'UTF8')),'hex') IS DISTINCT FROM '47e8b96dbc3989d939953759352529c570e5dcd6117b609f0fab6f6a8c29c512'
     OR (SELECT count(*) FROM unnest(batches) WITH ORDINALITY AS x(bid,n)
         JOIN public.collection_batches b ON b.batch_id=x.bid
         JOIN public.collection_evaluation_rosters r ON r.batch_id=x.bid
         WHERE r.namespace='evaluation' AND r.purpose='evaluation_chat_v1'
           AND r.canary_slots=ARRAY[0,1] AND r.slot_caps=caps AND r.max_unique_requests=64
           AND r.route_map=jsonb_build_object(model_id,'deepinfra/fp4')
           AND b.harness_commit=source_commit AND b.mode='live' AND b.budgets=caps
           AND b.prices=jsonb_build_object(model_id,0) AND b.experiment_terms_hash='sha256:1655fcba4ba721aa1559c073e1430853450b1771ebf2dea7c74c5a74c4768df1'
           AND b.models=to_jsonb(array_fill(model_id,ARRAY[20]))
           AND b.scenario_ids=(SELECT jsonb_agg('RG'||lpad((x.n-1)::text,3,'0')||'-s'||i ORDER BY i)
                              FROM generate_series(1,20) i))<>144
  THEN RAISE EXCEPTION 'RG original batches or routes differ'; END IF;

  SELECT pg_get_expr(conbin,conrelid) INTO body FROM pg_constraint
   WHERE conrelid='public.collection_jobs'::regclass
     AND conname='collection_synthetic_key_scope' AND contype='c' AND convalidated;
  IF body IS NULL OR EXISTS (SELECT FROM unnest(batches) v WHERE cardinality(string_to_array(body,v))<>2)
     OR NOT EXISTS (SELECT FROM public.collection_selected_slots)
     OR EXISTS (SELECT FROM public.collection_standing_route_slots
                 WHERE source_batch=ANY(batches) OR successor_batch=ANY(batches))
     OR NOT EXISTS (SELECT FROM pg_proc p
       WHERE p.oid='arena_ops.prioritize_registered_draws(text,boolean)'::regprocedure
         AND p.proowner='lab_arena_owner'::regrole AND p.prosecdef AND p.proconfig=ARRAY['search_path=pg_catalog']
         AND encode(sha256(convert_to(p.prosrc,'UTF8')),'hex')='b6ed7e317025b210df07acc94c44ffdd52d2e2d29a00906c808a983ca48dd936')
  THEN RAISE EXCEPTION 'RG registration or priority guard incomplete'; END IF;
  FOR guard,expected IN VALUES
    ('public.collection_governed_claim_v1(uuid,text,text,text,text,jsonb,jsonb,jsonb,jsonb,text,text,bigint,jsonb)'::regprocedure,1),
    ('public.collection_verified_generator_bill_v1(uuid)'::regprocedure,1),
    ('public.collection_reward_job_guard_v1()'::regprocedure,2),
    ('public.collection_evaluation_release_v1(text)'::regprocedure,2),
    ('public.collection_held_evaluation_draws_v1()'::regprocedure,1),
    ('public.collection_evaluation_job_guard_v1()'::regprocedure,1),
    ('public.collection_consume_evaluation_request_v1(uuid,text,text,text,text,text,text,text,bigint,uuid,text,text,text,text)'::regprocedure,2),
    ('public.collection_consume_evaluation_request_v2(uuid,text,text,text,text,text,text,text,bigint,uuid,text,text,text)'::regprocedure,0)
  LOOP
    SELECT p.prosrc INTO STRICT body FROM pg_proc p WHERE p.oid=guard AND p.proowner='lab_arena_owner'::regrole;
    IF EXISTS (SELECT FROM unnest(batches) v WHERE cardinality(string_to_array(body,v))<>1+expected)
    THEN RAISE EXCEPTION 'RG native admission differs in %',guard; END IF;
  END LOOP;

  pilot := batches[1:16];
  IF (SELECT count(*) FROM arena_ops.priority_audit WHERE scope_sha256=ANY(scopes))<>32
     OR (SELECT count(DISTINCT scope_sha256) FROM arena_ops.priority_audit a
         JOIN arena_ops.approved_scopes s USING(scope_sha256)
         WHERE scope_sha256=ANY(scopes[1:32]) AND a.applied AND a.slot_count=s.slot_count
           AND a.changed_count=s.slot_count AND a.action_counts=jsonb_build_object('add',s.slot_count))<>32
     OR (SELECT count(*) FROM public.collection_selected_slots WHERE batch_id=ANY(batches))<>320
     OR (SELECT count(*) FROM public.collection_selected_slots
         WHERE batch_id=ANY(pilot) AND work_rank=0 AND draw_cap=slot_cap AND slot BETWEEN 0 AND 19)<>320
     OR EXISTS (SELECT FROM unnest(pilot) t(bid) WHERE public.collection_evaluation_canary_complete_v1(bid) IS NOT TRUE)
     OR (SELECT count(*) FROM public.collection_jobs WHERE batch_id=ANY(batches))<>320
     OR (SELECT count(*) FROM public.collection_calls JOIN public.collection_jobs USING(job_id) WHERE batch_id=ANY(batches))<>320
     OR (SELECT count(*) FROM public.collection_vault_dispatches JOIN public.collection_jobs USING(job_id) WHERE batch_id=ANY(batches))<>320
     OR (SELECT count(*) FROM public.collection_call_receipts JOIN public.collection_jobs USING(job_id) WHERE batch_id=ANY(batches))<>320
  THEN RAISE EXCEPTION 'RG requires only the approved original activity'; END IF;

  SELECT count(DISTINCT j.job_id),count(DISTINCT (j.batch_id,j.slot)),count(DISTINCT bill.provider_id),
         sum(bill.cost_microusd),sum(j.price_microusd),
         encode(sha256(convert_to(string_agg(encode(sha256(convert_to(d.receipt::text,'UTF8')),'hex'),
                  ',' ORDER BY j.batch_id COLLATE "C",j.slot),'UTF8')),'hex')
    INTO signed_jobs,signed_slots,generations,provider_sum,target_sum,signed_digest
    FROM public.collection_jobs j JOIN public.collection_batches b USING(batch_id)
    JOIN public.collection_calls c USING(job_id)
    JOIN public.collection_vault_dispatches d USING(job_id,request_id)
    JOIN public.collection_call_receipts bill USING(job_id,request_id)
   WHERE j.batch_id=ANY(pilot) AND j.slot BETWEEN 0 AND 19 AND j.attempt=1
     AND j.mode='live' AND j.network='finney' AND j.netuid=71
     AND j.harness_commit=source_commit AND j.model=model_id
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
  IF signed_jobs<>320 OR signed_slots<>320 OR generations<>320
     OR signed_digest IS DISTINCT FROM verified_receipts
     OR provider_sum IS DISTINCT FROM verified_provider OR target_sum IS DISTINCT FROM verified_target
  THEN RAISE EXCEPTION 'RG signed evidence, bill or target differs'; END IF;

  UPDATE arena_ops.approved_scopes SET enabled=true WHERE scope_sha256=ANY(chosen) AND NOT enabled;
  IF (SELECT array_agg(scope_sha256 ORDER BY array_position(scopes,scope_sha256)) FROM arena_ops.approved_scopes
      WHERE starts_with(purpose,label) AND enabled) IS DISTINCT FROM scopes[1:288]
  THEN RAISE EXCEPTION 'RG new approval inventory differs'; END IF;
END $release$;
COMMIT;
