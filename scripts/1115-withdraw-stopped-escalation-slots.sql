-- Card 561 stopped. The quick endpoint refused to disable reasoning on
-- three models. A late bill or the 24-hour release exception must not
-- send their second canary. As in 939, withdraw only draws without a job.
-- Also close their original pair receipts and all ten unused audit tails.
-- Leave all issued draws, original bills and reservations, audits and
-- other approvals unchanged. Do not retry or select anything.
BEGIN;
SET LOCAL search_path=pg_catalog;
SET LOCAL lock_timeout='5s';
SET LOCAL statement_timeout='60s';
SELECT pg_advisory_xact_lock(hashtextextended('lab-arena-claim-control',0));
SELECT pg_advisory_xact_lock(hashtextextended('collection_claim:finney:71',0));

CREATE TEMP TABLE stopped_561 (
  prefix text PRIMARY KEY, bid text UNIQUE NOT NULL, pair text UNIQUE NOT NULL, tail text UNIQUE NOT NULL
) ON COMMIT DROP;
INSERT INTO pg_temp.stopped_561 VALUES
    ('EQG00','pool-1bb4c847bf041f1bc7d1b2fe9107ea9f63f02ca4a94d8cfb8c8ccd99c97d50e4','16f38e91f61f9aee5b212a666c95826b5cb3ded39d4fb654a524a0917017c06b',
     'eb7e83f4acfeda5dd08d0f9cfbcee8650e330cf0dcf14481f2d90f7af6631dd7'),
    ('EDG00','pool-47a75af554f5476f36905e5f5c5041c6e5a821d7aefdda7293010aba5c87161d','4d0fb107a80ced6439aafa393b6fd517af71fb0eda78d7791abd8164416a031d',
     'a1f4023886e772efb24cc59298eb63c846b07cfafd2b4a52e6e9dc7c82898ae8'),
    ('EQF00','pool-bc90df0414c7ee508b6f36df935adf5612d360b65c3277bdecb281d7588afe19','a3131d7d02e633fc03927dcaef62f07f5c2a2afa98a53018229b2349e98b4cdd',
     '82f93c7f35d700577c5981b1ef35e4f6cc60fc21495ea501a3572cf88dd052fa'),
    ('EDF00','pool-afc02f0e15ef20971646c24c73aeef03285ac90a3d161b1e36e4062f10686017','c24fad24041e04f80e61655c6e9ee40a2ea649c32ac91c6ac169ff444e077f02',
     'ee39b871b41c628e53bf0fd2b8b528e46d185044714141703de39ecaf9417274'),
    ('EQN00','pool-76f57d03e1d2503eee50abdc140722040b7f7b74ae20c6b89090fbdd25491d07','cfd3d28549d179c8c50d802ac3f568a7fac3c71e4385f3d7bb4abecc705bf8f4',
     '065fc77a8718a90ef21771b939f43d86f78f494661aad818cc2c47e7936d16d3'),
    ('EDN00','pool-bb652329db40e78d066e977bfb4f293ef6646ed8f77809c917a4925f69984ae9','a161e5506859d009808e5d559d1b8f2b89f24ae6cecaac2ec8ad09a05aa21702',
     '3ed55a404a4c21fe2c93aad3503378ae2fec37df5b671fee67972e22e954c606'),
    ('EQD00','pool-8a87e1bc10b63b68c1eac388bd6f2b4c59f502fc56324408ac0d98af636bfe94','ca9b605a968cd66cd845c69d70c5b4bc3612ecb9d5fdc2a68075d00119d7d13c',
     'c923d85cb09b078a568e3bfaecd74e867f26ef389655a452a3694cae6d4405d8'),
    ('EDD00','pool-704772f79a6fcfb3133c21d87a6d64da396b5acf331c30734bf9dfd2e278d297','2fcec06c585078689208cf1e50662f0a54a11c1e476dc4f82fa222dc1ce07a8a',
     '030df1550ba6a5b486d45d6dc42115e2629d59aabcfdfc13ce9c6adf501efa76'),
    ('EQM00','pool-9d1dd5613c86be1742d6c8e2de2427b18bf4d14dd0efc68071364b0d3637b7d0','624ff2a20f1f8113bab14b3da4db0d6e41110a30a64f581658ef87f1e1e9e347',
     'ca9b439d0d44ea04d797db2e143e55bcebc566ad79ef3690956ef4141b5ff5eb'),
    ('EDM00','pool-ac04add7ccd0edc65a95a9a4cd52849389aa3e00a61eb16184775366e3360d97','eed0b270be4fbb240e60a17b06f4dd3aa281dd9b3a1b89116c81ce5ec14994e6',
     '969e072c886bcbcaae514135adf16ba80ed55e1fb077970a935c84a0a19880f1');

DO $withdraw$
DECLARE
  study constant text := 'Commercial escalation (commercial-escalation-2026-12-23) %';
  inventory constant text := '61082315e3927bd3c95c5b0e2c072eb1fa66e7cae7f946aa392643421abe61d9';
  source_commit constant text := '90db17378970051aa74c0349e1028d08f6c65e14';
  stopped constant text[] := ARRAY['EQG00','EQF00','EQN00'];
  all_ids text[]; pairs text[]; closing text[]; active integer; removed integer; changed integer;
  observed text;
BEGIN
  -- The 1114 approval inventory binds every prefix, batch abbreviation,
  -- cap, slot count and native receipt. Only the named 13 may be disabled.
  PERFORM 1 FROM arena_ops.approved_scopes WHERE purpose LIKE study ORDER BY scope_sha256 FOR UPDATE;
  SELECT encode(sha256(convert_to(string_agg(concat_ws('|',scope_sha256,purpose,slot_count,max_spend_microusd),
                 ',' ORDER BY scope_sha256 COLLATE "C"),'UTF8')),'hex') INTO observed
    FROM arena_ops.approved_scopes WHERE purpose LIKE study;
  SELECT array_agg(pair) INTO pairs FROM pg_temp.stopped_561;
  SELECT array_agg(scope) INTO closing FROM (
    SELECT pair AS scope FROM pg_temp.stopped_561 WHERE prefix=ANY(stopped)
    UNION ALL SELECT tail FROM pg_temp.stopped_561
  ) target;
  SELECT count(*) INTO active FROM arena_ops.approved_scopes WHERE scope_sha256=ANY(closing) AND enabled;
  IF observed IS DISTINCT FROM inventory OR cardinality(closing)<>13 OR active NOT IN (0,13)
     OR (SELECT count(*) FROM arena_ops.approved_scopes WHERE purpose LIKE study AND enabled)<>7+active
     OR EXISTS (SELECT FROM arena_ops.approved_scopes WHERE purpose LIKE study AND enabled
                AND scope_sha256<>ALL(closing) AND scope_sha256<>ALL(pairs))
     OR (SELECT count(*) FROM arena_ops.priority_audit a JOIN arena_ops.approved_scopes s USING(scope_sha256)
          WHERE s.purpose LIKE study)<>10
     OR (SELECT count(DISTINCT scope_sha256) FROM arena_ops.priority_audit WHERE scope_sha256=ANY(pairs)
          AND applied AND slot_count=2 AND changed_count=2 AND action_counts='{"add":2}'::jsonb)<>10
  THEN RAISE EXCEPTION '561 receipt inventory, audit or prior grant drift'; END IF;

  SELECT array_agg(batch_id) INTO all_ids FROM public.collection_batches
   WHERE harness_commit=source_commit AND scenario_ids->>0 ~ '^E[QD][GFNDM](0[0-9]|1[0-2])-s1$';
  IF cardinality(all_ids) IS DISTINCT FROM 130
     OR (SELECT count(*) FROM pg_temp.stopped_561 p JOIN public.collection_batches b ON b.batch_id=p.bid
         JOIN public.collection_evaluation_rosters e USING(batch_id)
         WHERE p.bid=ANY(all_ids) AND b.mode='live' AND e.canary_slots=ARRAY[0,1]
           AND b.scenario_ids->>0=p.prefix||'-s1' AND b.scenario_ids->>1=p.prefix||'-s2'
           AND e.slot_caps=b.budgets AND jsonb_array_length(b.models)=20
           AND jsonb_array_length(b.scenario_ids)=20)<>10
     OR EXISTS (SELECT FROM public.collection_standing_route_slots
                 WHERE source_batch=ANY(all_ids) OR successor_batch=ANY(all_ids))
     OR (SELECT count(*) FROM public.collection_jobs WHERE batch_id=ANY(all_ids))<>17
     OR (SELECT count(*) FROM public.collection_calls JOIN public.collection_jobs USING(job_id)
          WHERE batch_id=ANY(all_ids))<>17
     OR (SELECT count(*) FROM public.collection_selected_slots WHERE batch_id=ANY(all_ids))
           <>(CASE WHEN active=13 THEN 20 ELSE 17 END)
  THEN RAISE EXCEPTION '561 roster, issued jobs or selection drift'; END IF;

  -- Match the two original coordinates on every block. Never substitute an
  -- unknown-cost reservation or an absent receipt for a verified 400 refusal.
  IF (SELECT count(*) FROM pg_temp.stopped_561 p CROSS JOIN generate_series(0,1) AS n(i)
       JOIN public.collection_selected_slots s ON (s.batch_id,s.slot)=(p.bid,n.i)
       JOIN public.collection_jobs j ON (j.batch_id,j.slot)=(p.bid,n.i)
       JOIN public.collection_calls c ON c.job_id=j.job_id AND c.request_id='eval-0'
       JOIN public.collection_call_receipts r ON (r.job_id,r.request_id)=(c.job_id,c.request_id)
       JOIN public.collection_vault_dispatches d ON (d.job_id,d.request_id)=(c.job_id,c.request_id)
      WHERE j.attempt=1 AND j.mode='live' AND j.harness_commit=source_commit
        AND j.scenario_id=p.prefix||'-s'||(n.i+1) AND s.work_rank=0 AND j.budget_microusd=s.draw_cap
        AND j.reward_rate_bps=13000 AND j.finished_at IS NOT NULL
        AND c.provider='openrouter' AND c.key_id=j.openrouter_key_id
        AND c.reserved_microusd BETWEEN 1 AND s.draw_cap
        AND length(d.receipt->>'signature')>0 AND length(d.receipt->>'public_key')>0
        AND d.receipt#>>'{document,boot_id}'=d.boot::text
        AND d.receipt#>>'{document,standing_job}'=j.job_id::text
        AND d.receipt#>>'{document,standing_request}'=c.request_id
        AND d.receipt#>>'{document,provider}'=c.provider AND d.receipt#>>'{document,outcome}'='response'
        AND d.receipt#>>'{document,request_sha256}'=c.request_hash
        AND d.receipt#>>'{document,response_sha256}'=r.response_hash
        AND d.receipt#>>'{document,response_status}'=r.http_status::text
        AND CASE WHEN p.prefix=ANY(stopped) THEN
             n.i=0 AND r.http_status=400 AND r.cost_microusd IS NULL
             AND j.status IN ('failed','rejected') AND j.price_microusd=0
            ELSE r.http_status=200 AND r.cost_microusd BETWEEN 1 AND c.reserved_microusd
             AND j.status='accepted' AND j.artifact_sha256 IS NOT NULL
             AND public.collection_verified_generator_bill_v1(j.job_id)
                 =jsonb_build_object('calls',1,'cost_microusd',r.cost_microusd)
             AND j.price_microusd=public.collection_pool_target_v1(j.job_id)
            END)<>17
  THEN RAISE EXCEPTION '561 signed canaries or original unpriced refusals differ'; END IF;

  DELETE FROM public.collection_selected_slots s USING pg_temp.stopped_561 p
   WHERE p.prefix=ANY(stopped) AND s.batch_id=p.bid AND s.slot=1 AND s.work_rank=0
     AND s.draw_cap=CASE p.prefix WHEN 'EQG00' THEN 23000 WHEN 'EQF00' THEN 6000 WHEN 'EQN00' THEN 3000 END
     AND NOT EXISTS (SELECT FROM public.collection_jobs j WHERE (j.batch_id,j.slot)=(s.batch_id,s.slot));
  GET DIAGNOSTICS removed=ROW_COUNT;
  UPDATE arena_ops.approved_scopes SET enabled=false WHERE scope_sha256=ANY(closing) AND enabled;
  GET DIAGNOSTICS changed=ROW_COUNT;
  IF removed<>(CASE WHEN active=13 THEN 3 ELSE 0 END) OR changed<>active
     OR (SELECT count(*) FROM arena_ops.approved_scopes WHERE purpose LIKE study AND enabled)<>7
     OR (SELECT count(*) FROM public.collection_selected_slots WHERE batch_id=ANY(all_ids))<>17
     OR EXISTS (SELECT FROM public.collection_selected_slots s WHERE s.batch_id=ANY(all_ids)
                 AND NOT EXISTS (SELECT FROM public.collection_jobs j WHERE (j.batch_id,j.slot)=(s.batch_id,s.slot)))
  THEN RAISE EXCEPTION '561 must withdraw only three unused slots and close thirteen grants'; END IF;
END $withdraw$;
COMMIT;
