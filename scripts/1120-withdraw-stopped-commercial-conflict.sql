-- Card 570 stopped on the primary Mini route. A later original bill could
-- reopen CQM03 when the remaining unresolved calls age. As in 1119, remove
-- only the selected draws without a job. Disable the partial CQM03 tail
-- and the 108 untouched grants on six routes in waves 04..12. Preserve
-- the Flash stop, all issued work, bills, reservations and audit history.
BEGIN;
SET LOCAL search_path=pg_catalog;
SET LOCAL lock_timeout='5s';
SET LOCAL statement_timeout='60s';

DO $withdraw$
DECLARE
  study constant text := 'Commercial conflict (commercial-conflict-2026-12-23)';
  source_commit constant text := 'e25721111fd045e45e49e15e7c8978803ff5d4cf';
  -- 1116 $pins$: SHA256 of comma-joined prefix|batch|pair|more in C prefix order.
  inventory constant text := '943621f509c49f6963543062b0de408630882b617251cd3363f88251a556c55c';
  observed text; wave text; ids text[]; closing text[]; active integer; removed integer; changed integer;
BEGIN
  -- Match priority's row-before-claim lock order. Re-read the entire
  -- study under the same native locks used by selection and settlement.
  PERFORM 1 FROM arena_ops.approved_scopes a WHERE a.purpose LIKE study||' %'
    ORDER BY a.scope_sha256 FOR UPDATE;
  PERFORM pg_advisory_xact_lock(hashtextextended('lab-arena-claim-control',0));
  PERFORM pg_advisory_xact_lock(hashtextextended('collection_claim:finney:71',0));

  CREATE TEMP TABLE stopped_conflict ON COMMIT DROP AS
    -- Restrict the joins to this registration before comparing any
    -- arrays or deriving scope labels under the shared claim locks.
    WITH roster AS MATERIALIZED (
      SELECT * FROM public.collection_batches WHERE harness_commit=source_commit
    ), approvals AS MATERIALIZED (
      SELECT * FROM arena_ops.approved_scopes WHERE purpose LIKE study||' %'
    ), terms(code,mdl,route,cap) AS (VALUES
      ('CDG','meta/muse-glimmer-1.5','deepinfra/fp4',23000),
      ('CDF','mistralai/mistral-5-flash','mistral/zdr',6000),
      ('CDN','mistralai/mistral-5-nano','mistral/zdr',3000),
      ('CDD','deepseek/deepseek-v4.1-flash-1214','parasail/fp8',23000),
      ('CDM','thinkingmachines/inkling-2-mini','primeintellect/flex',3000),
      ('CQD','deepseek/deepseek-v4.1-flash-1214','parasail/fp8',23000),
      ('CQM','thinkingmachines/inkling-2-mini','primeintellect/flex',3000)
    ), blocks AS (
      SELECT t.*,n.i,t.code||lpad(n.i::text,2,'0') AS prefix
        FROM terms t CROSS JOIN generate_series(0,12) AS n(i)
    )
    SELECT p.*,b.batch_id AS bid,a.scope_sha256 AS pair,z.scope_sha256 AS more,
           CASE WHEN p.code='CDF' AND p.i=1 THEN 8 WHEN p.code='CDF' AND p.i>=2 THEN 0
                WHEN p.prefix='CQM03' THEN 13 WHEN p.i<=3 THEN 20 ELSE 0 END AS issued
      FROM blocks p JOIN roster b ON b.scenario_ids->>0=p.prefix||'-s1'
      JOIN public.collection_evaluation_rosters e USING(batch_id)
      JOIN approvals a ON a.purpose=format('%s %s %s window 1',study,p.prefix,substr(b.batch_id,6,12))
      JOIN approvals z ON z.purpose=format('%s %s %s window 2',study,p.prefix,substr(b.batch_id,6,12))
     WHERE b.mode='live' AND b.harness_commit=source_commit
       AND b.experiment_terms_hash='sha256:1655fcba4ba721aa1559c073e1430853450b1771ebf2dea7c74c5a74c4768df1'
       AND b.scenario_ids=(SELECT jsonb_agg(p.prefix||'-s'||s ORDER BY s) FROM generate_series(1,20) AS g(s))
       AND b.models=(SELECT jsonb_agg(p.mdl ORDER BY s) FROM generate_series(1,20) AS g(s))
       AND b.prices=jsonb_build_object(p.mdl,0) AND b.budgets=jsonb_build_object(p.mdl,p.cap)
       AND e.namespace='evaluation' AND e.purpose='evaluation_chat_v1' AND e.canary_slots=ARRAY[0,1]
       AND e.route_map=jsonb_build_object(p.mdl,p.route) AND e.slot_caps=b.budgets AND e.max_unique_requests=64
       AND a.slot_count=2 AND z.slot_count=18 AND a.max_spend_microusd=2*p.cap AND z.max_spend_microusd=18*p.cap;

  SELECT array_agg(bid),encode(sha256(convert_to(string_agg(prefix||'|'||bid||'|'||pair||'|'||more,
           ',' ORDER BY prefix COLLATE "C"),'UTF8')),'hex') INTO ids,observed FROM pg_temp.stopped_conflict;
  IF observed IS DISTINCT FROM inventory OR cardinality(ids)<>91
     OR (SELECT count(*) FROM arena_ops.approved_scopes WHERE purpose LIKE study||' %')<>182
     OR EXISTS (SELECT FROM public.collection_standing_route_slots
                 WHERE source_batch=ANY(ids) OR successor_batch=ANY(ids))
  THEN RAISE EXCEPTION '570 original conflict inventory differs'; END IF;

  SELECT bid INTO STRICT wave FROM pg_temp.stopped_conflict WHERE prefix='CQM03';
  SELECT array_agg(w.scope) INTO closing FROM pg_temp.stopped_conflict p
    CROSS JOIN LATERAL (VALUES (p.pair),(p.more)) w(scope)
   WHERE (p.code<>'CDF' AND p.i>=4) OR (p.bid=wave AND w.scope=p.more);
  SELECT count(*) INTO active FROM arena_ops.approved_scopes WHERE scope_sha256=ANY(closing) AND enabled;
  IF cardinality(closing)<>109 OR active NOT IN (0,109)
     OR (SELECT count(*) FROM pg_temp.stopped_conflict p
         CROSS JOIN LATERAL (VALUES (p.pair,2),(p.more,18)) w(scope,n)
         JOIN arena_ops.approved_scopes a ON a.scope_sha256=w.scope
         WHERE a.enabled=CASE WHEN p.code='CDF' THEN p.i=0 OR (p.i=1 AND w.n=2)
                              ELSE active=109 OR w.scope<>ALL(closing) END
           AND (SELECT count(*) FROM arena_ops.priority_audit x WHERE x.scope_sha256=w.scope)=(p.issued>0)::int
           AND (p.issued=0 OR EXISTS (SELECT FROM arena_ops.priority_audit x WHERE x.scope_sha256=w.scope
             AND x.applied AND x.slot_count=w.n AND x.changed_count=w.n
             AND x.action_counts=jsonb_build_object('add',w.n))))<>182
  THEN RAISE EXCEPTION '570 prior Flash stop, remaining grants or priority audits differ'; END IF;

  IF (SELECT count(*) FROM public.collection_jobs WHERE batch_id=ANY(ids))<>501
     OR (SELECT count(*) FROM public.collection_calls JOIN public.collection_jobs USING(job_id)
          WHERE batch_id=ANY(ids))<>501
     OR (SELECT count(*) FROM public.collection_selected_slots WHERE batch_id=ANY(ids))
          <>(CASE WHEN active=109 THEN 508 ELSE 501 END)
     OR EXISTS (SELECT FROM pg_temp.stopped_conflict p JOIN public.collection_selected_slots s ON s.batch_id=p.bid
                 WHERE s.work_rank<>0 OR s.draw_cap IS DISTINCT FROM p.cap OR s.slot<0
                    OR s.slot>=(CASE WHEN active=109 AND p.bid=wave THEN 20 ELSE p.issued END))
  THEN RAISE EXCEPTION '570 issued jobs or selected positions differ'; END IF;

  -- 140 opening, 128 wave 01, 120 wave 02, 113 wave 03. Exactly six
  -- unpriced 429s on the original coordinates, all others verified paid.
  IF (SELECT count(DISTINCT (p.bid,j.slot)) FROM pg_temp.stopped_conflict p
       JOIN public.collection_jobs j ON j.batch_id=p.bid AND j.slot>=0 AND j.slot<p.issued
       JOIN public.collection_selected_slots s ON (s.batch_id,s.slot)=(p.bid,j.slot)
       JOIN public.collection_calls c ON c.job_id=j.job_id AND c.request_id='eval-0'
       JOIN public.collection_call_receipts r ON (r.job_id,r.request_id)=(c.job_id,c.request_id)
       JOIN public.collection_vault_dispatches d ON (d.job_id,d.request_id)=(c.job_id,c.request_id)
      WHERE j.attempt=1 AND j.mode='live' AND j.harness_commit=source_commit
        AND j.scenario_id=p.prefix||'-s'||(j.slot+1) AND j.model=p.mdl AND j.budget_microusd=p.cap
        AND j.finished_at IS NOT NULL AND j.reward_rate_bps=13000 AND j.deepline_key_id IS NULL
        AND c.provider='openrouter' AND c.key_id=j.openrouter_key_id AND c.reserved_microusd BETWEEN 1 AND p.cap
        AND length(d.receipt->>'signature')>0 AND length(d.receipt->>'public_key')>0
        AND d.receipt#>>'{document,boot_id}'=d.boot::text
        AND d.receipt#>>'{document,standing_job}'=j.job_id::text
        AND d.receipt#>>'{document,standing_request}'=c.request_id
        AND d.receipt#>>'{document,provider}'=c.provider AND d.receipt#>>'{document,outcome}'='response'
        AND d.receipt#>>'{document,request_sha256}'=c.request_hash
        AND d.receipt#>>'{document,response_sha256}'=r.response_hash
        AND d.receipt#>>'{document,response_status}'=r.http_status::text
        AND CASE WHEN (p.prefix='CDF01' AND j.slot IN (6,7)) OR (p.bid=wave AND j.slot IN (7,8,9,12)) THEN
             r.http_status=429 AND r.cost_microusd IS NULL
             AND j.status IN ('failed','rejected') AND j.price_microusd=0
            ELSE r.http_status=200 AND r.cost_microusd BETWEEN 1 AND c.reserved_microusd
             AND j.status='accepted' AND j.artifact_sha256 IS NOT NULL
             AND public.collection_verified_generator_bill_v1(j.job_id)
                 =jsonb_build_object('calls',1,'cost_microusd',r.cost_microusd)
             AND j.price_microusd=public.collection_pool_target_v1(j.job_id)
            END)<>501
  THEN RAISE EXCEPTION '570 signed deliveries or original unpriced refusals differ'; END IF;

  DELETE FROM public.collection_selected_slots s
   WHERE s.batch_id=wave AND s.slot BETWEEN 13 AND 19 AND s.work_rank=0 AND s.draw_cap=3000
     AND NOT EXISTS (SELECT FROM public.collection_jobs j WHERE (j.batch_id,j.slot)=(s.batch_id,s.slot));
  GET DIAGNOSTICS removed=ROW_COUNT;
  UPDATE arena_ops.approved_scopes SET enabled=false WHERE scope_sha256=ANY(closing) AND enabled;
  GET DIAGNOSTICS changed=ROW_COUNT;
  IF removed<>(CASE WHEN active=109 THEN 7 ELSE 0 END) OR changed<>active
     OR (SELECT count(*) FROM arena_ops.approved_scopes WHERE purpose LIKE study||' %' AND enabled)<>50
     OR (SELECT count(*) FROM public.collection_selected_slots WHERE batch_id=ANY(ids))<>501
     OR EXISTS (SELECT FROM public.collection_selected_slots s WHERE s.batch_id=ANY(ids)
                 AND NOT EXISTS (SELECT FROM public.collection_jobs j WHERE (j.batch_id,j.slot)=(s.batch_id,s.slot)))
  THEN RAISE EXCEPTION '570 must withdraw seven unused draws and close 109 grants'; END IF;
END $withdraw$;
COMMIT;
