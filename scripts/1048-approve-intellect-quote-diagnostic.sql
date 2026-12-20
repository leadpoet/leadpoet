-- Poet-26B card 137: admit only the previously unselected I03326/I04326 canaries.
-- Keep both tails disabled for signed canary review. I05326 remains enabled as before;
-- I06326's paid length failure still blocks its original remainder.
-- No roster, batch, job, selection, route, cap, funding or reward change.
BEGIN;
SET LOCAL search_path=pg_catalog;
SET LOCAL lock_timeout='5s';
SET LOCAL statement_timeout='60s';
SELECT pg_advisory_xact_lock(hashtextextended('lab-arena-claim-control',0));
SELECT pg_advisory_xact_lock(hashtextextended('collection_claim:finney:71',0));

DO $release$
DECLARE
  -- Prefix, original batch, slots 0-1 receipt, slots 2-9 receipt.
  target_rows constant text[][] := ARRAY[
    ['I03326','pool-61c9596559c1dda3276b48727f4dc5fa9ee84793fcbee377efa3cfcb78b0a2e9',
     '40ca013b280b64d1562e1275c75f8f0182c27590214183432eb247f1df147c4c',
     'dbec56b503de3958c8f429ed8ac0e1b41b01f1fca2494e028a95d4a981968cd8'],
    ['I04326','pool-4823f62d6ba1b40613d22ba70f5e5cb3b33d8c65db0ad7f1a66b1a1580079cfb',
     'f4c22f5fd088a26aa0cc55e7a1b64d88b29490d8761301b59de644c0597e47bd',
     '22d76cf8a7b37efb2188fb2e1816f1413a793bc57d9596c6375d83b2557a2c1d']
  ];
  -- Exact previously observed, signed canary receipt pairs. I06326 slot 0
  -- was a paid length failure and must remain blocked by the unchanged gate.
  predecessor_rows constant text[][] := ARRAY[
    ['I00326','pool-114c5e89f3ad997eaa266c66e8650fe19d0ff485a2632120d234982a7999f33a',
     '411c10789b5f096dcb82482b12b7766de1d6d1ef8dee3abc7e62a8c14556f275'],
    ['I05326','pool-5d7746d76d0aa14f5259c12bf35c7a44689cf1d5c8165d7ff630f777a234ebb4',
     '7bc794663fd9f1da64b2e0aef3f0d7303e4d275e11665909c8070d1fc8c561ff'],
    ['I06326','pool-bf551b1eb5370c6a3f2b636ecc33136aa5e386d7d23232b6c09d786e10f24591',
     '203e46d6bd4432b47bc94164fed124f1cc2131497c913ac03890398d3484e6ec']
  ];
  v_model constant text := 'prime-intellect/intellect-4';
  v_route constant text := 'primeintellect/mxfp8';
  v_source constant text := '23a0d71f0c4a70909e9f1096a3dff54cbb32eeb9';
  v_terms constant text := 'sha256:1655fcba4ba721aa1559c073e1430853450b1771ebf2dea7c74c5a74c4768df1';
  registered constant text := 'SN71 base-skill INTELLECT-4 %';
  original_prefix constant text := '^I(0[0-9]|1[0-4])326$';
  target_batches text[];
  idx integer;
  signed_jobs integer;
  signed_digest text;
  changed integer;
BEGIN
  IF to_regclass('arena_ops.approved_scopes') IS NULL
     OR to_regclass('arena_ops.priority_audit') IS NULL
     OR to_regclass('public.collection_selected_slots') IS NULL
     OR to_regclass('public.collection_jobs') IS NULL
     OR to_regclass('public.collection_vault_dispatches') IS NULL
     OR to_regclass('public.collection_calls') IS NULL
     OR to_regclass('public.collection_call_receipts') IS NULL
     OR to_regprocedure('public.collection_evaluation_canary_complete_v1(text)') IS NULL
     OR to_regprocedure('public.collection_verified_generator_bill_v1(uuid)') IS NULL
  THEN RAISE EXCEPTION 'migration 1048 requires the evaluation and queue gates'; END IF;

  -- Lock every INTELLECT-4 receipt and require exactly the state left by 1032/1033.
  PERFORM 1 FROM arena_ops.approved_scopes
   WHERE purpose LIKE registered AND split_part(purpose,' ',4) ~ original_prefix
   ORDER BY scope_sha256 FOR UPDATE;
  IF (SELECT count(*) FROM arena_ops.approved_scopes
       WHERE purpose LIKE registered AND split_part(purpose,' ',4) ~ original_prefix)<>30
     OR (SELECT count(*) FROM arena_ops.approved_scopes
          WHERE purpose LIKE registered AND split_part(purpose,' ',4) ~ original_prefix AND enabled)<>26
  THEN RAISE EXCEPTION 'migration 1048 requires the exact 1027/1032/1033 INTELLECT-4 scope set'; END IF;

  IF (SELECT array_agg(split_part(purpose,' ',4) ORDER BY purpose COLLATE "C")
        FROM arena_ops.approved_scopes
       WHERE purpose LIKE registered AND split_part(purpose,' ',4) ~ original_prefix AND enabled)
     IS DISTINCT FROM ARRAY[
      'I00326','I00326','I01326','I01326','I02326','I02326','I05326','I05326','I06326','I06326',
      'I07326','I07326','I08326','I08326','I09326','I09326','I10326','I10326','I11326','I11326',
      'I12326','I12326','I13326','I13326','I14326','I14326']::text[]
  THEN RAISE EXCEPTION 'migration 1048 found unexpected enabled INTELLECT-4 windows'; END IF;

  SELECT array_agg(target_rows[s.n][2] ORDER BY s.n) INTO target_batches
    FROM generate_subscripts(target_rows,1) AS s(n);

  -- Pin the two original target batches, route and immutable ten-slot manifests.
  IF (SELECT count(*) FROM public.collection_evaluation_rosters
       WHERE batch_id=ANY(target_batches))<>2
     OR (SELECT count(*) FROM public.collection_batches WHERE batch_id=ANY(target_batches))<>2
     OR EXISTS (
       SELECT FROM generate_subscripts(target_rows,1) AS s(n)
       WHERE NOT EXISTS (
          SELECT FROM public.collection_evaluation_rosters e
           WHERE e.batch_id=target_rows[s.n][2] AND e.namespace='evaluation'
             AND e.purpose='evaluation_chat_v1'
             AND e.route_map=jsonb_build_object(v_model,v_route)
             AND e.slot_caps=jsonb_build_object(v_model,20000)
             AND e.canary_slots=ARRAY[0,1] AND e.max_unique_requests=64
        ) OR NOT EXISTS (
          SELECT FROM public.collection_batches b
           WHERE b.batch_id=target_rows[s.n][2] AND b.mode='live'
             AND b.harness_commit=v_source
             AND b.scenario_ids=(SELECT jsonb_agg(format('%s-s%s',target_rows[s.n][1],slot) ORDER BY slot)
                                   FROM generate_series(1,10) AS slots(slot))
             AND b.models=(SELECT jsonb_agg(v_model ORDER BY slot)
                             FROM generate_series(1,10) AS slots(slot))
             AND b.prices=jsonb_build_object(v_model,0)
             AND b.budgets=jsonb_build_object(v_model,20000)
             AND b.experiment_terms_hash=v_terms
        )
     ) THEN RAISE EXCEPTION 'migration 1048 requires the exact I03326 and I04326 registered batches'; END IF;

  -- The four new receipts must still be disabled, exact and unused.
  IF EXISTS (
       SELECT FROM generate_subscripts(target_rows,1) AS s(n)
        WHERE NOT EXISTS (
          SELECT FROM arena_ops.approved_scopes a
           WHERE a.scope_sha256=target_rows[s.n][3]
             AND (a.purpose,a.slot_count,a.max_spend_microusd,a.enabled)=
                 (format('SN71 base-skill INTELLECT-4 %s %s canary, slots 0-1',
                         target_rows[s.n][1],substr(target_rows[s.n][2],6,8)),2,40000,false)
        ) OR NOT EXISTS (
          SELECT FROM arena_ops.approved_scopes a
           WHERE a.scope_sha256=target_rows[s.n][4]
             AND (a.purpose,a.slot_count,a.max_spend_microusd,a.enabled)=
                 (format('SN71 base-skill INTELLECT-4 %s %s remainder, slots 2-9',
                         target_rows[s.n][1],substr(target_rows[s.n][2],6,8)),8,160000,false)
        )
     ) OR EXISTS (
       SELECT FROM public.collection_selected_slots
        WHERE batch_id=ANY(target_batches)
     ) OR EXISTS (
       SELECT FROM public.collection_jobs WHERE batch_id=ANY(target_batches)
     ) OR EXISTS (
       SELECT FROM arena_ops.priority_audit
        WHERE applied AND scope_sha256=ANY(ARRAY[
          target_rows[1][3],target_rows[1][4],target_rows[2][3],target_rows[2][4]])
     ) THEN RAISE EXCEPTION 'migration 1048 requires four unused I03326/I04326 scopes'; END IF;

  -- Verify the signed predecessor receipt pairs before enabling more work.
  IF (SELECT count(*) FROM public.collection_jobs
       WHERE batch_id=ANY(ARRAY[predecessor_rows[1][2],predecessor_rows[2][2],predecessor_rows[3][2]])
         AND slot IN (0,1))<>6
     OR (SELECT count(*) FROM public.collection_vault_dispatches d
          JOIN public.collection_jobs j USING(job_id)
          WHERE j.batch_id=ANY(ARRAY[predecessor_rows[1][2],predecessor_rows[2][2],predecessor_rows[3][2]])
            AND j.slot IN (0,1))<>6
     OR EXISTS (
       SELECT FROM generate_subscripts(predecessor_rows,1) AS s(n)
        WHERE (SELECT count(*) FROM public.collection_jobs j
                WHERE j.batch_id=predecessor_rows[s.n][2] AND j.slot IN (0,1))<>2
           OR (SELECT count(*) FROM public.collection_calls c
                JOIN public.collection_jobs j USING(job_id)
                WHERE j.batch_id=predecessor_rows[s.n][2] AND j.slot IN (0,1))<>2
           OR (SELECT count(*) FROM public.collection_call_receipts r
                JOIN public.collection_jobs j USING(job_id)
                WHERE j.batch_id=predecessor_rows[s.n][2] AND j.slot IN (0,1))<>2
           OR (SELECT count(*) FROM public.collection_vault_dispatches d
                JOIN public.collection_jobs j USING(job_id)
                WHERE j.batch_id=predecessor_rows[s.n][2] AND j.slot IN (0,1)
                  AND d.request_id='eval-0')<>2
     ) THEN RAISE EXCEPTION 'migration 1048 requires exactly the six prior INTELLECT-4 canary jobs and receipts'; END IF;

  FOR idx IN 1..3 LOOP
    SELECT count(DISTINCT j.job_id),
           encode(sha256(convert_to(string_agg(encode(sha256(convert_to(d.receipt::text,'UTF8')),'hex'),','
                                                      ORDER BY j.slot),'UTF8')),'hex')
      INTO signed_jobs,signed_digest
      FROM public.collection_jobs j
      JOIN public.collection_vault_dispatches d ON d.job_id=j.job_id AND d.request_id='eval-0'
      JOIN public.collection_calls c ON (c.job_id,c.request_id)=(d.job_id,d.request_id)
      JOIN public.collection_call_receipts r ON (r.job_id,r.request_id)=(d.job_id,d.request_id)
     WHERE j.batch_id=predecessor_rows[idx][2] AND j.slot IN (0,1)
       AND d.receipt IS NOT NULL AND length(coalesce(d.receipt->>'signature',''))>0
       AND length(coalesce(d.receipt->>'public_key',''))>0
       AND d.receipt#>>'{document,standing_job}'=j.job_id::text
       AND d.receipt#>>'{document,standing_request}'=d.request_id
       AND d.receipt#>>'{document,provider}'=c.provider
       AND d.receipt#>>'{document,outcome}'='response'
       AND d.receipt#>>'{document,request_sha256}'=c.request_hash
       AND d.receipt#>>'{document,response_sha256}'=r.response_hash
       AND d.receipt#>>'{document,response_status}'=r.http_status::text
       AND d.receipt#>>'{document,generation_id}'=r.provider_id
       AND c.provider='openrouter' AND c.key_id=j.openrouter_key_id
       AND r.http_status=200 AND r.cost_microusd IS NOT NULL AND r.provider_id IS NOT NULL;
    IF signed_jobs<>2 OR signed_digest IS DISTINCT FROM predecessor_rows[idx][3] THEN
      RAISE EXCEPTION 'migration 1048 signed INTELLECT-4 canary receipt pair differs for %',
                      predecessor_rows[idx][1];
    END IF;
  END LOOP;

  IF EXISTS (
       SELECT FROM public.collection_jobs j
        WHERE j.batch_id=ANY(ARRAY[predecessor_rows[1][2],predecessor_rows[2][2]])
          AND j.slot IN (0,1)
          AND (j.status<>'accepted' OR j.finished_at IS NULL OR j.artifact_sha256 IS NULL
               OR j.quality IS DISTINCT FROM '{"training_status":"evaluation_only","payment_rule":"verified_actual_cost_v1"}'::jsonb
               OR j.model IS DISTINCT FROM v_model OR j.scenario_id IS DISTINCT FROM
                    (SELECT b.scenario_ids->>(j.slot::integer) FROM public.collection_batches b WHERE b.batch_id=j.batch_id)
               OR j.budget_microusd IS DISTINCT FROM 20000 OR j.deepline_key_id IS NOT NULL
               OR j.reward_rate_bps IS DISTINCT FROM 13000
               OR public.collection_verified_generator_bill_v1(j.job_id) IS NULL)
     ) OR NOT public.collection_evaluation_canary_complete_v1(predecessor_rows[1][2])
       OR NOT public.collection_evaluation_canary_complete_v1(predecessor_rows[2][2])
  THEN RAISE EXCEPTION 'migration 1048 requires accepted, settled I00326 and I05326 canaries'; END IF;

  -- Preserve the paid length failure exactly; do not alter or bypass the shared canary gate.
  IF NOT EXISTS (
       SELECT FROM public.collection_jobs j
        WHERE j.batch_id=predecessor_rows[3][2] AND j.slot=0 AND j.status='failed'
          AND j.finished_at IS NOT NULL AND j.artifact_sha256 IS NOT NULL
          AND (public.collection_verified_generator_bill_v1(j.job_id))->>'cost_microusd'='13424'
     ) OR NOT EXISTS (
       SELECT FROM public.collection_jobs j
        WHERE j.batch_id=predecessor_rows[3][2] AND j.slot=1 AND j.status='accepted'
          AND j.finished_at IS NOT NULL AND j.artifact_sha256 IS NOT NULL
          AND j.quality IS NOT DISTINCT FROM '{"training_status":"evaluation_only","payment_rule":"verified_actual_cost_v1"}'::jsonb
          AND public.collection_verified_generator_bill_v1(j.job_id) IS NOT NULL
     ) OR public.collection_evaluation_canary_complete_v1(predecessor_rows[3][2])
  THEN RAISE EXCEPTION 'migration 1048 requires the unchanged blocked I06326 canary'; END IF;

  -- Enable only the two canary receipts; the two 8-slot tails stay disabled.
  UPDATE arena_ops.approved_scopes a SET enabled=true
    FROM generate_subscripts(target_rows,1) AS s(n)
   WHERE NOT a.enabled AND (
     (a.scope_sha256=target_rows[s.n][3] AND a.slot_count=2 AND a.max_spend_microusd=40000
       AND a.purpose=format('SN71 base-skill INTELLECT-4 %s %s canary, slots 0-1',
                            target_rows[s.n][1],substr(target_rows[s.n][2],6,8)))
   );
  GET DIAGNOSTICS changed = ROW_COUNT;
  IF changed<>2
     OR (SELECT count(*) FROM arena_ops.approved_scopes
          WHERE enabled AND scope_sha256=ANY(ARRAY[
            target_rows[1][3],target_rows[2][3]]))<>2
     OR EXISTS (SELECT FROM arena_ops.approved_scopes
                 WHERE enabled AND scope_sha256=ANY(ARRAY[target_rows[1][4],target_rows[2][4]]))
     OR (SELECT count(*) FROM arena_ops.approved_scopes
          WHERE purpose LIKE registered AND split_part(purpose,' ',4) ~ original_prefix AND enabled)<>28
  THEN RAISE EXCEPTION 'migration 1048 did not enable exactly two I03326/I04326 canaries'; END IF;
END $release$;
COMMIT;
