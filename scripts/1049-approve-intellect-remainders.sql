-- Card 188. Release only the two independently reviewed remainders.
-- No batch, job, selection, route, cap, funding or reward change.
BEGIN;
SET LOCAL search_path=pg_catalog;
SET LOCAL lock_timeout='5s';
SET LOCAL statement_timeout='60s';
SELECT pg_advisory_xact_lock(hashtextextended('lab-arena-claim-control',0));
SELECT pg_advisory_xact_lock(hashtextextended('collection_claim:finney:71',0));

DO $release$
DECLARE
  v_batch text;
  v_canary_scope text;
  v_remainder_scope text;
  v_receipt_digest text;
  v_prefix text;
  v_count integer;
  v_label text;
  registered text;
  v_model constant text := 'prime-intellect/intellect-4';
  v_route constant text := 'primeintellect/mxfp8';
  v_source constant text := '23a0d71f0c4a70909e9f1096a3dff54cbb32eeb9';
  v_terms constant text := 'sha256:1655fcba4ba721aa1559c073e1430853450b1771ebf2dea7c74c5a74c4768df1';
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
  THEN RAISE EXCEPTION 'migration 1049 requires the evaluation and queue gates'; END IF;


  FOR v_prefix,v_count,v_batch,v_canary_scope,v_remainder_scope,v_receipt_digest IN
    SELECT * FROM (VALUES
      ('I15326',18,'pool-c30cf84a00c16aaa1935ffc8557671f51994cf47bc607e18016230dac1031505',
       '35c03ba6a93740e41cebae9a3350709b2d3b10e63470ad2aeb174d4d40a943df',
       '7ed461228aa3092ffb1438bbbe9b335da09054cbc3f09d0086bc64ab8a4b26b2',
       '88c47c8f29f7a67619dc9659e20ce1dc15e7aa0b9dd4bd273deb18ad7dfe5cf4'),
      ('I04326',10,'pool-4823f62d6ba1b40613d22ba70f5e5cb3b33d8c65db0ad7f1a66b1a1580079cfb',
       'f4c22f5fd088a26aa0cc55e7a1b64d88b29490d8761301b59de644c0597e47bd',
       '22d76cf8a7b37efb2188fb2e1816f1413a793bc57d9596c6375d83b2557a2c1d',
       'ae042de43739dbe9f03cd0231c5baff8496741e2c33ba2edf44e0666cd45938e')
    ) AS verified(prefix,n,batch,opening,remainder,receipt)
  LOOP
    registered := 'SN71 base-skill INTELLECT-4 '||v_prefix||' %';
    v_label := format('SN71 base-skill INTELLECT-4 %s %s',v_prefix,substr(v_batch,6,8));
    PERFORM 1 FROM arena_ops.approved_scopes
     WHERE purpose LIKE registered ORDER BY scope_sha256 FOR UPDATE;
    IF (SELECT count(*) FROM arena_ops.approved_scopes WHERE purpose LIKE registered)<>2
       OR (SELECT count(*) FROM arena_ops.approved_scopes
            WHERE purpose LIKE registered AND enabled)<>1
       OR NOT EXISTS (
         SELECT FROM arena_ops.approved_scopes a
          WHERE a.scope_sha256=v_canary_scope
            AND (a.purpose,a.slot_count,a.max_spend_microusd,a.enabled)=
                (v_label||' canary, slots 0-1',2,40000,true)
       ) OR NOT EXISTS (
         SELECT FROM arena_ops.approved_scopes a
          WHERE a.scope_sha256=v_remainder_scope
            AND (a.purpose,a.slot_count,a.max_spend_microusd,a.enabled)=
                (v_label||' remainder, slots 2-'||(v_count-1),v_count-2,(v_count-2)*20000,false)
       ) THEN RAISE EXCEPTION 'migration 1049 requires the exact registered scopes'; END IF;

    -- Pin the existing immutable batch and evaluation route before releasing its tail.
    IF (SELECT count(*) FROM public.collection_evaluation_rosters WHERE batch_id=v_batch)<>1
       OR (SELECT count(*) FROM public.collection_batches WHERE batch_id=v_batch)<>1
       OR NOT EXISTS (
         SELECT FROM public.collection_evaluation_rosters e
          WHERE e.batch_id=v_batch AND e.namespace='evaluation'
            AND e.purpose='evaluation_chat_v1'
            AND e.route_map=jsonb_build_object(v_model,v_route)
            AND e.slot_caps=jsonb_build_object(v_model,20000)
            AND e.canary_slots=ARRAY[0,1] AND e.max_unique_requests=64
       ) OR NOT EXISTS (
         SELECT FROM public.collection_batches b
          WHERE b.batch_id=v_batch AND b.mode='live' AND b.harness_commit=v_source
            AND b.scenario_ids=(SELECT jsonb_agg(format('%s-s%s',v_prefix,slot) ORDER BY slot)
                                  FROM generate_series(1,v_count) AS slots(slot))
            AND b.models=(SELECT jsonb_agg(v_model ORDER BY slot)
                            FROM generate_series(1,v_count) AS slots(slot))
            AND b.prices=jsonb_build_object(v_model,0)
            AND b.budgets=jsonb_build_object(v_model,20000)
            AND b.experiment_terms_hash=v_terms
       ) THEN RAISE EXCEPTION 'migration 1049 requires the exact registered registered batch'; END IF;

    -- The only prior activity may be the two exact opening selections and audit.
    IF (SELECT count(*) FROM public.collection_selected_slots WHERE batch_id=v_batch)<>2
       OR (SELECT count(DISTINCT slot) FROM public.collection_selected_slots WHERE batch_id=v_batch)<>2
       OR EXISTS (SELECT FROM public.collection_selected_slots
                   WHERE batch_id=v_batch AND (slot NOT IN (0,1) OR work_rank<>0 OR draw_cap<>20000))
       OR (SELECT count(*) FROM arena_ops.priority_audit WHERE scope_sha256=v_canary_scope)<>1
       OR NOT EXISTS (
         SELECT FROM arena_ops.priority_audit a
          WHERE a.scope_sha256=v_canary_scope AND a.applied
            AND a.slot_count=2 AND a.changed_count=2 AND a.action_counts='{"add":2}'::jsonb
       ) OR EXISTS (
         SELECT FROM arena_ops.priority_audit WHERE scope_sha256=v_remainder_scope
       ) THEN RAISE EXCEPTION 'migration 1049 requires only the registered opening pair selected'; END IF;

    -- Pin exactly two accepted, completed, evaluation-only jobs and settled bills.
    IF (SELECT count(*) FROM public.collection_jobs WHERE batch_id=v_batch)<>2
       OR (SELECT count(*) FROM public.collection_vault_dispatches d
            JOIN public.collection_jobs j USING(job_id) WHERE j.batch_id=v_batch)<>2
       OR (SELECT count(*) FROM public.collection_calls c
            JOIN public.collection_jobs j USING(job_id) WHERE j.batch_id=v_batch)<>2
       OR (SELECT count(*) FROM public.collection_call_receipts r
            JOIN public.collection_jobs j USING(job_id) WHERE j.batch_id=v_batch)<>2
       OR EXISTS (
         SELECT FROM public.collection_jobs j
          WHERE j.batch_id=v_batch
            AND (j.slot NOT IN (0,1) OR j.attempt IS DISTINCT FROM 1
                 OR j.status<>'accepted' OR j.finished_at IS NULL OR j.artifact_sha256 IS NULL
                 OR j.quality IS DISTINCT FROM '{"training_status":"evaluation_only","payment_rule":"verified_actual_cost_v1"}'::jsonb
                 OR j.model IS DISTINCT FROM v_model
                 OR j.scenario_id IS DISTINCT FROM
                      (SELECT b.scenario_ids->>(j.slot::integer)
                         FROM public.collection_batches b WHERE b.batch_id=j.batch_id)
                 OR j.budget_microusd IS DISTINCT FROM 20000 OR j.deepline_key_id IS NOT NULL
                 OR j.reward_rate_bps IS DISTINCT FROM 13000
                 OR public.collection_verified_generator_bill_v1(j.job_id) IS NULL)
       ) OR NOT public.collection_evaluation_canary_complete_v1(v_batch)
    THEN RAISE EXCEPTION 'migration 1049 requires exactly two accepted and settled registered canaries'; END IF;

    -- Bind both ordered signed receipts to their recorded calls and responses.
    SELECT count(DISTINCT j.job_id),
           encode(sha256(convert_to(string_agg(encode(sha256(convert_to(d.receipt::text,'UTF8')),'hex'),','
                                                      ORDER BY j.slot),'UTF8')),'hex')
      INTO signed_jobs,signed_digest
      FROM public.collection_jobs j
      JOIN public.collection_vault_dispatches d ON d.job_id=j.job_id AND d.request_id='eval-0'
      JOIN public.collection_calls c ON (c.job_id,c.request_id)=(d.job_id,d.request_id)
      JOIN public.collection_call_receipts r ON (r.job_id,r.request_id)=(d.job_id,d.request_id)
     WHERE j.batch_id=v_batch AND j.slot IN (0,1)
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
    IF signed_jobs<>2 OR signed_digest IS DISTINCT FROM v_receipt_digest THEN
      RAISE EXCEPTION 'migration 1049 signed registered canary receipt pair differs from the verified digest';
    END IF;

    -- Enable only the exact remainder; all shared release gates remain intact.
    UPDATE arena_ops.approved_scopes a SET enabled=true
     WHERE NOT a.enabled AND a.scope_sha256=v_remainder_scope
       AND (a.purpose,a.slot_count,a.max_spend_microusd)=
           (v_label||' remainder, slots 2-'||(v_count-1),v_count-2,(v_count-2)*20000);
    GET DIAGNOSTICS changed = ROW_COUNT;
    IF changed<>1
       OR (SELECT count(*) FROM arena_ops.approved_scopes
            WHERE enabled AND scope_sha256=v_remainder_scope)<>1
       OR (SELECT count(*) FROM arena_ops.approved_scopes
            WHERE purpose LIKE registered AND enabled)<>2
    THEN RAISE EXCEPTION 'migration 1049 did not enable only the registered remainder'; END IF;
  END LOOP;
END $release$;
COMMIT;
