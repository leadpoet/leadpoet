-- Card #468. Activation-only for the three history-bound recovery groups.
-- Requires all 27 first-turn recovery jobs accepted and billing verified.
BEGIN;
SET LOCAL search_path=pg_catalog;
SET LOCAL lock_timeout='5s';
SET LOCAL statement_timeout='60s';
SELECT pg_advisory_xact_lock(hashtextextended('lab-arena-claim-control',0));
SELECT pg_advisory_xact_lock(hashtextextended('collection_claim:finney:71',0));

DO $release$
DECLARE
  history_ids constant text[] := ARRAY[
    'pool-8300e75e24f9c71c7256bc10af6640dd1f159a554bdede594cdff6ecd26a5f54',
    'pool-1d1de44dd079e6397bfc8904dd1bb338ff9fb4fe73692e0f0b4498e92ee6042b',
    'pool-b68b33c35acf5ef4be1849ae9b34232b380c36e82e9ae3ebcae0cb6748d96210'];
  target_scopes text[];
  enabled_now integer;
  changed integer;
  fn regprocedure;
  body text;
BEGIN
  -- The five earlier tail groups and three openings must be in the expected state.
  WITH expected(purpose,slot_count,max_spend_microusd) AS (VALUES
    ('Sales 1000 recovery32 disabled group 3 opening',2,7210::bigint),
    ('Sales 1000 recovery32 disabled group 8 opening',2,242322::bigint),
    ('Sales 1000 recovery32 disabled group 10 opening',2,6582::bigint),
    ('Sales 1000 recovery32 disabled group 1 tail',2,104450::bigint),
    ('Sales 1000 recovery32 disabled group 4 tail',4,14420::bigint),
    ('Sales 1000 recovery32 disabled group 5 tail',10,15830::bigint),
    ('Sales 1000 recovery32 disabled group 6 tail',4,5956::bigint),
    ('Sales 1000 recovery32 disabled group 9 tail',1,121161::bigint))
  SELECT array_agg(a.scope_sha256 ORDER BY a.purpose) INTO target_scopes
    FROM arena_ops.approved_scopes a JOIN expected e USING(purpose,slot_count,max_spend_microusd);
  IF cardinality(target_scopes) IS DISTINCT FROM 8
     OR (SELECT count(*) FROM arena_ops.approved_scopes WHERE purpose LIKE 'Sales 1000 recovery32 disabled group %')<>11
     OR (SELECT count(*) FROM arena_ops.approved_scopes WHERE scope_sha256=ANY(target_scopes) AND enabled)<>8
     OR (SELECT sum(slot_count) FROM arena_ops.approved_scopes WHERE scope_sha256=ANY(target_scopes))<>27
     OR (SELECT sum(max_spend_microusd) FROM arena_ops.approved_scopes WHERE scope_sha256=ANY(target_scopes))<>517931
     OR (SELECT count(*) FROM arena_ops.approved_scopes
          WHERE (purpose='Sales 1000 recovery32 disabled group 2 tail' AND slot_count=1 AND max_spend_microusd=97137)
             OR (purpose='Sales 1000 recovery32 disabled group 7 tail' AND slot_count=3 AND max_spend_microusd=84603)
             OR (purpose='Sales 1000 recovery32 disabled group 11 tail' AND slot_count=1 AND max_spend_microusd=36557))<>3
     OR EXISTS (SELECT FROM arena_ops.priority_audit a JOIN arena_ops.approved_scopes s USING(scope_sha256)
                 WHERE s.purpose IN ('Sales 1000 recovery32 disabled group 2 tail',
                                     'Sales 1000 recovery32 disabled group 7 tail',
                                     'Sales 1000 recovery32 disabled group 11 tail'))
     OR (SELECT count(*) FROM public.collection_evaluation_recovery_links)<>32
     OR (SELECT count(*) FROM public.collection_evaluation_recovery_links WHERE first_recovery_turn=0)<>27
     OR (SELECT count(*) FROM public.collection_evaluation_recovery_links
           WHERE batch_id=ANY(history_ids) AND first_recovery_turn IN (1,3) AND parent_attempt=1)<>5
     OR EXISTS (SELECT FROM public.collection_selected_slots WHERE batch_id=ANY(history_ids))
     OR EXISTS (SELECT FROM public.collection_jobs WHERE batch_id=ANY(history_ids))
     OR coalesce(strpos(pg_get_expr((SELECT conbin FROM pg_constraint
                              WHERE conrelid='public.collection_jobs'::regclass
                                AND conname='collection_synthetic_key_scope'),
                            'public.collection_jobs'::regclass),history_ids[1]),0)=0
     OR coalesce(strpos(pg_get_expr((SELECT conbin FROM pg_constraint
                              WHERE conrelid='public.collection_jobs'::regclass
                                AND conname='collection_synthetic_key_scope'),
                            'public.collection_jobs'::regclass),history_ids[2]),0)=0
     OR coalesce(strpos(pg_get_expr((SELECT conbin FROM pg_constraint
                              WHERE conrelid='public.collection_jobs'::regclass
                                AND conname='collection_synthetic_key_scope'),
                            'public.collection_jobs'::regclass),history_ids[3]),0)=0
  THEN RAISE EXCEPTION '1112 history scopes or prior work differ from the exact release'; END IF;

  -- Each first-turn recovery assignment must be accepted with a signed verified bill.
  IF (SELECT count(*) FROM public.collection_jobs j
       JOIN public.collection_evaluation_recovery_links l ON j.batch_id=l.batch_id AND j.slot=l.slot
      WHERE l.first_recovery_turn=0 AND l.parent_attempt=1)<>27
     OR (SELECT count(*) FROM public.collection_evaluation_recovery_links l
       JOIN public.collection_jobs j ON j.batch_id=l.batch_id AND j.slot=l.slot
      WHERE l.first_recovery_turn=0 AND l.parent_attempt=1
        AND j.attempt=1 AND j.status='accepted' AND j.finished_at IS NOT NULL
        AND j.artifact_sha256 IS NOT NULL
        AND public.collection_verified_generator_bill_v1(j.job_id) IS NOT NULL)<>27
     OR public.collection_evaluation_canary_complete_v1('pool-940634e5196116921625d2618760ca0209d4a1434d198db0cc913e9849a54966') IS NOT TRUE
     OR public.collection_evaluation_canary_complete_v1('pool-49c8d0d6909eac686107271e2d6577beae7e071c4c27d342941d2ef027b79609') IS NOT TRUE
     OR public.collection_evaluation_canary_complete_v1('pool-8a7189834851fcb6d409c6a1add1810aa91f4a0d2849ca5c0bf4f5aa1885b246') IS NOT TRUE
     OR public.collection_evaluation_canary_complete_v1('pool-54b5fed92d9ec393daee7ae240f66cb5fe754a8175c3b48d25ac706aa4cc4635') IS NOT TRUE
     OR public.collection_evaluation_canary_complete_v1('pool-72b41e597cb569bf5589677cfea6bac91cddbaf236aa48c974b44cbf7fd9d9b8') IS NOT TRUE
     OR public.collection_evaluation_canary_complete_v1('pool-01a4b21f7e0807e03b1952b754e342af66b8f4c8527662e6c1e0fce5a4712b29') IS NOT TRUE
  THEN RAISE EXCEPTION '1112 requires all 27 accepted, billed first-turn jobs and six completed canaries'; END IF;

  -- 1111 has already added these IDs to the five native generic allowlists.
  FOR fn,body IN
    SELECT targets.proc,pg_get_functiondef(targets.proc)
      FROM (VALUES
        ('public.collection_governed_claim_v1(uuid,text,text,text,text,jsonb,jsonb,jsonb,jsonb,text,text,bigint,jsonb)'::regprocedure),
        ('public.collection_verified_generator_bill_v1(uuid)'::regprocedure),
        ('public.collection_reward_job_guard_v1()'::regprocedure),
        ('public.collection_evaluation_release_v1(text)'::regprocedure),
        ('public.collection_held_evaluation_draws_v1()'::regprocedure),
        ('public.collection_evaluation_job_guard_v1()'::regprocedure),
        ('public.collection_consume_evaluation_request_v1(uuid,text,text,text,text,text,text,text,bigint,uuid,text,text,text,text)'::regprocedure)
      ) targets(proc)
  LOOP
    IF EXISTS (SELECT FROM unnest(history_ids) h WHERE strpos(body,h)=0) THEN
      RAISE EXCEPTION '1112 history guard or generic allowlist missing in %',fn;
    END IF;
    IF fn::text LIKE '%collection_governed_claim_v1(%' AND strpos(body,'sales_recovery_link')=0 THEN
      RAISE EXCEPTION '1112 history claim proof is missing';
    END IF;
  END LOOP;

  SELECT array_agg(scope.scope_sha256 ORDER BY scope.purpose) INTO target_scopes
    FROM (VALUES
      ('8b60d0aa493190c20cfe2cfe62bb1ab2820e0041dd0641099cd4e835e6e5a5b1',2,1,97137),
      ('d25c4800bef41aede0d2b426f4295d58a9d06b4e19fa25534cb1178d2b7ea022',7,3,84603),
      ('74bb9731b0d7d61f97b20c050244eca580f4715ccc6250b71475a1dad832c289',11,1,36557)) expected(key,n,slots,cap)
         JOIN arena_ops.approved_scopes scope ON scope.scope_sha256=expected.key
        WHERE scope.slot_count=expected.slots AND scope.max_spend_microusd=expected.cap
          AND scope.purpose=format('Sales 1000 recovery32 disabled group %s tail',expected.n);
  IF cardinality(target_scopes) IS DISTINCT FROM 3 THEN
    RAISE EXCEPTION '1112 unexpected history scope';
  END IF;
  SELECT count(*) INTO enabled_now FROM arena_ops.approved_scopes
   WHERE scope_sha256=ANY(target_scopes) AND enabled;
  IF enabled_now NOT IN (0,3) THEN RAISE EXCEPTION '1112 partially enabled history scopes'; END IF;
  UPDATE arena_ops.approved_scopes SET enabled=true
   WHERE scope_sha256=ANY(target_scopes) AND NOT enabled;
  GET DIAGNOSTICS changed=ROW_COUNT;
  IF changed NOT IN (0,3) THEN RAISE EXCEPTION '1112 partial history scope activation'; END IF;
END
$release$;
COMMIT;
