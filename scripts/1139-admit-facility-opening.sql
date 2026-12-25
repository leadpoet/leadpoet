-- Poet 304. Admit only the exact fictional roster in 1088. Preserve the
-- disabled eight. The first two still require native operator selection.
BEGIN;
SET LOCAL search_path=pg_catalog;
SET LOCAL lock_timeout='5s';
SET LOCAL statement_timeout='60s';
SELECT pg_advisory_xact_lock(hashtextextended('lab-arena-claim-control',0));
SELECT pg_advisory_xact_lock(hashtextextended('collection_refill:finney:71',0));
SELECT pg_advisory_xact_lock(hashtextextended('collection_claim:finney:71',0));

CREATE TEMP TABLE eval_1139_acl ON COMMIT DROP AS
 SELECT nspacl,has_schema_privilege('lab_arena_owner','public','CREATE') AS had_create
 FROM pg_namespace WHERE nspname='public';
GRANT CREATE ON SCHEMA public TO lab_arena_owner;

DO $register$
DECLARE
  bid constant text := 'pool-4ff3deabe428c51f3b694b9f7f26a6d4f8f02f3ed582a1d55baf8dc0432bb7b5';
  pins constant text[] := ARRAY[
    'cf2f46a726c96821c696a6f4933ddc3f355a1d88e48be204ceaf620cca83a8ba',
    '64a190f95992bd84f15f2ee09593b6ffaa390733859fb159449bc2614c82c6fc'];
  source_commit constant text := '502aa1c6b476134180a5a5c97ecf6bdbf0ed6293';
  terms constant text := 'sha256:1655fcba4ba721aa1559c073e1430853450b1771ebf2dea7c74c5a74c4768df1';
  model_id constant text := 'thinkingmachines/inkling-2-mini';
  routes constant jsonb := jsonb_build_object(model_id,'primeintellect/flex');
  caps constant jsonb := jsonb_build_object(model_id,5000);
  prices_map constant jsonb := jsonb_build_object(model_id,0);
  scenarios jsonb;
  models_list jsonb;
  last_pin constant text := quote_literal('pool-cb457c8d89772280eab9f0ba5cba098e49311a2e4903a986f429dfa55715161d');
  mini_gate constant text := format('(p_model=%L AND p_route=%L AND j.batch_id NOT IN (',model_id,'primeintellect/flex');
  names constant text[] := ARRAY[bid];
  suffix constant text := quote_literal(bid);
  sizes constant text := format(' WHEN b.batch_id=%L THEN total<>10',bid);
  depths constant text := format(' WHEN b.batch_id=%L THEN 1',bid);
  predicates constant text := format($check$
      OR (batch_id=%L AND slot BETWEEN 0 AND 9 AND model=%L AND mode='live' AND attempt=1
          AND scenario_id='F01304-s'||(slot+1)::text AND budget_microusd=5000
          AND deepline_key_id IS NULL AND reward_rate_bps IS NOT DISTINCT FROM 13000)$check$,
          bid,model_id);
  fn regprocedure; expected integer; registered integer;
  body text; attrs jsonb; patched text; anchor text; revised text;
  before_size constant text := ' WHEN b.batch_id='||last_pin||' THEN total<>20';
  before_depth constant text := ' WHEN b.batch_id='||last_pin||' THEN 1';
BEGIN
  SELECT jsonb_agg('F01304-s'||i::text ORDER BY i), jsonb_agg(model_id ORDER BY i)
    INTO scenarios,models_list FROM generate_series(1,10) AS slots(i);

  IF NOT EXISTS (
    SELECT FROM public.collection_evaluation_rosters e JOIN public.collection_batches b USING(batch_id)
    WHERE b.batch_id=bid
      AND (e.namespace,e.purpose,e.route_map,e.slot_caps,e.canary_slots,e.max_unique_requests)
        = ('evaluation','evaluation_chat_v1',routes,caps,ARRAY[0,1],64)
      AND (b.mode,b.harness_commit,b.scenario_ids,b.models,b.prices,b.budgets,b.experiment_terms_hash)
        = ('live',source_commit,scenarios,models_list,prices_map,caps,terms)
  ) THEN RAISE EXCEPTION 'facility roster conflict'; END IF;

  PERFORM 1 FROM arena_ops.approved_scopes WHERE scope_sha256=ANY(pins)
    ORDER BY scope_sha256 FOR UPDATE;
  IF (SELECT count(*) FROM arena_ops.approved_scopes WHERE purpose LIKE 'facility-source-f01304-%')<>2
     OR NOT EXISTS (SELECT FROM arena_ops.approved_scopes WHERE scope_sha256=pins[1]
        AND purpose='facility-source-f01304-window-1' AND slot_count=2 AND max_spend_microusd=10000)
     OR NOT EXISTS (SELECT FROM arena_ops.approved_scopes WHERE scope_sha256=pins[2] AND NOT enabled
        AND purpose='facility-source-f01304-window-2' AND slot_count=8 AND max_spend_microusd=40000)
     OR NOT EXISTS (SELECT FROM public.collection_selected_slots)
     OR EXISTS (SELECT FROM public.collection_selected_slots WHERE batch_id=bid)
     OR EXISTS (SELECT FROM public.collection_jobs WHERE batch_id=bid)
     OR EXISTS (SELECT FROM public.collection_standing_route_slots WHERE source_batch=bid OR successor_batch=bid)
     OR EXISTS (SELECT FROM arena_ops.priority_audit WHERE scope_sha256=ANY(pins))
     OR NOT EXISTS (SELECT FROM pg_proc p
       WHERE p.oid='arena_ops.prioritize_registered_draws(text,boolean)'::regprocedure
       AND encode(sha256(convert_to(p.prosrc,'UTF8')),'hex')='b6ed7e317025b210df07acc94c44ffdd52d2e2d29a00906c808a983ca48dd936')
  THEN RAISE EXCEPTION '304 scope or prior activity differs'; END IF;
  FOR fn,expected IN SELECT * FROM (VALUES
    ('public.collection_governed_claim_v1(uuid,text,text,text,text,jsonb,jsonb,jsonb,jsonb,text,text,bigint,jsonb)'::regprocedure,1),
    ('public.collection_verified_generator_bill_v1(uuid)'::regprocedure,1),
    ('public.collection_reward_job_guard_v1()'::regprocedure,2),
    ('public.collection_evaluation_release_v1(text)'::regprocedure,2),
    ('public.collection_held_evaluation_draws_v1()'::regprocedure,1),
    ('public.collection_evaluation_job_guard_v1()'::regprocedure,1),
    ('public.collection_consume_evaluation_request_v1(uuid,text,text,text,text,text,text,text,bigint,uuid,text,text,text,text)'::regprocedure,2),
    ('public.collection_dispatch_vault_reservation_v1(uuid,text,text,text,text,text,text,text,bigint,uuid)'::regprocedure,1)
  ) AS target(target_fn,n) LOOP
    SELECT pg_get_functiondef(p.oid),to_jsonb(p)-'prosrc' INTO STRICT body,attrs
      FROM pg_proc p WHERE p.oid=fn AND p.proowner='lab_arena_owner'::regrole;

    -- Add only these roster literals. Preserve the existing guards and all
    -- procedure attributes, including the security definer and execute ACL.
    IF fn IN ('public.collection_evaluation_job_guard_v1()'::regprocedure,
      'public.collection_consume_evaluation_request_v1(uuid,text,text,text,text,text,text,text,bigint,uuid,text,text,text,text)'::regprocedure)
    THEN
      anchor := before_size;
      revised := sizes||before_size;
      patched := CASE WHEN strpos(body,revised)>0 THEN body ELSE replace(body,anchor,revised) END;
      IF cardinality(string_to_array(patched,revised))<>2
      THEN RAISE EXCEPTION 'facility unexpected size guard'; END IF;
      IF expected=2 THEN
        anchor := before_depth||' ';
        revised := depths||anchor;
        IF strpos(patched,revised)=0 THEN patched := replace(patched,anchor,revised); END IF;
        IF cardinality(string_to_array(patched,revised))<>2
        THEN RAISE EXCEPTION 'facility unexpected depth guard'; END IF;
      END IF;
    ELSE
      IF fn='public.collection_dispatch_vault_reservation_v1(uuid,text,text,text,text,text,text,text,bigint,uuid)'::regprocedure THEN
        anchor := mini_gate;
        revised := mini_gate||suffix||',';
      ELSE
        anchor := last_pin;
        revised := suffix||','||last_pin;
      END IF;
      IF cardinality(string_to_array(body,anchor))<>expected+1
      THEN RAISE EXCEPTION 'facility admission predecessor differs in %',fn; END IF;
      IF strpos(body,revised)>0 THEN patched:=body;
      ELSE patched:=replace(body,anchor,revised); END IF;
      IF cardinality(string_to_array(patched,revised))<>expected+1
      THEN RAISE EXCEPTION 'facility partial admission in %',fn; END IF;
    END IF;
    IF EXISTS (
      SELECT FROM unnest(names) v
       WHERE cardinality(string_to_array(patched,v))<>1+expected
          OR (patched<>body AND strpos(body,v)>0)
    )
    THEN RAISE EXCEPTION 'facility partial or duplicate roster in %',fn; END IF;
    IF patched<>body THEN EXECUTE patched; END IF;
    IF (SELECT to_jsonb(p)-'prosrc' FROM pg_proc p WHERE p.oid=fn) IS DISTINCT FROM attrs
       OR pg_get_functiondef(fn) IS DISTINCT FROM patched
    THEN RAISE EXCEPTION 'facility evaluation function attributes changed in %',fn; END IF;
  END LOOP;

  IF EXISTS (SELECT FROM unnest(names) v WHERE strpos(pg_get_functiondef(
     'public.collection_consume_evaluation_request_v2(uuid,text,text,text,text,text,text,text,bigint,uuid,text,text,text)'::regprocedure),v)>0)
  THEN RAISE EXCEPTION 'facility unexpected v2 admission'; END IF;

  SELECT pg_get_expr(conbin,conrelid) INTO STRICT body FROM pg_constraint
   WHERE conrelid='public.collection_jobs'::regclass
     AND conname='collection_synthetic_key_scope' AND contype='c';
  SELECT count(*) INTO registered FROM unnest(names) v WHERE strpos(body,v)>0;
  IF registered NOT IN (0,cardinality(names))
  THEN RAISE EXCEPTION 'partial facility synthetic-key registration'; END IF;
  IF registered=0 THEN
    ALTER TABLE public.collection_jobs DROP CONSTRAINT collection_synthetic_key_scope;
    EXECUTE format('ALTER TABLE public.collection_jobs ADD CONSTRAINT collection_synthetic_key_scope CHECK ((%s)%s) NOT VALID',
                   body,predicates);
  END IF;
  SELECT pg_get_expr(conbin,conrelid) INTO STRICT body FROM pg_constraint
   WHERE conrelid='public.collection_jobs'::regclass
     AND conname='collection_synthetic_key_scope' AND contype='c';
  IF EXISTS (SELECT FROM unnest(names) v WHERE cardinality(string_to_array(body,v))<>2)
  THEN RAISE EXCEPTION 'facility synthetic-key registration is partial or duplicated'; END IF;
END $register$;

DO $restore_acl$
DECLARE state record;
BEGIN
 SELECT * INTO STRICT state FROM eval_1139_acl;
 IF NOT state.had_create THEN REVOKE CREATE ON SCHEMA public FROM lab_arena_owner; END IF;
 IF (SELECT nspacl FROM pg_namespace WHERE nspname='public') IS DISTINCT FROM state.nspacl THEN
   RAISE EXCEPTION 'public schema privileges changed';
 END IF;
END $restore_acl$;
NOTIFY pgrst,'reload schema';
COMMIT;
-- Release the access-exclusive lock before scanning earlier jobs. A failed scan
-- leaves the new scopes disabled. Recheck both claim locks before opening.
BEGIN;
SET LOCAL lock_timeout='5s';
ALTER TABLE public.collection_jobs VALIDATE CONSTRAINT collection_synthetic_key_scope;
COMMIT;

BEGIN;
SET LOCAL search_path=pg_catalog;
SET LOCAL lock_timeout='5s';
SET LOCAL statement_timeout='60s';
SELECT pg_advisory_xact_lock(hashtextextended('lab-arena-claim-control',0));
SELECT pg_advisory_xact_lock(hashtextextended('collection_refill:finney:71',0));
SELECT pg_advisory_xact_lock(hashtextextended('collection_claim:finney:71',0));

DO $release$
DECLARE
  bid constant text := 'pool-4ff3deabe428c51f3b694b9f7f26a6d4f8f02f3ed582a1d55baf8dc0432bb7b5';
  pins constant text[] := ARRAY[
    'cf2f46a726c96821c696a6f4933ddc3f355a1d88e48be204ceaf620cca83a8ba',
    '64a190f95992bd84f15f2ee09593b6ffaa390733859fb159449bc2614c82c6fc'];
  source_commit constant text := '502aa1c6b476134180a5a5c97ecf6bdbf0ed6293';
  terms constant text := 'sha256:1655fcba4ba721aa1559c073e1430853450b1771ebf2dea7c74c5a74c4768df1';
  model_id constant text := 'thinkingmachines/inkling-2-mini';
  routes constant jsonb := jsonb_build_object(model_id,'primeintellect/flex');
  caps constant jsonb := jsonb_build_object(model_id,5000);
  prices_map constant jsonb := jsonb_build_object(model_id,0);
  scenarios jsonb;
  models_list jsonb;
BEGIN
  SELECT jsonb_agg('F01304-s'||i::text ORDER BY i), jsonb_agg(model_id ORDER BY i)
    INTO scenarios,models_list FROM generate_series(1,10) AS slots(i);

  IF NOT EXISTS (
    SELECT FROM public.collection_evaluation_rosters e JOIN public.collection_batches b USING(batch_id)
    WHERE b.batch_id=bid
      AND (e.namespace,e.purpose,e.route_map,e.slot_caps,e.canary_slots,e.max_unique_requests)
        = ('evaluation','evaluation_chat_v1',routes,caps,ARRAY[0,1],64)
      AND (b.mode,b.harness_commit,b.scenario_ids,b.models,b.prices,b.budgets,b.experiment_terms_hash)
        = ('live',source_commit,scenarios,models_list,prices_map,caps,terms)
  ) THEN RAISE EXCEPTION 'facility roster conflict'; END IF;

  PERFORM 1 FROM arena_ops.approved_scopes WHERE scope_sha256=ANY(pins)
    ORDER BY scope_sha256 FOR UPDATE;
  IF (SELECT count(*) FROM arena_ops.approved_scopes WHERE purpose LIKE 'facility-source-f01304-%')<>2
     OR NOT EXISTS (SELECT FROM arena_ops.approved_scopes WHERE scope_sha256=pins[1]
        AND purpose='facility-source-f01304-window-1' AND slot_count=2 AND max_spend_microusd=10000)
     OR NOT EXISTS (SELECT FROM arena_ops.approved_scopes WHERE scope_sha256=pins[2] AND NOT enabled
        AND purpose='facility-source-f01304-window-2' AND slot_count=8 AND max_spend_microusd=40000)
     OR NOT EXISTS (SELECT FROM public.collection_selected_slots)
     OR EXISTS (SELECT FROM public.collection_selected_slots WHERE batch_id=bid)
     OR EXISTS (SELECT FROM public.collection_jobs WHERE batch_id=bid)
     OR EXISTS (SELECT FROM public.collection_standing_route_slots WHERE source_batch=bid OR successor_batch=bid)
     OR EXISTS (SELECT FROM arena_ops.priority_audit WHERE scope_sha256=ANY(pins))
     OR NOT EXISTS (SELECT FROM pg_proc p
       WHERE p.oid='arena_ops.prioritize_registered_draws(text,boolean)'::regprocedure
       AND encode(sha256(convert_to(p.prosrc,'UTF8')),'hex')='b6ed7e317025b210df07acc94c44ffdd52d2e2d29a00906c808a983ca48dd936')
  THEN RAISE EXCEPTION '304 scope or prior activity differs'; END IF;
  IF NOT EXISTS (SELECT FROM pg_constraint WHERE conrelid='public.collection_jobs'::regclass
      AND conname='collection_synthetic_key_scope' AND contype='c' AND convalidated
      AND cardinality(string_to_array(pg_get_expr(conbin,conrelid),bid))=2)
  THEN RAISE EXCEPTION '304 unverified roster'; END IF;
  UPDATE arena_ops.approved_scopes SET enabled=true WHERE scope_sha256=pins[1] AND NOT enabled;
  IF NOT EXISTS (SELECT FROM arena_ops.approved_scopes WHERE scope_sha256=pins[1] AND enabled)
  THEN RAISE EXCEPTION '304 opening missing'; END IF;
END $release$;
COMMIT;
