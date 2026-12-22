-- A144 #227: replace only Kimi's DeepInfra opening with the reviewed
-- Baseten FP8 J06227 opening. Close both J05227 windows before opening J06227.
-- The ten-slot J06227 continuation remains held.
BEGIN;
SET LOCAL search_path=pg_catalog;
SET LOCAL lock_timeout='5s';
SET LOCAL statement_timeout='60s';
SELECT pg_advisory_xact_lock(hashtextextended('lab-arena-claim-control',0));
SELECT pg_advisory_xact_lock(hashtextextended('collection_claim:finney:71',0));

CREATE TEMP TABLE eval_1070_acl ON COMMIT DROP AS
 SELECT nspacl,has_schema_privilege('lab_arena_owner','public','CREATE') AS had_create
 FROM pg_namespace WHERE nspname='public';
GRANT CREATE ON SCHEMA public TO lab_arena_owner;

DO $replace$
DECLARE
  inventory constant text := $pins${"batch":"pool-741efa1e53d7caa9c99db757251e8c14e95f36bf8208684376f31e2fd5bcceda","prefix":"J06227","model":"moonshotai/kimi-k3.1-pro","route":"baseten/fp8","cap":57000,"count":12,"scopes":["df3b412bbc66a942be782a91024633817497cbac7b7dc63a4bfa5701977f9661","eb10fc95f448cc479d9bab783b66f079b5059a2ec63aee4d0824cbd2e133769b"],"source":"48af219485591314b73581dd3e6efaf808926990"}$pins$;
  expected_inventory_sha256 constant text := '6eba799212f204e57ba336067f6803afda1703f31d466d1190d94b276944bb59';
  expected_prefix constant text := 'J06227';
  expected_cap constant bigint := 57000;
  expected_count constant integer := 12;
  old_deepseek constant text := 'pool-0649b0c262a340c68339ae3bfb59995c2682ddc36eca05d43dd522df7ad582e2';
  old_kimi constant text := 'pool-2233e260bcbc98b2ca6cdf1fa61da76133cfb72f2478c675596f51ba359c83a8';
  new_kimi constant text := 'pool-741efa1e53d7caa9c99db757251e8c14e95f36bf8208684376f31e2fd5bcceda';
  old_open constant text := '1757bf5005440d6357ad00999e75066552c356e509309039e0fa4496e0c71b4f';
  old_remainder constant text := '632543012b3bdb23b1ba2a0d98c563c3755f480417ee170e72c4936bf96c6e43';
  new_open constant text := 'df3b412bbc66a942be782a91024633817497cbac7b7dc63a4bfa5701977f9661';
  new_remainder constant text := 'eb10fc95f448cc479d9bab783b66f079b5059a2ec63aee4d0824cbd2e133769b';
  prior_batches constant text[] := ARRAY[
    'pool-9adf2d751b7628638b04242a06a09cc40a12ff1fe818bac5d1883611c4d8e729',
    'pool-5062137e34aa70e1e1b40ec9387c38991498e4edb91adde635472373c2734a59',
    'pool-ed1e8b07bd62f2de2f3079f740cdea76ab893624c53739fd46bc0076f60082c7',
    'pool-f7f7b893cf545a9c82d78f23aa4711377e78ee3e1b72885bdde5439c31a4b2b1',
    'pool-b3e7f9de0feeda57f7e6fdfd5a6e8144baef746e3e3f0105e845066d52c02d8e'];
  prior_counts constant integer[] := ARRAY[12,12,12,262,262];
  kimi_batches constant text[] := ARRAY[
    'pool-2233e260bcbc98b2ca6cdf1fa61da76133cfb72f2478c675596f51ba359c83a8',
    'pool-741efa1e53d7caa9c99db757251e8c14e95f36bf8208684376f31e2fd5bcceda'];
  kimi_scopes constant text[] := ARRAY[
    '1757bf5005440d6357ad00999e75066552c356e509309039e0fa4496e0c71b4f',
    '632543012b3bdb23b1ba2a0d98c563c3755f480417ee170e72c4936bf96c6e43',
    'df3b412bbc66a942be782a91024633817497cbac7b7dc63a4bfa5701977f9661',
    'eb10fc95f448cc479d9bab783b66f079b5059a2ec63aee4d0824cbd2e133769b'];
  terms constant text := 'sha256:1655fcba4ba721aa1559c073e1430853450b1771ebf2dea7c74c5a74c4768df1';
  r record; scope record; fn regprocedure; expected integer;
  names text[] := '{}'; hashes text[] := '{}'; suffix text := '';
  scenarios jsonb; models_list jsonb; routes jsonb; caps jsonb; zero_prices jsonb;
  first_sales constant text := format(' WHEN b.batch_id=%L THEN ',
    'pool-3b60263b236ee1768a047bff2c33f9fe23f40fd537cab004ddc1d97c54fc1d12');
  predecessor_sizes text := ''; predecessor_depths text := '';
  prior_a144_sizes text := ''; prior_a144_depths text := '';
  sizes text := ''; depths text := ''; predicates text := '';
  old_admission_suffix text; new_admission_suffix text;
  old_size_anchor text; new_size text; old_depth_anchor text; new_depth text;
  body text; attrs jsonb; patched text; registered integer;
  total_slots integer := 0; total_scopes integer := 0; total_budget bigint := 0;
  row_index integer := 0; predecessor_index integer; present_scopes integer;
  enabled_old integer;
BEGIN
  IF encode(sha256(convert_to(inventory,'UTF8')),'hex') <> expected_inventory_sha256 THEN
    RAISE EXCEPTION 'A144 J06227 binding payload differs from reviewed pins';
  END IF;

  FOR predecessor_index IN 1..cardinality(prior_batches) LOOP
    predecessor_sizes := predecessor_sizes || format(
      ' WHEN b.batch_id=%L THEN total<>%s',prior_batches[predecessor_index],prior_counts[predecessor_index]);
    predecessor_depths := predecessor_depths || format(
      ' WHEN b.batch_id=%L THEN 1',prior_batches[predecessor_index]);
  END LOOP;
  prior_a144_sizes := format(' WHEN b.batch_id=%L THEN total<>12 WHEN b.batch_id=%L THEN total<>12',
                             old_deepseek,old_kimi);
  prior_a144_depths := format(' WHEN b.batch_id=%L THEN 1 WHEN b.batch_id=%L THEN 1',
                              old_deepseek,old_kimi);

  -- Fail closed if either Kimi batch has been selected, dispatched, called,
  -- or audited. DeepSeek's independent pair and any settled attempts are left alone.
  IF NOT EXISTS (
       SELECT FROM public.collection_evaluation_rosters e
       JOIN public.collection_batches b USING(batch_id)
       WHERE b.batch_id=old_kimi
         AND e.namespace='evaluation' AND e.purpose='evaluation_chat_v1'
         AND e.route_map='{"moonshotai/kimi-k3.1-pro":"deepinfra/bf16"}'::jsonb
         AND e.slot_caps='{"moonshotai/kimi-k3.1-pro":57000}'::jsonb
         AND e.canary_slots=ARRAY[0,1] AND e.max_unique_requests=64
         AND b.mode='live' AND b.harness_commit='905b955353cc7dfaf706258e200126efb7c955d2'
         AND b.scenario_ids=(SELECT jsonb_agg('J05227-s'||i::text ORDER BY i)
                             FROM generate_series(1,12) AS slots(i))
         AND b.models=jsonb_build_array(
           'moonshotai/kimi-k3.1-pro','moonshotai/kimi-k3.1-pro','moonshotai/kimi-k3.1-pro',
           'moonshotai/kimi-k3.1-pro','moonshotai/kimi-k3.1-pro','moonshotai/kimi-k3.1-pro',
           'moonshotai/kimi-k3.1-pro','moonshotai/kimi-k3.1-pro','moonshotai/kimi-k3.1-pro',
           'moonshotai/kimi-k3.1-pro','moonshotai/kimi-k3.1-pro','moonshotai/kimi-k3.1-pro')
         AND b.budgets='{"moonshotai/kimi-k3.1-pro":57000}'::jsonb
         AND b.prices='{"moonshotai/kimi-k3.1-pro":0}'::jsonb
         AND b.experiment_terms_hash=terms
     ) THEN RAISE EXCEPTION 'A144 old Kimi roster differs'; END IF;
  IF EXISTS (SELECT FROM public.collection_selected_slots WHERE batch_id=ANY(kimi_batches))
     OR EXISTS (SELECT FROM public.collection_jobs WHERE batch_id=ANY(kimi_batches))
     OR EXISTS (SELECT FROM public.collection_calls c JOIN public.collection_jobs j USING(job_id)
                WHERE j.batch_id=ANY(kimi_batches))
     OR EXISTS (SELECT FROM public.collection_vault_dispatches d JOIN public.collection_jobs j USING(job_id)
                WHERE j.batch_id=ANY(kimi_batches))
     OR EXISTS (SELECT FROM arena_ops.priority_audit WHERE scope_sha256=ANY(kimi_scopes))
  THEN RAISE EXCEPTION 'A144 Kimi replacement has prior selections, jobs, calls, dispatches, or audits'; END IF;

  IF (SELECT count(*) FROM arena_ops.approved_scopes WHERE scope_sha256=ANY(ARRAY[old_open,old_remainder]))<>2
     OR (SELECT count(*) FROM arena_ops.approved_scopes
         WHERE purpose LIKE 'A144 #227 sales screen J05227 %')<>2
     OR EXISTS (SELECT FROM arena_ops.approved_scopes WHERE scope_sha256=old_open
                AND (purpose,slot_count,max_spend_microusd) <>
                    ('A144 #227 sales screen J05227 2233e260bcbc window 1',2,114000))
     OR EXISTS (SELECT FROM arena_ops.approved_scopes WHERE scope_sha256=old_remainder
                AND (purpose,slot_count,max_spend_microusd) <>
                    ('A144 #227 sales screen J05227 2233e260bcbc window 2',10,570000))
     OR EXISTS (SELECT FROM arena_ops.approved_scopes WHERE scope_sha256=old_remainder AND enabled)
  THEN RAISE EXCEPTION 'A144 old Kimi scopes differ or continuation was opened'; END IF;
  SELECT count(*) INTO enabled_old FROM arena_ops.approved_scopes
   WHERE scope_sha256=old_open AND enabled;
  IF enabled_old NOT IN (0,1) THEN RAISE EXCEPTION 'A144 old Kimi opening scope state differs'; END IF;

  SELECT count(*) INTO present_scopes FROM arena_ops.approved_scopes WHERE scope_sha256=ANY(ARRAY[new_open,new_remainder]);
  IF present_scopes NOT IN (0,2)
     OR (SELECT count(*) FROM arena_ops.approved_scopes
         WHERE purpose LIKE 'A144 #227 sales screen J06227 %') NOT IN (0,2)
     OR (present_scopes=2 AND (
       EXISTS (SELECT FROM arena_ops.approved_scopes WHERE scope_sha256=new_open
               AND (purpose,slot_count,max_spend_microusd,enabled) <>
                   ('A144 #227 sales screen J06227 741efa1e53d7 window 1',2,114000,true))
       OR EXISTS (SELECT FROM arena_ops.approved_scopes WHERE scope_sha256=new_remainder
               AND (purpose,slot_count,max_spend_microusd,enabled) <>
                   ('A144 #227 sales screen J06227 741efa1e53d7 window 2',10,570000,false))
     ))
  THEN RAISE EXCEPTION 'A144 new Kimi scope state differs'; END IF;

  FOR r IN
    SELECT v.* FROM regexp_split_to_table(inventory,E'\n') AS line
    CROSS JOIN LATERAL jsonb_to_record(line::jsonb) AS v(
      batch text,prefix text,model text,route text,cap bigint,count integer,scopes text[],source text)
  LOOP
    row_index := row_index + 1;
    IF row_index<>1 OR r.prefix IS DISTINCT FROM expected_prefix
       OR r.cap IS DISTINCT FROM expected_cap OR r.count IS DISTINCT FROM expected_count
       OR r.batch IS DISTINCT FROM new_kimi OR r.model IS DISTINCT FROM 'moonshotai/kimi-k3.1-pro'
       OR r.route IS DISTINCT FROM 'baseten/fp8' OR r.source IS DISTINCT FROM '48af219485591314b73581dd3e6efaf808926990'
       OR r.scopes IS DISTINCT FROM ARRAY[new_open,new_remainder]
    THEN RAISE EXCEPTION 'A144 J06227 binding differs'; END IF;

    names := array_append(names,r.batch);
    total_slots := total_slots + r.count;
    total_budget := total_budget + r.count*r.cap;
    SELECT jsonb_agg(r.prefix||'-s'||i::text ORDER BY i),jsonb_agg(r.model ORDER BY i)
      INTO scenarios,models_list FROM generate_series(1,r.count) AS slots(i);
    routes := jsonb_build_object(r.model,r.route);
    caps := jsonb_build_object(r.model,r.cap);
    zero_prices := jsonb_build_object(r.model,0);

    INSERT INTO public.collection_evaluation_rosters
      (batch_id,namespace,purpose,route_map,slot_caps,canary_slots,max_unique_requests)
    VALUES (r.batch,'evaluation','evaluation_chat_v1',routes,caps,ARRAY[0,1],64)
    ON CONFLICT (batch_id) DO NOTHING;
    INSERT INTO public.collection_batches
      (batch_id,mode,harness_commit,scenario_ids,models,prices,budgets,experiment_terms_hash)
    VALUES (r.batch,'live',r.source,scenarios,models_list,zero_prices,caps,terms)
    ON CONFLICT (batch_id) DO NOTHING;
    IF NOT EXISTS (
      SELECT FROM public.collection_evaluation_rosters e JOIN public.collection_batches b USING(batch_id)
      WHERE b.batch_id=r.batch
        AND (e.namespace,e.purpose,e.route_map,e.slot_caps,e.canary_slots,e.max_unique_requests)
          = ('evaluation','evaluation_chat_v1',routes,caps,ARRAY[0,1],64)
        AND (b.mode,b.harness_commit,b.scenario_ids,b.models,b.prices,b.budgets,b.experiment_terms_hash)
          = ('live',r.source,scenarios,models_list,zero_prices,caps,terms)
    ) THEN RAISE EXCEPTION 'A144 J06227 native roster differs'; END IF;

    FOR scope IN
      SELECT id,format('A144 #227 sales screen %s %s window %s',r.prefix,substr(r.batch,6,12),i) AS label,
             CASE WHEN i=1 THEN 2 ELSE 10 END AS n
      FROM unnest(r.scopes) WITH ORDINALITY AS candidate(id,i)
    LOOP
      hashes := array_append(hashes,scope.id);
      total_scopes := total_scopes + 1;
      INSERT INTO arena_ops.approved_scopes(scope_sha256,purpose,slot_count,max_spend_microusd,enabled)
      VALUES(scope.id,scope.label,scope.n,r.cap*scope.n,false)
      ON CONFLICT (scope_sha256) DO NOTHING;
      IF NOT EXISTS (
        SELECT FROM arena_ops.approved_scopes a WHERE a.scope_sha256=scope.id AND a.purpose=scope.label
          AND a.slot_count=scope.n AND a.max_spend_microusd=r.cap*scope.n
      ) THEN RAISE EXCEPTION 'A144 J06227 scope differs for %',scope.label; END IF;
    END LOOP;

    sizes := sizes || format(' WHEN b.batch_id=%L THEN total<>%s',r.batch,r.count);
    depths := depths || format(' WHEN b.batch_id=%L THEN 1',r.batch);
    predicates := predicates || format($check$
      OR (batch_id=%L AND slot BETWEEN 0 AND %s AND model=%L AND mode='live' AND attempt=1
          AND scenario_id=%L||(slot+1)::text AND budget_microusd=%s
          AND deepline_key_id IS NULL AND reward_rate_bps IS NOT DISTINCT FROM 13000)$check$,
          r.batch,r.count-1,r.model,r.prefix||'-s',r.cap);
  END LOOP;

  IF row_index<>1 OR names<>ARRAY[new_kimi] OR hashes<>ARRAY[new_open,new_remainder]
     OR total_slots<>12 OR total_scopes<>2 OR total_budget<>684000
     OR EXISTS (SELECT FROM public.collection_selected_slots WHERE batch_id=ANY(names))
     OR EXISTS (SELECT FROM public.collection_jobs WHERE batch_id=ANY(names))
     OR EXISTS (SELECT FROM arena_ops.priority_audit WHERE scope_sha256=ANY(hashes))
  THEN RAISE EXCEPTION 'A144 J06227 inventory or prior activity differs'; END IF;

  old_admission_suffix := quote_literal(old_deepseek)||','||quote_literal(old_kimi);
  new_admission_suffix := old_admission_suffix||','||quote_literal(new_kimi);
  old_size_anchor := 'OR (CASE'||predecessor_sizes||prior_a144_sizes||first_sales||'total<>40';
  new_size := 'OR (CASE'||predecessor_sizes||prior_a144_sizes||sizes||first_sales||'total<>40';
  old_depth_anchor := 'IF turn_number >= (CASE'||predecessor_depths||prior_a144_depths||first_sales||'1 ';
  new_depth := 'IF turn_number >= (CASE'||predecessor_depths||prior_a144_depths||depths||first_sales||'1 ';

  FOR fn,expected IN SELECT * FROM (VALUES
    ('public.collection_governed_claim_v1(uuid,text,text,text,text,jsonb,jsonb,jsonb,jsonb,text,text,bigint,jsonb)'::regprocedure,1),
    ('public.collection_verified_generator_bill_v1(uuid)'::regprocedure,1),
    ('public.collection_reward_job_guard_v1()'::regprocedure,2),
    ('public.collection_evaluation_release_v1(text)'::regprocedure,2),
    ('public.collection_held_evaluation_draws_v1()'::regprocedure,1),
    ('public.collection_evaluation_job_guard_v1()'::regprocedure,1),
    ('public.collection_consume_evaluation_request_v1(uuid,text,text,text,text,text,text,text,bigint,uuid,text,text,text,text)'::regprocedure,2)
  ) AS target(target_fn,n) LOOP
    SELECT pg_get_functiondef(p.oid),to_jsonb(p)-'prosrc' INTO STRICT body,attrs
      FROM pg_proc p WHERE p.oid=fn AND p.proowner='lab_arena_owner'::regrole;
    IF fn IN ('public.collection_evaluation_job_guard_v1()'::regprocedure,
      'public.collection_consume_evaluation_request_v1(uuid,text,text,text,text,text,text,text,bigint,uuid,text,text,text,text)'::regprocedure)
    THEN
      IF fn='public.collection_evaluation_job_guard_v1()'::regprocedure THEN
        IF strpos(body,new_size)>0 THEN patched:=body;
        ELSE
          IF strpos(body,new_kimi)>0 OR cardinality(string_to_array(body,old_size_anchor))<>2
          THEN RAISE EXCEPTION 'unexpected A144 J06227 evaluation-size predecessor'; END IF;
          patched:=replace(body,old_size_anchor,new_size);
        END IF;
        IF cardinality(string_to_array(patched,new_size))<>2
        THEN RAISE EXCEPTION 'partial A144 J06227 evaluation-size guard'; END IF;
      ELSE
        IF strpos(body,new_size)>0 AND strpos(body,new_depth)>0 THEN patched:=body;
        ELSE
          IF strpos(body,new_kimi)>0 OR cardinality(string_to_array(body,old_size_anchor))<>2
             OR cardinality(string_to_array(body,old_depth_anchor))<>2
          THEN RAISE EXCEPTION 'unexpected A144 J06227 evaluation-request predecessor'; END IF;
          patched:=replace(body,old_size_anchor,new_size);
          patched:=replace(patched,old_depth_anchor,new_depth);
        END IF;
        IF cardinality(string_to_array(patched,new_size))<>2
           OR cardinality(string_to_array(patched,new_depth))<>2
        THEN RAISE EXCEPTION 'partial A144 J06227 evaluation-request guard'; END IF;
      END IF;
    ELSE
      IF strpos(body,new_admission_suffix)>0 THEN patched:=body;
      ELSE
        IF strpos(body,new_kimi)>0 OR cardinality(string_to_array(body,old_admission_suffix))<>expected+1
        THEN RAISE EXCEPTION 'unexpected A144 J06227 admission predecessor %',fn; END IF;
        patched:=replace(body,old_admission_suffix,new_admission_suffix);
      END IF;
      IF cardinality(string_to_array(patched,new_admission_suffix))<>expected+1
      THEN RAISE EXCEPTION 'partial A144 J06227 admission roster in %',fn; END IF;
    END IF;
    IF patched<>body THEN EXECUTE patched; END IF;
    IF (SELECT to_jsonb(p)-'prosrc' FROM pg_proc p WHERE p.oid=fn) IS DISTINCT FROM attrs
    THEN RAISE EXCEPTION 'A144 J06227 function privileges changed in %',fn; END IF;
  END LOOP;

  SELECT pg_get_functiondef(p.oid) INTO STRICT body FROM pg_proc p
   WHERE p.oid='public.collection_consume_evaluation_request_v2(uuid,text,text,text,text,text,text,text,bigint,uuid,text,text,text)'::regprocedure;
  IF strpos(body,new_kimi)>0 THEN RAISE EXCEPTION 'A144 J06227 roster leaked into v2 job-row path'; END IF;

  SELECT pg_get_expr(conbin,conrelid) INTO STRICT body FROM pg_constraint
   WHERE conrelid='public.collection_jobs'::regclass
     AND conname='collection_synthetic_key_scope' AND contype='c';
  SELECT count(*) INTO registered FROM unnest(names) v WHERE strpos(body,v)>0;
  IF registered NOT IN (0,1) THEN RAISE EXCEPTION 'partial A144 J06227 synthetic-key registration'; END IF;
  IF registered=0 THEN
    ALTER TABLE public.collection_jobs DROP CONSTRAINT collection_synthetic_key_scope;
    EXECUTE format('ALTER TABLE public.collection_jobs ADD CONSTRAINT collection_synthetic_key_scope CHECK ((%s)%s) NOT VALID',
                   body,predicates);
  END IF;
  SELECT pg_get_expr(conbin,conrelid) INTO STRICT body FROM pg_constraint
   WHERE conrelid='public.collection_jobs'::regclass
     AND conname='collection_synthetic_key_scope' AND contype='c';
  IF cardinality(string_to_array(body,new_kimi))<>2
  THEN RAISE EXCEPTION 'A144 J06227 synthetic-key registration is missing or duplicated'; END IF;

  -- One atomic handoff: revoke both old windows, then enable only the new pair.
  UPDATE arena_ops.approved_scopes SET enabled=false WHERE scope_sha256=ANY(ARRAY[old_open,old_remainder]);
  UPDATE arena_ops.approved_scopes SET enabled=(scope_sha256=new_open)
   WHERE scope_sha256=ANY(ARRAY[new_open,new_remainder]);
  IF EXISTS (SELECT FROM arena_ops.approved_scopes WHERE scope_sha256=ANY(ARRAY[old_open,old_remainder]) AND enabled)
     OR (SELECT count(*) FROM arena_ops.approved_scopes WHERE scope_sha256=new_open AND enabled
         AND slot_count=2 AND max_spend_microusd=114000)<>1
     OR (SELECT count(*) FROM arena_ops.approved_scopes WHERE scope_sha256=new_remainder AND NOT enabled
         AND slot_count=10 AND max_spend_microusd=570000)<>1
  THEN RAISE EXCEPTION 'A144 Kimi scope handoff did not preserve the one-pair limit'; END IF;
END $replace$;

DO $restore_acl$
DECLARE state record;
BEGIN
 SELECT * INTO STRICT state FROM eval_1070_acl;
 IF NOT state.had_create THEN REVOKE CREATE ON SCHEMA public FROM lab_arena_owner; END IF;
 IF (SELECT nspacl FROM pg_namespace WHERE nspname='public') IS DISTINCT FROM state.nspacl THEN
   RAISE EXCEPTION 'public schema privileges changed';
 END IF;
END $restore_acl$;
NOTIFY pgrst,'reload schema';
COMMIT;
-- Keep the access-exclusive lock out of the existing-row scan.
ALTER TABLE public.collection_jobs VALIDATE CONSTRAINT collection_synthetic_key_scope;
