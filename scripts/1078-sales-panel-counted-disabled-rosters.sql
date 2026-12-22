-- Poet Sales 1000 #227 counted writing panel registration.
-- Register three 12-slot counted controls; all six receipt windows stay disabled.
BEGIN;
SET LOCAL search_path=pg_catalog;
SET LOCAL lock_timeout='5s';
SET LOCAL statement_timeout='60s';
SELECT pg_advisory_xact_lock(hashtextextended('lab-arena-claim-control',0));
SELECT pg_advisory_xact_lock(hashtextextended('collection_claim:finney:71',0));

CREATE TEMP TABLE eval_1078_acl ON COMMIT DROP AS
 SELECT nspacl,has_schema_privilege('lab_arena_owner','public','CREATE') AS had_create
 FROM pg_namespace WHERE nspname='public';
GRANT CREATE ON SCHEMA public TO lab_arena_owner;

DO $register$
DECLARE
  inventory constant text := $pins${"batch":"pool-506ab1c641889826bcde0ad312295e4aff9df8b3405f94e291664de088cc84e0","prefix":"J14227","model":"anthropic/claude-opus-5.5","route":"google-vertex/global","cap":46000,"count":12,"scopes":["d89bc30a8a4eed344f349eb9921d62ce1846db4e9503d80f92009f684426f7a6","e7d0c76ebdce2d686c5e56fbb61419b7a51d3551491220013ce31ec7e42b3b4a"],"source":"fc09210b4e272d2abd153654fb252b2da3b42a24"}
{"batch":"pool-4532ea10bbedf03e4c89caa6d0f26642cf9fb0c1c0bf08044599057ba9c92bb3","prefix":"J15227","model":"openai/gpt-6.1-terra","route":"azure","cap":27000,"count":12,"scopes":["75c2f1896da9f9aea0157d2e6d71ecec8b82a067e228e734bbc441de33a0c6b5","36839da0adedfd204bc66f83f1b5b020d49ad4a67ea2e1e86176ddc8d39d9501"],"source":"fc09210b4e272d2abd153654fb252b2da3b42a24"}
{"batch":"pool-ef93762a795c90ace8eb159e28261a1c9b6d86c0de8db12432516ccf5cffbefa","prefix":"J16227","model":"z-ai/glm-5.2","route":"baseten/fp8","cap":27000,"count":12,"scopes":["28e91373409ee05f2ed4cbeea51699d56fb5307407579c60f3843870618af50c","ecc04f0328942133e769ec995e8c44b8ad3ec09874235affea29fc9930bf68d4"],"source":"fc09210b4e272d2abd153654fb252b2da3b42a24"}$pins$;
  expected_inventory_sha256 constant text := '4154102ac9f2c5a717482928384823b070d11a40c945354b47033d7c74681cdc';
  expected_prefixes constant text[] := ARRAY['J14227','J15227','J16227'];
  expected_caps constant bigint[] := ARRAY[46000,27000,27000];
  expected_counts constant integer[] := ARRAY[12,12,12];
  -- All thirteen predecessor batches, including the counted screen, remain in the live guards.
  predecessor_batches constant text[] := ARRAY['pool-9adf2d751b7628638b04242a06a09cc40a12ff1fe818bac5d1883611c4d8e729','pool-5062137e34aa70e1e1b40ec9387c38991498e4edb91adde635472373c2734a59','pool-ed1e8b07bd62f2de2f3079f740cdea76ab893624c53739fd46bc0076f60082c7','pool-f7f7b893cf545a9c82d78f23aa4711377e78ee3e1b72885bdde5439c31a4b2b1','pool-b3e7f9de0feeda57f7e6fdfd5a6e8144baef746e3e3f0105e845066d52c02d8e','pool-0649b0c262a340c68339ae3bfb59995c2682ddc36eca05d43dd522df7ad582e2','pool-2233e260bcbc98b2ca6cdf1fa61da76133cfb72f2478c675596f51ba359c83a8','pool-741efa1e53d7caa9c99db757251e8c14e95f36bf8208684376f31e2fd5bcceda','pool-3861a8e2a2553720a114d3038f2cd73a0af304c692bddec0f338fbe26ea5a14d','pool-fab068324a98e3e70d8e3e5584a7ac6089985f81e67de6a4f99929d1a0d1016f','pool-cccc42427eeabac8dd64b00f98dc39bafec34081833be60294230b70454821d8','pool-eb0a3f5d7e891f9efb0179e88372c3183dc5cebc1c7abfba7aaa9f8c27e6118c','pool-92fb702767eb8cfb40bcdf3737b02a30a2a262ee41003262ce5a847b8c580d2a'];
  predecessor_counts constant integer[] := ARRAY[12,12,12,262,262,12,12,12,12,12,12,12,12];
  last_pin constant text := quote_literal('pool-92fb702767eb8cfb40bcdf3737b02a30a2a262ee41003262ce5a847b8c580d2a');
  terms constant text := 'sha256:1655fcba4ba721aa1559c073e1430853450b1771ebf2dea7c74c5a74c4768df1';
  r record; scope record; fn regprocedure; expected integer;
  names text[] := '{}'; hashes text[] := '{}'; suffix text := '';
  scenarios jsonb; models_list jsonb; routes jsonb; caps jsonb; zero_prices jsonb;
  -- 1058 prepended individual Sales 1000 cases to both guards. Pin its first case.
  first_sales constant text := format(' WHEN b.batch_id=%L THEN ',
    'pool-3b60263b236ee1768a047bff2c33f9fe23f40fd537cab004ddc1d97c54fc1d12');
  size_anchor text; depth_anchor text;
  predecessor_sizes text := ''; predecessor_depths text := '';
  sizes text := ''; depths text := ''; predicates text := '';
  body text; attrs jsonb; patched text; new_size text; new_depth text;
  total_slots integer := 0; total_scopes integer := 0; total_budget bigint := 0;
  row_index integer := 0; registered integer; predecessor_index integer;
BEGIN
  FOR predecessor_index IN 1..cardinality(predecessor_batches) LOOP
    predecessor_sizes := predecessor_sizes || format(
      ' WHEN b.batch_id=%L THEN total<>%s',predecessor_batches[predecessor_index],
      predecessor_counts[predecessor_index]);
    predecessor_depths := predecessor_depths || format(
      ' WHEN b.batch_id=%L THEN 1',predecessor_batches[predecessor_index]);
  END LOOP;
  size_anchor := 'OR (CASE'||predecessor_sizes||first_sales||'total<>40';
  depth_anchor := 'IF turn_number >= (CASE'||predecessor_depths||first_sales||'1 ';

  IF encode(sha256(convert_to(inventory,'UTF8')),'hex') <> expected_inventory_sha256 THEN
    RAISE EXCEPTION 'Sales panel 1078 binding payload differs from the reviewed inventory';
  END IF;

  FOR r IN
    SELECT v.* FROM regexp_split_to_table(inventory,E'\n') AS line
    CROSS JOIN LATERAL jsonb_to_record(line::jsonb) AS v(
      batch text,prefix text,model text,route text,cap bigint,count integer,scopes text[],source text)
  LOOP
    row_index := row_index + 1;
    IF row_index > cardinality(expected_prefixes)
       OR r.prefix IS NULL OR r.prefix IS DISTINCT FROM expected_prefixes[row_index]
       OR r.cap IS DISTINCT FROM expected_caps[row_index]
       OR r.count IS DISTINCT FROM expected_counts[row_index]
       OR r.batch IS NULL OR r.batch !~ '^pool-[0-9a-f]{64}$'
       OR r.model IS NULL OR r.model !~ '^[a-z0-9._/-]{1,100}$'
       OR r.route IS NULL OR r.route !~ '^[a-z0-9._/-]{1,100}$'
       OR r.source IS NULL OR r.source !~ '^[0-9a-f]{40}$'
       OR r.scopes IS NULL OR cardinality(r.scopes) <> 1 + (r.count - 2 + 19) / 20
       OR EXISTS (SELECT FROM unnest(r.scopes) h WHERE h !~ '^[0-9a-f]{64}$')
    THEN RAISE EXCEPTION 'Sales panel 1078 roster binding is invalid for %',r.prefix; END IF;

    names := array_append(names,r.batch);
    total_slots := total_slots + r.count;
    total_budget := total_budget + r.count*r.cap;
    SELECT jsonb_agg(r.prefix||'-s'||i::text ORDER BY i),
           jsonb_agg(r.model ORDER BY i)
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
      SELECT FROM public.collection_evaluation_rosters e
      JOIN public.collection_batches b USING(batch_id)
      WHERE b.batch_id=r.batch
        AND (e.namespace,e.purpose,e.route_map,e.slot_caps,e.canary_slots,e.max_unique_requests)
          = ('evaluation','evaluation_chat_v1',routes,caps,ARRAY[0,1],64)
        AND (b.mode,b.harness_commit,b.scenario_ids,b.models,b.prices,b.budgets,b.experiment_terms_hash)
          = ('live',r.source,scenarios,models_list,zero_prices,caps,terms)
    ) THEN RAISE EXCEPTION 'Sales panel 1078 native roster differs for %',r.prefix; END IF;

    FOR scope IN
      SELECT id,
             format('Counted panel #227 writing %s %s window %s',r.prefix,substr(r.batch,6,12),i) AS label,
             CASE WHEN i=1 THEN 2 ELSE least(20,r.count-2-(i-2)*20) END AS n
      FROM unnest(r.scopes) WITH ORDINALITY AS candidate(id,i)
    LOOP
      hashes := array_append(hashes,scope.id);
      total_scopes := total_scopes + 1;
      INSERT INTO arena_ops.approved_scopes(scope_sha256,purpose,slot_count,max_spend_microusd,enabled)
      VALUES(scope.id,scope.label,scope.n,r.cap*scope.n,false)
      ON CONFLICT (scope_sha256) DO NOTHING;
      IF NOT EXISTS (
        SELECT FROM arena_ops.approved_scopes a
         WHERE a.scope_sha256=scope.id AND NOT a.enabled
           AND (a.purpose,a.slot_count,a.max_spend_microusd)
             = (scope.label,scope.n,r.cap*scope.n)
      ) THEN RAISE EXCEPTION 'Sales panel 1078 disabled scope differs for % window %',r.prefix,scope.label; END IF;
    END LOOP;

    sizes := sizes || format(' WHEN b.batch_id=%L THEN total<>%s',r.batch,r.count);
    depths := depths || format(' WHEN b.batch_id=%L THEN 1',r.batch);
    predicates := predicates || format($check$
      OR (batch_id=%L AND slot BETWEEN 0 AND %s AND model=%L AND mode='live' AND attempt=1
          AND scenario_id=%L||(slot+1)::text AND budget_microusd=%s
          AND deepline_key_id IS NULL AND reward_rate_bps IS NOT DISTINCT FROM 13000)$check$,
          r.batch,r.count-1,r.model,r.prefix||'-s',r.cap);
  END LOOP;

  IF row_index<>3 OR (SELECT count(DISTINCT v) FROM unnest(names) v)<>3
     OR (SELECT count(DISTINCT v) FROM unnest(hashes) v)<>6
     OR total_slots<>36 OR total_scopes<>6 OR total_budget<>1200000
     OR EXISTS (SELECT FROM public.collection_selected_slots WHERE batch_id=ANY(names))
     OR EXISTS (SELECT FROM public.collection_jobs WHERE batch_id=ANY(names))
     OR EXISTS (SELECT FROM arena_ops.priority_audit WHERE scope_sha256=ANY(hashes) AND applied)
  THEN RAISE EXCEPTION 'Sales panel 1078 inventory totals, uniqueness or prior activity differ'; END IF;

  SELECT string_agg(quote_literal(v),',' ORDER BY i) INTO suffix
    FROM unnest(names) WITH ORDINALITY AS t(v,i);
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
        new_size := 'OR (CASE'||predecessor_sizes||sizes||first_sales||'total<>40';
        IF strpos(body,new_size)>0 THEN patched:=body;
        ELSE
          IF EXISTS (SELECT FROM unnest(names) v WHERE strpos(body,v)>0)
             OR cardinality(string_to_array(body,size_anchor))<>2
          THEN RAISE EXCEPTION 'unexpected Sales panel 1078 evaluation-size predecessor'; END IF;
          patched := replace(body,size_anchor,new_size);
        END IF;
        IF EXISTS (SELECT FROM unnest(names) v WHERE cardinality(string_to_array(patched,v))<>2)
        THEN RAISE EXCEPTION 'partial Sales panel 1078 evaluation-size guard'; END IF;
      ELSE
        new_size := 'OR (CASE'||predecessor_sizes||sizes||first_sales||'total<>40';
        new_depth := 'IF turn_number >= (CASE'||predecessor_depths||depths||first_sales||'1 ';
        IF strpos(body,new_size)>0 AND strpos(body,new_depth)>0 THEN patched:=body;
        ELSE
          IF EXISTS (SELECT FROM unnest(names) v WHERE strpos(body,v)>0)
             OR cardinality(string_to_array(body,size_anchor))<>2
             OR cardinality(string_to_array(body,depth_anchor))<>2
          THEN RAISE EXCEPTION 'unexpected Sales panel 1078 evaluation-request predecessor'; END IF;
          patched := replace(body,size_anchor,new_size);
          patched := replace(patched,depth_anchor,new_depth);
        END IF;
        IF EXISTS (SELECT FROM unnest(names) v WHERE cardinality(string_to_array(patched,v))<>3)
        THEN RAISE EXCEPTION 'partial Sales panel 1078 evaluation-request guard'; END IF;
      END IF;
    ELSE
      IF strpos(body,last_pin||','||suffix)>0 THEN patched:=body;
      ELSE
        IF cardinality(string_to_array(body,last_pin))<>expected+1
           OR EXISTS (SELECT FROM unnest(names) v WHERE strpos(body,v)>0)
        THEN RAISE EXCEPTION 'unexpected Sales panel 1078 admission predecessor %',fn; END IF;
        patched:=replace(body,last_pin,last_pin||','||suffix);
      END IF;
      IF EXISTS (SELECT FROM unnest(names) v
                  WHERE cardinality(string_to_array(patched,v))<>expected+1)
      THEN RAISE EXCEPTION 'partial Sales panel 1078 admission roster in %',fn; END IF;
    END IF;
    IF patched<>body THEN EXECUTE patched; END IF;
    IF (SELECT to_jsonb(p)-'prosrc' FROM pg_proc p WHERE p.oid=fn) IS DISTINCT FROM attrs
    THEN RAISE EXCEPTION 'Sales panel 1078 evaluation function privileges changed in %',fn; END IF;
  END LOOP;

  SELECT pg_get_functiondef(p.oid) INTO STRICT body FROM pg_proc p
   WHERE p.oid='public.collection_consume_evaluation_request_v2(uuid,text,text,text,text,text,text,text,bigint,uuid,text,text,text)'::regprocedure;
  IF EXISTS (SELECT FROM unnest(names) v WHERE strpos(body,v)>0)
  THEN RAISE EXCEPTION 'Sales panel 1078 roster leaked into the v2 job-row path'; END IF;

  SELECT pg_get_expr(conbin,conrelid) INTO STRICT body FROM pg_constraint
   WHERE conrelid='public.collection_jobs'::regclass
     AND conname='collection_synthetic_key_scope' AND contype='c';
  SELECT count(*) INTO registered FROM unnest(names) v WHERE strpos(body,v)>0;
  IF registered NOT IN (0,3)
  THEN RAISE EXCEPTION 'partial Sales panel 1078 synthetic-key registration'; END IF;
  IF registered=0 THEN
    ALTER TABLE public.collection_jobs DROP CONSTRAINT collection_synthetic_key_scope;
    EXECUTE format('ALTER TABLE public.collection_jobs ADD CONSTRAINT collection_synthetic_key_scope CHECK ((%s)%s) NOT VALID',
                   body,predicates);
  END IF;
  SELECT pg_get_expr(conbin,conrelid) INTO STRICT body FROM pg_constraint
   WHERE conrelid='public.collection_jobs'::regclass
     AND conname='collection_synthetic_key_scope' AND contype='c';
  IF EXISTS (SELECT FROM unnest(names) v WHERE cardinality(string_to_array(body,v))<>2)
  THEN RAISE EXCEPTION 'Sales panel 1078 synthetic-key registration is partial or duplicated'; END IF;
END $register$;

DO $restore_acl$
DECLARE state record;
BEGIN
 SELECT * INTO STRICT state FROM eval_1078_acl;
 IF NOT state.had_create THEN REVOKE CREATE ON SCHEMA public FROM lab_arena_owner; END IF;
 IF (SELECT nspacl FROM pg_namespace WHERE nspname='public') IS DISTINCT FROM state.nspacl THEN
   RAISE EXCEPTION 'public schema privileges changed';
 END IF;
END $restore_acl$;
NOTIFY pgrst,'reload schema';
COMMIT;
-- Keep the access-exclusive lock out of the existing-row scan.
ALTER TABLE public.collection_jobs VALIDATE CONSTRAINT collection_synthetic_key_scope;
