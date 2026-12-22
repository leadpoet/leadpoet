-- Poet Sales 1000 #227 primary writing panel registration.
-- Register two 262-slot primary readers; all 28 receipt windows stay disabled.
BEGIN;
SET LOCAL search_path=pg_catalog;
SET LOCAL lock_timeout='5s';
SET LOCAL statement_timeout='60s';
SELECT pg_advisory_xact_lock(hashtextextended('lab-arena-claim-control',0));
SELECT pg_advisory_xact_lock(hashtextextended('collection_claim:finney:71',0));

CREATE TEMP TABLE eval_1081_acl ON COMMIT DROP AS
 SELECT nspacl,has_schema_privilege('lab_arena_owner','public','CREATE') AS had_create
 FROM pg_namespace WHERE nspname='public';
GRANT CREATE ON SCHEMA public TO lab_arena_owner;

DO $register$
DECLARE
  inventory constant text := $pins${"batch":"pool-1093d7b42572456f80f0b2bc1850805a0d91524734803986906ad18799a2da1a","prefix":"J20227","model":"anthropic/claude-opus-5.5","route":"google-vertex/global","cap":46000,"count":262,"scopes":["37c3959d83e4cadb28993527c1ed35e704206601409f14412de855549c6c18fb","e3aa80dc109803ee8f059faa013e9df1a99d3d4999433c07026f4f9fe270ccc5","b15aeb65d3846c4fad8f0eb35f0d531282818bf9473238b8568bf3436af3b83a","2bab9590a8528c8f75331b418293be449f04f758f0b022be0e4c5137910e8c80","fbc16fb23a03233b35cbffab66fb822ec35fdde5f8f08c2651be7fcaf2e7037a","9ed5c915e78a7c0062c12407ee7147f9150f9847156ae4c075733b1d870278cb","8fc5025adab9c097b56216a90e1c1d9624b2667abbd5d8950ba449cacc079ecb","369efb2ac3a283f1fa32faca1192d958b23ecf0eac9db03cc31d7e073410ac75","e0b8a87dee688125773553f24657e57fc7b147f459a80c8bfd8a143f15aca4ad","7f14c76f6d5bf8bf8dd9b896674e40140fee486336764f7014e770d5a4fc794d","48e3797981e5312fc3932ad61e9283da3d122d98b43b12c9caeb0bc5344377db","6672603deaba462f3f9ba1451f6384ce9ac5b5f1c1eb4cc7b89e8e1925ee9188","5e12d04df1e03c9dc03ac9cbcefc1e3c2fdc19c5e99d4c5356df78150469dc27","e9f17107e817684a2e7ccbceb161af384fb82170c755774f0ac1c51e1925f8a5"],"source":"bb73fd912f91e8b53fff419371763dc2fb8e672d"}
{"batch":"pool-5f0b075458e21755dde880ff0ea18509cbe22aae1d07e6179006311849b79d13","prefix":"J21227","model":"openai/gpt-6.1-terra","route":"azure","cap":27000,"count":262,"scopes":["1277edd1fbc7c0f59afd1b7c42e21117eddc118573df1713e5e4a6dcfd70e180","22913c0709fc9550cb3a183c3c0c5da72625f6534afaf9cee4daf86940a1ad20","bbd91d0696c9fa1c81253f51dd29ab0c63ec7a561e27e75d53e69c58f27ee19c","b5fed58047cd47a70350945228a037f222d6c2ef9da0e1f663caa130c04325f2","436a1489dd47c70c406964014fb1e92894dae9f7c297efce10b4b94ca6df263c","ba1f67fa45e165e917c8c6f6867e147aa5780c6f1ea058c91ae8948305d78fe6","774a939b9cf743fb71732cd0dfd911815cb8b94d62b0a53d4e95be85bf70f170","fc94312d317b0227c7bf672e263b4235dd106d58f4bb11540ea4b14af039dbc6","f32c7d66e5884ca1791b92629902857d0df704b1920adcc1e655349c87946501","6773c164e9a697f814c6163d97e6070f1992a229c0ee120d30c8a9921e230b82","45edf54acca2d708cdd65c2570062fa59054c9ce7f52dbce3dfb2e78bdbc8bc2","ea35b954c306f5dde63d4bc58156c4d9007d0e0be49047e99870ae5099dc0514","96313a6cad50630c26264b74a805d953ece8cf321f4962dd85af8d277a185f3b","3ed963c9b8e6e8541bd97fdce4d5731248d7b79f4050dcaa7bc01828cab5d2b3"],"source":"bb73fd912f91e8b53fff419371763dc2fb8e672d"}$pins$;
  expected_inventory_sha256 constant text := '8174e467dc3257f72b20d9049311ee296a4d5bca840c05aa069f59583ea6ac43';
  expected_prefixes constant text[] := ARRAY['J20227','J21227'];
  expected_caps constant bigint[] := ARRAY[46000,27000];
  expected_counts constant integer[] := ARRAY[262,262];
  -- All predecessor batches through the complete screen remain in the live guards.
  predecessor_batches constant text[] := ARRAY['pool-9adf2d751b7628638b04242a06a09cc40a12ff1fe818bac5d1883611c4d8e729','pool-5062137e34aa70e1e1b40ec9387c38991498e4edb91adde635472373c2734a59','pool-ed1e8b07bd62f2de2f3079f740cdea76ab893624c53739fd46bc0076f60082c7','pool-f7f7b893cf545a9c82d78f23aa4711377e78ee3e1b72885bdde5439c31a4b2b1','pool-b3e7f9de0feeda57f7e6fdfd5a6e8144baef746e3e3f0105e845066d52c02d8e','pool-0649b0c262a340c68339ae3bfb59995c2682ddc36eca05d43dd522df7ad582e2','pool-2233e260bcbc98b2ca6cdf1fa61da76133cfb72f2478c675596f51ba359c83a8','pool-741efa1e53d7caa9c99db757251e8c14e95f36bf8208684376f31e2fd5bcceda','pool-3861a8e2a2553720a114d3038f2cd73a0af304c692bddec0f338fbe26ea5a14d','pool-fab068324a98e3e70d8e3e5584a7ac6089985f81e67de6a4f99929d1a0d1016f','pool-cccc42427eeabac8dd64b00f98dc39bafec34081833be60294230b70454821d8','pool-eb0a3f5d7e891f9efb0179e88372c3183dc5cebc1c7abfba7aaa9f8c27e6118c','pool-92fb702767eb8cfb40bcdf3737b02a30a2a262ee41003262ce5a847b8c580d2a','pool-506ab1c641889826bcde0ad312295e4aff9df8b3405f94e291664de088cc84e0','pool-4532ea10bbedf03e4c89caa6d0f26642cf9fb0c1c0bf08044599057ba9c92bb3','pool-ef93762a795c90ace8eb159e28261a1c9b6d86c0de8db12432516ccf5cffbefa','pool-fca9bd69355bef32129ea55c38a2f583986b72a4b0015499afed2603b6913ff2','pool-8d95428553e62470a2371546ce927f9857c73ef7f6de01ffb0305858a8c482df','pool-016b75a7e5f676778dc7192e5566fc06556eb302fb7dd8e29978488eacce3805'];
  predecessor_counts constant integer[] := ARRAY[12,12,12,262,262,12,12,12,12,12,12,12,12,12,12,12,12,12,12];
  last_pin constant text := quote_literal('pool-016b75a7e5f676778dc7192e5566fc06556eb302fb7dd8e29978488eacce3805');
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
    RAISE EXCEPTION 'Sales panel 1086 binding payload differs from the reviewed inventory';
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
    THEN RAISE EXCEPTION 'Sales panel 1086 roster binding is invalid for %',r.prefix; END IF;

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
    ) THEN RAISE EXCEPTION 'Sales panel 1086 native roster differs for %',r.prefix; END IF;

    FOR scope IN
      SELECT id,
             format('Primary panel #227 writing %s %s window %s',r.prefix,substr(r.batch,6,12),i) AS label,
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
      ) THEN RAISE EXCEPTION 'Sales panel 1086 disabled scope differs for % window %',r.prefix,scope.label; END IF;
    END LOOP;

    sizes := sizes || format(' WHEN b.batch_id=%L THEN total<>%s',r.batch,r.count);
    depths := depths || format(' WHEN b.batch_id=%L THEN 1',r.batch);
    predicates := predicates || format($check$
      OR (batch_id=%L AND slot BETWEEN 0 AND %s AND model=%L AND mode='live' AND attempt=1
          AND scenario_id=%L||(slot+1)::text AND budget_microusd=%s
          AND deepline_key_id IS NULL AND reward_rate_bps IS NOT DISTINCT FROM 13000)$check$,
          r.batch,r.count-1,r.model,r.prefix||'-s',r.cap);
  END LOOP;

  IF row_index<>2 OR (SELECT count(DISTINCT v) FROM unnest(names) v)<>2
     OR (SELECT count(DISTINCT v) FROM unnest(hashes) v)<>28
     OR total_slots<>524 OR total_scopes<>28 OR total_budget<>19126000
     OR EXISTS (SELECT FROM public.collection_selected_slots WHERE batch_id=ANY(names))
     OR EXISTS (SELECT FROM public.collection_jobs WHERE batch_id=ANY(names))
     OR EXISTS (SELECT FROM arena_ops.priority_audit WHERE scope_sha256=ANY(hashes) AND applied)
  THEN RAISE EXCEPTION 'Sales panel 1086 inventory totals, uniqueness or prior activity differ'; END IF;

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
          THEN RAISE EXCEPTION 'unexpected Sales panel 1086 evaluation-size predecessor'; END IF;
          patched := replace(body,size_anchor,new_size);
        END IF;
        IF EXISTS (SELECT FROM unnest(names) v WHERE cardinality(string_to_array(patched,v))<>2)
        THEN RAISE EXCEPTION 'partial Sales panel 1086 evaluation-size guard'; END IF;
      ELSE
        new_size := 'OR (CASE'||predecessor_sizes||sizes||first_sales||'total<>40';
        new_depth := 'IF turn_number >= (CASE'||predecessor_depths||depths||first_sales||'1 ';
        IF strpos(body,new_size)>0 AND strpos(body,new_depth)>0 THEN patched:=body;
        ELSE
          IF EXISTS (SELECT FROM unnest(names) v WHERE strpos(body,v)>0)
             OR cardinality(string_to_array(body,size_anchor))<>2
             OR cardinality(string_to_array(body,depth_anchor))<>2
          THEN RAISE EXCEPTION 'unexpected Sales panel 1086 evaluation-request predecessor'; END IF;
          patched := replace(body,size_anchor,new_size);
          patched := replace(patched,depth_anchor,new_depth);
        END IF;
        IF EXISTS (SELECT FROM unnest(names) v WHERE cardinality(string_to_array(patched,v))<>3)
        THEN RAISE EXCEPTION 'partial Sales panel 1086 evaluation-request guard'; END IF;
      END IF;
    ELSE
      IF strpos(body,last_pin||','||suffix)>0 THEN patched:=body;
      ELSE
        IF cardinality(string_to_array(body,last_pin))<>expected+1
           OR EXISTS (SELECT FROM unnest(names) v WHERE strpos(body,v)>0)
        THEN RAISE EXCEPTION 'unexpected Sales panel 1086 admission predecessor %',fn; END IF;
        patched:=replace(body,last_pin,last_pin||','||suffix);
      END IF;
      IF EXISTS (SELECT FROM unnest(names) v
                  WHERE cardinality(string_to_array(patched,v))<>expected+1)
      THEN RAISE EXCEPTION 'partial Sales panel 1086 admission roster in %',fn; END IF;
    END IF;
    IF patched<>body THEN EXECUTE patched; END IF;
    IF (SELECT to_jsonb(p)-'prosrc' FROM pg_proc p WHERE p.oid=fn) IS DISTINCT FROM attrs
    THEN RAISE EXCEPTION 'Sales panel 1086 evaluation function privileges changed in %',fn; END IF;
  END LOOP;

  SELECT pg_get_functiondef(p.oid) INTO STRICT body FROM pg_proc p
   WHERE p.oid='public.collection_consume_evaluation_request_v2(uuid,text,text,text,text,text,text,text,bigint,uuid,text,text,text)'::regprocedure;
  IF EXISTS (SELECT FROM unnest(names) v WHERE strpos(body,v)>0)
  THEN RAISE EXCEPTION 'Sales panel 1086 roster leaked into the v2 job-row path'; END IF;

  SELECT pg_get_expr(conbin,conrelid) INTO STRICT body FROM pg_constraint
   WHERE conrelid='public.collection_jobs'::regclass
     AND conname='collection_synthetic_key_scope' AND contype='c';
  SELECT count(*) INTO registered FROM unnest(names) v WHERE strpos(body,v)>0;
  IF registered NOT IN (0,cardinality(names))
  THEN RAISE EXCEPTION 'partial Sales panel 1086 synthetic-key registration'; END IF;
  IF registered=0 THEN
    ALTER TABLE public.collection_jobs DROP CONSTRAINT collection_synthetic_key_scope;
    EXECUTE format('ALTER TABLE public.collection_jobs ADD CONSTRAINT collection_synthetic_key_scope CHECK ((%s)%s) NOT VALID',
                   body,predicates);
  END IF;
  SELECT pg_get_expr(conbin,conrelid) INTO STRICT body FROM pg_constraint
   WHERE conrelid='public.collection_jobs'::regclass
     AND conname='collection_synthetic_key_scope' AND contype='c';
  IF EXISTS (SELECT FROM unnest(names) v WHERE cardinality(string_to_array(body,v))<>2)
  THEN RAISE EXCEPTION 'Sales panel 1086 synthetic-key registration is partial or duplicated'; END IF;
END $register$;

DO $restore_acl$
DECLARE state record;
BEGIN
 SELECT * INTO STRICT state FROM eval_1081_acl;
 IF NOT state.had_create THEN REVOKE CREATE ON SCHEMA public FROM lab_arena_owner; END IF;
 IF (SELECT nspacl FROM pg_namespace WHERE nspname='public') IS DISTINCT FROM state.nspacl THEN
   RAISE EXCEPTION 'public schema privileges changed';
 END IF;
END $restore_acl$;
NOTIFY pgrst,'reload schema';
COMMIT;
-- Keep the access-exclusive lock out of the existing-row scan.
ALTER TABLE public.collection_jobs VALIDATE CONSTRAINT collection_synthetic_key_scope;
