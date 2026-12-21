-- Poet Sales 1000 #227 A140 pilot judge-review registrations.
-- Register only the three 12-slot controls and two 262-slot main judge rosters.
-- All 34 receipt windows remain disabled; Kimi tie cases are not part of this migration.
BEGIN;
SET LOCAL search_path=pg_catalog;
SET LOCAL lock_timeout='5s';
SET LOCAL statement_timeout='60s';
SELECT pg_advisory_xact_lock(hashtextextended('lab-arena-claim-control',0));
SELECT pg_advisory_xact_lock(hashtextextended('collection_claim:finney:71',0));

CREATE TEMP TABLE eval_1064_acl ON COMMIT DROP AS
 SELECT nspacl,has_schema_privilege('lab_arena_owner','public','CREATE') AS had_create
 FROM pg_namespace WHERE nspname='public';
GRANT CREATE ON SCHEMA public TO lab_arena_owner;

DO $register$
DECLARE
  inventory constant text := $pins${"batch":"pool-9adf2d751b7628638b04242a06a09cc40a12ff1fe818bac5d1883611c4d8e729","prefix":"J01227","model":"anthropic/claude-opus-5.5","route":"google-vertex/global","cap":46000,"count":12,"scopes":["158bdaa9098e47855123441f773a964653c921a5ea28aa8bb970ed41275f22e6","4ccc75a353e93967655ed0391ecaf17b55eb411d8c0ee90d38b07d6b5b0e1ccb"],"source":"1eadf554e95347570273d3fcf784711595f87dcb"}
{"batch":"pool-5062137e34aa70e1e1b40ec9387c38991498e4edb91adde635472373c2734a59","prefix":"J02227","model":"qwen/qwen3.8-27b","route":"coreweave/fp8","cap":4200,"count":12,"scopes":["b92309ebbaa2dddb8b201e379c357ae731b5625b9b5181713b4f489ca63ec79d","f599009d42dcf440bf5ba9dd2b5ff5a1aef9756adac5aaf4561c5fcf2932f858"],"source":"1eadf554e95347570273d3fcf784711595f87dcb"}
{"batch":"pool-ed1e8b07bd62f2de2f3079f740cdea76ab893624c53739fd46bc0076f60082c7","prefix":"J03227","model":"moonshotai/kimi-k3.1-pro","route":"deepinfra/bf16","cap":26000,"count":12,"scopes":["80bc75474d706e38c195c73b0e9571a7c7bbe5a12389855b62a5bb26f438b72a","f2b32a270b06844e27ecb569d2ced339760ab0c55a47ddafda0dc0e68f4f57c1"],"source":"1eadf554e95347570273d3fcf784711595f87dcb"}
{"batch":"pool-f7f7b893cf545a9c82d78f23aa4711377e78ee3e1b72885bdde5439c31a4b2b1","prefix":"J11227","model":"anthropic/claude-opus-5.5","route":"google-vertex/global","cap":46000,"count":262,"scopes":["200099aca2c6940db4d0f08ca3920e5f33254f5ed8d5ce6b65c00da68328ae64","0eb14965fb1ee6e3bf12420681d762d197ec319255c4a3d5b29d6eb55c635bc0","267f68fdbea0092894d0847f13655ca1c97db7fdf7df243fb893b40fd5d35b70","76b18e46cc54998ebe47d8346647fc0b55c4087fe27593614d17df7e41c61847","93e6ff7bde771bf2dd10a4240dfbb53d63f9d3279c18fe05617d5a4f62b095af","7097e6cb862be565369bdfaf1c2cfa30c28c990dfabc3042183294380aa19c62","c1e2db5d8b9a61e85d97ec1b75414e0c5d0f853947007c020437d3211df91660","30bbf3550ef14c6184ca6e4984ce8ccac359320af3fcb926d7b61453a1fd15bb","de4118d98b15dbd04efb17e44ea3410d1cdf65b5273d58cd4cdcc172d0640cb8","fb4032b4e210f9cfa36f8fdd8d9096f30cc552d6a06e817c7c54de10dc1b0ccb","f14c273a8e0bccbd6ff6166e251e6013b2fd5cd063e7454286c4262953288651","810aa2b20c18c8d955c09f77a427bae29e08b2ab3003d5f3901e9bfb8ad0c022","f961d916c781b0d4580339685197302ac0bbe2f44281cc52334053fd83fdc581","200407f7062fea777880b35c7485c489b28d58f7e3aa7ea54f0b5b9d2eb75f45"],"source":"1eadf554e95347570273d3fcf784711595f87dcb"}
{"batch":"pool-b3e7f9de0feeda57f7e6fdfd5a6e8144baef746e3e3f0105e845066d52c02d8e","prefix":"J12227","model":"qwen/qwen3.8-27b","route":"coreweave/fp8","cap":4200,"count":262,"scopes":["49203cea8e4cad0e4512e1b1b7becf30fe1a9139b26d73197094ba29e1f3d241","873aa7cc2759605139dd802d246d39b7289fdd51d6d2ae23b42c5a63a4ef3b55","4d67cf10033326b544c5389d2d17b0783d0d0f24fce17fe21e7d162a15f33a50","d8fb1bb91c050f22f22705f10398eeea7c7ef871ebae0b92a1199fb912d307bb","9271ecdcb62ef1ac4069af9fb8f3a22cc8887ecc98799930f7e08a7f756cae6a","89e338fcb4c51f5c085afcac99f1c181b4c32f2a5a8b124be122f903d37d4b6c","b83beb0893cfe4134d72e45fd701c064ee92c48b02459cb871db3491419f0978","36c62c1f196eebd088e65fb0503788b36fb6f86d9475f6d3de01d08e7c7afb98","e39650c42840abe698131a683b7428fc6d364cbe00f6fbe784d37ddcff2e4167","15f6799744374a4131bd5b88f2729ee67c770921b2e5673584553f915005848d","ef26db1eb43670bf01b6234e3a4b3a11a3f90924cc7a488eae3b5299b1827413","d6b30c56f0de549f23590fc0477b699052db40e59fb45ba897017d691b2c0b35","4f9f3aaa1ad5d931801bcc272382ab1fe516569543156b4e83f98c14463915b7","b307d0517e3d6eaac03476a3e72b8afd872dbf2ff8424779ceaf91121768180b"],"source":"1eadf554e95347570273d3fcf784711595f87dcb"}$pins$;
  expected_inventory_sha256 constant text := '5b9ca551d08ac666f5c278617f1f86e13360fa44977666c73acd8b5614f628b8';
  expected_prefixes constant text[] := ARRAY['J01227','J02227','J03227','J11227','J12227'];
  expected_caps constant bigint[] := ARRAY[46000,4200,26000,46000,4200];
  expected_counts constant integer[] := ARRAY[12,12,12,262,262];
  last_pin constant text := quote_literal('pool-bf2bee23cc64986d82249e727ba86caf6ff94769f52b784269a7c2b152847c6a');
  terms constant text := 'sha256:1655fcba4ba721aa1559c073e1430853450b1771ebf2dea7c74c5a74c4768df1';
  r record; scope record; fn regprocedure; expected integer;
  names text[] := '{}'; hashes text[] := '{}'; suffix text := '';
  scenarios jsonb; models_list jsonb; routes jsonb; caps jsonb; zero_prices jsonb;
  -- 1058 prepended individual Sales 1000 cases to both guards. Pin its first case.
  first_sales constant text := format(' WHEN b.batch_id=%L THEN ',
    'pool-3b60263b236ee1768a047bff2c33f9fe23f40fd537cab004ddc1d97c54fc1d12');
  size_anchor constant text := 'OR (CASE'||first_sales||'total<>40';
  depth_anchor constant text := 'IF turn_number >= (CASE'||first_sales||'1 ';
  sizes text := ''; depths text := ''; predicates text := '';
  body text; attrs jsonb; patched text; new_size text; new_depth text;
  total_slots integer := 0; total_scopes integer := 0; total_budget bigint := 0;
  row_index integer := 0; registered integer;
BEGIN
  IF encode(sha256(convert_to(inventory,'UTF8')),'hex') <> expected_inventory_sha256 THEN
    RAISE EXCEPTION 'A140 binding payload differs from the reviewed inventory';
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
    THEN RAISE EXCEPTION 'A140 roster binding is invalid for %',r.prefix; END IF;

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
    ) THEN RAISE EXCEPTION 'A140 native roster differs for %',r.prefix; END IF;

    FOR scope IN
      SELECT id,
             format('A140 #227 judge review %s %s window %s',r.prefix,substr(r.batch,6,12),i) AS label,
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
      ) THEN RAISE EXCEPTION 'A140 disabled scope differs for % window %',r.prefix,scope.label; END IF;
    END LOOP;

    sizes := sizes || format(' WHEN b.batch_id=%L THEN total<>%s',r.batch,r.count);
    depths := depths || format(' WHEN b.batch_id=%L THEN 1',r.batch);
    predicates := predicates || format($check$
      OR (batch_id=%L AND slot BETWEEN 0 AND %s AND model=%L AND mode='live' AND attempt=1
          AND scenario_id=%L||(slot+1)::text AND budget_microusd=%s
          AND deepline_key_id IS NULL AND reward_rate_bps IS NOT DISTINCT FROM 13000)$check$,
          r.batch,r.count-1,r.model,r.prefix||'-s',r.cap);
  END LOOP;

  IF row_index<>5 OR (SELECT count(DISTINCT v) FROM unnest(names) v)<>5
     OR (SELECT count(DISTINCT v) FROM unnest(hashes) v)<>34
     OR total_slots<>560 OR total_scopes<>34 OR total_budget<>14066800
     OR EXISTS (SELECT FROM public.collection_selected_slots WHERE batch_id=ANY(names))
     OR EXISTS (SELECT FROM public.collection_jobs WHERE batch_id=ANY(names))
     OR EXISTS (SELECT FROM arena_ops.priority_audit WHERE scope_sha256=ANY(hashes) AND applied)
  THEN RAISE EXCEPTION 'A140 inventory totals, uniqueness or prior activity differ'; END IF;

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
        new_size := 'OR (CASE'||sizes||first_sales||'total<>40';
        IF strpos(body,new_size)>0 THEN patched:=body;
        ELSE
          IF EXISTS (SELECT FROM unnest(names) v WHERE strpos(body,v)>0)
             OR cardinality(string_to_array(body,size_anchor))<>2
          THEN RAISE EXCEPTION 'unexpected A140 evaluation-size predecessor'; END IF;
          patched := replace(body,size_anchor,new_size);
        END IF;
        IF EXISTS (SELECT FROM unnest(names) v WHERE cardinality(string_to_array(patched,v))<>2)
        THEN RAISE EXCEPTION 'partial A140 evaluation-size guard'; END IF;
      ELSE
        new_size := 'OR (CASE'||sizes||first_sales||'total<>40';
        new_depth := 'IF turn_number >= (CASE'||depths||first_sales||'1 ';
        IF strpos(body,new_size)>0 AND strpos(body,new_depth)>0 THEN patched:=body;
        ELSE
          IF EXISTS (SELECT FROM unnest(names) v WHERE strpos(body,v)>0)
             OR cardinality(string_to_array(body,size_anchor))<>2
             OR cardinality(string_to_array(body,depth_anchor))<>2
          THEN RAISE EXCEPTION 'unexpected A140 evaluation-request predecessor'; END IF;
          patched := replace(body,size_anchor,new_size);
          patched := replace(patched,depth_anchor,new_depth);
        END IF;
        IF EXISTS (SELECT FROM unnest(names) v WHERE cardinality(string_to_array(patched,v))<>3)
        THEN RAISE EXCEPTION 'partial A140 evaluation-request guard'; END IF;
      END IF;
    ELSE
      IF strpos(body,last_pin||','||suffix)>0 THEN patched:=body;
      ELSE
        IF cardinality(string_to_array(body,last_pin))<>expected+1
           OR EXISTS (SELECT FROM unnest(names) v WHERE strpos(body,v)>0)
        THEN RAISE EXCEPTION 'unexpected A140 admission predecessor %',fn; END IF;
        patched:=replace(body,last_pin,last_pin||','||suffix);
      END IF;
      IF EXISTS (SELECT FROM unnest(names) v
                  WHERE cardinality(string_to_array(patched,v))<>expected+1)
      THEN RAISE EXCEPTION 'partial A140 admission roster in %',fn; END IF;
    END IF;
    IF patched<>body THEN EXECUTE patched; END IF;
    IF (SELECT to_jsonb(p)-'prosrc' FROM pg_proc p WHERE p.oid=fn) IS DISTINCT FROM attrs
    THEN RAISE EXCEPTION 'A140 evaluation function privileges changed in %',fn; END IF;
  END LOOP;

  SELECT pg_get_functiondef(p.oid) INTO STRICT body FROM pg_proc p
   WHERE p.oid='public.collection_consume_evaluation_request_v2(uuid,text,text,text,text,text,text,text,bigint,uuid,text,text,text)'::regprocedure;
  IF EXISTS (SELECT FROM unnest(names) v WHERE strpos(body,v)>0)
  THEN RAISE EXCEPTION 'A140 roster leaked into the v2 job-row path'; END IF;

  SELECT pg_get_expr(conbin,conrelid) INTO STRICT body FROM pg_constraint
   WHERE conrelid='public.collection_jobs'::regclass
     AND conname='collection_synthetic_key_scope' AND contype='c';
  SELECT count(*) INTO registered FROM unnest(names) v WHERE strpos(body,v)>0;
  IF registered NOT IN (0,5)
  THEN RAISE EXCEPTION 'partial A140 synthetic-key registration'; END IF;
  IF registered=0 THEN
    ALTER TABLE public.collection_jobs DROP CONSTRAINT collection_synthetic_key_scope;
    EXECUTE format('ALTER TABLE public.collection_jobs ADD CONSTRAINT collection_synthetic_key_scope CHECK ((%s)%s) NOT VALID',
                   body,predicates);
  END IF;
END $register$;

DO $restore_acl$
DECLARE state record;
BEGIN
 SELECT * INTO STRICT state FROM eval_1064_acl;
 IF NOT state.had_create THEN REVOKE CREATE ON SCHEMA public FROM lab_arena_owner; END IF;
 IF (SELECT nspacl FROM pg_namespace WHERE nspname='public') IS DISTINCT FROM state.nspacl THEN
   RAISE EXCEPTION 'public schema privileges changed';
 END IF;
END $restore_acl$;
NOTIFY pgrst,'reload schema';
COMMIT;
-- Keep the access-exclusive lock out of the existing-row scan.
ALTER TABLE public.collection_jobs VALIDATE CONSTRAINT collection_synthetic_key_scope;
