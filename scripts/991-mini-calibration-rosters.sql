-- Hosted Mini fit and event audit for Poet mini-mopd-calibration-2026-12-16. Registration only:
-- each canary and each remainder needs its own signed queue selection.
BEGIN;
SET LOCAL search_path=pg_catalog;
SET LOCAL lock_timeout='5s';
SET LOCAL statement_timeout='60s';
SELECT pg_advisory_xact_lock(hashtextextended('lab-arena-claim-control',0));
SELECT pg_advisory_xact_lock(hashtextextended('collection_claim:finney:71',0));

CREATE TEMP TABLE eval_991_acl ON COMMIT DROP AS
 SELECT nspacl,has_schema_privilege('lab_arena_owner','public','CREATE') AS had_create
 FROM pg_namespace WHERE nspname='public';
GRANT CREATE ON SCHEMA public TO lab_arena_owner;

DO $register$
DECLARE
  prior_a constant text := 'pool-5e7157aedc83fa8f0bec09634abbb23eaf647d483e379ef9824c84e9da261463';
  prior_b constant text := 'pool-6c75559e49e57c4a99a1443c469a93f615a49b0bde35c906dcf27b9de115b017';
  harness constant text := '8f6c9ab53b3c4620a4b47ff008a686759bdf3edc';
  terms constant text := 'sha256:1655fcba4ba721aa1559c073e1430853450b1771ebf2dea7c74c5a74c4768df1';
  r record;
  scope record;
  scenarios jsonb;
  models_list jsonb;
  routes jsonb;
  caps jsonb;
  zero_prices jsonb;
  ids text[] := '{}';
  digests text[] := '{}';
  predicates text := '';
  prior_c constant text := 'pool-d8e1159bb71036eaf38d03468cd968d2dabc7099e7a5cce5c50462604a08a473';
  predecessor text;
  extended text;
  body text;
  attrs jsonb;
  f regprocedure;
  expected integer;
  dispatch constant regprocedure :=
    'public.collection_dispatch_vault_reservation_v1(uuid,text,text,text,text,text,text,text,bigint,uuid)'::regprocedure;
  registered integer;
  ceiling bigint := 0;
BEGIN
  FOR r IN SELECT * FROM (VALUES
    ('pool-74940dad096696efc6cabeb4e080f5983d7d94c9899ecfab05bc78a532e182d4','MC1','thinkingmachines/inkling-2-mini','primeintellect/flex',1000,
     '79c9012e258449252badf280c9f0107c4e95231f5db230c1cd59a0b72d338f7a','e0cc239541ada7d339885e86dd951c9d89e23430c9a34672a48f5fbab1e417e4'),
    ('pool-867e5dbd1f5cfd8e056ea7a3416fe9c682e0f1f03060f667732ac604bf11352a','MC2','thinkingmachines/inkling-2-mini','primeintellect/flex',1000,
     'a3dcb30eaffca02ffd6a7bf4ac0f89c68ecb646d8d717f18dfb498eadd25daf6','db76615366ba5d3df8333584107bbbc33dc5bd99088f5d168eb28397c2399c05'),
    ('pool-53c0ab5542e501f9d25eb40bbbd372b17b10f115e0771547c82e7ab0dd4f0a6a','MC3','thinkingmachines/inkling-2-mini','primeintellect/flex',1000,
     '19a5ab59323fa82105e192a93d9a846ad36ed3e163e8d084993c6f111cd0a846','caa1151a2dca30cf5be6ae54af66edfc45fd648c379265842274f5ccff1ffdab'),
    ('pool-6e1bc0f918a2011e9524df23a363147c06d7e970410837b9e6f85e8b59539c16','MC4','thinkingmachines/inkling-2-mini','primeintellect/flex',1000,
     '87fae50bb7907571d38aa91fe39a1df46207f1836ebe79ca72b1114b0ea5fbf9','09d2aa26158f5fd938524feab203495d8dd46789240f2f1efd8418c651800ff2'),
    ('pool-d4c51b888317732b33d6cada70bbf0d9a908fba7f2cdf3cbc203a21eb18f488a','MC5','thinkingmachines/inkling-2-mini','primeintellect/flex',1000,
     'b398c1a7444faf9b22006ba8f1d254146a15c5bc0fc85dce8cc46804cb2bacde','24f8a8e50976ce0e27ed1693b98e7b0c8833e4b4ccf8ffe811e91997b715f87d'),
    ('pool-79aa6ef7b0ccb73903ce1c35c566f7066825703abdee6c2264ae823874b5020b','MC6','thinkingmachines/inkling-2-mini','primeintellect/flex',1000,
     '6f356bbb68ca628f49d58b20a3c6e3c92c9c0909736ae6cebc96bd9307001d67','2cea4a6a861d5829a64709f9a5564e71c0fd8b8da3e640806c6f1d7a9ce6a7e3'),
    ('pool-5b74bad92ed32e68a438d091a6d503b445b5f2f6b54c0da62e9cc1ca5203641c','MC7','thinkingmachines/inkling-2-mini','primeintellect/flex',1000,
     '9a5ce095ef9d519a641d3786d28e38bb03c67927fc3109d4dee6ed2237f685b5','24e63d082643499e4ca12ec8bdf917e0f37b521fad23f5cc4e743e70464aa5bc'),
    ('pool-9ab6d22e6430cd5a16ef6163479ab7bede151f1bc17e8a02864bcc849e50563b','MC8','thinkingmachines/inkling-2-mini','primeintellect/flex',1000,
     '3e1849af31cfbb2ac30c8b2075ecd37b5d2688e62fe292f34d3b64762e226a17','c51a690dda0e3ec0080673501860d4e1c35398b952a110961047b397d0bc05d9')
  ) AS pins(bid,prefix,model,route,cap,canary,remainder) LOOP
    ids := array_append(ids,r.bid);
    IF r.model<>'thinkingmachines/inkling-2-mini' OR r.route<>'primeintellect/flex' OR r.cap<>1000
    THEN RAISE EXCEPTION 'unexpected calibration route or cap'; END IF;
    ceiling := ceiling + 10*r.cap;
    SELECT jsonb_agg(format('%s-s%s',r.prefix,i) ORDER BY i),jsonb_agg(r.model ORDER BY i)
      INTO scenarios,models_list FROM generate_series(1,10) AS slots(i);
    routes := jsonb_build_object(r.model,r.route);
    caps := jsonb_build_object(r.model,r.cap);
    zero_prices := jsonb_build_object(r.model,0);
    INSERT INTO public.collection_evaluation_rosters
      (batch_id,namespace,purpose,route_map,slot_caps,canary_slots,max_unique_requests)
    VALUES (r.bid,'evaluation','evaluation_chat_v1',routes,caps,ARRAY[0,1],64)
    ON CONFLICT (batch_id) DO NOTHING;
    IF NOT EXISTS (
      SELECT FROM public.collection_evaluation_rosters e WHERE e.batch_id=r.bid
        AND (e.namespace,e.purpose,e.route_map,e.slot_caps,e.canary_slots,e.max_unique_requests)
          = ('evaluation','evaluation_chat_v1',routes,caps,ARRAY[0,1],64)
    ) THEN RAISE EXCEPTION 'calibration roster conflict %',r.prefix; END IF;

    INSERT INTO public.collection_batches
      (batch_id,mode,harness_commit,scenario_ids,models,prices,budgets,experiment_terms_hash)
    VALUES (r.bid,'live',harness,scenarios,models_list,zero_prices,caps,terms)
    ON CONFLICT (batch_id) DO NOTHING;
    IF NOT EXISTS (
      SELECT FROM public.collection_batches b WHERE b.batch_id=r.bid
        AND (b.mode,b.harness_commit,b.scenario_ids,b.models,b.prices,b.budgets,b.experiment_terms_hash)
          = ('live',harness,scenarios,models_list,zero_prices,caps,terms)
    ) THEN RAISE EXCEPTION 'calibration batch conflict %',r.prefix; END IF;

    FOR scope IN SELECT * FROM (VALUES
      (r.canary,format('SN71 calibration %s %s canary, slots 0-1',r.prefix,substr(r.bid,6,8)),2),
      (r.remainder,format('SN71 calibration %s %s remainder, slots 2-9',r.prefix,substr(r.bid,6,8)),8)
    ) AS approved(digest,description,n) LOOP
      digests := array_append(digests,scope.digest);
      INSERT INTO arena_ops.approved_scopes(scope_sha256,purpose,slot_count,max_spend_microusd)
      VALUES (scope.digest,scope.description,scope.n,r.cap*scope.n)
      ON CONFLICT (scope_sha256) DO NOTHING;
      IF NOT EXISTS (
        SELECT FROM arena_ops.approved_scopes a WHERE a.enabled AND a.scope_sha256=scope.digest
          AND (a.purpose,a.slot_count,a.max_spend_microusd)=(scope.description,scope.n,r.cap*scope.n)
      ) THEN RAISE EXCEPTION 'calibration scope conflict %',r.prefix; END IF;
    END LOOP;

    predicates := predicates || format($check$
        OR (batch_id=%L AND mode='live' AND slot BETWEEN 0 AND 9 AND attempt=1
            AND scenario_id=%L||(slot+1)::text AND model=%L
            AND budget_microusd=%s AND deepline_key_id IS NULL
            AND reward_rate_bps IS NOT DISTINCT FROM 13000)$check$,
        r.bid,r.prefix||'-s',r.model,r.cap);
  END LOOP;
  IF (SELECT count(DISTINCT v) FROM unnest(ids) v) <> 8
     OR (SELECT count(DISTINCT v) FROM unnest(digests) v) <> 16 OR ceiling <> 80000
  THEN RAISE EXCEPTION 'calibration registration count or ceiling changed'; END IF;

  -- Append to 990's exact tail. Dispatch only contains its Mini entries. The two
  -- occurrences in consume enforce both ten slots and exactly one turn.
  FOR f,expected IN SELECT * FROM (VALUES
    ('public.collection_governed_claim_v1(uuid,text,text,text,text,jsonb,jsonb,jsonb,jsonb,text,text,bigint,jsonb)'::regprocedure,1),
    ('public.collection_verified_generator_bill_v1(uuid)'::regprocedure,1),
    ('public.collection_reward_job_guard_v1()'::regprocedure,2),
    ('public.collection_evaluation_release_v1(text)'::regprocedure,2),
    ('public.collection_held_evaluation_draws_v1()'::regprocedure,1),
    ('public.collection_evaluation_job_guard_v1()'::regprocedure,1),
    ('public.collection_consume_evaluation_request_v1(uuid,text,text,text,text,text,text,text,bigint,uuid,text,text,text,text)'::regprocedure,2),
    (dispatch,1)
  ) AS target(fn,n) LOOP
    SELECT pg_get_functiondef(p.oid),to_jsonb(p)-'prosrc' INTO STRICT body,attrs
      FROM pg_proc p WHERE p.oid=f AND p.proowner='lab_arena_owner'::regrole;
    predecessor := CASE WHEN f=dispatch THEN format('%L,%L',prior_a,prior_b)
                        ELSE format('%L,%L',prior_b,prior_c) END;
    IF cardinality(string_to_array(body,predecessor))<>expected+1
    THEN RAISE EXCEPTION 'unexpected 990 predecessor in %',f; END IF;
    IF f=dispatch AND strpos(body,format('(p_model=%L AND p_route=%L AND j.batch_id NOT IN (',
        'thinkingmachines/inkling-2-mini','primeintellect/flex'))=0
    THEN RAISE EXCEPTION 'unexpected Mini dispatch predicate'; END IF;
    SELECT predecessor||','||string_agg(quote_literal(v),',' ORDER BY i) INTO extended
      FROM unnest(ids) WITH ORDINALITY AS t(v,i);
    IF cardinality(string_to_array(body,extended))=expected+1 THEN
      IF EXISTS (SELECT FROM unnest(ids) v WHERE strpos(replace(body,extended,''),v)>0)
      THEN RAISE EXCEPTION 'extra calibration predicate in %',f; END IF;
      CONTINUE;
    END IF;
    IF EXISTS (SELECT FROM unnest(ids) v WHERE strpos(body,v)>0)
    THEN RAISE EXCEPTION 'partial calibration predicate in %',f; END IF;
    EXECUTE replace(body,predecessor,extended);
    IF (SELECT to_jsonb(p)-'prosrc' FROM pg_proc p WHERE p.oid=f) IS DISTINCT FROM attrs
    THEN RAISE EXCEPTION 'evaluation function privileges changed in %',f; END IF;
  END LOOP;
  SELECT pg_get_functiondef(p.oid) INTO STRICT body FROM pg_proc p
   WHERE p.oid='public.collection_consume_evaluation_request_v2(uuid,text,text,text,text,text,text,text,bigint,uuid,text,text,text)'::regprocedure;
  IF EXISTS (SELECT FROM unnest(ids) v WHERE strpos(body,v)>0)
  THEN RAISE EXCEPTION 'calibration roster leaked into v2 job-row path'; END IF;

  SELECT pg_get_expr(conbin,conrelid) INTO STRICT body FROM pg_constraint
   WHERE conrelid='public.collection_jobs'::regclass
     AND conname='collection_synthetic_key_scope' AND contype='c';
  SELECT count(*) INTO registered FROM unnest(ids) v WHERE strpos(body,v)>0;
  IF registered NOT IN (0,8) OR strpos(body,prior_a)=0 OR strpos(body,prior_b)=0
  THEN RAISE EXCEPTION 'unexpected calibration synthetic-key predicate'; END IF;
  IF registered=0 THEN
    ALTER TABLE public.collection_jobs DROP CONSTRAINT collection_synthetic_key_scope;
    EXECUTE format('ALTER TABLE public.collection_jobs ADD CONSTRAINT collection_synthetic_key_scope CHECK ((%s)%s) NOT VALID',
                   body,predicates);
  END IF;
END $register$;

DO $restore_acl$
DECLARE state record;
BEGIN
 SELECT * INTO STRICT state FROM eval_991_acl;
 IF NOT state.had_create THEN REVOKE CREATE ON SCHEMA public FROM lab_arena_owner; END IF;
 IF (SELECT nspacl FROM pg_namespace WHERE nspname='public') IS DISTINCT FROM state.nspacl THEN
   RAISE EXCEPTION 'public schema privileges changed';
 END IF;
END $restore_acl$;
NOTIFY pgrst,'reload schema';
COMMIT;
ALTER TABLE public.collection_jobs VALIDATE CONSTRAINT collection_synthetic_key_scope;
