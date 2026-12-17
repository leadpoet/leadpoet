-- Frozen research, messaging and workflow diagnostics. Registration only:
-- each canary and each remainder needs its own signed queue selection.
BEGIN;
SET LOCAL search_path=pg_catalog;
SET LOCAL lock_timeout='5s';
SET LOCAL statement_timeout='60s';
SELECT pg_advisory_xact_lock(hashtextextended('lab-arena-claim-control',0));
SELECT pg_advisory_xact_lock(hashtextextended('collection_claim:finney:71',0));

CREATE TEMP TABLE eval_990_acl ON COMMIT DROP AS
 SELECT nspacl,has_schema_privilege('lab_arena_owner','public','CREATE') AS had_create
 FROM pg_namespace WHERE nspname='public';
GRANT CREATE ON SCHEMA public TO lab_arena_owner;

DO $register$
DECLARE
  prior_a constant text := 'pool-81eadb0733c0c5e41ba37615aa1227666f6988ac681034e3957d7d9f03dd2a09';
  prior_b constant text := 'pool-aabe5f72f79c86fe157462b24a5478f6c8e92ae406505cfb770bdc5538d45338';
  harness constant text := '6ddf696d279e6ecc85f8f5cfe23807e3cd145ce6';
  terms constant text := 'sha256:1655fcba4ba721aa1559c073e1430853450b1771ebf2dea7c74c5a74c4768df1';
  r record;
  scope record;
  scenarios jsonb;
  models_list jsonb;
  routes jsonb;
  caps jsonb;
  zero_prices jsonb;
  ids text[] := '{}';
  mini_ids text[] := '{}';
  digests text[] := '{}';
  predicates text := '';
  predecessor constant text := format('%L,%L',prior_a,prior_b);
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
    ('pool-385d7725cf66b9ef9c77a55a9cf8e294a59480c77a68e5a61dffe50d56f5329b','YR134','thinkingmachines/inkling-2-mini','primeintellect/flex',1000,
     'b84fc64c2b4c8c0b1d5cd0efc81d2dcbdcca2d0d120e79f46a0a903887d54c42','2023b992e052440065c6c634f2f3852c5e3ac9d97954785e78b4dec2cdbc2784'),
    ('pool-d6beb05c6a53ccf9eb03ca87a220045b72d9940977dbbea9a0a9f10b2f2020b1','YR135','thinkingmachines/inkling-2-mini','primeintellect/flex',1000,
     '672a24b075c0a7f8381c81230090b9e6edbc121fb26765f603de6381043ec0b7','90889388ada35ad201d8c2b7d188784821a8b2cb676ce2042a40c6b71c7f5549'),
    ('pool-be8e1261cc76d53d6e8ecc887864d6c0c9a7fd1a368d59a6b3c1e7eb8c49902c','YR129','openai/gpt-6-luna','azure',4500,
     '96bbb7b3bf07950ab5a78d40f3491efd2e2c405a0db85a7436d29335b7566bc3','fbe04faa29ed564b6a671c141a6323365b82fa439bafe789832f0c76157a1f05'),
    ('pool-516ba5acf2c7c19f9b69d961824ffce06088bf404fcbf95233417bdb41f9c947','YM134','thinkingmachines/inkling-2-mini','primeintellect/flex',1000,
     '3b40095be69feea2c733ff63da16a083a6d4ded3a4fafd066472285c1f1fa929','20443b0cf3dc9bedaa3647b269d6710f58d42dd8dc9f423ff7d56c52e5c4aafa'),
    ('pool-ea52753605949767bdacb0a3bb44bea5a31dc08330ca86fbc065b11460ef5158','YM135','thinkingmachines/inkling-2-mini','primeintellect/flex',1000,
     '2a65d5b458fcede8099f6761099016c1c856b30c81856d82a14d0e9d0b43e379','a76f9ea529ed59c40b5ac7b7fd37259b21db59f90aa4fdc4c967b7e6cbff8978'),
    ('pool-28533f5b641c3d722727b258c73957aad8ae2c869695c014b85178e7ec51b18c','YM129','openai/gpt-6-luna','azure',4500,
     'f31bbc027b6bf263a193ca6791b2f5cb9f7d15f2636e7fe75809f906c288c79b','cb66620825686a139f330258be742ca7e933316772648d737cecc170a26e2d05'),
    ('pool-5e7157aedc83fa8f0bec09634abbb23eaf647d483e379ef9824c84e9da261463','YW134','thinkingmachines/inkling-2-mini','primeintellect/flex',1000,
     '4726d0551364b0e41ad0ea9b79e1d78ddbee2aae2db001b42bdd92dc72ba1187','db2ff8eaced33e2c00179e7eaa2847a212573987c06c8292fcad2d5957faff64'),
    ('pool-6c75559e49e57c4a99a1443c469a93f615a49b0bde35c906dcf27b9de115b017','YW135','thinkingmachines/inkling-2-mini','primeintellect/flex',1000,
     '838ddefb9d65cfb584872f392521286fab645b949655fe13d5ad816b4f088304','f46ec8e66386dfd390d25923c5bf07da74910e84db902c57edcd51f8f634a343'),
    ('pool-d8e1159bb71036eaf38d03468cd968d2dabc7099e7a5cce5c50462604a08a473','YW129','openai/gpt-6-luna','azure',4500,
     '72f087ade66eba4d75c9c7f80679bada5aecde366c2fc5a3a9e34b1f8a07ecbe','1160eea7a7986131b3d649e94e2b0aea7e8a01c979c56298f60a3f1947993e02')
  ) AS pins(bid,prefix,model,route,cap,canary,remainder) LOOP
    ids := array_append(ids,r.bid);
    IF r.model='thinkingmachines/inkling-2-mini' AND r.route='primeintellect/flex' THEN
      mini_ids := array_append(mini_ids,r.bid);
    END IF;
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
    ) THEN RAISE EXCEPTION 'decision roster conflict %',r.prefix; END IF;

    INSERT INTO public.collection_batches
      (batch_id,mode,harness_commit,scenario_ids,models,prices,budgets,experiment_terms_hash)
    VALUES (r.bid,'live',harness,scenarios,models_list,zero_prices,caps,terms)
    ON CONFLICT (batch_id) DO NOTHING;
    IF NOT EXISTS (
      SELECT FROM public.collection_batches b WHERE b.batch_id=r.bid
        AND (b.mode,b.harness_commit,b.scenario_ids,b.models,b.prices,b.budgets,b.experiment_terms_hash)
          = ('live',harness,scenarios,models_list,zero_prices,caps,terms)
    ) THEN RAISE EXCEPTION 'decision batch conflict %',r.prefix; END IF;

    FOR scope IN SELECT * FROM (VALUES
      (r.canary,format('SN71 decisions %s %s canary, slots 0-1',r.prefix,substr(r.bid,6,8)),2),
      (r.remainder,format('SN71 decisions %s %s remainder, slots 2-9',r.prefix,substr(r.bid,6,8)),8)
    ) AS approved(digest,description,n) LOOP
      digests := array_append(digests,scope.digest);
      INSERT INTO arena_ops.approved_scopes(scope_sha256,purpose,slot_count,max_spend_microusd)
      VALUES (scope.digest,scope.description,scope.n,r.cap*scope.n)
      ON CONFLICT (scope_sha256) DO NOTHING;
      IF NOT EXISTS (
        SELECT FROM arena_ops.approved_scopes a WHERE a.enabled AND a.scope_sha256=scope.digest
          AND (a.purpose,a.slot_count,a.max_spend_microusd)=(scope.description,scope.n,r.cap*scope.n)
      ) THEN RAISE EXCEPTION 'decision scope conflict %',r.prefix; END IF;
    END LOOP;

    predicates := predicates || format($check$
        OR (batch_id=%L AND mode='live' AND slot BETWEEN 0 AND 9 AND attempt=1
            AND scenario_id=%L||(slot+1)::text AND model=%L
            AND budget_microusd=%s AND deepline_key_id IS NULL
            AND reward_rate_bps IS NOT DISTINCT FROM 13000)$check$,
        r.bid,r.prefix||'-s',r.model,r.cap);
  END LOOP;
  IF (SELECT count(DISTINCT v) FROM unnest(ids) v) <> 9 OR cardinality(mini_ids) <> 6
     OR (SELECT count(DISTINCT v) FROM unnest(digests) v) <> 18 OR ceiling <> 195000
  THEN RAISE EXCEPTION 'decision registration count or ceiling changed'; END IF;

  -- Extend only 987's final two adjacent Mini entries. The two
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
    IF cardinality(string_to_array(body,predecessor))<>expected+1
    THEN RAISE EXCEPTION 'unexpected 987 predecessor in %',f; END IF;
    IF f=dispatch AND strpos(body,format('(p_model=%L AND p_route=%L AND j.batch_id NOT IN (',
        'thinkingmachines/inkling-2-mini','primeintellect/flex'))=0
    THEN RAISE EXCEPTION 'unexpected Mini dispatch predicate'; END IF;
    SELECT predecessor||','||string_agg(quote_literal(v),',' ORDER BY i) INTO extended
      FROM unnest(CASE WHEN f=dispatch THEN mini_ids ELSE ids END) WITH ORDINALITY AS t(v,i);
    IF cardinality(string_to_array(body,extended))=expected+1 THEN
      IF EXISTS (SELECT FROM unnest(ids) v WHERE strpos(replace(body,extended,''),v)>0)
      THEN RAISE EXCEPTION 'extra decision predicate in %',f; END IF;
      CONTINUE;
    END IF;
    IF EXISTS (SELECT FROM unnest(ids) v WHERE strpos(body,v)>0)
    THEN RAISE EXCEPTION 'partial decision predicate in %',f; END IF;
    EXECUTE replace(body,predecessor,extended);
    IF (SELECT to_jsonb(p)-'prosrc' FROM pg_proc p WHERE p.oid=f) IS DISTINCT FROM attrs
    THEN RAISE EXCEPTION 'evaluation function privileges changed in %',f; END IF;
  END LOOP;
  SELECT pg_get_functiondef(p.oid) INTO STRICT body FROM pg_proc p
   WHERE p.oid='public.collection_consume_evaluation_request_v2(uuid,text,text,text,text,text,text,text,bigint,uuid,text,text,text)'::regprocedure;
  IF EXISTS (SELECT FROM unnest(ids) v WHERE strpos(body,v)>0)
  THEN RAISE EXCEPTION 'decision roster leaked into v2 job-row path'; END IF;

  SELECT pg_get_expr(conbin,conrelid) INTO STRICT body FROM pg_constraint
   WHERE conrelid='public.collection_jobs'::regclass
     AND conname='collection_synthetic_key_scope' AND contype='c';
  SELECT count(*) INTO registered FROM unnest(ids) v WHERE strpos(body,v)>0;
  IF registered NOT IN (0,9) OR strpos(body,prior_a)=0 OR strpos(body,prior_b)=0
  THEN RAISE EXCEPTION 'unexpected decision synthetic-key predicate'; END IF;
  IF registered=0 THEN
    ALTER TABLE public.collection_jobs DROP CONSTRAINT collection_synthetic_key_scope;
    EXECUTE format('ALTER TABLE public.collection_jobs ADD CONSTRAINT collection_synthetic_key_scope CHECK ((%s)%s) NOT VALID',
                   body,predicates);
  END IF;
END $register$;

DO $restore_acl$
DECLARE state record;
BEGIN
 SELECT * INTO STRICT state FROM eval_990_acl;
 IF NOT state.had_create THEN REVOKE CREATE ON SCHEMA public FROM lab_arena_owner; END IF;
 IF (SELECT nspacl FROM pg_namespace WHERE nspname='public') IS DISTINCT FROM state.nspacl THEN
   RAISE EXCEPTION 'public schema privileges changed';
 END IF;
END $restore_acl$;
NOTIFY pgrst,'reload schema';
COMMIT;
ALTER TABLE public.collection_jobs VALIDATE CONSTRAINT collection_synthetic_key_scope;
