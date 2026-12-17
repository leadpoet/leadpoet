-- Frozen Mini fragment lane for the two Poet audit cards
-- mini-decision-brief-2026-12-17 and mini-recipe-match-2026-12-17.
-- Registration only: each canary and remainder needs its own signed queue selection.
BEGIN;
SET LOCAL search_path=pg_catalog;
SET LOCAL lock_timeout='5s';
SET LOCAL statement_timeout='60s';
SELECT pg_advisory_xact_lock(hashtextextended('lab-arena-claim-control',0));
SELECT pg_advisory_xact_lock(hashtextextended('collection_claim:finney:71',0));

CREATE TEMP TABLE eval_996_acl ON COMMIT DROP AS
 SELECT nspacl,has_schema_privilege('lab_arena_owner','public','CREATE') AS had_create
 FROM pg_namespace WHERE nspname='public';
GRANT CREATE ON SCHEMA public TO lab_arena_owner;

DO $register$
DECLARE
  prior_a constant text := 'pool-21cf6bd95ab96e784d8b4653b91e06e05e6290fd184c8f399576c125100215df';
  prior_b constant text := 'pool-a055c8776dbd0db97ad51f363e41926f7f48debe455ddd252418d1aa27a44eea';
  challenge_cq constant text := 'pool-a4542421d40a494c56a9d32e5241e6ef035c0f1f0ae07dc14695c815af6b5246';
  challenge_cr constant text := 'pool-48b1a09327db1c109c11bc25b6eed47086146f9779e2b3f67d159ca7901c9aba';
  challenge_cm constant text := 'pool-a94c812f72779d2d4bb7ae68d8ef38bfa5a1337f27b349f0858ca634761ba9be';
  challenge_cw constant text := 'pool-38a027e38317e02f67cf132ca078615ebc0936050373523eda020d5e5123bf6d';
  harness constant text := '220a85a11c8417f822994b8a8262d6d72b2f4742';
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
    ('pool-4558b964bc1b1575c2e744eeb47d4b6b1b4fba74ecb21adc3009302c3fbf9b73','MF1','thinkingmachines/inkling-2-mini','primeintellect/flex',1000,
     '447ef9089fd9afdcbd004f8a6a973b1aed5bd77ff9908f2827091a6991aa5311','4ae25b229cd694fbbc95ac51d159b89da7bbcace19e058b684b701d71bfd8163'),
    ('pool-40b4d9f63cfd8be3c9b817ff3f889d56738669793fd4be0dadf3dbd9c642750b','MF2','thinkingmachines/inkling-2-mini','primeintellect/flex',1000,
     '05e5627f7f60b7896cc0025599d08dd2be1265d75baa1bd271cd87440e02990f','15c10606d1c15d86dc2958c860b58c439b9b60b581dd10af48ec1ebb6fbb9fe3'),
    ('pool-b41d42568c87dcc80b554405b42e69a526fe26f80db07b3986c6ab8ac6d8f3c7','MF3','thinkingmachines/inkling-2-mini','primeintellect/flex',1000,
     '45f0869910ad092c889c536d6d5beb169c42ae8894535d9280bc91b2f58db733','5a1902dde860c834c032f7f5b47e3a3f806faaacc65d049172990d8e24e6f579'),
    ('pool-61d58a7b280668ea3e9c1faa4a8c420e7f23713b0f3c08376add5950f1d17d22','MF4','thinkingmachines/inkling-2-mini','primeintellect/flex',1000,
     '4d2a32c9b6349eaf55eac9286d4a608118054cab24258922953ac60be63c48ad','3bf207ccb22c5af9c8544e5475d781fcdc9f6f9f0046d555a923bbdc9acd2fdc'),
    ('pool-c97f11eda118320a5ea910b2c411c3cd1d7853a669178296a924f86bd38046ad','MF5','thinkingmachines/inkling-2-mini','primeintellect/flex',1000,
     '2ef39b833da8666ded2085c75e5d6926e15447200c55ec00efa6d910dfceff47','6a81e58cdbcf654c2814ac506abc196089bcf98e487033571fe49aae32329937'),
    ('pool-84b067d693785dd0c8d76d95c58086128157c287c15ebc19741231b6d0485df5','MF6','thinkingmachines/inkling-2-mini','primeintellect/flex',1000,
     'd478700e665c559f6f9437c1e9bae9b9b4e61eed015260cadb7a70ff17243786','06bbe5c2b88fc5a3a88676d686886a7a6ef31a437f66790920e04faa65d9edb6'),
    ('pool-319f53ced020a9feb38e760025c5ed686a967717f9134292ad3fb74bd92e0bdc','MF7','thinkingmachines/inkling-2-mini','primeintellect/flex',1000,
     'acb32a454e3c5170345929084d2324388caf9d6398bee3a2064b8f9f30c9230f','53e84e69c37fc1dcd14030b8221caf3a35ea9a545fb9375147a57a955fb166cb'),
    ('pool-89132d7b6914d14ecb00d054776dd8d932f365c21e612bff5572f11026737293','MF8','thinkingmachines/inkling-2-mini','primeintellect/flex',1000,
     'c6a93d7dc971c6dfb89a1152919c80f23c282fa954ba3455285b43ddb6d5df2c','e12556d0d1b91cc747878c93687755cf8e05ec77c22e14b9fc5cc3418142ce03')
  ) AS pins(bid,prefix,model,route,cap,canary,remainder) LOOP
    ids := array_append(ids,r.bid);
    mini_ids := array_append(mini_ids,r.bid);
    IF r.model<>'thinkingmachines/inkling-2-mini' OR r.route<>'primeintellect/flex' OR r.cap<>1000
    THEN RAISE EXCEPTION 'unexpected fragment route or cap'; END IF;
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
    ) THEN RAISE EXCEPTION 'fragment roster conflict %',r.prefix; END IF;

    INSERT INTO public.collection_batches
      (batch_id,mode,harness_commit,scenario_ids,models,prices,budgets,experiment_terms_hash)
    VALUES (r.bid,'live',harness,scenarios,models_list,zero_prices,caps,terms)
    ON CONFLICT (batch_id) DO NOTHING;
    IF NOT EXISTS (
      SELECT FROM public.collection_batches b WHERE b.batch_id=r.bid
        AND (b.mode,b.harness_commit,b.scenario_ids,b.models,b.prices,b.budgets,b.experiment_terms_hash)
          = ('live',harness,scenarios,models_list,zero_prices,caps,terms)
    ) THEN RAISE EXCEPTION 'fragment batch conflict %',r.prefix; END IF;

    FOR scope IN SELECT * FROM (VALUES
      (r.canary,format('SN71 base-skill fragment %s %s canary, slots 0-1',r.prefix,substr(r.bid,6,8)),2),
      (r.remainder,format('SN71 base-skill fragment %s %s remainder, slots 2-9',r.prefix,substr(r.bid,6,8)),8)
    ) AS approved(digest,description,n) LOOP
      digests := array_append(digests,scope.digest);
      INSERT INTO arena_ops.approved_scopes(scope_sha256,purpose,slot_count,max_spend_microusd)
      VALUES (scope.digest,scope.description,scope.n,r.cap*scope.n)
      ON CONFLICT (scope_sha256) DO NOTHING;
      IF NOT EXISTS (
        SELECT FROM arena_ops.approved_scopes a WHERE a.enabled AND a.scope_sha256=scope.digest
          AND (a.purpose,a.slot_count,a.max_spend_microusd)=(scope.description,scope.n,r.cap*scope.n)
      ) THEN RAISE EXCEPTION 'fragment scope conflict %',r.prefix; END IF;
    END LOOP;

    predicates := predicates || format($check$
        OR (batch_id=%L AND mode='live' AND slot BETWEEN 0 AND 9 AND attempt=1
            AND scenario_id=%L||(slot+1)::text AND model=%L
            AND budget_microusd=%s AND deepline_key_id IS NULL
            AND reward_rate_bps IS NOT DISTINCT FROM 13000)$check$,
        r.bid,r.prefix||'-s',r.model,r.cap);
  END LOOP;
  IF (SELECT count(DISTINCT v) FROM unnest(ids) v) <> 8
     OR cardinality(mini_ids) <> 8
     OR (SELECT count(DISTINCT v) FROM unnest(digests) v) <> 16 OR ceiling <> 80000
  THEN RAISE EXCEPTION 'fragment registration count or ceiling changed'; END IF;

  -- Append to migration 994's exact challenge suffix. Dispatch names only the
  -- challenge Mini batches, while the other guards name all 24 challenge batches.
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
    predecessor := CASE WHEN f=dispatch
      THEN format('%L,%L,%L,%L,%L,%L',prior_a,prior_b,challenge_cq,challenge_cr,challenge_cm,challenge_cw)
      ELSE format('%L,%L,%L,%L,%L,%L,%L,%L,%L,%L,%L,%L,%L,%L,%L,%L,%L,%L,%L,%L,%L,%L,%L,%L,%L,%L',
        prior_a,prior_b,
        'pool-a4542421d40a494c56a9d32e5241e6ef035c0f1f0ae07dc14695c815af6b5246',
        'pool-dd54c5bd47877283776b9267cc70376f496f97bac727f70c832bc0ceb29d19d5',
        'pool-4aaa913eaa8de89ed9565c5f19aeb19cba3aeb799c9c604e76f547680cb0da11',
        'pool-0e2ee58ad6ecf54b86c4fbffde498a17a1662ca8c57e5acfb5e76582c37f831a',
        'pool-2a3b9cf9ca3196469640fa3768ea7c9785dd43962be1aea1aaea57b2b4a8b160',
        'pool-5dc946a56e197002bbac297a9e2901476c610816ff5e7346052f005b91e8420f',
        challenge_cr,
        'pool-f35ecb82aa7a2f47f0a8ec2bd7de240b665547df6f7c3f7fb5ce4b184f566590',
        'pool-79e3ce18e77f88610988251364e193a1d0c4ded04bebab812ba2db383026aadb',
        'pool-a431adbbc9f3490ca558443eac789f6d784c49f776834e47dcbd240e51d7568a',
        'pool-2f1eb3194452a03bea68b458e3e75cef551dabdd13e967ec91d08883a2615f4b',
        'pool-379482cce06bafdf6f9b43fed35be2dd03addd37110563ffb67abe8d3fbcb238',
        challenge_cm,
        'pool-5056b827ce376359b9976dd3731b1a8ee061754e883cb8ddb9ccab6965970dcb',
        'pool-8eecbcd72169e80ef618c2c052314ca1125f7991edba364a77b4b3fde83016dd',
        'pool-809d7010f2c411bfec942eb55af421eabe1c0490c7ab656e5b80ce4ec0630a6c',
        'pool-613c826bc98a1ad479a72439cc3f7ec2534b535874a57b43920a4d9b016bf18a',
        'pool-d1415311164e8db0f6abbde1b892544b30deabb641f20ac57c9231dd1d71b6b4',
        challenge_cw,
        'pool-772cacf9f6277d6ac256ca745dd40523c07397143049b51ea7a50fdb07c1d2a4',
        'pool-9771d87ba259f1e5cfdb015dbec3305ad5ed51b6cf87a4c79169bd3fbfaf937e',
        'pool-62216ff56a1f66ec564b19ef1c931ce1275383eb2de2c96e644efbf8e2f64cbb',
        'pool-610e99da8c5d7cc33989d36797b90b5c9cb56aeaf263bc3f18062886b099d730',
        'pool-f67e81cbde9882ae97501d07c23d1e37faa25fa844b5b1f5b7f37c19c5e85d06')
    END;
    IF cardinality(string_to_array(body,predecessor))<>expected+1
    THEN RAISE EXCEPTION 'unexpected 994 predecessor in %',f; END IF;
    IF f=dispatch AND strpos(body,format('(p_model=%L AND p_route=%L AND j.batch_id NOT IN (',
        'thinkingmachines/inkling-2-mini','primeintellect/flex'))=0
    THEN RAISE EXCEPTION 'unexpected Mini dispatch predicate'; END IF;
    SELECT predecessor||','||string_agg(quote_literal(v),',' ORDER BY i) INTO extended
      FROM unnest(CASE WHEN f=dispatch THEN mini_ids ELSE ids END) WITH ORDINALITY AS t(v,i);
    IF cardinality(string_to_array(body,extended))=expected+1 THEN
      IF EXISTS (SELECT FROM unnest(ids) v WHERE strpos(replace(body,extended,''),v)>0)
      THEN RAISE EXCEPTION 'extra fragment predicate in %',f; END IF;
      CONTINUE;
    END IF;
    IF EXISTS (SELECT FROM unnest(ids) v WHERE strpos(body,v)>0)
    THEN RAISE EXCEPTION 'partial fragment predicate in %',f; END IF;
    EXECUTE replace(body,predecessor,extended);
    IF (SELECT to_jsonb(p)-'prosrc' FROM pg_proc p WHERE p.oid=f) IS DISTINCT FROM attrs
    THEN RAISE EXCEPTION 'evaluation function privileges changed in %',f; END IF;
  END LOOP;
  SELECT pg_get_functiondef(p.oid) INTO STRICT body FROM pg_proc p
   WHERE p.oid='public.collection_consume_evaluation_request_v2(uuid,text,text,text,text,text,text,text,bigint,uuid,text,text,text)'::regprocedure;
  IF EXISTS (SELECT FROM unnest(ids) v WHERE strpos(body,v)>0)
  THEN RAISE EXCEPTION 'fragment roster leaked into v2 job-row path'; END IF;

  SELECT pg_get_expr(conbin,conrelid) INTO STRICT body FROM pg_constraint
   WHERE conrelid='public.collection_jobs'::regclass
     AND conname='collection_synthetic_key_scope' AND contype='c';
  SELECT count(*) INTO registered FROM unnest(ids) v WHERE strpos(body,v)>0;
  IF registered NOT IN (0,8) OR strpos(body,prior_a)=0 OR strpos(body,prior_b)=0
     OR strpos(body,challenge_cq)=0 OR strpos(body,challenge_cr)=0
     OR strpos(body,challenge_cm)=0 OR strpos(body,challenge_cw)=0
  THEN RAISE EXCEPTION 'unexpected fragment synthetic-key predecessor'; END IF;
  IF registered=0 THEN
    ALTER TABLE public.collection_jobs DROP CONSTRAINT collection_synthetic_key_scope;
    EXECUTE format('ALTER TABLE public.collection_jobs ADD CONSTRAINT collection_synthetic_key_scope CHECK ((%s)%s) NOT VALID',
                   body,predicates);
  END IF;
END $register$;

DO $restore_acl$
DECLARE state record;
BEGIN
 SELECT * INTO STRICT state FROM eval_996_acl;
 IF NOT state.had_create THEN REVOKE CREATE ON SCHEMA public FROM lab_arena_owner; END IF;
 IF (SELECT nspacl FROM pg_namespace WHERE nspname='public') IS DISTINCT FROM state.nspacl THEN
   RAISE EXCEPTION 'public schema privileges changed';
 END IF;
END $restore_acl$;
NOTIFY pgrst,'reload schema';
COMMIT;
ALTER TABLE public.collection_jobs VALIDATE CONSTRAINT collection_synthetic_key_scope;
