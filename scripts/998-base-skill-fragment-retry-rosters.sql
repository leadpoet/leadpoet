-- Second Mini fragment collection for the two Poet audit cards: MR1-MR4 for
-- mini-decision-brief-2026-12-17 (rank 9), MR5-MR8 for mini-recipe-match-2026-12-17 (rank 10).
-- The same frozen wires as migration 996 under new batch identities. 996's MF1-MF8 stay
-- registered but closed: their canaries were refused before the gateway carried the
-- rosters, and the vault no longer admits their wires (ADMITTED_ROSTERS).
-- Registration only: each canary and remainder needs its own signed queue selection,
-- and MR5-MR8 are selected only after MR1-MR4's canaries deliver.
BEGIN;
SET LOCAL search_path=pg_catalog;
SET LOCAL lock_timeout='5s';
SET LOCAL statement_timeout='60s';
SELECT pg_advisory_xact_lock(hashtextextended('lab-arena-claim-control',0));
SELECT pg_advisory_xact_lock(hashtextextended('collection_claim:finney:71',0));

CREATE TEMP TABLE eval_998_acl ON COMMIT DROP AS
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
  closed_mf constant text[] := ARRAY[
    'pool-4558b964bc1b1575c2e744eeb47d4b6b1b4fba74ecb21adc3009302c3fbf9b73',
    'pool-40b4d9f63cfd8be3c9b817ff3f889d56738669793fd4be0dadf3dbd9c642750b',
    'pool-b41d42568c87dcc80b554405b42e69a526fe26f80db07b3986c6ab8ac6d8f3c7',
    'pool-61d58a7b280668ea3e9c1faa4a8c420e7f23713b0f3c08376add5950f1d17d22',
    'pool-c97f11eda118320a5ea910b2c411c3cd1d7853a669178296a924f86bd38046ad',
    'pool-84b067d693785dd0c8d76d95c58086128157c287c15ebc19741231b6d0485df5',
    'pool-319f53ced020a9feb38e760025c5ed686a967717f9134292ad3fb74bd92e0bdc',
    'pool-89132d7b6914d14ecb00d054776dd8d932f365c21e612bff5572f11026737293'];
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
    ('pool-824078a6867194408df1f6c172e2a09b3bd3727fe1b122216f073041085587eb','MR1','thinkingmachines/inkling-2-mini','primeintellect/flex',1000,
     'ebea3f4f10043205bdc73c65e41434eadd4bca8dade59d43e2ef66e7066c3753','5341ec4afa3fa9e247cb8b48a3cca124d0f3f1ab68029dd757eff7e89330cd6f'),
    ('pool-78a6b289946563d01fd6711271c10337364d199e7d1a163c0bf1be12fc9809bd','MR2','thinkingmachines/inkling-2-mini','primeintellect/flex',1000,
     'd110b1c299fc0e0b4ecc7df659c0c5c84d23acfb7540df03aff1eb38a9c96213','06aac082285148e5ce14f9b50b1584118beb4e6460a61f0a7bedc5b92a735abc'),
    ('pool-b66e8245a05c36c42167f284565779ac80cc32bf86479b08b840887c4ede05ec','MR3','thinkingmachines/inkling-2-mini','primeintellect/flex',1000,
     'db3c43837c2d44327f49356aaf67b908008e0d025883d9ec54fd4fd11a46e625','f114c266202abd433420aa011c3abc96874bfdea952204c5994dc74d3de83d09'),
    ('pool-b7a36e72020bf4be020fb786deea5774aa545da6fe0723aa443178e9ed2c30bd','MR4','thinkingmachines/inkling-2-mini','primeintellect/flex',1000,
     '0e46f44e64efb9d0d568ebd837138fe62faff644a392a75829c2a70f630b9a69','58b86d71800a290a7f6d5273f39f56ebde5caf36c3e565b77b3167d95baa9083'),
    ('pool-f6f82697b6abdd5bd3add2a272946898dcb177c76c01df9381286f5741419efe','MR5','thinkingmachines/inkling-2-mini','primeintellect/flex',1000,
     'c808361cea2966c5bc2e3b19942b1bb7bb7ba6f0f9ad994ab992fd138d480ce2','6b4725e30381539e114211f361431ba5912140b162cfffee48df30d402c1748f'),
    ('pool-9d0aa8b87dcb1f28e6b11f60dd2c99713c9e1dfc5fd1c438839133497630e630','MR6','thinkingmachines/inkling-2-mini','primeintellect/flex',1000,
     'ef70ac5dcfd308a9e6931c19a13a56e610c8ab7f3c6fcef4467e6e61f5522981','6d49298e4bc773e73f4209927f8c8bdf10130f8ddab19f5678d12fba9ef916b1'),
    ('pool-c77a7042d08eb5fd7878504dc47d7eb1701401b6aa07110f5f55cbd485e852dc','MR7','thinkingmachines/inkling-2-mini','primeintellect/flex',1000,
     'f05ae2d753ee070cef482532a37df74d305671ddc8ed465cefc8dae03cfa8fb5','1c429f8e7559eb75802e084ea4f1518ea55e38d4ec7276cb838f1debb84847f8'),
    ('pool-a3fcb4d2320e0ec57a995b418fbb9cf0c235e8fc5244a530ced754b0ebdcdd7d','MR8','thinkingmachines/inkling-2-mini','primeintellect/flex',1000,
     '604052e2e2116018438588fe827ee075f5b8429bd72758d8c2eae95ec97d74b7','0d0f71cfddcdd75b2fb2fd6fff60f39c23e3f018b2c8d594c2524f8bf1eb6382')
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
      (r.canary,format('SN71 base-skill fragment retry %s %s canary, slots 0-1',r.prefix,substr(r.bid,6,8)),2),
      (r.remainder,format('SN71 base-skill fragment retry %s %s remainder, slots 2-9',r.prefix,substr(r.bid,6,8)),8)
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

  -- Append to migration 996's exact fragment suffix (994's challenge list, then MF1-MF8). Dispatch names only the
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
    -- Migration 996 appended MF1-MF8, in order, to each list.
    predecessor := predecessor||','||(SELECT string_agg(quote_literal(v),',' ORDER BY i)
      FROM unnest(closed_mf) WITH ORDINALITY AS t(v,i));
    IF cardinality(string_to_array(body,predecessor))<>expected+1
    THEN RAISE EXCEPTION 'unexpected 996 predecessor in %',f; END IF;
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
     OR EXISTS (SELECT FROM unnest(closed_mf) v WHERE strpos(body,v)=0)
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
 SELECT * INTO STRICT state FROM eval_998_acl;
 IF NOT state.had_create THEN REVOKE CREATE ON SCHEMA public FROM lab_arena_owner; END IF;
 IF (SELECT nspacl FROM pg_namespace WHERE nspname='public') IS DISTINCT FROM state.nspacl THEN
   RAISE EXCEPTION 'public schema privileges changed';
 END IF;
END $restore_acl$;
NOTIFY pgrst,'reload schema';
COMMIT;
ALTER TABLE public.collection_jobs VALIDATE CONSTRAINT collection_synthetic_key_scope;
