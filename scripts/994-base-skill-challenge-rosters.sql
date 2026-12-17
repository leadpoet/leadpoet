-- Frozen four-domain challenge comparison. Registration only:
-- each canary and each remainder needs its own signed queue selection.
BEGIN;
SET LOCAL search_path=pg_catalog;
SET LOCAL lock_timeout='5s';
SET LOCAL statement_timeout='60s';
SELECT pg_advisory_xact_lock(hashtextextended('lab-arena-claim-control',0));
SELECT pg_advisory_xact_lock(hashtextextended('collection_claim:finney:71',0));

CREATE TEMP TABLE eval_994_acl ON COMMIT DROP AS
 SELECT nspacl,has_schema_privilege('lab_arena_owner','public','CREATE') AS had_create
 FROM pg_namespace WHERE nspname='public';
GRANT CREATE ON SCHEMA public TO lab_arena_owner;

DO $register$
DECLARE
  prior_a constant text := 'pool-21cf6bd95ab96e784d8b4653b91e06e05e6290fd184c8f399576c125100215df';
  prior_b constant text := 'pool-a055c8776dbd0db97ad51f363e41926f7f48debe455ddd252418d1aa27a44eea';
  harness constant text := '4b5a00376a6a2ab29b122b2f4251eb951ec8829e';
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
    ('pool-a4542421d40a494c56a9d32e5241e6ef035c0f1f0ae07dc14695c815af6b5246','CQ134','thinkingmachines/inkling-2-mini','primeintellect/flex',1000,
     '8aa6b86aa49ecfa0deeb3967fccb30e06727f12677029d349816c63302009deb','e792a645336f6d66293d9deab636c8ef36914837cca33a00c4ada2636a702140'),
    ('pool-dd54c5bd47877283776b9267cc70376f496f97bac727f70c832bc0ceb29d19d5','CQ098','anthropic/claude-sonnet-5.5','google-vertex/global',25000,
     '220a55da620e44988601068e6d8bf329e7d2db8fb1fb742da55269930b9a2da4','ed9af835684016be4e7544bb13c8c4228a273dfefd730e2dc3f6285e096d51b0'),
    ('pool-4aaa913eaa8de89ed9565c5f19aeb19cba3aeb799c9c604e76f547680cb0da11','CQ154','anthropic/claude-haiku-5.5','google-vertex/global',6500,
     'df1b9fd42f36be4fc95d205d3ecf7660485dea71b37937ccfc55b06ca141d47f','6fe9dab2cd989c9fe386d1b6aa300b72214377a238bbf2d2e4f7fce7dda1f2a8'),
    ('pool-0e2ee58ad6ecf54b86c4fbffde498a17a1662ca8c57e5acfb5e76582c37f831a','CQ256','openai/gpt-6-sol','azure',44000,
     '437463cf5b42835d823343f3d6b9d92920cc2bee9116de5f2885e503cfc4724b','5b65c1d73eff969288797539773db6b956ffa32c649458fcb6c8e59312fbf74c'),
    ('pool-2a3b9cf9ca3196469640fa3768ea7c9785dd43962be1aea1aaea57b2b4a8b160','CQ129','openai/gpt-6-luna','azure',5000,
     '07cb2b8adcc5a15fc27f27ed23a678a1209da1db949a5b6637036d63b9fedc85','c281e6abe63146d7942bbb5d26c887b9425777253637956e328c3e3dc6479d82'),
    ('pool-5dc946a56e197002bbac297a9e2901476c610816ff5e7346052f005b91e8420f','CQ121','mistralai/mistral-large-4-0','mistral/zdr',20000,
     '8ef22351965077b5323688544d6a23eaf75444848ac2b867042494e24949f814','dcdd7e2a4c819b98a5ef15103135dd3e20d3da474790c6fe3f830f662494df6a'),
    ('pool-48b1a09327db1c109c11bc25b6eed47086146f9779e2b3f67d159ca7901c9aba','CR134','thinkingmachines/inkling-2-mini','primeintellect/flex',1000,
     'cb72cd06a9d2c816cf6ceaf39827f56832ba953e5ad238cc432a6d5e9e903ca1','04b5f5598a696ae85bbf10caa129596aa9b4183909ef0f6a95157c5f69c8be3e'),
    ('pool-f35ecb82aa7a2f47f0a8ec2bd7de240b665547df6f7c3f7fb5ce4b184f566590','CR098','anthropic/claude-sonnet-5.5','google-vertex/global',19000,
     'ac3533c884befbabc03368212ee1ce21d44d5e3d0296fc318f1f181ec1cc30f8','083ccef9d965ef285a5bf46ed467b2759d444e4d47aa18eea8e8a25cc85b80e1'),
    ('pool-79e3ce18e77f88610988251364e193a1d0c4ded04bebab812ba2db383026aadb','CR154','anthropic/claude-haiku-5.5','google-vertex/global',5000,
     '6074bbdbf4b828e4af851613a6df62987e4cac2efef5c46d3744baf1ef1875d8','d22aa7d44dd5de077be98a9bf558f04f78acd6d118e5e9a2cd689e7aa8b275d4'),
    ('pool-a431adbbc9f3490ca558443eac789f6d784c49f776834e47dcbd240e51d7568a','CR256','openai/gpt-6-sol','azure',33000,
     '3996139057854cb2dcd678e9e05145c0c84b70e7e40d60998f1b8d0da9e1cfc1','8b3a212ea38867e3d35b4c861a15b2631c2dadf4a35061978dc458f42298d43a'),
    ('pool-2f1eb3194452a03bea68b458e3e75cef551dabdd13e967ec91d08883a2615f4b','CR129','openai/gpt-6-luna','azure',4500,
     'ee7c9b0747549faccb6ef6a81dc3454861cfcd810fde7d513cc97e314142b4dc','f2d819308da8cd0dd08cf2d73bb3a7245fc096c1ac0db747c0e712e3a700eefc'),
    ('pool-379482cce06bafdf6f9b43fed35be2dd03addd37110563ffb67abe8d3fbcb238','CR121','mistralai/mistral-large-4-0','mistral/zdr',17000,
     '117ed56e4b4ff7b1749ad9f372b482e30f6ba5536830a0fc2bd7b4d835d326ea','82e04844dfb3d33c08e4ab97e7096f2fed3745eed81d6fb57401555a9932486f'),
    ('pool-a94c812f72779d2d4bb7ae68d8ef38bfa5a1337f27b349f0858ca634761ba9be','CM134','thinkingmachines/inkling-2-mini','primeintellect/flex',1000,
     '3fbfa41324d4a1c23c4bbd3051b18bb16cdccaf03ed8fdf6baf04f8fe09a6bdb','58b8669294d92d20fbd5489995ffffea161443908adf7069a0bb004589fb89db'),
    ('pool-5056b827ce376359b9976dd3731b1a8ee061754e883cb8ddb9ccab6965970dcb','CM098','anthropic/claude-sonnet-5.5','google-vertex/global',19000,
     '3af36b1c0f12ebf38483e2bcb94865cc2666fec2091e833874596ce598adfd50','3cb7bd5a82a4bce97c137cce7732ecac7312b0eee4ee2c7b51129f336b3af28c'),
    ('pool-8eecbcd72169e80ef618c2c052314ca1125f7991edba364a77b4b3fde83016dd','CM154','anthropic/claude-haiku-5.5','google-vertex/global',5000,
     '072fe36bc28d16938e9372436366f55e6c4ec768768472c692909225e98d7b2d','f431f155802a143e1dd6843b4eccb7962251dbb875379f72a179e7650152bbb7'),
    ('pool-809d7010f2c411bfec942eb55af421eabe1c0490c7ab656e5b80ce4ec0630a6c','CM256','openai/gpt-6-sol','azure',33000,
     'c1bc06a6aee853fd86035d9a2de7b18d483940dec4ccfb2412dacd7b59d08250','adb187d1a99b98a67c31b5b5fffa35c4eb61ee7773ff5f8edaf8683a70aa8786'),
    ('pool-613c826bc98a1ad479a72439cc3f7ec2534b535874a57b43920a4d9b016bf18a','CM129','openai/gpt-6-luna','azure',4500,
     '89588ec5ecd204060feff7b98342dfd467e91da3faf12415d373e25d80339b2f','f0a77582ebf774bcc7e0a599954452b27f6612074edab1980d902a0d22ecc1f6'),
    ('pool-d1415311164e8db0f6abbde1b892544b30deabb641f20ac57c9231dd1d71b6b4','CM121','mistralai/mistral-large-4-0','mistral/zdr',17000,
     'efe19be0ad5cd59548fbc15e9acb1d08d6adbccd6f03078092aa0e57507a8dde','32433a0c0d9889b2d7dd58d544b259a8537a2b563b8732959a84356f75f1223d'),
    ('pool-38a027e38317e02f67cf132ca078615ebc0936050373523eda020d5e5123bf6d','CW134','thinkingmachines/inkling-2-mini','primeintellect/flex',1000,
     '064f32fff2ad3dabb446c4a86c0234d79b635b8ea4f3ed1219d062e43cb1707d','39a1e848b6ca4a38cd6b73424b03fe9a06542897a590194deb0e8199badcb608'),
    ('pool-772cacf9f6277d6ac256ca745dd40523c07397143049b51ea7a50fdb07c1d2a4','CW098','anthropic/claude-sonnet-5.5','google-vertex/global',19000,
     '0deea65335bb8bff8d3a8d8fbeeb5088d31d210ce785ab7a96e9fa7a555501a4','35a0b63a31c30b1d1dbfe5c98f6d5fd87f3d32014656f37f9c49fef172b03768'),
    ('pool-9771d87ba259f1e5cfdb015dbec3305ad5ed51b6cf87a4c79169bd3fbfaf937e','CW154','anthropic/claude-haiku-5.5','google-vertex/global',5000,
     '38a90715dff4472b4983537181953e6fe9a5c6cceb80f16bd0e0313be1f6e215','58edf39fb9d13f2222079e838f1f6ffa5bb47cb8f5302668e449ef1df2d4a95e'),
    ('pool-62216ff56a1f66ec564b19ef1c931ce1275383eb2de2c96e644efbf8e2f64cbb','CW256','openai/gpt-6-sol','azure',33000,
     'b25a6b781b5202171fe1b22cc5b0685d6b6cb4ace04dbebfbd0ff116ab15e43f','d56429e739abd8f806a0a8cf9ea73597a0a769cfc91472bfeab9b1959e72b6f2'),
    ('pool-610e99da8c5d7cc33989d36797b90b5c9cb56aeaf263bc3f18062886b099d730','CW129','openai/gpt-6-luna','azure',4500,
     '52595170df8450b34758d63fcf46add456c5c519ab571f98bbbe1aa11105179c','df4dd1d4910694cc439d7d0065411c0b7ed5d9bbc4c85c8d9ecb28c2b2dc4982'),
    ('pool-f67e81cbde9882ae97501d07c23d1e37faa25fa844b5b1f5b7f37c19c5e85d06','CW121','mistralai/mistral-large-4-0','mistral/zdr',17000,
     'b2e4e2ea94d86823b7703780294db1cd0186ade2d1d8ebcc9bb7761f8f97aa6a','74516967ba2939a0a1ea57003506d91ad11067c6de2d1cd9ad87873b7db04506')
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
    ) THEN RAISE EXCEPTION 'challenge roster conflict %',r.prefix; END IF;

    INSERT INTO public.collection_batches
      (batch_id,mode,harness_commit,scenario_ids,models,prices,budgets,experiment_terms_hash)
    VALUES (r.bid,'live',harness,scenarios,models_list,zero_prices,caps,terms)
    ON CONFLICT (batch_id) DO NOTHING;
    IF NOT EXISTS (
      SELECT FROM public.collection_batches b WHERE b.batch_id=r.bid
        AND (b.mode,b.harness_commit,b.scenario_ids,b.models,b.prices,b.budgets,b.experiment_terms_hash)
          = ('live',harness,scenarios,models_list,zero_prices,caps,terms)
    ) THEN RAISE EXCEPTION 'challenge batch conflict %',r.prefix; END IF;

    FOR scope IN SELECT * FROM (VALUES
      (r.canary,format('SN71 challenge %s %s canary, slots 0-1',r.prefix,substr(r.bid,6,8)),2),
      (r.remainder,format('SN71 challenge %s %s remainder, slots 2-9',r.prefix,substr(r.bid,6,8)),8)
    ) AS approved(digest,description,n) LOOP
      digests := array_append(digests,scope.digest);
      INSERT INTO arena_ops.approved_scopes(scope_sha256,purpose,slot_count,max_spend_microusd)
      VALUES (scope.digest,scope.description,scope.n,r.cap*scope.n)
      ON CONFLICT (scope_sha256) DO NOTHING;
      IF NOT EXISTS (
        SELECT FROM arena_ops.approved_scopes a WHERE a.enabled AND a.scope_sha256=scope.digest
          AND (a.purpose,a.slot_count,a.max_spend_microusd)=(scope.description,scope.n,r.cap*scope.n)
      ) THEN RAISE EXCEPTION 'challenge scope conflict %',r.prefix; END IF;
    END LOOP;

    predicates := predicates || format($check$
        OR (batch_id=%L AND mode='live' AND slot BETWEEN 0 AND 9 AND attempt=1
            AND scenario_id=%L||(slot+1)::text AND model=%L
            AND budget_microusd=%s AND deepline_key_id IS NULL
            AND reward_rate_bps IS NOT DISTINCT FROM 13000)$check$,
        r.bid,r.prefix||'-s',r.model,r.cap);
  END LOOP;
  IF (SELECT count(DISTINCT v) FROM unnest(ids) v) <> 24
     OR cardinality(mini_ids) <> 4
     OR (SELECT count(DISTINCT v) FROM unnest(digests) v) <> 48 OR ceiling <> 3400000
  THEN RAISE EXCEPTION 'challenge registration count or ceiling changed'; END IF;

  -- Append to 992's exact tail. Dispatch only contains this panel's Mini entries. The two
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
    predecessor := format('%L,%L',prior_a,prior_b);
    IF cardinality(string_to_array(body,predecessor))<>expected+1
    THEN RAISE EXCEPTION 'unexpected 992 predecessor in %',f; END IF;
    IF f=dispatch AND strpos(body,format('(p_model=%L AND p_route=%L AND j.batch_id NOT IN (',
        'thinkingmachines/inkling-2-mini','primeintellect/flex'))=0
    THEN RAISE EXCEPTION 'unexpected Mini dispatch predicate'; END IF;
    SELECT predecessor||','||string_agg(quote_literal(v),',' ORDER BY i) INTO extended
      FROM unnest(CASE WHEN f=dispatch THEN mini_ids ELSE ids END) WITH ORDINALITY AS t(v,i);
    IF cardinality(string_to_array(body,extended))=expected+1 THEN
      IF EXISTS (SELECT FROM unnest(ids) v WHERE strpos(replace(body,extended,''),v)>0)
      THEN RAISE EXCEPTION 'extra challenge predicate in %',f; END IF;
      CONTINUE;
    END IF;
    IF EXISTS (SELECT FROM unnest(ids) v WHERE strpos(body,v)>0)
    THEN RAISE EXCEPTION 'partial challenge predicate in %',f; END IF;
    EXECUTE replace(body,predecessor,extended);
    IF (SELECT to_jsonb(p)-'prosrc' FROM pg_proc p WHERE p.oid=f) IS DISTINCT FROM attrs
    THEN RAISE EXCEPTION 'evaluation function privileges changed in %',f; END IF;
  END LOOP;
  SELECT pg_get_functiondef(p.oid) INTO STRICT body FROM pg_proc p
   WHERE p.oid='public.collection_consume_evaluation_request_v2(uuid,text,text,text,text,text,text,text,bigint,uuid,text,text,text)'::regprocedure;
  IF EXISTS (SELECT FROM unnest(ids) v WHERE strpos(body,v)>0)
  THEN RAISE EXCEPTION 'challenge roster leaked into v2 job-row path'; END IF;

  SELECT pg_get_expr(conbin,conrelid) INTO STRICT body FROM pg_constraint
   WHERE conrelid='public.collection_jobs'::regclass
     AND conname='collection_synthetic_key_scope' AND contype='c';
  SELECT count(*) INTO registered FROM unnest(ids) v WHERE strpos(body,v)>0;
  IF registered NOT IN (0,24) OR strpos(body,prior_a)=0 OR strpos(body,prior_b)=0
  THEN RAISE EXCEPTION 'unexpected challenge synthetic-key predicate'; END IF;
  IF registered=0 THEN
    ALTER TABLE public.collection_jobs DROP CONSTRAINT collection_synthetic_key_scope;
    EXECUTE format('ALTER TABLE public.collection_jobs ADD CONSTRAINT collection_synthetic_key_scope CHECK ((%s)%s) NOT VALID',
                   body,predicates);
  END IF;
END $register$;

DO $restore_acl$
DECLARE state record;
BEGIN
 SELECT * INTO STRICT state FROM eval_994_acl;
 IF NOT state.had_create THEN REVOKE CREATE ON SCHEMA public FROM lab_arena_owner; END IF;
 IF (SELECT nspacl FROM pg_namespace WHERE nspname='public') IS DISTINCT FROM state.nspacl THEN
   RAISE EXCEPTION 'public schema privileges changed';
 END IF;
END $restore_acl$;
NOTIFY pgrst,'reload schema';
COMMIT;
ALTER TABLE public.collection_jobs VALIDATE CONSTRAINT collection_synthetic_key_scope;
