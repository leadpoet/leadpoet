-- Frozen research, messaging and workflow diagnostics. Registration only:
-- each canary and each remainder needs its own signed queue selection.
BEGIN;
SET LOCAL search_path=pg_catalog;
SET LOCAL lock_timeout='5s';
SET LOCAL statement_timeout='60s';
SELECT pg_advisory_xact_lock(hashtextextended('lab-arena-claim-control',0));
SELECT pg_advisory_xact_lock(hashtextextended('collection_claim:finney:71',0));

CREATE TEMP TABLE eval_987_acl ON COMMIT DROP AS
 SELECT nspacl,has_schema_privilege('lab_arena_owner','public','CREATE') AS had_create
 FROM pg_namespace WHERE nspname='public';
GRANT CREATE ON SCHEMA public TO lab_arena_owner;

DO $register$
DECLARE
  qualification constant text := 'pool-d7a28778da9dc48513c81f348e2f425706791f7ec3434abf7eb2187410f898d7';
  workflow constant text := 'pool-c790079fbfcfef2e748a1dd7c95fb62aa607b379c0e3198fa556273d26fc22bd';
  harness constant text := 'bf1640edf4755de64fb3cbb6d8c162a3e13d255f';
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
  predecessor constant text := format('%L,%L',qualification,workflow);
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
    ('pool-0304d7427a587869a8d9f0970dfd6d17862af481270c13fe55a9760e397fe3e7','DR134','thinkingmachines/inkling-2-mini','primeintellect/flex',1000,
     '0263dd6c79e730b348602c5ce9977e0fd3dca3c54c1ae2d9aaad5acf620becd8','f04ae32d5a083296a62e9b86deaf0bfe874c08e578f2b76c9733654e6e95aebd'),
    ('pool-ba46a79f3b1d8ac8ef823818f132bc9feba794fc0d21463b32f3cee214a981fb','DM134','thinkingmachines/inkling-2-mini','primeintellect/flex',1000,
     '49ee772904bc76028eb693656ee09c1614fc8a9bb2510296c16069df1d136406','0a1426749b9ca574efd5fde27cf923d007367f58c18e38bbb9a39a37dee720c4'),
    ('pool-165aec7602819046fee865be4e43d87fd99be9122d8ea59f82bfc88cfe2fcb26','DW134','thinkingmachines/inkling-2-mini','primeintellect/flex',1000,
     '04e63f78577e93dae3169394c88e014ad373fc25c7006d7f6dfe666775052a81','af0fa83a4d69df722de121346ba996aaa1bdc8e830007f15e65833389cc20463'),
    ('pool-fc11a2e07d1ba79acd6dd57ee54d93556d9ad1a718a1752b46d41f6600bb9d2f','DR129','openai/gpt-6-luna','azure',4500,
     '8b95717563b6549b329935e5280277cd40bf3968535bc29d1508a783b08b1e2e','ec43e889ab5b519af50e9e0b670c7d939639657a837f821a54e09f15aae44cc2'),
    ('pool-b23983a3df17ca093179d8b1ad27b913035bf42149c3311be360e072050ea018','DM129','openai/gpt-6-luna','azure',4500,
     'e81eb56d9d352dcb85356ff9a89cdbcc6e288ae29d0da8c88024ff888462f26b','010104cf90a466c8027d384589f5bcd5290372fe4832e974aa183029f419f415'),
    ('pool-d1bcb6c47a0f8878311e6abf40de5af4b5be9a0847d8f5d70baed0d9f9850b63','DW129','openai/gpt-6-luna','azure',4500,
     '711e8bcf82c354d41d32be791ee421c9869f2243fac7c14b1ae583309ca5e800','a03e38bb10481e4973a7edc9ce5ebf77600c778c8d6030113122d2889e498039'),
    ('pool-6387e36885251826d0a2ed183bf71b4734fd34be197212893ac2530474243b19','DR132','qwen/qwen3.8-27b','deepinfra/fp8',12000,
     'afbc992101644f196da4e60b06cc1ebbb327b30dfbde93765194969323012de5','8e3d674db44cf4e1de3ec9890a4bdda6d6081c0632cb9e43141b7b262245ae63'),
    ('pool-469ba07c8a55142b9231c88982b6a638773613db890bb1e9b4be6bc26c0ffc3c','DM132','qwen/qwen3.8-27b','deepinfra/fp8',12000,
     '86ed6b4ed2e9f0173d71c4064aff55ee27aea17bccbb4c99aafca0dd3a0a3ee4','75a0ff4149520e877296930fd8c05f5369a96ea2d6c8546f9fbae8430038104e'),
    ('pool-871e40c1493b81245f2a14462ad83e6ea287ba387d119cd12d78f5461cbfe72c','DW132','qwen/qwen3.8-27b','deepinfra/fp8',12000,
     '9d2793ccaeb9edb9452984c2a194255044640bf7c2d870296869fe288b91250f','bebbd4c90c6dca0f6e29c15e23ea0d442a399add81b674623c1f094cbc3882ef'),
    ('pool-8d3bbc249b81de23df746dc3541a68c35af0bd3875239de90695ee4cf29a4577','DR099','deepseek/deepseek-v4-pro-0813','deepinfra/fp8',20000,
     'aa5f7f12aa16a5ff13499132f90643ccf736f9c367c3f3f1dc49cf425080d1c0','b0f2a3ebe67efb6a033b27a9f2b9eb235e503f0e0fdc364622c8be29a014fdba'),
    ('pool-9c723c945fffe8328a2195e787859c30b8aad1b3239200e80ecca546b816dad5','DM099','deepseek/deepseek-v4-pro-0813','deepinfra/fp8',20000,
     'fb0ffd52ef77da176d73c894c98c3c38b48091d23067c3d49d4442c33a266aa8','cf0a3f67ecfc25c6f453174cc84861e8ba938971b63f9d0fc21da72fadc7c239'),
    ('pool-6b0add7dc71081ca7e357a80523bb1285518c23bbae5308a9b1f5189cf287e8f','DW099','deepseek/deepseek-v4-pro-0813','deepinfra/fp8',20000,
     '312767d0d8b35c5f1b7a0c6ee305a30c1327a0addd900895e4b92d50fc3b1bbf','a992172899c04895029005785f0744b6cf44e6b91f0b19dfe017303601c69d81'),
    ('pool-178a1e8f1361d39667beedbdbebcb0d29bc1f927c93a7979b982c850dbb7c941','DR121','mistralai/mistral-large-4-0','mistral/zdr',18000,
     '0962678c4009970ab566f42fd17b5bf24d682585c9834a66b57e3f2dc4168067','9c9794d1b55232931b3b16341655b40a2b4d3cb4be696758faff7b81275027a1'),
    ('pool-ab2c79240988eb47d6bc76e5481b973d2b25e9b2bc0dcb33d34cee189a04f4bb','DM121','mistralai/mistral-large-4-0','mistral/zdr',18000,
     'e2c1cb0bc047f7a0ecf9c029daa326b91fcf3da41bca2011826022478029484a','7786ca4e54704453d508795335de48684c03b012794704b09d159e9fbd5befcb'),
    ('pool-9d190674187a04a98086d29fbd855a62a3de2bf87d05f379060d443de2f856b6','DW121','mistralai/mistral-large-4-0','mistral/zdr',18000,
     '255c68c39e64c71657f800741df2a394ec92bc82308a71cc229d7dc1c6941db5','6d43ee81068bafc5833251efc37dc5c9751bfbe6d2d8178398049d14a8c793db'),
    ('pool-60f3892f09aeabf5471d24f8fe29efbf40fec2618cfc517d0b9ab1e9addfc90e','DR125','moonshotai/kimi-k3.1-pro','deepinfra/bf16',32500,
     '8381ed82b7babbb8cce75e225b3f82b70c1103cb37ca3df2747e5c91c0471e11','0d9bd30ad60682214d16ef1a8fa4afbe9d3da6ca166e09effd1cf2168f49e848'),
    ('pool-4511fa2d35fb42db96fe8ad5dc0959e1af81918d90ad5eed33d8d8d29bf579b6','DM125','moonshotai/kimi-k3.1-pro','deepinfra/bf16',32500,
     '3bc3cc4ca0e4bca133d73c672325561a6f12eed3863c437765fd19fb23a1d6ca','5c0e3b40da670a4e9b6591b4bb5bfaa9ccd851bc784f77e1e103a597223238ba'),
    ('pool-bbc98ef53507fe2f55ab93cb9a76cdba44e1215da33c5ddd3f765a444d81ef03','DW125','moonshotai/kimi-k3.1-pro','deepinfra/bf16',32500,
     '1d7d24d8306443a4a19f0c596d2b9e6acc902552b6a50ffe5ed14afb07cd3b83','0428927c5600e4c3ca52dcc8c689e05c31c6b5bafb2739d2b5e40c3b170a4913'),
    ('pool-644e96c8f4f5d6116801e8f41533af76b8a385061fd67ae6a8d621dfc5f1a646','DR097','anthropic/claude-opus-5.5','google-vertex/global',29000,
     'b5140afbe88a089c0f1ac5b9fe8f9e1602751d7585c529a9c9893fe6e891ba09','b9acc93fd1e14634f052b384b4da619916ef82e37f8f825dcce0ff0786412913'),
    ('pool-b2234e5242714d0405fd7784df34135456828fcd3828738748aeea60c58919dc','DM097','anthropic/claude-opus-5.5','google-vertex/global',29000,
     'e3eb2ffa013f053283d53a2536553da569ce1144148053ffb5872d2915725ed8','20ce5d423850a0d615a1c52f64fe251ab0b3637c06a32192f6f231bf333d9e76'),
    ('pool-e3e1778b19122e1f9423253e7170b0d31726e7365b683758370a4e6bbac90f4c','DW097','anthropic/claude-opus-5.5','google-vertex/global',29000,
     'b7fa58eae4930510837a9636b032455e883fd7540827079d4e7aa845a81a5f2e','8915c2869980b1069d28221dff7e1983a399be7770c0d31c54f70e036ffb71e3'),
    ('pool-f8d76cab3376bfa37f43df39d95db3f3177a4bb0638451492a60ef76b203fa46','DR135','thinkingmachines/inkling-2-mini','primeintellect/flex',1000,
     '755624ce2be26673fff8893295e2aaf487666d6156b9d404135e6e2ad05ad638','5632723df5acec356cd3b34f76a60d25d1ddb03ee248e4f6739ba469554c18c0'),
    ('pool-81eadb0733c0c5e41ba37615aa1227666f6988ac681034e3957d7d9f03dd2a09','DM135','thinkingmachines/inkling-2-mini','primeintellect/flex',1000,
     '6a6e6ed2db1c711bf6d760a9ed34cc63ae31aac5cfc99ac7671b45e01aa54d2f','81d02148163dbe7336c49e075dd57a3b578051e5e653aa3a99abc428943fa4ad'),
    ('pool-aabe5f72f79c86fe157462b24a5478f6c8e92ae406505cfb770bdc5538d45338','DW135','thinkingmachines/inkling-2-mini','primeintellect/flex',1000,
     'e6e1493fd62363c3e22802571b5ca79db714e2dc5bcd4fbda82d9d93b7802ad8','e7945e17c630e57f17934e2c3ea01aaeb656ca5be25ee7b9f161f026935e081a')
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
    ) THEN RAISE EXCEPTION 'domain roster conflict %',r.prefix; END IF;

    INSERT INTO public.collection_batches
      (batch_id,mode,harness_commit,scenario_ids,models,prices,budgets,experiment_terms_hash)
    VALUES (r.bid,'live',harness,scenarios,models_list,zero_prices,caps,terms)
    ON CONFLICT (batch_id) DO NOTHING;
    IF NOT EXISTS (
      SELECT FROM public.collection_batches b WHERE b.batch_id=r.bid
        AND (b.mode,b.harness_commit,b.scenario_ids,b.models,b.prices,b.budgets,b.experiment_terms_hash)
          = ('live',harness,scenarios,models_list,zero_prices,caps,terms)
    ) THEN RAISE EXCEPTION 'domain batch conflict %',r.prefix; END IF;

    FOR scope IN SELECT * FROM (VALUES
      (r.canary,format('SN71 domain %s %s canary, slots 0-1',r.prefix,substr(r.bid,6,8)),2),
      (r.remainder,format('SN71 domain %s %s remainder, slots 2-9',r.prefix,substr(r.bid,6,8)),8)
    ) AS approved(digest,description,n) LOOP
      digests := array_append(digests,scope.digest);
      INSERT INTO arena_ops.approved_scopes(scope_sha256,purpose,slot_count,max_spend_microusd)
      VALUES (scope.digest,scope.description,scope.n,r.cap*scope.n)
      ON CONFLICT (scope_sha256) DO NOTHING;
      IF NOT EXISTS (
        SELECT FROM arena_ops.approved_scopes a WHERE a.enabled AND a.scope_sha256=scope.digest
          AND (a.purpose,a.slot_count,a.max_spend_microusd)=(scope.description,scope.n,r.cap*scope.n)
      ) THEN RAISE EXCEPTION 'domain scope conflict %',r.prefix; END IF;
    END LOOP;

    predicates := predicates || format($check$
        OR (batch_id=%L AND mode='live' AND slot BETWEEN 0 AND 9 AND attempt=1
            AND scenario_id=%L||(slot+1)::text AND model=%L
            AND budget_microusd=%s AND deepline_key_id IS NULL
            AND reward_rate_bps IS NOT DISTINCT FROM 13000)$check$,
        r.bid,r.prefix||'-s',r.model,r.cap);
  END LOOP;
  IF (SELECT count(DISTINCT v) FROM unnest(ids) v) <> 24 OR cardinality(mini_ids) <> 6
     OR (SELECT count(DISTINCT v) FROM unnest(digests) v) <> 48 OR ceiling <> 3540000
  THEN RAISE EXCEPTION 'domain registration count or ceiling changed'; END IF;

  -- Extend only 986's adjacent qualification/workflow entries. The two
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
    THEN RAISE EXCEPTION 'unexpected 986 predecessor in %',f; END IF;
    IF f=dispatch AND strpos(body,format('(p_model=%L AND p_route=%L AND j.batch_id NOT IN (',
        'thinkingmachines/inkling-2-mini','primeintellect/flex'))=0
    THEN RAISE EXCEPTION 'unexpected Mini dispatch predicate'; END IF;
    SELECT predecessor||','||string_agg(quote_literal(v),',' ORDER BY i) INTO extended
      FROM unnest(CASE WHEN f=dispatch THEN mini_ids ELSE ids END) WITH ORDINALITY AS t(v,i);
    IF cardinality(string_to_array(body,extended))=expected+1 THEN
      IF EXISTS (SELECT FROM unnest(ids) v WHERE strpos(replace(body,extended,''),v)>0)
      THEN RAISE EXCEPTION 'extra domain predicate in %',f; END IF;
      CONTINUE;
    END IF;
    IF EXISTS (SELECT FROM unnest(ids) v WHERE strpos(body,v)>0)
    THEN RAISE EXCEPTION 'partial domain predicate in %',f; END IF;
    EXECUTE replace(body,predecessor,extended);
    IF (SELECT to_jsonb(p)-'prosrc' FROM pg_proc p WHERE p.oid=f) IS DISTINCT FROM attrs
    THEN RAISE EXCEPTION 'evaluation function privileges changed in %',f; END IF;
  END LOOP;
  SELECT pg_get_functiondef(p.oid) INTO STRICT body FROM pg_proc p
   WHERE p.oid='public.collection_consume_evaluation_request_v2(uuid,text,text,text,text,text,text,text,bigint,uuid,text,text,text)'::regprocedure;
  IF EXISTS (SELECT FROM unnest(ids) v WHERE strpos(body,v)>0)
  THEN RAISE EXCEPTION 'domain roster leaked into v2 job-row path'; END IF;

  SELECT pg_get_expr(conbin,conrelid) INTO STRICT body FROM pg_constraint
   WHERE conrelid='public.collection_jobs'::regclass
     AND conname='collection_synthetic_key_scope' AND contype='c';
  SELECT count(*) INTO registered FROM unnest(ids) v WHERE strpos(body,v)>0;
  IF registered NOT IN (0,24) OR strpos(body,qualification)=0 OR strpos(body,workflow)=0
  THEN RAISE EXCEPTION 'unexpected domain synthetic-key predicate'; END IF;
  IF registered=0 THEN
    ALTER TABLE public.collection_jobs DROP CONSTRAINT collection_synthetic_key_scope;
    EXECUTE format('ALTER TABLE public.collection_jobs ADD CONSTRAINT collection_synthetic_key_scope CHECK ((%s)%s) NOT VALID',
                   body,predicates);
  END IF;
END $register$;

DO $restore_acl$
DECLARE state record;
BEGIN
 SELECT * INTO STRICT state FROM eval_987_acl;
 IF NOT state.had_create THEN REVOKE CREATE ON SCHEMA public FROM lab_arena_owner; END IF;
 IF (SELECT nspacl FROM pg_namespace WHERE nspname='public') IS DISTINCT FROM state.nspacl THEN
   RAISE EXCEPTION 'public schema privileges changed';
 END IF;
END $restore_acl$;
NOTIFY pgrst,'reload schema';
COMMIT;
ALTER TABLE public.collection_jobs VALIDATE CONSTRAINT collection_synthetic_key_scope;
