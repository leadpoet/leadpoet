-- Register the frozen one-call Opus scorecard roster for evaluation only.
-- The vault's strict response-schema admission remains independent of this
-- database roster; this migration binds its batch, slot and route identity.
-- No selected slots, jobs, receipts or funding are created here.
-- Requires the scorecard source at 7dcfda27f1431c311430390c48f394d829bbd95c.
BEGIN;
SET LOCAL search_path=pg_catalog;
SET LOCAL lock_timeout='5s';
SET LOCAL statement_timeout='60s';
SELECT pg_advisory_xact_lock(hashtextextended('lab-arena-claim-control',0));
SELECT pg_advisory_xact_lock(hashtextextended('collection_claim:finney:71',0));

DO $register$
DECLARE
 scorecard constant text:='pool-19bc4d2455ac432bc0ba0c2d267a68ce08c7410465cc1d47483b3db954d2e384';
 poet_commit constant text:='7dcfda27f1431c311430390c48f394d829bbd95c';
 terms constant text:='sha256:1655fcba4ba721aa1559c073e1430853450b1771ebf2dea7c74c5a74c4768df1';
 opus constant text:='anthropic/claude-opus-5.5';
 route constant text:='google-vertex/global';
 cap constant bigint:=150000;
 scenarios jsonb; roster_models jsonb; roster_prices jsonb; roster_budgets jsonb;
 tail_marker text;
 tail_extended text;
 size_marker constant text:='total NOT IN (72,80,96,160,200,600,800,1520)';
 size_extended constant text:='total NOT IN (72,80,96,160,200,600,800,1240,1520)';
 turn_marker constant text:='CASE WHEN total IN (96,160,200,600) AND b.batch_id NOT IN (';
 turn_extended constant text:='CASE WHEN total IN (96,160,200,600,1240) AND b.batch_id NOT IN (';
 scorecard_scopes constant text[]:=ARRAY[
  'ecd2106675ab35b0e53845384db00abfe6ab26c4ceec08cbe934aced587c31b9',
  '977e0c73e4d470154e2d1ed62b9c34ab3ba0d1346673ccfc5c61707f728eca5b',
  'a1c193d1ac653b76c844f1d6a597ecc94550a1f6d7a747badae42974339cb46a',
  'd888565f0db97a2d1469d87b1e720ac724fe7a7fe1b94f1cbdac6dfa87eeaa6a',
  '698e7360ad00c177eb311c7dbcf7bded14345370dd966d4984192088e6c6fafa',
  'b8768c3e60949dc1f8fe0ee801dbfccfec9afd6095c86acea65e4382a3e4a1e9',
  'bef9c51017e3b4eadba74d6e4a3dba0a789bfd3c13af2994f9d7711576758ee7',
  'c1439c65e709223b269ab1f42525f9a0e2ecf0cd95885bb1ef4511c9eab1671f',
  '615c185fbe56e47cf44323e264f1fbbf23535564ebf9206c531b4d45c96704f9',
  '8f043a9e5e6ffd86a02a8e4d254db7bfd21fa9c3009362bbe32b3ed7e132eb41',
  'f1115584ba1ac52093f9dd998e14971853441a82a99f6f11443cfff6e9a7814c',
  '691d3453e6a4facc54848a7c734b557744d57ccdf5f8b3987b20a6af34055741',
  'c326d37f7530ac97b4dac26d77d0a3a942b199f6e60924160165f9ba018c771f',
  'b1c5e38fd842834eb508cf742e364cbc764b9e51a9501685a1a3249f1fd00f7d',
  '554073ceab5cbf6598d823ad2cbdada9338b97a311560e89c10d17c0e4740ff5',
  'fa84b15c5a4dea8e0827128cd920596edf18c11e192504cab7fffed7f89963f9',
  '23a6e709d7f3c6c503a5076382419e317cc1af62269fd00c1df3e771d7772da3',
  'b7f18826f5753e2b5f08a83ab3006b247e740518d56189f53723ff8d3af03dd7',
  '0dcf14b66e559828a0bb71ca595327781ce832791b8cb57faf3cec815f8a318c',
  '330f13f31d3bcd75c3763d0a8432b3fa58e1782e9a14334943aa6dee97a028d1',
  'c80fad572c06cf4e0b74fbfcc63f0e72ec1675704ee851da9fc5c2d6163d34a5',
  'e9051f2aa54f32639808a5f8049af0183bfae248536cadea5e8f703954060e21',
  '3f955b26d9c243e0b85841a75f5b76e883b320abc282d14e26207237482a5797',
  'd190c8ddb6de98925a68ebfa1366015160c1d48987333031298cc2fd0cde4569',
  'd90a19ef3268e4c9fafdf142b703783d998bd4baca1c1e884fc8ae726fee6a1f',
  'ac960e59ee4639475a2cba0d94d2e8989b79930aa85a2df4b08ad708177a6888',
  'c87d1722318aa8386e4556e7a36ed955107cfddafb9898b81eb6f95611c0c73f',
  '995de9077b114b6f904a95ee12d8995ec45eee49c5239e106c7230e483fa865e',
  '39066270e42d93130be111af100aa0e37ddd141523d094fc66489310a111f150',
  '88134fa0eb6d01d64f5a4cb52898c1680e280fcce90e6ba27f31bfee58c1a54a',
  'c16e520660c5f559e1759108c1dcf6ae78b10d3d249d5534f4edcbb052570a59',
  '35cb54386bfcd2ce164afdfffb3541b4481bb7062bd69fd12f6215529d49fd76',
  '4a60cd2ec82bf4722a7fbeca6ad098e48610ffddf14040121b92ac793901b3fb',
  '3bb6e602aaf0680d7523b5cc1c00434cb7b27b820de8dba9b27db68873009ba9',
  'b21ea4589b467b32c8757a76cd313a6f4790e0ec35b20bc3b1d85bdcb960b8d2',
  'a1b950c936b824fe530f376fd52bc7d890f41caee6e90919c2193fbd2ca04f53',
  'cbdd06156363edbc78e20658cadf527a6640c8d9cda45ab5c425a594deffb23d',
  '8203e478fc544e5e7140c1e9adcaa6ea41cd2c4b25efcfe85a9eabda05881380',
  'f584882c0a212eed610df36f30506b0c7884275cc2626b25576a02b8c1d53e0d',
  'a051d5f4af49ad6d98f8cbf4170f4b839bc895ea7a198890ceeb815582a3f0a8',
  'ec940e7beb74557b64d0d19e896484732792be7560e119cdc759115929aa8d2c',
  '5642d13c666952436c686f525675806d929baf56d7b19deb77c8e2f95a8a3b95',
  '857a4001733d1e0159f334e984260849783ae1bc52f683cf99f979a2115f79ca',
  '1fe1b3c80b1d7d0e45a89d5f6848d84f7f82605071b128b2c70b1ff31f178df3',
  '098af836f67aa8cc22f248087924b8c0867dad5473683621a0c3bf7df27660be',
  '1cbe5ebe32bab5122d2851f3e2c1461a6bf2e952b5c3f01be2142b22c60234c6',
  '70309e3dcd95e2a86f09c916fc3a078328257c985185570dfea9a82e73b4aaf9',
  '860f9dcff2d239488727ca0b6f57796597482cbf38efab1ad15ec60eeec49022',
  'b4d5342695b33381af93af87fb292d0a0c478072fa09ed582d97b866b8bfb6c4',
  '2d9d985af757e1678341c4488d793e7c8680e3da665a268eb30cf5e449aa587b',
  '0bd0f1552a6996b20dccc8e3aaf4b5c2c3a49eba186a0a0147290fe4e49fa144',
  'da03eb79bb637ba0cf2da8b6d59040fa35ac062220fbc61c4048ef0706ed10fb',
  '898efb34309061306ed511780fd6788ff06517a5eb9b01665a3c8d3dbc285740',
  '08b64f25cf92fd905177cc00e0e6021a866b985e5180bbd72703f771b70b1dd7',
  '5c3e5a5a33182d3890b1adf84ef9fc635d52c96f91df90f7ef535063d2b2e597',
  '2c9133fcd030ed0992bdf274eebb67899ed7b910938372b342464314f4b5f84f',
  '5e06211e1fea16213580b381fad0b725b434d88ce820eae45f6829403f33f4c2',
  '774416db0fd42571dd193c731f89147f6b74f18ace85b4297ceb670d6586f379',
  '12ef2587b5a2772498413a9d3f2601e4ea26ae0662fb7d3e8d99d82887b063d4',
  '4f0a7c81e1f9442e882f73656b034381604eb75afb923e545ea2cf9f7242f986',
  'ad7f7ce131f9189564cb16b7f8068f4b07ad2387b9ce62cc640b168719ff6941',
  '8922520913861c00f51ded42545cc9c90b00479446f804d4189e53db5ef262dd',
  '4faa5708f22ad2aaf350356411715e07a84e4b8d8eaf795664ba4e135dc4e00f'
 ];
 starts constant integer[]:=ARRAY[0,2,22,42,62,82,102,122,142,162,182,202,222,242,262,282,302,322,342,362,382,402,422,442,462,482,502,522,542,562,582,602,622,642,662,682,702,722,742,762,782,802,822,842,862,882,902,922,942,962,982,1002,1022,1042,1062,1082,1102,1122,1142,1162,1182,1202,1222];
 stops constant integer[]:=ARRAY[2,22,42,62,82,102,122,142,162,182,202,222,242,262,282,302,322,342,362,382,402,422,442,462,482,502,522,542,562,582,602,622,642,662,682,702,722,742,762,782,802,822,842,862,882,902,922,942,962,982,1002,1022,1042,1062,1082,1102,1122,1142,1162,1182,1202,1222,1240];
 i integer; f regprocedure; body text; attrs jsonb; scope text;
BEGIN
 SELECT jsonb_agg(format('SC-s%s',slot+1) ORDER BY slot),
        jsonb_agg(opus ORDER BY slot)
 INTO scenarios,roster_models FROM generate_series(0,1239) AS slots(slot);
 roster_prices:=jsonb_build_object(opus,0);
 roster_budgets:=jsonb_build_object(opus,cap);

 INSERT INTO public.collection_evaluation_rosters
   (batch_id,namespace,purpose,route_map,slot_caps,canary_slots,max_unique_requests)
 VALUES(scorecard,'evaluation','evaluation_chat_v1',jsonb_build_object(opus,route),
        jsonb_build_object(opus,cap),ARRAY[0,1],64)
 ON CONFLICT (batch_id) DO NOTHING;
 IF NOT EXISTS (SELECT FROM public.collection_evaluation_rosters r
   WHERE r.batch_id=scorecard
     AND (r.namespace,r.purpose,r.route_map,r.slot_caps,r.canary_slots,r.max_unique_requests)=
         ('evaluation','evaluation_chat_v1',jsonb_build_object(opus,route),
          jsonb_build_object(opus,cap),ARRAY[0,1],64))
 THEN RAISE EXCEPTION 'scorecard evaluation roster conflict'; END IF;

 INSERT INTO public.collection_batches
   (batch_id,mode,harness_commit,scenario_ids,models,prices,budgets,experiment_terms_hash)
 VALUES(scorecard,'live',poet_commit,scenarios,roster_models,roster_prices,roster_budgets,terms)
 ON CONFLICT (batch_id) DO NOTHING;
 IF NOT EXISTS (SELECT FROM public.collection_batches b WHERE b.batch_id=scorecard
   AND (b.mode,b.harness_commit,b.scenario_ids,b.models,b.prices,b.budgets,b.experiment_terms_hash)=
       ('live',poet_commit,scenarios,roster_models,roster_prices,roster_budgets,terms))
 THEN RAISE EXCEPTION 'scorecard batch conflict'; END IF;

 -- 973's five final named-batch literals are the installed predecessor.
 tail_marker:=quote_literal('pool-78179a7c7f608d6631e1bab22092ea4b4b81c262e090b6954c99a1ba7d5c0e39')||','||
   quote_literal('pool-8deb6b2e5a641b01f2fa7b5c6f34a8916ee3cb3312797fa4e8adfddd42b770c6')||','||
   quote_literal('pool-dcb64b6c0543a2ffba3b7cdcdf52d5b2dbf972027aa390c805563719ef4e18bb')||','||
   quote_literal('pool-534d3744da40f4f98b290e359ee96aadcd931773c4f6124558148b8176d12c0a')||','||
   quote_literal('pool-fd7c1714db0a7f2fdc81ecbbaa4e0a78320b35205ad58234395d5fcd5543bceb')||')';
 tail_extended:=replace(tail_marker,')',','||quote_literal(scorecard)||')');
 FOR f, i IN SELECT * FROM (VALUES
   ('public.collection_governed_claim_v1(uuid,text,text,text,text,jsonb,jsonb,jsonb,jsonb,text,text,bigint,jsonb)'::regprocedure,1),
   ('public.collection_verified_generator_bill_v1(uuid)'::regprocedure,1),
   ('public.collection_reward_job_guard_v1()'::regprocedure,2),
   ('public.collection_evaluation_release_v1(text)'::regprocedure,2),
   ('public.collection_held_evaluation_draws_v1()'::regprocedure,1)
 ) AS targets(fn,n) LOOP
   SELECT pg_get_functiondef(p.oid),to_jsonb(p)-'prosrc' INTO STRICT body,attrs
   FROM pg_proc p WHERE p.oid=f AND p.proowner='lab_arena_owner'::regrole;
   IF strpos(body,tail_extended)>0 THEN CONTINUE; END IF;
   IF cardinality(string_to_array(body,tail_marker))<>i+1 OR strpos(body,scorecard)>0
   THEN RAISE EXCEPTION 'unexpected scorecard evaluation predecessor in %',f; END IF;
   EXECUTE replace(body,tail_marker,tail_extended);
   IF (SELECT to_jsonb(p)-'prosrc' FROM pg_proc p WHERE p.oid=f) IS DISTINCT FROM attrs
   THEN RAISE EXCEPTION 'scorecard evaluation function privileges changed in %',f; END IF;
 END LOOP;

 -- Generic roster guards already bind the array-indexed model/scenario/cap.
 -- Admit this 1,240-slot roster without changing any existing roster sizes.
 FOR f IN SELECT x::regprocedure FROM unnest(ARRAY[
   'public.collection_evaluation_job_guard_v1()'::text,
   'public.collection_consume_evaluation_request_v1(uuid,text,text,text,text,text,text,text,bigint,uuid,text,text,text,text)'::text
 ]) AS u(x) LOOP
   SELECT pg_get_functiondef(p.oid),to_jsonb(p)-'prosrc' INTO STRICT body,attrs
   FROM pg_proc p WHERE p.oid=f AND p.proowner='lab_arena_owner'::regrole;
   IF strpos(body,size_extended)>0 THEN CONTINUE; END IF;
   IF cardinality(string_to_array(body,size_marker))<>2
   THEN RAISE EXCEPTION 'unexpected evaluation size predecessor in %',f; END IF;
   EXECUTE replace(body,size_marker,size_extended);
   IF (SELECT to_jsonb(p)-'prosrc' FROM pg_proc p WHERE p.oid=f) IS DISTINCT FROM attrs
   THEN RAISE EXCEPTION 'scorecard evaluation guard privileges changed in %',f; END IF;
 END LOOP;

 -- The installed one-call branches use the same exclusion list as the
 -- earlier single-turn rosters. Add 1,240 to the size arm only; the named
 -- batch exclusion list itself stays unchanged.
 SELECT pg_get_functiondef(p.oid),to_jsonb(p)-'prosrc' INTO STRICT body,attrs
 FROM pg_proc p WHERE p.oid='public.collection_consume_evaluation_request_v1(uuid,text,text,text,text,text,text,text,bigint,uuid,text,text,text,text)'::regprocedure
   AND p.proowner='lab_arena_owner'::regrole;
 IF strpos(body,turn_extended)=0 THEN
   IF cardinality(string_to_array(body,turn_marker))<>2
   THEN RAISE EXCEPTION 'unexpected evaluation turn predecessor'; END IF;
   EXECUTE replace(body,turn_marker,turn_extended);
   IF (SELECT to_jsonb(p)-'prosrc' FROM pg_proc p
       WHERE p.oid='public.collection_consume_evaluation_request_v1(uuid,text,text,text,text,text,text,text,bigint,uuid,text,text,text,text)'::regprocedure)
       IS DISTINCT FROM attrs
   THEN RAISE EXCEPTION 'scorecard turn guard privileges changed'; END IF;
 END IF;

 -- This roster deliberately stays on the v1 named-batch path; v2 must not
 -- gain a new job-row allowlist entry.
 SELECT pg_get_functiondef(p.oid) INTO STRICT body FROM pg_proc p
  WHERE p.oid='public.collection_consume_evaluation_request_v2(uuid,text,text,text,text,text,text,text,bigint,uuid,text,text,text)'::regprocedure;
 IF strpos(body,scorecard)>0 THEN RAISE EXCEPTION 'scorecard leaked into the v2 job-row path'; END IF;

 SELECT pg_get_expr(conbin,conrelid) INTO STRICT body
 FROM pg_constraint WHERE conrelid='public.collection_jobs'::regclass
   AND conname='collection_synthetic_key_scope' AND contype='c';
 IF strpos(body,scorecard)=0 THEN
   IF strpos(body,'pool-fd7c1714db0a7f2fdc81ecbbaa4e0a78320b35205ad58234395d5fcd5543bceb')=0
   THEN RAISE EXCEPTION 'unexpected synthetic key scope predecessor'; END IF;
   scope:=format($guard$(%s)
     OR (batch_id=%L AND mode='live' AND slot BETWEEN 0 AND 1239
         AND scenario_id='SC-s'||(slot+1)::text AND model=%L AND budget_microusd=150000
         AND deepline_key_id IS NULL AND reward_rate_bps IS NOT DISTINCT FROM 13000)$guard$,
     body,scorecard,opus);
   ALTER TABLE public.collection_jobs DROP CONSTRAINT collection_synthetic_key_scope;
   EXECUTE format('ALTER TABLE public.collection_jobs ADD CONSTRAINT collection_synthetic_key_scope CHECK (%s) NOT VALID',scope);
 END IF;

 IF to_regclass('arena_ops.approved_scopes') IS NOT NULL THEN
   IF cardinality(scorecard_scopes)<>cardinality(starts)
      OR cardinality(starts)<>cardinality(stops) THEN
     RAISE EXCEPTION 'scorecard scope plan cardinality differs';
   END IF;
   FOR i IN 1..cardinality(scorecard_scopes) LOOP
     INSERT INTO arena_ops.approved_scopes
       (scope_sha256,purpose,slot_count,max_spend_microusd)
     VALUES(scorecard_scopes[i],
       format('SN71 scorecard Opus 5.5 one-call strict-schema receipt %s:%s (SC-s%s..SC-s%s)',
              starts[i],stops[i],starts[i]+1,stops[i]),
       stops[i]-starts[i],(stops[i]-starts[i])*cap)
     ON CONFLICT (scope_sha256) DO NOTHING;
   END LOOP;
   IF (SELECT count(*) FROM arena_ops.approved_scopes
       WHERE enabled AND scope_sha256=ANY(scorecard_scopes))<>cardinality(scorecard_scopes)
   THEN RAISE EXCEPTION 'scorecard approved scope is disabled'; END IF;
   FOR i IN 1..cardinality(scorecard_scopes) LOOP
     IF NOT EXISTS (SELECT FROM arena_ops.approved_scopes s
       WHERE s.scope_sha256=scorecard_scopes[i]
         AND s.slot_count=stops[i]-starts[i]
         AND s.max_spend_microusd=(stops[i]-starts[i])*cap
         AND s.purpose=format('SN71 scorecard Opus 5.5 one-call strict-schema receipt %s:%s (SC-s%s..SC-s%s)',
                              starts[i],stops[i],starts[i]+1,stops[i])
         AND s.enabled)
     THEN RAISE EXCEPTION 'scorecard approved scope differs at index %',i; END IF;
   END LOOP;
 END IF;
END $register$;
NOTIFY pgrst,'reload schema';
COMMIT;
ALTER TABLE public.collection_jobs VALIDATE CONSTRAINT collection_synthetic_key_scope;
