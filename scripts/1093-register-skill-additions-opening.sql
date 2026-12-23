-- Poet #115. Register the two six-block skill rosters. Only AW00 and AR00 may open.
-- The 20 opening slots have a combined provider ceiling of 103820 micro-USD
-- and a reward ceiling of 134980 micro-USD at 13000 bps, rounded per job.
-- The other 100 slots stay disabled. A separate reviewed migration must reconcile
-- the opening and check remaining capacity against both cumulative card limits.
-- Keep offers unstaged during migration. This script selects and funds no work.
BEGIN;
SET LOCAL search_path=pg_catalog;
SET LOCAL lock_timeout='5s';
SET LOCAL statement_timeout='60s';
SELECT pg_advisory_xact_lock(hashtextextended('lab-arena-claim-control',0));
SELECT pg_advisory_xact_lock(hashtextextended('collection_claim:finney:71',0));

CREATE TEMP TABLE eval_1093_acl ON COMMIT DROP AS
 SELECT nspacl,has_schema_privilege('lab_arena_owner','public','CREATE') AS had_create
 FROM pg_namespace WHERE nspname='public';
GRANT CREATE ON SCHEMA public TO lab_arena_owner;

-- Keep just the aggregate receipt commitments through the separate constraint scan.
CREATE TEMP TABLE eval_1093_windows (
  scope_sha256 text PRIMARY KEY, batch_id text NOT NULL, purpose text NOT NULL,
  slot_count integer NOT NULL, max_spend_microusd bigint NOT NULL, opening boolean NOT NULL
) ON COMMIT PRESERVE ROWS;

DO $register$
DECLARE
  inventory constant text := $pins${"batch":"pool-836611524be4c5f1b4c1ee78c8f08d2ea70a196f36c2dd74448193a981bbdac9","more":"838ce40d82099e4a34d8c7431492a3f2a1f610a81f401b9fe8e31d1b1f217765","pair":"a19ae546be556ce72e860400e08b3dff540b95846e19cafbf65458b1859dbe3e","prefix":"AW00"}
{"batch":"pool-0fbce424393df488002aae95f17203eda0e6fda86911f854ee8effb902e07441","more":"c524526384d0077743239d4d3c09a263f88163d9f9cf8a11b6c3237bcf21832a","pair":"b6187da58ac5541f745d64787f29b2fe9a511b66162bc7fc2b172664e0732cb3","prefix":"AW01"}
{"batch":"pool-e22d935984f046592d131561e6a6c312db95d7cd1ab4fe7efeedb3d0045d759b","more":"36c1041ec45fb11dd755e71193add41225a4c55eb62c48e0979fff5aa79976f9","pair":"71051a73c76792631bc5823a2ed2ee929891d3f12dac50d2086774a2deb70032","prefix":"AW02"}
{"batch":"pool-afa14cfd951b25770c80c77e6f0ac0829c563d9dcc1a7b537cd39a6802bdd41d","more":"382a305db16305021d8e9e9f48ad9c6862711c010a79fb30d925d4a46e0d1c29","pair":"918fedbc76171b9c88ac7318885949b3fd6e0aa2d43848e41aaa97c2d99d6f96","prefix":"AW03"}
{"batch":"pool-057530cd70e33ccf6adecee1fa38dc6477a87333e07aa328c2b5dfcc5afbd0ca","more":"5cb5f32fc9748500c1f6d9fe8c539a71f97b66f52528246ac732094609c9e5e4","pair":"2bd3d1155db67b216e88c2696882fdcd7e76506e79868a2937de4a4b8a0554a4","prefix":"AW04"}
{"batch":"pool-4ac82e338c721faee7c7282bca3c84f7e410040fd52f57c20d090d330dcd1ff1","more":"f05093b603b54fc5258cc1ef425b07b87a9ed517164f590e4ff0b627e5c157a3","pair":"3e59289bafef16392f583baf5bfe73a1a265cbbab6918a27d4f6199a22f2aae4","prefix":"AW05"}
{"batch":"pool-a9feb23ab57bfb181f78228f0e702572f4bbfa8da793aa7768eeb5eeb4014a19","more":"00b3a73a5a92889b2985c75888b2c456f84d960a81153982988e232cc12c96ef","pair":"2bd08e822047500489c682681e9255270afeb6142c11b41ec694fd990192a042","prefix":"AR00"}
{"batch":"pool-f1a06ce6d296088fb86f162908f3f8ca91869c91724c1220c90620f0c33e7514","more":"61e09ef1bc2fc875422aebb13ef68d7a528588b7942497de55cfef19b6b6d80e","pair":"11102e9f0bead5efd3338243d37262be25b825ee507cc466327fdb6658f5e50b","prefix":"AR01"}
{"batch":"pool-fe15469b4558cf148c9b39e1cade94db87088ef2ea71eb0a2c13150eaac183cd","more":"46194ac2ad95a30cc17c29cc43e9dcc484930487b11414ece7ee4ae585783a8f","pair":"5a89d8ca11e47488cf2dce4abbcd6da9008ff9a4e89e55436f4395b341bcf967","prefix":"AR02"}
{"batch":"pool-09ffe6273ee690f6b8310dacc6f83b7982b7fa218b9026f51bf4d28384ff1f14","more":"c6c579881ce0ef980795e4f93865dac2af4e6d20ff4adeda0ba41dae7ac4cd91","pair":"855d8f47faf3cf4de0e28870b78b3c3d6967dd495eb890cb978d9dce4cf3f242","prefix":"AR03"}
{"batch":"pool-ed7ef4a28499a2dab10a1c55f2611f8a1f3848efe0a2d9d037dff548ec50a2df","more":"c1f4a2673e6e46b677e1258068143d04eab32390ea4f23045729f353a0594ef7","pair":"9d408734cea6ddcb6d1de8ac4f6834f50b44712d9dc545c530b8c9132f3a31fb","prefix":"AR04"}
{"batch":"pool-47f9faf9a78bee7ffce2f8ead291e676b27021baa87dd8b97731c71e2f0607b7","more":"b7b7ad60944523af422c74957cb08248d0e36e39145541599532e7c0e74275d3","pair":"738f1dd45d7eff63d520f198afdd0f4253dd454b55277aa0119a93959098cfae","prefix":"AR05"}$pins$;
  expected_inventory_sha256 constant text := '71939864ad87c22d3da7cab4fb1458b49bbdbbd6bdb2e42bcccf4a7504e9b382';
  source_commit constant text := 'eb914a2f27f5547c4c6d6f91eec634d0dbd14cf0';
  terms constant text := 'sha256:1655fcba4ba721aa1559c073e1430853450b1771ebf2dea7c74c5a74c4768df1';
  model_id constant text := 'thinkingmachines/inkling-2-mini';
  route_id constant text := 'primeintellect/flex';
  expected_prefixes constant text[] := ARRAY['AW00','AW01','AW02','AW03','AW04','AW05',
                                               'AR00','AR01','AR02','AR03','AR04','AR05'];
  expected_caps constant bigint[] := ARRAY[5248,5244,5244,5245,5243,5249,5134,5138,5138,5145,5138,5146];
  slot_cap bigint;
  routes constant jsonb := jsonb_build_object(model_id,route_id);
  caps jsonb;
  zero_prices constant jsonb := jsonb_build_object(model_id,0);
  -- Preserve the 21 Sales panel entries through 1086 and all 48 entries from 1090.
  predecessor_batches constant text[] := ARRAY[
    'pool-9adf2d751b7628638b04242a06a09cc40a12ff1fe818bac5d1883611c4d8e729',
    'pool-5062137e34aa70e1e1b40ec9387c38991498e4edb91adde635472373c2734a59',
    'pool-ed1e8b07bd62f2de2f3079f740cdea76ab893624c53739fd46bc0076f60082c7',
    'pool-f7f7b893cf545a9c82d78f23aa4711377e78ee3e1b72885bdde5439c31a4b2b1',
    'pool-b3e7f9de0feeda57f7e6fdfd5a6e8144baef746e3e3f0105e845066d52c02d8e',
    'pool-0649b0c262a340c68339ae3bfb59995c2682ddc36eca05d43dd522df7ad582e2',
    'pool-2233e260bcbc98b2ca6cdf1fa61da76133cfb72f2478c675596f51ba359c83a8',
    'pool-741efa1e53d7caa9c99db757251e8c14e95f36bf8208684376f31e2fd5bcceda',
    'pool-3861a8e2a2553720a114d3038f2cd73a0af304c692bddec0f338fbe26ea5a14d',
    'pool-fab068324a98e3e70d8e3e5584a7ac6089985f81e67de6a4f99929d1a0d1016f',
    'pool-cccc42427eeabac8dd64b00f98dc39bafec34081833be60294230b70454821d8',
    'pool-eb0a3f5d7e891f9efb0179e88372c3183dc5cebc1c7abfba7aaa9f8c27e6118c',
    'pool-92fb702767eb8cfb40bcdf3737b02a30a2a262ee41003262ce5a847b8c580d2a',
    'pool-506ab1c641889826bcde0ad312295e4aff9df8b3405f94e291664de088cc84e0',
    'pool-4532ea10bbedf03e4c89caa6d0f26642cf9fb0c1c0bf08044599057ba9c92bb3',
    'pool-ef93762a795c90ace8eb159e28261a1c9b6d86c0de8db12432516ccf5cffbefa',
    'pool-fca9bd69355bef32129ea55c38a2f583986b72a4b0015499afed2603b6913ff2',
    'pool-8d95428553e62470a2371546ce927f9857c73ef7f6de01ffb0305858a8c482df',
    'pool-016b75a7e5f676778dc7192e5566fc06556eb302fb7dd8e29978488eacce3805',
    'pool-1093d7b42572456f80f0b2bc1850805a0d91524734803986906ad18799a2da1a',
    'pool-5f0b075458e21755dde880ff0ea18509cbe22aae1d07e6179006311849b79d13',
    'pool-212454ba6e86289c8c4b777d3d93960cf83c9d1dc794f87f0012c70b14b67254',
    'pool-69cbf0aa76a0cd25bb97c75f92b1510e2e1a16ee9fd38e52dd0912514347cc73',
    'pool-3dc53dfa1f4d244a7878e2896926b147733c6e5885c9b53a05637585b22f9f90',
    'pool-dcb31fc44365104c4466b183f568064f08b01a3ac5512d18424f921e47929faf',
    'pool-7c59e779abb895eb8dd5321d669242ef2541574939e5caef3add706af34bf23a',
    'pool-c40a4031488add38c8c2a697c3fb58a38a5b500e250879d47e71a81ae2666fcd',
    'pool-bf9fdc45a741e95a2e7ea92f16be07e4e34cfce6741618f24fb0eb94b655e4e7',
    'pool-1c6403832113bc61827c608237331763af46012934ba87ed8bf026145b3023ae',
    'pool-de884e1fcb3619063c12e5c02f5fbf6c4b40f25e0b01c2e5e6087201e75b8d48',
    'pool-1d2feb22f0be377a861d8f02565870836e5e35e6b793bf6859b0d803dfa604ff',
    'pool-9c205c711f0bf17c9e99b86a18d66ad99345c9328510c90e4c67c9fb54813a78',
    'pool-94b6f066aa7443b11f6051aeb04cf06291b923e0697a42ffed0e308486fff780',
    'pool-09f8a54cfb21ad9c00c963266808e6684a35a704338900bc7d5947bc5ca2d90b',
    'pool-bc519164988a533d636891e471310af0d9d5344a64680e9ed73e96515ecfabd8',
    'pool-8ccec903b2d5fdf3cd995cb1572bacf7c60b13c021548607d3cf697fadbc8292',
    'pool-f548bfe5ebcd5663bf6aedbe96f7d7f1cbcd3ec989e1123724b8b60d4895d89b',
    'pool-84666cadc99b5340b4ed524042e318912d81123754db8708c303289a1f1bf9ed',
    'pool-9fd9a48714a7a5523e48a223971cdaa7c0a3c1d0ba5e781430ba8984c35922b9',
    'pool-89681e5a327e30a17c52033988d0fcb87da2bf32ebbdded3f198a1c27f6a2908',
    'pool-4ec836e30d63fcf5cd93c57f4159689caaf2b0b9710287c85915ba8667a5eb68',
    'pool-7afd3ad6e2c80f197cb65c564066a566fcc800fe58c10742d4faf838dd097d57',
    'pool-e27ab9acd195f768a1477de36baa418d63adefc4259c203329c2299ac5515713',
    'pool-fe9525dbb3f5c20558a7c2f0e189f91b2a615860ac5282f2bb931c3e1429462e',
    'pool-1a12a9db12c1146d2291edbad23e8d5d5b4d1f71e6ea13bdc521df03558a02b9',
    'pool-f3042704e80d8eac78239637768e4528b27e7b519247e89857e7b1480892553d',
    'pool-46c4b928a9ff35e86b0cd5a91cb2ce3c908b6326ab1377bbdbd0db68de57705e',
    'pool-4d81956c2078da7248ae05cf78a362b88e1bb4fc27d5cd41e7e92cf3c70bc819',
    'pool-b4a49c56ba04d2a558702d0a52cf4299572365afb64fcc111ac770b0b79a61d6',
    'pool-5379a0dff4ec143c1433c31d2f877e9af128acbe07f2ebfd9711acd2383c2dfc',
    'pool-5f6a6748f12e20cb83763989c557b600c921a5ffafc5b848d57996da751f7a9d',
    'pool-c836198a39338b3a4ee8b7c17e67b116f34fbcd7fae01dc2d1c2197d9c899ecb',
    'pool-f2bad906ceb2e3682158b2fd0941d51e62bc2e972d98ece6109258605c55a5b8',
    'pool-956d6cb9bf875d2191011e4cafe2219ab307f03a8708d1b518e74e57cc9d2b7c',
    'pool-2d488757cf663ad62382e0b9f202350ed9a99bd3293c5ee61008269095848ef8',
    'pool-346640ba8e1eb2599f6029eb7cb6e85560ba836de89291c39348f0d56ce7f85c',
    'pool-fa75c7d709cd87565aec727e3d3efe0795442cc33bd3ca992069ffcb36661ba0',
    'pool-a4f1135b524b0bc3375a46393c2ab72c14605375fbeb1c27a618f7320e538b65',
    'pool-adf6621c732181d9e624262099f03118e5613064ee50426b13c269c8197146cf',
    'pool-2e517ec5fd63f80872c97faad1d1793dec44c587bceb42f19c1b979ac450651c',
    'pool-d1fe3e49725e9fd048603da6d12571d8d375754aa8add7957076d253e8aa7cc0',
    'pool-00a289d06cfaf70e35453d42997fb1fb63c9f12555eab69ce47b577886934f28',
    'pool-707d46ecb2c7b4e7c1215db82404c695cff20650cb1524bb9686df6f8fd3fa89',
    'pool-be7d65dd06a7beab1b09c78938a159300adcbb972eba60e58ea762b79f966e05',
    'pool-2ebb9113dbfa6c3187c0d1172e54791a4f3d91f74f7f33e4e663f6ee5fba2da8',
    'pool-64db724c66c4a741dd672f570770bef98755e99fc235d5ea101f514cb1361282',
    'pool-6d1e9cdf23171db1684932985f4de4bd710c3fcdca2e930364e7cb2bd063f9de',
    'pool-7e48709141f670958eb448d7a4e9940110ad057d9b56c4b08f3accb2b2e2bb74',
    'pool-b44554bd31ff35511f16de1609e635f69ef48f5777fed7dce9e95b4420ca25a9'];
  predecessor_counts constant integer[] := ARRAY[12,12,12,262,262,12,12,12,12,12,12,12,12,12,12,12,12,12,12,262,262,10,10,10,10,10,10,10,10,10,10,10,10,10,10,10,10,10,10,10,10,10,10,10,10,10,10,10,10,10,10,10,10,10,10,10,10,10,10,10,10,10,10,10,10,10,10,10,10];
  last_pin constant text := quote_literal(predecessor_batches[69]);
  -- Mini dispatch prepends the 48 blocks from 1090 to the 1058 and corrected 1072 IDs.
  mini_gate constant text := format('(p_model=%L AND p_route=%L AND j.batch_id NOT IN (',model_id,route_id);
  prior_mini text;
  prior_sales_mini constant text := $mini$'pool-8c892773aa4cc966bffb29eb177ca6d0bde3efc1b6c57fb03304113f2c0bf30d','pool-a137debded0a8c964095742566f99a1fc1252a2a07a50f44281592f3cea43c92','pool-166df93f6af34d19273d0f9a60979a3a430783adbeca6c1921fd36743654576d','pool-bba657f75cc10c18d711138001358547d1e775055a32a9fc89ab51df97ec62fc','pool-06af2a1072ca2c9b9b7325a24f5aefef058feb953cb7e1d2b5d7cb8031423fd8','pool-c9deac3748c8e32e28094158bf313b9ccea0074f1e9e4061cf4d27b6af5ff0e4','pool-38f70eb8baa3619d0ae852b89bab67ae8cd7c0a03a80732b4dcb14222e9da2eb','pool-f940095640f27c9a074545e7b05236da96d0a0decd338256cef79b3e2c78dd64','pool-0f48512b893964007b9302deae1aa2a707be6cca7798988541826189533789e6','pool-36e940011cb14e64dee84ed3b890f5a57ac474853dd3ad8090668ea92065c100','pool-9b50aa04d71486aec0a1b5e1b98baa409054d1a7ffb186becb66b947c2d5b25b','pool-3d2854b805874fa229db1561ef1359c61d771d9a2e1e69125cbdb318672c8207','pool-d6fcb5d42578b9c19285a4453ddbff008859e519111acd47ff77119372c92f2d','pool-9388414135e26f597842e8c55b35033eaaeb47cb38b4dfa31cec0174e86d5e2d','pool-13dbd0018c18c18eb4e8c0077aba2e82012ae3d4f678817083f88e0cd261a165'$mini$;
  r record; fn regprocedure; expected integer; registered integer; predecessor_index integer;
  names text[] := '{}'; suffix text; scenarios jsonb; models_list jsonb;
  -- 1058 prepended individual Sales 1000 cases to both guards. Pin its first case.
  first_sales constant text := format(' WHEN b.batch_id=%L THEN ',
    'pool-3b60263b236ee1768a047bff2c33f9fe23f40fd537cab004ddc1d97c54fc1d12');
  size_anchor text; depth_anchor text;
  predecessor_sizes text := ''; predecessor_depths text := '';
  sizes text := ''; depths text := ''; predicates text := '';
  body text; attrs jsonb; patched text; new_size text; new_depth text;
BEGIN
  SELECT string_agg(quote_literal(v),',' ORDER BY i)||','||prior_sales_mini INTO prior_mini
    FROM unnest(predecessor_batches[22:69]) WITH ORDINALITY AS prior(v,i);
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
    RAISE EXCEPTION 'Skill additions 1093 binding payload differs from the reviewed inventory';
  END IF;

  IF NOT EXISTS (SELECT FROM public.collection_selected_slots)
  THEN RAISE EXCEPTION 'Skill additions 1093 requires restricted selection'; END IF;

  FOR r IN
    SELECT v.*,line.i
    FROM regexp_split_to_table(inventory,E'\n') WITH ORDINALITY AS line(doc,i)
    CROSS JOIN LATERAL jsonb_to_record(line.doc::jsonb) AS v(
      batch text,prefix text,pair text,more text)
    ORDER BY line.i
  LOOP
    IF r.i>12 OR r.prefix IS DISTINCT FROM expected_prefixes[r.i]
       OR r.batch IS NULL OR r.batch !~ '^pool-[0-9a-f]{64}$'
       OR r.pair IS NULL OR r.pair !~ '^[0-9a-f]{64}$'
       OR r.more IS NULL OR r.more !~ '^[0-9a-f]{64}$'
    THEN RAISE EXCEPTION 'Skill additions 1093 invalid block %',r.i; END IF;

    slot_cap := expected_caps[r.i];
    caps := jsonb_build_object(model_id,slot_cap);
    names := array_append(names,r.batch);
    SELECT jsonb_agg(r.prefix||'-s'||i::text ORDER BY i),jsonb_agg(model_id ORDER BY i)
      INTO scenarios,models_list FROM generate_series(1,10) AS slots(i);
    INSERT INTO public.collection_evaluation_rosters
      (batch_id,namespace,purpose,route_map,slot_caps,canary_slots,max_unique_requests)
    VALUES (r.batch,'evaluation','evaluation_chat_v1',routes,caps,ARRAY[0,1],64)
    ON CONFLICT (batch_id) DO NOTHING;
    INSERT INTO public.collection_batches
      (batch_id,mode,harness_commit,scenario_ids,models,prices,budgets,experiment_terms_hash)
    VALUES (r.batch,'live',source_commit,scenarios,models_list,zero_prices,caps,terms)
    ON CONFLICT (batch_id) DO NOTHING;
    IF NOT EXISTS (
      SELECT FROM public.collection_evaluation_rosters e JOIN public.collection_batches b USING(batch_id)
      WHERE b.batch_id=r.batch
        AND (e.namespace,e.purpose,e.route_map,e.slot_caps,e.canary_slots,e.max_unique_requests)
          = ('evaluation','evaluation_chat_v1',routes,caps,ARRAY[0,1],64)
        AND (b.mode,b.harness_commit,b.scenario_ids,b.models,b.prices,b.budgets,b.experiment_terms_hash)
          = ('live',source_commit,scenarios,models_list,zero_prices,caps,terms)
    ) THEN RAISE EXCEPTION 'Skill additions 1093 native roster differs for %',r.prefix; END IF;

    INSERT INTO pg_temp.eval_1093_windows
      SELECT w.id,r.batch,format('Skill additions #115 %s %s window %s',r.prefix,substr(r.batch,6,12),w.part),
             w.n,slot_cap*w.n,r.prefix IN ('AW00','AR00')
      FROM (VALUES (r.pair,1,2),(r.more,2,8)) AS w(id,part,n);
    sizes := sizes || format(' WHEN b.batch_id=%L THEN total<>10',r.batch);
    depths := depths || format(' WHEN b.batch_id=%L THEN 1',r.batch);
    predicates := predicates || format($check$
      OR (batch_id=%L AND slot BETWEEN 0 AND 9 AND model=%L AND mode='live' AND attempt=1
          AND scenario_id=%L||(slot+1)::text AND budget_microusd=%s
          AND deepline_key_id IS NULL AND reward_rate_bps IS NOT DISTINCT FROM 13000)$check$,
          r.batch,model_id,r.prefix||'-s',slot_cap);
  END LOOP;

  IF cardinality(names)<>12 OR (SELECT count(DISTINCT v) FROM unnest(names) v)<>12
     OR (SELECT count(*) FROM pg_temp.eval_1093_windows)<>24
     OR (SELECT sum(slot_count) FROM pg_temp.eval_1093_windows)<>120
     OR (SELECT sum(max_spend_microusd) FROM pg_temp.eval_1093_windows)<>623120
     OR EXISTS (SELECT FROM public.collection_selected_slots WHERE batch_id=ANY(names))
     OR EXISTS (SELECT FROM public.collection_jobs WHERE batch_id=ANY(names))
     OR EXISTS (SELECT FROM public.collection_standing_route_slots
                 WHERE source_batch=ANY(names) OR successor_batch=ANY(names))
     OR EXISTS (SELECT FROM arena_ops.priority_audit JOIN pg_temp.eval_1093_windows USING(scope_sha256))
  THEN RAISE EXCEPTION 'Skill additions 1093 inventory or prior activity differs'; END IF;

  INSERT INTO arena_ops.approved_scopes(scope_sha256,purpose,slot_count,max_spend_microusd,enabled)
    SELECT scope_sha256,purpose,slot_count,max_spend_microusd,false FROM pg_temp.eval_1093_windows
    ON CONFLICT (scope_sha256) DO NOTHING;
  IF EXISTS (
    SELECT FROM pg_temp.eval_1093_windows w LEFT JOIN arena_ops.approved_scopes a USING(scope_sha256)
     WHERE (a.purpose,a.slot_count,a.max_spend_microusd)
           IS DISTINCT FROM (w.purpose,w.slot_count,w.max_spend_microusd)
        OR (a.enabled AND NOT w.opening)
  ) OR (SELECT count(*) FROM arena_ops.approved_scopes WHERE purpose LIKE 'Skill additions #115 %')<>24
    OR (SELECT count(*) FROM arena_ops.approved_scopes a JOIN pg_temp.eval_1093_windows w USING(scope_sha256)
         WHERE a.enabled) NOT IN (0,4)
  THEN RAISE EXCEPTION 'Skill additions 1093 scope conflict'; END IF;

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
          THEN RAISE EXCEPTION 'unexpected Skill additions 1093 evaluation-size predecessor'; END IF;
          patched := replace(body,size_anchor,new_size);
        END IF;
        IF EXISTS (SELECT FROM unnest(names) v WHERE cardinality(string_to_array(patched,v))<>2)
        THEN RAISE EXCEPTION 'partial Skill additions 1093 evaluation-size guard'; END IF;
      ELSE
        new_size := 'OR (CASE'||predecessor_sizes||sizes||first_sales||'total<>40';
        new_depth := 'IF turn_number >= (CASE'||predecessor_depths||depths||first_sales||'1 ';
        IF strpos(body,new_size)>0 AND strpos(body,new_depth)>0 THEN patched:=body;
        ELSE
          IF EXISTS (SELECT FROM unnest(names) v WHERE strpos(body,v)>0)
             OR cardinality(string_to_array(body,size_anchor))<>2
             OR cardinality(string_to_array(body,depth_anchor))<>2
          THEN RAISE EXCEPTION 'unexpected Skill additions 1093 evaluation-request predecessor'; END IF;
          patched := replace(body,size_anchor,new_size);
          patched := replace(patched,depth_anchor,new_depth);
        END IF;
        IF EXISTS (SELECT FROM unnest(names) v WHERE cardinality(string_to_array(patched,v))<>3)
        THEN RAISE EXCEPTION 'partial Skill additions 1093 evaluation-request guard'; END IF;
      END IF;
    ELSE
      IF strpos(body,last_pin||','||suffix)>0 THEN patched:=body;
      ELSE
        IF cardinality(string_to_array(body,last_pin))<>expected+1
           OR EXISTS (SELECT FROM unnest(names) v WHERE strpos(body,v)>0)
        THEN RAISE EXCEPTION 'unexpected Skill additions 1093 admission predecessor %',fn; END IF;
        patched:=replace(body,last_pin,last_pin||','||suffix);
      END IF;
      IF EXISTS (SELECT FROM unnest(names) v
                  WHERE cardinality(string_to_array(patched,v))<>expected+1)
      THEN RAISE EXCEPTION 'partial Skill additions 1093 admission roster in %',fn; END IF;
    END IF;
    IF patched<>body THEN EXECUTE patched; END IF;
    IF (SELECT to_jsonb(p)-'prosrc' FROM pg_proc p WHERE p.oid=fn) IS DISTINCT FROM attrs
    THEN RAISE EXCEPTION 'Skill additions 1093 evaluation function privileges changed in %',fn; END IF;
  END LOOP;

  SELECT pg_get_functiondef(p.oid) INTO STRICT body FROM pg_proc p
   WHERE p.oid='public.collection_consume_evaluation_request_v2(uuid,text,text,text,text,text,text,text,bigint,uuid,text,text,text)'::regprocedure;
  IF EXISTS (SELECT FROM unnest(names) v WHERE strpos(body,v)>0)
  THEN RAISE EXCEPTION 'Skill additions 1093 roster leaked into the v2 job-row path'; END IF;

  -- Mini Flex dispatch has a separate, route-specific admission list.
  fn:='public.collection_dispatch_vault_reservation_v1(uuid,text,text,text,text,text,text,text,bigint,uuid)'::regprocedure;
  SELECT pg_get_functiondef(p.oid),to_jsonb(p)-'prosrc' INTO STRICT body,attrs
    FROM pg_proc p WHERE p.oid=fn AND p.proowner='lab_arena_owner'::regrole;
  IF cardinality(string_to_array(body,mini_gate))<>2
  THEN RAISE EXCEPTION 'Skill additions 1093 unexpected Mini Flex gate'; END IF;
  IF strpos(body,mini_gate||suffix||','||prior_mini||',')>0 THEN patched:=body;
  ELSE
    IF strpos(body,mini_gate||prior_mini||',')=0
       OR EXISTS (SELECT FROM unnest(names) v WHERE strpos(body,v)>0)
    THEN RAISE EXCEPTION 'Skill additions 1093 unexpected Mini Flex predecessor'; END IF;
    patched:=replace(body,mini_gate,mini_gate||suffix||',');
  END IF;
  IF EXISTS (SELECT FROM unnest(names) v WHERE cardinality(string_to_array(patched,v))<>2)
  THEN RAISE EXCEPTION 'Skill additions 1093 partial Mini Flex dispatch'; END IF;
  IF patched<>body THEN EXECUTE patched; END IF;
  IF (SELECT to_jsonb(p)-'prosrc' FROM pg_proc p WHERE p.oid=fn) IS DISTINCT FROM attrs
  THEN RAISE EXCEPTION 'Skill additions 1093 Mini dispatch privileges changed'; END IF;

  SELECT pg_get_expr(conbin,conrelid) INTO STRICT body FROM pg_constraint
   WHERE conrelid='public.collection_jobs'::regclass
     AND conname='collection_synthetic_key_scope' AND contype='c';
  SELECT count(*) INTO registered FROM unnest(names) v WHERE strpos(body,v)>0;
  IF registered NOT IN (0,cardinality(names))
  THEN RAISE EXCEPTION 'partial Skill additions 1093 synthetic-key registration'; END IF;
  IF registered=0 THEN
    ALTER TABLE public.collection_jobs DROP CONSTRAINT collection_synthetic_key_scope;
    EXECUTE format('ALTER TABLE public.collection_jobs ADD CONSTRAINT collection_synthetic_key_scope CHECK ((%s)%s) NOT VALID',
                   body,predicates);
  END IF;
  SELECT pg_get_expr(conbin,conrelid) INTO STRICT body FROM pg_constraint
   WHERE conrelid='public.collection_jobs'::regclass
     AND conname='collection_synthetic_key_scope' AND contype='c';
  IF EXISTS (SELECT FROM unnest(names) v WHERE cardinality(string_to_array(body,v))<>2)
  THEN RAISE EXCEPTION 'Skill additions 1093 synthetic-key registration is partial or duplicated'; END IF;
END $register$;

DO $restore_acl$
DECLARE state record;
BEGIN
 SELECT * INTO STRICT state FROM eval_1093_acl;
 IF NOT state.had_create THEN REVOKE CREATE ON SCHEMA public FROM lab_arena_owner; END IF;
 IF (SELECT nspacl FROM pg_namespace WHERE nspname='public') IS DISTINCT FROM state.nspacl THEN
   RAISE EXCEPTION 'public schema privileges changed';
 END IF;
END $restore_acl$;
NOTIFY pgrst,'reload schema';
COMMIT;
-- Release the access-exclusive lock before scanning earlier jobs. A failed scan
-- leaves the new scopes disabled. Recheck both claim locks before opening.
BEGIN;
SET LOCAL lock_timeout='5s';
ALTER TABLE public.collection_jobs VALIDATE CONSTRAINT collection_synthetic_key_scope;
COMMIT;

BEGIN;
SET LOCAL search_path=pg_catalog;
SET LOCAL lock_timeout='5s';
SET LOCAL statement_timeout='60s';
SELECT pg_advisory_xact_lock(hashtextextended('lab-arena-claim-control',0));
SELECT pg_advisory_xact_lock(hashtextextended('collection_claim:finney:71',0));

DO $release$
DECLARE
  batches text[];
BEGIN
  SELECT array_agg(DISTINCT batch_id) INTO batches FROM pg_temp.eval_1093_windows;
  PERFORM 1 FROM arena_ops.approved_scopes a JOIN pg_temp.eval_1093_windows w USING(scope_sha256)
    ORDER BY a.scope_sha256 FOR UPDATE OF a;
  IF NOT EXISTS (SELECT FROM pg_constraint WHERE conrelid='public.collection_jobs'::regclass
                  AND conname='collection_synthetic_key_scope' AND contype='c' AND convalidated)
     OR NOT EXISTS (SELECT FROM public.collection_selected_slots)
     OR EXISTS (SELECT FROM public.collection_selected_slots WHERE batch_id=ANY(batches))
     OR EXISTS (SELECT FROM public.collection_jobs WHERE batch_id=ANY(batches))
     OR EXISTS (SELECT FROM public.collection_standing_route_slots
                 WHERE source_batch=ANY(batches) OR successor_batch=ANY(batches))
     OR EXISTS (SELECT FROM arena_ops.priority_audit JOIN pg_temp.eval_1093_windows USING(scope_sha256))
     OR (SELECT count(*) FROM public.collection_evaluation_rosters JOIN public.collection_batches USING(batch_id)
          WHERE batch_id=ANY(batches))<>12
     OR (SELECT count(*) FROM arena_ops.approved_scopes WHERE purpose LIKE 'Skill additions #115 %')<>24
     OR (SELECT count(*) FROM arena_ops.approved_scopes a JOIN pg_temp.eval_1093_windows w USING(scope_sha256)
          WHERE a.enabled) NOT IN (0,4)
     OR EXISTS (
       SELECT FROM pg_temp.eval_1093_windows w LEFT JOIN arena_ops.approved_scopes a USING(scope_sha256)
        WHERE (a.purpose,a.slot_count,a.max_spend_microusd)
              IS DISTINCT FROM (w.purpose,w.slot_count,w.max_spend_microusd)
           OR (a.enabled AND NOT w.opening)
     )
  THEN RAISE EXCEPTION 'Skill additions 1093 opening drift or prior activity'; END IF;

  UPDATE arena_ops.approved_scopes a SET enabled=true FROM pg_temp.eval_1093_windows w
   WHERE a.scope_sha256=w.scope_sha256 AND w.opening AND NOT a.enabled;
  IF (SELECT count(*) FROM arena_ops.approved_scopes a JOIN pg_temp.eval_1093_windows w USING(scope_sha256)
       WHERE a.enabled AND w.opening)<>4
     OR (SELECT count(*) FROM arena_ops.approved_scopes a JOIN pg_temp.eval_1093_windows w USING(scope_sha256)
          WHERE NOT a.enabled AND NOT w.opening)<>20
     OR (SELECT sum(slot_count) FROM pg_temp.eval_1093_windows WHERE opening)<>20
     OR (SELECT sum(max_spend_microusd) FROM pg_temp.eval_1093_windows WHERE opening)<>103820
     OR (SELECT sum(slot_count*((max_spend_microusd/slot_count*13000+9999)/10000))
           FROM pg_temp.eval_1093_windows WHERE opening)<>134980
  THEN RAISE EXCEPTION 'Skill additions 1093 must enable exactly the two opening blocks'; END IF;
END $release$;
DROP TABLE pg_temp.eval_1093_windows;
COMMIT;
