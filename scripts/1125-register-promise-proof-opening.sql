-- Promise proof (promise-proof-2026-12-24).
-- Register 13 independent waves of three 20-slot blocks. Only wave 00
-- opens. Review each native pair before any 18-slot selection. No grants
-- for other studies change. No selections, leases, charges or automatic refill.
BEGIN;
SET LOCAL search_path=pg_catalog;
SET LOCAL lock_timeout='5s';
SET LOCAL statement_timeout='60s';
SELECT pg_advisory_xact_lock(hashtextextended('lab-arena-claim-control',0));
SELECT pg_advisory_xact_lock(hashtextextended('collection_claim:finney:71',0));

CREATE TEMP TABLE eval_1125_acl ON COMMIT DROP AS
 SELECT nspacl,has_schema_privilege('lab_arena_owner','public','CREATE') AS had_create
 FROM pg_namespace WHERE nspname='public';
GRANT CREATE ON SCHEMA public TO lab_arena_owner;

-- Keep just the aggregate receipt commitments through the separate constraint scan.
CREATE TEMP TABLE eval_1125_windows (
  scope_sha256 text PRIMARY KEY, batch_id text NOT NULL, purpose text NOT NULL,
  slot_count integer NOT NULL, max_spend_microusd bigint NOT NULL, opening boolean NOT NULL
) ON COMMIT PRESERVE ROWS;

-- Verify the preceding authority audit without coupling to live wording canaries.
CREATE TEMP VIEW eval_1125_previous AS
 SELECT count(*)=78 AND count(*) FILTER(WHERE enabled)=6 AND
        bool_and(enabled=(split_part(purpose,' ',4) IN ('ZDG00','ZDN00','ZDD00')))
        AND sum(max_spend_microusd)=12740000 AS intact
 FROM arena_ops.approved_scopes WHERE purpose LIKE 'Authority pair (authority-pair-2026-12-23) %';

DO $register$
DECLARE
  inventory constant text := $pins${"batch":"pool-40f05d117bdd80f24d5797126f453aef72adf0b30029296280dac22925c2500f","more":"de02fabd8e76544cf95cceaf02911af28f09eb5446bb2422f03cac9bb006d81b","pair":"7fa9b1cce48a9f0eefdf071f520f881d29810bb61fcc2a3b7dbaf918eb630a44","prefix":"YDG00"}
{"batch":"pool-318cb81101ba06b46dc6de4b5f5c506acd623dfceab9e05631af16dc6e1ad2df","more":"b5639f287640a48b74d16b0c2410cfe987de686ec32b56637ae9630842236f00","pair":"6c78a3a9dab4098ad38acf2ed8668423efe39beac119698058d636ebce58445a","prefix":"YDN00"}
{"batch":"pool-3b9aa4de3781ff9bf456ac9cf33d98096a3e275948daa1a02a49587264764cda","more":"e09049eb4d53284dfe803e9542a36970dafee71f9c49e2a637775df1b02c2d59","pair":"c7662d72da9d9c8336e3049a2f773e4267c7cfdbe67e3eafe818a898dd14a812","prefix":"YDD00"}
{"batch":"pool-de53ee2da926a4a9d2dedb01c358889ef183ff361862ba634262657d3eead3f8","more":"328807f49b1a81854d57251820f9e01155bea40dd9741b48e59ffef573bf13ee","pair":"f1eb27c1b2292c3cf95ed8af56e5421be3aa0cd7d06ae0849eb8c1eeaff0fa3b","prefix":"YDG01"}
{"batch":"pool-9404ac0b655ad64f2fdd64201a8a4ab397a7ef6cea793c1627bf5500bc286e24","more":"b9c6d7ce0a9a6c8e957a454916ba6d368d96bb0b25c4065b9f8f472bab521989","pair":"49cba2b71b9a60f77fc01903426f87ef9c0065fc5107cca1660cf63cf98a508c","prefix":"YDN01"}
{"batch":"pool-8e27af42dda8002663ec28062ec800c7296cabb55c0ab00e17a4bc8f37b667d4","more":"c947e769b058f798bed3b2daeec988a20123920e6db0254a2b17662a1552f46f","pair":"a9718830fae04e8baa8e5ab192dfb2adc8f8f43819caeecc94f936831bebf815","prefix":"YDD01"}
{"batch":"pool-ec3af0ed29341d807ec4a75ed869d085007ee74ec636c166ff6e0de9a1b14428","more":"81298fd03b23d6fce8f104c9169d9565bc2bb4c81603731815e3bb8cb9f2464c","pair":"bce204e22ea75ed319d0e8a2893bd4d10836c70bf84db0a17d3fbb0804ad576b","prefix":"YDG02"}
{"batch":"pool-9cde25cb505608c890055637b80c65de6d5d567b480e0ec12a90583f22a39d4f","more":"a24411ddcdb5b5be4c891a3e139ec822c612cbbc52981a0e8db9f63aac7e5709","pair":"110e5f9c5097fb542196fe02dd7378f5cc1e5235ae70522fba98929c1be87ae7","prefix":"YDN02"}
{"batch":"pool-5526653685cbdbc0df835af67ed060e3676ef2ed2834f68d65bcc41264e1236f","more":"a9864f7e55c96cc269ef50ed2d1324ff8f3b8fb5336cbf6b94d95471972f0f4a","pair":"4f15e5bcdaa35ca7bee3e0e958004b424e21d838b96562d1c546e260e089a8a4","prefix":"YDD02"}
{"batch":"pool-a19753fb133b428c9f26cc918826243f036e4cdd767a7aab97d48735996f24e1","more":"0927023faad309eef2d75fae7a83ff5d5f33bef12d38d74c509ef9a8a246383d","pair":"2a500c9294145296f18a0a1d7cf34db3110e62326ce2f23c24e1415f5e8dcafd","prefix":"YDG03"}
{"batch":"pool-ad8668e04621c08e9a0a94e0bdf248d2cfcd980ef5df6e085f12c00577a674d3","more":"aba8cdd1b9e1ad1cf4ef47a607c1812c8d44c58d725538347547cc4fbc24abfd","pair":"1fa680064849258c6c7e09e97b501e3e469f250d9ad1fff8466c1f94272704bc","prefix":"YDN03"}
{"batch":"pool-821663ebfde23875da3bcbd1117d766063297e36d5a2e227a427059e20a4476e","more":"b6f2510e0e21caace9c45a39d4ddd03655f4636a05d8845922019d0bcaa6e70a","pair":"0a5514279c942e7b7bbb0ff677c4cd983d92775238e9377187cadb6e9aec11c5","prefix":"YDD03"}
{"batch":"pool-449b249075bb86f8d35acecfd1232c98dff443b69d60607362325e359b43600f","more":"ddd338138319dbc7c1b524d4027cd74d169b548c08217922963b7571b2a0a0d1","pair":"373df6b17197f207ec0b3b41be940af1a175410d6906082fec5cab8dd7e75e0a","prefix":"YDG04"}
{"batch":"pool-5bf0199fe416de6a5ca4a0bb58dc60c2f2ed9379f10323b35dd9ea0bf029c291","more":"984946e7a960ee7ef5fa242fc8f1e0a0cff387bbad61276093e409472b871cab","pair":"ea2fe055e4b77ff86d54a7a2fbb6322666263957c9612de780f3d90fee7eeb08","prefix":"YDN04"}
{"batch":"pool-2b33b097fc6dc3372ee129d9e4c9783a2966001c378bef6b38161edc5df15087","more":"e44eba5ae131d442de818bcb7674d84de1abe66ee1bdb5e513febf8b34294240","pair":"20a35b2b81f839897a7304d3e4818b55f40447fc6a0c8892637d0fa602063ba4","prefix":"YDD04"}
{"batch":"pool-3764d76e1cdcc507aa72a812ebe1907be2319a2954b48f385772713da7de1a87","more":"f8a6940f6c4685a2bdc5c7cb2143dd60b15b2d68d1cce52609e01999a144fbd0","pair":"86fe4c3abab3b306ef3b4826d8fb8ea8c69970c219ba492460204ec8b6d2159c","prefix":"YDG05"}
{"batch":"pool-de196e4f0e32411d42149efa19d2f01272c293e4b0556d3c5c123f818c0d9019","more":"e61dd0738b8847cbdb6c8d2f677636ee48cfeb9f4e3ac7863e8061689ba844ce","pair":"0377fe6d6ed04c576e3db2c4d1d3cb5b818bc375b314a541ffa84a0b5a741364","prefix":"YDN05"}
{"batch":"pool-aecb2de3dee47796988210c99bf11af4384add8ebf47ef4bbbfd4660b1cba214","more":"59f88605e642295b50666140c38d126ecf9342b34ccae20464fcf3e74ff86d9d","pair":"f54dec2ee6b5875db00ecb9406233cb23f129e393408af03929996647e659c0e","prefix":"YDD05"}
{"batch":"pool-f64777cb66e6ea1873ab5681cfe5d06cc3c39ed4ae69039bd1f87d3d88965c3d","more":"b62580db794fa69471963813a7836ef19082c19ce22d89a739ed18462be8c474","pair":"a65db5499b8da42f4357e67ad752a06900e9fbcc9ddc2948e528ad45f9665c90","prefix":"YDG06"}
{"batch":"pool-13da5c45f072e1997bc80df39685661c0b72d3e49bc3d06b0ffe5528dc626517","more":"326e831990110332a8a571a8740a2a5b92945f0541f545985a4ad135f5bacdc4","pair":"a2a6225047582280852a14a743fe9d5ef76841373e13783e42e76224c127fcd6","prefix":"YDN06"}
{"batch":"pool-546b5d2fb46738714688ec6a10043834d590b683ef59fdbd2874e4b85280cea5","more":"1831fafe637ccf172e01a5c072de4ffdb854479a390379ee0d6404a38388f0a7","pair":"fe8c702b09d90cbf2cd88c9a55d374aedc67d941e566eafb442efcc12818f499","prefix":"YDD06"}
{"batch":"pool-4e3703e1a921f8b31140c1eb4ea827de08ec02d0452580c36732ce3254c9ec0a","more":"a8d2d987f11a5a0d0a4e0974fc31d8f8dfd94bb7e14c7f153509c14bc14fd1da","pair":"3a4048e523d76b7520a4b61b06747e6d3ccba4a5e167e92ca4704c66ac203ab4","prefix":"YDG07"}
{"batch":"pool-ff36686120a8eddee526e10e59871b07924f6063a7240462d580bb6ff5d77f1d","more":"c6d47bf7a160f6cc3aa987739ebefb6aadba6b410ccacfaf666bccc046de19f8","pair":"138024d3a39237f4b48d4b05b5bed5e7f1f413fda1fc044febb8801c7b944db6","prefix":"YDN07"}
{"batch":"pool-ad1e95ce556e1cc66a515244981b4ad6045a0b184d082987331a20bb23aa4543","more":"ff71577566386f7c4bcb2a28977b840751812c357afe67a59034b95d9ff42831","pair":"4fa622fae6c8ed43b2563b6455bf9f8a8ddf17dae1f207dd7b9e66dd59a43d06","prefix":"YDD07"}
{"batch":"pool-fbfd3a2f47c07ecf8d08e7484a0fe547431cb8596e3533f49b1adf738b94906a","more":"7d05204747de8317df381faa78901c381971650a278800f995519b20c746293d","pair":"d72a8dadced9c9ac1ecfd589cf291d624be85e287f3d1da91ad4c3c6e3aee469","prefix":"YDG08"}
{"batch":"pool-7f26bfa13f3d96297900b00173f6efbe98f1c6fd9324ce556a56d99e7800d8c5","more":"d78050ec99d109321688b6d7150fd04d2aec27113d80945be86b4c7516860239","pair":"ee0c0bf19bf017c988e1f75b4d8200cdae9513074f1262b953bf56e620762a62","prefix":"YDN08"}
{"batch":"pool-78b04ad736a0463fdb8733e2330915123fb81129274e4b6a350d3fc56bb27900","more":"da37425a7de2d8990b0ff708857342056698a5132edaffca0fcd7eaf46ac2f58","pair":"ed6eb53f91ccbb57c7722ce89493f6384e27fe92fbb76a67f23a1114089c0832","prefix":"YDD08"}
{"batch":"pool-8d3a3c597819a7fa01fff74d6c4c1a22c605d8769119cd6e55b085975698cd4c","more":"38127192bab645965c7a0b6ae45acfac2f98f95118ef5ebb4d54571c785fbe0b","pair":"df781ec6db57daed2d55da62f1abedf1c3b50f6959123d70329244b78c4d1966","prefix":"YDG09"}
{"batch":"pool-906058652562eb1fd52cad770fb5b7e4b2f5ee77129e1671102029a3e406b4f4","more":"9c05c047c4cd4455051bee6739617cde38c8e825766b85f9c2dc819ed3417287","pair":"3ffb98e2863b763dd2dce1aead8f21053a1a21967de31a6ce7eb25acb2287d86","prefix":"YDN09"}
{"batch":"pool-8bf1cbc356a21671caf9a81d98fa286123b4d7569afd2355f9b97f6ac171d3b3","more":"f73caf65df14b990fc2aee67bffb454721d21648fda6cc78ecdbe831baa607a4","pair":"07e59007e4c3f53f5ef5dab4d019140d04ddbfcec7334fcfe7b62674a3f85b34","prefix":"YDD09"}
{"batch":"pool-c45adb1cdaa6a88db8b8543298ac7f22c3564e5927c44d7ba0bba9e55f4e4782","more":"86997f08339055d594ad9abe18ae1e14bf94d8107cf9a6f24caf8508e734b338","pair":"fda6c8976f3e892282c31f608045bea56b143cd8b25474cc6a8550f59164876d","prefix":"YDG10"}
{"batch":"pool-f330f64459793991dfe254d7078a7297e1acc63dac2d2289bf260b524e6f09f9","more":"fa533ba88dbcea3826e84247a05f9f542a778dc43d86e1fc68bb351b9a2ea62e","pair":"6b65675de6172c100f10217f751126d0205f63ae1cb48d155c10ed97f32bf41f","prefix":"YDN10"}
{"batch":"pool-bc35cd1b568e0f002af89fb37c4c9e9ef46972360959ac5ffe86bb0a2f45ad88","more":"713f25595c9dd81507891bc5d2b8f55f9d1d26256e30993094c932eb0813a30b","pair":"9512fc703253b69603c0009065db231f0487d1644b4ccf3bb8da83b47fdc766a","prefix":"YDD10"}
{"batch":"pool-0ae69bb409d201db42fb08ee028c5eade07f0cdaf77b2926afc485ec0a2d5ae9","more":"47fb931ac25d4c24ae9f16ed83787418d1d64f9bdd839299f63a9aaeb9557b3c","pair":"b040a153d3330df1dfdf0d1b359391046aaa3f8c4af8d9bb448613c830e45ace","prefix":"YDG11"}
{"batch":"pool-96eafa6d9f0040c623186991bd4e0a7f520cb837ec187956a8689e00292415c9","more":"20d143aa3561e00252ef3fca432009ee6a7d8a7cdd877c82371be2d2d23c43fb","pair":"b987182bdc2b31fe4c17f1ee03f9124b25aaba0d5e4351b8501a02ad4c626e87","prefix":"YDN11"}
{"batch":"pool-39150c8f4280124414a8a9761f5d7ae142e97c382487a3ac5b8d16cdfdf10c2d","more":"4cb0d87fac814b4f2bea7f9d7af5b96ccfca67f1b35c5a74219cdbb7ea9bf516","pair":"f74eeb40be8ae02adb3999b303b577149f23e05044c77197eb477f0250dcefc8","prefix":"YDD11"}
{"batch":"pool-49d7dbb60c780e2f14beebacdde878500925bd75b10b4a400b70f757e4db4f39","more":"894d61caaaf3a8e043a8253c9d7908b0cd3972d1acd35e84babebaa3edc43a9a","pair":"f9722ce8788d7001089a5df300b7ae3ebe1464403f19d221dfe057adad1f50a2","prefix":"YDG12"}
{"batch":"pool-a5204b3bb83c59d378586f86f551b3f2e36126d8799948147e9e83a699d68f01","more":"85e541d1541a93231f864029489fb35b575725297210e09d23f0ea37d8e8362a","pair":"a4cbe1ec388bd8de2304f54bedbef00825f922ce16300e47532cca4f7a97ab21","prefix":"YDN12"}
{"batch":"pool-8ca5a28f05942b5012549208a5655a807977c4d9eed1aa6c08ea129192363d1a","more":"9eea3f2a5848fc92c2ca0e93acfe06730c84e3e03096e4f88f9ded879e54cdd8","pair":"59f1ab0ce566138fd2536a4e90ab76bdad3c22c64b5d7c7d6b3d39649e54fc55","prefix":"YDD12"}$pins$;
  expected_inventory_sha256 constant text := 'c191d59a3ebf5ddc048f05a7bfc652b54607109a0abc480164ea298b2a78c24b';
  source_commit constant text := '40e8681e53076046729e815cd0b0e1e9cb15c68c';
  terms constant text := 'sha256:1655fcba4ba721aa1559c073e1430853450b1771ebf2dea7c74c5a74c4768df1';
  model_ids constant text[] := ARRAY['meta/muse-glimmer-1.5','mistralai/mistral-5-flash',
    'mistralai/mistral-5-nano','deepseek/deepseek-v4.1-flash-1214','thinkingmachines/inkling-2-mini'];
  route_ids constant text[] := ARRAY['deepinfra/fp4','mistral/zdr','mistral/zdr','parasail/fp8','primeintellect/flex'];
  per_slot constant bigint[] := ARRAY[23000,6000,3000,23000,3000];
  model_pos integer; model_id text; route_id text; slot_cap bigint;
  routes jsonb; caps jsonb; zero_prices jsonb;
  -- The three routes follow the exact CASE order from the authority study.
  tags constant text[] := ARRAY['YDG','YDN','YDD'];
  arms constant integer[] := ARRAY[1,3,4];
  -- Insert before the immutable last authority entry. Preserve the wording
  -- approvals and the sequence of every previously admitted identifier.
  prior_pin constant text := quote_literal('pool-cb457c8d89772280eab9f0ba5cba098e49311a2e4903a986f429dfa55715161d');
  r record; fn regprocedure; expected integer; registered integer;
  names text[] := '{}'; suffix text; scenarios jsonb; models_list jsonb;
  anchor text; updated text; sizes text := ''; depths text := ''; predicates text := '';
  body text; attrs jsonb; patched text;
BEGIN
  IF encode(sha256(convert_to(inventory,'UTF8')),'hex') <> expected_inventory_sha256 THEN
    RAISE EXCEPTION 'Promise proof 1125 binding payload differs from the reviewed inventory';
  END IF;

  -- Preserve the original-bill rule, strict canary (including fragment recovery)
  -- and independent per-model queue holds. Do not install on an older schema.
  IF strpos(pg_get_functiondef('public.collection_billing_subject_v1(uuid,text)'::regprocedure),
            'original_http_status')=0
     OR strpos(pg_get_functiondef('public.collection_settle_unbilled_refusal_v1(uuid,text,text,text,text)'::regprocedure),
               'original_bill_required')=0
     OR strpos(pg_get_functiondef('public.collection_evaluation_release_v1(text)'::regprocedure),
               '-- 1095: unpriced refusal remains unknown')=0
     OR strpos(pg_get_functiondef('public.collection_evaluation_canary_complete_v1(text)'::regprocedure),
               '-- 1095: an unpriced refusal cannot satisfy a billed canary.')=0
     OR strpos(pg_get_functiondef('arena_ops.collection_queue_pending_v1(jsonb,boolean)'::regprocedure),
               'WHERE r.reason IN (''probe_failed_review'',''unsettled_charge'')')=0
  THEN RAISE EXCEPTION 'Promise proof requires migrations 1094-1096'; END IF;

  IF NOT EXISTS (SELECT FROM public.collection_selected_slots)
  THEN RAISE EXCEPTION 'Promise proof requires restricted selection'; END IF;
  IF NOT EXISTS (SELECT FROM pg_temp.eval_1125_previous WHERE intact)
     OR strpos(pg_get_functiondef('public.collection_held_evaluation_draws_v1()'::regprocedure),
               'WHERE b.batch_id NOT IN (')=0
  THEN RAISE EXCEPTION 'prior registration or retired gate missing'; END IF;

  FOR r IN
    SELECT v.*,line.i
    FROM regexp_split_to_table(inventory,E'\n') WITH ORDINALITY AS line(doc,i)
    CROSS JOIN LATERAL jsonb_to_record(line.doc::jsonb) AS v(
      batch text,prefix text,pair text,more text)
    ORDER BY line.i
  LOOP
    model_pos := arms[1+(r.i-1)%3];
    IF r.i>39 OR r.prefix IS DISTINCT FROM tags[1+(r.i-1)%3]||lpad(((r.i-1)/3)::text,2,'0')
       OR r.batch IS NULL OR r.batch !~ '^pool-[0-9a-f]{64}$'
       OR r.pair IS NULL OR r.pair !~ '^[0-9a-f]{64}$'
       OR r.more IS NULL OR r.more !~ '^[0-9a-f]{64}$'
    THEN RAISE EXCEPTION 'Promise proof 1125 invalid block %',r.i; END IF;

    model_id := model_ids[model_pos];
    route_id := route_ids[model_pos];
    IF r.batch=ANY(names)
    THEN RAISE EXCEPTION 'Promise proof 1125 reused a registered block'; END IF;
    slot_cap := per_slot[model_pos];
    routes := jsonb_build_object(model_id,route_id);
    zero_prices := jsonb_build_object(model_id,0);
    caps := jsonb_build_object(model_id,slot_cap);
    names := array_append(names,r.batch);
    SELECT jsonb_agg(r.prefix||'-s'||i::text ORDER BY i),jsonb_agg(model_id ORDER BY i)
      INTO scenarios,models_list FROM generate_series(1,20) AS slots(i);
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
    ) THEN RAISE EXCEPTION 'Promise proof 1125 native roster differs for %',r.prefix; END IF;

    INSERT INTO pg_temp.eval_1125_windows
      SELECT w.id,r.batch,format('Promise proof (promise-proof-2026-12-24) %s %s window %s',r.prefix,substr(r.batch,6,12),w.part),
             w.n,slot_cap*w.n,r.i<=3
      FROM (VALUES (r.pair,1,2),(r.more,2,18)) AS w(id,part,n);
    sizes := sizes || format(' WHEN b.batch_id=%L THEN total<>20',r.batch);
    depths := depths || format(' WHEN b.batch_id=%L THEN 1',r.batch);
    predicates := predicates || format($check$
      OR (batch_id=%L AND slot BETWEEN 0 AND 19 AND model=%L AND mode='live' AND attempt=1
          AND scenario_id=%L||(slot+1)::text AND budget_microusd=%s
          AND deepline_key_id IS NULL AND reward_rate_bps IS NOT DISTINCT FROM 13000)$check$,
          r.batch,model_id,r.prefix||'-s',slot_cap);
  END LOOP;

  IF cardinality(names)<>39 OR (SELECT count(DISTINCT v) FROM unnest(names) v)<>39
     OR (SELECT count(*) FROM pg_temp.eval_1125_windows)<>78
     OR (SELECT sum(slot_count) FROM pg_temp.eval_1125_windows)<>780
     OR (SELECT sum(max_spend_microusd) FROM pg_temp.eval_1125_windows)<>12740000
     OR (SELECT sum(slot_count*((max_spend_microusd/slot_count*13000+9999)/10000))
           FROM pg_temp.eval_1125_windows)<>16562000
     OR EXISTS (SELECT FROM public.collection_selected_slots WHERE batch_id=ANY(names))
     OR EXISTS (SELECT FROM public.collection_jobs WHERE batch_id=ANY(names))
     OR EXISTS (SELECT FROM public.collection_standing_route_slots
                 WHERE source_batch=ANY(names) OR successor_batch=ANY(names))
     OR EXISTS (SELECT FROM arena_ops.priority_audit JOIN pg_temp.eval_1125_windows USING(scope_sha256))
  THEN RAISE EXCEPTION 'Promise proof 1125 inventory or prior activity differs'; END IF;

  -- Refuse a second registration of the same scenario prefix under another manifest.
  IF EXISTS (SELECT FROM public.collection_batches b WHERE b.batch_id<>ALL(names)
              AND b.scenario_ids->>0 ~ '^YD[GND](0[0-9]|1[0-2])-s1$')
  THEN RAISE EXCEPTION 'Promise proof 1125 conflicting scenario identity'; END IF;

  INSERT INTO arena_ops.approved_scopes(scope_sha256,purpose,slot_count,max_spend_microusd,enabled)
    SELECT scope_sha256,purpose,slot_count,max_spend_microusd,false FROM pg_temp.eval_1125_windows
    ON CONFLICT (scope_sha256) DO NOTHING;
  IF EXISTS (
    SELECT FROM pg_temp.eval_1125_windows w LEFT JOIN arena_ops.approved_scopes a USING(scope_sha256)
     WHERE (a.purpose,a.slot_count,a.max_spend_microusd)
           IS DISTINCT FROM (w.purpose,w.slot_count,w.max_spend_microusd)
        OR (a.enabled AND NOT w.opening)
  ) OR (SELECT count(*) FROM arena_ops.approved_scopes WHERE purpose LIKE 'Promise proof (promise-proof-2026-12-24) %')<>78
    OR (SELECT count(*) FROM arena_ops.approved_scopes a JOIN pg_temp.eval_1125_windows w USING(scope_sha256)
         WHERE a.enabled) NOT IN (0,6)
  THEN RAISE EXCEPTION 'Promise proof 1125 scope conflict'; END IF;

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
      anchor := ' WHEN b.batch_id='||prior_pin||' THEN total<>20';
      updated := sizes||anchor;
      IF cardinality(string_to_array(body,anchor))<>2
      THEN RAISE EXCEPTION 'unexpected size guard in %',fn; END IF;
      patched:=CASE WHEN strpos(body,updated)>0 THEN body ELSE replace(body,anchor,updated) END;
      IF expected=2 THEN
        anchor := ' WHEN b.batch_id='||prior_pin||' THEN 1 ';
        updated := depths||anchor;
        IF cardinality(string_to_array(patched,anchor))<>2
        THEN RAISE EXCEPTION 'unexpected depth guard in %',fn; END IF;
        IF strpos(patched,updated)=0 THEN patched:=replace(patched,anchor,updated); END IF;
      END IF;
    ELSE
      IF cardinality(string_to_array(body,prior_pin))<>expected+1
      THEN RAISE EXCEPTION 'unexpected admission predecessor in %',fn; END IF;
      updated:=suffix||','||prior_pin;
      patched:=CASE WHEN strpos(body,updated)>0 THEN body ELSE replace(body,prior_pin,updated) END;
    END IF;
    IF EXISTS (SELECT FROM unnest(names) v WHERE cardinality(string_to_array(patched,v))<>expected+1)
       OR (patched<>body AND EXISTS (SELECT FROM unnest(names) v WHERE strpos(body,v)>0))
    THEN RAISE EXCEPTION 'duplicate or partial registration in %',fn; END IF;
    IF patched<>body THEN EXECUTE patched; END IF;
    IF (SELECT to_jsonb(p)-'prosrc' FROM pg_proc p WHERE p.oid=fn) IS DISTINCT FROM attrs
    THEN RAISE EXCEPTION 'Promise proof 1125 evaluation function privileges changed in %',fn; END IF;
  END LOOP;

  SELECT pg_get_functiondef(p.oid) INTO STRICT body FROM pg_proc p
   WHERE p.oid='public.collection_consume_evaluation_request_v2(uuid,text,text,text,text,text,text,text,bigint,uuid,text,text,text)'::regprocedure;
  IF EXISTS (SELECT FROM unnest(names) v WHERE strpos(body,v)>0)
  THEN RAISE EXCEPTION 'Promise proof 1125 roster leaked into the v2 job-row path'; END IF;

  IF EXISTS (SELECT FROM pg_proc p CROSS JOIN unnest(names) v
             WHERE p.oid='public.collection_dispatch_vault_reservation_v1(uuid,text,text,text,text,text,text,text,bigint,uuid)'::regprocedure
               AND strpos(p.prosrc,v)>0)
  THEN RAISE EXCEPTION 'unexpected change to dispatch'; END IF;

  SELECT pg_get_expr(conbin,conrelid) INTO STRICT body FROM pg_constraint
   WHERE conrelid='public.collection_jobs'::regclass
     AND conname='collection_synthetic_key_scope' AND contype='c';
  SELECT count(*) INTO registered FROM unnest(names) v WHERE strpos(body,v)>0;
  IF registered NOT IN (0,cardinality(names))
  THEN RAISE EXCEPTION 'partial Promise proof 1125 synthetic-key registration'; END IF;
  IF registered=0 THEN
    ALTER TABLE public.collection_jobs DROP CONSTRAINT collection_synthetic_key_scope;
    EXECUTE format('ALTER TABLE public.collection_jobs ADD CONSTRAINT collection_synthetic_key_scope CHECK ((%s)%s) NOT VALID',
                   body,predicates);
  END IF;
  SELECT pg_get_expr(conbin,conrelid) INTO STRICT body FROM pg_constraint
   WHERE conrelid='public.collection_jobs'::regclass
     AND conname='collection_synthetic_key_scope' AND contype='c';
  IF EXISTS (SELECT FROM unnest(names) v WHERE cardinality(string_to_array(body,v))<>2)
  THEN RAISE EXCEPTION 'Promise proof 1125 synthetic-key registration is partial or duplicated'; END IF;
END $register$;

DO $restore_acl$
DECLARE state record;
BEGIN
 SELECT * INTO STRICT state FROM eval_1125_acl;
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
  IF NOT EXISTS (SELECT FROM pg_temp.eval_1125_previous WHERE intact)
  THEN RAISE EXCEPTION 'Promise proof requires the prior authority grants'; END IF;
  SELECT array_agg(DISTINCT batch_id) INTO batches FROM pg_temp.eval_1125_windows;
  PERFORM 1 FROM arena_ops.approved_scopes a JOIN pg_temp.eval_1125_windows w USING(scope_sha256)
    ORDER BY a.scope_sha256 FOR UPDATE OF a;
  IF NOT EXISTS (SELECT FROM pg_constraint WHERE conrelid='public.collection_jobs'::regclass
                  AND conname='collection_synthetic_key_scope' AND contype='c' AND convalidated)
     OR NOT EXISTS (SELECT FROM public.collection_selected_slots)
     OR EXISTS (SELECT FROM public.collection_selected_slots WHERE batch_id=ANY(batches))
     OR EXISTS (SELECT FROM public.collection_jobs WHERE batch_id=ANY(batches))
     OR EXISTS (SELECT FROM public.collection_standing_route_slots
                 WHERE source_batch=ANY(batches) OR successor_batch=ANY(batches))
     OR EXISTS (SELECT FROM arena_ops.priority_audit JOIN pg_temp.eval_1125_windows USING(scope_sha256))
     OR (SELECT count(*) FROM public.collection_evaluation_rosters JOIN public.collection_batches USING(batch_id)
          WHERE batch_id=ANY(batches))<>39
     OR (SELECT count(*) FROM arena_ops.approved_scopes WHERE purpose LIKE 'Promise proof (promise-proof-2026-12-24) %')<>78
     OR (SELECT count(*) FROM arena_ops.approved_scopes a JOIN pg_temp.eval_1125_windows w USING(scope_sha256)
          WHERE a.enabled) NOT IN (0,6)
     OR EXISTS (
       SELECT FROM pg_temp.eval_1125_windows w LEFT JOIN arena_ops.approved_scopes a USING(scope_sha256)
        WHERE (a.purpose,a.slot_count,a.max_spend_microusd)
              IS DISTINCT FROM (w.purpose,w.slot_count,w.max_spend_microusd)
           OR (a.enabled AND NOT w.opening)
     )
  THEN RAISE EXCEPTION 'Promise proof 1125 opening drift or prior activity'; END IF;

  UPDATE arena_ops.approved_scopes a SET enabled=true FROM pg_temp.eval_1125_windows w
   WHERE a.scope_sha256=w.scope_sha256 AND w.opening AND NOT a.enabled;
  IF (SELECT count(*) FROM arena_ops.approved_scopes a JOIN pg_temp.eval_1125_windows w USING(scope_sha256)
       WHERE a.enabled AND w.opening)<>6
     OR (SELECT count(*) FROM arena_ops.approved_scopes a JOIN pg_temp.eval_1125_windows w USING(scope_sha256)
          WHERE NOT a.enabled AND NOT w.opening)<>72
     OR (SELECT sum(slot_count) FROM pg_temp.eval_1125_windows WHERE opening)<>60
     OR (SELECT sum(max_spend_microusd) FROM pg_temp.eval_1125_windows WHERE opening)<>980000
     OR (SELECT sum(slot_count*((max_spend_microusd/slot_count*13000+9999)/10000))
           FROM pg_temp.eval_1125_windows WHERE opening)<>1274000
  THEN RAISE EXCEPTION 'Promise proof 1125 must enable exactly the three audit blocks'; END IF;
END $release$;
DROP VIEW pg_temp.eval_1125_previous;
DROP TABLE pg_temp.eval_1125_windows;
COMMIT;
