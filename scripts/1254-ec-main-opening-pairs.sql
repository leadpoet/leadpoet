-- Poet 919, release only the next 240 original positions following 200 verified originals.
-- Signed native export 0f0676c930c72da19f6f54036c9195d9d715219c616b9652f3aafe7f70d46a59
-- No selection, retries, unapproved scopes or payments.
-- Review a547959244a9120de105bab77ebb59403e5872faf3ffb8ad9be3647faff3ab58
-- Intake de3210be0ec6cb510d06b482391845d090e6e10ee45df579b1f11aa03fa8213d
BEGIN;
SET LOCAL search_path=pg_catalog;
SET LOCAL lock_timeout='5s';
SET LOCAL statement_timeout='60s';
SELECT pg_advisory_xact_lock(hashtextextended('lab-arena-claim-control',0));
SELECT pg_advisory_xact_lock(hashtextextended('collection_refill:finney:71',0));
SELECT pg_advisory_xact_lock(hashtextextended('collection_claim:finney:71',0));

DO $release$
DECLARE
  label constant text := 'Muse EC (glimmer-economic-complexity-2026-12-26) ';
  source_commit constant text := '4c38e7e7fe06213bbd85167d0282113aebb3a1b9';
  opening constant text := '9cb37e94404b5d62521721e8b4aee8f8b29f67c50a820ade142cc2a115934916';
  model_id constant text := 'meta/muse-glimmer-1.5';
  caps constant jsonb := jsonb_build_object(model_id,22500);
  prior_scopes constant text[] := ARRAY[
    '9cb37e94404b5d62521721e8b4aee8f8b29f67c50a820ade142cc2a115934916',
    'c393804b5598e685b8ad44e15f0821edd3d5ba1ed3df7d52c7d516a3fc33b5be',
    'e59fae1050bf11907177b8823d182bbfa9c726587bded7353f40b673cd35a737',
    '148fcc6deaafbc75427893f77a6892b8ce7dfad6e13c4a67e6389c906f0dfb4c',
    '22f44500119eb1dc7b04e64839d7627dd52ec652da3bb3ed8c7e350071d5ad3e',
    '881c4aa0ba680433230b963a78d47808bcf56854b951dee25b498f96d083a4e5',
    '37d43cdaa070b7a3e7e1063b9b94c2ee58ab330e769946cd6439e255127ae9d9',
    '4fa6def80099e22ddfcca6cbe0c840d1cb7a05aaa82e94c8db6ce9ed64877fb2',
    'e49e918ae6551eada0f4d4ade0a8be9888edcfaca241d608b4181fec9bbbf9e5',
    '1d4027deb3668f722690efe4d3a958bb12b0eac310fcc97d891b99d9d28d1007',
    '141f18ac84ac0a976188a48e543c546a182ffdedb3967ef3aecb46bf40b476cd',
    '8e400483841512fec10f70ea5ac810566852dc496815c3468d8ff76f0d81a6a9',
    '87fbd382801639e675866dfc85e89c9eeb7b239db18cf04a82428987c7a982d5',
    '31ef65b70bf28de76bf843a5d9892524926ed060d0ef61f9a14a277200d689f0',
    'a8bfab41725bb29d8500bb9e542ec828a8a9386679a3c4e41b399f40868c39e2',
    'a1408099d680fdeaa0dcda7d05c8b9bc677fdd88ac27ee028ddffe6da966d987',
    '3b6861d265aefc9c5f0578ff885d53333b00e15f345f5a0a38aaa821246dbfe7',
    'd28627f02f8767d083f68aa988e450fc888f9aac943099baebcc5b883aebeae8',
    'b5ace256594cbad3a0828955e52f7de8aa4b974be58f2ace579b69e448116fa9',
    '9960661148db7a81beb14660f640038083e5d6f0f958fa9bea3fd69bd761c9c9'];
  next_scopes constant text[] := ARRAY[
    '2aab2cb80cc27bb9943ac1096a36019773a8274ae489d499c367a9742bfcab20',
    'fa552901f8ab216a4b2f9eb305de3174db89962be2fbddf69c75e67c2dfb0900',
    'f47c29330088f9a0127ad148ed224496cb0419b540810f8481121d2b6038037e',
    '61d3b8ce2ef07f8f4ef6568426a5c6b17f20eb871cfc2418cd730b54a3d866e9',
    '2e3c5cc25f00ee955a8156f91840ad736ceb220441b206bcce641f6bcf97792e',
    'b4bab65807ba1de986bbb62e3784d7e1972b422fc0feb92ecaf85fcadbc4d85b',
    'f836ce25c58d41c745cc16d9ba7fe929b12281fc429adc4f371e494b717cea0d',
    '371996d6e6916780dbd4f1ee5cfa0168567c45e6cb92477e536ae9be0e9731c3',
    '0d6839ff018a4b81d3fa83bb1644add60507155798c7c90ed73a673821072b7f',
    'e1276ee8e62545198dfac540a7bea1a97ba7792b101989942be266b5ea8842c9',
    '259f2a4f7f3007001cd53d6f55e1fb3d0e6b418571b8de6dbd71988bafde4f02',
    '31bf9f16783cd79c6b78ab7d7cfe7633c93aa87233d3a792bd182013691172ea',
    '44b23b88f9bd93162f5c9e7dca356a0cb8987b5392562c0498fff5c72b94a0be',
    'd61ba937a0fee925bd8fa6bd369ac8061e786071ad9a79b7bdf29b6231771116',
    '61725d4b986d06a553f2048a1ff1d25a56e2e69afd8e5be7a5c4e7a877c4f6ae',
    'b2625bd185175ebed76208475fed230b39be69aa36f37eff4aeec93687f2b4a4',
    '3f72cff6a76c87ff7e174bd524c1bcf8631a158f35ab878529a13e5da43e8b62',
    'f9b3de82d6f658ed0990cc60e2592e65d4fa5a0fbeb6b2dd645ed6db780142a5',
    'ee57ffc3d2b4589e0670ea53ff6cd6183cadb4be8d122a33407791ccc68f5346',
    '3cbecddfba13587a242edf27f32a28ba7808b033cfc1405c2b327c5412546cf4',
    '3ef15a5d938f0735d267aa352553f228d260ef2b54d2756e938f08e220b27206',
    '0f74c4a5992f0497b94e5071fde2e584706061110e6d819e7807f6b6ece5e477',
    '44996699ec3a32ad372f1235f55ad8a7aab7454158feb5c35033e04319ec4995',
    '0761609a62e1db6468d3805c6535e3edcff06cd35c9e79e4bec957b51120665f',
    '985a459a90d27ce6b471eb7e571117add535c90c0ad070ba6df1337ef589c880',
    'd61a499fa2c9168c8ff03a5e935fb3b39f1fcd90fdc86c9a8eecaf986f930007',
    '5740bf193a31493b43a3603a6b079e2647949163eecbfeb33a1e518312dc8f48',
    '2b8393c9b0a927cce2544363a2eeec8a767ac8c60bb8f22c859bbbf35b12feb5',
    '66fb22dfe08314d01db01a392c38346897d857eb2e77f0e8f6a7e40a9d6a565c',
    '99ac62bde3182ea17f27fa9f87ab5e44fab32bbb9d326efa71809c1479dff41f',
    '7e525b6cc0bc5337012ff955105d6b67a5a8a78074424cb093519b161c281680',
    'e482437d462296efea2cbed8fc84f671a5132619805932091975830a85537875',
    '9ba1301b0e6bb12f24334be5678821d87fc4d5ee9943be02e1c9dc7370eddf8f',
    'c8d88d5112deb0e2dd1819be37a28afd0a9091772c657f11061ec886a9ffece3',
    '8df81b773a1864b438fcc2e4cd71323803a7f1b1bbd6791e0652399461283cf2',
    'be9d2bdbbda0c8c5df155114044c5b5e7f13622f5ebbb7089fd614bd768b288a',
    '8c5b1d5551febf4133b2785b21530abb508ee985678cd88d78ec53a4e7e27cf9',
    'fa39f242a6f5ce7a46e5af3c9d3818549ab2600cccd36ccc4737f5a83a7dce5c',
    '4bee4507d5f41f499eaba2a09d63dbd3edb88d36b76bda909bd42c32a87e4283',
    'b9d60b0f7ca5c639fd7037b8b7a2c47188ca16d7df1f42f8b1346ac862c0343e',
    'c22fd53a686adce856e0aa0edc5f8d6952728552c49fa69de9a6f247fae3ffc4',
    '84d46abfebfe03e402f722bc96aa8a8d682d9a65fcab0f4aa8c67a908d8c1b7a',
    'ca6d39c0986811e99388678e38c29d36d2cee0c8d0dd64a3bc516751f366ba4d',
    '58b1f321ebd021aac99da41c4c75343afc70adc6efbe6fda8c95aa209bf03964',
    'e2e2067777202cb067d6d0e76aaecc030b3fac6da31b5ea2dba2854ef9f2ed8c',
    '6a39d2baa4759ce9b978291611a23104d54991244dd1e3c0456ebfde0d4c77f1',
    '8e495df033d231f76267ac3160a4c9c26f686cc7966c737306174b6ecece2ae4',
    '6c35931783b55bd8d7108e62c90452dd08ba1bcd7601b6f6ce62555631bfd048',
    '430136d72861242979f48bfe63cfa914bb23b0a797753af9161b5669a4ff97a6',
    'd831e6bd6d9d034dcb65334dc948f19b62998274a92d12fdc99cbf09a8aadf10',
    '28613ab2e1784350e327694ed65a48c5030b9844bf7d29b6d8834ed7bf9c9631',
    '51cede24ca7f9ca4ae706d47ded54a27df7a636533075e6200611f9a73ebdb84',
    'a43154c0289093d2b586af099ba8614ce5bf9c1d340083c3cf6c066ba7fd31e2',
    'fe7d575d98d7133cb7325ecf4fec1176cc2aee30d22e70deca9f00b43376c5c3',
    '3a693a7fe0b1aa3d8cfe70ab34bc5921859a770086a99cc1fea294109839c132',
    '549c337e18853334520b885e8a53277498326ba5a550c361febee1b0c591672a',
    '90ae641d1d47bbb604f5781881c635874c8bb4d1a167358fc4f845c720480012',
    'd21c1e97faf7db9dad582ea3dcc3ea44d0894a9e130f53a71664b3ef2f99bb5d',
    'edb95d0170c13a4907005596992b0a9e02a7a8a732f7b319cbf6134c499b06ac',
    'd9c97d82f1199324046e7579acad645d605a163bc2286341e7d74664df84d6e6',
    '9f9695d077bd4354fcd1bda04f76b8dc6e8f71539a957ad1acabfea29e5250ba',
    'e0bc43453df297bd5ec99a7d9a98a458d21b45fca88d7c6f88abdc8a0dcdb2f7',
    'b3cdbbd0e3601f9aa07392374beecf517b910e4bdd940bfcd277c55c7477f676',
    '42cc4a0e11a9920a802fa470e8ac036e612a71053a4725fe88dde941eb87cdff',
    '7b36c3ccd26f7f64b9a4e37c5810af089f66a1cdfaa9566a374c5bf46c8f100b',
    '98fc9dcd93070aa9efb38ee33af235da5ea8a0a2fe5d5f6fa80ab5211af05826',
    'c86039bfccf63a0a66a412493249f37c0073369c8a06c3cef460dbb544a3c1ea',
    '2ee6fb8c253f649590445dedfb51f7dcc46133f6c47207d1f03b42de300f86d2',
    '6bbf9a594ef6fda8fa5c68293e62263e720711dd3f102f4e1154f3f200b898b6',
    'f473a56da50476a49fc532213b00f768f018be31bb71f0d6821d8d941ffae1f8',
    'b2e3cbbc084e09253e499318763cade4dd895c72dbfa493923cf7778232a792f',
    'f0463fa2b1c88108bdd30f0cdf010e21577fd893c7db9e55704207e1c63e8723',
    'ce1d9d62c1a3f684c646d828d648d43e3346b46e98210f2f4100fcb3e06added',
    'e7f59b899edf0d6cd19fe29079035bb20240ec84368604e4b7d5c09ec226f50a',
    '7e7af49cfb529069cd7c4e1a7ef0d0e9cb5d552c8ac9a3b2ab567f97e507d1b3',
    '74bc256d716951b75368d1ef693b2107456f067ce8822112621cf19e495d00ad',
    'c5f8f59fc3a3aa3399671c8ee911509faf27e7eb0cea331f7f01190426e68987',
    '7ed7434d23cfea6fd9ce556f1a91e8c00ee5d9d5c6a896de0edcf8fa06701b52',
    '457bcfd324ee5aed6478821d9948825ea58ee3d545bbea4adcb0f3677cdfec85',
    '3da201c061b602ebb1be0bad546d02f44602f561bd31df2a156bf3e9490099f7',
    '558db85811b41e71252341aaaa2c1b5d64d7a32e6a11ee3b6167f47f9f66f0e9',
    'c645a4218272d0e27ea64c5a7af78f55f6acab3f8e6890e16435576bd0ca1238',
    '0c138f789da65739acf37e94fbb52a1cfe1ea15eaf333a795f74df8b9bee4160',
    'a27ce8c2c506cde420519dd9e42c04d8ade02bad0a55cd4d8786600cb0a1abc9',
    '3309944e8d8218cb3184c42ed8728463182c6d10b1ae79fd6adb9e0e026a3696',
    '28fc3d60449e0712993decdee0dd9968d92e54ffbf2f660b7b9107812f4d2053',
    '29c45c116d0df571ad25c1a862303436287d080588ba69a4ff57c6aab82560db',
    '8ed9dfbeea8f00219ed7b577f261575f61830c43ecaae6d0bb0f479e3f5b0d27',
    'fe12ff3aabca463166fd5350d6c83cae7f094569b579b3dc7fa6ea29abc4f0ee',
    'f72e767e8c0bf819cec739c49f4d2ffc47dbed7e58194608023060087dbcf797',
    'd8d21aa80844be0fc1813f29ad5e01864cbd7f9375e1c5fb877af791dc992027',
    '9626c717e349b6ec5a87fec9ef4dccc7d91fd83da947d8b1bb14b58ebd253395',
    '1030eec7e7a2a6107446aff569567f1c1e571921e89af484faa9ef055c78e87f',
    '567a38450074ed148d86d7cd6badaa833437827055e9eabbfdca7e482dafac5e',
    '9e0dd1af47e188628adb21934c57b33d1f27096908c027bd8776af74d6108df9',
    '8642e8c5af90c5b2bbe93d291edfef38db45b017647eba727cc337c1ba0f0704',
    'd3308c7f1a0a0bb164543cc9d72f1dfa239e6f86cfac4ccde669aa3f316f9b7a',
    '9623b54abd0ce3aea9448165f6bdf03c8f784587f718f75c1d827ce8e401e08b',
    'afaf2d6586192589b9685ec28ab111324d212ef39b7b954d7584c74df994dd12',
    'f197963c833267cc54e059d150e5c6515d054a90ccbb52d8707fc390f37b74c6',
    '2e638cbbae3467f2e5d74d63f753467f8cee6ee28d61e9496a5c171bf032f90f',
    'fcfd5110c43bbd1393a0b08f73a7db213c2aa93def2a5e8a5ef82c0efa32e14a',
    '36d2dea26037c21e460926d9755884ade3a4183da7676b79b6b5bcce903a5b0a',
    'bc1ac14c3bd8260901cdc3bd83c6a767b333018bf5ec994ef9a713dc7f03941b',
    'ca4a91b1940311f019dac9353912e9059109cae9e6c3c4427239e29d008c57fb',
    'af13e4c7be5463a50115c062eb6ae3f1058a065189117e342cd10128822cf760',
    'caf50db5edab1e4108321ab459f0874a8af68c2cc85cea2f2b8b77eaa786ee94',
    'bd6c6bbbbd887e50b99a310673312a6fcf29bf3191326258d7fb63b916e383d5',
    '56a4314f85a29eccb0bf4132a089d5c4fd560e1249b7d7dd25ee96d45f336691',
    '7b2b3893138f134dc76553ab0a8a49660782834dd70da69172f5d53b331cdab5',
    '34710adb2453cc302fb1464a7120d62826f8097148b9c0b2c6586bb8dfe5f930',
    'd277ca87dc15455ad68bbe33ccd5bdc05591b3b599118d64136092d48b6995aa',
    'bf7cc8b0c6e99828bfda87e3b7b8fb9d38e463aa51553ab37c8ef380009a45de',
    'cf39888fcd2b9bc4b3c8801cfa8aef53b110ba1ec96794155758afbc5fa3ca33',
    'd7aa782ed9855f1ee5c81974197269d07056a3042fa4af88436726aab4bd0c8e',
    '243fa07f84e5edf58ed8231473e9e333b088c1a7e10d1b7470786823e179cbd0',
    'f7dec9e7a55ef3c3b511a12cf49bdeb3f90ed089efa39ac0cdf341ca52c29029',
    '368c6da1fc53814bcc91f1e9fb7e64480030bab2de819c9ce81e51083d8519a4',
    'ea8ac6337fd2295733fdc95b2b809eb74ab6d7de489ea8bc20e02d9cc9a7d1ad',
    'd6fe9e1a3700b41a47cf8c8f8cf729794951bd4b483c5a7a1b99d468308b1dd9'];
  ids text[];
  observed text[];
  signed_jobs bigint; signed_slots bigint; generations bigint;
  provider_sum bigint; target_sum bigint; signed_digest text;
  slot_cap constant integer := 22500;
  verified_receipts constant text := 'd6e3358d44b4f620cc6fc6373c0b3a7fbfead91c15de4665d417d5ce4b05f4a1';
  verified_provider constant bigint := 622097;
  verified_target constant bigint := 808821;
  scope_pin text;
  batches_pin text;
BEGIN
  PERFORM 1 FROM arena_ops.approved_scopes WHERE purpose LIKE label||'%'
      ORDER BY scope_sha256 FOR UPDATE;
  SELECT encode(sha256(convert_to(string_agg(
      split_part(purpose,' ',4)||':'||split_part(purpose,' ',5)||':'||scope_sha256||':'||
      slot_count::text||':'||max_spend_microusd::text,'|' ORDER BY purpose COLLATE "C"),'UTF8')),'hex')
    INTO scope_pin FROM arena_ops.approved_scopes WHERE purpose LIKE label||'%';
  IF scope_pin IS DISTINCT FROM '6076751ccfc17b1aa93dcfda577073b73394408bf6dfec59fa306ef346563309'
     OR NOT EXISTS (SELECT FROM arena_ops.approved_scopes WHERE scope_sha256=opening
                    AND enabled AND purpose=label||'EC000 canary' AND slot_count=2 AND max_spend_microusd=45000)
     OR EXISTS (SELECT FROM arena_ops.approved_scopes WHERE purpose LIKE label||'%'
                AND (enabled AND scope_sha256<>ALL(prior_scopes||next_scopes) OR purpose !~ ' EC[0-9]{3} (canary|held)$'))
  THEN RAISE EXCEPTION 'EC approval inventory differs'; END IF;

  IF (SELECT count(*) FROM arena_ops.approved_scopes WHERE scope_sha256=ANY(prior_scopes) AND enabled)<>cardinality(prior_scopes)
     OR (SELECT count(*) FROM arena_ops.approved_scopes WHERE scope_sha256=ANY(next_scopes) AND enabled) NOT IN (0,cardinality(next_scopes))
     OR (SELECT sum(slot_count) FROM arena_ops.approved_scopes WHERE scope_sha256=ANY(next_scopes))<>240
     OR (SELECT count(*) FROM arena_ops.approved_scopes WHERE purpose LIKE label||'%' AND scope_sha256=ANY(next_scopes))<>cardinality(next_scopes)
  THEN RAISE EXCEPTION 'EC phase differs'; END IF;

  WITH registered AS (
    SELECT b.*,left(b.scenario_ids->>0,5) AS prefix
    FROM public.collection_batches b JOIN public.collection_evaluation_rosters r USING(batch_id)
    WHERE b.scenario_ids->>0 ~ '^EC[0-9]{3}-s1$'
      AND b.mode='live' AND b.harness_commit=source_commit
      AND b.experiment_terms_hash='sha256:1655fcba4ba721aa1559c073e1430853450b1771ebf2dea7c74c5a74c4768df1'
      AND r.namespace='evaluation' AND r.purpose='evaluation_chat_v1'
      AND r.route_map=jsonb_build_object(model_id,'deepinfra/fp4') AND r.slot_caps=caps
      AND r.canary_slots=ARRAY[0,1] AND r.max_unique_requests=64
      AND b.budgets=caps AND b.prices=jsonb_build_object(model_id,0)
      AND b.models=to_jsonb(array_fill(model_id,ARRAY[20]))
  )
  SELECT array_agg(batch_id),encode(sha256(convert_to(
        string_agg(prefix||':'||batch_id,'|' ORDER BY prefix COLLATE "C"),'UTF8')),'hex')
    INTO ids,batches_pin FROM registered
   WHERE scenario_ids=(SELECT jsonb_agg(prefix||'-s'||i::text ORDER BY i) FROM generate_series(1,20) AS s(i));
  IF batches_pin IS DISTINCT FROM '569caca176c0b5ab428ce788932fd18281d39eb54c92226f79eb9a6ce693132a'
     OR (SELECT count(*) FROM public.collection_batches WHERE scenario_ids->>0 ~ '^EC[0-9]{3}-s1$')<>130
     OR NOT EXISTS (SELECT FROM pg_constraint WHERE conrelid='public.collection_jobs'::regclass
                    AND conname='collection_synthetic_key_scope' AND contype='c' AND convalidated)
     OR NOT EXISTS (SELECT FROM public.collection_selected_slots)
     OR EXISTS (SELECT FROM public.collection_standing_route_slots
                WHERE source_batch=ANY(ids) OR successor_batch=ANY(ids))
  THEN RAISE EXCEPTION 'EC roster or transfer differs'; END IF;

  SELECT array_agg(batch_id) INTO observed FROM public.collection_batches
   WHERE batch_id=ANY(ids) AND left(scenario_ids->>0,5)=ANY(ARRAY['EC000',
    'EC001',
    'EC002',
    'EC003',
    'EC004',
    'EC005',
    'EC006',
    'EC007',
    'EC008',
    'EC009']);
  IF cardinality(observed)<>10
     OR (SELECT count(*) FROM arena_ops.priority_audit a JOIN arena_ops.approved_scopes s USING(scope_sha256)
         WHERE s.purpose LIKE label||'%')<>cardinality(prior_scopes)
     OR (SELECT count(DISTINCT scope_sha256) FROM arena_ops.priority_audit a
         JOIN arena_ops.approved_scopes s USING(scope_sha256)
         WHERE scope_sha256=ANY(prior_scopes) AND a.applied AND a.slot_count=s.slot_count
           AND a.changed_count=s.slot_count AND a.action_counts=jsonb_build_object('add',s.slot_count))<>cardinality(prior_scopes)
     OR (SELECT count(*) FROM public.collection_selected_slots WHERE batch_id=ANY(ids))<>200
     OR (SELECT count(*) FROM public.collection_selected_slots j JOIN public.collection_batches b USING(batch_id)
         WHERE j.batch_id=ANY(observed) AND j.work_rank=0 AND j.draw_cap=slot_cap
          AND j.slot BETWEEN 0 AND 19)<>200
     OR EXISTS (SELECT FROM unnest(observed) t(bid) WHERE public.collection_evaluation_canary_complete_v1(bid) IS NOT TRUE)
     OR (SELECT count(*) FROM public.collection_jobs WHERE batch_id=ANY(ids))<>200
     OR (SELECT count(*) FROM public.collection_calls JOIN public.collection_jobs USING(job_id) WHERE batch_id=ANY(ids))<>200
     OR (SELECT count(*) FROM public.collection_vault_dispatches JOIN public.collection_jobs USING(job_id) WHERE batch_id=ANY(ids))<>200
     OR (SELECT count(*) FROM public.collection_call_receipts JOIN public.collection_jobs USING(job_id) WHERE batch_id=ANY(ids))<>200
  THEN RAISE EXCEPTION 'EC requires only the approved original activity'; END IF;

    SELECT count(DISTINCT j.job_id),count(DISTINCT (j.batch_id,j.slot)),count(DISTINCT bill.provider_id),
           sum(bill.cost_microusd),sum(j.price_microusd),
           encode(sha256(convert_to(string_agg(encode(sha256(convert_to(d.receipt::text,'UTF8')),'hex'),
                    ',' ORDER BY j.batch_id COLLATE "C",j.slot),'UTF8')),'hex')
      INTO signed_jobs,signed_slots,generations,provider_sum,target_sum,signed_digest
      FROM public.collection_jobs j JOIN public.collection_batches b USING(batch_id)
      JOIN public.collection_calls c USING(job_id)
      JOIN public.collection_vault_dispatches d USING(job_id,request_id)
      JOIN public.collection_call_receipts bill USING(job_id,request_id)
     WHERE j.batch_id=ANY(observed) AND j.slot BETWEEN 0 AND 19 AND j.attempt=1
       AND j.mode='live' AND j.harness_commit=source_commit AND j.model=model_id
       AND j.scenario_id=b.scenario_ids->>(j.slot::integer)
       AND j.status='accepted' AND j.finished_at IS NOT NULL AND j.artifact_sha256 IS NOT NULL
       AND j.quality='{"training_status":"evaluation_only","payment_rule":"verified_actual_cost_v1"}'::jsonb
       AND j.deepline_key_id IS NULL AND j.budget_microusd=slot_cap AND j.reward_rate_bps=13000
       AND c.request_id='eval-0' AND c.provider='openrouter' AND c.key_id=j.openrouter_key_id
       AND c.reserved_microusd BETWEEN 1 AND slot_cap
       AND bill.http_status=200 AND bill.cost_microusd BETWEEN 1 AND c.reserved_microusd
       AND public.collection_verified_generator_bill_v1(j.job_id)
           =jsonb_build_object('calls',1,'cost_microusd',bill.cost_microusd)
       AND j.price_microusd=public.collection_pool_target_v1(j.job_id)
       AND j.price_microusd=(bill.cost_microusd*j.reward_rate_bps+9999)/10000
       AND length(d.receipt->>'signature')>0 AND length(d.receipt->>'public_key')>0
       AND d.receipt#>>'{document,boot_id}'=d.boot::text
       AND d.receipt#>>'{document,standing_job}'=j.job_id::text
       AND d.receipt#>>'{document,standing_request}'=c.request_id
       AND d.receipt#>>'{document,provider}'=c.provider
       AND d.receipt#>>'{document,outcome}'='response'
       AND d.receipt#>>'{document,request_sha256}'=c.request_hash
       AND d.receipt#>>'{document,response_sha256}'=bill.response_hash
       AND d.receipt#>>'{document,response_status}'=bill.http_status::text
       AND d.receipt#>>'{document,generation_id}'=bill.provider_id;
  IF signed_jobs<>200 OR signed_slots<>200 OR generations<>200
     OR signed_digest IS DISTINCT FROM verified_receipts
     OR provider_sum IS DISTINCT FROM verified_provider OR target_sum IS DISTINCT FROM verified_target
  THEN RAISE EXCEPTION 'EC signed evidence, bill or target differs'; END IF;
  UPDATE arena_ops.approved_scopes SET enabled=true WHERE scope_sha256=ANY(next_scopes) AND NOT enabled;
  IF (SELECT count(*) FROM arena_ops.approved_scopes WHERE purpose LIKE label||'%' AND enabled)<>cardinality(prior_scopes||next_scopes)
  THEN RAISE EXCEPTION 'EC new approval inventory differs'; END IF;
END $release$;
COMMIT;
