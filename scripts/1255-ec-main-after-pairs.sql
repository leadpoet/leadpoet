-- Poet 919, release only the next 2160 original positions following 440 verified originals.
-- Signed native export a6e458fbcd8b993d448e819a974028593a185eb5f8056c2bda6a057e513c6252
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
    '9960661148db7a81beb14660f640038083e5d6f0f958fa9bea3fd69bd761c9c9',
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
  next_scopes constant text[] := ARRAY[
    '56ecf5f0339c96257bf6a4d664f1eb835fe017e9cb6e5764d07282f54a3d3750',
    '6bb3e468cbca269d03245acf0943218cb1f906bdab8a1ab4eab8ec447b3a07ba',
    '271dd482154c84456f1aa28b20b0a24f113305163813e37763d7b5d1d45722f9',
    '3e0756a351c6833df30684fc799a769b3510567704394f9447c8a8fcd95f0639',
    '6334fc5e57b38ddb345d9a8bc5501388849b2605f2fc93cad81ffd9cc2f702f1',
    '48f38a32a2c6c6cdda77b7644078699fcf3398919bd68fcb15a6d1403f84542d',
    '44183a5b6ad30c81ae1ffecad0cb758e8f0937a857907addb9cd3a87c8f550bc',
    '4141c7cb879c651adfe826fffabda231a2e0f7695b34b3029436e24f314f4258',
    '7b0c9901c85be7c7e3be697f6acd78fddcbe6742f7054b63f5f891e0f023316d',
    'b6c093a56169a5ee8251037f508d0656fe7d8b11dfebc556f8d0a249d2bdd02d',
    '59565b5e1ff5009c8a9c76010576eb69ef873ee3c282857500f559adf46e2719',
    '089cd8dccdae20e2ba59a19758bd74d75e2147659865041727e86fb32e7fc9a2',
    '4894976e20ec29def551cfe2ed50a6631c449b6ea7539b2dd72948559e81f957',
    'b01cf22fb18e2043aa46c91b632f9c5940f2b1b2b1bb6c390c62b23995cd6e31',
    '3aff50689265e9b160e6a08d23df11b0d54e8276bfcf9249d72a9f961a602b30',
    'b0dc066fc0b7c5af2eff5611528226c4c86f48647f9b74e3fb75d4bbef8114b2',
    '60aa3be1ed2fb7d84544be9bf0e2343fd3b9a043dafa608b506f10c9a5d7dc3c',
    '95fd370e5cbefe6d162d703ceaedcf79e6f4a6c45d9ec0ac07227e3380c143f8',
    'e1c7cd52e3c295696b4bc81ba704c308f2095f15b8725cd6e657b04f1251bf3e',
    '05d9a5c3f8c0607f1d982e677a69cdc517a654edd8cb09a383e102e9358e9cd0',
    'd0d1bc6128c4d0f183ecd2da5e7c5cc936b9dc03c7bf83b550b49a18be2e1591',
    '5b531d184388e6804235d2cc22db4d351ccfcc6fd914cf499da9aff7b784bf56',
    '7af3c6799525977dc4a32bfba3380e8f331b4bd06f2bd9a0fa89ddd140bedac6',
    '665447976612bc212ef768a352deee5b059a61be03f82828e1f799be814fc419',
    '56ad0ff3ff79f133a90d29fe6696dfdf0582205d837c4afd105b0db89eae1e52',
    '950ecf4f341014030a50587f9a546bdd934d8a2841d0e12ef21c7ebfe25fb0b7',
    '67253a9412dd98488865837cee49695bde7ca9fd97ee088fc8e9996cb61ec285',
    '8463d0bc611cf21fa450f513afa72652a5e981e762f93c3697d5c38a51a50c8e',
    'e2a3b00aa3a2889a7e94327eddb4171f3fec7e743c5ec4472310f14c4fa26ffa',
    'e8177a25e3b58d1a8e7d608a7b698abf683f2cc48100cf996cf2aa61489f9fc7',
    '17afdf6a29651cc86d7b16462b7dadd8c727d82b6f245e49954874db0d883e1d',
    '9149481912bab840697025b7ef3f160e23b3e5ba1415a122e5051ce3df2b4613',
    '3228e19c548c8043e9e2e90247050c25c26fe0b4ad1c0cf69c22e191f7bc92ab',
    '3033a093f8ee3fff366803bb98401a7d7ebb0ff1421e3769f169bf29530f9f64',
    'b292cf34b19f2701ce18d36395fc16e667992e00bfd38fb2ffe9972a5b9ebd9a',
    '1bc188248c73b00582162f6dcbb5f4f2f0b88f19cf6130607d2b389983ac0cba',
    '781d458f3ff0021d16408aac3161d66915342c3bcc001275bce3a3250f137103',
    '9b359bda81bca753dcdc7579f02d3002f7fe4500e35f9d9dd1d125eefd7fe3ac',
    '1c0c952303409811ccda494d76aa2254b0a5a0423ce08d3cc7a3c65bb7e83b14',
    '028874f7b0c90d7508af9fbab1152337ccdd7fffece2481d69677f24323ee074',
    '40ffe9383b5e3e361a1d28f40d54864babb67276b2cf85ad9dc255d713b3b745',
    '1701aa2a6d7638fb9619c6a125eaccd8fd5cfefcd00ff048859fbeaec3e85696',
    'd45212f4da69dbccf2ac7591f062404892c15174d386cc45d4186be57d65c01d',
    'cb089008f68b0bf9d1c851e5e47f3a446e675a172d5064fd3a3b97cb10430e67',
    'f2d1b400e808d977f106788e37afb009f45303619c72a4b6c3b9cee35919d078',
    '14a85a63c6a1646f33ab135f218877f2c193e109352ffdc03afbb3f69ccd58f2',
    '2bacdafe3ed3eee6c63668b4761b4a801f9f9bdfe6a3464a6be42461f0d102f4',
    'da628a709ea899b3a9d48196db879caafdadc67e5db08b6a470807e91e629665',
    'c632bd5a17fde8c588f1a6e791b83c3be1aa365c933673837c39eee72f795b45',
    'ed10daef5ceb3f8e9298da562983a8fa6986fce8c7126fdfa8ab5027b89b449f',
    'eda3827fbfe205e2373150f67b41a42b5a2cf8a79f463139d56406fc11ae6f48',
    '77d2bb5a7ca9953195adb90e6d8db086b2108a1eafbcca89aee2e78573d8413f',
    '4201c4eb2417a2a9a1afe8bc81a8f37e413a0f9636ae9b193f8cd34e79ad4553',
    '4dfd80494b0818630c00eec04d7409ce4b4266f6ecdc16ebd13d9df35e7fee6a',
    '4ca90226fb71c21a5bb6da02272656a7d16b3ae008a56e18e8438886020632dc',
    '7629d6dc1c3061dfaf0780f87a05fb80cef458cc714ed8547f5303be63973168',
    '4e0bd7f7584e5181406499ef2274ee25b4ea9623928b72c71dac83a8aa5b7491',
    '10cecc4cfbbcf7a1e5525488c0926015da6927087b0a6f56b9c5100f0524f880',
    '2511ad107a34c2b73bb05802c1551d827ed8486d83c07cae79590d3154295b34',
    '5c1c68d3aacd424ed277535b2ba1d29ebcbe9eb71a5ff9fcd0234e04780f5099',
    '76b58af9593b4b8f85128c9eabdce18f206bb9452017d44df745414a9f3379f9',
    'debbdf6a1718dcda2637968840b6af1d430e73126492190902580343e52d41bd',
    'f37e8ef4b4efaf6bd326ff6a656021a00c0c0a6abfe4b22810cf4cbc767603e2',
    '174322015930abb9ab72aab3024e056d6b130e6421bede00b2e169bc47e38590',
    'f010179f2b258ce1330fe4c2efa001c05addd0b7062a122b8ff9d90f2e6bba17',
    '65e66a2b9cfc9ae52fbd3165580b0309fa43696f5141ebd06f3ee0ea389fdb02',
    '3bcf5d5c81779823a55dff62ebb02f1b83ca55246947e8eabd8a6712244de608',
    '1496e6a40e98844a17ccff1f65f8fbb3cb74b219680efc6bd14fdb7c9bdc25bc',
    '7ce564317d92bf2f326b0c052b7307570f72ae6fab4cf4744ed9f91d2eaed03e',
    '0d0a384414b9afd3e28983dc5d1fd2621ccebff7ea2c5de16bc0d94f015e31f1',
    '5d7a676aef8218c0cd2b185b3ad57771573a81186b8f0a86d0b3e4e2cba97c44',
    'e1353f3751ee67f23eec07b45003f68e0202c8978c90c18f3db55c014cac4cf6',
    '6f701dc76790ab976bdc40a16e70405f255f37071fb54029640fbcb33f7762a8',
    '3d5ecc460ccbce2cc06b6d8850ca40f17635d7b964257bb0bb8d62b2805cdae4',
    'abde1da0cb431b5071596ec5803625b901d19764e951b3a2850765e7727ea32b',
    '858bd6cc734f784e814e18c2b11ee77731970dc7fb0ce672c9f8b5a479aec13e',
    '4e93cfe61dde0c1ceef547074c8f08ce24028a7bac1cf1528e45a5643e98470a',
    '40ce7015002d0f584e79c4d3edcb078003e6f72e427367ff404d53d5323d7088',
    'd397871d7feaf9ec4525fccb8595aa0cee0877ebdf28ed49c3e3f71771b87623',
    '170c4153d0bc596d9888251bcb6abec5d09306a67150e82b4b9254e4d646f1a9',
    '03fa538e52e9c7382c8ec61846d211b08f956a139e16a54a808363343092e3e6',
    '0b47ac1c596d48b77da924fcb6c203b8d86dc9ff3482540653f43f0a6a50314f',
    '53ca773542c45b437949a37a8c64e2d10106798b0049fdb3c1f5ed9c719482db',
    '8795d5949cd75c52bc4494218c50278c62106cf61126da39ba9667782898a1e8',
    '825375037877dce14a0492d0c203e57bc30f3187f926164391aec02e2a8918c9',
    '494b28f76d942e6640892f401f532650532eeff79f2921bfc7954c194c402072',
    '8280b21f8580125515cfb9ee9a3d1c1a27476499e95674f0c554d3e1e0f270dd',
    '4d4619de4f93e3f370afa8ecf28a6ac2e83e80803b214a1d278b97c2862274bb',
    '46d6550c6d7f108eed92665fdf736842552094147098da8e275d223f5abe5397',
    '8a9209c302a516f771323cc943c37de705d6b58c87557861f6fd6693297a5755',
    '5c769b7f5dd9534f1626b919a9193fe64b708fedab2a0210cfa646924201fe53',
    'd78400c6f3874501faee0571dbd187dceb3e6e17b635f9c99352e4238b9bce9f',
    '291aece8e526dfd39b070e1c6d921597a3c981938fb8f1e4cb9c4f9a5d88ddaf',
    '97adf71bd97d800f416c7eabfe461c490aff3c15380d312e5cd603c6829bfa4a',
    'd4c5d0bd74609b15430f7460e16ac3ff634880645e3dad333e3b2261a8da74b2',
    '00e91ac8355a28660962c7e22ddf89c982b57762654e8847b3ca825cd4a7fdfa',
    '2fcd9b6fa79adff3bd0f3786bb3a8ce4be85f2fb605758c832aedcfd66ed275f',
    '04a509da581c823f51f9112a379caacb0b83366eb8a25ae82db807dd9bf6e567',
    '5dd132d7cfc0f14dc200ac09cbfe6bd7c546f10eb9ee3f33847b044d3e0e6451',
    'a8025a7c641c142d03de059dfdc31792df7684ee4d03e28dd8d66062a2e40788',
    'f5c91b1595a1df6a499920a84a231d7bf815325f2857997234ae324bc01b581b',
    'd7b86ae1d39e8a8573daac17ccb7b69ff415446cf228e682cc9adf7b9008e8d6',
    '66cf0b03810055ab2edccf97c8a842c257f7a4ea5e520aa96cb2b2697f4d1b05',
    '22ff295ff9f92a405eac7450711a5ca79727a1f92aaddadc0481f529fd4caf12',
    'c494ce238182ce3fde654884c8b2d1bf0d1f2e7e33eb2f23f97934128081e98b',
    '98d17b819a5df60fedf2e4ad4e64f4b33e085fb8098499840e046a86d1464566',
    'a86de2f91d82c59b6f27eb9e3f7ec20a2b7c35aea0ec3c99c8cddceadf087632',
    '9653d01865d4006644cb75f264e3147ac75402ee43c7918b872548cb47d2fa06',
    'f4cd2c0b17fa2b284641808e6b64822e0718c58e706c93e741cf3f229a457fef',
    '82c29071cd26b5c6a65b95c41b84d0181a0c40793052c74459feb052199c1ae7',
    '80885b4cb676098dfb6d409aa5d87763fe5b0af456e655f4751ccd74caa3b2e0',
    'ec54af21a8018d8d6534fe9fed54d567597fc35f30f4e4f296a779b5743b3d79',
    '5baa56db47064479896d7c1ad2f31c7fc12f2b8733607237bd1c4d6f1a6168e3',
    '2b705b3991112f46ae127877c3917f8b1534cd0d6345a132dcdc537390956220',
    '284a58d279199b107f2f3bd0053d4ccc6da6fa1073c6e729ac24512ddfdf4a03',
    'fe95ff8b06306c1f078b9fd2b63f0ff671e30e448b7887cdeca8e593ae5248fa',
    '2447bcf4bdd2f20b890229e89712061ad32e3d2bc8ad18fa7aaec5187c30496b',
    '4d200f8909a126ea0435e94b3555f0d20fd378a658a9561047d0a1aa5ac69935',
    '27f8fb24e5891f1b566af9bb47669de22861e14fa3f4e7c0c0d05ee8a7b5503d',
    'c6375678c2854b934c3c24c23c1fce6bb54370a76916a3f735686604674572a4'];
  ids text[];
  observed text[];
  signed_jobs bigint; signed_slots bigint; generations bigint;
  provider_sum bigint; target_sum bigint; signed_digest text;
  slot_cap constant integer := 22500;
  verified_receipts constant text := '0bbcc6ebf5f8ea01056e14ce1aa2d29a318c63a349206852c0dcc20408e95197';
  verified_provider constant bigint := 1362096;
  verified_target constant bigint := 1770924;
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
     OR (SELECT sum(slot_count) FROM arena_ops.approved_scopes WHERE scope_sha256=ANY(next_scopes))<>2160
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
    'EC009',
    'EC010',
    'EC011',
    'EC012',
    'EC013',
    'EC014',
    'EC015',
    'EC016',
    'EC017',
    'EC018',
    'EC019',
    'EC020',
    'EC021',
    'EC022',
    'EC023',
    'EC024',
    'EC025',
    'EC026',
    'EC027',
    'EC028',
    'EC029',
    'EC030',
    'EC031',
    'EC032',
    'EC033',
    'EC034',
    'EC035',
    'EC036',
    'EC037',
    'EC038',
    'EC039',
    'EC040',
    'EC041',
    'EC042',
    'EC043',
    'EC044',
    'EC045',
    'EC046',
    'EC047',
    'EC048',
    'EC049',
    'EC050',
    'EC051',
    'EC052',
    'EC053',
    'EC054',
    'EC055',
    'EC056',
    'EC057',
    'EC058',
    'EC059',
    'EC060',
    'EC061',
    'EC062',
    'EC063',
    'EC064',
    'EC065',
    'EC066',
    'EC067',
    'EC068',
    'EC069',
    'EC070',
    'EC071',
    'EC072',
    'EC073',
    'EC074',
    'EC075',
    'EC076',
    'EC077',
    'EC078',
    'EC079',
    'EC080',
    'EC081',
    'EC082',
    'EC083',
    'EC084',
    'EC085',
    'EC086',
    'EC087',
    'EC088',
    'EC089',
    'EC090',
    'EC091',
    'EC092',
    'EC093',
    'EC094',
    'EC095',
    'EC096',
    'EC097',
    'EC098',
    'EC099',
    'EC100',
    'EC101',
    'EC102',
    'EC103',
    'EC104',
    'EC105',
    'EC106',
    'EC107',
    'EC108',
    'EC109',
    'EC110',
    'EC111',
    'EC112',
    'EC113',
    'EC114',
    'EC115',
    'EC116',
    'EC117',
    'EC118',
    'EC119',
    'EC120',
    'EC121',
    'EC122',
    'EC123',
    'EC124',
    'EC125',
    'EC126',
    'EC127',
    'EC128',
    'EC129']);
  IF cardinality(observed)<>130
     OR (SELECT count(*) FROM arena_ops.priority_audit a JOIN arena_ops.approved_scopes s USING(scope_sha256)
         WHERE s.purpose LIKE label||'%')<>cardinality(prior_scopes)
     OR (SELECT count(DISTINCT scope_sha256) FROM arena_ops.priority_audit a
         JOIN arena_ops.approved_scopes s USING(scope_sha256)
         WHERE scope_sha256=ANY(prior_scopes) AND a.applied AND a.slot_count=s.slot_count
           AND a.changed_count=s.slot_count AND a.action_counts=jsonb_build_object('add',s.slot_count))<>cardinality(prior_scopes)
     OR (SELECT count(*) FROM public.collection_selected_slots WHERE batch_id=ANY(ids))<>440
     OR (SELECT count(*) FROM public.collection_selected_slots j JOIN public.collection_batches b USING(batch_id)
         WHERE j.batch_id=ANY(observed) AND j.work_rank=0 AND j.draw_cap=slot_cap
          AND j.slot BETWEEN 0 AND CASE WHEN left(b.scenario_ids->>0,5) IN ('EC000','EC001','EC002','EC003','EC004','EC005','EC006','EC007','EC008','EC009') THEN 19 ELSE 1 END)<>440
     OR EXISTS (SELECT FROM unnest(observed) t(bid) WHERE public.collection_evaluation_canary_complete_v1(bid) IS NOT TRUE)
     OR (SELECT count(*) FROM public.collection_jobs WHERE batch_id=ANY(ids))<>440
     OR (SELECT count(*) FROM public.collection_calls JOIN public.collection_jobs USING(job_id) WHERE batch_id=ANY(ids))<>440
     OR (SELECT count(*) FROM public.collection_vault_dispatches JOIN public.collection_jobs USING(job_id) WHERE batch_id=ANY(ids))<>440
     OR (SELECT count(*) FROM public.collection_call_receipts JOIN public.collection_jobs USING(job_id) WHERE batch_id=ANY(ids))<>440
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
     WHERE j.batch_id=ANY(observed) AND j.slot BETWEEN 0 AND CASE WHEN left(b.scenario_ids->>0,5) IN ('EC000','EC001','EC002','EC003','EC004','EC005','EC006','EC007','EC008','EC009') THEN 19 ELSE 1 END AND j.attempt=1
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
  IF signed_jobs<>440 OR signed_slots<>440 OR generations<>440
     OR signed_digest IS DISTINCT FROM verified_receipts
     OR provider_sum IS DISTINCT FROM verified_provider OR target_sum IS DISTINCT FROM verified_target
  THEN RAISE EXCEPTION 'EC signed evidence, bill or target differs'; END IF;
  UPDATE arena_ops.approved_scopes SET enabled=true WHERE scope_sha256=ANY(next_scopes) AND NOT enabled;
  IF (SELECT count(*) FROM arena_ops.approved_scopes WHERE purpose LIKE label||'%' AND enabled)<>cardinality(prior_scopes||next_scopes)
  THEN RAISE EXCEPTION 'EC new approval inventory differs'; END IF;
END $release$;
COMMIT;
