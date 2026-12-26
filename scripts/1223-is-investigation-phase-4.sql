-- Poet 882. Release only main remainders IS008 through IS127 slots 2 through 19.
-- Prior 400 original signed requests. Transport proof a3a2b1cd5d86e412d50f0f5d7c6d9ed9bf49c6aa9c50e9cf3285f27bcef70eab
-- Review 6e7b86296e66b60db810cf8ca066d6b118e1e65b582809d609d20a2c43713c25
-- No selection or funding change. Require separate current coverage before each window.
BEGIN;
SET LOCAL search_path=pg_catalog;
SET LOCAL lock_timeout='5s';
SET LOCAL statement_timeout='60s';
SELECT pg_advisory_xact_lock(hashtextextended('lab-arena-claim-control',0));
SELECT pg_advisory_xact_lock(hashtextextended('collection_refill:finney:71',0));
SELECT pg_advisory_xact_lock(hashtextextended('collection_claim:finney:71',0));

DO $release$
DECLARE
  label constant text := 'Muse IS (glimmer-investigation-value-2026-12-26) ';
  source_commit constant text := 'a22f1b81bdc05f22ff058d84d10708c0b0225475';
  opening constant text := 'f88091a50a3db30a5db3958792b5434b28dc605153b5ac3ac22c2416d9df87d3';
  model_id constant text := 'meta/muse-glimmer-1.5';
  caps constant jsonb := jsonb_build_object(model_id,22500);
  prior_scopes constant text[] := ARRAY[
    'f88091a50a3db30a5db3958792b5434b28dc605153b5ac3ac22c2416d9df87d3',
    '3a0ed28c70821ba9e37b488bca5c814271f18839cdb095e7ed71c7ae1b9a7333',
    '3e9cae81d0ffae681596eb6b43e633f81a88497bbd6468b073e3bb73541a8bae',
    '44edb1102d1acbc1098a90449a032184993a4c5667f9fced72fbe64817af2d99',
    'b747070e78097c1b95089c13250d342a40667f1cba2a4ebcbcedee630aae4c9e',
    'abf41badcf0efb2b6c5fcd092e244cd0b28b2e020e17389ed7c89e929884ab9d',
    '92b282e8fe21669f361ee33402c86ea06f929375f82269f3fef859900bc2b65a',
    'f57efbdfaaf1a85162bce558d94aa3f6d5d2449557467bfe03291a09d678f174',
    '81a30af4590a4b9f67f9e433b77973178c6500cce6b647ef4c9a058b34202eb5',
    '7a3fa2ad3e2af8aaf42cadf8584467f9801c98bf2be273eff1ff7754fc29055b',
    'a47c5eea32481bdd624dddf4ac5c3f5fcc65e8fc30c6259c6fb25eb9675de0bf',
    '9ec6a36f2f4443ce99405cf29550595d4706e59adeb1ca45f6ad5f5215575f7d',
    '0d82bfaee6486553c99aff2affb71b0e129e4e256e5588361cc467734898e50b',
    '8bbe98dc9eecbfadb3cd77ac99aa325272471244e33894fe61465225ae6808a6',
    '8bf544c2fac28763838579a89261073632dc1c6b8c7041fe4935e53f1e5f45e5',
    '32ea0914085b0df7f2a8705707efba5c5be018229ce313b3b04ceaa3145e9caf',
    'bd085b2107c5f94a0f90649a26a69006653f42f4b958c072ad339c7620d468f2',
    '7b0aa20bb6d19e7a534e668d5370ef84b23c1c2ae1d671d8bd284a1ffd130f58',
    'b528dc88e2ac6a098a2a6fd6c5d8b7bdf8c215a9b07598253dc56fa4ea732704',
    'cc40cded5e8b0b62184a9d78d9c54dbc50878a4c35d6b0f460b25377292c5957',
    'ddf1c14731b557707f7dad679015ff7bf336c617a85c3d999b6fa75b13e1a15c',
    '8ef205ccd2e11bfcf394c49a9e4c6f716c5b4a4181fb97b77f5afe74a85dcc0b',
    'e0ae181671642bbe3e16fdfd25442bc8778eaf8bf06eb8101349c2a5c66d63e1',
    '08b91309e37b8a147e6e6b019f3dcb9d830cc7dccde12ae648f20d62f1951c17',
    '5c59f008f643e25ae5890f634a930e2bb9c3202291ce9b22019cdc429038672c',
    '671d65433a6e4d62fa3b74b06205317b5815d010de99360627ea5a9f8f6de299',
    '9c63ed3e704c25b19939cbdda5e8ab79c044c11d57f49f3d7958f3629d2bffd6',
    'ba0a293cecccbce600d759e82f980b51799ad52eb17604ff2927b918b0663b17',
    'a54b4d365db2183cc518a81758c6b18152b54466c77a6d263756c3dd906808c1',
    'f35e4d30af0ad4bd4385dc22cddbecabe64c2fe22ef646064e79762254821db6',
    '9de54c42a1b5a949856e5467940a811e03cd879fe9cf1fc6f25176a65b93a66c',
    '6101c673f0082bb74afa9a7a90807a8c904362edb446daeff0966b20a32d2bdc',
    'deccebd7a9d8dbedc32436453555932be5df230e6c655b493eeb9064d49264ad',
    '2a771bfd570d7239157d9259dc7564bebe0c1a9dbbaba1240f7b696f9c7ae7e2',
    '5f9be136173684f49ab03c4ded927797981cde2cf40d9357b60ee8b894a6753a',
    '84dfdeb31f66e61a63c2aa5a643e7b61e5df3b480984738c216b120f57e1eed5',
    'ed7b5a47acc6f17544cd12253d08ccf8599a08f46ccd5a0bc43556da2d3a6197',
    '5603a7b211a8d3719665b61fb035684ab51d0597a82b042e25bc5b24eb58e5c0',
    'cdcfab6eaaef9117f7af48c50ea9e483ea770bdfce4e3ea6c7d62b8816c405dc',
    'c7f65bf6ed5c9def433af61c7fca47defee0e1b660643c917414ebdfa58fb9a7',
    '401296beab8ab1ee9051548d3ca0bc461d805bfa6fb6257ff45b38ab8162b9f7',
    'c8ee2a12a99bd34084d5b6a9386eaf71aa799e912b7c3bc4e65a06e58a4cc0f3',
    '4c4329956696024deac6f47eddd71931f1194fda9820b9f8db1bf4c0728f699d',
    'a2996ab18143e442121bbdb545ce70478ca758ab82011c1fb015090606c4b3f9',
    'd7915f27ca598a1baa45a90b5ec6274fe685d4151f16214224fcc8473078af02',
    '00f134ac4fd3767fba2ad775a27ef8fba045f4be99cff244d912675eee7f02da',
    'e4269becf0e607217327d75541a2eba5de91378ae76400d5fbf2442d00be88f7',
    '91abae77678bc9d9d0c56fc921ba551f4606fa14d2cdf14745176a577b0b1df8',
    '54ed3848e310d1e6f2ff37fcf9bada22fc31d248ed496b9f27cb2bf25dd2a34f',
    'bddb17a2a61306f4782dd481759e2a1c3945fb4d2f82cf686c817591e6412d25',
    '89906904ed79c5e9f485e98e1a20fa1e2971420b15b49c30751fb6418c1e77a0',
    '3cb28dfab39fd339b862f1eb717b713d0ff209cbfd00e114b5d508279cf630f5',
    '9549ca139ef292f8b0f498f8f8341080e4a1cf00130e8bb4ec47f2043667e7e2',
    'bcc4cccda89636177aafbff9e1689428353fb7194e4aeb3db6629fffb60d249b',
    '75c7af8e6ba0ceaf6c26843ba6c9c286ed1d43790838fe8eb81aada2c35eacbe',
    'f31866c2a5cbcbf85d05d35b98ca631749635f0e6a1dc20c583b27e6ffb73fe1',
    '88824f9691c46f930b79ead528979d78f31cc7e1abb2ed1a1a1c21ff9e3b931c',
    '0c6d145b39558c20d12df237d8d6c981ea4df49c754832e8e982e0a1930866f1',
    '806c89d4e2a2e7f8fc1d4d22371d1d278add5eb7b3b72630ea0670155b5df9dc',
    'c4d1ebba0ab3aba730243b4598822877a1befd2b2ddba05771aefac0728e64b9',
    '032208a04b59fd34d240e09bc814a1f58a546aebb1d570926bbd2bf670dda5c6',
    'c096b2bf8f6d87208f33581cfbae4bec063658779456f78c1387d47f2beea4d8',
    '54860b1536ab47dad3b6dd8cc8df4e0cc0c2feeefe799bbe8d0418d9f013fba0',
    '0a1df8b4da90a7ea657a8cbaa61d5838dae61c1d9260bf2dd28add643ef4e3a2',
    '7263118d8c4c558f8fb079ea60e30092bce0426fcd3d61dc5668c134971ade46',
    'c68077984d01528c5e0dd465565a44cc89be1655212716e1cb7a15a0870e309b',
    '7dfdd0e2a9c3df644d7bc3a022973504bfc63688ae7c3b91e03cfedfc7f19b35',
    '4396f1919158342ca7a172cdf355dc08a74b8691f00ea5d8e9e2440386df9468',
    '57deba962f27494fde845f0198b73bc4a9c9d29524b453e0a488fa67ec2513e6',
    '3c1a028f7191fba426a3d83021a3d554c1b54bb5966fcb734ee851fe3a844327',
    'a4ba2c35ff72befb8a4b7ef418945e8cfb49b2720e7fe903a1ac5fa35dfe4de5',
    'c33f77873c77f2202a2d6768f9cc4e324a5ae26292ceaf48939dba15819b4e5e',
    'af9498ee9d6173ee957d3f2dccd8597cd599c2764141dc5e48b8d282bf4ba727',
    'b8d3b5d24cb285d33a96a2a81627cacf352b14d9ebf39459c3d3faa5adb34ad8',
    '945f289173e411d9263670f09e7205b3b529e94e3de263718d26143565cf4bd0',
    '7994c4d9ce301e94d65c2374b3493aad9d3bc03a679ea6db0af3bf332c653bf6',
    '8c493489053bb41814cbf63fc7cf48a16bc5e44819106c30dc63c92e306606a8',
    '39627703de3619024972de5607350876f9e501e7bd414f07290371a7e07e7266',
    'c222235c2083175da31579af8632123880efb1e659aa89c4b67e53171cb2baf0',
    'a11477b94e484ff1965d8ed7edea62168adea8b086a401c8498a50be241a452f',
    '1ff136088ee204ec8912f089f7aa7ee1b369946f0beba6cd8f599ea764282e83',
    '5b72b8e6040d82b1453f223fa8f11b78d7aed17584245335c516c6ac55d38301',
    '2f5b98fba22e8787a0d1f6640c426d0ac402d99c3a8554a8618bfd753bc0f964',
    '556f4ec40018a61fdc2752d10cff12a95a94567e369e506e1df711475f9e5834',
    'e107388733566369e986b2af6838c46d184008577069f5f698c0ad0b32472ff5',
    'db69339c6a1f336ffda389cc976c8bbe5bfc43fc5ea67b45a6bdc6fca57fb7b7',
    '1dd126c1a59dadb0893e39a77cf96c69f6168d28e2c6dee5793050dc8fbba65d',
    '6700ce7ca8c81bb99c076865cc85fd7f49b3b85b08578d4b13db54dd69445340',
    'f22fcfe20032e0d60914c445165ae3d9d8e0e6686d6010680176055fcd6d8fae',
    '50f01f30f95cba9bdfe08d5699e05a8ff91504b9e4ceeee5e818199ab72bc423',
    'd42bed7a937d80eb2d23a451c3fb539fd278a351e49e6fe03b07cf37c417b098',
    '3c2c8cf9bd917b24d6a1420a976bb1c2d8c1aa96009af3cf4cf39e69a6dc5e1d',
    '994b11fe04364dab50218cb457f420e92043d54f1e5c2ce4ff823565f1efed9c',
    'dbafc3405db91c8544fd1223ea7234f727bf72bcc6d8125dbba92748cc478eea',
    '30d91d1ca0f3448266de282e4b8951ca79a3cfce2f337b1055445d74ddd46be1',
    'a7cf6bb22e6a41d8c27fd3ef0ac91d5597ec3a2ddc2f61c41064ff195c89ad8d',
    '8f6d779f651d30fd11703958b8ae31e2b13a79217c8846c1737f03d57a486e48',
    '20a4e5678c44c3a081bdd61e3c7209885f150a6b93efb1aa7ee0b27fc100d5bb',
    '5bee94741f942a32eecac25e32438a6022a146927a66f57a049089e94924a5a6',
    'a19ee388c22e026cd315fdab225a947401ad0344cb9c5e16041c86933742f7d9',
    '4cd7522c1b1fcf3d571c998f045766557b5b5a8567a2a7d92cdd64e30f5edb59',
    '7f7203e97a2ae4240f9e58f5e4ff6edadb8907e64267c9d912cae7499b58daeb',
    'f3099e81ec6a88cc35c11ef4af7e6e74ff9d869818db1e0e2babdf8385c4b47c',
    '018be03505a751c287ac337a310fef80be1ac99925afc3e8af285438c0c856c3',
    '6b2954ed513dfd1d293755a84eb24518c66326a6a488fff30f6be148163bd3a7',
    '214a6d5840c2667846687a25f523f62a101ec0fb87a02ca2281ea7fdb71d5c4d',
    '43b0b3c4212b512630601fc96d83cb148b485fdae14cdbe537404b0d90aa26c1',
    '2d9434775e95b3815a7085455474c672ad4f4e97cb55b0a79a2c79d23ad4a576',
    '1cc74544dfb8867c85b86e19363417126c0e0b0f798b0ba04207edb4be9ce439',
    '40da8f8ad730c1a40a1a43af1e90f96f0a196edceef58ffb59eb1a794904da78',
    '30b4e2ada331a9ae2c6f0e79402f20ffb5426f3b3649a921a3603d924024a0ee',
    '758cf360f689d20081c23f3ef1a1a50b986460bee6847df11dec810b23e20a45',
    '8323b4bf90d4470f527b877c2060973939d9b4b25c0cbee1e4195aa97ed308fb',
    'bf2494d41811ca1670d1c85b2bbbd92d20bf61497adabadce0258be7bbf6b4d9',
    '8061d813385aa9d0ece0687d21d052fa8932d05947bf2ff739b74565ce3fef66',
    '3c0b9be0abd18f5a31d11eda916bf121641ae0107ec0c5717fad65443ca20fc7',
    'e8b251ce4cb198dedffd00ba6af056f6f80ac58f53f4031d67892d984c43396a',
    '37a210cb0f1e0905912a3e034f684a259ac2c1affbb5e3bbf6d0d25623685a7b',
    '85c8acb7b13ff7698779376a1ba413bd5a2a513151327329b338701884aeb8a5',
    '35fc763db4c7c5c6b0c48662a63f6dae9fca84a369146f7a5feda2d501b4c213',
    'a4628289a7fc0e069bfc4867ee804b011c35af1593c543cbe4bdb114e17fdad0',
    'd51e5f5eb588588a3c356c453e090446606672b54942291202701df3c126b776',
    '25d32013723b88f193a8b75e72602a158d04443153c63904cb514f4bb1dbaa46',
    '8c920af467ffd6ff18edfe45b6b9173e11cfcf7e7284045b3b991b581eb75892',
    '097098c8613de871b28b1f481ff0554a4340d34c7044ad82a9425fa76bb2a6ed',
    '8f43d07c569b1b7ee0156ee9af6b2e35be58f4bf450e86015fbdc7115124433b',
    '5a00f6e2efb070a302517e0bb7732ec0229d08bd69d46ff767ce825d250fe909',
    '5753f3aec44ae26e8256ea9c3a339ff1b8a521e9d6b3f4aadbcc1023795d7257',
    '92e8f1ed351948429697e4e433d452ddd0d6ccd538faaa3f1d63885b431e79b6',
    '9b5e5c4c6fb0f264e149154b8381ebb7289ec70a21a6e3fda97db6974626f726',
    'c904bc0e17d1c4014b2040477e608493d08c019760e1892c2efcc30e4f1fb0a9',
    '831a389d22d686feee2e59651941fa90741043ed4d812168b1884b851d2f2211',
    'd5de4e2c82c77488244b1167f3dd757c69eb8b0e952e4a7d7147f38bf157fe9f',
    'd0f10dcf5a7e469be6fd9ff05b2e7781b5603deea5f3550c67d3b06904d2fef0',
    'e0fd4c62e0e72717899668f590eb870c179d596747c205ad0e087e4349cf9baf',
    'ca3c3be590f0423f74ba5003f575ebc99137d4be888725a886d2a0fd08c76eab'];
  next_scopes constant text[] := ARRAY[
    '962021998cd109da5d1d7acb8ee35b3ea9187e3d3277a2e7bad6a82eedbf76ff',
    '1f2022df30d0912e95a7127df19f90dc4c6f2d56c6d3f0a0de2ea8ed97f30c62',
    '9b330d1d398213ddf02ec6175d31473f2c3f04c2381e4e99d17e024a36426395',
    '4fcf6dfe3837ab39b76fdf6a94c02dffed6bca5bff74c0f923e08ea24aa3d3b8',
    'c9d59b8f98450525fe2fddaf743b6c491ad5e638ef556383c8cc67565f2c41c3',
    'ade1bf81b567a6b6bb2089f0a97fc6a9ea7c86ec63fcedfa49e4f3431af45b69',
    '26b355caf72597746449c5365eef7e0da07d62e49936a3482f56f5753223ff0a',
    '9df0a226ffab4cc087cc11504752d542c68d682e1e4b9b11538f398a8bf5b22d',
    '8fc79cdfd9597537ebaf90dd0284333a4f24a081cf52a87c582f66c9d6c8e191',
    'dc3fc494916c053dd02c4a9f5f6696da81ebbba2960d5ce9439f984e282e49f9',
    'a037981aac20488e53b6fd1dea50f5a69e3af8b2d561cf5f1a8ca0934657014c',
    '65b68b9caaf8ee3d7b3af20a8ce2dff2f3dc11a353b20317bf22b220c8332ce0',
    '83cf974efab04b54b39406a76dfb0bc398974c8efcf12ee54ffa8689d5901a9c',
    '40d0ef1d77e061e1ae1609ca8befb05681286aa4ba0089d6805b8b9b8b68e647',
    'aa5a8e6488d45c89916cef0a3454d9e31a91f1c63a7abc99b3032c848c06189a',
    'c7b995734b34b0610e73e8eb34487f5650aa502fc35235c6705ae4daa50ff52f',
    '7a76e2a6e5151b66e2d1c89a97bc70723171ef841605fc9220120b032e70ac28',
    '22e9179a62d93e5549503f2ded9eb28b31bde3cdd9ac718e66b8fb77922d2889',
    '73323b82f552965a369443f81ae8a4bef61acb5827512ec11ce83a26cc852b4a',
    '0d94b5092637696b4afae4c2fb0718a2cfc6d3bb3f92f099da11b0928b8f6a65',
    'da317698c2e9e254036cdca93a2d1a18271f6f26560c478928ec20da964ac9ee',
    'b4b4e90f720c3edeb89eb3ee71e93da3ffe2f0a4242b988b79fb7abf9bc83958',
    'd1159d4774635c290d6a1575f46afe06942cc976572f79f762c0f0810bc1108d',
    '1afacc193059cfdd92e9ea13fd3637ae2fcfb1ead6a8effdf2992fc172c1f1af',
    'eaaa15626783e585246ff32ee261ac8692db5024c79934468f8b5124796907bc',
    'b0d81aa3576b0ac07c7067e591e0d6c0aba789b4ac726a46ac97a2e09bde35ad',
    '3031fac36b0dff81eefe57184e6482d7603c52ae71fa2b19225fbd04dab361fa',
    'b5a643b02de27edbb3621fbee0226ad910824656ea3af26cb092954fafd06e53',
    '7d1baf894b2a597ae06fac8e76e2838e666a57f3e1944fa01dd30fbee1c807aa',
    '41690001c99f86dc0b5eb10d9132d5c0fd8853756312606df5b1b1724db9a5b5',
    'c706330d3e365e542476e86db9d6cbbadd5549ad232fcc23d4e8d70e23c2f6a8',
    'd204a6a34750111cf369b418931c6bf3e2c57bf776224b739c65632616a550a4',
    'ee9a49e24a5d324cac5fa8a645f92bd4d515c50769f37303b81365793fa3f85d',
    '5443b5a4068cf4db09b14bc528a0868a4acb319afbc6d23b24375d39c3fcc6e7',
    '545568316465fb1df485925b2faeef709f95ce9e273f8145b0aa1006e88712da',
    '0fd832d3b3a956eaffc6bb652abe81621f7786df40ab0d603783d0a4880d8b2c',
    '56b99a1be111adba1893bb5a1fda1edefe9d4186cda187098ca1fd5474cd6556',
    '2c93da4b0880b0510d323292f81b76f9029c16285bdc5daf47362a01db6c4bfd',
    '9401d593e2e9dffacfe4335c171ff4f0e0e0218988e88b4431072bf39d6211f3',
    '1dddae8c650f06ba062f8f4e9e66ff6b92261e601abbff0740a134cffe66f810',
    '78e895fbac7bddefe51a7238d5eb4ab525564e197080a3c49cd18b68264897f8',
    'a1229c44e8f1ef2a6d93a2ff90ef38f09f79c18a2469e2a8a144c7f9547b26fd',
    'e472e36f5fda8edf7e42bb54f4feba76cad922f8566bb47aff9c6c6ad745cad9',
    'b0038d3a157fd600f90ca2446170cf9bdff8f24bdd1233831f5d5741723b7c6d',
    '0db8865777486a0709eb9511a88784ef8630c63d44aecfa0d3cb649e00e2a10a',
    'ed73cfba61168ef3b372f2a70b40bac9daf5d3599fdd7a4cac589cd1aa84d04b',
    'de6acbf7af00c7d123d09052934381dca6b21e814d25c37ab6cbfe39a546161c',
    'b3a0fc3888dc911ea210b9e1306223104a9f5b5e6eec6684b2dd9b16aa528024',
    '9b554b0f3555cceafcb239c3a566888c433a4ec2fa65c982f9d0a11c8d7f06f5',
    '55f1750406c6ba2f84ebe5cf068053e87f848369b7d7e9fae055d47e436b3660',
    '05d953fe9f349fc97df70cea85c896902bf38185b95c3e5a116e2931ecca995a',
    'adbbca151b615c75278b2e61dd1b42f5d4f06a7b4a9aaa5b2da784dc08863b75',
    '41851f93896993576c089009d99cc6ec607caff21bae3f2842a78d87dd49839e',
    '1253fe7ee781ad8f99c1ddb298843e81f10681021e047c5d700dd876fd080f86',
    'dbff1109d94a4641deec32500b0a176f3130caa05b2b3c9d54ce54f5d5cb404d',
    '03116e74356a28ff7b39a1406e4a7233a8ec709bd452c63c7896d7a30033d37e',
    '93e4b46655359a11f40b20ebdbbd33494eeed2f290183eb9a8447afbc74ddfb4',
    'a4940a8fb30b7bec246463615f8d8384197517ccf10126bc0546eaf0256b7d86',
    '9226ee65b2d7111a1af744776fc88d47746c6fe4d810cd66b97f53708958e985',
    'ce42fd403de8f06efd37baeb1efb06882b7999feea562ba7a186eff11065818e',
    'b95034df0522f03f5555c30055149ba1d428fd7b3ae6cdc0d0ac81c7f75c2ecd',
    'e8ef053f526c5286292f8db71c4a0ab1aaf55e8514442456ae6b22386ce757d8',
    'e99b3b6adf7fd7d369cda4d948f8d00cf0613bf004ac5439105673f1f483f7e0',
    '68c280e6c8f20845ebbd06c16bad697e78d01f5335aad5a04a980fcac7f3538e',
    '06445b272402c9712a8fa120d373dac56dcea317a73c57b4677b23cc835b54db',
    '958f4abcde4f564a861156aed13376fff3659b2075c5ad25de040bb45c46cfd4',
    'd8a8c3708917b0fede47c0c29f1f2327e67ea88267235cc2590471479d90d6e2',
    '6bf6e716584018fd4ad3cb41d00eab5459e77fb153ae283bde61b86fae149dcf',
    '87c2eea438f5e269d76f33e5e570afb38ad503ee02d39b978c175538b6f0cfcc',
    'd50b7fcea8c2371bec1fdb71d19a69bedd018b572dfded22ebdd1b747c530b28',
    '818a1b42cf3de3275908a313205e5fd25ffb5cf3731efd1769860c34446e7743',
    'be5dfe5df32fe6e2f7a4e915f92c5094aac1b85c324d8993074b8dbd8e9607d6',
    '66540b535ca5ecd83b1e05080d6b377bfd230c32b737d4254437aaeaba259848',
    '7af695893c51f1cffd6e644daae0f83da610d141f9b7c5ef1231c7eff387cba9',
    'cecb03d4decc894d82067f8c8f67eb6fbc682e4ea247182efc029eb467d0d725',
    '9def26d8b2b41f56d7ec62d54927a0d1961f0e19629ebd32ffd2fa25b16d19a3',
    '91be93416e9870080789b97aa311b4ba6ba746910b2a679da405c166824422b7',
    '4213526506c9e2191e4b371307472cea47de6b79fd2b7d1ef76c8917bab2c876',
    'f8d39abb64e347be40c4d97c69de562a9417d5acf4e323dd0a8f1211edfb18a1',
    'e1e4e23543abe04f41c75149342a30d57434d9e7604f0b95f4babd3b2d5d068e',
    'ff3dee6dfa4a93435e48042328fbb47d09d53b093e9f116cc7fc299356e07f8d',
    '8d1438eec72e12de8c95a1bfa1f238edbb20babe863b051b0554d79d3178519e',
    '1ed3770998f587ff2c55008605c2703067d24a589514f1395167782c409a4e7b',
    '3d205d6d947baa674ad853237e47586cf93b94bb6585d6c23d40b1f30d3a6fba',
    'b1f7c49716efd9f03ae1d2d9a18189ea1f9cbc98c73ca3fcefb526c08356fda9',
    '2cee3f82523ac355c75938d8205ddd8297b91819bd2345bfb933c6dbd70fa490',
    '34ee4f4e717cec23a43b59b08c0ad0e82672c42a056fcd7e6b2698dd5b3c46c2',
    '4295e28ebf4f2550ac988726b627dc492edca38a45aaa1df636c6fdbe4152b0d',
    'cc75bd3397bd57add0062266f7d59e5167267ed8eb303199fa2ead107565086b',
    'ef1db831cec32e14dbc3dfe489d630a9af9bdc02eaf2bdb797db301e15c87c7c',
    'c9165d8674ae9ad2eb5ffc8a67af0b6ac3f18a4d486a8478b08584474f6b0d4a',
    '59370cba26718141159541cc271311d9fea8e525b84aeb3bb2362d9af0517e63',
    '66ed48194d9fb72f63b7f63edc8c416d8ca4270b3b6c1eb9964e9d3caa6ad4a6',
    '7e2bd05369c5d1b22c8d11d2b8207da0034599f7f5bc02682b28120b88407fb3',
    '02fed194785700b74abcf0e57fa3459face465b6992a4d07082e05722fb311b5',
    'a5b32ae47cad784f81a19bf1f06aba1173d3014de72b7be28d2cf4c8fa8ddfb7',
    '89d0e2c8d5dc4d4c59be8687b0598ebbce644718a9a2625d396883e72c408fe0',
    '7c195d96b599eb7c17530301eb80c3789fd05fee198d24707f93c1a4db41b72c',
    'f8d8163c021072c5119f13be5ed42ddb6be9ca68c8c4642bc076a248bf1fba6d',
    '6e8a12e6ac7515189042249aa7110034e965aadad84b0ff49848741429be7b31',
    '023dbd9f6a22d46c9330c4caeecba86f56c74a2ad1d4a402e8799699b36d8c96',
    '88ad1c3b8de5c91bb9128c68baad86316b7eccf33ade795d2343907e594b7475',
    '37963643786471dc936288f31141f45f6bcfa4b249827f55ac6eada4af8dee34',
    '40915d28850bba1776ea2d7782b48377a9f6a128da7102b4ccbaae2dc8ae8e00',
    '6a5ce300ecfafec79569eaa24eaf07603f6d378f3af0cfc93877cae6ada864de',
    '4f16150b30a4de85302887bc3fb9897bb1d81542b1670aa796a4f9935e17e7d0',
    'c7841da1ee61aa64077139e21703f38ed2e6770b8b74142086967205f155808e',
    '2463bcc7856b1f9e26933af98dcdc65266ee14a53dc98dfec531fcd910fedcec',
    '0865fe219bd20098e96968f418b30c085fcb737b85542429e1794ce47a2575f6',
    '30802d9e95f18af57fb33f715974580bf5688108e1701fd2fb32ce6385170229',
    '0c8729d9d1bd948b2bfc12d5b199ee89f6c99eb1214666e5324b3161e1a88121',
    '0e0640a12685ea245b62bd6909fdcd4f3d7cb24fe08e28c7d93598bc0aed0286',
    '21371b26e4a94e1ed4dc266895abe8d5dbcc07e9a098049311018fd3525f228f',
    '815bbefd6d49904dcb6eb3cd5a379abd722d1b91fbbbb6489df51f153b6babca',
    '819102ddc9d209b3c669235a056c411ff9703ed31d723408dae7b12579f51a44',
    'e13c8b9cd6f7eae01ee7d74ccec53859c367d0b17d09635b419e26cd9b289f9e',
    '3a8de4600df39e703ec8f235c138e5314e4dd741c95119e8f8eb83e0c864b690',
    'ec2fc8bbcffdd483886f468f8f1ca9b8d325b0f47a79786f72ef08a3ab4c6b6f',
    '41e8afb0f184bb1ec24f3d0b9586274b9b34032fd9f61c5455e606498791584a',
    '56657f7b244af042ffc8f5f910a78f44b718901ce742a23cb5d063b70b1f3f46'];
  ids text[];
  observed text[];
  signed_jobs bigint; signed_slots bigint; generations bigint;
  provider_sum bigint; target_sum bigint; signed_digest text;
  slot_cap constant integer := 22500;
  verified_receipts constant text := '1b20b355d6ce8db118589b55d8306a12caea2060f885844f4d041c20963649d9';
  verified_provider constant bigint := 1183696;
  verified_target constant bigint := 1538981;
  scope_pin text;
  batches_pin text;
BEGIN
  PERFORM 1 FROM arena_ops.approved_scopes WHERE purpose LIKE label||'%'
      ORDER BY scope_sha256 FOR UPDATE;
  SELECT encode(sha256(convert_to(string_agg(
      split_part(purpose,' ',4)||':'||split_part(purpose,' ',5)||':'||scope_sha256||':'||
      slot_count::text||':'||max_spend_microusd::text,'|' ORDER BY purpose COLLATE "C"),'UTF8')),'hex')
    INTO scope_pin FROM arena_ops.approved_scopes WHERE purpose LIKE label||'%';
  IF scope_pin IS DISTINCT FROM '7d89b1bb8ba9735e0a599448ce7e3411431ce76674d11915e44c1a808a1b983a'
     OR NOT EXISTS (SELECT FROM arena_ops.approved_scopes WHERE scope_sha256=opening
                    AND enabled AND purpose=label||'IS000 canary' AND slot_count=2 AND max_spend_microusd=45000)
     OR EXISTS (SELECT FROM arena_ops.approved_scopes WHERE purpose LIKE label||'%'
                AND (enabled AND scope_sha256<>ALL(prior_scopes||next_scopes) OR purpose !~ ' IS[0-9]{3} (canary|held)$'))
  THEN RAISE EXCEPTION 'IS approval inventory differs'; END IF;

  IF (SELECT count(*) FROM arena_ops.approved_scopes WHERE scope_sha256=ANY(prior_scopes) AND enabled)<>cardinality(prior_scopes)
     OR (SELECT count(*) FROM arena_ops.approved_scopes WHERE scope_sha256=ANY(next_scopes) AND enabled) NOT IN (0,cardinality(next_scopes))
     OR (SELECT sum(slot_count) FROM arena_ops.approved_scopes WHERE scope_sha256=ANY(next_scopes))<>2160
     OR (SELECT count(*) FROM arena_ops.approved_scopes WHERE purpose LIKE label||'%' AND scope_sha256=ANY(next_scopes))<>cardinality(next_scopes)
  THEN RAISE EXCEPTION 'IS phase differs'; END IF;

  WITH registered AS (
    SELECT b.*,left(b.scenario_ids->>0,5) AS prefix
    FROM public.collection_batches b JOIN public.collection_evaluation_rosters r USING(batch_id)
    WHERE b.scenario_ids->>0 ~ '^IS[0-9]{3}-s1$'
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
  IF batches_pin IS DISTINCT FROM '8fac60636f39a7d1060402d4c0a3bf4029cb8c454ce4582a95bd622e464c05fc'
     OR (SELECT count(*) FROM public.collection_batches WHERE scenario_ids->>0 ~ '^IS[0-9]{3}-s1$')<>128
     OR NOT EXISTS (SELECT FROM pg_constraint WHERE conrelid='public.collection_jobs'::regclass
                    AND conname='collection_synthetic_key_scope' AND contype='c' AND convalidated)
     OR NOT EXISTS (SELECT FROM public.collection_selected_slots)
     OR EXISTS (SELECT FROM public.collection_standing_route_slots
                WHERE source_batch=ANY(ids) OR successor_batch=ANY(ids))
  THEN RAISE EXCEPTION 'IS roster or transfer differs'; END IF;

  SELECT array_agg(batch_id) INTO observed FROM public.collection_batches
   WHERE batch_id=ANY(ids) AND left(scenario_ids->>0,5) COLLATE "C" < 'IS128';
  IF cardinality(observed) IS DISTINCT FROM 128
     OR (SELECT count(*) FROM arena_ops.priority_audit a JOIN arena_ops.approved_scopes s USING(scope_sha256)
         WHERE s.purpose LIKE label||'%')<>cardinality(prior_scopes)
     OR (SELECT count(DISTINCT scope_sha256) FROM arena_ops.priority_audit a
         JOIN arena_ops.approved_scopes s USING(scope_sha256)
         WHERE scope_sha256=ANY(prior_scopes) AND a.applied AND a.slot_count=s.slot_count
           AND a.changed_count=s.slot_count AND a.action_counts=jsonb_build_object('add',s.slot_count))<>cardinality(prior_scopes)
     OR (SELECT count(*) FROM public.collection_selected_slots WHERE batch_id=ANY(ids))<>400
     OR (SELECT count(*) FROM public.collection_selected_slots j JOIN public.collection_batches b USING(batch_id)
         WHERE j.batch_id=ANY(observed) AND j.work_rank=0 AND j.draw_cap=slot_cap
          AND j.slot BETWEEN 0 AND CASE WHEN left(b.scenario_ids->>0,5) COLLATE "C" < 'IS008' THEN 19 ELSE 1 END)<>400
     OR EXISTS (SELECT FROM unnest(observed) t(bid) WHERE public.collection_evaluation_canary_complete_v1(bid) IS NOT TRUE)
     OR (SELECT count(*) FROM public.collection_jobs WHERE batch_id=ANY(ids))<>400
     OR (SELECT count(*) FROM public.collection_calls JOIN public.collection_jobs USING(job_id) WHERE batch_id=ANY(ids))<>400
     OR (SELECT count(*) FROM public.collection_vault_dispatches JOIN public.collection_jobs USING(job_id) WHERE batch_id=ANY(ids))<>400
     OR (SELECT count(*) FROM public.collection_call_receipts JOIN public.collection_jobs USING(job_id) WHERE batch_id=ANY(ids))<>400
  THEN RAISE EXCEPTION 'IS requires only the approved original activity'; END IF;

    SELECT count(DISTINCT j.job_id),count(DISTINCT (j.batch_id,j.slot)),count(DISTINCT bill.provider_id),
           sum(bill.cost_microusd),sum(j.price_microusd),
           encode(sha256(convert_to(string_agg(encode(sha256(convert_to(d.receipt::text,'UTF8')),'hex'),
                    ',' ORDER BY j.batch_id COLLATE "C",j.slot),'UTF8')),'hex')
      INTO signed_jobs,signed_slots,generations,provider_sum,target_sum,signed_digest
      FROM public.collection_jobs j JOIN public.collection_batches b USING(batch_id)
      JOIN public.collection_calls c USING(job_id)
      JOIN public.collection_vault_dispatches d USING(job_id,request_id)
      JOIN public.collection_call_receipts bill USING(job_id,request_id)
     WHERE j.batch_id=ANY(observed) AND j.slot BETWEEN 0 AND CASE WHEN left(b.scenario_ids->>0,5) COLLATE "C" < 'IS008' THEN 19 ELSE 1 END AND j.attempt=1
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
  IF signed_jobs<>400 OR signed_slots<>400 OR generations<>400
     OR signed_digest IS DISTINCT FROM verified_receipts
     OR provider_sum IS DISTINCT FROM verified_provider OR target_sum IS DISTINCT FROM verified_target
  THEN RAISE EXCEPTION 'IS signed evidence, bill or target differs'; END IF;
  UPDATE arena_ops.approved_scopes SET enabled=true WHERE scope_sha256=ANY(next_scopes) AND NOT enabled;
  IF (SELECT count(*) FROM arena_ops.approved_scopes WHERE purpose LIKE label||'%' AND enabled)<>cardinality(prior_scopes||next_scopes)
  THEN RAISE EXCEPTION 'IS new approval inventory differs'; END IF;
END $release$;
COMMIT;
