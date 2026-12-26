-- Poet 908. After 312 signed, independently reviewed results, enable only 1728 original draws.
-- Private evidence verification SHA256 7f386fa5039f2ba9725ae3e56b9f5b3bc9e039ae04ff5e009c6a3879a2731029
-- No selection, funding change, claim, new draw or cross-study approval.
BEGIN;
SET LOCAL search_path=pg_catalog;
SET LOCAL lock_timeout='5s';
SET LOCAL statement_timeout='60s';
SELECT pg_advisory_xact_lock(hashtextextended('lab-arena-claim-control',0));
SELECT pg_advisory_xact_lock(hashtextextended('collection_refill:finney:71',0));
SELECT pg_advisory_xact_lock(hashtextextended('collection_claim:finney:71',0));

DO $opening$
DECLARE
  study constant text := 'Muse PC (glimmer-priority-carry-2026-12-26) ';
  previous constant text[] := ARRAY[
    'eec9319a8795de843d447712cff0a1961d77d1b5bd825dd5550dd7b36729f46f',
    '7257e4c70a3a7265ee9401004b9d51a7b3b0d2ce607cc2d0dc813ee60ae987b2',
    '447e2ea7c99dab36e7d7a58876d84aad6b20db841a1cfdae4dfbe09bcf782c3e',
    'cf436aaa941c3cc588c985d6018b4e45e5472eeb257fe79beeb9f9807ede4d1b',
    'd5694741e1f64e6ed1eb71be7fe2d6edf5d405592813a5ef49d5cef7931c5ffe',
    '2f7b6aa8a1c8861455a3b5b38ab0d0ed985759b08b3e8c5aa26f9a9564796e37',
    '4d1963ab10dda394d07ba9ff7584d799beed434716a1375f6533f62ca3b0d24d',
    '6c4ff8940d211c857b7e3b53f63c83fd6f8ce37d47e8dc38a6e50553e4958bb4',
    '2cc853ebfe8b69d789c80a7d850f1ff0224747e30d78256bffeb42c9896f7c3b',
    'c5d09a904547cfb8656c2b06d03f0c693020a8362dd32d37650c5c97c85b50ea',
    'b80a98763e8226ef99411d4425ce5348762cdc45f0f357d06617e9316637e053',
    '2b394f7b6a55f69ad97fda82b55118fc7c9c8f7533199e89120639f08a753c64',
    '8a098c74835bffcbf4327a0e26e2105c90ed7d2444550dff9dac7726c14cfac2',
    '4b9a14ce194b49de4da0aa2879873180e5dd4eaa918509999b29f024d917e234',
    'f782e1b13e4886155a61b3f1196bbf4a6428882b3a1c30b5420a166b7e614ae4',
    '599cb83ced25c424b02af6a7850ca344974de37c88c9556803cf994dec5381c1',
    '420c1312dceff53766fac85fb27a4c8be651bfbb877d55f5fd43da2bce8d7fd9',
    '6b8303c924a612a6ff92cf908729f914cd750aa98b3ae5a4961422cb754de5ee',
    '53f7a4c4212684ccfa40d249bee513ed4c7761f6ecf876b1726ccb44edfb16b4',
    'e3813cc3fdb7011a3e2958c343c0e25ddb6ca61f03faa887cfd4a45fe6f4f79d',
    'd2ae8b000cf283585af329402495a093adefc3abbc4edc640847a0d4e2c56bce',
    'fd9ce75e91dd6f8f285f7f562d47abf82e02c81101ee70b5de678986bedca1a9',
    '8835da51a5491f549430377b21bafed3a4d59758288278c1ab5910c9d9e48483',
    'f5282b60428e5ca3cd3908b706e723fcfe3b0527ec664f246be89e97f7cc22d1',
    '133c7d490d176e429d24d08c9355cd57a6c3e97dfc9c5866560f366e45a3365d',
    '14b66997602bdc26b77f7cfc7af9e76ce54ce090e36753856c3ddc0d0e32fc2a',
    '816257332d368320db50e79b002474c89345438e8cdd6fa229b526a84b134fa8',
    '2648acea8c805a4d37c8e9881c265cd265efaf65f65d646dbb2ded4e884d77f7',
    '5a36cc5652b200de11b49ac019a2d587c6592e734f6de56f69f97cee81318310',
    '745c94f0dd375f15d975fd228e55a3edfcea26cf4769af5ff44e139b9a78e715',
    'a1d30ed198683a19c7c2d2266ad6b75550df222599274515f9f2e196cc9c2d82',
    '5d8bcff21bb42aeffe9a10f86907d5b69bea74dca916ca845088f6c5daf93ec0',
    '8a7378f6ea92ed4c3111cd0f58c806081201204aa9f0e7cf23f336ec7f9daa83',
    '9b8208605972ed1c3ff4d178945b55d45e8cb08ad079c3d2351318fd76b2c519',
    '1d30e2ec56d5227a832b622bc494131237d0ed406e36e01553698b9c020b070d',
    '9ff4f9999cd67bca96778ccfb8cb828b106ea19dcef3d2aa32f94a64e43954f2',
    'b23892e242f6ed0b88d9c88bb932746f7e7e11c94afaace1e31218e0addb6c94',
    '66754b2398961fcefbfb9fa7090724b8109896c838ee324748bc14f6b76f071a',
    '45cc4f35dfa6d69071c1c738eaf9b5e6da7a1dcab29d32173665831ae0b1b20b',
    '01b9aed7bb3b01b72bc40a85d0e7f831cdd1b75f191627abcdeec2598adce5ab',
    '49e0ba03c13bf37252f91d2627305faa9988377439308d27d9cab143a060ebbc',
    '189bf8f7af7d6ebc3812d49509a170ab00ae2cc930f12043a8c6c6bbdf38ab66',
    'a7dce426e33daa73df7b9a552f75e705d2dcbefbb9fc9783ffa4975444583b70',
    'd114164e7b56637e04ec7239afaf629d37c16541429d1113b6c597d21d6d4892',
    '81865be525583c9fb359834dbde7241392aee17a10d3973266526f394130a4c8',
    '1ad5a93fe65c4d2400a5392c7c68e8cb0ad7fcf14c9977b8b35669c755b9438c',
    'd0560aba68c4de31da1268e2301b76bc55813d6c8482dc15cbe1315d0647f003',
    'ddeb3909a57b81338ea677e073e7ee93e10c80339b4e923089f7eed403671c56',
    'f0d24901acdca020936fd6b5b06ae41c58119bd539c86c05560b4171c73535ab',
    '544539a83892d0d9d6fc45345d4c7d6d5ff90c6a971edc3291571b5ea9e80d96',
    '84289699499921cd4f9bd6b79666d33b7b2ac2e77eb350506d5ac770406f5d45',
    '9ec796e24d152e470ddb44510fbc7e47ba0a264341528e4bab9577a97e3b153a',
    '8ec20d9a47a4452f38754b51421fa02bea649901822a79716da14e3d5b4cf90c',
    'f5c8fb09215f16a7c0bafcda863171736e95caeb3b4b249f393ac0221e0201ab',
    'fcdde373b3143e53ef92a92656b1323a26d2d9ba6c83afe6d6b9d175edc4592d',
    '37c9d00fc929ea9e9db8a158dc4a862ed7dab72e8125fef53b4cfebc70e82e2a',
    '877c97ed2e6e0014b235eab123178f03baf2010914e7fd25ad5c123ea7916291',
    'af3c224cebe24dca868788d8ea804774ae0ce04641c9c0e0e2c3c507cbfd9ec2',
    'f2f76f1920a66c49bc012ceeb22b35379d23edc9ac8c96d8e96bbf629ff5655d',
    '38e1c8071d1a2eaab01edf4e1786c6bfb6b00cd7f796c4b0432f86c6bafc656e',
    '7ec384c3df0e8516fcec7c80d54a7a88540acc8ff9cf6227d78a4b7762b55288',
    '3ffdaabc7eacafbe816f233e8bcf994064791e4910333d0d032040018ae7f6d4',
    'b58abcf224775478a2863b30e03436e1834868baa12a63c04fe0a2bf50b57580',
    '76beea35e81a4ff1a1337a91fd9f2200f1e1fcbc13aa15bbcdfdd38d4c9eb628',
    'a9f125d16b4c82f63df474a13b4d06db68d57e64fec532add527ba6c16db5ddf',
    '1b73563c2e6d9548d6083d2dd785977b4a7914b9f0eb68ce607a8a23f14178c1',
    'bdc2ef09114ce8779a7975e09fad4b83d3de1b235aa0dfaf88f820f23850c488',
    'd30c23bcdaed6975dce657ce34a2c6373d6635bce35f116e777ba34460699363',
    'a45922675f34c00abb894cd5b9011c57bad915d28020b005152e1d7549f02467',
    '205548a27c16bfbbc978282acab41651b0304b510af0ca7f452bc3ab8d8a6cec',
    'e2d353d6f6488a13b979065d28bdffbbd3ec92a0579c6b22d4ca9097af1b012d',
    'a3c40c19d005f0d448174462f730058fd2a1ae060cb91e03c527853c6e2a021a',
    'fbe1a1cee4694668ba33f3b76d3d794bcceeda323a31381cf93cc121986093bf',
    '42e62f51f9c1542c7315fe3365a89eac755a797368fc982d2fe7ea4023d62599',
    '5126067c8ea00aeace885ba067dd0e45eb456489a80054d7ba8f1e885f8d4091',
    'e23344a7fda6c8d7c1bc83e537e98654e65ac1f4ca720bc28820c3eb785ac426',
    'ed89aec31181d02b8aecb89e56f26570280b5611c33dc87107357e35a5d7bdbf',
    '1960c4dddf5b8b2f465507e87f56c7f4655575fb0be351f7925bbb5b9bae7b7c',
    '79fc83c92fca19579690677b726c60bcf7c9f8f177322fa0aa8fb5d71326639f',
    '4e89709fc6765efc474cd25443731cb3535e44456af3cd1131d68812f73df95e',
    '509b94dd7fc7743379390002fe86d9dfeea1aadb302524f81638a303489695ba',
    '986602339b42982222f71438b242fca326437353033cdcddc6e45c4fb46d2c46',
    '4c51b14a3097a102f97258d5742b6e6b82852c773338bae19c378dfddc044917',
    'bc3ef51576c23724ab0d9104dc631066eeb40d19e00c98ae9b0af8f363aa4bd7',
    'ffee9714440231487fcb012675aac5a9d047467d6ad1fdcf3294eb42256111e9',
    'fa71153539055cdb84a5826774ba29e4c04604b90cf2f49a9b2ac7fc6536ff9b',
    '9665e820c640baee39f7f00d7e9b3a01af7ed0c95febddebb0397254c3f562c0',
    '82ef990591fe41e505a2fa7b5a5c32a327e98a661780fedaa77df571a8c565f8',
    '6cce00b5c2105a85b4358bafab49f7dbb7459bb5649086123c6ec73fc8cf4960',
    'cc2506b3caac6b4136f85bda8169781d9bd4a04e3b911f4fbece123761e42348',
    '230283e65403cfdb138ecab4f3e70e3353ee374b374329a337a3f3b2634aa488',
    'fe6b6a771e9c73265ebb02bf937bb64cc19c478c146effd4ccd8425ae8dfdad7',
    'f1f05ab0b6a64219548d777708f49e677874beff3e643bc0164d399c40e27ef8',
    '1fff002c16c60f3bb366adeb0fa134077366b0decab1e38c51305bbd65a36bfb',
    'abd067fc847cbaf9e581c5bf7e69b8b6bf8346b4d65b8651f1ed1f8278331e6d',
    '2f121ac0a2154c31120cb13f8a8435041fa597b61770ffd9e4e65186782b0784',
    '73c1367db69376b79c5ee802fa53aab9a96daecb3c1f968a5ab928cc97000300',
    '9b15589bb650b714cc6a4ddcc90fb9280dd016e501b6351e7d5872231546b802',
    'e2d8121bac7e861d4de4139a88c34a1df3f4e877f8fee99f37ea30a188d204a8',
    '4af2482f1879a3e99fbc79858cb420566d2e39f2d072561bacd7e6fa6512c7c2',
    '351dae1a4275d6575a459296c7bffbada1e9f0706e61c08e72c4343b8b8d6b8a',
    '585ed0c9956d566ae8e42364206a351cf132ba245467aa4527596662dee2680b',
    '261614fe5fbd7d84722bf5a3dc0ebdae02a25535a29b99139211692ec23f759b',
    '5086cb92247f9aa64ec11899702dda79ea7a748fa5c3433ce6764a82b9072b03',
    '1c49e9442737f23f9f6d52c881aca02a74fc77da5c694257ce61651b147f7f79',
    '0d0f556f38ce3f4807a004b43e62facc21c02f49ed7be599c5a377583d1c366d',
    'c16aee77a7e59050d0506a4a1d3db9a19e712e32770aec13fdec1f8418f4065a',
    '0100d233386cf66387f3e271cb56997955629c77daf23edcf8511c8238aba58d'];
  next_scopes constant text[] := ARRAY[
    'e7bf27333f1a4c740c34afc9904b25e30acadde9c74359dbed1e81632b60e8f3',
    '37f45e3acf386fd2cf6a9f78a17fe771cb25efc6733e5101dbefa5e5768bfd47',
    '8d7adb792b991525e03ad25d93feb95d037ac56651a8c3b824456548d474965f',
    '2cfe5667b907edfa4c9d2d16b99879def13c5f2e5124682c9733464c3eb3a005',
    'd9fcffe51095cca39ab577d3d97dcbaf24ae2bf5ff105de8012c2d27c6dacf87',
    '3d16f2819d9c212826902ac1498c65254386452b7dee4bd9ef19556ef9003fec',
    '9f4b5a95feed0b8e82480dbca9108d005bd71663ca2f278877d2e5f49448cfcb',
    'd24e75d624a888b55d2551bb43450b524fdf7c1fe4e5b5de4314975e4c28323c',
    '0d472e6d9024548c14cc81698a865268ba87250ac6f5945123984fe3da4f0f3f',
    'cb259d2f8c32463d8a33c9cb876be17d381a61d20c8c041c0a252fce47ccaf76',
    '6be1a35371475b5196ec78e63c46899fc031b0e93cef9be39de3985772272c9f',
    'a3f5c517a0e0f3e03a6b2551e6a651975bd5faac9a76877cf06b81383e8596a6',
    '3c286f7ec83b65fc24b7367c819f69f771914612c9b1c41feb551b5762f5a53c',
    '93984cf25566d17f122252a95dec10388dea4707954a6a318a57ac8ee3f63560',
    'bbcd2c15b01407b4b6e9e5645de9f0961df50a978842fa59b3a4a3275d14ca79',
    'cf9b26c922c63802e74bdc91506cd07d7d55c2d67284f2b9561b7834c9d898e5',
    'c84f715fd22fa2965ed09c55df41e93a5f1621652484be5f70a896cebca1f047',
    '9a6bffae5b3115dace5ef151b06975fff4274cd57261fe534fbc7b06638595ad',
    'f83164211a25ba605242df2ea810089c3983aa1c7b8187e4807eb9ccfb7c0c37',
    '58c8482636ca019696f3de6ffe7ad33b83a1ea564cb394590fadfaca2fcd9d6c',
    '126888516c46676bf3f1cb3dcccd4ce7dfc3d4623f27b79e33ed04e8a4f862fe',
    '6689ea0181ada02f1a9e8ec6aca1de2389bf72bb6f8d4fdd0ee9511ee3c69f92',
    '43d640fcfa1ce672dc6ce497b659334915ddfc99c2b5c58854f7eb46c736faf4',
    '1ca0d3799a1c786d7fb92bc3ed554aa301afb7d058ef18910aa328e1011607f4',
    '5e40df63d075d03dfd349f9ed8e7f0030c414a38484dd1bee1dab40f1b6fbc98',
    '27f4ad40ada92c6f167765fb15e1ded6ad2db2cdeedf2be86f5312c94a92cf37',
    'fb7cc9aeecfabc15dc80bc301631dd0a2e6647becc9e15ab59c3603a24acf495',
    '1104eb88f99f299c9c272d7bd9effd03e1384b60de883cf714e21d643f066789',
    '426ccb7a3417e33de134b1f7d748646a03e81a57281aae3fe7b2cc5b8d17b17f',
    '6d17494904c3376b01b8b013f4301b91527de0d8d2c4ea6048f34632e3953f1a',
    '4c90b21e82a808ca29bb06f4550c649fb57bed643e96aca28e2666bf493fb643',
    'd81b883e73a438e6f96eccf72bcd8a8c952a856f016850fad312b5299986f9e0',
    '46fae4d4e985979bfc931bcd1f36b8d8d75c27dd0e01adc93b25bc2440230515',
    'bc4328bf07b20c09e5805de457ad7e97e96e4ed397b0ea7463bf1ffe9337c04c',
    '598aeb0952f169693d5ea531d5c154552d3728a8e6afdea308ffb9f44dcfc178',
    'afbf8bf7529b9be8cf3d88757bcc5495092db6a1c2d9328e02b5ad131f1fa7c8',
    '20d03bd992b2b03f538e23cca2775012ad6d9fae1245a6b1a59dbd0d7e77f8a5',
    'c9caf1ad7f483f857a62efaec8dd653ea117b1c4b8860c247306eedf36e1b460',
    '11a36488a4fb924e1393b7246a2a8184e12e94de0b9db88b8a3aa17bbdf3c58a',
    'c1a99e71f17684f8da0cf8fd0d9a1bc7cd38197211e9f55152783b2f7c300348',
    '66d1401d2d839b120106c510501627b936185c85de95a904eecb1f051851f78d',
    'eeabeb56bcd9fd5b6c4bd8cf73d98bc1d8f4a034cf42a0b024871ef32956b114',
    '4c15261de9c845078c5385cb04cb3af55ee72c6134ba05cfcf8f103eaa3609f7',
    'a0b6cd706b5b21926d4aadc67e4e26356e6e26fdefd6e02feba72325f6c37874',
    '6ed471df4ad6485539887795ca3ffcd8c13a5c47f679f94ef92c026d66a19479',
    'dc34f1d00419ff2a6a76eb01cc9218d64220f837745835512803484cdb86a283',
    '2c4ed6720c36b6069097cc4a06c64578eb1105d988d6c33d497fb82564d52005',
    'ca8c98548a0d0dcb1c8937971fa8d44b84e166965fb4cfb39047c3c891c1b58d',
    'ef3d97f70a35a92f2b2df8cd53097c7092689793d937aab9d3deab8f77f4814f',
    'c54185f01c8d63a29230b0d2deac5c3e301206664c1f8094c53fca880994123c',
    'd588ff31f52c1a569bf13a9b3a5d1f3ea985b5daa4ee10473e25fc3f6ea7d892',
    '55ae7ccddc881938a1a46e859f2e2d53d240b12622a9fd3cf7508afb48beb910',
    'da543de8a30590fc738fef9d4b091c93e1d612242b36528dd5e681a0ce3b6cdc',
    '053c7a9fa2e1b21cafe2faa536279126731b990974c8da04546cb8e88b288bec',
    'f6d24db6f34cd2cd3eab2e94d4c97d66f5c16e0816b561094c642cee3ca7dec4',
    'aefe5cea80cb279324573737ac5b4c530190bba5ed338643b59c8b014902b445',
    '915e90b066f48c1302954a1a2cf235d0e22c00731bcfd0d83f4c77c60ece2b7e',
    'eda40cf63be03804a6610a02a1c168eac98c5d50aa1226505576752aaa0fd62c',
    'd590261913d0bac2a6e8efa2b8683c6a4f738a874436f68fd8af54e467c6c504',
    '9f7390f186086442976c4e3e8ecd75158aaa1d6d280118b6e57ce1008c5f4cd2',
    '836b8c8384f4d66d47304c3ff39072b714fd7b62fe0b53ee53fdac1c88e90ad1',
    '208220fce53601c885f2437671c46cc814bd3eca81e2ddd727ce02012e22f426',
    '14ef13183e180a9e46260771e78199fcecc03de8bd9811fca66c980eb11e4b9c',
    'b322491176187d954bc83d36d2bb5c0f1d0dddc00af413deb7b7c53ae9ed954e',
    '9cbe5b502ac93bf24c14e001efa0b1c306e71dd5232acb638f0465e696399edc',
    '8ee09a921cf92e322035895763303a4e8ed43ea35aca845f8c06eea454630fba',
    '33df0ab45985d4a69c2cde8dca9ea73b0c3afd090db67183cb99ead9ef5dca78',
    'e27970fd7c4bbd36a5db454d037e6cc924f416fb21d6b2e5ba91694aa5f0ec90',
    '85409238f2b271fcf74721b1ac372c9782785c40c03dc687fd6d4c522ef0e52c',
    '37b71e63c98c01bfe58ba8f976025256071d40a70e99d7ea837abae36643be81',
    '36d7ddede62fd9ede5070fa158d9602ce9342de02bb2acfd3745b8cdeefdf2d5',
    'd27ac7197915a8063d696bd2c0d3a318fcf8329334ec59551883dde584332f08',
    'cfc485b7a2796b8927ca4cd630966712ee290cc8a2dbe5cdbfb907c86f73efc1',
    'e52c643dc1dab524f10b89a6481cadfd3c699d3d81721ab49b6794660de3334f',
    'eee03d7deb356510f7c75285bce6b369bc17b36294cc053e2c0b934ff44e39a1',
    'bb81005c1c5ca7e8761aefccd6b054269c582108a631f642e00e3d8b192da4c5',
    '95e25455709df260c99c1a8dea422aa4792e3f3c9e1e09304fe5055b4f3ea6e8',
    '21e30d348c2a3198884c0036daba840d738a7624d30d38547d84ca7e5def0ba5',
    'd53951dfd419a2d7dd368fbdf332ca08fe627c2b73174946d997099f1d024da9',
    '434bfc3cae2ddbf24f0ea9c0265100c2dc77b3fdbf78cf90e93ed8456ec29e4a',
    '5be3455869e19cdfa60542337b770109308ecda188608cf7f37c9ad1d7ebca40',
    '330effb7c0d6700ccf38f3a0cfe4d26f0e29cff61bcb8f353b5b423e5bab9bf1',
    '9868c34feff539c79511211307b330ff9fc25ac8f368638af448a478131d7535',
    '9d531b3bdff44b5ccd16d7897cb467d71f07d7846a851ebbfcc9ed0f97a90f89',
    '6a3d7b86a488e40f6616d55da5a18293870767284f87012ae7888682b0f796b1',
    '11243ad6d44c0a132b63032c1c1de04ed249b66af0126a6a086e71448647a3ea',
    '734710a8e0c653b83c1ed26e4f9a831c47d11fd5179b0b88e0c9b10751c0698a',
    '61de689f7ef033c763d75c5ec9119f6c369480e0af4bf138b2b65be358e6faa2',
    'f86ef1f47b934c00c0cbdcb29121826d0ad18e675e2adf9860ef856381bc2548',
    '1d87b294850b10aaf47d9cf002d336f805a33555b2d1ef1da3cf5dd7994c3a2b',
    '85b61c9b09b1fc9b4a821a5f82f6e7b51d8c8e81b38e791e2912f0febb0355db',
    'b9088b30a98f282c7a6c07253e56ae81ca635f4d96e3d3d76d858810218b7671',
    'da8e958447c405e5c1e1487e1e1a42ad690e97f0ce99d71844d7d23d096ddd8f',
    '4fd3e970418b5d4bfeedcbaae41630a5d7997cf51510e69b80d1faf674950d88',
    '60d1094a3e66de299f7e3acb1ff174ea8630548a5e357bd0d4986aecc50a4cdc',
    'c9864db730b575c8c00cb0bb14989a495528a453c18f7116fa1b51e271b2c729'];
  source_commit constant text := '628a360a286bfcc41da999041b4388948843d555';
  signed_jobs bigint; signed_slots bigint; generations bigint;
  provider_sum bigint; target_sum bigint; signed_digest text;
  changed integer;
  slot_cap constant integer := 22500;
  model_id constant text := 'meta/muse-glimmer-1.5';
  batches text[];
  inventory text;
BEGIN
  PERFORM 1 FROM arena_ops.approved_scopes WHERE purpose LIKE study||'%'
    ORDER BY scope_sha256 FOR UPDATE;
  -- Commit the exact ordered prefix, batch, opening and remainder receipt
  -- identities from the private review. A changed sibling blocks this opening.
  WITH labels AS (
    SELECT 'PC'||lpad(i::text,3,'0') AS label FROM generate_series(0,101) AS seq(i)
  )
  SELECT array_agg(b.batch_id ORDER BY label COLLATE "C"),
         encode(sha256(convert_to(string_agg(label||'|'||b.batch_id||'|'||
           c.scope_sha256||'|'||h.scope_sha256, E'\n' ORDER BY label COLLATE "C"),'UTF8')), 'hex')
    INTO batches,inventory
    FROM labels
    JOIN arena_ops.approved_scopes c ON c.purpose=study||label||' canary'
    JOIN arena_ops.approved_scopes h ON h.purpose=study||label||' held'
    JOIN public.collection_batches b ON b.scenario_ids->>0=label||'-s1'
    JOIN public.collection_evaluation_rosters e USING(batch_id)
    WHERE c.slot_count=2 AND c.max_spend_microusd=45000
      AND h.slot_count=18 AND h.max_spend_microusd=405000
      AND b.mode='live' AND b.harness_commit='628a360a286bfcc41da999041b4388948843d555'
      AND b.experiment_terms_hash='sha256:1655fcba4ba721aa1559c073e1430853450b1771ebf2dea7c74c5a74c4768df1'
      AND b.prices=jsonb_build_object(model_id,0)
      AND b.budgets=jsonb_build_object(model_id,22500)
      AND b.scenario_ids=(SELECT jsonb_agg(label||'-s'||j::text ORDER BY j) FROM generate_series(1,20) j)
      AND b.models=to_jsonb(array_fill(model_id,ARRAY[20]))
      AND e.namespace='evaluation' AND e.purpose='evaluation_chat_v1'
      AND e.route_map=jsonb_build_object(model_id,'deepinfra/fp4')
      AND e.slot_caps=b.budgets AND e.canary_slots=ARRAY[0,1] AND e.max_unique_requests=64;

  IF cardinality(batches) IS DISTINCT FROM 102
     OR inventory IS DISTINCT FROM '45f019f1cffc10f254000a20c25264de3ccc00f2ed65d3034929991ec0ed1f66'
     OR (SELECT count(*) FROM arena_ops.approved_scopes WHERE purpose LIKE study||'%')<>204
     OR EXISTS (SELECT FROM public.collection_batches b WHERE b.batch_id<>ALL(batches)
         AND (b.scenario_ids->>0)=ANY(ARRAY(SELECT 'PC'||lpad(n::text,3,'0')||'-s1'
                                            FROM generate_series(0,101) n)))
     OR NOT EXISTS (SELECT FROM pg_constraint WHERE conrelid='public.collection_jobs'::regclass
                    AND conname='collection_synthetic_key_scope' AND contype='c' AND convalidated)
     OR EXISTS (SELECT FROM public.collection_standing_route_slots
          WHERE source_batch=ANY(batches) OR successor_batch=ANY(batches))
     OR (SELECT count(*) FROM arena_ops.approved_scopes WHERE scope_sha256=ANY(previous) AND enabled)<>108
     OR EXISTS (SELECT FROM arena_ops.approved_scopes WHERE purpose LIKE study||'%' AND enabled
                AND scope_sha256<>ALL(previous||next_scopes))
     OR (SELECT count(*) FROM arena_ops.approved_scopes WHERE scope_sha256=ANY(next_scopes) AND enabled)
          NOT IN (0,96)
     OR (SELECT count(*) FROM arena_ops.priority_audit JOIN arena_ops.approved_scopes USING(scope_sha256)
          WHERE purpose LIKE study||'%')<>108
     OR (SELECT count(DISTINCT p.scope_sha256) FROM arena_ops.priority_audit p
          JOIN arena_ops.approved_scopes a USING(scope_sha256) WHERE p.scope_sha256=ANY(previous)
           AND p.applied AND p.slot_count=a.slot_count AND p.changed_count=a.slot_count
           AND p.action_counts=jsonb_build_object('add',a.slot_count))<>108
     OR (SELECT count(*) FROM public.collection_selected_slots WHERE batch_id=ANY(batches))<>312
     OR (SELECT count(*) FROM public.collection_jobs WHERE batch_id=ANY(batches))<>312
     OR (SELECT count(*) FROM public.collection_calls JOIN public.collection_jobs USING(job_id)
          WHERE batch_id=ANY(batches))<>312
     OR (SELECT count(*) FROM public.collection_vault_dispatches JOIN public.collection_jobs USING(job_id)
          WHERE batch_id=ANY(batches))<>312
     OR (SELECT count(*) FROM public.collection_call_receipts JOIN public.collection_jobs USING(job_id)
          WHERE batch_id=ANY(batches))<>312
     OR EXISTS (SELECT FROM unnest(batches[1:102]) AS t(bid)
                 WHERE public.collection_evaluation_canary_complete_v1(bid) IS NOT TRUE)
  THEN RAISE EXCEPTION 'PC prior windows or inventory differ'; END IF;

    SELECT count(DISTINCT j.job_id),count(DISTINCT (j.batch_id,j.slot)),count(DISTINCT bill.provider_id),
           sum(bill.cost_microusd),sum(j.price_microusd),
           encode(sha256(convert_to(string_agg(encode(sha256(convert_to(d.receipt::text,'UTF8')),'hex'),
                    ',' ORDER BY j.batch_id COLLATE "C",j.slot),'UTF8')),'hex')
      INTO signed_jobs,signed_slots,generations,provider_sum,target_sum,signed_digest
      FROM public.collection_jobs j JOIN public.collection_batches b USING(batch_id)
      JOIN public.collection_calls c USING(job_id)
      JOIN public.collection_vault_dispatches d USING(job_id,request_id)
      JOIN public.collection_call_receipts bill USING(job_id,request_id)
     JOIN public.collection_selected_slots s ON s.batch_id=j.batch_id AND s.slot=j.slot
     WHERE j.batch_id=ANY(batches[1:102]) AND (j.slot BETWEEN 0 AND 1 OR j.batch_id=ANY(batches[1:6]) AND j.slot BETWEEN 2 AND 19)
       AND s.work_rank=0 AND s.draw_cap=slot_cap AND j.attempt=1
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
  IF signed_jobs<>312 OR signed_slots<>312 OR generations<>312
     OR signed_digest IS DISTINCT FROM '68492111dd56a3cc90663f5f1054749229dfc9c9958126f0b7dfc95e8477933a'
     OR provider_sum IS DISTINCT FROM 347128::bigint OR target_sum IS DISTINCT FROM 451403::bigint
  THEN RAISE EXCEPTION 'PC signed evidence, provider bill or target changed'; END IF;

  UPDATE arena_ops.approved_scopes SET enabled=true
   WHERE scope_sha256=ANY(next_scopes) AND NOT enabled AND purpose LIKE study||'%';
  GET DIAGNOSTICS changed=ROW_COUNT;
  IF changed NOT IN (0,96) OR (SELECT count(*) FROM arena_ops.approved_scopes
        WHERE purpose LIKE study||'%' AND enabled)<>204
     OR (SELECT sum(slot_count) FROM arena_ops.approved_scopes WHERE enabled AND scope_sha256=ANY(next_scopes))
          IS DISTINCT FROM 1728::bigint
     OR (SELECT sum(max_spend_microusd) FROM arena_ops.approved_scopes
           WHERE enabled AND scope_sha256=ANY(next_scopes)) IS DISTINCT FROM 38880000::numeric
  THEN RAISE EXCEPTION 'PC release count or cap differs'; END IF;
END $opening$;
COMMIT;
