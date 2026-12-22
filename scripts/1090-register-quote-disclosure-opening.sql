-- Poet #424. Register 48 frozen blocks, then enable QD00 and QD01 only.
-- The five opening groups use 20 slots. The other 115 groups need a reviewed release.
-- Verify the fresh burn-only gateway state and absent offers before applying.
-- This migration never selects a slot, funds a call or changes another hold.
BEGIN;
SET LOCAL search_path=pg_catalog;
SET LOCAL lock_timeout='5s';
SET LOCAL statement_timeout='60s';
SELECT pg_advisory_xact_lock(hashtextextended('lab-arena-claim-control',0));
SELECT pg_advisory_xact_lock(hashtextextended('collection_claim:finney:71',0));

CREATE TEMP TABLE eval_1090_acl ON COMMIT DROP AS
 SELECT nspacl,has_schema_privilege('lab_arena_owner','public','CREATE') AS had_create
 FROM pg_namespace WHERE nspname='public';
GRANT CREATE ON SCHEMA public TO lab_arena_owner;

-- Keep just the aggregate receipt commitments through the separate constraint scan.
CREATE TEMP TABLE eval_1090_windows (
  scope_sha256 text PRIMARY KEY, batch_id text NOT NULL, purpose text NOT NULL,
  slot_count integer NOT NULL, max_spend_microusd bigint NOT NULL, opening boolean NOT NULL
) ON COMMIT PRESERVE ROWS;

DO $register$
DECLARE
  inventory constant text := $pins${"batch":"pool-212454ba6e86289c8c4b777d3d93960cf83c9d1dc794f87f0012c70b14b67254","more":"22efc917c69c44efd3b0fe349d9cf6670c36f418a58103454e988e9bef5bcc1c","pair":"2fc980d2b33fb88517c89222909acdc3006bd26403fe7e1682e80283d0f68bae","prefix":"QD00"}
{"batch":"pool-69cbf0aa76a0cd25bb97c75f92b1510e2e1a16ee9fd38e52dd0912514347cc73","more":"549df685087aaced69c1f09c0267849f8d9f2c06a1f7a51120f0153a3f2b259d","pair":"055609426a64a22a2ff14cd8fa2a9c1d22ce83e1869c4ff63fcbfaad08759a5e","prefix":"QD01"}
{"batch":"pool-3dc53dfa1f4d244a7878e2896926b147733c6e5885c9b53a05637585b22f9f90","more":"ead3e3319ab57bc2054b3ee6940c7a2841b260ddafca681d78803108096408c3","pair":"27c7fc0c804dd1ce8779d973f9d0cf331196f714c8881421d930511fa7d56357","prefix":"QD02"}
{"batch":"pool-dcb31fc44365104c4466b183f568064f08b01a3ac5512d18424f921e47929faf","more":"b081a180da7460df8d588b10fa8154224dfd165ea1c22b882f1b89253d5d5b97","pair":"80dd8fde309d872f920f731f77fd2a0a86c0b628e30869dce520fdcae8c15728","prefix":"QD03"}
{"batch":"pool-7c59e779abb895eb8dd5321d669242ef2541574939e5caef3add706af34bf23a","more":"57023359c44e68b3d69b1112a682254ca3ad9021cea58bfb55e77dbf2b7b0296","pair":"0d4ee1eeed48d8976f5a9c6c98a2f8f7cc50fc9b19d768067e47b33d813abc8f","prefix":"QD04"}
{"batch":"pool-c40a4031488add38c8c2a697c3fb58a38a5b500e250879d47e71a81ae2666fcd","more":"9620c2ee5e5a7d06a2d0ed25e6d0bea82f7725bf330004a38a92845a47dc318d","pair":"010dcc626f634990d67b379901bc46a571e9777a542498561b1d72b5059bb4eb","prefix":"QD05"}
{"batch":"pool-bf9fdc45a741e95a2e7ea92f16be07e4e34cfce6741618f24fb0eb94b655e4e7","more":"0c550cc60340a75e5e86bfb2ac4a94d2c3efe4b6b0d573255872e93b61407733","pair":"fd149201e54580d54585759c7063e63abd8411ce2ec495fdeff03447b20a3713","prefix":"QD06"}
{"batch":"pool-1c6403832113bc61827c608237331763af46012934ba87ed8bf026145b3023ae","more":"654daf02d1b883ab017cfaa471dda4a25d93cac5059eeb389700ad6f5ce9b003","pair":"fdecce070ee94cb47fdfb899160acacc6c918492a27207fc3037e78ecbb7efcf","prefix":"QD07"}
{"batch":"pool-de884e1fcb3619063c12e5c02f5fbf6c4b40f25e0b01c2e5e6087201e75b8d48","more":"b36f7d4871536e0211b2d925ab863fb039f325374f973f8f5c322a137bef4dd2","pair":"4910dd65fd3f2042bd3463d6ba33bc41d33ee32f01dc39d6a3a3828a49f944e9","prefix":"QD08"}
{"batch":"pool-1d2feb22f0be377a861d8f02565870836e5e35e6b793bf6859b0d803dfa604ff","more":"c8578e6a942b6beaef87c039323f3bfe245f121d761a322088dad50af76c443f","pair":"89beb5c51537a60d2fbca5e143c0c34b2cf8d3cb6858ff3f4db47b3d5bfdbd93","prefix":"QD09"}
{"batch":"pool-9c205c711f0bf17c9e99b86a18d66ad99345c9328510c90e4c67c9fb54813a78","more":"0778fe714f81acdac2bb826e01daf5e246afa5bc7f10d923d625415df27a7dc2","pair":"3df4037abbb17e0ddd65fa85b29dca007ef30293961fef489d74566028c0a5d4","prefix":"QD10"}
{"batch":"pool-94b6f066aa7443b11f6051aeb04cf06291b923e0697a42ffed0e308486fff780","more":"45134ca8e6b68c44b6191bf31021de1390ace1f9ce76539731ccf52e7a9cf028","pair":"b8a5cf59befaaf029d9011a9dc6e1062a205b03133d968cc55c79708983e12c8","prefix":"QD11"}
{"batch":"pool-09f8a54cfb21ad9c00c963266808e6684a35a704338900bc7d5947bc5ca2d90b","more":"8bea0dae8486f63bbafcda4a4d8453da350531742684eace79a9e3af9ae8013a","pair":"2cb026d604d1decb09cd7930fe3987d9f10dc605f9ade7512cdf536402f23e86","prefix":"QD12"}
{"batch":"pool-bc519164988a533d636891e471310af0d9d5344a64680e9ed73e96515ecfabd8","more":"c5dbd37bf097038fce5180c06caa641a85bb8fab0fb6d85a22fee998b79a0b24","pair":"9b2b3a33d636303da68b24d5e4986026f98fcdfd59ffdc9092f7d496d2f54d45","prefix":"QD13"}
{"batch":"pool-8ccec903b2d5fdf3cd995cb1572bacf7c60b13c021548607d3cf697fadbc8292","more":"09f710b41f73ad631e8e3606a9d42ab261fb7da7cb310568d23375aaf40b6014","pair":"bbeaa17f9d3f4513056ba61036c5673a997ed24e1f31076535f360cec4aaabc5","prefix":"QD14"}
{"batch":"pool-f548bfe5ebcd5663bf6aedbe96f7d7f1cbcd3ec989e1123724b8b60d4895d89b","more":"fa251b7e30014a1f0bf81aa150b0b7cd975bb2a32cc483dad9680d737ca2d124","pair":"9c265ab668d8a2257d9fb102895e7dec932ebb3c7bece7a7cf320aa16854d1cf","prefix":"QD15"}
{"batch":"pool-84666cadc99b5340b4ed524042e318912d81123754db8708c303289a1f1bf9ed","more":"4b98ea1f04e28789600500d28331e3e77af181c69aae3c3b1b168d767b8dc269","pair":"73fdda9733dee04e5fad304b4da17f3695ebc927aa175b324522dc6554c209c9","prefix":"QD16"}
{"batch":"pool-9fd9a48714a7a5523e48a223971cdaa7c0a3c1d0ba5e781430ba8984c35922b9","more":"7907312f30960a5249e1ef0c6449965dadd6168944d84f88f1cf07a48d8e93ba","pair":"d81609962a7bda0a1be5c566c4d49a8791fa3996a8dd7f437f6d2d48b7d5488c","prefix":"QD17"}
{"batch":"pool-89681e5a327e30a17c52033988d0fcb87da2bf32ebbdded3f198a1c27f6a2908","more":"7020b08c4b3efdeab95bd8c1b6cc476845bfcf412431b0c8d2483ab1daca2ed5","pair":"e1199869225ee7ecf5ae65aefc4665ab40fed3c637a0d66b34de3e7ab8c7ccff","prefix":"QD18"}
{"batch":"pool-4ec836e30d63fcf5cd93c57f4159689caaf2b0b9710287c85915ba8667a5eb68","more":"4b4531d0442a0775f18ff38a98bc760c49d654779d7015c5eaaab021d9788e34","pair":"f7faff1c97c4a41e90c412bf26f9a831833b03f8918da1e9d0c93f2233c75f9a","prefix":"QD19"}
{"batch":"pool-7afd3ad6e2c80f197cb65c564066a566fcc800fe58c10742d4faf838dd097d57","more":"156b654c1e07de4d47d1e4a0c344af9fbec0e3e7d486e0b187b145498e564a1c","pair":"d9bae34d6c1afc6f446b6c7c5d8388e5d88525d2e531feb242af46d0b30b90b0","prefix":"QD20"}
{"batch":"pool-e27ab9acd195f768a1477de36baa418d63adefc4259c203329c2299ac5515713","more":"9e4c1a9f8700b2e7bebba6615d4c2945b9b8619e6ac9abb7978f37f89b894f42","pair":"5aad297146407648a7c852d36566032fb3688ae6c9ac28aa6af5ba9ab68e3396","prefix":"QD21"}
{"batch":"pool-fe9525dbb3f5c20558a7c2f0e189f91b2a615860ac5282f2bb931c3e1429462e","more":"ec5d5b9bc39d4f4e467a84ef221d6bfbdc7852f5a4df2148e328874ced89166b","pair":"6b070f09f2529c8ae6941d4ca2582d1259e7d21dd1629f7874d93e48ddb977b7","prefix":"QD22"}
{"batch":"pool-1a12a9db12c1146d2291edbad23e8d5d5b4d1f71e6ea13bdc521df03558a02b9","more":"ac6a1bdaad95528ec58b7e108ee87f380825bc12ead11ac664825c4368a91651","pair":"54f1188ae65ef48a09d52681b17939fef5cbd2889d9b1afde49f1dbae2aa6952","prefix":"QD23"}
{"batch":"pool-f3042704e80d8eac78239637768e4528b27e7b519247e89857e7b1480892553d","more":"9c31d161abf7182cec3d82b344d7602673c4ffc478152de2a7e5003abff0d097","pair":"d9caa445c1067fa49c1cc5add33c12a5eaf9e52c640eb609d5899a2db05fcd66","prefix":"QD24"}
{"batch":"pool-46c4b928a9ff35e86b0cd5a91cb2ce3c908b6326ab1377bbdbd0db68de57705e","more":"80b2730232983e465a77c2d8896af36dff99ac558476e913cad9b589ddea6aa8","pair":"a8a376029bc00723da4df5c6af42d4c54f4ae94bfc36cc24883de6e80d491d16","prefix":"QD25"}
{"batch":"pool-4d81956c2078da7248ae05cf78a362b88e1bb4fc27d5cd41e7e92cf3c70bc819","more":"8515854a75b3141f106f904c7fb037abc1050adc18c0cd2dcd4a5da2307df1d8","pair":"71e8b16080239063af3b04325c697a1d5ec3a29cbf54d6913e6f83fbec24bf9b","prefix":"QD26"}
{"batch":"pool-b4a49c56ba04d2a558702d0a52cf4299572365afb64fcc111ac770b0b79a61d6","more":"6ad2e417e3e1e454a95a346c19c06f05d2a7852243213b6b23971b496f99688f","pair":"9b664c9f9b060a9b5fee093631da4990557e195840ecbef98927137f34423f14","prefix":"QD27"}
{"batch":"pool-5379a0dff4ec143c1433c31d2f877e9af128acbe07f2ebfd9711acd2383c2dfc","more":"2bb021c39751717eea7b379711df730b3d1c0be5b197b6f7198e5028a23d0b5c","pair":"250240f199969687242f27e5e14424ac5357acea1f054f75189e72cc2c5de73e","prefix":"QD28"}
{"batch":"pool-5f6a6748f12e20cb83763989c557b600c921a5ffafc5b848d57996da751f7a9d","more":"3590533195261583974c789c041e9e968bad4084c2f5b1a1c4d684469ba29289","pair":"7db20c6b0a8e034ec3107358a415e9effdd47350db83455f2c5c4656613b91d0","prefix":"QD29"}
{"batch":"pool-c836198a39338b3a4ee8b7c17e67b116f34fbcd7fae01dc2d1c2197d9c899ecb","more":"9a171a464b0732a56cd5221a3d2db978917e48074c40cf7f1d2fc2743579d880","pair":"40d3b9e6a566c8fe9e0744eb12f9081f7853eb6f1fd1f01ab8bc07570f83617e","prefix":"QD30"}
{"batch":"pool-f2bad906ceb2e3682158b2fd0941d51e62bc2e972d98ece6109258605c55a5b8","more":"cbebf78c7cf07a16bd43d6f1923f55a0bfbb3eba5aa3b8db9c55292d6be8cb75","pair":"eef4835a236021047a9142bf3bb9022f3e2b149153b011cbdadc7c9e4db8c13e","prefix":"QD31"}
{"batch":"pool-956d6cb9bf875d2191011e4cafe2219ab307f03a8708d1b518e74e57cc9d2b7c","more":"bba8708ab21d81f77123e8dd9041b306236cb6607b83d9402faf00a039bdc329","pair":"41f792bcfe0881f393038532553255e95619bf6161bd178632b4e99c2e702d0d","prefix":"QD32"}
{"batch":"pool-2d488757cf663ad62382e0b9f202350ed9a99bd3293c5ee61008269095848ef8","more":"94b680061de3952b1a4ad526cea0dc5b3adaa3697a7d78a43265f036a2ae5c44","pair":"61caefe116353d342497cbabcf86c32142eaa903752516944721d7165ebe340e","prefix":"QD33"}
{"batch":"pool-346640ba8e1eb2599f6029eb7cb6e85560ba836de89291c39348f0d56ce7f85c","more":"9b2306045a9cc60e0be4562c4ff8fd7e5345ab76c4d10797597174f84fde182f","pair":"9450f2ab63a7c01d5e87d4255bfc73cf58fa38e520a89b7732e81db1ea6079f0","prefix":"QD34"}
{"batch":"pool-fa75c7d709cd87565aec727e3d3efe0795442cc33bd3ca992069ffcb36661ba0","more":"b214ccb61af26835991c318ebdda9a35ce333a02ad0d77c8e069399fd549cc58","pair":"a32bc78ff2519b64acc66e68d32578ac061ea3e579ac52131dc52ae69c95691a","prefix":"QD35"}
{"batch":"pool-a4f1135b524b0bc3375a46393c2ab72c14605375fbeb1c27a618f7320e538b65","more":"57591c5c93daefbaa792d7dbe626a3b8ce39bc35b868fd076f35eb1491c88d8d","pair":"d02338dc70506dacd0b35eaedec525b7173da12ce2d61a7235083aca533193d9","prefix":"QD36"}
{"batch":"pool-adf6621c732181d9e624262099f03118e5613064ee50426b13c269c8197146cf","more":"8d5e14a07a6a2feee719d2600050b087223e7363211ccabb4046186819d3bd96","pair":"d9db228e9ba66a41abe87d89e370d2258e905027af1fad35d92db7b181ef0b25","prefix":"QD37"}
{"batch":"pool-2e517ec5fd63f80872c97faad1d1793dec44c587bceb42f19c1b979ac450651c","more":"37852945ba42ca6d0367cdafcf3d698a3971f83255e39c1417f4b27eb241314e","pair":"679f051cd0c2fa252303eb0fdbdc018fd0cb416153b3e7c3af8f1972d8715227","prefix":"QD38"}
{"batch":"pool-d1fe3e49725e9fd048603da6d12571d8d375754aa8add7957076d253e8aa7cc0","more":"6b2ef5f0331aa53028cfa427a34553bed6826329dbf8bf09d2ead581159a6fcf","pair":"3a8f6353a80359ffe248a28a4f292a4af44d2bcc8e7c185c5c52730bb58a6a20","prefix":"QD39"}
{"batch":"pool-00a289d06cfaf70e35453d42997fb1fb63c9f12555eab69ce47b577886934f28","more":"ebcfccec192b28b70e24e668fe3d7b844e638695aa640d5c776e37bc81151a3a","pair":"158e2a4f3fc223be974cb1fd9c1528869dc7c549010637d0c4c92cbac6c63301","prefix":"QD40"}
{"batch":"pool-707d46ecb2c7b4e7c1215db82404c695cff20650cb1524bb9686df6f8fd3fa89","more":"dfb91c8ef7cadbf20d4e93af091d7f9959204da48cbabc7b2ec76ba5f478f0ec","pair":"d64751f7dcde6d7b16a41e3906c177566639dcc65d6f05f2dcdddc8a9f3d2120","prefix":"QD41"}
{"batch":"pool-be7d65dd06a7beab1b09c78938a159300adcbb972eba60e58ea762b79f966e05","more":"3bed3447f8fd06bbfd80d48f073de853189bf9c21e116fc0c63e4df0bf07d683","pair":"955c74b8191d5acea09d83d540a18a77eda31546150065fc3d7cfaa98dc8f6d5","prefix":"QD42"}
{"batch":"pool-2ebb9113dbfa6c3187c0d1172e54791a4f3d91f74f7f33e4e663f6ee5fba2da8","more":"2d7e4a26a4553c98185632adbe5f56d1504ea9fa792f8b978c473a75257dbba8","pair":"c590cd194cc13c2818ce3e3013c00a56694e35064c84e76a6b9f9c53eff7437b","prefix":"QD43"}
{"batch":"pool-64db724c66c4a741dd672f570770bef98755e99fc235d5ea101f514cb1361282","more":"690e5ade18e12c773caa3e9080875b7a998fabe4e540122a5c98fd97ce44ff17","pair":"122fb237b7b2467a3f4654f23fe63fdf97ddc45b42d03f3cf925759a40dd21a7","prefix":"QD44"}
{"batch":"pool-6d1e9cdf23171db1684932985f4de4bd710c3fcdca2e930364e7cb2bd063f9de","more":"d42b46f70e1a26da8dbd1e94549baae5caac91d97a619f968c466f619178ef55","pair":"d6f17a1273ee9aac2d8e5668b51635864bd0fda026f200ad6074c0d2c7b71a0b","prefix":"QD45"}
{"batch":"pool-7e48709141f670958eb448d7a4e9940110ad057d9b56c4b08f3accb2b2e2bb74","more":"59f82b75935806c1687128146949a8da185dd4135a71f398b145d0407d10ebe8","pair":"c0dc620a4462cf32e6e8391ea3f52c1d2f9740d157bd13890f15931f60f283c9","prefix":"QD46"}
{"batch":"pool-b44554bd31ff35511f16de1609e635f69ef48f5777fed7dce9e95b4420ca25a9","more":"87ec0b740856f2d10f605b32d3dbcfb562c398dc42ac0c2b5f4edbff5338da08","pair":"02fe1634774af25575e1a461f282c9a44bef3207e381f58e7c8a60dbd69aa506","prefix":"QD47"}$pins$;
  expected_inventory_sha256 constant text := 'd3cebf6e634d5b792a7fa9c386b845337f85ba7177d53a8307f4516beaeaa313';
  source_commit constant text := 'd6285a568f281c8d193ccdf5823ac963b0c876d2';
  terms constant text := 'sha256:1655fcba4ba721aa1559c073e1430853450b1771ebf2dea7c74c5a74c4768df1';
  model_id constant text := 'thinkingmachines/inkling-2-mini';
  route_id constant text := 'primeintellect/flex';
  slot_cap constant bigint := 5000;
  routes constant jsonb := jsonb_build_object(model_id,route_id);
  caps constant jsonb := jsonb_build_object(model_id,slot_cap);
  zero_prices constant jsonb := jsonb_build_object(model_id,0);
  -- All Sales panel guards through 1086, in the existing CASE order.
  predecessor_batches constant text[] := ARRAY['pool-9adf2d751b7628638b04242a06a09cc40a12ff1fe818bac5d1883611c4d8e729','pool-5062137e34aa70e1e1b40ec9387c38991498e4edb91adde635472373c2734a59','pool-ed1e8b07bd62f2de2f3079f740cdea76ab893624c53739fd46bc0076f60082c7','pool-f7f7b893cf545a9c82d78f23aa4711377e78ee3e1b72885bdde5439c31a4b2b1','pool-b3e7f9de0feeda57f7e6fdfd5a6e8144baef746e3e3f0105e845066d52c02d8e','pool-0649b0c262a340c68339ae3bfb59995c2682ddc36eca05d43dd522df7ad582e2','pool-2233e260bcbc98b2ca6cdf1fa61da76133cfb72f2478c675596f51ba359c83a8','pool-741efa1e53d7caa9c99db757251e8c14e95f36bf8208684376f31e2fd5bcceda','pool-3861a8e2a2553720a114d3038f2cd73a0af304c692bddec0f338fbe26ea5a14d','pool-fab068324a98e3e70d8e3e5584a7ac6089985f81e67de6a4f99929d1a0d1016f','pool-cccc42427eeabac8dd64b00f98dc39bafec34081833be60294230b70454821d8','pool-eb0a3f5d7e891f9efb0179e88372c3183dc5cebc1c7abfba7aaa9f8c27e6118c','pool-92fb702767eb8cfb40bcdf3737b02a30a2a262ee41003262ce5a847b8c580d2a','pool-506ab1c641889826bcde0ad312295e4aff9df8b3405f94e291664de088cc84e0','pool-4532ea10bbedf03e4c89caa6d0f26642cf9fb0c1c0bf08044599057ba9c92bb3','pool-ef93762a795c90ace8eb159e28261a1c9b6d86c0de8db12432516ccf5cffbefa','pool-fca9bd69355bef32129ea55c38a2f583986b72a4b0015499afed2603b6913ff2','pool-8d95428553e62470a2371546ce927f9857c73ef7f6de01ffb0305858a8c482df','pool-016b75a7e5f676778dc7192e5566fc06556eb302fb7dd8e29978488eacce3805','pool-1093d7b42572456f80f0b2bc1850805a0d91524734803986906ad18799a2da1a','pool-5f0b075458e21755dde880ff0ea18509cbe22aae1d07e6179006311849b79d13'];
  predecessor_counts constant integer[] := ARRAY[12,12,12,262,262,12,12,12,12,12,12,12,12,12,12,12,12,12,12,262,262];
  last_pin constant text := quote_literal(predecessor_batches[21]);
  -- 1058 pilot plus the corrected 1072 downstream batches, in dispatch order.
  mini_gate constant text := format('(p_model=%L AND p_route=%L AND j.batch_id NOT IN (',model_id,route_id);
  prior_mini constant text := $mini$'pool-8c892773aa4cc966bffb29eb177ca6d0bde3efc1b6c57fb03304113f2c0bf30d','pool-a137debded0a8c964095742566f99a1fc1252a2a07a50f44281592f3cea43c92','pool-166df93f6af34d19273d0f9a60979a3a430783adbeca6c1921fd36743654576d','pool-bba657f75cc10c18d711138001358547d1e775055a32a9fc89ab51df97ec62fc','pool-06af2a1072ca2c9b9b7325a24f5aefef058feb953cb7e1d2b5d7cb8031423fd8','pool-c9deac3748c8e32e28094158bf313b9ccea0074f1e9e4061cf4d27b6af5ff0e4','pool-38f70eb8baa3619d0ae852b89bab67ae8cd7c0a03a80732b4dcb14222e9da2eb','pool-f940095640f27c9a074545e7b05236da96d0a0decd338256cef79b3e2c78dd64','pool-0f48512b893964007b9302deae1aa2a707be6cca7798988541826189533789e6','pool-36e940011cb14e64dee84ed3b890f5a57ac474853dd3ad8090668ea92065c100','pool-9b50aa04d71486aec0a1b5e1b98baa409054d1a7ffb186becb66b947c2d5b25b','pool-3d2854b805874fa229db1561ef1359c61d771d9a2e1e69125cbdb318672c8207','pool-d6fcb5d42578b9c19285a4453ddbff008859e519111acd47ff77119372c92f2d','pool-9388414135e26f597842e8c55b35033eaaeb47cb38b4dfa31cec0174e86d5e2d','pool-13dbd0018c18c18eb4e8c0077aba2e82012ae3d4f678817083f88e0cd261a165'$mini$;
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
    RAISE EXCEPTION 'Quote disclosure 1090 binding payload differs from the reviewed inventory';
  END IF;

  IF NOT EXISTS (SELECT FROM public.collection_selected_slots)
  THEN RAISE EXCEPTION 'Quote disclosure 1090 requires restricted selection'; END IF;

  FOR r IN
    SELECT v.*,line.i
    FROM regexp_split_to_table(inventory,E'\n') WITH ORDINALITY AS line(doc,i)
    CROSS JOIN LATERAL jsonb_to_record(line.doc::jsonb) AS v(
      batch text,prefix text,pair text,more text)
    ORDER BY line.i
  LOOP
    IF r.prefix IS DISTINCT FROM 'QD'||lpad((r.i-1)::text,2,'0')
       OR r.batch IS NULL OR r.batch !~ '^pool-[0-9a-f]{64}$'
       OR r.pair IS NULL OR r.pair !~ '^[0-9a-f]{64}$'
       OR r.more IS NULL OR r.more !~ '^[0-9a-f]{64}$'
    THEN RAISE EXCEPTION 'Quote disclosure 1090 invalid block %',r.i; END IF;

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
    ) THEN RAISE EXCEPTION 'Quote disclosure 1090 native roster differs for %',r.prefix; END IF;

    INSERT INTO pg_temp.eval_1090_windows
      SELECT w.id,r.batch,format('Quote disclosure #424 %s %s window %s',r.prefix,substr(r.batch,6,12),w.part),
             w.n,slot_cap*w.n,r.prefix IN ('QD00','QD01')
      FROM (VALUES (r.pair,1,2),(r.more,2,8)) AS w(id,part,n);
    sizes := sizes || format(' WHEN b.batch_id=%L THEN total<>10',r.batch);
    depths := depths || format(' WHEN b.batch_id=%L THEN 1',r.batch);
    predicates := predicates || format($check$
      OR (batch_id=%L AND slot BETWEEN 0 AND 9 AND model=%L AND mode='live' AND attempt=1
          AND scenario_id=%L||(slot+1)::text AND budget_microusd=%s
          AND deepline_key_id IS NULL AND reward_rate_bps IS NOT DISTINCT FROM 13000)$check$,
          r.batch,model_id,r.prefix||'-s',slot_cap);
  END LOOP;

  IF cardinality(names)<>48 OR (SELECT count(DISTINCT v) FROM unnest(names) v)<>48
     OR (SELECT count(*) FROM pg_temp.eval_1090_windows)<>96
     OR (SELECT sum(slot_count) FROM pg_temp.eval_1090_windows)<>480
     OR (SELECT sum(max_spend_microusd) FROM pg_temp.eval_1090_windows)<>2400000
     OR EXISTS (SELECT FROM public.collection_selected_slots WHERE batch_id=ANY(names))
     OR EXISTS (SELECT FROM public.collection_jobs WHERE batch_id=ANY(names))
     OR EXISTS (SELECT FROM public.collection_standing_route_slots
                 WHERE source_batch=ANY(names) OR successor_batch=ANY(names))
     OR EXISTS (SELECT FROM arena_ops.priority_audit JOIN pg_temp.eval_1090_windows USING(scope_sha256))
  THEN RAISE EXCEPTION 'Quote disclosure 1090 inventory or prior activity differs'; END IF;

  INSERT INTO arena_ops.approved_scopes(scope_sha256,purpose,slot_count,max_spend_microusd,enabled)
    SELECT scope_sha256,purpose,slot_count,max_spend_microusd,false FROM pg_temp.eval_1090_windows
    ON CONFLICT (scope_sha256) DO NOTHING;
  IF EXISTS (
    SELECT FROM pg_temp.eval_1090_windows w LEFT JOIN arena_ops.approved_scopes a USING(scope_sha256)
     WHERE (a.purpose,a.slot_count,a.max_spend_microusd)
           IS DISTINCT FROM (w.purpose,w.slot_count,w.max_spend_microusd)
        OR (a.enabled AND NOT w.opening)
  ) OR (SELECT count(*) FROM arena_ops.approved_scopes WHERE purpose LIKE 'Quote disclosure #424 %')<>96
    OR (SELECT count(*) FROM arena_ops.approved_scopes a JOIN pg_temp.eval_1090_windows w USING(scope_sha256)
         WHERE a.enabled) NOT IN (0,4)
  THEN RAISE EXCEPTION 'Quote disclosure 1090 scope conflict'; END IF;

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
          THEN RAISE EXCEPTION 'unexpected Quote disclosure 1090 evaluation-size predecessor'; END IF;
          patched := replace(body,size_anchor,new_size);
        END IF;
        IF EXISTS (SELECT FROM unnest(names) v WHERE cardinality(string_to_array(patched,v))<>2)
        THEN RAISE EXCEPTION 'partial Quote disclosure 1090 evaluation-size guard'; END IF;
      ELSE
        new_size := 'OR (CASE'||predecessor_sizes||sizes||first_sales||'total<>40';
        new_depth := 'IF turn_number >= (CASE'||predecessor_depths||depths||first_sales||'1 ';
        IF strpos(body,new_size)>0 AND strpos(body,new_depth)>0 THEN patched:=body;
        ELSE
          IF EXISTS (SELECT FROM unnest(names) v WHERE strpos(body,v)>0)
             OR cardinality(string_to_array(body,size_anchor))<>2
             OR cardinality(string_to_array(body,depth_anchor))<>2
          THEN RAISE EXCEPTION 'unexpected Quote disclosure 1090 evaluation-request predecessor'; END IF;
          patched := replace(body,size_anchor,new_size);
          patched := replace(patched,depth_anchor,new_depth);
        END IF;
        IF EXISTS (SELECT FROM unnest(names) v WHERE cardinality(string_to_array(patched,v))<>3)
        THEN RAISE EXCEPTION 'partial Quote disclosure 1090 evaluation-request guard'; END IF;
      END IF;
    ELSE
      IF strpos(body,last_pin||','||suffix)>0 THEN patched:=body;
      ELSE
        IF cardinality(string_to_array(body,last_pin))<>expected+1
           OR EXISTS (SELECT FROM unnest(names) v WHERE strpos(body,v)>0)
        THEN RAISE EXCEPTION 'unexpected Quote disclosure 1090 admission predecessor %',fn; END IF;
        patched:=replace(body,last_pin,last_pin||','||suffix);
      END IF;
      IF EXISTS (SELECT FROM unnest(names) v
                  WHERE cardinality(string_to_array(patched,v))<>expected+1)
      THEN RAISE EXCEPTION 'partial Quote disclosure 1090 admission roster in %',fn; END IF;
    END IF;
    IF patched<>body THEN EXECUTE patched; END IF;
    IF (SELECT to_jsonb(p)-'prosrc' FROM pg_proc p WHERE p.oid=fn) IS DISTINCT FROM attrs
    THEN RAISE EXCEPTION 'Quote disclosure 1090 evaluation function privileges changed in %',fn; END IF;
  END LOOP;

  SELECT pg_get_functiondef(p.oid) INTO STRICT body FROM pg_proc p
   WHERE p.oid='public.collection_consume_evaluation_request_v2(uuid,text,text,text,text,text,text,text,bigint,uuid,text,text,text)'::regprocedure;
  IF EXISTS (SELECT FROM unnest(names) v WHERE strpos(body,v)>0)
  THEN RAISE EXCEPTION 'Quote disclosure 1090 roster leaked into the v2 job-row path'; END IF;

  -- Mini Flex dispatch has a separate, route-specific admission list.
  fn:='public.collection_dispatch_vault_reservation_v1(uuid,text,text,text,text,text,text,text,bigint,uuid)'::regprocedure;
  SELECT pg_get_functiondef(p.oid),to_jsonb(p)-'prosrc' INTO STRICT body,attrs
    FROM pg_proc p WHERE p.oid=fn AND p.proowner='lab_arena_owner'::regrole;
  IF cardinality(string_to_array(body,mini_gate))<>2
  THEN RAISE EXCEPTION 'Quote disclosure 1090 unexpected Mini Flex gate'; END IF;
  IF strpos(body,mini_gate||suffix||','||prior_mini||',')>0 THEN patched:=body;
  ELSE
    IF strpos(body,mini_gate||prior_mini||',')=0
       OR EXISTS (SELECT FROM unnest(names) v WHERE strpos(body,v)>0)
    THEN RAISE EXCEPTION 'Quote disclosure 1090 unexpected Mini Flex predecessor'; END IF;
    patched:=replace(body,mini_gate,mini_gate||suffix||',');
  END IF;
  IF EXISTS (SELECT FROM unnest(names) v WHERE cardinality(string_to_array(patched,v))<>2)
  THEN RAISE EXCEPTION 'Quote disclosure 1090 partial Mini Flex dispatch'; END IF;
  IF patched<>body THEN EXECUTE patched; END IF;
  IF (SELECT to_jsonb(p)-'prosrc' FROM pg_proc p WHERE p.oid=fn) IS DISTINCT FROM attrs
  THEN RAISE EXCEPTION 'Quote disclosure 1090 Mini dispatch privileges changed'; END IF;

  SELECT pg_get_expr(conbin,conrelid) INTO STRICT body FROM pg_constraint
   WHERE conrelid='public.collection_jobs'::regclass
     AND conname='collection_synthetic_key_scope' AND contype='c';
  SELECT count(*) INTO registered FROM unnest(names) v WHERE strpos(body,v)>0;
  IF registered NOT IN (0,cardinality(names))
  THEN RAISE EXCEPTION 'partial Quote disclosure 1090 synthetic-key registration'; END IF;
  IF registered=0 THEN
    ALTER TABLE public.collection_jobs DROP CONSTRAINT collection_synthetic_key_scope;
    EXECUTE format('ALTER TABLE public.collection_jobs ADD CONSTRAINT collection_synthetic_key_scope CHECK ((%s)%s) NOT VALID',
                   body,predicates);
  END IF;
  SELECT pg_get_expr(conbin,conrelid) INTO STRICT body FROM pg_constraint
   WHERE conrelid='public.collection_jobs'::regclass
     AND conname='collection_synthetic_key_scope' AND contype='c';
  IF EXISTS (SELECT FROM unnest(names) v WHERE cardinality(string_to_array(body,v))<>2)
  THEN RAISE EXCEPTION 'Quote disclosure 1090 synthetic-key registration is partial or duplicated'; END IF;
END $register$;

DO $restore_acl$
DECLARE state record;
BEGIN
 SELECT * INTO STRICT state FROM eval_1090_acl;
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
  SELECT array_agg(DISTINCT batch_id) INTO batches FROM pg_temp.eval_1090_windows;
  PERFORM 1 FROM arena_ops.approved_scopes a JOIN pg_temp.eval_1090_windows w USING(scope_sha256)
    ORDER BY a.scope_sha256 FOR UPDATE OF a;
  IF NOT EXISTS (SELECT FROM pg_constraint WHERE conrelid='public.collection_jobs'::regclass
                  AND conname='collection_synthetic_key_scope' AND contype='c' AND convalidated)
     OR NOT EXISTS (SELECT FROM public.collection_selected_slots)
     OR EXISTS (SELECT FROM public.collection_selected_slots WHERE batch_id=ANY(batches))
     OR EXISTS (SELECT FROM public.collection_jobs WHERE batch_id=ANY(batches))
     OR EXISTS (SELECT FROM public.collection_standing_route_slots
                 WHERE source_batch=ANY(batches) OR successor_batch=ANY(batches))
     OR EXISTS (SELECT FROM arena_ops.priority_audit JOIN pg_temp.eval_1090_windows USING(scope_sha256))
     OR (SELECT count(*) FROM public.collection_evaluation_rosters JOIN public.collection_batches USING(batch_id)
          WHERE batch_id=ANY(batches))<>48
     OR (SELECT count(*) FROM arena_ops.approved_scopes WHERE purpose LIKE 'Quote disclosure #424 %')<>96
     OR (SELECT count(*) FROM arena_ops.approved_scopes a JOIN pg_temp.eval_1090_windows w USING(scope_sha256)
          WHERE a.enabled) NOT IN (0,4)
     OR EXISTS (
       SELECT FROM pg_temp.eval_1090_windows w LEFT JOIN arena_ops.approved_scopes a USING(scope_sha256)
        WHERE (a.purpose,a.slot_count,a.max_spend_microusd)
              IS DISTINCT FROM (w.purpose,w.slot_count,w.max_spend_microusd)
           OR (a.enabled AND NOT w.opening)
     )
  THEN RAISE EXCEPTION 'Quote disclosure 1090 opening drift or prior activity'; END IF;

  UPDATE arena_ops.approved_scopes a SET enabled=true FROM pg_temp.eval_1090_windows w
   WHERE a.scope_sha256=w.scope_sha256 AND w.opening AND NOT a.enabled;
  IF (SELECT count(*) FROM arena_ops.approved_scopes a JOIN pg_temp.eval_1090_windows w USING(scope_sha256)
       WHERE a.enabled AND w.opening)<>4
     OR (SELECT count(*) FROM arena_ops.approved_scopes a JOIN pg_temp.eval_1090_windows w USING(scope_sha256)
          WHERE NOT a.enabled AND NOT w.opening)<>92
     OR (SELECT sum(slot_count) FROM pg_temp.eval_1090_windows WHERE opening)<>20
     OR (SELECT sum(max_spend_microusd) FROM pg_temp.eval_1090_windows WHERE opening)<>100000
  THEN RAISE EXCEPTION 'Quote disclosure 1090 must enable exactly the two opening blocks'; END IF;
END $release$;
DROP TABLE pg_temp.eval_1090_windows;
COMMIT;
