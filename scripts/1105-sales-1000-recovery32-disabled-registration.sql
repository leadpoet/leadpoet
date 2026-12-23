-- Register held Sales 1000 #468 recovery links and disabled queue scopes only.
-- Prepared offline from the held plan and scripts.collection_queue_receipts.prepare summaries.
-- Parent inventory commitment: d554fb516ec0d6bd8e38d6ac77e7fdb85ce7d16ff7bc125cc256743f4088338a
-- Held-row commitment: 1141192c7f48b98e99d7be2fb180dffa6ee5da967c43d44b47fedef081636f6a
-- This migration creates no selections, jobs, calls, grants, enablement or dispatches.
BEGIN;
SET LOCAL search_path = pg_catalog;
SET LOCAL lock_timeout = '5s';
SET LOCAL statement_timeout = '60s';
SELECT pg_advisory_xact_lock(hashtextextended('lab-arena-claim-control', 0));
SELECT pg_advisory_xact_lock(hashtextextended('collection_claim:finney:71', 0));

DO $preflight$
BEGIN
  IF to_regclass('public.collection_evaluation_recovery_links') IS NULL
     OR to_regclass('public.collection_evaluation_rosters') IS NULL
     OR to_regclass('public.collection_selected_slots') IS NULL
     OR to_regclass('public.collection_batches') IS NULL
     OR to_regclass('public.collection_jobs') IS NULL
     OR to_regclass('public.collection_governed_jobs') IS NULL
     OR to_regclass('public.collection_calls') IS NULL
     OR to_regclass('public.collection_call_receipts') IS NULL
     OR to_regclass('public.collection_vault_dispatches') IS NULL
     OR to_regclass('arena_ops.approved_scopes') IS NULL
     OR to_regclass('arena_ops.priority_audit') IS NULL
     OR to_regprocedure('public.collection_evaluation_recovery_link_guard_v1()') IS NULL THEN
    RAISE EXCEPTION '1105 requires the deployed recovery-link and queue-scope foundations';
  END IF;
END
$preflight$;

CREATE TEMP TABLE sales_recovery32_expected (
  batch_id text NOT NULL,
  slot integer NOT NULL,
  scenario_id text NOT NULL,
  model text NOT NULL,
  route text NOT NULL,
  opening boolean NOT NULL,
  parent_batch_id text NOT NULL,
  parent_slot integer NOT NULL,
  recovery_assignment_id text NOT NULL,
  parent_assignment_id text NOT NULL,
  parent_source_digest text NOT NULL,
  parent_job_sha256 text NOT NULL,
  parent_request_hash_sha256 text NOT NULL,
  first_recovery_turn smallint NOT NULL,
  workflow_depth smallint NOT NULL,
  per_turn_provider_caps_microusd bigint[] NOT NULL,
  PRIMARY KEY (batch_id,slot),
  UNIQUE (recovery_assignment_id),
  UNIQUE (parent_assignment_id),
  UNIQUE (parent_batch_id,parent_slot)
) ON COMMIT DROP;
INSERT INTO pg_temp.sales_recovery32_expected VALUES
  ('pool-01a4b21f7e0807e03b1952b754e342af66b8f4c8527662e6c1e0fce5a4712b29', 0, 'SalesRecovery32d2t0-s1', 'anthropic/claude-haiku-5.5', 'google-vertex/global', false, 'pool-e91d2b78871773de378bb0cffa1ac37da96b3a9f3e7ae005d4cc74db61416220', 35, 'sales-recovery-563a3b470f7f9a94c30add6ec55f94b7a3fe399d62691aa6d7c6c03c01a40631', '24136c124e7b29c35318a12dbe85abd12ba31e90cf530ab1608a854944ea26ed', '648d7060e6b1125e4038816c66036960b0ceeb3d2d1d769f0b6ac9d3a597d614', '206b24215d531e79ea9df55c0a1a5b5eacf5def05b11d4e51876810558dc97a7', '50b3fd2191dae0157c1acc3a8e556bf6e26f0d3d6ac5319c8602cb38d9bf7961', 0, 2, ARRAY[24024,28201]::bigint[]),
  ('pool-01a4b21f7e0807e03b1952b754e342af66b8f4c8527662e6c1e0fce5a4712b29', 1, 'SalesRecovery32d2t0-s2', 'anthropic/claude-haiku-5.5', 'google-vertex/global', false, 'pool-e91d2b78871773de378bb0cffa1ac37da96b3a9f3e7ae005d4cc74db61416220', 37, 'sales-recovery-854f1867a814d7b36ca95a8cd2be3fd72f0338ffdbe63dae3fb09f833926da29', '26136873a617caa3d183db4805f8a1761ab2355453d1da3558e71a76c09e5cf1', '1dccb4c6196208479c91dcbe6165862250c38020e077ecd0c2f4d54f76a0eacf', 'f59b2d9a3418e5f71a686395d95a6f62fec680d4f467516883c26aa1dfeca5b2', '5b10348c2c9eecbe4b3d949b62fb8211c3341a40fd1d47364cc72fb25290733f', 0, 2, ARRAY[24024,28201]::bigint[]),
  ('pool-1d1de44dd079e6397bfc8904dd1bb338ff9fb4fe73692e0f0b4498e92ee6042b', 0, 'SalesRecovery32d4t1-s1', 'anthropic/claude-haiku-5.5', 'google-vertex/global', false, 'pool-ba1cb60c433438035ea5611ff79ae82cb79aab729269bfd619a60ab052a0f531', 23, 'sales-recovery-56f213db62df586d3f7cb46d8c8bbc2d332c0bbca2a0387b1ca4e6cae7d12c57', '7c36544943bff60a804a2d22a4d9faf7fbe9da06f7f3183afcd947de2b871212', 'dc32abec2faa40bafad10a16394eba28fe5f28f8ae66139a18397dcce1e43745', 'c3d390f27effccbca68acf541b22219d094fecbb42ca1cfa467168978ae538b4', '445087fe2468118980446ca3f62edc9c4c879facc234209e54840690bc11f36c', 1, 4, ARRAY[28201,32379,36557]::bigint[]),
  ('pool-49c8d0d6909eac686107271e2d6577beae7e071c4c27d342941d2ef027b79609', 0, 'SalesRecovery32d2t0-s1', 'mistralai/mistral-5-nano', 'mistral/zdr', true, 'pool-a6b5a13b524c621f928f07d7f2da65e635a07a128d482f87e271cd6b981a8c42', 140, 'sales-recovery-e5d71c05795511dc6e8d1760127aa7219f185a2b5308e6ba2694302b5f8c0a60', 'd963a176d839fb7c7cd73b1375424fa4c7af2ce61793bec7631ea99d349fc4c7', 'dd67604be8693709d509dab375da0932ebb1ef2a566a5b438352520e81d18231', '28e3367ecf4b246a051fe8f147d4678e0491f9632f861e8b3c39ad11ee767692', '949117218d300cf2815055a50ac8b054ab4aba679831c96298d533e7c435b350', 0, 2, ARRAY[1583,2022]::bigint[]),
  ('pool-49c8d0d6909eac686107271e2d6577beae7e071c4c27d342941d2ef027b79609', 1, 'SalesRecovery32d2t0-s2', 'mistralai/mistral-5-nano', 'mistral/zdr', true, 'pool-a6b5a13b524c621f928f07d7f2da65e635a07a128d482f87e271cd6b981a8c42', 141, 'sales-recovery-124da4a154274d230b6dc37e6b628f7bb8709f0ca5bccdd2da44b3e780fda931', 'a981138501f343e0c67e8ca6dc16e2d3ea96138370ad6d5b9530364289907629', '8dbe4ee3018e6b4f5b383babc7caa49f923dac8068f555b3e736b4a7b49d5474', 'ccce16bc73f2ca19ace976707f2474a5db2057393f06929f1f34d19ccb20b496', 'cecb71e834be1200b00fd7ad93377bae88ef1ddd587a29c0f7ff6f09f87e6635', 0, 2, ARRAY[1583,2022]::bigint[]),
  ('pool-49c8d0d6909eac686107271e2d6577beae7e071c4c27d342941d2ef027b79609', 2, 'SalesRecovery32d2t0-s3', 'mistralai/mistral-5-nano', 'mistral/zdr', false, 'pool-a6b5a13b524c621f928f07d7f2da65e635a07a128d482f87e271cd6b981a8c42', 142, 'sales-recovery-1b28203efb0b1941abd1c96cba4f464b26e8de82dff8ef125634efa28de6276e', '5fc401d8e048f28927f9950de0c68011287f5a6e8a1bce017ca0ff9da3fcfaea', '383098ff648b1bc0c0d69993c442c1644e09a12d9bf596551d1db044b22701c4', '758a9fbbef73d69fd8056730c39eb5779f9cf23af33198b81e2dedc78c659be2', '08c564b535761934802a4cd2b141cd396f0eef144ff8bbc824b214d88f8609ff', 0, 2, ARRAY[1583,2022]::bigint[]),
  ('pool-49c8d0d6909eac686107271e2d6577beae7e071c4c27d342941d2ef027b79609', 3, 'SalesRecovery32d2t0-s4', 'mistralai/mistral-5-nano', 'mistral/zdr', false, 'pool-a6b5a13b524c621f928f07d7f2da65e635a07a128d482f87e271cd6b981a8c42', 143, 'sales-recovery-defb43b1962695a9d9db22db7e7cffa99dff0a2280157ff42faca5dc4eb354a9', 'c9f1a986f1842ccfbab42fb03d0a2999d0a505d9fbd5e8f50818f39f90b6cfcb', 'b0b85848734b754aa776a783467815f5ba44892f0e4dbe3e937b507b3bdfb86b', '2610fba2704a14520d385919ed25231d7c4c4472398009698351b05c577548af', '008bb9cff9e915e319421fb9b477e80f41656bd2a7ab1bf06a486a8f2ff7741b', 0, 2, ARRAY[1583,2022]::bigint[]),
  ('pool-49c8d0d6909eac686107271e2d6577beae7e071c4c27d342941d2ef027b79609', 4, 'SalesRecovery32d2t0-s5', 'mistralai/mistral-5-nano', 'mistral/zdr', false, 'pool-a6b5a13b524c621f928f07d7f2da65e635a07a128d482f87e271cd6b981a8c42', 144, 'sales-recovery-8b32fa0ef0e3a66e65d1bbc4ce3dfc3e32562da47b18e627222e023f206fc9bb', '20b58bb1f33ee3293bad5b55ff4d9279c558a367ad54fd8c05d5512161b2b516', '6d00b2451215480c9993d9f2d52ce24b0568c3a009b0b56d9228576acab3020b', 'd2f4f45877fb5e97de96b79b3851d36f93f04f56cda0134aaf4106d316d4d91f', '8dd164a15abd5af80554e4f48f179bc6fbef0b5030154b2bd50217576a79147c', 0, 2, ARRAY[1583,2022]::bigint[]),
  ('pool-49c8d0d6909eac686107271e2d6577beae7e071c4c27d342941d2ef027b79609', 5, 'SalesRecovery32d2t0-s6', 'mistralai/mistral-5-nano', 'mistral/zdr', false, 'pool-a6b5a13b524c621f928f07d7f2da65e635a07a128d482f87e271cd6b981a8c42', 145, 'sales-recovery-8520ea3840718a9f5847d001675543c49dae68641a91551ccec573e9c24df197', '22f984a2e37513ce43ee8c93dabebfe397ca8fd20151bbab235eef544d1b6124', 'd045ecae26661b1f7661419ff2ce64d6105b158b57658679f0cf8bb861581e09', '85d6c00ce509a4d05363b3526f412baf03dcf5bbc2cb3dbe656ee0d7798f081b', 'ae3452af9735e6c4d615308a43d99ab95d055b2950357dcbfb8c5cd5f83a4b6a', 0, 2, ARRAY[1583,2022]::bigint[]),
  ('pool-54b5fed92d9ec393daee7ae240f66cb5fe754a8175c3b48d25ac706aa4cc4635', 0, 'SalesRecovery32d1t0-s1', 'mistralai/mistral-5-nano', 'mistral/zdr', false, 'pool-c1d493d7592b9cae28a330e2730f58ad798099256434effa3e401815815759b6', 123, 'sales-recovery-07d1dc73a3e18b48d9d6f98987a6747682e004785be3c79143ad6176c82b294a', '04176eb08220f8cd9be2d3f682ea9647a704e38864bf08cc410feb18d70fdeb4', 'a330885f2e40e60e3f760609ddf4a6e2aeb1e453d55b2c19e0cd50c526c855c5', '7d02d924a4dd4a5bb6d7a24297fff8c5b01489bc640d8066197895e54903d550', '91e292a18f5c7862ef0c5f95f43c7e2cd8ba2c75a4058ffb811a068febae189e', 0, 1, ARRAY[1583]::bigint[]),
  ('pool-54b5fed92d9ec393daee7ae240f66cb5fe754a8175c3b48d25ac706aa4cc4635', 1, 'SalesRecovery32d1t0-s2', 'mistralai/mistral-5-nano', 'mistral/zdr', false, 'pool-c1d493d7592b9cae28a330e2730f58ad798099256434effa3e401815815759b6', 124, 'sales-recovery-9903134b1c31c563eda662244f275be5464f79bcb9fbc20bd481e8222cb02894', '02693815d117ea299117ca78799fc22b360186e9b83df62e8bd789f7e305c9d6', '297ecca54ffd8faac0f21486836aa64764873ffbb0acda90ab44cc59567a7a9e', '5cba9f28df5d8737c131fc0e65ca8dd89c61d03566e607568e962a2905adc3e3', 'f19ba2d6bdeb868e89dda77896c2b58fd5004e68c7bf459535d84e4b7ac99ca0', 0, 1, ARRAY[1583]::bigint[]),
  ('pool-54b5fed92d9ec393daee7ae240f66cb5fe754a8175c3b48d25ac706aa4cc4635', 2, 'SalesRecovery32d1t0-s3', 'mistralai/mistral-5-nano', 'mistral/zdr', false, 'pool-c1d493d7592b9cae28a330e2730f58ad798099256434effa3e401815815759b6', 125, 'sales-recovery-6463f2de982fb905d8fbadf26492c6c999998a264404e9c6ab62a800129f08f1', '5aac48a2bf352a941d673ecd017c5f5fa6ad9d3dad477bb6ba8b561abf4752e4', '602071e0baa4741e92f272dfcd08ebcd6fc0cc9f23b0794eece0a5adad4aed65', 'f695bf3f179e254cfc32ebb7b11cbf9d963733bbe2683707290e31a0e8333063', '9c21805436bbe5ee0d8bb4ee63ede551f457429e5426bb6c271b4dd78770e5d6', 0, 1, ARRAY[1583]::bigint[]),
  ('pool-54b5fed92d9ec393daee7ae240f66cb5fe754a8175c3b48d25ac706aa4cc4635', 3, 'SalesRecovery32d1t0-s4', 'mistralai/mistral-5-nano', 'mistral/zdr', false, 'pool-c1d493d7592b9cae28a330e2730f58ad798099256434effa3e401815815759b6', 126, 'sales-recovery-4e35a59e380dcb1f8a2a2bce1aada5647836b66fb03d6f783d4e5c4fd90bfeea', '0cb85f2a50d9936b5275747dead0a7a236a5b021a8dd3c286adbda4895bac2b9', '0e19fbab712c638313497577b4211d00b4054f0d0953c45e972464f802c19151', '7796c03b545b10a0e0d0a314cc22e67d8301ba60b628ac7a74209ebdb302c27c', 'b4fee7e3c88aba8f07ec72f96b39660052ea48380a991bda8d49454ea17fb67b', 0, 1, ARRAY[1583]::bigint[]),
  ('pool-54b5fed92d9ec393daee7ae240f66cb5fe754a8175c3b48d25ac706aa4cc4635', 4, 'SalesRecovery32d1t0-s5', 'mistralai/mistral-5-nano', 'mistral/zdr', false, 'pool-c1d493d7592b9cae28a330e2730f58ad798099256434effa3e401815815759b6', 127, 'sales-recovery-aa45b6bceb43c44d0fba6a79aeed7229d23cb762c8a0c54b871fb3b6c51cde73', 'c1fe7b05e676f6c867906456b971647a142e64f32fb9f71d604a5daa5117298c', '8dbe021b7d8b1bdafd91f24bb36e6051c38b2bbe5dd8541e667193ed30bf140e', 'c5b6bcfd2c041fa3efc9c75c2f10cfa846b51936d356b356b7aabf03dfad398a', '51cf20c9407b667d98727a7893ee49bf330072bae808f785beff6dbef359f1f4', 0, 1, ARRAY[1583]::bigint[]),
  ('pool-54b5fed92d9ec393daee7ae240f66cb5fe754a8175c3b48d25ac706aa4cc4635', 5, 'SalesRecovery32d1t0-s6', 'mistralai/mistral-5-nano', 'mistral/zdr', false, 'pool-c1d493d7592b9cae28a330e2730f58ad798099256434effa3e401815815759b6', 128, 'sales-recovery-8ad17277c5e05c84a8e524f28318252ef907bac649ac8b413bb4ddd0c540dd86', '5f295aa516e86d0f8f181a0f20f4e54a4a5ef1a109ccb463f03d1e39bceb6d03', '875acf01f46505a268f9ce7df957521e355862d1724e4d5b09da6c4039359f9e', '743fd1f24d9a9138fd097491dee852d7ef9e50536cf5a154ba811fb07ad61a84', 'fc086a82d19081b585cb2f7fd58369adea645a08c3fdb37c5235d038aee88718', 0, 1, ARRAY[1583]::bigint[]),
  ('pool-54b5fed92d9ec393daee7ae240f66cb5fe754a8175c3b48d25ac706aa4cc4635', 6, 'SalesRecovery32d1t0-s7', 'mistralai/mistral-5-nano', 'mistral/zdr', false, 'pool-c1d493d7592b9cae28a330e2730f58ad798099256434effa3e401815815759b6', 129, 'sales-recovery-d1a18bedb05f3f8cbccc8995705f354abff6419066af5aaa9b0da8c1d940995a', 'c4849ae7c10e1be56eeb68de218a08a37a17343ae15296ac1a6111519269476f', '582fd23bd4df76161c72790395748967e156f78c8b5d6578d2df3e0a95efc5ef', '1848041852bbf99938897af0413ab1cf581506c4b5b0d94bdfd4cc5278d53946', 'd642568413960cd79c40d73f8e7f0e362862a9cbcd22a49cf783adee83887440', 0, 1, ARRAY[1583]::bigint[]),
  ('pool-54b5fed92d9ec393daee7ae240f66cb5fe754a8175c3b48d25ac706aa4cc4635', 7, 'SalesRecovery32d1t0-s8', 'mistralai/mistral-5-nano', 'mistral/zdr', false, 'pool-c1d493d7592b9cae28a330e2730f58ad798099256434effa3e401815815759b6', 130, 'sales-recovery-e6742bf73c8c18faccfc0c8e2d7192653564bf6fc92dcf5d49a20e8e0777e78e', 'aa5109523497ec55fb120f76e60f23e7a957fd3bdeb55038aa9dea50c421484f', '660536c2a8a6578050f4a4e1efa051a687bf9f16b5cda53f121685c2bfd0a554', 'e2e36a845038eb1c56842f58f85b919bee140113b40e8c69ae16a66ad2de1146', 'b3cd8be0cc5e2802aed9bb070246318a619377ced99d413ded9e61a39ca7e505', 0, 1, ARRAY[1583]::bigint[]),
  ('pool-54b5fed92d9ec393daee7ae240f66cb5fe754a8175c3b48d25ac706aa4cc4635', 8, 'SalesRecovery32d1t0-s9', 'mistralai/mistral-5-nano', 'mistral/zdr', false, 'pool-c1d493d7592b9cae28a330e2730f58ad798099256434effa3e401815815759b6', 131, 'sales-recovery-b5698968e975069cb54e446c291aa715cde75ccc058dc8a656827ae3973f85a6', 'a93a0efe3e5fd16521b6c06da398dd85db2caa7e3fd9dbbc947b627ae4c5486a', '575763716e30a20c3f59a6b4a25c2247472a74d7d3479d48ff6d5e0523954ff8', '093aed66dcf1becfe7bb3a2d44ae745a2ddee4c1c4505cb1a84adf401c19d46c', '3b3bc4e4917fbf8b90ada6286ae7b61e826edc1ab66a0da0944185aa6289fdce', 0, 1, ARRAY[1583]::bigint[]),
  ('pool-54b5fed92d9ec393daee7ae240f66cb5fe754a8175c3b48d25ac706aa4cc4635', 9, 'SalesRecovery32d1t0-s10', 'mistralai/mistral-5-nano', 'mistral/zdr', false, 'pool-c1d493d7592b9cae28a330e2730f58ad798099256434effa3e401815815759b6', 132, 'sales-recovery-73a9dbd12189f9d4769bf66a7a703b3a83c20f8089495dacc400beb28e515309', '76ce9ef505c48a9dcd79732debf2ecfc2634208669ccb51694699b575299b2e2', '140c4c3301531ed142a931588a141e0bb375c4f192a1df1c227e60213f15ddb2', '4cc08fc5b817c8163ccad96ba61c195381759411eaf2c46384c31f5f4b61c204', '996d7bb5cfa603e902f217d9969293f9abeb8f899bdce77fb78e7120734b0667', 0, 1, ARRAY[1583]::bigint[]),
  ('pool-72b41e597cb569bf5589677cfea6bac91cddbaf236aa48c974b44cbf7fd9d9b8', 0, 'SalesRecovery32d1t0-s1', 'thinkingmachines/inkling-2-mini', 'primeintellect/flex', false, 'pool-c9deac3748c8e32e28094158bf313b9ccea0074f1e9e4061cf4d27b6af5ff0e4', 88, 'sales-recovery-866840c367b2670986fe130c134f89874170e2d3766beb74012c8a60ae1503e0', 'b06fd6b3eb666c53a9af9c0ed891a0109d4b59e50f390020400abd7990aa39cd', '3435154304ff0c6718d6f6359dfe868ffbc4ce0770d6cf188e709876d1d53722', '1226d025643634b140f7dd4bfce8736013483e678489e3eecd1832d1bf3a20b1', 'a167982291038eb4377f39a237b93551a84d2b99810524bfb8c5b7a7b0b07292', 0, 1, ARRAY[1489]::bigint[]),
  ('pool-72b41e597cb569bf5589677cfea6bac91cddbaf236aa48c974b44cbf7fd9d9b8', 1, 'SalesRecovery32d1t0-s2', 'thinkingmachines/inkling-2-mini', 'primeintellect/flex', false, 'pool-c9deac3748c8e32e28094158bf313b9ccea0074f1e9e4061cf4d27b6af5ff0e4', 90, 'sales-recovery-95093623b3c210d9e77da3aff782b62cee963dedeb1c3fd0194c652a8b9e5146', '8e90b3124fcc5782f6501acd39ce2f3e683c7cddfbc8c37fd365555b620a263a', 'd4385cc43945e950882b36c93ea671872dae9fa34875ee162d165f0573511e7d', '4d7030098fcd023f019d5ba7f3e079a277e28eac3bb4c0c289cddb9eceeff849', '0a6e02494ad4da23f55f3025c8775f585d567dd763aaf05a137fee60821eef53', 0, 1, ARRAY[1489]::bigint[]),
  ('pool-72b41e597cb569bf5589677cfea6bac91cddbaf236aa48c974b44cbf7fd9d9b8', 2, 'SalesRecovery32d1t0-s3', 'thinkingmachines/inkling-2-mini', 'primeintellect/flex', false, 'pool-c9deac3748c8e32e28094158bf313b9ccea0074f1e9e4061cf4d27b6af5ff0e4', 91, 'sales-recovery-a434fb71497dd718c345b289084d9706f1e382fb7b25002dbfd07946c4e4a2b1', '2e17f04c5857727cc89de0a1165412a62628857bffa1836cb8375b5eb1a06e2d', '67fdb839cab6dda54da9faacd4e34c80cbfbc9b0611661d0e3637012215e5f33', '390dc972d6f1665756d1167ae4c0cc6b98f0dd477a2d7306d2244d359d0dca16', '2c278b09ebb05324f0756eab253f07a7be644806f4b242a44cd83196ed1327df', 0, 1, ARRAY[1489]::bigint[]),
  ('pool-72b41e597cb569bf5589677cfea6bac91cddbaf236aa48c974b44cbf7fd9d9b8', 3, 'SalesRecovery32d1t0-s4', 'thinkingmachines/inkling-2-mini', 'primeintellect/flex', false, 'pool-c9deac3748c8e32e28094158bf313b9ccea0074f1e9e4061cf4d27b6af5ff0e4', 95, 'sales-recovery-98040fcdda5e663306c3233cab925280f7b099115207622243328124e52517b7', '06591682558e55fca914fb4b1cfb7670f78c02aa8c720052f02c8a16e8f17d4f', '6a4bbf387d39d05cd58bc08af9de4c9d326f2daff0d72fed02988814175ba68c', '743294d3ac5cefc66bcc03702a2d537b52abdf9a534a2e66ab79254454160cc4', '4b2d691352674d37a842199b8fc28b540f2357efd438c78b4fe5bc09eaa02993', 0, 1, ARRAY[1489]::bigint[]),
  ('pool-8300e75e24f9c71c7256bc10af6640dd1f159a554bdede594cdff6ecd26a5f54', 0, 'SalesRecovery32d2t1-s1', 'anthropic/claude-haiku-5.5', 'google-vertex/global', false, 'pool-e91d2b78871773de378bb0cffa1ac37da96b3a9f3e7ae005d4cc74db61416220', 32, 'sales-recovery-4b7a995ab83a5188889a6a5c11efa6c42b3bee3504f25bf7f0498b38cc840e7e', '514345b95f06744d4c3368560c2466d033c09b7b851cf43cfcd20e32755a3dc7', '9f376863e6b1af59007f5f34a7d1d3124af6942f9829f5e54b0c399048ba4523', 'f52ad4b9014eb5b2776f93ea953b66ada0dee14d799dd4b16635065bd756bee2', '5b1db20660c9d7223347edcad50004a7ade1d3ed0f8b9c131ed011a0e1b9c381', 1, 2, ARRAY[28201]::bigint[]),
  ('pool-8300e75e24f9c71c7256bc10af6640dd1f159a554bdede594cdff6ecd26a5f54', 1, 'SalesRecovery32d2t1-s2', 'anthropic/claude-haiku-5.5', 'google-vertex/global', false, 'pool-e91d2b78871773de378bb0cffa1ac37da96b3a9f3e7ae005d4cc74db61416220', 33, 'sales-recovery-01577d2f82481397644a860bb604312bb9503700fe4f34226a38f5e6bb1f2b71', '91327aef92a5d3be1b59385d9662626b695d78b300374df3bf34794202de3c8d', '28bb6ff2426ce02a0afb02c38dd8a84e8173000e130365c22671936da39c4af4', 'd1900de30fdb7897e248d99b3a478e8b4e8896f8929aa282fa63dd05b861792f', '19c53e77f1bceb26347a9483b864b930683436b78fd5c507d3687a6bafbac7d0', 1, 2, ARRAY[28201]::bigint[]),
  ('pool-8300e75e24f9c71c7256bc10af6640dd1f159a554bdede594cdff6ecd26a5f54', 2, 'SalesRecovery32d2t1-s3', 'anthropic/claude-haiku-5.5', 'google-vertex/global', false, 'pool-e91d2b78871773de378bb0cffa1ac37da96b3a9f3e7ae005d4cc74db61416220', 34, 'sales-recovery-266bea8de023ffc4d68e006b162a549ac21eb6cd702440a873bd3072860c0c11', '068d1590da9d801558cc460edf547fb660c92b0f0f948397307dc592cc8f562e', '91c59e7412184d7c10f21db089720643d9f709ae3caa0cc03800f325d99a0d24', '6be57681c92af761387611fc26dff142e80403091cda8b330c24f2bd1be833b4', '3b7af64af40537ec2b7432a14f685fb6fc8b99b82c4ecc5d325cd4e417a56f49', 1, 2, ARRAY[28201]::bigint[]),
  ('pool-8a7189834851fcb6d409c6a1add1810aa91f4a0d2849ca5c0bf4f5aa1885b246', 0, 'SalesRecovery32d4t0-s1', 'anthropic/claude-haiku-5.5', 'google-vertex/global', true, 'pool-ba1cb60c433438035ea5611ff79ae82cb79aab729269bfd619a60ab052a0f531', 24, 'sales-recovery-29f2d01148161c00590f2f0ea7a8c666e6f5cbc58d7977263e95ce1b7f442452', '4f4cff1086fb3200063df7aadd466d87e69b263e6adba9135d048af807bfe8ce', '39ec910d0ab4d9de11cf2281e0a864bb68377d8087023db045cd81ee12b12418', '633909246a0f8f7457e7f667678eca1f09eb5217aad99164d01e0d1f9ecd44d3', 'c77e9b26d1f584a190d6d67e45d47c23d7965f0a742e8a01726fee0b3ff6d9c4', 0, 4, ARRAY[24024,28201,32379,36557]::bigint[]),
  ('pool-8a7189834851fcb6d409c6a1add1810aa91f4a0d2849ca5c0bf4f5aa1885b246', 1, 'SalesRecovery32d4t0-s2', 'anthropic/claude-haiku-5.5', 'google-vertex/global', true, 'pool-ba1cb60c433438035ea5611ff79ae82cb79aab729269bfd619a60ab052a0f531', 26, 'sales-recovery-9f0dac296d5a07a39422ae5b9ca98387babb0ba183346b0b63288beb76e7b02f', 'f8a6b7aade012e3b90b6ed6f9984136da84facf562fcf6dcfeb5e127efd15a47', '4c3a4fc2ecdcaf9356f22342f918133750fc909219b98d71d6b3a471793a3472', 'df1ebea0ba4c2cbb882a97239746d2215b29d450c7ba79b6e32d747d7cacfeb4', 'd8a0eab0d7b09d401c24a2b605938efcaee61cda903fc3dbd61bef9aef92c9e0', 0, 4, ARRAY[24024,28201,32379,36557]::bigint[]),
  ('pool-8a7189834851fcb6d409c6a1add1810aa91f4a0d2849ca5c0bf4f5aa1885b246', 2, 'SalesRecovery32d4t0-s3', 'anthropic/claude-haiku-5.5', 'google-vertex/global', false, 'pool-ba1cb60c433438035ea5611ff79ae82cb79aab729269bfd619a60ab052a0f531', 27, 'sales-recovery-91574e50353a9ba28cb120e795ac0dfdf1c0ca20f1d1b1e9d925f08ebbe9a572', '9d853266118c85cc8811cf86ed6fd0bda21099beb846daf0cf5a1c9817a917da', '97a04d2b4bea9f329d5dc4adff1e90e2c36249b2cb17d88ec2d1e1d38e2bf5e7', 'ee6be6123d6745500e3c0a21e41b80af70fef4a2c8b5598121bb99d57b06345a', '41fa2a725c7ee6cc85c04c67b2833a082331c8cd105eb0432f0ac3715fda834b', 0, 4, ARRAY[24024,28201,32379,36557]::bigint[]),
  ('pool-940634e5196116921625d2618760ca0209d4a1434d198db0cc913e9849a54966', 0, 'SalesRecovery32d2t0-s1', 'thinkingmachines/inkling-2-mini', 'primeintellect/flex', true, 'pool-38f70eb8baa3619d0ae852b89bab67ae8cd7c0a03a80732b4dcb14222e9da2eb', 98, 'sales-recovery-160da817c044383fbac0fc79f779b7e1634602510a24f4f3433dfb3d3835f401', 'a6976e596e3902925ba5a50df7421a15ad1cc43244120bd118188c6a24039880', 'db8d84bac8df4f3ec1bb7cd2dfe435c4ac0576178296db9806650e6dedb167aa', '54fcdb8f59b27c417678dfaab66a92c00b230667424da9e161bfc146d68de257', 'd9f45534a8b3181f54fd6531d0f2230c18be4ca22500d35fd992d6650a16f0fb', 0, 2, ARRAY[1489,1802]::bigint[]),
  ('pool-940634e5196116921625d2618760ca0209d4a1434d198db0cc913e9849a54966', 1, 'SalesRecovery32d2t0-s2', 'thinkingmachines/inkling-2-mini', 'primeintellect/flex', true, 'pool-38f70eb8baa3619d0ae852b89bab67ae8cd7c0a03a80732b4dcb14222e9da2eb', 99, 'sales-recovery-ce67bb05c3910c500759e1d88e00f408d6e08f3612f44d30529186e0049b3eeb', '0cd1585e0eba6ea4bc674fcfdfa70596000105c593c0835c08ae0652d8c9d7e0', 'f8d00ddc2d68baf4320d7c507063cf47225b8f6836b720fa31bec77b92f522b9', 'ec6e4beb5eb59b06b91c1f74ab7a1e15b59575f84097bafc7534edc0b7015a0a', '5c99f672ab0d1daff936d902a1e5eb17dc2f2da6d5e1c95d8b70971ef347da0f', 0, 2, ARRAY[1489,1802]::bigint[]),
  ('pool-b68b33c35acf5ef4be1849ae9b34232b380c36e82e9ae3ebcae0cb6748d96210', 0, 'SalesRecovery32d4t3-s1', 'anthropic/claude-haiku-5.5', 'google-vertex/global', false, 'pool-ba1cb60c433438035ea5611ff79ae82cb79aab729269bfd619a60ab052a0f531', 20, 'sales-recovery-9914732b79e2d47978acca916c23516d6abb156a24de8f50b6aaf04ae81b8cf3', 'a430b5189e2bc7cc419f6c55e5b80aa6ceda7ec1d74f4e3417ac4dce3e267a35', 'c91fdc58b653cdf6b99eeae121cce59628b2cd4856fd9bcf0514180d5ac870d2', 'a1cefbd63b0d46937d1ae9ac117ffb522691b96f3bc44f7307b3cc3d27b76d15', 'b9d2a4446c80e72856a79d503cc73fe81173875d6b4e3be174ad6e9afa605c2e', 3, 4, ARRAY[36557]::bigint[]);

CREATE TEMP TABLE sales_recovery32_scopes (
  scope_sha256 text PRIMARY KEY CHECK (scope_sha256 ~ '^[0-9a-f]{64}$'),
  scope_no integer NOT NULL UNIQUE CHECK (scope_no BETWEEN 1 AND 11),
  batch_id text NOT NULL,
  phase text NOT NULL CHECK (phase IN ('opening','tail')),
  slot_count integer NOT NULL CHECK (slot_count > 0),
  max_spend_microusd bigint NOT NULL CHECK (max_spend_microusd > 0)
) ON COMMIT DROP;
INSERT INTO pg_temp.sales_recovery32_scopes VALUES
  ('89f67adf10a99043cefd5d33c5d5e5d12335b0ef97033780076526710db6f72f', 1, 'pool-01a4b21f7e0807e03b1952b754e342af66b8f4c8527662e6c1e0fce5a4712b29', 'tail', 2, 104450),
  ('8b60d0aa493190c20cfe2cfe62bb1ab2820e0041dd0641099cd4e835e6e5a5b1', 2, 'pool-1d1de44dd079e6397bfc8904dd1bb338ff9fb4fe73692e0f0b4498e92ee6042b', 'tail', 1, 97137),
  ('7002ac9aec8cd546b3ee3d4353e5fa5b701a2aea3fdff84bd73457aa46c6b3bd', 3, 'pool-49c8d0d6909eac686107271e2d6577beae7e071c4c27d342941d2ef027b79609', 'opening', 2, 7210),
  ('752b4f0086bde4b1e777be43c5d5bbff260998e8fb1be2ab8258763ea04c5fe4', 4, 'pool-49c8d0d6909eac686107271e2d6577beae7e071c4c27d342941d2ef027b79609', 'tail', 4, 14420),
  ('1af8c543198ab3ba06a2d8bb149abb264f93ffd14aca65014e6d6973abcd2ebc', 5, 'pool-54b5fed92d9ec393daee7ae240f66cb5fe754a8175c3b48d25ac706aa4cc4635', 'tail', 10, 15830),
  ('421b0293f0dbe1b042b87b161b9cf5c9a3e87486c2e012cdf26e176782153472', 6, 'pool-72b41e597cb569bf5589677cfea6bac91cddbaf236aa48c974b44cbf7fd9d9b8', 'tail', 4, 5956),
  ('d25c4800bef41aede0d2b426f4295d58a9d06b4e19fa25534cb1178d2b7ea022', 7, 'pool-8300e75e24f9c71c7256bc10af6640dd1f159a554bdede594cdff6ecd26a5f54', 'tail', 3, 84603),
  ('dbffd1a0ab38f5daf525e7e0983958718a0b557127d94e2d7caf1784f0bd9b58', 8, 'pool-8a7189834851fcb6d409c6a1add1810aa91f4a0d2849ca5c0bf4f5aa1885b246', 'opening', 2, 242322),
  ('0ee61cd12a100dd09a83ffef70266fbcd06d0f08195379501e0e1ecbaf80152f', 9, 'pool-8a7189834851fcb6d409c6a1add1810aa91f4a0d2849ca5c0bf4f5aa1885b246', 'tail', 1, 121161),
  ('9c0f9f43308464b560f88e23937c361923a7093c257d8d0ead604721337fc09d', 10, 'pool-940634e5196116921625d2618760ca0209d4a1434d198db0cc913e9849a54966', 'opening', 2, 6582),
  ('74bb9731b0d7d61f97b20c050244eca580f4715ccc6250b71475a1dad832c289', 11, 'pool-b68b33c35acf5ef4be1849ae9b34232b380c36e82e9ae3ebcae0cb6748d96210', 'tail', 1, 36557);

CREATE TEMP TABLE sales_recovery32_batches (
  batch_id text PRIMARY KEY,
  model text NOT NULL,
  route text NOT NULL,
  first_recovery_turn smallint NOT NULL,
  workflow_depth smallint NOT NULL,
  per_turn_provider_caps_microusd bigint[] NOT NULL,
  scenario_ids jsonb NOT NULL,
  models jsonb NOT NULL,
  assignment_cap_microusd bigint NOT NULL
) ON COMMIT DROP;
INSERT INTO pg_temp.sales_recovery32_batches
SELECT batch_id, model, route, first_recovery_turn, workflow_depth,
       per_turn_provider_caps_microusd,
       jsonb_agg(scenario_id ORDER BY slot),
       jsonb_agg(model ORDER BY slot),
       (SELECT sum(cap) FROM unnest(per_turn_provider_caps_microusd) AS caps(cap))
  FROM pg_temp.sales_recovery32_expected
 GROUP BY batch_id,model,route,first_recovery_turn,workflow_depth,per_turn_provider_caps_microusd;

DO $validate$
DECLARE
  plan_commit text;
  receipt_commit text;
  receipt_count integer;
  parent_count integer;
BEGIN
  IF (SELECT count(*) FROM pg_temp.sales_recovery32_expected) <> 32
     OR (SELECT count(*) FROM pg_temp.sales_recovery32_batches) <> 9
     OR (SELECT count(*) FROM pg_temp.sales_recovery32_scopes) <> 11
     OR (SELECT count(*) FROM pg_temp.sales_recovery32_expected WHERE opening) <> 6
     OR (SELECT count(*) FROM pg_temp.sales_recovery32_expected WHERE NOT opening) <> 26
     OR (SELECT count(*) FROM pg_temp.sales_recovery32_expected WHERE opening AND first_recovery_turn=0) <> 6
     OR (SELECT sum(workflow_depth-first_recovery_turn) FROM pg_temp.sales_recovery32_expected) <> 53
     OR (SELECT sum((SELECT sum(cap) FROM unnest(per_turn_provider_caps_microusd) AS caps(cap)))
           FROM pg_temp.sales_recovery32_expected) <> 736228
     OR (SELECT count(*) FROM pg_temp.sales_recovery32_expected
         WHERE model='thinkingmachines/inkling-2-mini') <> 6
     OR (SELECT count(*) FROM pg_temp.sales_recovery32_expected
         WHERE model='anthropic/claude-haiku-5.5') <> 10
     OR (SELECT count(*) FROM pg_temp.sales_recovery32_expected
         WHERE model='mistralai/mistral-5-nano') <> 16
     OR (SELECT count(*) FROM (
           SELECT model FROM pg_temp.sales_recovery32_expected
            WHERE opening GROUP BY model HAVING count(*)=2) starters) <> 3 THEN
    RAISE EXCEPTION 'Sales 1000 recovery plan census differs';
  END IF;

  SELECT encode(sha256(convert_to(string_agg(
           concat_ws('|',batch_id,slot::text,recovery_assignment_id,parent_batch_id,
             parent_slot::text,parent_assignment_id,parent_source_digest,parent_job_sha256,
             parent_request_hash_sha256,first_recovery_turn::text,workflow_depth::text,
             array_to_string(per_turn_provider_caps_microusd,','),model,route,scenario_id,
             CASE WHEN opening THEN '1' ELSE '0' END), E'\n' ORDER BY batch_id COLLATE "C",slot),
           'UTF8')),'hex')
    INTO plan_commit FROM pg_temp.sales_recovery32_expected;
  IF plan_commit IS DISTINCT FROM '7283d40fa4249a183eb29558f3bab99bac7b545659a46a3d392b2366911da78d' THEN
    RAISE EXCEPTION 'Sales 1000 recovery public row commitments differ';
  END IF;

  IF (SELECT sum(slot_count) FROM pg_temp.sales_recovery32_scopes) <> 32
     OR (SELECT sum(slot_count) FROM pg_temp.sales_recovery32_scopes WHERE phase='opening') <> 6
     OR (SELECT sum(slot_count) FROM pg_temp.sales_recovery32_scopes WHERE phase='tail') <> 26
     OR (SELECT sum(max_spend_microusd) FROM pg_temp.sales_recovery32_scopes) <> 736228
     OR EXISTS (
       SELECT FROM pg_temp.sales_recovery32_scopes s
        WHERE s.slot_count <> (SELECT count(*) FROM pg_temp.sales_recovery32_expected e
                                WHERE e.batch_id=s.batch_id AND e.opening=(s.phase='opening'))
           OR s.max_spend_microusd <> (SELECT sum((SELECT sum(cap) FROM unnest(e.per_turn_provider_caps_microusd) AS caps(cap)))
                                         FROM pg_temp.sales_recovery32_expected e
                                        WHERE e.batch_id=s.batch_id AND e.opening=(s.phase='opening'))
     ) THEN
    RAISE EXCEPTION 'Sales 1000 prepared queue receipt summaries differ';
  END IF;

  SELECT count(*),encode(sha256(convert_to(string_agg(pin,'' ORDER BY pin COLLATE "C"),'UTF8')),'hex')
    INTO receipt_count,receipt_commit
    FROM (
      SELECT encode(sha256(convert_to(d.receipt::text,'UTF8')),'hex') AS pin
        FROM pg_temp.sales_recovery32_expected e
        JOIN public.collection_jobs j
          ON j.batch_id=e.parent_batch_id AND j.slot=e.parent_slot AND j.attempt=1 AND j.status='failed'
        JOIN public.collection_vault_dispatches d USING (job_id)
    ) frozen;
  IF receipt_count <> 39 OR receipt_commit IS DISTINCT FROM 'e3de948583f080185441f358707d1e01ca50a925e9bcbe0a751075edc7b2257e' THEN
    RAISE EXCEPTION 'Sales 1000 original signed receipt inventory differs';
  END IF;

  SELECT count(*) INTO parent_count
    FROM pg_temp.sales_recovery32_expected e
    JOIN public.collection_jobs j
      ON j.batch_id=e.parent_batch_id AND j.slot=e.parent_slot AND j.attempt=1 AND j.status='failed'
    JOIN public.collection_calls c
      ON c.job_id=j.job_id AND c.request_id=format('eval-%s',e.first_recovery_turn)
     AND c.provider='openrouter'
   WHERE encode(sha256(convert_to(j.job_id::text,'UTF8')),'hex')=e.parent_job_sha256
     AND encode(sha256(convert_to(c.request_hash,'UTF8')),'hex')=e.parent_request_hash_sha256;
  IF parent_count <> 32 THEN
    RAISE EXCEPTION 'Sales 1000 recovery parent job or request commitments differ';
  END IF;

  IF EXISTS (
    SELECT FROM pg_temp.sales_recovery32_expected e
    JOIN public.collection_jobs j
      ON j.batch_id=e.parent_batch_id AND j.slot=e.parent_slot AND j.attempt=1 AND j.status='failed'
    CROSS JOIN LATERAL generate_series(0,e.first_recovery_turn) AS turns(turn_no)
    LEFT JOIN public.collection_calls c
      ON c.job_id=j.job_id AND c.request_id=format('eval-%s',turns.turn_no)
    LEFT JOIN public.collection_call_receipts r
      ON r.job_id=c.job_id AND r.request_id=c.request_id
    LEFT JOIN public.collection_vault_dispatches d
      ON d.job_id=c.job_id AND d.request_id=c.request_id
   WHERE c.provider IS DISTINCT FROM 'openrouter'
      OR r.http_status IS DISTINCT FROM CASE
           WHEN turns.turn_no=e.first_recovery_turn THEN
             CASE e.model WHEN 'thinkingmachines/inkling-2-mini' THEN 429
                          WHEN 'anthropic/claude-haiku-5.5' THEN 429
                          WHEN 'mistralai/mistral-5-nano' THEN 404 END
           ELSE 200 END
      OR d.boot IS NULL OR d.receipt IS NULL
      OR d.receipt->>'signature' !~ '^([0-9a-f]{140}|[0-9a-f]{142}|[0-9a-f]{144})$'
      OR d.receipt->>'public_key' !~ '^(02|03)[0-9a-f]{64}$'
      OR d.receipt#>>'{document,boot_id}' IS DISTINCT FROM d.boot::text
      OR d.receipt#>>'{document,standing_job}' IS DISTINCT FROM j.job_id::text
      OR d.receipt#>>'{document,standing_request}' IS DISTINCT FROM c.request_id
      OR d.receipt#>>'{document,provider}' IS DISTINCT FROM 'openrouter'
      OR d.receipt#>>'{document,outcome}' IS DISTINCT FROM 'response'
      OR d.receipt#>>'{document,response_status}' IS DISTINCT FROM r.http_status::text
      OR d.receipt#>>'{document,request_sha256}' IS DISTINCT FROM c.request_hash
      OR d.receipt#>>'{document,response_sha256}' IS DISTINCT FROM r.response_hash
      OR d.receipt#>>'{document,generation_id}' IS DISTINCT FROM r.provider_id
      OR (turns.turn_no < e.first_recovery_turn AND
          (r.cost_microusd IS NULL OR r.cost_microusd < 1 OR r.cost_microusd > c.reserved_microusd))
      OR (turns.turn_no = e.first_recovery_turn AND r.cost_microusd IS NOT NULL)
  ) THEN
    RAISE EXCEPTION 'Sales 1000 original parent history or billing differs';
  END IF;

  IF EXISTS (
       SELECT FROM pg_temp.sales_recovery32_scopes s
       LEFT JOIN arena_ops.approved_scopes a USING (scope_sha256)
       WHERE a.scope_sha256 IS NOT NULL
         AND (a.enabled OR a.purpose IS DISTINCT FROM
              format('Sales 1000 recovery32 disabled group %s %s',s.scope_no,s.phase)
              OR a.slot_count IS DISTINCT FROM s.slot_count
              OR a.max_spend_microusd IS DISTINCT FROM s.max_spend_microusd)
     ) OR EXISTS (
       SELECT FROM arena_ops.priority_audit p
       JOIN pg_temp.sales_recovery32_scopes s USING (scope_sha256)
     ) THEN
    RAISE EXCEPTION 'Sales 1000 recovery queue scope is enabled, changed, or already used';
  END IF;

  IF EXISTS (
       SELECT FROM pg_temp.sales_recovery32_batches b
       JOIN public.collection_selected_slots s USING (batch_id)
     ) OR EXISTS (
       SELECT FROM pg_temp.sales_recovery32_batches b
       JOIN public.collection_jobs j USING (batch_id)
     ) OR EXISTS (
       SELECT FROM pg_temp.sales_recovery32_batches b
       JOIN public.collection_calls c ON c.job_id IN (SELECT j.job_id FROM public.collection_jobs j WHERE j.batch_id=b.batch_id)
     ) OR EXISTS (
       SELECT FROM pg_temp.sales_recovery32_batches b
       JOIN public.collection_vault_dispatches d ON d.job_id IN (SELECT j.job_id FROM public.collection_jobs j WHERE j.batch_id=b.batch_id)
     ) THEN
    RAISE EXCEPTION 'Sales 1000 recovery child batch already has selections or work';
  END IF;
END
$validate$;

INSERT INTO public.collection_evaluation_rosters
  (batch_id,namespace,purpose,route_map,slot_caps,canary_slots,max_unique_requests)
SELECT batch_id,'evaluation','evaluation_chat_v1',jsonb_build_object(model,route),
       jsonb_build_object(model,assignment_cap_microusd),ARRAY[0,1],64
  FROM pg_temp.sales_recovery32_batches
ON CONFLICT (batch_id) DO NOTHING;

INSERT INTO public.collection_batches
  (batch_id,mode,harness_commit,scenario_ids,models,prices,budgets,experiment_terms_hash)
SELECT batch_id,'live','710f23f26484a49f71d22547100812c91faeea7a',scenario_ids,models,jsonb_build_object(model,0),
       jsonb_build_object(model,assignment_cap_microusd),'sha256:1655fcba4ba721aa1559c073e1430853450b1771ebf2dea7c74c5a74c4768df1'
  FROM pg_temp.sales_recovery32_batches
ON CONFLICT (batch_id) DO NOTHING;

INSERT INTO arena_ops.approved_scopes
  (scope_sha256,purpose,slot_count,max_spend_microusd,enabled)
SELECT scope_sha256,format('Sales 1000 recovery32 disabled group %s %s',scope_no,phase),
       slot_count,max_spend_microusd,false
  FROM pg_temp.sales_recovery32_scopes
ON CONFLICT (scope_sha256) DO NOTHING;

INSERT INTO public.collection_evaluation_recovery_links
  (batch_id,slot,recovery_assignment_id,parent_batch_id,parent_slot,parent_job_id,
   parent_assignment_id,parent_attempt,parent_source_digest,parent_request_hash,
   first_recovery_turn,workflow_depth,per_turn_provider_caps_microusd)
SELECT e.batch_id,e.slot,e.recovery_assignment_id,e.parent_batch_id,e.parent_slot,j.job_id,
       e.parent_assignment_id,1,e.parent_source_digest,c.request_hash,
       e.first_recovery_turn,e.workflow_depth,e.per_turn_provider_caps_microusd
  FROM pg_temp.sales_recovery32_expected e
  JOIN public.collection_jobs j
    ON j.batch_id=e.parent_batch_id AND j.slot=e.parent_slot AND j.attempt=1 AND j.status='failed'
  JOIN public.collection_calls c
    ON c.job_id=j.job_id AND c.provider='openrouter'
   AND c.request_id=format('eval-%s',e.first_recovery_turn)
 WHERE encode(sha256(convert_to(j.job_id::text,'UTF8')),'hex')=e.parent_job_sha256
   AND encode(sha256(convert_to(c.request_hash,'UTF8')),'hex')=e.parent_request_hash_sha256
ON CONFLICT DO NOTHING;

DO $postflight$
BEGIN
  IF (SELECT count(*) FROM public.collection_evaluation_rosters r
      JOIN pg_temp.sales_recovery32_batches b USING(batch_id)
      JOIN public.collection_batches c USING(batch_id)
      WHERE r.namespace='evaluation' AND r.purpose='evaluation_chat_v1'
        AND r.route_map=jsonb_build_object(b.model,b.route)
        AND r.slot_caps=jsonb_build_object(b.model,b.assignment_cap_microusd)
        AND r.canary_slots=ARRAY[0,1] AND r.max_unique_requests=64
        AND c.mode='live' AND c.harness_commit='710f23f26484a49f71d22547100812c91faeea7a'
        AND c.scenario_ids=b.scenario_ids AND c.models=b.models
        AND c.prices=jsonb_build_object(b.model,0)
        AND c.budgets=jsonb_build_object(b.model,b.assignment_cap_microusd)
        AND c.experiment_terms_hash='sha256:1655fcba4ba721aa1559c073e1430853450b1771ebf2dea7c74c5a74c4768df1') <> 9
     OR (SELECT count(*) FROM arena_ops.approved_scopes a
         JOIN pg_temp.sales_recovery32_scopes s USING(scope_sha256)
         WHERE NOT a.enabled AND a.purpose=format('Sales 1000 recovery32 disabled group %s %s',s.scope_no,s.phase)
           AND a.slot_count=s.slot_count AND a.max_spend_microusd=s.max_spend_microusd) <> 11
     OR EXISTS (SELECT FROM arena_ops.priority_audit p
                JOIN pg_temp.sales_recovery32_scopes s USING(scope_sha256))
     OR (SELECT count(*) FROM public.collection_evaluation_recovery_links l
         JOIN pg_temp.sales_recovery32_expected e USING(batch_id,slot)
         JOIN public.collection_jobs j
           ON j.batch_id=e.parent_batch_id AND j.slot=e.parent_slot AND j.attempt=1 AND j.status='failed'
         JOIN public.collection_calls c
           ON c.job_id=j.job_id AND c.request_id=format('eval-%s',e.first_recovery_turn)
         WHERE l.recovery_assignment_id=e.recovery_assignment_id
           AND l.parent_batch_id=e.parent_batch_id AND l.parent_slot=e.parent_slot
           AND l.parent_job_id=j.job_id AND l.parent_assignment_id=e.parent_assignment_id
           AND l.parent_attempt=1 AND l.parent_source_digest=e.parent_source_digest
           AND l.parent_request_hash=c.request_hash
           AND l.first_recovery_turn=e.first_recovery_turn AND l.workflow_depth=e.workflow_depth
           AND l.per_turn_provider_caps_microusd=e.per_turn_provider_caps_microusd
           AND encode(sha256(convert_to(j.job_id::text,'UTF8')),'hex')=e.parent_job_sha256
           AND encode(sha256(convert_to(c.request_hash,'UTF8')),'hex')=e.parent_request_hash_sha256) <> 32
     OR (SELECT count(*) FROM public.collection_evaluation_recovery_links l
         JOIN pg_temp.sales_recovery32_batches b USING(batch_id)) <> 32
     OR EXISTS (SELECT FROM public.collection_selected_slots s
                JOIN pg_temp.sales_recovery32_batches b USING(batch_id))
     OR EXISTS (SELECT FROM public.collection_jobs j
                JOIN pg_temp.sales_recovery32_batches b USING(batch_id)) THEN
    RAISE EXCEPTION 'Sales 1000 recovery registration did not remain exact and disabled';
  END IF;
END
$postflight$;
COMMIT;
