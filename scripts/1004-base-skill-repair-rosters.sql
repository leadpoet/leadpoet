-- Evaluation only for Poet-26B base-skill-workflow-repair-2026-12-17.
-- Registration selects no work. Each starter pair and each audited remainder needs a separate queue selection.
BEGIN;
SET LOCAL search_path=pg_catalog;
SET LOCAL lock_timeout='5s';
SET LOCAL statement_timeout='60s';
SELECT pg_advisory_xact_lock(hashtextextended('lab-arena-claim-control',0));
SELECT pg_advisory_xact_lock(hashtextextended('collection_claim:finney:71',0));

CREATE TEMP TABLE eval_1004_acl ON COMMIT DROP AS
 SELECT nspacl,has_schema_privilege('lab_arena_owner','public','CREATE') AS had_create
 FROM pg_namespace WHERE nspname='public';
GRANT CREATE ON SCHEMA public TO lab_arena_owner;

DO $register$
DECLARE
  -- Full ordered 986-1003 skill cohort. Later Mini recovery guards remain separate.
  prior constant text[] := ARRAY[
    'pool-d7a28778da9dc48513c81f348e2f425706791f7ec3434abf7eb2187410f898d7', -- BQ
    'pool-c790079fbfcfef2e748a1dd7c95fb62aa607b379c0e3198fa556273d26fc22bd', -- BW
    'pool-0304d7427a587869a8d9f0970dfd6d17862af481270c13fe55a9760e397fe3e7', -- DR134
    'pool-ba46a79f3b1d8ac8ef823818f132bc9feba794fc0d21463b32f3cee214a981fb', -- DM134
    'pool-165aec7602819046fee865be4e43d87fd99be9122d8ea59f82bfc88cfe2fcb26', -- DW134
    'pool-fc11a2e07d1ba79acd6dd57ee54d93556d9ad1a718a1752b46d41f6600bb9d2f', -- DR129
    'pool-b23983a3df17ca093179d8b1ad27b913035bf42149c3311be360e072050ea018', -- DM129
    'pool-d1bcb6c47a0f8878311e6abf40de5af4b5be9a0847d8f5d70baed0d9f9850b63', -- DW129
    'pool-6387e36885251826d0a2ed183bf71b4734fd34be197212893ac2530474243b19', -- DR132
    'pool-469ba07c8a55142b9231c88982b6a638773613db890bb1e9b4be6bc26c0ffc3c', -- DM132
    'pool-871e40c1493b81245f2a14462ad83e6ea287ba387d119cd12d78f5461cbfe72c', -- DW132
    'pool-8d3bbc249b81de23df746dc3541a68c35af0bd3875239de90695ee4cf29a4577', -- DR099
    'pool-9c723c945fffe8328a2195e787859c30b8aad1b3239200e80ecca546b816dad5', -- DM099
    'pool-6b0add7dc71081ca7e357a80523bb1285518c23bbae5308a9b1f5189cf287e8f', -- DW099
    'pool-178a1e8f1361d39667beedbdbebcb0d29bc1f927c93a7979b982c850dbb7c941', -- DR121
    'pool-ab2c79240988eb47d6bc76e5481b973d2b25e9b2bc0dcb33d34cee189a04f4bb', -- DM121
    'pool-9d190674187a04a98086d29fbd855a62a3de2bf87d05f379060d443de2f856b6', -- DW121
    'pool-60f3892f09aeabf5471d24f8fe29efbf40fec2618cfc517d0b9ab1e9addfc90e', -- DR125
    'pool-4511fa2d35fb42db96fe8ad5dc0959e1af81918d90ad5eed33d8d8d29bf579b6', -- DM125
    'pool-bbc98ef53507fe2f55ab93cb9a76cdba44e1215da33c5ddd3f765a444d81ef03', -- DW125
    'pool-644e96c8f4f5d6116801e8f41533af76b8a385061fd67ae6a8d621dfc5f1a646', -- DR097
    'pool-b2234e5242714d0405fd7784df34135456828fcd3828738748aeea60c58919dc', -- DM097
    'pool-e3e1778b19122e1f9423253e7170b0d31726e7365b683758370a4e6bbac90f4c', -- DW097
    'pool-f8d76cab3376bfa37f43df39d95db3f3177a4bb0638451492a60ef76b203fa46', -- DR135
    'pool-81eadb0733c0c5e41ba37615aa1227666f6988ac681034e3957d7d9f03dd2a09', -- DM135
    'pool-aabe5f72f79c86fe157462b24a5478f6c8e92ae406505cfb770bdc5538d45338', -- DW135
    'pool-385d7725cf66b9ef9c77a55a9cf8e294a59480c77a68e5a61dffe50d56f5329b', -- YR134
    'pool-d6beb05c6a53ccf9eb03ca87a220045b72d9940977dbbea9a0a9f10b2f2020b1', -- YR135
    'pool-be8e1261cc76d53d6e8ecc887864d6c0c9a7fd1a368d59a6b3c1e7eb8c49902c', -- YR129
    'pool-516ba5acf2c7c19f9b69d961824ffce06088bf404fcbf95233417bdb41f9c947', -- YM134
    'pool-ea52753605949767bdacb0a3bb44bea5a31dc08330ca86fbc065b11460ef5158', -- YM135
    'pool-28533f5b641c3d722727b258c73957aad8ae2c869695c014b85178e7ec51b18c', -- YM129
    'pool-5e7157aedc83fa8f0bec09634abbb23eaf647d483e379ef9824c84e9da261463', -- YW134
    'pool-6c75559e49e57c4a99a1443c469a93f615a49b0bde35c906dcf27b9de115b017', -- YW135
    'pool-d8e1159bb71036eaf38d03468cd968d2dabc7099e7a5cce5c50462604a08a473', -- YW129
    'pool-74940dad096696efc6cabeb4e080f5983d7d94c9899ecfab05bc78a532e182d4', -- MC1
    'pool-867e5dbd1f5cfd8e056ea7a3416fe9c682e0f1f03060f667732ac604bf11352a', -- MC2
    'pool-53c0ab5542e501f9d25eb40bbbd372b17b10f115e0771547c82e7ab0dd4f0a6a', -- MC3
    'pool-6e1bc0f918a2011e9524df23a363147c06d7e970410837b9e6f85e8b59539c16', -- MC4
    'pool-d4c51b888317732b33d6cada70bbf0d9a908fba7f2cdf3cbc203a21eb18f488a', -- MC5
    'pool-79aa6ef7b0ccb73903ce1c35c566f7066825703abdee6c2264ae823874b5020b', -- MC6
    'pool-5b74bad92ed32e68a438d091a6d503b445b5f2f6b54c0da62e9cc1ca5203641c', -- MC7
    'pool-9ab6d22e6430cd5a16ef6163479ab7bede151f1bc17e8a02864bcc849e50563b', -- MC8
    'pool-2ee5324005ba9aa39d890b738a1b020226d575fa10745336875b09ff035ac303', -- FW097
    'pool-8a5ff081e55299d3d23d4a2d4606d427ddfd0dc3e27ce98ba7b80412cb157b55', -- FW099
    'pool-1bd461066075b6d437f7a472337e18799666de4aa07522d69453f9db52f688d3', -- FW121
    'pool-124d25d63b462a367199a700195b6a2c532f906821c0300b334dcbfaa1944ddf', -- FW125
    'pool-f1ff47a72bc53a6fa78d0882727bdcc4e4b2c451f2d88bbb0faa35b5d603e814', -- FW129
    'pool-64fc6e22a6faa88203f7c62be36487e3c8f85f561ea17e49b6e71c721c0f197d', -- FW132
    'pool-21cf6bd95ab96e784d8b4653b91e06e05e6290fd184c8f399576c125100215df', -- FW134
    'pool-a055c8776dbd0db97ad51f363e41926f7f48debe455ddd252418d1aa27a44eea', -- FW135
    'pool-a4542421d40a494c56a9d32e5241e6ef035c0f1f0ae07dc14695c815af6b5246', -- CQ134
    'pool-dd54c5bd47877283776b9267cc70376f496f97bac727f70c832bc0ceb29d19d5', -- CQ098
    'pool-4aaa913eaa8de89ed9565c5f19aeb19cba3aeb799c9c604e76f547680cb0da11', -- CQ154
    'pool-0e2ee58ad6ecf54b86c4fbffde498a17a1662ca8c57e5acfb5e76582c37f831a', -- CQ256
    'pool-2a3b9cf9ca3196469640fa3768ea7c9785dd43962be1aea1aaea57b2b4a8b160', -- CQ129
    'pool-5dc946a56e197002bbac297a9e2901476c610816ff5e7346052f005b91e8420f', -- CQ121
    'pool-48b1a09327db1c109c11bc25b6eed47086146f9779e2b3f67d159ca7901c9aba', -- CR134
    'pool-f35ecb82aa7a2f47f0a8ec2bd7de240b665547df6f7c3f7fb5ce4b184f566590', -- CR098
    'pool-79e3ce18e77f88610988251364e193a1d0c4ded04bebab812ba2db383026aadb', -- CR154
    'pool-a431adbbc9f3490ca558443eac789f6d784c49f776834e47dcbd240e51d7568a', -- CR256
    'pool-2f1eb3194452a03bea68b458e3e75cef551dabdd13e967ec91d08883a2615f4b', -- CR129
    'pool-379482cce06bafdf6f9b43fed35be2dd03addd37110563ffb67abe8d3fbcb238', -- CR121
    'pool-a94c812f72779d2d4bb7ae68d8ef38bfa5a1337f27b349f0858ca634761ba9be', -- CM134
    'pool-5056b827ce376359b9976dd3731b1a8ee061754e883cb8ddb9ccab6965970dcb', -- CM098
    'pool-8eecbcd72169e80ef618c2c052314ca1125f7991edba364a77b4b3fde83016dd', -- CM154
    'pool-809d7010f2c411bfec942eb55af421eabe1c0490c7ab656e5b80ce4ec0630a6c', -- CM256
    'pool-613c826bc98a1ad479a72439cc3f7ec2534b535874a57b43920a4d9b016bf18a', -- CM129
    'pool-d1415311164e8db0f6abbde1b892544b30deabb641f20ac57c9231dd1d71b6b4', -- CM121
    'pool-38a027e38317e02f67cf132ca078615ebc0936050373523eda020d5e5123bf6d', -- CW134
    'pool-772cacf9f6277d6ac256ca745dd40523c07397143049b51ea7a50fdb07c1d2a4', -- CW098
    'pool-9771d87ba259f1e5cfdb015dbec3305ad5ed51b6cf87a4c79169bd3fbfaf937e', -- CW154
    'pool-62216ff56a1f66ec564b19ef1c931ce1275383eb2de2c96e644efbf8e2f64cbb', -- CW256
    'pool-610e99da8c5d7cc33989d36797b90b5c9cb56aeaf263bc3f18062886b099d730', -- CW129
    'pool-f67e81cbde9882ae97501d07c23d1e37faa25fa844b5b1f5b7f37c19c5e85d06', -- CW121
    'pool-4558b964bc1b1575c2e744eeb47d4b6b1b4fba74ecb21adc3009302c3fbf9b73', -- MF1
    'pool-40b4d9f63cfd8be3c9b817ff3f889d56738669793fd4be0dadf3dbd9c642750b', -- MF2
    'pool-b41d42568c87dcc80b554405b42e69a526fe26f80db07b3986c6ab8ac6d8f3c7', -- MF3
    'pool-61d58a7b280668ea3e9c1faa4a8c420e7f23713b0f3c08376add5950f1d17d22', -- MF4
    'pool-c97f11eda118320a5ea910b2c411c3cd1d7853a669178296a924f86bd38046ad', -- MF5
    'pool-84b067d693785dd0c8d76d95c58086128157c287c15ebc19741231b6d0485df5', -- MF6
    'pool-319f53ced020a9feb38e760025c5ed686a967717f9134292ad3fb74bd92e0bdc', -- MF7
    'pool-89132d7b6914d14ecb00d054776dd8d932f365c21e612bff5572f11026737293', -- MF8
    'pool-abb9521fe98037d00d7e7859612c109aa53015d514544db9cd06f9cf26924cdb', -- VQ1097
    'pool-3fb172afed824cdb4737db7c9f942b98a92cdb34f1fdb2239606b79ec66eab57', -- VQ1098
    'pool-962a7b3340b41671f2cda0043de21d4603e050b6dc3af8e3704cf839b3e42cd9', -- VQ1154
    'pool-13b77b9dd4a85d06a0bafbdbda0f2f64497c86119d6441aa7d9afaaea6cbbd97', -- VQ1256
    'pool-62ce815f9e0d20537805e49b85b35245efc15308064a207936ac43623dfb4f03', -- VQ1099
    'pool-fc18cdf38149ca448f774a22c0984c0fa59a40b367d33f2776b888034f0a7e96', -- VQ1121
    'pool-bf8e17085b8399c55675559ef00648ab67bd520c6baf9dcf35c9344625c36ec3', -- VQ1125
    'pool-349ff27ed6d13d521004decf4c7b8ca8fdfc1380cead2b901af3ac02bc0914d1', -- VQ1129
    'pool-6f78ac927d750f210e5eaa1203af47179e95c4f89cfdf51cbe79ec2aa180682a', -- VQ1132
    'pool-bc932f66dacac9527510d3cd4eeddf8c866d8590499790f3853c369ead5fb945', -- VQ1134
    'pool-54573fe62603a54ab6d3c208ff884733cb9431a2ae2aeb8433513680fa33a342', -- VR1097
    'pool-3bf4c7aa89747214e52d5d1e4b4fdfc21694c7ada75f46a33c77ed13d885010b', -- VR1098
    'pool-39912bded7544e07afa46db28d56746093b3d55ad50e6cfe864f70321c2ce668', -- VR1154
    'pool-3f88981fe51eb9f1756b8ca50fae45d647a565213cd98c8e093ee0bced70bee4', -- VR1256
    'pool-7e4444d66a18462ee23d90cb8485236929a7c0eea354c7fc1d1bed1ee449b8cc', -- VR1099
    'pool-770461638a5091fcc0c9052114f9c2d9fb4e31102a86050e2cb4b7dd84f26ec4', -- VR1121
    'pool-18812949fb701d008e2cff48b69f6cf840896dc2bf9928e625f287ea4d9a0d0c', -- VR1125
    'pool-ccb3abd500b4dcb575c547df1b6ffaea594a20d132276e8ec6c742164035eb52', -- VR1129
    'pool-0f670251e00c16128459b29c0a1d792277d69a9c4d1ea4b82cff2030524c9198', -- VR1132
    'pool-d891a1dbeba7bf2eb6ae8d8515518e06cd90b6a1da60422d7e928322b4e7b3bf', -- VR1134
    'pool-74c936987afaf290238d0857bcee05f2ea603ac139ead3a183b88aaa33d70a5f', -- VM1097
    'pool-858beaae368fc2c38bffce65ead3602b9a0a0286e62ca4e18d3b10933e874ad5', -- VM1098
    'pool-150d259fbf79a8842351a24600666276a543654e368da8aa5cdd1dd1ba6b1411', -- VM1154
    'pool-01f13ef5ea38317c91debc7052ce7b3da1895e4322a2253625b6d2f478f0f7cc', -- VM1256
    'pool-940f393cb68e253010bc613e243081f57d2355d68120b9eb5efb75a231de5d1b', -- VM1099
    'pool-6150666dc2e1ccd8b82afedd90671fb4167daf9e81239b9f244c843d7e662ff0', -- VM1121
    'pool-f6dd94ffb83cb7fe910face14df99bd780af0e6756a2b3814042882060d8fe7e', -- VM1125
    'pool-d82c164ea7db17a4d4be0230f3175d3f5561142ef277585bc8b6c5431f95bfc8', -- VM1129
    'pool-e3f187cfc3719504271befd7141e0e9d35fe6d1776e63274f9fac69cf9c7aa91', -- VM1132
    'pool-07413396c1f62444814b3be7891404bd751ce4893d1049b0285c14ef934483fc', -- VM1134
    'pool-7c6278833d7fcdd243a9b31bc98c76f2f6283a92d7f194d44ee2858c17710847', -- VW1097
    'pool-9b4ac8201fd0cc44e4d58c0060c9ea149c51f3bcbac6c5bb492c6b6a54976a63', -- VW1098
    'pool-fc8b4886200bdda7d53fbcf990a7467671a93ec7461ad5fee31b44cf2339c1cb', -- VW1154
    'pool-b3b4f5095ece9b0d5de42398e8c1fc5f98019ebb8983ec3f1d49663032d30b4d', -- VW1256
    'pool-7b66d004433ff9e5bef78d541981dae9c9a789bb73e9a640ecd8d915065ef80b', -- VW1099
    'pool-c61de9a1c7efdc7346bfa7dc43edf3a9b8c369f96e2678e6a90e8418764c36e8', -- VW1121
    'pool-b62aa1dd53878abca6ef20c42969b91924290f5ba639dc496588dd986208d833', -- VW1125
    'pool-849baf8c1dda03dd5efb9aa0048efeb950acb5e18ec6b9e8ab8e684f4d820bdb', -- VW1129
    'pool-d89cd688a04f8f2ca145beb745513ad61221174161401bc0f37c66507868c11b', -- VW1132
    'pool-57d2760c5b219ac562c72b32d110b2fb09970eb848a65d661e5d699f4439d423', -- VW1134
    'pool-d49126bb8bcc3e77042d0f761fd162e16481cbe4cda5a202dc48eb5033fc2c87', -- VQ2097
    'pool-948be2478df4a8175d6521dab3a57392ec21b3f43dda95787230532e10a3c405', -- VQ2098
    'pool-0d9e16158034e92fbb8fdcf47ed28af9bd2378c05efd1350605187cc1c500af2', -- VQ2154
    'pool-7f3e3adf385fd48d385d152fff7f0d601d4a40924c227900a7e08f0890fa43ab', -- VQ2256
    'pool-d8723ca64504a1485a3cc3241a0002b73db3a406f5815af80f7f5edd4fb8f4f1', -- VQ2099
    'pool-b0efaa3c2c9fd13fd12fbcb691c048305d9ea737d7034373740fe170e212815e', -- VQ2121
    'pool-31695473fc29b55903fe1689c1f1f560fff91ae93b86ed12a161f434273868d9', -- VQ2125
    'pool-a23358e3a6f329354323bd3b411795ae1dda872d4690ca48fe4133917df7d68a', -- VQ2129
    'pool-1b1bf0790772197d3ac04c270cb54aeb134ba98e11d52692255586fd9bdce77b', -- VQ2132
    'pool-1002f8bbbee1f74c597e1d42b3d5765cbf24bbae848e2084466a365a8a3c936e', -- VQ2134
    'pool-83c2e0560ab1f531f05185d808d3034b99834771b30a3584f9cdc13fab60767d', -- VR2097
    'pool-145387b7a2e0e8c877b26a294a13ad5ece71a7be4fc81ae03de1923fbb39c9ef', -- VR2098
    'pool-ccb33fae5c3aa1307ef0d51cc54c25812fa986974c776749e3f11d8a0fbb4219', -- VR2154
    'pool-0d41bfea8123890ed27591806785f6a1a115601986b09ea9f201a26b4e622415', -- VR2256
    'pool-593b64ef90e84026bf8202f8f0ec1e99dbab025a7c27786d586882c5f67c5e37', -- VR2099
    'pool-df76069e9d493929cefb3756ec28a7a359fe6c7157c0d267538c392764557046', -- VR2121
    'pool-19204278b1984a16361dc0a19385dbbc8ffc0d56445e5244fd1ffc1efc4ebd12', -- VR2125
    'pool-91a67b0bb01e1f1ceaa91e1aa237baa95ead01fcaf16976e6f1d9b1e83452bd1', -- VR2129
    'pool-a736e62c1f8153ba6fa6ec104521a7832001f3a957764b543048c23fca927959', -- VR2132
    'pool-e8755ebb4fb0fa3d27bb35b235bbb94c04e5aa52f2f257c983e110416cf47024', -- VR2134
    'pool-86dac8902af72ee85bdd7f1f9eb190d36d5b41884b0091beb9eaeedb68baf94b', -- VM2097
    'pool-197b2e63d6c18446ad0f06b8d7fc0f1925105a09b0786fa6568b2fc80da02425', -- VM2098
    'pool-4b8a69feaf55278a58684411482bb1b8ae7b0779a9b013e49ab7bf99bc901dcd', -- VM2154
    'pool-64d344cb7a3582d9985b884197809f95788da0adaaad9da102c7290667a27d03', -- VM2256
    'pool-22e612665927daddba24cfc5831dd992ca8830e26ebd1f1198e3af90669309c1', -- VM2099
    'pool-a60117a48be3f93c9e7c06b096aafcd2f18d41fa2a4de9028811a591167fb671', -- VM2121
    'pool-cebed67eb81153d648529927b3056573c186e13c249f71d5188a675013855c86', -- VM2125
    'pool-25d9e34e0dba06c79cb9ff65780d0a5baf870b067cd464032d62913a466b79c4', -- VM2129
    'pool-2feef2f5b6174ddb2b95ee3e8ca04e70558c2f4810936f68604bfef42ab78801', -- VM2132
    'pool-febec955090f04ebac480c6fd812605b46d4de54b28c7f4d42b63101214fff81', -- VM2134
    'pool-6e0ca1fcb33b2cd220311c6b29002fa00484021f469c9ee15ad4772f1657fcb2', -- VW2097
    'pool-a763f7f23346f3d142453b5083ddbc4335630422cc620fbbf9400570602a6603', -- VW2098
    'pool-9dbc15d624f1f8a67889c2d1472537b274f2e467da78534d7ac7bd71d0e65b37', -- VW2154
    'pool-94b6d1a381615c297bd5457162f3e715e214f456218b0d7e7c230adc90db18e5', -- VW2256
    'pool-d51b56d5ef133b54b465090d87a4c322b92a184a0f58301582b0960839c712f5', -- VW2099
    'pool-625688c42cb8d102a68c54f93b9f2c80d49e620df278290128115138e0d6d5c7', -- VW2121
    'pool-a24095d943c2467990726de51bdd2f1ac389766ee9818d1a4a21489829da0066', -- VW2125
    'pool-c93c913d250d659f0a1bb6a324051bbe333e4dc49dbb4dea25e5201588afdebd', -- VW2129
    'pool-a8405c2922a04cca9daf398912170f8b9fee3e95743a675ba0354b706fda8a27', -- VW2132
    'pool-22daf19ab727bbd6be74ec4d1dac8b544682074dcdc400b5d137bcd9367016da', -- VW2134
    'pool-6672bfc6f150d28f5ca7514b17c2c39c2506986ed4aed105402478c947a5fdd6', -- VQ3097
    'pool-8b7b4e2ad62dcec1753bd8b4349318c348f75e83a179d1e7124c2217ae25e155', -- VQ3098
    'pool-a95bba414279475f17c0f87181d0f542a7059f08fc61ed16359bfbf44ea97921', -- VQ3154
    'pool-68ca12ce5c65593a6008f57b33843cd09ba42c5d2a59ea85bbdb1b0a9c0aa523', -- VQ3256
    'pool-a79112c77e153525c7b0b9bbd2e83ff6c17a7aa692ef67e8c42801836fc519be', -- VQ3099
    'pool-b876812f30a6eee3f8006fc018ea6aad6e3006800935c1d2176fe57e6193d71d', -- VQ3121
    'pool-5e89aa6d2cf06cf045dbe089e926decc295be5b9558b8b8746cce47396edd5bc', -- VQ3125
    'pool-0c4e060b167fc104cd0bf4014b288aea49c978412eb2953bfff6feb46438b3a5', -- VQ3129
    'pool-2d44bb0533e90b1d6c6e46b51d632f45af3a4e2198468a6fa140676cab1509b9', -- VQ3132
    'pool-e01339de4fe5637d88060cdaf8f0d119b2f4712a14a4f2765116fa5b6634a387', -- VQ3134
    'pool-1046e9af9c9c75c5790233867f586f370f28fda8daf6d4624c69d32331584abe', -- VR3097
    'pool-df7fcd05430b5145f4b094cd6f6fbcc5afa2a8dcd936e54b5add7f9a23625a3e', -- VR3098
    'pool-ccdb2053d8514775c7a79caba9c0c13dfcd50224683f1cb97f818bdb40d422dc', -- VR3154
    'pool-c414deb878888d1db0b3848b5c84fee296768293a82af7815902c992f05789f9', -- VR3256
    'pool-6f5ae42fddbd7175083ef6ac86a7ba08d591b7b1b9279d029149bebfc517ca34', -- VR3099
    'pool-c395cefccf55adec4b89e1454700cacf4f1c47e809b9a880d60a9e196bf8164d', -- VR3121
    'pool-7b44223fd25d7b527560cfcbd20a4d8ffce6f60644d7369ea907b021e5d7b284', -- VR3125
    'pool-2ad1ba8fbb220b62129a61506f2ba1a285bffa4e2ba29bf37ca3540d1440ff25', -- VR3129
    'pool-71c5964525a8ad979ab068e5781b60f602d12a1c96bddc55524d45ad7286fc6e', -- VR3132
    'pool-e42d726d69dcff08501e25b0fb10cb977d1f2b93a53322e2871a239db57a2e33', -- VR3134
    'pool-7354ee72d17f4c79b14a4261ccef5c71c4bc062a821dbc4c3adc88db055cb78f', -- VM3097
    'pool-b20abd4d89c8d773b690c0928d77b883ed63d85f264ee76cf6d68bad39ec5ccb', -- VM3098
    'pool-4b4d29a2c563773ba3f259ec4827c579b87b9251382bee88cd423ee6949cd1ce', -- VM3154
    'pool-11badc8312ed36d155de12e920de2f21003cae6743717230f055fe8be73edb65', -- VM3256
    'pool-46f7b8d88343c1120ad4e22d2aedc3f4959e19289d82ec946e5c180030dfe9ba', -- VM3099
    'pool-2a8b5c6771b5c6f7b28605e22f63a6df668362c2d55d5bfe446410ccd9dd7b52', -- VM3121
    'pool-bde69aa3b999a735c27087108f0f0d699ea44dd50b83c29432f91942ab984752', -- VM3125
    'pool-ea148d175ca26063e81ea1af0430c23ec92b4b77e49f938d46a87461777543dd', -- VM3129
    'pool-472dfb00bd500f7d0b06b9375cdd948e6f8af552506d319ec8cbd0bbe35ff7c7', -- VM3132
    'pool-a9e69c4ea9da68c3b44500001053716e7464817cbadce887b39e7ee8b46333e3', -- VM3134
    'pool-22a7cb381845127fb392ccd0c4cab6a84303efa175735f7d913f83c0c84eb4ea', -- VW3097
    'pool-35deeebc50751a7fc7f4cbc6e398b8a10f7ab082b7836317669ee48f16a3cecd', -- VW3098
    'pool-a1214de61a6bfc216c620e7bd072551990b61bbdcd784c9a56df07c11c21c0c0', -- VW3154
    'pool-896ed83cbe373f15296d85d17c6bad4b2bd1932a120f553004aabc626c49136e', -- VW3256
    'pool-bdb81487c2291033b4d80b9e4c661a8cb0a927d4c16a0553c084412727b0e8be', -- VW3099
    'pool-c5abadc1945c4ad0d4e67ece5f1aee75963ec4c6cc883b758bb9f2886e99c4b8', -- VW3121
    'pool-702af97f817738bc75c703cb82d181a8e6deb65b0cd9de0010dfd65f34ae6cc1', -- VW3125
    'pool-8d7700f86696bd4a6fbf70942415026a8c083f4637030874e9d386c2aee39a06', -- VW3129
    'pool-eb75fa22cd7cb8994fd871e6de52b0403f2d60851a216662581a9cea50b4c8cd', -- VW3132
    'pool-19f7378da22e1cc08fe1dc183cb7867e1914334ef178f4a657fbd2ce5589cb72', -- VW3134
    'pool-062ce988c675809f3d8153f266e7d8062f94bc93a90258ee53cd3441413804bc', -- VQ4097
    'pool-2dfa33680a040af5b92a3a368404be3251258e398fd37806b9dc7d042a3e6ae5', -- VQ4098
    'pool-b82e6ead538769d2db0623c1b1bdc008f8bcc92b90683f8960e321c7b984ea6f', -- VQ4154
    'pool-4cc4b7a592b1d26f6d1edfe12cf45040bee4511e99b7b4aa348e2ed008a1e00e', -- VQ4256
    'pool-85da4eaee0a6e56aca4d1ae44ee758140a678398a406e6a03706797f457d614b', -- VQ4099
    'pool-aacb8149a95bdc2d4450ad52db36295aeaa983391c96bf6b4f1c1f9aadff9011', -- VQ4121
    'pool-48926f92cd61307fad7d67eaf78c6c0c505f46815a14d9ce11f75dfad6727456', -- VQ4125
    'pool-981b063e37d2de3008c64a959de497ddd6bb47c8945f8963efbc6e86f6a369ab', -- VQ4129
    'pool-45f40b5e974ef23679a45e5e154fc3405c22f76080d245b0d9265a9aa4701bf5', -- VQ4132
    'pool-0148e74678756357b79baca927ed846aa498180b899e2da9733dccb678591c92', -- VQ4134
    'pool-a1436043d02eac481e53e086bff5450002d9a7656f43b0bc36458ecc0f6ae20d', -- VR4097
    'pool-23d31848dfcadfa68655061cdee43dd94b4f6282ac914be19fa07ce6d411a966', -- VR4098
    'pool-94c0d37d3a586477e9229c3e473438e9187e320a099b426c9123fc0760fb4080', -- VR4154
    'pool-8a258f90e8bcbced4483d99f68aaf85cfe44d31e4dba20777f5835fe634708f0', -- VR4256
    'pool-c44bc07156c92781ab91bc9e01f362f0fc770ad01d4195acc707f03f2c91e7f3', -- VR4099
    'pool-822d3615e133e40054e5d434d2d311f5d27b5ca5837e3f3b2baead173d37d15f', -- VR4121
    'pool-d9599b6223ab8c0b48b62dc477e63511ebf3fb1c385ec3fc565fbab33bce0203', -- VR4125
    'pool-49b7b0a56548bc90a31a3e0bd3090936090c36556922a71667bb2f5ab2330f84', -- VR4129
    'pool-c42951ced76e7a3f997b801c34130f5097b35bc435d346bd2803445f41ad3c64', -- VR4132
    'pool-6365b6dd6d0d5e94f380ef79b032e022911d68ea56ebd650b9e92406da226553', -- VR4134
    'pool-b27f31c5387538114a8c07d6123942505c6275a7c0cffaa3c7e7ebd4c4c542df', -- VM4097
    'pool-8425f008ed2069017bbe68a0fba60694856f43deca4db6c2286516c6afd97fba', -- VM4098
    'pool-d3fc70b98f158d222f10d2af2f8f836c4fa024d38f2070ee4ab05755f68c7d77', -- VM4154
    'pool-79d8d4c96ea21ad8998f3537849b3829f41075e014ec25fffa632446baeeb387', -- VM4256
    'pool-2266a646d65a912055c0ae04ceb66a84c5454386e744d5509b9809f933c41e0f', -- VM4099
    'pool-9abb82a57a5f8a5d54b5a00f353a08110f2956c0cff917325e60caed688534a9', -- VM4121
    'pool-70fcacdbc95964ba7fc319e5d00e5f37527fa24ad236b49351fd92de1dec6711', -- VM4125
    'pool-cbdb1e938f2d4680dbf650596e7ed439ab0faed6125930508a5ce29e6e583637', -- VM4129
    'pool-17a0c11906abe90d82fef691cff5bd6b5350a32b493da51290f84115b678616b', -- VM4132
    'pool-81fa22c4d780da1cef13ade64673f1c85c7e6398624cadf777d87d55d89f7628', -- VM4134
    'pool-00780dd9babe9fbad4b0f7bcdfb5ae45e012c987b8642c011850274e5e756aa3', -- VW4097
    'pool-c294b40e2952c2f1bdfeab204d05931a8a5189fda46093ebda8cf0e44c649716', -- VW4098
    'pool-6faf2d424366dda6df950f146a00e526e89516fcb300b9b34424cf6421321b6b', -- VW4154
    'pool-2b75992259b79170d280d0be8fc1e5c94d1f82a82b81604fa1dbb8288e539dd8', -- VW4256
    'pool-20bcf620734a6ee2b0ac966c44b8f8dc14da3552ff21946466ce009484386355', -- VW4099
    'pool-d4b6c85953669a09c2479610597771e473a1d279b1f1fe3e4ab32e5d079fad39', -- VW4121
    'pool-4ac6e4b3868126d28c6190428398fc1310bc33bb373869eb8a4ea813638126bf', -- VW4125
    'pool-8c69ccd946d48ba763b9019908a60dfa358e4da41acf70a9c26fb78e95c3bf45', -- VW4129
    'pool-ed645ee8f0a5235d0126a07007026b59bd34cedb0e4863de0ddf193ea05ba200', -- VW4132
    'pool-c42c61f38adcd209f50259569815d83f7b0a25546e4884a8380622d640032f7f', -- VW4134
    'pool-18ecdc82e6052c4082e6ad08edbc904fa4e9d849b10693bda11fc25fec3c730b', -- XD0097
    'pool-5d5e7d21404df65ffafe1211fd1d455e7418290cbda11b6061998bb0328205bf', -- XD0098
    'pool-c0c326e6ac97a2e125cde3db62396d9e75a83308dbaeca8a7abd7ae022605359', -- XD0154
    'pool-2628a1a7ef2c22560220d7a0c2203d05171d6f81177e10925e68085993653854', -- XD0256
    'pool-7ee2a274e546ea35905e4fe674fc01eb6095ee3ae0b2afa44ade8d1c851a6841', -- XD0099
    'pool-479063836262bf12a1b47b47cc637d2a3fdf9cfd8ab872b2ece6373b09f7307d', -- XD0121
    'pool-083897a31beec6fa99a7ecc37112c1377fbf78cf186b88383305f7c684e08e76', -- XD0125
    'pool-a0591e2a6c2c103b1a5cb41937ee8df3e5949ae5bd6df602c36d5336ef8a80fe', -- XD0129
    'pool-a03b3d681097bb462e1bbb4fb66a05cbe495cf3408427e9a115830541f51b7ec', -- XD0132
    'pool-dde7cafbcffe7a4de2fd1b2bb042219d8695c97c500964f2a2ffe555ce12bd85', -- XD0134
    'pool-0f0554ec7dda67a7ac8130840a9bf1adf735afec04d363ae28395e688bd0a21b', -- XR1097
    'pool-312ea73f5cfd07f67b21c20fecf9ec7c4116786f6e629bd441e992048d571b70', -- XR1098
    'pool-54dce862d4a1e50c5e854e7fa4b47d6b5c71425e9c598bb8a32f53ed6e621409', -- XR1154
    'pool-04f3c2a6cd51e5c4c4ae19b8c5b7b4747fc41e8f6209dbba7b0d0222b4f6d3d0', -- XR1256
    'pool-9bc6f5b710d8e6073c0f5ecae971d5569bc5889aa20f613274e70ae399843d7d', -- XR1099
    'pool-3bf4f517f0f559eea932459470035d54fd43e2610cbd9cb51b03e97277af0dd1', -- XR1121
    'pool-fa4a3e7c15fba4ea3d54d608ddeafd96044b4bc26084ccb6812067a33317f459', -- XR1125
    'pool-e70719a4b240c8f1d01dd1c3487b37214c4452e5cf9fc3969626a6281e6d0072', -- XR1129
    'pool-6a2b0f2487aaf5e988da2d9a7f38b894bf67a1044585248e91f82e0aff976fc1', -- XR1132
    'pool-d41b65a3a7429e97d2da3546bb5324dc1130db0fdf961f76e0d52ff7af857cfb', -- XR1134
    'pool-25f31d0e929dc60fc63c00e75043220d376e866d66a6514fc1ec7783060a17e5', -- XO1097
    'pool-f6592e51f658e666724dab1575eb2ce2e5326ad54884c59549d22b0d42120faa', -- XO1098
    'pool-23ad1af0d8d933aae45915042d177b9bb7400ee8b35408eccf358928277f3853', -- XO1154
    'pool-0bf72a0a25f5f60f3a5cbdb006a2f0edeaa7aefe01eb91683abd013694188527', -- XO1256
    'pool-1815a4e39bdf7f6edf2d44614e1f1cfcce6b54844b8b4f56dad0903db0768927', -- XO1099
    'pool-bb240b651379440751a5d32397a0cbefc49ce7b65c6715fe18cb13bbb2ad208b', -- XO1121
    'pool-af989b75348bc6c61b975132360c93dbc9143993ceeb4b169770b911f68066da', -- XO1125
    'pool-da363496663b3eb0dc0a740951f3b388773a0bd110206c2a9118bf86a248550b', -- XO1129
    'pool-5fc9b78ae7d51c1d70fdb1f415fa52b68f3909a4725ceb729572c9f332e84511', -- XO1132
    'pool-9e00f528224df3d7d840d7bdd597acc0f8d22cdedc71ed969a628c5e6f9f8217', -- XO1134
    'pool-183a6ceee9733abdc22153e450259b655090d7f9d2d6becf782e0b46c596774f', -- XQ1097
    'pool-b1142c60dbc51970b948918e880ceb0b3c4af87ac96da8085ca392f4b59f557f', -- XQ1098
    'pool-781ddae33baad9107c71389e9ee982df1840bf2117aa507ce56f70c8ed1b5c8d', -- XQ1154
    'pool-ddbea249cf461e58b0bd8cd51b62d4ddcd18eb67bab89ad6fc72e708bc8086ac', -- XQ1256
    'pool-ec3df44488bfcaf350cff49e850258af7fff04912b5733f0437e7503a9e8b594', -- XQ1099
    'pool-c71f509af3648644d22c4f5fd482f8dfdae2a05b43e03f01baaa9d26f8ed81df', -- XQ1121
    'pool-6d9fdeca8a44f48c7d2386ebc5a79c1271632b4525028cb671b14748715a5e26', -- XQ1125
    'pool-890fcbf1aef9cd0b6a41d4f5aafd6cff57031b4a821f2682f2291b5f21fddae4', -- XQ1129
    'pool-7bfc4b4534f4f90b0dd44055d4f55fa9b8a5840d40dc64bd1e1d635b9cf4cee2', -- XQ1132
    'pool-abdf29651c3e441fe9367bf213a2acc137ab7569f16c7b3d5f43ce08b993264b', -- XQ1134
    'pool-a27859384a8077a084a20fdf8cb45b6b8daab994028d71c1b2a2081413672bec', -- XC1097
    'pool-c2f99d8a70ec03f11ec7ed49d0243db1727d18bad34211886c0d11c85456e6cd', -- XC1098
    'pool-0b5edd4dfb2099783621655d0d1f76bba029c13cc0ea5787f7f4e91619c2e5d5', -- XC1154
    'pool-ea06c058802743ad01eaf8a66835c08393fa2a737c4cd1af8e3942213e8a09b6', -- XC1256
    'pool-303de00567b83b4054566b74dfce63f204af4a628b5273f5f7a775678e492f78', -- XC1099
    'pool-06b6fcede9d678f1a0eaa4c6afa6db21151d0253996ef9d1b7348fb073df4d5b', -- XC1121
    'pool-7b2a4de63f8823d9c65069cd4dc2b9656442b0db3729444eed3f1580996ad940', -- XC1125
    'pool-9dd646fcb519bdcae6bd8156f8e84acd2fc368ff9481877b1298147fea171f9e', -- XC1129
    'pool-74c00ab02c3d69d042fde40e2c40e48d696f54f76181ce998d09ae1739bdba61', -- XC1132
    'pool-ddbdfab2850cfaa247829a739ed47769bcb1f5b76a3412a81a2828a85d5c7e65', -- XC1134
    'pool-78e2a45816430f0be759cc637eed85bd95f0911f8d38ce927df48ed43003d5cb', -- XR2097
    'pool-64021e8fe44f519c72c4b5bfefd0b09789e2cd26d461d1bb74dccd80cdf9429f', -- XR2098
    'pool-b636c93e34e1517bdc2a02dd415ba12ddd023da71d1a5e3f9590bca1d877132f', -- XR2154
    'pool-4d23cdfbca2fcecaa6f485bfc129f3af9d4389a0993868003edf55217def1316', -- XR2256
    'pool-49cae1c94ec0f460f0ed9e91dcacf932adc5cc03ca248fbf6081abe895a2075d', -- XR2099
    'pool-985fd2ef5f50065fbd02815c46a91dd45a779b36359f14a95f5609dbc96fb0b2', -- XR2121
    'pool-c815ba41989907fb297111f2b740e4f87dd796a816ba536a973616ef03f455e8', -- XR2125
    'pool-d2e857e62b7c51b8c9f67301cb209dfe2dee44f620a4f95d8c4a68582f08a944', -- XR2129
    'pool-4195b335608be7548e01391a252c4f440e13c7136e41f361b5bdaa3317175332', -- XR2132
    'pool-ab2f97f32c20b584b3e1ffedf07110d087469ae12730d52eec0b85b10003158b', -- XR2134
    'pool-35bac5d7e79e4a39bba79889f260e6b5d0d5cbd4c4aaba238b7b5628ff91981f', -- XO2097
    'pool-9fb303261e9bbb48bcfd47ffc9b929bb74efc8812b396ab10a1752c3a8b3a0f7', -- XO2098
    'pool-f8ca410cade7057559bb465279cff7b5001474c29874d4c9664fb60bcafafea9', -- XO2154
    'pool-81db1316f6b97387b9018836d67ec7c2d6485b80dccc4a70eae963e23161d750', -- XO2256
    'pool-28a9903b4155c8297f74351873a611a7f6c47b8bd9cccc22364690699b0f3d07', -- XO2099
    'pool-7816effbbd281ed4641128f701aa4f23fb3b610c6e8b42a23a087ce225e6a7de', -- XO2121
    'pool-e51e28ace5e6b0e07a72797aaac3d9ad445d1c2e95391518981033b11f9df00d', -- XO2125
    'pool-4abb8a95e10e5af58d288ad3bb5a0f6cec82fc2070c3d8d0ae39dfacf58546c0', -- XO2129
    'pool-ef43eca69c51f5de9b0ff14c8c4ba70c9577824e563e45cd49d3d969bcbe299b', -- XO2132
    'pool-fa8df30e256e267f5853f0b14e11c0b63527f59b8dd1a063fc282f9fe8f02ede', -- XO2134
    'pool-0bb043dbe01ffe8bdf77b1d8d0133a54224c7a3d43f1d99b74b7cb2a1a271313', -- XQ2097
    'pool-8b9a3a49eb2bcb7f20c96f628ecd8d35a08e1f9e1a9740d0b152272296774620', -- XQ2098
    'pool-fbba45c6a635d9111ae0030eee687be32ab6cd5850ae22f8bce1b593aeaad506', -- XQ2154
    'pool-6bbcfcb3aa3383d7910d946a8a8c739f4f5aea94f3a39a13ecf824d71f1cbac3', -- XQ2256
    'pool-3ba0d24c51537b592195d7df71c24001046d907f51a03127fc90ba3ade234dca', -- XQ2099
    'pool-75ceed723cfb4f6f94026e192570fa2cd78d478d9e18d030088a6d58a73f8330', -- XQ2121
    'pool-034bd3e1d701707c393510c3131232dc74b8a26449ab43a0344058deb32a312d', -- XQ2125
    'pool-380a0a219d6f38d06b4e365cec3233611cee60b6bc9f5cd4364674f7c1475589', -- XQ2129
    'pool-477c7d1293717cc46652b706bbbbd9fba214f533459cc7518605eb2424daba6f', -- XQ2132
    'pool-686469b60d407452db841b7496ea17994e5e03463a43778966b1cc3ff2c165dd', -- XQ2134
    'pool-de9b868adca22632febae34d47e52078f467299902b70f1b8cb68ff6a0d2fa9c', -- XC2097
    'pool-e8a75cc86f569b0fe2df806fa074db24c6a78792631f4d6b8e97b6db4be51132', -- XC2098
    'pool-6a49807fe0a2c2a7ac6e842027cf7f881f2fdec9a6674b115c46dc327639fb5b', -- XC2154
    'pool-99d600da89a9b8e3b40d7d0214afb848175f645d5eaadcc90fd98ee9263dcdc9', -- XC2256
    'pool-35082d3f8d91f3edb2856f9db9d40b8abc998d3540b7875d2d3c0f4d7a523cf6', -- XC2099
    'pool-846dd14d74af9ea7ec4ed061760953477de80ff0a523000b2c24b227310fa7f1', -- XC2121
    'pool-b6067ea43c9ae08e05d617274aecbfec5c69d255e8dd3737e280fbeb82a437bd', -- XC2125
    'pool-28241d10af295f34a0997b865cb2f707cdb1bb86211fd721669b20f7412f22ff', -- XC2129
    'pool-d25b484198254b505f9d724d73968dd748dd60a3e3b27c97836af8132e7ea5b7', -- XC2132
    'pool-b5e0dcad8f8328df7996d8826cf9e612b43a913f9601a7b0b2917f0da5fb27d9']; -- XC2134
  harness constant text := '944ac83b57bd1cbec674d897b1227909f6dda813';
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
  bindings text[] := '{}';
  predicates text := '';
  predecessor text;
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
    ('pool-602cbf776fb9c32490f2f3fee72eb2b61ecbbcde6eb1892afdfc6b99d64685b8','YB1097','anthropic/claude-opus-5.5','google-vertex/global',101000,
     'e3420d335e4ae3ee87337140bddc60b7529c0122e48d1ba0916bcb49a85b9065','fef74bba56289ac0bc909722db8b82a2210d4b743f92240747217060f325bc3c'),
    ('pool-b4aa431f19638e3d47b4111db29ccbea3cd46885a55fef80322c50ef98543eeb','YB1098','anthropic/claude-sonnet-5.5','google-vertex/global',50500,
     'a0ecf86ddbf12c5fd1e1650621d29cd7723184d1bb8e7a2980d9899a3d3c25ac','86eeeb93be7d327dad8eb14869400e67992682008ea886b6071df3f5f0e9313b'),
    ('pool-4c7f47c59b46f0ddd2157e4ff54ee773900a980e2a232a134fbd3a085edbbfc3','YB1154','anthropic/claude-haiku-5.5','google-vertex/global',13000,
     '077e7d8721fd9822b68b667d689453683964126fa5298b2fd5562c63b40f26f1','e7fb2d6d5accf38de7aec6355eb0f61519e71545bc7776508facf1919d7a0334'),
    ('pool-69a482b2e7880dcc636615235f9a11afbb8257e808e544827d4dfd035d826cda','YB1256','openai/gpt-6-sol','azure',80500,
     'f881c058af326e82e483df517f2d9c17bdcbb4622b5f72e68d3411c948b3e292','c86aa2f9ee38b5bf3fa59b915e06252ebec55a8a2e8c0f1bb64247af1d5b19ba'),
    ('pool-c8f1b1160ce6d1b388c5fdc5967fe8eb294fe1ec9d63e50d9c276e97c0ccaf37','YB1099','deepseek/deepseek-v4-pro-0813','deepinfra/fp8',32000,
     '5c46e71ead401c4141e606dcab82793b539bc022c9da0ef35858dbed727c3614','0ba284f9c6e6e20efdeefe61ac5c9607e6c610d0fc64178689996db3da772ff5'),
    ('pool-5911972e5bf5f28bfad5e8926e032f42cf5b00d1c0ee67307edce4b0e49b08fb','YB1121','mistralai/mistral-large-4-0','mistral/zdr',29500,
     '3b125e6541d3cc9a6c4bf8d2f0e98b3082295e71421f6a9f709a15ca0d0181bb','b800d0485ba3efa35115c1218120aa44e4235a43e0ee4caf23c17f005dab7c5c'),
    ('pool-b7e671850d120e5012611c1d3ea8632ffc8f981349065f09fab04440f65d5fbb','YB1125','moonshotai/kimi-k3.1-pro','deepinfra/bf16',94000,
     '79f0ec274137b5b1cf09c30de09842c59768ca11e434b1afdba2b8efc7da94ed','e231bab52d46727b2418ce8cf7e70afa8616fe471f15b958560309fd87aed51e'),
    ('pool-dd803a142e8192c96566f7eac2cf3a23829fd6df26a8af685335e955f7108147','YB1129','openai/gpt-6-luna','azure',7500,
     '332a5777d7056b0e93b018defdb93b728e4c6ce5f2ff208c24188ff0e287a830','8b8488ef4010d3460bdbd6cb0e5839872915acd3b3c9476346cc988e75ed11bb'),
    ('pool-43cf81c17a0de0fef67603d9ad732cb1fc8d28a77c0d78563a524011e11966df','YB1132','qwen/qwen3.8-27b','deepinfra/fp8',22000,
     '8091677b7aaf77fbf75d52506251be328924ce645e630d87a237ef4b2c6eb074','286c378110e7fde92c04b38d967c2272fe8427c83daad0592f905a8f1ac3f664'),
    ('pool-4539823c61fe402702483f48226c9a3ff72e8d6679aabd8eef4e737e35663688','YB1134','thinkingmachines/inkling-2-mini','primeintellect/flex',1500,
     'd2dac7a563a61f55856a562d87a69074d31a8a53b5e4fad139091333f8552c24','0428550eed43833ae10220157584c844ed0bc61b3a5a675ee8afb334ed1b2a4b'),
    ('pool-d7d13d50a2986666e4da731bceca6d2a7d5348d9bb364e189db439ff947b0609','YB2097','anthropic/claude-opus-5.5','google-vertex/global',102000,
     '873ae23e38b079a0ec34d421630c2fd29353e85403f502248f92eecbde38449f','5aa709900c194a466c49bf66d9af879c9d467a82271534ad9bab79f22e7c1b34'),
    ('pool-84f0659fed7be0bdad8e78ebb592ca8b16f2ed5c8bfdca86704a2fa916af34de','YB2098','anthropic/claude-sonnet-5.5','google-vertex/global',51000,
     'c5dc06db1efdc1a35159a85b6bf2ee85e2337fabeefbd43943f93b8edf88c437','0c191009df2902f1155411b41895bad9706b2d47a56c428bcc7c052a4050663f'),
    ('pool-157e362dabf622ba699cd958b811434f54ce34d20ef0fead41ed4e367d6b0fce','YB2154','anthropic/claude-haiku-5.5','google-vertex/global',13000,
     'a791ead245b3c3fe6a43be8367d94ee5e8f2b9c487d8e55ff9e10adef4372632','5b72b0fa723fb03493e23e9f11bb7559c41db97f5168473bb555ecd14a7c4e17'),
    ('pool-181f96e880448b527bb45a1f1ea71d4c5e6d9e5e40033b7bf8e94de8323bc412','YB2256','openai/gpt-6-sol','azure',81500,
     '672f3f5ae931a63e7798aaefada6a840297442b190c071bd268ecb928afb3f5b','55b0d63813c0a8f39b7d79fa08f186461c8a56b4f23bb898a53531c6fdef7720'),
    ('pool-81149338aa65c58d1b99fb5522918fe5c3d6065feddc931a85e3ff69b252acb3','YB2099','deepseek/deepseek-v4-pro-0813','deepinfra/fp8',32000,
     'b0d6ac89f4478af8aedaa045b7dcd3e98d65cb3e6989e35fd94d832fc47f8ec4','3035775a2f427f1f14b408d7590ede52549b11089b0733f60d9c597f6553f57d'),
    ('pool-7baa5ce77c965c9d65ddbd510900f4b62bc7418de8c429835cb9c3558cd4adb8','YB2121','mistralai/mistral-large-4-0','mistral/zdr',30000,
     'b79050d305853d87d4675903ab9ef127897806dda363f7ecaca718a3c2d8f624','813a616d224e6476f89a0b78259992c20aac1392070ca2ce9606184978c974c5'),
    ('pool-dacdf57a17b24774d8c5e9d1a41e7ff86c08a4858cb11103d7b300f8877e86ad','YB2125','moonshotai/kimi-k3.1-pro','deepinfra/bf16',94500,
     'ce4f7c409d026b7bc1a4d96eab730b793be771792ab529092be1fc6c2b1084c6','1acd65531bf35e6eacdc993453ca941a04d9de013d1bc21595ca918a1a04f0d1'),
    ('pool-ce9a81b538cce8ce8a78cea1663569efffc3abb91b653bbe279ff1ca250d69ac','YB2129','openai/gpt-6-luna','azure',7500,
     '3ce3cf0e6f5bd363482f603a0275cd4c2dfe29f5e9b64acbcaa83051debff69b','7be6bb570069f2dadd87339894eba0a6b6ef0752d6983a9a63ec31e9a3f83c3e'),
    ('pool-f65148ff6e0bf0afa943aaf6114c2b807a3f795119b2f8547906f379d6bfb53b','YB2132','qwen/qwen3.8-27b','deepinfra/fp8',22000,
     'aad00f4e75664d09aa5ddb598ab2e32d45da8aa9768660c2c621f5fd435d8ebd','5c117f5968c7d6009c84630093a8a05d81e069d6fcb3506dc4da370b5163a028'),
    ('pool-31911dee7c269129a3cd2437dd7b3f72643de17884403b94c107780da804ff3d','YB2134','thinkingmachines/inkling-2-mini','primeintellect/flex',1500,
     '1d1aa20075b91629c56e9e82446392dbedbaca1fde1ce77940e9d3954756f64b','c892f27b5633ad960973ef1b1414ef92e705a11af904c9df95fd96536b3228f5')
  ) AS pins(bid,prefix,model,route,cap,canary,remainder) LOOP
    ids := array_append(ids,r.bid);
    bindings := array_append(bindings,concat_ws('|',r.bid,r.prefix,r.model,r.route,r.cap,r.canary,r.remainder));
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
    ) THEN RAISE EXCEPTION 'repair roster conflict %',r.prefix; END IF;

    INSERT INTO public.collection_batches
      (batch_id,mode,harness_commit,scenario_ids,models,prices,budgets,experiment_terms_hash)
    VALUES (r.bid,'live',harness,scenarios,models_list,zero_prices,caps,terms)
    ON CONFLICT (batch_id) DO NOTHING;
    IF NOT EXISTS (
      SELECT FROM public.collection_batches b WHERE b.batch_id=r.bid
        AND (b.mode,b.harness_commit,b.scenario_ids,b.models,b.prices,b.budgets,b.experiment_terms_hash)
          = ('live',harness,scenarios,models_list,zero_prices,caps,terms)
    ) THEN RAISE EXCEPTION 'repair batch conflict %',r.prefix; END IF;

    FOR scope IN SELECT * FROM (VALUES
      (r.canary,format('SN71 base-skill repair %s %s canary, slots 0-1',r.prefix,substr(r.bid,6,8)),2),
      (r.remainder,format('SN71 base-skill repair %s %s remainder, slots 2-9',r.prefix,substr(r.bid,6,8)),8)
    ) AS approved(digest,description,n) LOOP
      digests := array_append(digests,scope.digest);
      INSERT INTO arena_ops.approved_scopes(scope_sha256,purpose,slot_count,max_spend_microusd)
      VALUES (scope.digest,scope.description,scope.n,r.cap*scope.n)
      ON CONFLICT (scope_sha256) DO NOTHING;
      IF NOT EXISTS (
        SELECT FROM arena_ops.approved_scopes a WHERE a.enabled AND a.scope_sha256=scope.digest
          AND (a.purpose,a.slot_count,a.max_spend_microusd)=(scope.description,scope.n,r.cap*scope.n)
      ) THEN RAISE EXCEPTION 'repair scope conflict %',r.prefix; END IF;
    END LOOP;

    predicates := predicates || format($check$
        OR (batch_id=%L AND mode='live' AND slot BETWEEN 0 AND 9 AND attempt=1
            AND scenario_id=%L||(slot+1)::text AND model=%L
            AND budget_microusd=%s AND deepline_key_id IS NULL
            AND reward_rate_bps IS NOT DISTINCT FROM 13000)$check$,
        r.bid,r.prefix||'-s',r.model,r.cap);
  END LOOP;
  IF (SELECT count(DISTINCT v) FROM unnest(ids) v) <> 20
     OR cardinality(mini_ids) <> 2
     OR (SELECT count(DISTINCT v) FROM unnest(digests) v) <> 40 OR ceiling <> 8665000
     OR (SELECT encode(sha256(convert_to(string_agg(b,',' ORDER BY b COLLATE "C"),'UTF8')),'hex')
           FROM unnest(bindings) b) <> '6d1b720915094acbc17d6ad6ac22e194c2113fff58e2a7d1965fdd05c78cb8b1'
  THEN RAISE EXCEPTION 'repair registration binding, count or ceiling changed'; END IF;

  -- Require the full earlier skill list in each guard, even where unrelated
  -- recovery predicates reference some of the same IDs. Never edit those.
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
    SELECT string_agg(quote_literal(v),',' ORDER BY i) INTO predecessor
      FROM unnest(prior) WITH ORDINALITY AS t(v,i)
     WHERE f<>dispatch OR i=ANY(ARRAY[1,2,3,4,5,24,25,26,27,28,30,31,33,34,36,37,38,39,40,41,42,43,50,51,52,58,64,70,76,77,78,79,80,81,82,83,93,103,113,123,133,143,153,163,173,183,193,203,213,223,233,243,253,263,273,283,293,303,313,323,333]);
    SELECT pg_get_functiondef(p.oid),to_jsonb(p)-'prosrc' INTO STRICT body,attrs
      FROM pg_proc p WHERE p.oid=f AND p.proowner='lab_arena_owner'::regrole;
    IF cardinality(string_to_array(body,predecessor))<>expected+1
    THEN RAISE EXCEPTION 'unexpected 1003 predecessor in %',f; END IF;
    IF f=dispatch AND strpos(body,format('(p_model=%L AND p_route=%L AND j.batch_id NOT IN (',
        'thinkingmachines/inkling-2-mini','primeintellect/flex'))=0
    THEN RAISE EXCEPTION 'unexpected Mini dispatch predicate'; END IF;
    SELECT predecessor||','||string_agg(quote_literal(v),',' ORDER BY i) INTO extended
      FROM unnest(CASE WHEN f=dispatch THEN mini_ids ELSE ids END) WITH ORDINALITY AS t(v,i);
    IF cardinality(string_to_array(body,extended))=expected+1 THEN
      IF EXISTS (SELECT FROM unnest(ids) v WHERE strpos(replace(body,extended,''),v)>0)
      THEN RAISE EXCEPTION 'extra repair predicate in %',f; END IF;
      CONTINUE;
    END IF;
    IF EXISTS (SELECT FROM unnest(ids) v WHERE strpos(body,v)>0)
    THEN RAISE EXCEPTION 'partial repair predicate in %',f; END IF;
    EXECUTE replace(body,predecessor,extended);
    IF (SELECT to_jsonb(p)-'prosrc' FROM pg_proc p WHERE p.oid=f) IS DISTINCT FROM attrs
    THEN RAISE EXCEPTION 'evaluation function privileges changed in %',f; END IF;
  END LOOP;
  SELECT pg_get_functiondef(p.oid) INTO STRICT body FROM pg_proc p
   WHERE p.oid='public.collection_consume_evaluation_request_v2(uuid,text,text,text,text,text,text,text,bigint,uuid,text,text,text)'::regprocedure;
  IF EXISTS (SELECT FROM unnest(ids) v WHERE strpos(body,v)>0)
  THEN RAISE EXCEPTION 'repair roster leaked into v2 job-row path'; END IF;

  SELECT pg_get_expr(conbin,conrelid) INTO STRICT body FROM pg_constraint
   WHERE conrelid='public.collection_jobs'::regclass
     AND conname='collection_synthetic_key_scope' AND contype='c';
  SELECT count(*) INTO registered FROM unnest(ids) v WHERE strpos(body,v)>0;
  IF registered NOT IN (0,20) OR EXISTS (SELECT FROM unnest(prior) v WHERE strpos(body,v)=0)
  THEN RAISE EXCEPTION 'unexpected repair synthetic-key predecessor'; END IF;
  IF registered=0 THEN
    ALTER TABLE public.collection_jobs DROP CONSTRAINT collection_synthetic_key_scope;
    EXECUTE format('ALTER TABLE public.collection_jobs ADD CONSTRAINT collection_synthetic_key_scope CHECK ((%s)%s) NOT VALID',
                   body,predicates);
  END IF;
END $register$;

DO $restore_acl$
DECLARE state record;
BEGIN
 SELECT * INTO STRICT state FROM eval_1004_acl;
 IF NOT state.had_create THEN REVOKE CREATE ON SCHEMA public FROM lab_arena_owner; END IF;
 IF (SELECT nspacl FROM pg_namespace WHERE nspname='public') IS DISTINCT FROM state.nspacl THEN
   RAISE EXCEPTION 'public schema privileges changed';
 END IF;
END $restore_acl$;
NOTIFY pgrst,'reload schema';
COMMIT;
-- Avoid holding an access-exclusive lock during the existing-row scan.
-- Offer installation and queue selection require successful validation.
ALTER TABLE public.collection_jobs VALIDATE CONSTRAINT collection_synthetic_key_scope;
