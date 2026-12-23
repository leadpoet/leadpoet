-- Sales 1000 corrected wave 2. Only two openings per model and depth.
-- This migration selects no slots. Retain both the pilot and the old version.
BEGIN;
SET LOCAL search_path=pg_catalog;
SET LOCAL lock_timeout='5s';
SET LOCAL statement_timeout='60s';
SELECT pg_advisory_xact_lock(hashtextextended('lab-arena-claim-control',0));
SELECT pg_advisory_xact_lock(hashtextextended('collection_claim:finney:71',0));
DO $open$
DECLARE
  pilot constant text[] := ARRAY[
    'pool-06af2a1072ca2c9b9b7325a24f5aefef058feb953cb7e1d2b5d7cb8031423fd8',
    'pool-166df93f6af34d19273d0f9a60979a3a430783adbeca6c1921fd36743654576d',
    'pool-220540557db6c917e4871cdd9daf37bd05acf23ba55a8ef822814fd7348ac565',
    'pool-36d7580c81cba1633fcc5206b65b74eaaa0167e698ab77e3865d9bc8633a0f11',
    'pool-3b60263b236ee1768a047bff2c33f9fe23f40fd537cab004ddc1d97c54fc1d12',
    'pool-3d3b6427b6218c7751eb40cdc571389e7cb438e416c4118ec8e9326adb6d6285',
    'pool-41f88e6ab6c7be7943430ec1a1117bd42fa41db666d4a9cc8f22d4c33a1708ec',
    'pool-49a2d7257ad1072962b4324007715e76619eda491b7a7fd5c214bb40760893fa',
    'pool-4c6691dcc8118711ac1efdae364e6d35d2d71979ccfa838b48f34ad1f26de7dc',
    'pool-6da354aa9a0a563d64446879ca2178d69a4b4ffbbc5e7a79b380774245929d5b',
    'pool-74abdc5f31c9f6beeeac91e73fc025b239fd8c82fd5388cc75ad1c0e67dbdeff',
    'pool-7f3e913f831fe76e65ed03e3c63465d9dc6af5bac751e8846359f59ff7e9fe8e',
    'pool-85fe22c87171a6232d4906bcae3d1d1f2c7e8d8e3cbecc2657c7af88d2091c2f',
    'pool-87f5036ddd0ecb39d3ac3a58f5291c7e3203b844866359c865117bac9d2d57ab',
    'pool-897b36a889aaa4820d8ad52d97d9e467b4971eb73c96cab6451174308992d9ff',
    'pool-8c5fdb76ea82bd5d7567f85206f8d696aa716f76dfbbc891732752157108fd17',
    'pool-8c892773aa4cc966bffb29eb177ca6d0bde3efc1b6c57fb03304113f2c0bf30d',
    'pool-8d34972bb025fc1364ad49858640c1a58b9c9e17ee5634572e64e6decd88df50',
    'pool-8dcb8fe2bcb472e370dbdce2c4e3625ecfcb9a1d28b9763ad02887b1e4a73748',
    'pool-a137debded0a8c964095742566f99a1fc1252a2a07a50f44281592f3cea43c92',
    'pool-a4f9656e81754067913d42621527eb007563b61985c6af159db24ef914975c48',
    'pool-a8001c5bc04c3e3b685eafe688a7868d3ba1fe5096ccf5a122291644065dada5',
    'pool-b8da9e7b9aab6312ec6ff769e5d59cb809cd4008a047eab2d0c1519103fe7f25',
    'pool-bba657f75cc10c18d711138001358547d1e775055a32a9fc89ab51df97ec62fc',
    'pool-c96a951302bd7ad75646c10c2f55997b18e65169b7c759032341d1f3635febc3',
    'pool-ccf627a225de566a9bebdc9aafaf5ba0e851aa40b012731ef18a1323ce87054c',
    'pool-d64e470bad9491a804348186551589c03d2dbe06fc69836d324cef965be8d3d2',
    'pool-f3ebeaf064ba960f7a9c2981ccdf77b42233a957284e91701e110e2ce1fddc4e',
    'pool-fcb62aa6020e0e65d301c5bb403b914c12bd6ed43cce820c42f327bb1f1a46c7',
    'pool-fde361e62d7849d3dcff137d174c96fdedea09332ac0353db6870eb90f61c71c'];
  later constant text[] := ARRAY[
    'pool-01ef635a9250c01a61665f3e2cd70e6440e38f9367b5171ba1a6bb43c410c7ce',
    'pool-0365b3b72292acb35ef764af30991787445263bf6ea8dd9e6c64436a3084b924',
    'pool-03a0eb72c61a5b1b55047ea8c5d518d51263023e4a5ad9b35552409628071be4',
    'pool-0c8142dbcf7928a170df2d9f6507c54b5a12068d607dc6b0c7e72b3e2b689643',
    'pool-0d049d3acb62839cecaa29361fb9683dfb988d0d99f1e4551df36c5f48c69da6',
    'pool-0d486567e3b4a28ae8430347cd8c2e8d05e3a4b77b1b9c2fdb0497fc2ffcec9c',
    'pool-0f48512b893964007b9302deae1aa2a707be6cca7798988541826189533789e6',
    'pool-11f90896c40d8b968a5985620652a61f55c9b702ca54e6c77fba460c52a2d0b5',
    'pool-12313739c50547448aadd1a0d21ab22e3867e9796fb12d4c60cee204145c82c2',
    'pool-13dbd0018c18c18eb4e8c0077aba2e82012ae3d4f678817083f88e0cd261a165',
    'pool-158e88dc76433b6363915cc6da877ff2b98b5f170d6fa791e2e8b33adbfdbccd',
    'pool-1776f6860902a9fc9fa617e5b4c27ade62230c2eb13192fbb1465fd6bf660fcf',
    'pool-1d8134c50d267b9fa34f3784fe15de204cfaa1afcab11499c45ffa36234bb4e9',
    'pool-20821a139db75a647e32cb2427a379721c95c0409cd3fcb3a1e59b77513251af',
    'pool-218bae2056469216e87bfa2b5540529cb661a4db2f2a56edc26844a0915c864a',
    'pool-2587618bba7c00920b0177a464b2bf016b32605f73365fc37ef7b26e3a8599be',
    'pool-26ea60babf759382f9cdc5773e849530810f4089db0e4a633e5b150b1bac0914',
    'pool-2e54f84f6749027a4dc7b00000aa00417a55c1f171aab468d8f4c59eec6ff5e0',
    'pool-301d07aee3594fc1d07741bcf524548d90679696dbef1f0a14f9e29dd6de58de',
    'pool-30b54ab0d787d1a84fe8c193dc4e57af8fca2fa06227cda03cdd5967fdaf888d',
    'pool-36e940011cb14e64dee84ed3b890f5a57ac474853dd3ad8090668ea92065c100',
    'pool-38f70eb8baa3619d0ae852b89bab67ae8cd7c0a03a80732b4dcb14222e9da2eb',
    'pool-3bcd57eb2c8da8d48ccedf194ab42b21bfc7b2158bb6c7f02b2500198db8f4da',
    'pool-3d2854b805874fa229db1561ef1359c61d771d9a2e1e69125cbdb318672c8207',
    'pool-42a31a474a341bdf387bde263cd30a458dce67e160d906b2cc2af19dc0044ffe',
    'pool-434e9acdefb8520050c30209420dba02bd7e40053aa9aca81bea42383a588fc1',
    'pool-4afe06fffb831b239dc6f6a1bcb2f81d2983a5cbc2a44e62287a3bdd4ceace48',
    'pool-4bfe0dd52943f2d7f2a9dc974b87440a05b1b7d5272bec363ecf53ccc7a65661',
    'pool-4e35178ff674235af2ac0dbbed43a6ad27021a688c1265af7a599967995016b3',
    'pool-558428098f758f492873db334473aa23756423b94955949490b9b8b3616871ce',
    'pool-5690d54a29d13f8d72268396c3042319a8d5637584945f1364abddfb6a5f8478',
    'pool-598e45acb862fb6f07f3833250cd1bb15ab905871b0877aa30a0fcc7dd6d1929',
    'pool-59eefdb0cd599d1e934b010f2882fd31db860e2a0b1d7a4fe77589f7d167d0a8',
    'pool-60e6f38bbab19c999a2bbf885f2a93dbe81460d690885d014c3b0224cda0bd69',
    'pool-61010b6635cad14a4c076c6a55f0565b5769771c771ddb26a79aa539fe42d67f',
    'pool-62525f345636d7136f0061742c158019deebe88adb413597df70c33417cf2ef1',
    'pool-64608552a2ec2d92e7525cdf9fcedc003230168d54b55773a70032c15cdb94e2',
    'pool-662cfe71e6d05c63b88958284e64add7cfe8e9a08e535b2fd564767f4596a947',
    'pool-6a36ce4655da8083e52f56431832febda7d50d61d8e10d22de0a748c4a88ee66',
    'pool-6f2e17ea5a6ce2fef2783f81a02cb6a31e6384614142c5d790766f1afe6d94f3',
    'pool-71a30ca58edb30cdeb4a63f3c0159ca838cfd0742668ff1a8f213c6f3e9545d4',
    'pool-73cc558ae3af6ccd584d74eb864b6fd71fd6e9942fd3a9a63c205a7a22816989',
    'pool-7445611f36a29e9c089a30522973e947fde2cad530504782909d078d2a4cb428',
    'pool-74b473b70db89e021f065f8387b1f29410f10a319ca55a9c6a2fcebffbd2f9f2',
    'pool-74f4344e9242b2ca0f245d5513dc68354842045fccfe801acf45cb46c8ec157e',
    'pool-761e817085e9aa4080b7e309ddb485a7c172c38d5cf82a2030cb1048b86488ec',
    'pool-799e56727b37f162577a936dd9904818512ba3adc6badc2203f01a1005917b2b',
    'pool-79b6d07599d5112fae560c116c242e62753485b674b8e91314580a8cd4b524d7',
    'pool-7ad8473c8ccce369cd1021174029d4bb7ff45bfd67fb760b1dfee12d8178b307',
    'pool-7b061b2b4fb418017cd557ffc9d84ae7a9647dc0e2ce3977ea3e7944dd88220e',
    'pool-7e1055af96778f750747cf772bfc795fe6450d1af3c0e0ceb30760bdb965b30b',
    'pool-7f4b4b6ed16a26bd6d7e58a5b57691850762b67503efc2f4fdabf54e37470701',
    'pool-82f84f270df47ca35023dc951329d0aaf949764acd9f80bcb9ff75dd6ce74bc8',
    'pool-85cf6825e7d5952cfdc8eba8cffd0fe6d0f12d8abb7beb8c33c7bb2a4f67ae47',
    'pool-870c8514fa508168a27368cfb67438b779391da49a67cda48ef41d4e5c069235',
    'pool-88c72596fe25cb13eac881366921f0fbf431806d8c680dae2fd4c0a28b1e675f',
    'pool-8c1d31e046fd57a82dcfd355437d8dfcfbd562b6722011d46d6a91e6bf75d3d6',
    'pool-8f18b96d554ebb41fb70229389ea7b3ff460266c7d4c59dc4ce4d3c7b7abdb96',
    'pool-9388414135e26f597842e8c55b35033eaaeb47cb38b4dfa31cec0174e86d5e2d',
    'pool-93f692c105f055bea98e9faeb1ce007b8a883c1e732d58b20b109cb2900d2a1b',
    'pool-9951357624f5a7246e07223b57129c5f0f468e06022b9d258fe1f749c7598bde',
    'pool-9b50aa04d71486aec0a1b5e1b98baa409054d1a7ffb186becb66b947c2d5b25b',
    'pool-a0502ae6e90459faf954cf303a61046c703ac7e9f4f67ee058a3685410f2c313',
    'pool-a28d5bf9f787f7cc58a901f5acb956215588a7367d33afe72dee409a9ea470d1',
    'pool-a6b5a13b524c621f928f07d7f2da65e635a07a128d482f87e271cd6b981a8c42',
    'pool-ab0b5aa8d87422d12ef35b310d7c1a13650b47e5ab615d796e32360297b18181',
    'pool-b0c203c0e2c309ab9d298ed7917dd036620cb4649aa52a03346b65d8a2f13cf1',
    'pool-b13a6d27ce82051725d916a43f5146904c9e722c73f45db75838f1e85b1cbf01',
    'pool-b200aa39ef472ef2c41264a50faa4c57ab9a9c2e48a90954075a2acc90919073',
    'pool-b2205ffbaf5ba0382ee2e6da92d42434c2a6be47d5da9551bbc0aab5c6c33bea',
    'pool-b4fc26b3174ca64e297b73a3a3899a9d0d8158b9e88771acf0bbec4271c0ab98',
    'pool-b6822fe1a6aeefed5842e00923e5edfe2e32f1fb1e71d309afed9274c02133f8',
    'pool-b82c96f040769bb4a320e4ce36402f0e7803ab477cc4a94e22861b18e63f119b',
    'pool-b9d664f7ed1f935b62be7d6676927ef7ec8c5d9768429efa9216edd029ed407d',
    'pool-ba1cb60c433438035ea5611ff79ae82cb79aab729269bfd619a60ab052a0f531',
    'pool-bc499e2289f37a052ce780f49d9b400d871cafa056fe54bf4111aacfd71f39a6',
    'pool-be07945c650d12dd9e477357374bcff173cc1ee36f7641c065e7eefe699ffb61',
    'pool-be0c766d9634ff9593bd2270cd890eaf8501b9e11a3736220db6276c9ad7640c',
    'pool-bf01a66041ba1e9f0cde33cdb78f05d3081b286e12f51301feab52b4136c54a3',
    'pool-bf2bee23cc64986d82249e727ba86caf6ff94769f52b784269a7c2b152847c6a',
    'pool-bfe2c6118aca695e267dd7bf1812cfafcca352975e9a1ac4906a46094167957e',
    'pool-c1d493d7592b9cae28a330e2730f58ad798099256434effa3e401815815759b6',
    'pool-c42bb26e6ecd534207a07d722674f43059e1b80ef4bf490e66b4a0b973de5d41',
    'pool-c7056091aca23319d4b34203bde0ad04bb5411573003fb38f55a0c78b0e5e7bb',
    'pool-c84d1bc758fcd48c1546676ee75379fc9995946e33fddf8cf194f1a84f88e06a',
    'pool-c8b385a79f03baff45d6b50a3963fa316f1830c752e813047905ab28616eb43e',
    'pool-c960f622dc01458ecdbe50877eb4b75e8a77e90419f04cd935b19c9730584e5b',
    'pool-c973bf62bfefac28d326d5f27b220339b1f418fcfd2fd65995c5bae5c66f28af',
    'pool-c9deac3748c8e32e28094158bf313b9ccea0074f1e9e4061cf4d27b6af5ff0e4',
    'pool-ca858b6472657fe7384abb670e9528f854107d000c4395a2c8b6fcf63b0ff546',
    'pool-cafca740e7311ba25ba393595907dc793122ae462b09ca201f696d00ed182901',
    'pool-cc6029230c1085b039a4a38ecafdfe4dc306c80c00e54a5752e212796ce4cbd2',
    'pool-ce0a98715dd3400a1710d9570ae0e412f59b3cb3f7de0719d804ec218cad4953',
    'pool-cee33f36e52da218acb097be984e8a933c3a3163a631ca69dbe2355cf9c0418c',
    'pool-d290101e465334dee41adf631b9b2635016e7074a50085f4d3e25ea16bc9df12',
    'pool-d3aca580b6d4446e03975f954be9b5b390de79cef07cd36bc4f371755587585a',
    'pool-d54770492bce5a50ac944f52b43515b1ed2c97baae0414a55923b4e98bd49448',
    'pool-d59993db97e9a72520e07e9f4e8058be0d1f699e78df6f02814d6d7bb5ed6cb6',
    'pool-d6fcb5d42578b9c19285a4453ddbff008859e519111acd47ff77119372c92f2d',
    'pool-d74452ec6609efca734e35a717d209f613de63fd785300e0b6f5daa0ee3cf961',
    'pool-dda327e030d45cf9e1bd7797b72847c93c20db1e74e4567284b63bd8887c1d94',
    'pool-e2c9c4beb90566f1c84ea9c94f2927d5fa800ef4e0d89cdceed2d5ddafe0b58f',
    'pool-e558137c1f46d6a5af79c1eaa7183ca1af2b1bf3513e779b8060f0f26fd91811',
    'pool-e91d2b78871773de378bb0cffa1ac37da96b3a9f3e7ae005d4cc74db61416220',
    'pool-e95f092f21495e525d154e37b7b92875382b7277118f92846ec5a18d05dee408',
    'pool-ea0e2fdc4c37e6d1082f1c47406efe4aa646acf6a2ba919a7c8ff874313d885a',
    'pool-eabfe5cf5ae1b106acec8549bd736c2d4c31354bef63da7a05feabca66126e35',
    'pool-ec6d8034352cf831a89029adfd4dfb5468826feffc868e55d9d9a7cd9a3fe625',
    'pool-eea2b94ecbfbc9d04b8a0bbf1f7060b51392401f39a9acf31c0973c5f98ab7af',
    'pool-eebd44ff15b05b772851a959309b65d89ad9e1e63c79bf9eb7d1fafb07c3bff9',
    'pool-f17a5391f13b2c995390b6a89323f9725bd5a97638a28b259f28ab00bfe447de',
    'pool-f1ff81a3c47c67cf13f6f74943ab9cb0a1ac8d3e4657759d454a680269e82cc5',
    'pool-f5ad566b223cef9e03810b3bc447e3ae756941c77a29b1e604fb61f552e80ad4',
    'pool-f627f488357ad74fef2a1437ef02c87d84fac1984de89b25ec3d2997b002f40c',
    'pool-f7bdf01a0aacc0cc2fc62e5f868a963f5911b3d2c4e881d278c1bd5f5da4c174',
    'pool-f8a5d601dd32cae29994246c4bbd76ffcd383184d14c1cfb6d134cfd1140c289',
    'pool-f940095640f27c9a074545e7b05236da96d0a0decd338256cef79b3e2c78dd64',
    'pool-fa54733bbfbbd69cba6d8dcdd444c3cee4183ab9e695548538038a76ae5ff357',
    'pool-fd8d1f8fc5861a97f769e6c02792215e60da3c3cc45a0b59b8299bc776b8817d',
    'pool-fec2b178d636c88a65eacc96c13675369027ef850939096a507c6dd5474ee4c2'];
  targets constant text[] := ARRAY[
    '03162b0eb7d04d9f96445fad32121b6a1b044880b2799f2292b286cd764b1152',
    '072f27e41dffbdc91502783d4efc2e55b231c089852390d1f7ee4eb9169da941',
    '09fec152e0aaada1bbfb9b7f21bed75c5a04ca3bffd8a0f8b4b59d6b45a38205',
    '0dcbedd56e0012cdb1f83c4739ad37d95f31ccba1091242678a369307636671d',
    '168a67877f3a29e9b1f049dbd0ea738cd3b0aecd55442d506411eed9dfd251e7',
    '1e75b5e0d392af086437412bf69d9b7459e05dfb2ba2b5e1c81fb31c496fa39d',
    '2e0ea8ec1081b4f203283f3fc909e1bc9e41ea28bade547863e73eacc93d124c',
    '3109e339db75b9e3b1b81ec92750abfe431bb53c1795802c3578e7a791bb3b9c',
    '3287d7fb6edd31953bf8c185e1f4f1d5a6d72f3be0b7adae9d8629cd29d9b3c3',
    '397d0340c08e08965ed882c0c7534df9e1bef9f619af6ba13b92a3ed428957d3',
    '3a4897848918d9dbf8a07e03767e57051f825bbaa4f5210bd7f4d0cd81055809',
    '4a5b2754822373cdada528daf23ef2f31fa5b4e26cf5e74c833780bc9a04fdb0',
    '547e31704adf4e45fdf4ec4783f5feb25450bada4dfb1d03129e18432a4677cd',
    '5753422ed0b974d6eaff230d9b10c42da763f9ca6dd6cb4b32fc31c9c0126794',
    '6b1e6cf9357acb4ac899f28abcaf55a0126f147f03556371356dafdc6ae84755',
    '6be25db3d1ef18cc41d44344231f60c7a954ec9c3db14c508d9ad457e646167a',
    '6e58f74e9bac04bf5eb54bcaba12b088623e89b2e962e0558965438684256ead',
    '6e7155c0fb3e1c5a48a2a0726214969c1353a06e40befe1042367d3fe7708feb',
    '7653dbff56281221cf5ef9f1a99a505675f917071ac337cab58f5c4250592511',
    '7a2c4e38172654b618725bbfc6b34911ed784de9946232f114a38059c77156eb',
    '85620aa7b9c49b0e66b2f3b28c41750199c7297cc74c344850f4da02ff3bcfb4',
    'a65d71391a2a47eb710df59e7ebba41650279aae5cc0c5ef3ac6260bb91f6a0d',
    'a8587e741ba10df903e03d4d56504e5bb1d414fc85603357a18cade37f773672',
    'ab73bfb9be876ae0d8aeef5fd0751d9fea7179e59e9bfa389a41c8883c1ece4e',
    'bc7c32588b4ec064b664b7b35cca17cc76fbcc2723dfd7c91d13b0aaada0aee5',
    'be4af0d59e96bacf3b3eb3538fd4cf710e9d038db48934a116df2c7b713f356a',
    'c74c060f91c6dca7f27e5a0ea63d8e0a35954dc38cb1657ef9aa886117c15398',
    'dfcafaa81a472f3294f310e883580d78c221b65d78e76500a7c4c099997443ea',
    'e88e9d9d0fd368a778026a8217e8141a42f2d5398e9780fcbd745d2b407a0612',
    'eff47b084c0e81afd6b409fbf6657be7fdfd66ecdab09ff279af9f4a888ed794'];
  held text[];
BEGIN
  PERFORM 1 FROM arena_ops.approved_scopes WHERE purpose LIKE 'Sales 1000 dev1 %'
    ORDER BY scope_sha256 FOR UPDATE;
  SELECT array_agg(scope_sha256 ORDER BY scope_sha256 COLLATE "C") INTO held
    FROM arena_ops.approved_scopes
    WHERE purpose LIKE 'Sales 1000 dev1 %' AND purpose LIKE '% wave %'
      AND (purpose LIKE '% wave 2 %' OR purpose LIKE '% wave 3 %');
  IF cardinality(held) IS DISTINCT FROM 708
     OR encode(sha256(convert_to(array_to_string(held,''),'UTF8')),'hex') IS DISTINCT FROM 'b6438678ae81d6d538499ef5b9e30166089b7dabfc6f07cdbdcdb2f2bdd85f58'
     OR (SELECT count(*) FROM public.collection_evaluation_rosters WHERE batch_id=ANY(later))<>120
     OR EXISTS (SELECT FROM public.collection_selected_slots WHERE batch_id=ANY(later))
     OR EXISTS (SELECT FROM public.collection_jobs WHERE batch_id=ANY(later))
     OR EXISTS (SELECT FROM arena_ops.priority_audit WHERE scope_sha256=ANY(held))
     OR EXISTS (SELECT FROM arena_ops.approved_scopes WHERE scope_sha256=ANY(held) AND enabled AND NOT scope_sha256=ANY(targets))
     OR (SELECT count(*) FROM arena_ops.approved_scopes WHERE scope_sha256=ANY(targets) AND enabled) NOT IN (0,30)
  THEN RAISE EXCEPTION 'Sales downstream inventory or prior activity differs'; END IF;
  IF (SELECT count(*) FROM public.collection_selected_slots WHERE batch_id=ANY(pilot))<>600
     OR (SELECT count(*) FROM public.collection_jobs WHERE batch_id=ANY(pilot))<>600
     OR (SELECT count(*) FROM public.collection_jobs WHERE batch_id=ANY(pilot) AND status='accepted'
         AND attempt=1 AND finished_at IS NOT NULL AND artifact_sha256 IS NOT NULL)<>600
     OR (SELECT count(*) FROM public.collection_calls c JOIN public.collection_jobs j USING(job_id) WHERE j.batch_id=ANY(pilot))<>1043
     OR (SELECT count(*) FROM public.collection_calls c JOIN public.collection_jobs j USING(job_id)
         JOIN public.collection_vault_dispatches d USING(job_id,request_id)
         JOIN public.collection_call_receipts r USING(job_id,request_id)
         WHERE j.batch_id=ANY(pilot) AND d.receipt IS NOT NULL AND r.http_status=200
         AND r.cost_microusd>0 AND r.cost_microusd<=c.reserved_microusd)<>1043
  THEN RAISE EXCEPTION 'Sales pilot evidence changed'; END IF;
  IF (SELECT count(*) FROM arena_ops.approved_scopes WHERE scope_sha256=ANY(targets)
      AND purpose LIKE 'Sales 1000 dev1 corrected source % wave 2 % part 1' AND slot_count=2
      AND (scope_sha256,max_spend_microusd) IN (VALUES
        ('e88e9d9d0fd368a778026a8217e8141a42f2d5398e9780fcbd745d2b407a0612',48048),
        ('1e75b5e0d392af086437412bf69d9b7459e05dfb2ba2b5e1c81fb31c496fa39d',192186),
        ('072f27e41dffbdc91502783d4efc2e55b231c089852390d1f7ee4eb9169da941',23816),
        ('be4af0d59e96bacf3b3eb3538fd4cf710e9d038db48934a116df2c7b713f356a',23816),
        ('dfcafaa81a472f3294f310e883580d78c221b65d78e76500a7c4c099997443ea',3166),
        ('03162b0eb7d04d9f96445fad32121b6a1b044880b2799f2292b286cd764b1152',2978),
        ('6b1e6cf9357acb4ac899f28abcaf55a0126f147f03556371356dafdc6ae84755',104450),
        ('a65d71391a2a47eb710df59e7ebba41650279aae5cc0c5ef3ac6260bb91f6a0d',417794),
        ('5753422ed0b974d6eaff230d9b10c42da763f9ca6dd6cb4b32fc31c9c0126794',52644),
        ('168a67877f3a29e9b1f049dbd0ea738cd3b0aecd55442d506411eed9dfd251e7',52644),
        ('6e7155c0fb3e1c5a48a2a0726214969c1353a06e40befe1042367d3fe7708feb',7210),
        ('eff47b084c0e81afd6b409fbf6657be7fdfd66ecdab09ff279af9f4a888ed794',6582),
        ('547e31704adf4e45fdf4ec4783f5feb25450bada4dfb1d03129e18432a4677cd',169208),
        ('3287d7fb6edd31953bf8c185e1f4f1d5a6d72f3be0b7adae9d8629cd29d9b3c3',676826),
        ('85620aa7b9c49b0e66b2f3b28c41750199c7297cc74c344850f4da02ff3bcfb4',86486),
        ('397d0340c08e08965ed882c0c7534df9e1bef9f619af6ba13b92a3ed428957d3',86486),
        ('c74c060f91c6dca7f27e5a0ea63d8e0a35954dc38cb1657ef9aa886117c15398',12130),
        ('7a2c4e38172654b618725bbfc6b34911ed784de9946232f114a38059c77156eb',10814),
        ('0dcbedd56e0012cdb1f83c4739ad37d95f31ccba1091242678a369307636671d',242322),
        ('4a5b2754822373cdada528daf23ef2f31fa5b4e26cf5e74c833780bc9a04fdb0',969282),
        ('7653dbff56281221cf5ef9f1a99a505675f917071ac337cab58f5c4250592511',125342),
        ('6e58f74e9bac04bf5eb54bcaba12b088623e89b2e962e0558965438684256ead',125342),
        ('09fec152e0aaada1bbfb9b7f21bed75c5a04ca3bffd8a0f8b4b59d6b45a38205',17928),
        ('bc7c32588b4ec064b664b7b35cca17cc76fbcc2723dfd7c91d13b0aaada0aee5',15672),
        ('6be25db3d1ef18cc41d44344231f60c7a954ec9c3db14c508d9ad457e646167a',323792),
        ('a8587e741ba10df903e03d4d56504e5bb1d414fc85603357a18cade37f773672',1295160),
        ('3109e339db75b9e3b1b81ec92750abfe431bb53c1795802c3578e7a791bb3b9c',169212),
        ('2e0ea8ec1081b4f203283f3fc909e1bc9e41ea28bade547863e73eacc93d124c',169212),
        ('ab73bfb9be876ae0d8aeef5fd0751d9fea7179e59e9bfa389a41c8883c1ece4e',24604),
        ('3a4897848918d9dbf8a07e03767e57051f825bbaa4f5210bd7f4d0cd81055809',21156)))<>30
  THEN RAISE EXCEPTION 'Sales wave 2 opening terms changed'; END IF;
  UPDATE arena_ops.approved_scopes SET enabled=true WHERE scope_sha256=ANY(targets) AND NOT enabled;
  IF (SELECT count(*) FROM arena_ops.approved_scopes WHERE scope_sha256=ANY(held) AND enabled)<>30
  THEN RAISE EXCEPTION 'Sales wave 2 opening coverage differs'; END IF;
END $open$;
COMMIT;
