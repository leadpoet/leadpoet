-- Sales 1000 dev1, wave-1 remainder after all 30 canary pairs complete and bill.
-- Enables only the 42 reviewed wave-1 remainder receipts (540 assignments, 930 maximum requests).
-- Requires the exact 1058 disabled inventory, the 1059 canary, and native canary completion/billing proof.
-- No selection, job, funding, roster, route, cap or reward change.
BEGIN;
SET LOCAL search_path=pg_catalog;
SET LOCAL lock_timeout='5s';
SET LOCAL statement_timeout='60s';
SELECT pg_advisory_xact_lock(hashtextextended('lab-arena-claim-control',0));
SELECT pg_advisory_xact_lock(hashtextextended('collection_claim:finney:71',0));

DO $approve$
DECLARE
  registered constant text := 'Sales 1000 dev1 %';
  harness constant text := 'c7fab17b6708110abda957b454477eb520f6909c';
  terms constant text := 'sha256:1655fcba4ba721aa1559c073e1430853450b1771ebf2dea7c74c5a74c4768df1';
  remainder constant text[][] := ARRAY[
    ['pool-a4f9656e81754067913d42621527eb007563b61985c6af159db24ef914975c48','deepseek/deepseek-v4.1-flash-1214','40796b22bcebdddc7c8b1cbb23a8edb97c11c3e9d3782318567b5bfeaac68f7e','Sales 1000 dev1 wave 1 depth 1 deepseek/deepseek-v4.1-flash-1214 a4f9656e8175 part 2','20','238160','1','parasail/fp8','40'],
    ['pool-8c892773aa4cc966bffb29eb177ca6d0bde3efc1b6c57fb03304113f2c0bf30d','thinkingmachines/inkling-2-mini','3ec57f95a86f6d6b1924d135b69a5a3a88274814d3011edf6b29c52d76f1a238','Sales 1000 dev1 wave 1 depth 1 thinkingmachines/inkling-2-mini 8c892773aa4c part 2','20','29780','1','primeintellect/flex','40'],
    ['pool-c96a951302bd7ad75646c10c2f55997b18e65169b7c759032341d1f3635febc3','meta/muse-glimmer-1.5','5503409e01aecb5b477db924cbfea07824bbc69ba07b2b4159ba672ebc4ec0fb','Sales 1000 dev1 wave 1 depth 1 meta/muse-glimmer-1.5 c96a951302bd part 2','20','238160','1','deepinfra/fp4','40'],
    ['pool-3b60263b236ee1768a047bff2c33f9fe23f40fd537cab004ddc1d97c54fc1d12','anthropic/claude-haiku-5.5','76a02e9e8ec2bcca4e9ce8f3bc803a473b734cf9870aca7b5de88ac677d15c20','Sales 1000 dev1 wave 1 depth 1 anthropic/claude-haiku-5.5 3b60263b236e part 2','20','480480','1','google-vertex/global','40'],
    ['pool-85fe22c87171a6232d4906bcae3d1d1f2c7e8d8e3cbecc2657c7af88d2091c2f','anthropic/claude-sonnet-5.5','20cd30717e168af01a3d3f745516aab24b48a6841e0f73086ceedef6f846994b','Sales 1000 dev1 wave 1 depth 1 anthropic/claude-sonnet-5.5 85fe22c87171 part 2','20','1921860','1','google-vertex/global','40'],
    ['pool-41f88e6ab6c7be7943430ec1a1117bd42fa41db666d4a9cc8f22d4c33a1708ec','mistralai/mistral-5-nano','7a3e1fc6874eacf46cc9f27487a27bd76e2b91af90fbb40bd9bd29cecd0d8069','Sales 1000 dev1 wave 1 depth 1 mistralai/mistral-5-nano 41f88e6ab6c7 part 2','20','31660','1','mistral/zdr','40'],
    ['pool-a137debded0a8c964095742566f99a1fc1252a2a07a50f44281592f3cea43c92','thinkingmachines/inkling-2-mini','0c5695111fd73f9d8723e6b0f8bbdca47aa4058b27e5ae95b0e244018d217ad2','Sales 1000 dev1 wave 1 depth 2 thinkingmachines/inkling-2-mini a137debded0a part 2','20','65820','2','primeintellect/flex','47'],
    ['pool-6da354aa9a0a563d64446879ca2178d69a4b4ffbbc5e7a79b380774245929d5b','meta/muse-glimmer-1.5','6f84cf1dcd0f7b91758ea64935a015b48c74b7cd8ba32d2d755fff488fb5c125','Sales 1000 dev1 wave 1 depth 2 meta/muse-glimmer-1.5 6da354aa9a0a part 2','20','526440','2','deepinfra/fp4','47'],
    ['pool-fde361e62d7849d3dcff137d174c96fdedea09332ac0353db6870eb90f61c71c','anthropic/claude-haiku-5.5','98ef050183e019e671ff1091b7d06f622d9004e566313700ce7ab11488f07d87','Sales 1000 dev1 wave 1 depth 2 anthropic/claude-haiku-5.5 fde361e62d78 part 2','20','1044500','2','google-vertex/global','47'],
    ['pool-fcb62aa6020e0e65d301c5bb403b914c12bd6ed43cce820c42f327bb1f1a46c7','anthropic/claude-sonnet-5.5','3e048d9cb57f8468920f494b13615c87d1bb1d56b963bd2e1603d225e0bb2cfa','Sales 1000 dev1 wave 1 depth 2 anthropic/claude-sonnet-5.5 fcb62aa6020e part 2','20','4177940','2','google-vertex/global','47'],
    ['pool-ccf627a225de566a9bebdc9aafaf5ba0e851aa40b012731ef18a1323ce87054c','mistralai/mistral-5-nano','f64fa3eb05769c29e6156ca889068dd74922ba87731640824ed9d76a0dc2807f','Sales 1000 dev1 wave 1 depth 2 mistralai/mistral-5-nano ccf627a225de part 2','20','72100','2','mistral/zdr','47'],
    ['pool-a8001c5bc04c3e3b685eafe688a7868d3ba1fe5096ccf5a122291644065dada5','deepseek/deepseek-v4.1-flash-1214','aeafa065efcf3d132b54986a9fa6e062dc8591ed21cf1ef018cf68d2f682752f','Sales 1000 dev1 wave 1 depth 2 deepseek/deepseek-v4.1-flash-1214 a8001c5bc04c part 2','20','526440','2','parasail/fp8','47'],
    ['pool-8d34972bb025fc1364ad49858640c1a58b9c9e17ee5634572e64e6decd88df50','meta/muse-glimmer-1.5','158b0014d31fcbdd87e6b3a9c37bf25467b94a204df6880bea14a3b064bc7d87','Sales 1000 dev1 wave 1 depth 3 meta/muse-glimmer-1.5 8d34972bb025 part 2','1','43243','3','deepinfra/fp4','3'],
    ['pool-49a2d7257ad1072962b4324007715e76619eda491b7a7fd5c214bb40760893fa','anthropic/claude-haiku-5.5','6a4a4f2118925f8f8352b881fe2f7e9ec490e8c9cab09dc46a1e9305ba5795f7','Sales 1000 dev1 wave 1 depth 3 anthropic/claude-haiku-5.5 49a2d7257ad1 part 2','1','84604','3','google-vertex/global','3'],
    ['pool-8c5fdb76ea82bd5d7567f85206f8d696aa716f76dfbbc891732752157108fd17','anthropic/claude-sonnet-5.5','4a8b98b75e28349b8896728e6754674a78d5fecfec71e673ee72c86c13fa4c9e','Sales 1000 dev1 wave 1 depth 3 anthropic/claude-sonnet-5.5 8c5fdb76ea82 part 2','1','338413','3','google-vertex/global','3'],
    ['pool-3d3b6427b6218c7751eb40cdc571389e7cb438e416c4118ec8e9326adb6d6285','mistralai/mistral-5-nano','afbee1943d6c5f067444c0ececa7a2ed6af506fd012dca798fb209f6634eac5b','Sales 1000 dev1 wave 1 depth 3 mistralai/mistral-5-nano 3d3b6427b621 part 2','1','6065','3','mistral/zdr','3'],
    ['pool-8dcb8fe2bcb472e370dbdce2c4e3625ecfcb9a1d28b9763ad02887b1e4a73748','deepseek/deepseek-v4.1-flash-1214','b2d624957703881fd3b9b6e5df830b14418650f438096490fd9897000dfcd509','Sales 1000 dev1 wave 1 depth 3 deepseek/deepseek-v4.1-flash-1214 8dcb8fe2bcb4 part 2','1','43243','3','parasail/fp8','3'],
    ['pool-166df93f6af34d19273d0f9a60979a3a430783adbeca6c1921fd36743654576d','thinkingmachines/inkling-2-mini','4a0224bf2f87debe4a95b6c2320804568b42e7dfa4c37094a36447a37c26128f','Sales 1000 dev1 wave 1 depth 3 thinkingmachines/inkling-2-mini 166df93f6af3 part 2','1','5407','3','primeintellect/flex','3'],
    ['pool-36d7580c81cba1633fcc5206b65b74eaaa0167e698ab77e3865d9bc8633a0f11','anthropic/claude-haiku-5.5','b91f0ea3a00e36f4b45442c7f2c9d817684ac376ecddf3a2c29e1530593d577e','Sales 1000 dev1 wave 1 depth 4 anthropic/claude-haiku-5.5 36d7580c81cb part 2','6','726966','4','google-vertex/global','8'],
    ['pool-d64e470bad9491a804348186551589c03d2dbe06fc69836d324cef965be8d3d2','anthropic/claude-sonnet-5.5','d0d77b620ee0adc0de144d8723e4cd189c5d089acb339968bd19287fdcb9c275','Sales 1000 dev1 wave 1 depth 4 anthropic/claude-sonnet-5.5 d64e470bad94 part 2','6','2907846','4','google-vertex/global','8'],
    ['pool-4c6691dcc8118711ac1efdae364e6d35d2d71979ccfa838b48f34ad1f26de7dc','mistralai/mistral-5-nano','f3e289cdf56aa0dc44963af2ee14234f49713e5342aad41e14da79edc8f517dc','Sales 1000 dev1 wave 1 depth 4 mistralai/mistral-5-nano 4c6691dcc811 part 2','6','53784','4','mistral/zdr','8'],
    ['pool-220540557db6c917e4871cdd9daf37bd05acf23ba55a8ef822814fd7348ac565','deepseek/deepseek-v4.1-flash-1214','b1d6338359679607b51e19b676865ebe065ccd1a8f86f0b84a387724437ca11a','Sales 1000 dev1 wave 1 depth 4 deepseek/deepseek-v4.1-flash-1214 220540557db6 part 2','6','376026','4','parasail/fp8','8'],
    ['pool-bba657f75cc10c18d711138001358547d1e775055a32a9fc89ab51df97ec62fc','thinkingmachines/inkling-2-mini','432b8c3f3864c66ef8e7c67d131f9ee9cef55d6c363a6852ab218065bfcbf13a','Sales 1000 dev1 wave 1 depth 4 thinkingmachines/inkling-2-mini bba657f75cc1 part 2','6','47016','4','primeintellect/flex','8'],
    ['pool-897b36a889aaa4820d8ad52d97d9e467b4971eb73c96cab6451174308992d9ff','meta/muse-glimmer-1.5','0d33b472aecd7c0210e03ff074dea007fbb6649ae6bbb4a6e775cb9640f291ce','Sales 1000 dev1 wave 1 depth 4 meta/muse-glimmer-1.5 897b36a889aa part 2','6','376026','4','deepinfra/fp4','8'],
    ['pool-85fe22c87171a6232d4906bcae3d1d1f2c7e8d8e3cbecc2657c7af88d2091c2f','anthropic/claude-sonnet-5.5','0d8ef0d19cc2e249ee79f14a4a1353d8ff9856a3d58723aab98c5565c375fd9b','Sales 1000 dev1 wave 1 depth 1 anthropic/claude-sonnet-5.5 85fe22c87171 part 3','18','1729674','1','google-vertex/global','40'],
    ['pool-41f88e6ab6c7be7943430ec1a1117bd42fa41db666d4a9cc8f22d4c33a1708ec','mistralai/mistral-5-nano','2d6d57365a19cc95020ab9816d40012c7db11bee39416a10c83121aaf825b2e8','Sales 1000 dev1 wave 1 depth 1 mistralai/mistral-5-nano 41f88e6ab6c7 part 3','18','28494','1','mistral/zdr','40'],
    ['pool-a4f9656e81754067913d42621527eb007563b61985c6af159db24ef914975c48','deepseek/deepseek-v4.1-flash-1214','3450dc4fd30f0da780881ecf9fe82c4ee12565f4233b7061978205a0033018bc','Sales 1000 dev1 wave 1 depth 1 deepseek/deepseek-v4.1-flash-1214 a4f9656e8175 part 3','18','214344','1','parasail/fp8','40'],
    ['pool-8c892773aa4cc966bffb29eb177ca6d0bde3efc1b6c57fb03304113f2c0bf30d','thinkingmachines/inkling-2-mini','b1da3f6eb7f590e465fe5cce11768ab500207b82cd95f9997b8447c77b9132e0','Sales 1000 dev1 wave 1 depth 1 thinkingmachines/inkling-2-mini 8c892773aa4c part 3','18','26802','1','primeintellect/flex','40'],
    ['pool-c96a951302bd7ad75646c10c2f55997b18e65169b7c759032341d1f3635febc3','meta/muse-glimmer-1.5','09631e339e2704b7ebaecbf5749d9a51b54f20a829a3d441976265ce2a26a184','Sales 1000 dev1 wave 1 depth 1 meta/muse-glimmer-1.5 c96a951302bd part 3','18','214344','1','deepinfra/fp4','40'],
    ['pool-3b60263b236ee1768a047bff2c33f9fe23f40fd537cab004ddc1d97c54fc1d12','anthropic/claude-haiku-5.5','1dde27f4c936b2f07a428a55f5966f50940c402c18990abada43827bd5e16a65','Sales 1000 dev1 wave 1 depth 1 anthropic/claude-haiku-5.5 3b60263b236e part 3','18','432432','1','google-vertex/global','40'],
    ['pool-ccf627a225de566a9bebdc9aafaf5ba0e851aa40b012731ef18a1323ce87054c','mistralai/mistral-5-nano','4aaa57c6c090d42dee53a248dcfd4b6df981258ebdbdda5a58f7edb3de7c2fc1','Sales 1000 dev1 wave 1 depth 2 mistralai/mistral-5-nano ccf627a225de part 3','20','72100','2','mistral/zdr','47'],
    ['pool-a8001c5bc04c3e3b685eafe688a7868d3ba1fe5096ccf5a122291644065dada5','deepseek/deepseek-v4.1-flash-1214','eecdc66dde177b8aa558922911d22ee63f266e6c335b0eaf55873020b56c8e52','Sales 1000 dev1 wave 1 depth 2 deepseek/deepseek-v4.1-flash-1214 a8001c5bc04c part 3','20','526440','2','parasail/fp8','47'],
    ['pool-a137debded0a8c964095742566f99a1fc1252a2a07a50f44281592f3cea43c92','thinkingmachines/inkling-2-mini','07ad5d3d2ceea78d1f143f56548565d2baf86b3f192f086f4e65365f53eac741','Sales 1000 dev1 wave 1 depth 2 thinkingmachines/inkling-2-mini a137debded0a part 3','20','65820','2','primeintellect/flex','47'],
    ['pool-6da354aa9a0a563d64446879ca2178d69a4b4ffbbc5e7a79b380774245929d5b','meta/muse-glimmer-1.5','e0b0da4f50ac162a471df64ccec259f140d0a4f36d9188de0e9b673e8c6d2845','Sales 1000 dev1 wave 1 depth 2 meta/muse-glimmer-1.5 6da354aa9a0a part 3','20','526440','2','deepinfra/fp4','47'],
    ['pool-fde361e62d7849d3dcff137d174c96fdedea09332ac0353db6870eb90f61c71c','anthropic/claude-haiku-5.5','e2b57a98519d6fd5aef4497a4d7a442394ba259b92dcd2113d1c980d13d414d6','Sales 1000 dev1 wave 1 depth 2 anthropic/claude-haiku-5.5 fde361e62d78 part 3','20','1044500','2','google-vertex/global','47'],
    ['pool-fcb62aa6020e0e65d301c5bb403b914c12bd6ed43cce820c42f327bb1f1a46c7','anthropic/claude-sonnet-5.5','89e9ce8ecf152252763c4ead4bfa0c1c548567b3387c7074278c884dabfb6561','Sales 1000 dev1 wave 1 depth 2 anthropic/claude-sonnet-5.5 fcb62aa6020e part 3','20','4177940','2','google-vertex/global','47'],
    ['pool-a8001c5bc04c3e3b685eafe688a7868d3ba1fe5096ccf5a122291644065dada5','deepseek/deepseek-v4.1-flash-1214','28ce6c7bbf1402e6bacb3e089b7e123b0ccf45714cf1b4fd72072839b25051f2','Sales 1000 dev1 wave 1 depth 2 deepseek/deepseek-v4.1-flash-1214 a8001c5bc04c part 4','5','131610','2','parasail/fp8','47'],
    ['pool-a137debded0a8c964095742566f99a1fc1252a2a07a50f44281592f3cea43c92','thinkingmachines/inkling-2-mini','6d5dfa04258c9bfbbea31b822dbbcc975842064098efcda6162f7e9d4d23db41','Sales 1000 dev1 wave 1 depth 2 thinkingmachines/inkling-2-mini a137debded0a part 4','5','16455','2','primeintellect/flex','47'],
    ['pool-6da354aa9a0a563d64446879ca2178d69a4b4ffbbc5e7a79b380774245929d5b','meta/muse-glimmer-1.5','9bab60be74a33db7509ec4897224440c44a3471c8a09c30da2bdebc331cb146d','Sales 1000 dev1 wave 1 depth 2 meta/muse-glimmer-1.5 6da354aa9a0a part 4','5','131610','2','deepinfra/fp4','47'],
    ['pool-fde361e62d7849d3dcff137d174c96fdedea09332ac0353db6870eb90f61c71c','anthropic/claude-haiku-5.5','866b2f51dc53b63072a64375210f94f7dd39bae52945d2389957fd99f6953e5e','Sales 1000 dev1 wave 1 depth 2 anthropic/claude-haiku-5.5 fde361e62d78 part 4','5','261125','2','google-vertex/global','47'],
    ['pool-fcb62aa6020e0e65d301c5bb403b914c12bd6ed43cce820c42f327bb1f1a46c7','anthropic/claude-sonnet-5.5','cb089e054c4670a7f6c55f4ad322c0f32d52d9de0eacddb8adf57d576fcb8c45','Sales 1000 dev1 wave 1 depth 2 anthropic/claude-sonnet-5.5 fcb62aa6020e part 4','5','1044485','2','google-vertex/global','47'],
    ['pool-ccf627a225de566a9bebdc9aafaf5ba0e851aa40b012731ef18a1323ce87054c','mistralai/mistral-5-nano','8587401de3e5285b2c964bff34789c0b79bc760711f804d90082aa5b8e96694a','Sales 1000 dev1 wave 1 depth 2 mistralai/mistral-5-nano ccf627a225de part 4','5','18025','2','mistral/zdr','47']
  ];
  canary_batches constant text[] := ARRAY[
    'pool-8c892773aa4cc966bffb29eb177ca6d0bde3efc1b6c57fb03304113f2c0bf30d',
    'pool-c96a951302bd7ad75646c10c2f55997b18e65169b7c759032341d1f3635febc3',
    'pool-3b60263b236ee1768a047bff2c33f9fe23f40fd537cab004ddc1d97c54fc1d12',
    'pool-85fe22c87171a6232d4906bcae3d1d1f2c7e8d8e3cbecc2657c7af88d2091c2f',
    'pool-41f88e6ab6c7be7943430ec1a1117bd42fa41db666d4a9cc8f22d4c33a1708ec',
    'pool-a4f9656e81754067913d42621527eb007563b61985c6af159db24ef914975c48',
    'pool-6da354aa9a0a563d64446879ca2178d69a4b4ffbbc5e7a79b380774245929d5b',
    'pool-fde361e62d7849d3dcff137d174c96fdedea09332ac0353db6870eb90f61c71c',
    'pool-fcb62aa6020e0e65d301c5bb403b914c12bd6ed43cce820c42f327bb1f1a46c7',
    'pool-ccf627a225de566a9bebdc9aafaf5ba0e851aa40b012731ef18a1323ce87054c',
    'pool-a8001c5bc04c3e3b685eafe688a7868d3ba1fe5096ccf5a122291644065dada5',
    'pool-a137debded0a8c964095742566f99a1fc1252a2a07a50f44281592f3cea43c92',
    'pool-49a2d7257ad1072962b4324007715e76619eda491b7a7fd5c214bb40760893fa',
    'pool-8c5fdb76ea82bd5d7567f85206f8d696aa716f76dfbbc891732752157108fd17',
    'pool-3d3b6427b6218c7751eb40cdc571389e7cb438e416c4118ec8e9326adb6d6285',
    'pool-8dcb8fe2bcb472e370dbdce2c4e3625ecfcb9a1d28b9763ad02887b1e4a73748',
    'pool-166df93f6af34d19273d0f9a60979a3a430783adbeca6c1921fd36743654576d',
    'pool-8d34972bb025fc1364ad49858640c1a58b9c9e17ee5634572e64e6decd88df50',
    'pool-d64e470bad9491a804348186551589c03d2dbe06fc69836d324cef965be8d3d2',
    'pool-4c6691dcc8118711ac1efdae364e6d35d2d71979ccfa838b48f34ad1f26de7dc',
    'pool-220540557db6c917e4871cdd9daf37bd05acf23ba55a8ef822814fd7348ac565',
    'pool-bba657f75cc10c18d711138001358547d1e775055a32a9fc89ab51df97ec62fc',
    'pool-897b36a889aaa4820d8ad52d97d9e467b4971eb73c96cab6451174308992d9ff',
    'pool-36d7580c81cba1633fcc5206b65b74eaaa0167e698ab77e3865d9bc8633a0f11',
    'pool-74abdc5f31c9f6beeeac91e73fc025b239fd8c82fd5388cc75ad1c0e67dbdeff',
    'pool-f3ebeaf064ba960f7a9c2981ccdf77b42233a957284e91701e110e2ce1fddc4e',
    'pool-06af2a1072ca2c9b9b7325a24f5aefef058feb953cb7e1d2b5d7cb8031423fd8',
    'pool-7f3e913f831fe76e65ed03e3c63465d9dc6af5bac751e8846359f59ff7e9fe8e',
    'pool-87f5036ddd0ecb39d3ac3a58f5291c7e3203b844866359c865117bac9d2d57ab',
    'pool-b8da9e7b9aab6312ec6ff769e5d59cb809cd4008a047eab2d0c1519103fe7f25'
  ];
  all_batches text[];
  all_hashes text[];
  canary_hashes text[];
  remainder_hashes text[] := ARRAY[]::text[];
  remainder_models text[] := ARRAY[]::text[];
  remainder_depths integer[] := ARRAY[]::integer[];
  remainder_combinations text[] := ARRAY[]::text[];
  inventory_count integer;
  enabled_canary integer;
  enabled_remainder integer;
  inventory_digest text;
  remainder_slots integer := 0;
  remainder_requests integer := 0;
  remainder_budget bigint := 0;
  i integer;
BEGIN
  IF to_regclass('arena_ops.approved_scopes') IS NULL
     OR to_regclass('arena_ops.priority_audit') IS NULL
     OR to_regclass('public.collection_selected_slots') IS NULL
     OR to_regclass('public.collection_jobs') IS NULL
     OR to_regclass('public.collection_batches') IS NULL
     OR to_regclass('public.collection_evaluation_rosters') IS NULL
     OR to_regprocedure('public.collection_evaluation_canary_complete_v1(text)') IS NULL
     OR to_regprocedure('public.collection_verified_generator_bill_v1(uuid)') IS NULL THEN
    RAISE EXCEPTION 'migration 1060 requires the native Sales canary proof gates';
  END IF;

  PERFORM 1 FROM arena_ops.approved_scopes
   WHERE purpose LIKE registered ORDER BY scope_sha256 FOR UPDATE;
  SELECT count(*),array_agg(scope_sha256 ORDER BY scope_sha256)
    INTO inventory_count,all_hashes
    FROM arena_ops.approved_scopes WHERE purpose LIKE registered;
  SELECT array_agg(batch_id ORDER BY batch_id) INTO all_batches
    FROM public.collection_batches WHERE scenario_ids->>0 LIKE 'Sales1000w%';
  IF inventory_count<>426 OR coalesce(cardinality(all_hashes),0)<>426
     OR coalesce(cardinality(all_batches),0)<>90
     OR array_length(remainder,1)<>42 OR array_length(canary_batches,1)<>30 THEN
    RAISE EXCEPTION 'migration 1060 requires the exact Sales 1000 inventory';
  END IF;
  SELECT encode(extensions.digest(
           jsonb_agg(jsonb_build_array(scope_sha256,purpose,slot_count,max_spend_microusd,false)
                     ORDER BY scope_sha256)::text,'sha256'),'hex')
    INTO inventory_digest
    FROM arena_ops.approved_scopes WHERE purpose LIKE registered;
  IF inventory_digest<>'ef44defda2582e5deb6baf4a2a4993a7b80663cbff0c6b3679c37090bcf127fe' THEN
    RAISE EXCEPTION 'migration 1060 disabled inventory digest differs';
  END IF;

  SELECT array_agg(scope_sha256 ORDER BY scope_sha256)
    INTO canary_hashes
    FROM arena_ops.approved_scopes
   WHERE purpose LIKE registered
     AND purpose LIKE 'Sales 1000 dev1 wave 1 depth % part 1';
  IF coalesce(cardinality(canary_hashes),0)<>30
     OR cardinality(ARRAY(SELECT DISTINCT v FROM unnest(canary_batches) v))<>30
     OR NOT canary_batches <@ all_batches THEN
    RAISE EXCEPTION 'migration 1060 opening canary receipts differ';
  END IF;

  FOR i IN 1..array_length(remainder,1) LOOP
    remainder_hashes:=array_append(remainder_hashes,remainder[i][3]);
    remainder_models:=array_append(remainder_models,remainder[i][2]);
    remainder_depths:=array_append(remainder_depths,remainder[i][7]::integer);
    remainder_combinations:=array_append(remainder_combinations,remainder[i][7]||'|'||remainder[i][2]);
    remainder_slots:=remainder_slots+remainder[i][5]::integer;
    remainder_requests:=remainder_requests+remainder[i][5]::integer*remainder[i][7]::integer;
    remainder_budget:=remainder_budget+remainder[i][6]::bigint;
    IF NOT remainder[i][1]=ANY(all_batches)
       OR NOT remainder[i][1]=ANY(canary_batches)
       OR remainder[i][3]=ANY(canary_hashes)
       OR NOT EXISTS (
         SELECT FROM arena_ops.approved_scopes a
          WHERE a.scope_sha256=remainder[i][3]
            AND (a.purpose,a.slot_count,a.max_spend_microusd)=
                (remainder[i][4],remainder[i][5]::integer,remainder[i][6]::bigint)
       )
       OR NOT EXISTS (
         SELECT FROM public.collection_batches b
         JOIN public.collection_evaluation_rosters e USING(batch_id)
          WHERE b.batch_id=remainder[i][1]
            AND b.mode='live'
            AND b.harness_commit=harness
            AND b.experiment_terms_hash=terms
            AND b.models->>0=remainder[i][2]
            AND jsonb_array_length(b.models)=remainder[i][9]::integer
            AND jsonb_array_length(b.scenario_ids)=remainder[i][9]::integer
            AND b.scenario_ids->>0=format('Sales1000w1d%s-s1',remainder[i][7]::integer)
            AND (b.budgets->>remainder[i][2])::bigint=remainder[i][6]::bigint/remainder[i][5]::integer
            AND b.prices->>remainder[i][2]='0'
            AND e.namespace='evaluation'
            AND e.purpose='evaluation_chat_v1'
            AND e.route_map->>remainder[i][2]=remainder[i][8]
            AND e.slot_caps->>remainder[i][2]=(b.budgets->>remainder[i][2])
            AND e.canary_slots=ARRAY[0,1]
            AND e.max_unique_requests=64
       ) THEN
      RAISE EXCEPTION 'migration 1060 remainder receipt drift for %',remainder[i][2];
    END IF;
  END LOOP;
  IF cardinality(ARRAY(SELECT DISTINCT v FROM unnest(remainder_hashes) v))<>42
     OR remainder_slots<>540 OR remainder_requests<>930 OR remainder_budget<>25024619
     OR cardinality(ARRAY(SELECT DISTINCT v FROM unnest(remainder_models) v))<>6
     OR cardinality(ARRAY(SELECT DISTINCT v FROM unnest(remainder_depths) v))<>4
     OR cardinality(ARRAY(SELECT DISTINCT v FROM unnest(remainder_combinations) v))<>24
     OR EXISTS (SELECT FROM arena_ops.approved_scopes
                WHERE scope_sha256=ANY(canary_hashes) AND NOT enabled) THEN
    RAISE EXCEPTION 'migration 1060 remainder set or canary state differs';
  END IF;

  SELECT count(*) INTO enabled_canary FROM arena_ops.approved_scopes
   WHERE scope_sha256=ANY(canary_hashes) AND enabled;
  SELECT count(*) INTO enabled_remainder FROM arena_ops.approved_scopes
   WHERE scope_sha256=ANY(remainder_hashes) AND enabled;
  IF enabled_canary<>30 OR enabled_remainder NOT IN (0,42)
     OR EXISTS (SELECT FROM arena_ops.approved_scopes
                WHERE purpose LIKE registered AND enabled
                  AND scope_sha256<>ALL(canary_hashes) AND scope_sha256<>ALL(remainder_hashes)) THEN
    RAISE EXCEPTION 'migration 1060 found an unexpected enabled Sales 1000 scope';
  END IF;

  IF EXISTS (
       SELECT FROM public.collection_selected_slots s
        WHERE s.batch_id=ANY(all_batches)
          AND NOT (s.batch_id=ANY(canary_batches) AND s.slot IN (0,1))
     ) OR EXISTS (
       SELECT FROM public.collection_jobs j
        WHERE (j.batch_id=ANY(all_batches)
               AND NOT (j.batch_id=ANY(canary_batches) AND j.slot IN (0,1)))
           OR (j.scenario_id ~* '^sales[-_]?1000'
               AND NOT (j.batch_id=ANY(canary_batches) AND j.slot IN (0,1)))
     ) OR EXISTS (
       SELECT FROM arena_ops.priority_audit WHERE scope_sha256=ANY(remainder_hashes)
     ) THEN
    RAISE EXCEPTION 'migration 1060 Sales 1000 remainder has prior activity';
  END IF;

  FOR i IN 1..array_length(canary_batches,1) LOOP
    IF NOT EXISTS (
      SELECT FROM public.collection_batches b
       WHERE b.batch_id=canary_batches[i]
         AND b.mode='live'
         AND b.scenario_ids->>0 ~ '^Sales1000w1d[1-5]-s1$'
    ) OR NOT public.collection_evaluation_canary_complete_v1(canary_batches[i]) THEN
      RAISE EXCEPTION 'migration 1060 requires complete billed canary proof for %',canary_batches[i];
    END IF;
  END LOOP;

  UPDATE arena_ops.approved_scopes SET enabled=true
   WHERE scope_sha256=ANY(remainder_hashes) AND NOT enabled;
  IF (SELECT count(*) FROM arena_ops.approved_scopes
       WHERE purpose LIKE registered AND enabled)<>72
     OR (SELECT count(*) FROM arena_ops.approved_scopes
          WHERE purpose LIKE registered AND NOT enabled)<>354
     OR (SELECT sum(slot_count) FROM arena_ops.approved_scopes
          WHERE purpose LIKE registered AND enabled)<>600
     OR (SELECT sum(max_spend_microusd) FROM arena_ops.approved_scopes
          WHERE purpose LIKE registered AND enabled)<>30500927 THEN
    RAISE EXCEPTION 'migration 1060 did not enable exactly the wave-1 canary and remainder';
  END IF;
END $approve$;
COMMIT;
