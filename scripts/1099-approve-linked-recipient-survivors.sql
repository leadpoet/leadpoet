-- Card 540. Linked recipient (linked-recipient-2026-12-23).
-- Only the 12 unchanged prospective waves of the independently reviewed routes.
-- The operator checks signed evidence, original responses and funding in custody.
-- This changes approvals only. Keep one wave at a time, with two billed
-- canaries before the other 18. Stop any failed route. Card 501 stays closed.
BEGIN;
SET LOCAL search_path=pg_catalog;
SET LOCAL lock_timeout='5s';
SET LOCAL statement_timeout='60s';
SELECT pg_advisory_xact_lock(hashtextextended('lab-arena-claim-control',0));
SELECT pg_advisory_xact_lock(hashtextextended('collection_claim:finney:71',0));

CREATE TEMP TABLE lr_reviewed (
  prefix text PRIMARY KEY, bid text UNIQUE NOT NULL, pair text UNIQUE NOT NULL, more text UNIQUE NOT NULL
) ON COMMIT DROP;
INSERT INTO pg_temp.lr_reviewed VALUES
  ('SRG00','pool-a3ec6f846926330d7750327aba23df5d7a2c6afc190ae915ee2eae50bb3ff42e','7e67e18e2057a16937d057248e468a30a527e5a32e51d78e5659b2d9c24084c3','21dd043fa21a358550014653352f28f920fcd2bdec950fc03d311e1db6ec050a'),
  ('SRF00','pool-8f2d9ad846bdd9e7225f3dee5601d941f46b2032fc54b361bf641128fbbb40e6','474771922490adc1c1a5b1650c32c28dd56f564492ffcc9ad72bbea01a303946','f285e833b52d51641c4f2073fc884ee52c8e7bc08ca9e7508e8153e01330a3cf'),
  ('SRN00','pool-b7d8e6d1aae356e1792d01176b35fa291b3a8f06e7d4997a82bef838a3d6e5bf','7bf094175d1c53b3a3789ebe26ed35f0e36c0e43ab87936f03d4ac070f78c986','ec126b66a410525537a0b30efe8182cd52f1dbd295b5c51bdac0c7f71bc1a8fb'),
  ('SRD00','pool-924315c8a05291041d7b976e805fc6f4dbdc4db9fa22fda8c62ba3d6c23078a3','9153bc64c11e8628f8b2e80f917406a8f476f197af3cebbdeb2279d05271abdf','7f0d351128f37b4b3283ab151703107161bc5b7787f81c98c4df8dea26b6211b'),
  ('SRM00','pool-3ee356d670be360e0321256c32d0500beab2cf59739509e5901b415dec667936','58d6db1a42946445b6b1eb6c704ca6cdcd486825f7aa9ff1838665b064c721a5','9cf5cfdc6379b86c0065aa10c9f05077744812b3383cdff8d8be8db641689d0e'),
  ('SRG01','pool-77d788e807e0431d06ead9fcd37f2282e71534f1127118e347d84f219d099a1c','095ff2d1510eab982ca28be364abbfa10aff7e10f3b8ad4930859b3f609d11ff','0603c1f2a2221d93664b24753d330a3149bfe7935678db32ce73c829a2c4ff69'),
  ('SRF01','pool-90ee647748aba819f0d0dbb7b2a17ca90877d4ffb917f1568be3efbc0abcadf7','8b6253c27d32e225423ac3b3aa125cf1e65931449fc9f56681b46d6a046a4edc','0b2bc3e9c8f651b2d6da11186a2b3c8282b0599f1b082943a9977c623dffb927'),
  ('SRN01','pool-cf5d9f49d0f478a4f980684833c0504c1e97001fcff72e02fdd5438ae27c5bc3','fda502ae3275e2b1593547562f0fc6fdd161132014ab15c26c329092d305489d','43bf1d6b4d01403dc0559a2cc9945bb1091e82fa346202f8851602ea64ca824a'),
  ('SRD01','pool-5d4ff7a920571378ce746796f178a689b1b197ae6e26de67d12ee3c5a0df75d6','0fafd82926e9e1063f4ee208781d583cda24e0acf6d3566a263e5b01f56f61a8','d8162b95f403fb5fd57922129ad4c56f6359107b511c1e9394c2c633af93b526'),
  ('SRM01','pool-79337d9448bfeacc5c09482fe7545eb4c3ef7c70ce3e283c4b796d216d97e790','27c67d7c03f725ed22e6e8d8b1d45b52e98187539c483ef35179156ec2572604','72654582b028594c2e3639869c4df49fd3e416e32e8e1c24264d2ca6708e06f0'),
  ('SRG02','pool-159ed021f626d9a074fdfc81491ecb794f70f6ea19586b9e6aa101f72e85fe0d','3763635d40f33aca56b56e01613f9c9cd8179ae4c33e36d16a7d35fec6b0777a','c5aa718ae840a9bd776dd82ad9a107d795e1004a7fecf860e6762c5a7506442c'),
  ('SRF02','pool-613c04d5b1c9261c0bb85ac5079d6aca430c6a8b416029110ec90abc92727d01','e06855481cda636356c57431e8012f76c5a7a7411d033706ef2e00749ef401ea','d5e2b38fa5f5fbc3e4d528243c0c4ecb5c547c6f7f135666de12573280dece02'),
  ('SRN02','pool-1a2a547f8fc3280c75f99cb6b09db120c30fdd16220e65f008a1f8f9c87c96b5','02b49a7fb8daa0e465d02a1bee859c350fae33465d4caa9b4023fd19596e8043','7271508bd410852af415c7cc469408232e1d5b5e2511e9fdd8745430d0e63eef'),
  ('SRD02','pool-058155390d21c38ed7e19f10fb278c4d2218e336c284173b5a0070d3676b144c','0099852f89b836c7d6d90deb6e1de2be7df975420cb605b6c794141404a7150a','8e2156e6a573b24bc590c176370165c2f8a6fc39678f21825422f254ab328c60'),
  ('SRM02','pool-f14d59984f0ddc24e6cc2e6ce591caaf85136d5c905c260b0136a3d2b8e65023','2abac71cd3e65c1a4025c543cc42430d704df847f6eda5e8e280b6585366dfb1','724ee285de30e9c4df4b22a40127cda496c54b2f8fb84663c2227c714864a575'),
  ('SRG03','pool-e9831ba52ebb49bbd38b0f764cb0de6c3732cc16272757f32a3c33c7e5e0325c','7de97650410c0c574453e1f759dfd580457e3ca3505a382c121414505f7ee4e0','2a5838cbb801585383ebbf575ce23c347503c8501517bd9b70dce6e87062f47e'),
  ('SRF03','pool-c4e3b7596084f3b707f97c5d5139f2baa83559c7e9aad5fe0f611e689eb90b9c','5f9fb3978bdc3c3e0f64518272af0ff501210b69cbd40a11a44dd81d4d6cd1ef','c723a1d00169fcf6b9cde853d3d6e92b9f5b45ac4f518169b74965068b4f2254'),
  ('SRN03','pool-83f3e2ebe31df92db5c9cfc46752b29cbf9f2d23aa69006ca6ba5315a128839f','a5d39db792011b33e49113453bbb1cb724c1ce62494f6f1682a83f17e36d811a','fc8fe0b535e78b6f9916850a062c324f2c8b8c8e27655d63955cf8ee78623adc'),
  ('SRD03','pool-b400f1fc16d251568c3a9ca0a4d85dfffe3e90cb2edf2bb7a493c5efdf240e92','5bc804ab720d07aaef3f060c874d57dedbfcdfe6b8a2ab04556d67069bfb0b6d','9cb5b5cc091ec978e9eed97b09afdc1a66031da728d9c7932eab4cfac09c7127'),
  ('SRM03','pool-6bbe2e9d52938d7a4a8f0871b74b6f4186b7026e5628d5e0433d66b7a0de6a90','628046aee3921216098393e6b609598d24d4e739e87adb689e0db018662855e1','5f3214238fb3beae5b6f4ac36b6087d866736e28e02384eb38c0730dfb2f6917'),
  ('SRG04','pool-c5731ccdbe39b3e1b171b27fc0c147f54c1078b3d90cbdc4790db87c11caa958','06df9e76cd1de5c4dd745b2bbe8aebf3cf80561e2efaa9b35e600343e601e8d3','790e69989a726e409ff0ca4ae442d7d29f163c0faf7d975c243fa2a19e0574e2'),
  ('SRF04','pool-4f2d3b88c1b977b67769c07e58c358ae7bbe90bafe4bdd5d2fc4d7ffa57ce227','685c271d9dd0766034f12cb6e27f97334e4048cddfaf96e8e5027299473d8ffc','26b60631e4b58c138eda7c5df46b6fe6dfae5c1dd772ea403d3a29b892c6e8c0'),
  ('SRN04','pool-6641cd1944512eb4615bf83582be723d61c780aaa9d67985377212bcf7b1f204','ea683d747e9e173a06a79e6e7636616f3e36e1e6bbcbb887b2aba5ccfa50b898','686b8f2c1280c7a294a84a383819582e3f3042e5434bf82748d11ec089778f8e'),
  ('SRD04','pool-665d901b79559a4306a6b5fafca50ff1a84bbd574829750fd693ef3cef2d84b7','c3e0c0ce80bfd87f27def3cb05cc6c57de50388e0059b5b28f4f49f144aa5abf','7129cb822bdbbcc44ef7555112376d1a7c8fe89b5fe7cb9aad96348a7dbd5427'),
  ('SRM04','pool-651c193f6c3d9baaf2e17f3e81ce4de6feaaca8c4b59355ab4d8f435d289f406','11f0a3910d4a9f4776164fbe8ed36ba28c991d204c565eee62a194471bce8a58','bbe43196ed2b47ce5ea02050096c50969b51a9b7a56f52816b95465f947fb601'),
  ('SRG05','pool-4f0e16ebf5cc97e13c8505ed452b4efc6c9ebf22171e82cf58faea93a497a0d2','c4427221465a3c1e530e02538025a6589f4173e867491d21396e24ee5e2dcb8b','d13556177413b800c54b0fe3db3135b29554cd5fca8f4b14d820b7208aa93ac8'),
  ('SRF05','pool-e5773a50a2444a2da3a837475cfe596fae07b2688310cef76408c92bf86bf958','ee695795fa11bd80cdb1f886b39e83bb258fc4528dc8f5c3caff629e1fcba157','6c7d6b7b24b498d71828177ffecba1305e629c22c14f09e0806fe915466b255a'),
  ('SRN05','pool-6e0f1beba5f9bc73a0416958cddee4c140504ea87cbb7866f23d94265c25e3b0','c906d718e7a986b208e5930aae52cfc5223f9f78e217ff7baf030797adc099f1','ab6fa8cd8f307e8f9151eb5816a7f0a02be3f2058143e4569f67101ef809adac'),
  ('SRD05','pool-18a859ebddf052c00f1b06aefa10c1e4f7c2cc85c1233ae24733275ab3eeb9ac','c70359d1afd107d6b6f0363619c8b3ad7f0f5a58f7260c9e3505f3f06066ea6d','fa9f08232b577db0a7f589af6d318bcadcb3e37c977f0c884bbdbbf1393b9b80'),
  ('SRM05','pool-c56ba46ca1fee1859776ff15dc1b4aebb132555a0e8b42bf5bb1f14ee902a448','6237df24803aa043469d709ae476553a4520f1671e02ccb7234ad293223a8fe1','e511d09021e5d679358e579ddd2e75d4f4b30cb1b0f94ffd62eb40577c0bfb57'),
  ('SRG06','pool-51ccb0333c651274eb83c993c1153f4cb0ed06460ec22ae742d852fef502b3e2','1b69d31e907849a53d2e80eb4781a329b8e0df6eecbf0931641bee5dda487fdc','c8fdf66fc5b2ca1b0dc7bbbb2452bebd4772f59d751e61dbcbc6a8b36fae761d'),
  ('SRF06','pool-5ab4719edcc1144734f9b3018d033b3cdd580f58c43d521e80e989b46ad7a790','c27c35aee070e41ae76b4b39361aa3e4748c1537fc253b9b34aa8eae4bfb5208','ec3c37b69c2389058e774b6a6b99af0d2b9fc69462cbc5a9e60845b0b4ecd91f'),
  ('SRN06','pool-e8689d9536cdcae135a24f10e248f62819abb7ead6a8905a50e278e435074d56','1800df683ec176cb3ad81216d92c0a785c1d8eece44dd96d6cab4eb1d731c2c3','dffbb82e2737409ec6a74f81cb731bd8143b090bf54889c650158edfd1f11143'),
  ('SRD06','pool-e335f0ac35dbe7d9d9943ce1db47d9bcdff97e7affa84d2fb7cbc40aaee3d974','41312abf02a24b3c34e8beb7b527322017178638713cd7d8e2b79e7674eea00b','81eb1a1d8f0e5d92db4a27e93e268f84d1eee1c91c09ceb3366e48ae6735422b'),
  ('SRM06','pool-5b4ec16ea4f6830f804889c4cc5a641865b58a53b54dcd72621ce0219fce76df','d5e59de62c907f75b5ca85be856eda8d7d726af977952168797213d13799740b','35aee19111400b84d5765ba19e384f09db5213bac72a187af08c3096b6df084a'),
  ('SRG07','pool-52d5ef964d09ffbb1747f17c8f985b01ee8d9ec45e6658b6df93000df08c5ff3','9f7572c9115ed991774c654557f926650ac4ad6f34fa7aff1396a19815913aa1','8ad37fc9ba9788f74aa245fbdf20b8210f950b162e7aa1b17d4017b4f5af60c2'),
  ('SRF07','pool-e368a0405e42aba811da692e919a0b280834876d2740a7771e278d7ec0eca7e3','864e250b7bc3fa5f0629e4fb5078d3749053d0b42a7bfc4b32e07961a39c8b46','55a1365b680b29c53b18f746d0cbd33257e3769a4b5023156dcea98e5d7352d7'),
  ('SRN07','pool-61032eeff0bf9d3778941182b819c4f24b7fb69b07e34c15cf54c37b196d7efd','1a8471056bb17baeafe940cc769818facaadafd35d85c3ad6b4d584440bb95f3','d93faae231f135f5e8f414057faa72978dee236c99c22c06940654d5c5a896be'),
  ('SRD07','pool-8ef8e2742bffe093d90f608603cf9e0e64cf9d8377694c80ba1de3f3772e5416','a73fde723d0b52fac4281851c9b2dcc33b993511cf1a0ac5b878224f418909cd','521a7935a3e2afe383d37b449d3c74f984c624daa95d145291e996dde2ba887b'),
  ('SRM07','pool-eb896461327bd22b74dd582dbde4fe1353f3ed5fd5d530913613c2ec5498b285','cda5c3dc4b51c19b2d8dc2c04583de73ba209c365878a3704bb7cc87e8bff983','75cdc08e11f324e8aa0d295cc57d3cd6860c131920cdceae6e88d1a9e46e5089'),
  ('SRG08','pool-a339a01cff25e1e80c88f514daf77a41735e2469619907cb8f0075b2d7b51380','1fdaa9a7360d20173711d7ed461b4bbc0de246eb68006cc7ddcf5080384d27c7','884ff77880ddc3ce37355f4bc64c62825b8d3158d52ff63c6152a46f0b5b8f55'),
  ('SRF08','pool-9280af475f2620cd9fafbd2087a5b8d022713fdcd1dbfbbd999d3a93c4d0564a','a547d05c781bd418f44c45d58489832ab33cb61468aa4a8eb11e721576b299f1','d63a1dbfb5485e4029a2f845819d11cb2e9e2982280ef65a6dc252827559b71c'),
  ('SRN08','pool-0311f52620a9cca68a80cb6b610b15c21b50760ef2e0278cbd27b8249aea3555','0357b562966b04a7ec2e41b8fae9ea51b41b441512484455709bf048739d77ba','e4a5b91d773144e8b26c9b871eee96134bfc18b16242c4be5961aeae96d41d01'),
  ('SRD08','pool-272bcff4767d87d4595bf08716badc6334ee526038fcc8c1aa7eeaac0b408176','fdb17d1572ec1acdd1e7035233aa65ddbede4d466e0366ecc1a825a1cba8fc1e','61950ab1260b31e09c7f5145388968f294a268a2fc6e54b2695b2ed2a8bc810f'),
  ('SRM08','pool-b945d7f7322c9799304cceaa2f65b1e6ffd2110e9ea7ef21565360790d402497','3cef49f86d856e4be2c79bc44f8bc65d7eb696251c2ad07a6158960fabbdabd9','ca1750c05494e9bac3718b7bc25d7906ea4caa379bf2099e737ad582ed97ec04'),
  ('SRG09','pool-d206cc876a84501203b770951f3a5b4396c6c6b848762f185690708a982704d8','62ea496fdd6afaa943a628d7ba7d89a5850b8f4097a52ac51a27cf827483151e','ff8dc4ea607cf40e3340974b519eb964feffa4000cf3c50e98d28dafc5f48fc2'),
  ('SRF09','pool-e843680bf30caa24029d6c5294b9f0d043a0d577018e9ef1a280337707a80ea8','cfa52836964c7f181ce00dcccafce60c724f76d863184e328d766b742844d130','fd250dff03f5a633cbc0990c6076c5ba34dfe238bb04cddf316ddd775ffb7aa6'),
  ('SRN09','pool-802bfaadf484eca39974efe1a23e982a131e85d6ee087df1b5a6073e159fbcc7','44fdd16af19e72aae0f9fa9ea146b7c4c0a7cdab10176c4b071fc6c92112ebd7','319aac56df8cb44e708969715810eb3c92f7ffa9e723eb939325df72777b6e81'),
  ('SRD09','pool-ce40adf1100a02c8bca37d635392456d54c6a14338ce60b582eb4e114765d91b','bdc77b85fe15ca68a7456263a95750e03eb92d23a544fa557afe3e4107102b0a','616658a800672aaaec16c4aec088f31e52de711b44c3b23603f525fa4d88b25c'),
  ('SRM09','pool-8795dbec66d31a4c4b2b8a0502e85784b7f3dce921d03940f4bfd322cc99b53b','46c071e06e0a8e4bdf624cc4c4342da84010c986ddb1fc1ad680bb5e712f05ed','9e8637d151be237f484cc91868161ce017f4780a29bebd738bf9d32c0a20f51e'),
  ('SRG10','pool-ab9b114c2ba388325c8a63abdb7504c19cd4c92c62bb7e7deab67da287ee0dfb','82ef2e128e7bd7ef61c11b982a44a1d8e60e015530e8e841835423b85359ed9a','981c7af3d08a075eaf26a88ff012020e1d11eec0b2bd40b1bca15181379e0d00'),
  ('SRF10','pool-cd4a4d31e2e1f26651269e4b338457beeac97061c9835339dfd519b1dd35aac1','a9265742ec47b70d9009b90379261a3ffbf6ca7cc35542ce0b129b4e6b3ba1ac','3f897c8d4ee52b32ca68190ffdf303b93f45a73f8fa2a08fff9f843e43d441c0'),
  ('SRN10','pool-e7c99707d47a1d373ebd50d3e66c3580fd22e1039bb8186ec61969ea7de11559','5db57f314de46424bf69738e8b4df0707a23e0dd1d207f6d944b07d49a886f53','ea3ad0695e05c4e90b91587ae158f76237ef258e9b3429774a26337a1a561b39'),
  ('SRD10','pool-d6c02d3268934dad53745bf48718332be80620c9469dc5069e35596d70587ff6','e3d7d8be5c6071bcae67507ae9e601b577e8293fb53254bf9f5735695cb0e62f','1e56a14e6e5d8e06786dc1ba854bac2c7aa519189bf828e9bfb21cfbc3b97f8f'),
  ('SRM10','pool-11afaec4827e76b63acf8bd78e7e98e65582cfdfd366de0f942eb06e7903170d','02e7e9527c0bd155e4b452b862477385845ed70d90f0f7a8fa1b671693894c65','273f1e36a2cb41207bb9b0b2aeaf9b555a8d2f0c150e295fe8a3ab26dc97a2f5'),
  ('SRG11','pool-ee5a2e76bc313cf40b3e7cd0c0e878f474df055217e1fa5251903bb619c8b1d1','d2c0a5b36590299d142cb4a2609c2f4a9f994e8d0a2cf7c405028c11f2883655','536b8ec105e474daf747b49eb035f349ff0f3210229847e75411a694c31d6ec9'),
  ('SRF11','pool-48f3b76005b405d2c78ff8bfdfb999f70e9473c2a99e60adf7dad8bb8ef85695','2dd7d0bf8b56519bfbc8d7474ec18e33944bef4bdf876905f6eec6379daa3557','acfabe26d43b4765d9aa12a065402e683ec11a35e0d89c271a51f90bf096ef7b'),
  ('SRN11','pool-8f1b17ac836679b5b3058ebeaf21f024387f846e8107accb1f66b028b910613e','484bd9e5e4fe6d01f89ae53b7df3f39b27886757e46493a74c54e444ddd42f25','22f0d5a804303b171d73baecb3e52f9691044cfa2b6774b4589a376d853f936d'),
  ('SRD11','pool-df6b7a6f33d7594c8ec220ae837b149db67ad40967cb70d841f548bbe422d1cf','892a533e19436aa33639132a5aa5f18b4eceff61cf8d7b13bedeccb29d6e8846','048980390c06a3a86252e677e4f4d2a39ac77c705779ecf37589485d31c31058'),
  ('SRM11','pool-63475e8dfce577795487ef06fc0bc245a9f11ca138e36f400384ff212cc719be','f91a4fc7b6c44975c816fd285dd85d83f712790322ac708f45eda6fe434ec9f1','809ff417a628ba16e79e195be42887e375405a2dc9dcc8b2414eb04cea4e6c11'),
  ('SRG12','pool-17b483bf3c98b0b663d834ba11fdf7850ab1fc65e598c1a5a76be1cd36511893','465d7bed75c9a7fcc828ecbfbbecb2eb41221fcb41b48b36299dbc408928d245','d1392c6d2458e4ef7ec8f92bbdf016b831a64fa236e3dfc9a059f583a7a8aeef'),
  ('SRF12','pool-a08be086288dc0d255b12bbdfca10070d30bc233bc87ceaee3fe638001e6bee9','6769caaa0ba0482b047ee7a8f37dd627d89ccf94a885a7c53db73a2f091ab638','956b0ac555f058fea81aa486ad2d75bd3372b10ef3d1a74dd8122fdb59213015'),
  ('SRN12','pool-5b7d3674a040803df411005bbce7716cb043256084fe7cf3b1199f18f590f557','8d2e258a1b51d4ab3a81a7ff36ea83fa9bfbd791dc4c71b9f682de1e082988ca','4b666fcdd643bea8ee93bba319aa96a0a15dd80b16d14d8c9f5400cc1db2a757'),
  ('SRD12','pool-f7feb7a8a0e1cceca73d4eb36063910adfab7c0bd4c0e4266530b8eab3a95f09','175956b23d178ff644bd7034273ec93702ae83155c32838836bed691c40be235','5b25e56ccd2eb7a4bace716666c0f8925d6cee15a5f6e9d166f985f8b22a4347'),
  ('SRM12','pool-1f903430057fb588c420e90da57cda77159ff22438edbe548e8b6b8c6fa85f56','36885cec11220c582fec9929ed192509d0227605498b6fe34f92be6e65cea9af','ab1e35adb9b27fd51da806d85e17d61bcac92d2c2775a96d0f1643bf09a2df61'),
  ('LRG00','pool-16edcc1585a4e6748c89f1c4b8d5be52ba16f6e4d1c91c06ab04e92e55afd4eb','827a8498950e83641e02f9bea4aa435c8561e0d722c57107e3cf7fddd217ea0d','28ca057284c58985e0422e7ab484502dd449b2ca2e7601f257fde3523b6cdfc3'),
  ('LRF00','pool-5226ddb51bfd98bdc0a748006b5983b0a9941c884bb04fbf3fc16bf91acb57b1','f7c53e1214758dbe1130bbdf6b21cf50a59bbca2bff7a3fa8d64287ea482aa31','926267e57ff2d61880861d9b0f37528f9084263ab07ede84d72a8afab03f3d2c'),
  ('LRN00','pool-6e3d5ac712354a4dbe3738587ad2acaf6889f706333d126af30881f796196742','5972947ffa635e6146f457437186ba02113d48d5184a146d2f7544e2729c2a4b','5fd6bae3e13f10f67f0a7d61dea8114367d55403e0192c188d2191e4916e54b1'),
  ('LRD00','pool-eb4fa618726006f161fbbe9f2ae0f3f1de8752a3aae10a40f83a20148fb2021a','86fc5d2dbcb3aec2dbe500e39ef3b3de396746400a4a73404e4b6015245e3907','d78743032ae38047f6fb7dac672858970640211a72da75b2082d97bf1a983d72'),
  ('LRM00','pool-13d2edf79e0cecec9230a976e23479172cce411e7d1cdd2b23bd6c714b4c00e1','b2b82b87f0416609b4a4e4ee4edd1c3235117cbc4e71c47bac7e1a1a18744a09','19d0806c86510e4f59590f14c4a682306d11b9a868b73283463f6efd95fcb6fd'),
  ('LRG01','pool-566d0226fc7667b1a069a5b184043106b386de1044043e42dde96bae8820500f','699118ba3c5cbb42d699014894d8bee828ce01154123fa061adc1f9699b59150','8bd370d1cc026bafdfdce8fa151d7ebaa7a7184102fa8c18254da5f36fc11e68'),
  ('LRF01','pool-fa5f326718370dc22f2bf0dd3fef5ab03d8010e3c7d67b2b8e61f23a828e6cab','038c84b258757122efae6574e01c80348328a5e37650ab0d009eefdbd7fdb3a9','05efd8d4fc1bea749cee6a310de6c6e4d4e3029a4d2cffdc7d8d732d6d02395b'),
  ('LRN01','pool-4d2974bb2bde9de5da6a138182cb18890044b2cab2c72a45ce7a5cee38b2bdaf','5ce8f48e8759dd5b2776b7cecc19c92ace7f4b7ccdd8116c7b6d16431e479a88','33ec72736b1348116fc3f7e74d698bc5cb40088b8c5b825d6625c9bfa32e4f23'),
  ('LRD01','pool-fd9674c34f16fa84539020e5e2bf2595a8f8cf9df2e094419f05dbe987d57a34','091eb17a68707550e4630d119cf16577eee6a2565233defad4d8ab8a324f31fc','ad52771ee00a7523a3edcbe8525df40949a6d6a6998da7dc7eadf0292b74545b'),
  ('LRM01','pool-1516dbcf4a3f62d81aa34a3bc02df3a4e4e77f6c43581272af318e73190f0e40','69eef6bbd41106841183a49a883832c828965d6e3b0cfa34e739245aa5cd92e2','f8ce72fd0b87e8a628c19dd3c1c0f91364defa4025406c78785c9b14c8de99fe'),
  ('LRG02','pool-16d526fc47c31ee21ef614026d39fd1d7057701e8ac0de8afde3b4f6fdbd5442','99a9627010c5228ecefe9b9c9a3411435c2d28d35c4b27d5e5da3eb296889ca3','db8ebad357585b66f029420e796458aa65945ba545cd1dcacd79f927a2d4d5b2'),
  ('LRF02','pool-04c13ce4aee12d4aca279f396718d62813048f926510e588ddbe05793b53561f','2d90f6870e1bf534647c9732035de9beaff8ba41c0b66f643d47b5ccb4c2e17a','ad977983151495c9c5e1eb40812b3c870e454488159d23a9209d4fd071b8b66f'),
  ('LRN02','pool-08897c38eb984444a72cd5ce5d8b937276008ceb018110760e2a423e10513c9a','52f10ca0b6bfc94d51adc92f6a2a3d61b330f7c050eb7084f6245c79ef3e6f65','ca8a5c616df8ff58625b52f08e4ca70296ab58fd8d3177e2efb74c67113af5e8'),
  ('LRD02','pool-b1121d74598481ff2b609de53b527ac40692b98a1da5d35696c6bf6f2d2d0d79','a567edd7dd7ef55ee03feab35702a472c66c90f7186fae8fe8432279fabd1782','913f0ceb8ba81d96bfb4399d6b560cf8be22d6bb194cdb2ea3b102eecdab9e6b'),
  ('LRM02','pool-7f48c1ebdaedf1bb032d50e1c5bac444191c850e1e2308b02ff0b0d7d24ca880','3f1dbd8ad200b7d8ec2da7f6dee1b35a9d5e7150ff2d3ba647e0281ebe77ae0c','d3eba6b56433a1fc1d4dfc493578beed0cbdfd978dc37a97e634bd1fc348ccec'),
  ('LRG03','pool-c40af81cf66b0904bfca74726d2a727c9e4b8bca8283abbbbe4cec0236429512','05c32f013945b201de7f4b6e882c6cb1a966aaab75a0a0af24803f719b5eb26c','0f40bcfc8453073f7eb2abf4d97b9233c5564b471e827dc7ad3a259cbe9c1560'),
  ('LRF03','pool-6cd99fbc88f263605ce1b17e4ec714cfb11a352cb6a152da547d1d600d1b4610','0745519e10d525b4b0bbfce19d1eca79e297d93b07dcc5decbec2906c2fbc9d0','0b1d7788beece9ff80075c2dbe6c537c1a645e4fcfe2170c694ff70b4fb94f52'),
  ('LRN03','pool-fdcf6f30a1a5538f6f504e4cb514d3ecd0891bf90efa7b387685d354fe40c479','dd805d9d83f839163356d1206ba6a1a643def9fa25902ec3c76ba5a83a9f91ec','febe7e2fbc1effab8724a7c70a6d4d7c97343ad0178c56fdb6988726213c68f6'),
  ('LRD03','pool-249b0a97769f8be4b9a8beab64b2465d7677d4a7c70835fed4a0a3b3d8771855','5fe84687e5443778b893601090c1caacadf79c5e81a84d7078cb5762de4fbdf9','b899896a8da81f7c1f83e95218477a5ddccf5d2989fa9d2559abb41289990525'),
  ('LRM03','pool-4774b61d8e3f4dbc32e1566a6cdaabbd19a2e7be399c605524f1c5c2ce31724c','1fb1e5f512e8249840d79c0b95817afb0c7731e79a0350765b4e47f40d4cd1c3','5246117f2d70fc195044e137be428b72dcff5ea7ea1fc973561b9fb00e624631'),
  ('LRG04','pool-47a92a1422063c912b32627402cdc815575b123bc3b648cb8ed3adb2766e7739','d10f5c8c9c131db621bfd2bb6747a4df6f8158a9b93fb0e88d1fefea790cae46','b78b805c991d04dac93886201e56a2f791937975ee7909b4fcb16a76ddb6d86a'),
  ('LRF04','pool-aca7f9a0286b2a6e783d4f88dd4d437bccc50e1186f9c7356d2310c652a5ad1a','c0a8d9550951b8fdeb3576240df3b509369d522100eace1ea391a8b17ac82abf','e2e9833e12af096b72556849186300530de20d8ff09653b114fa918cf294433b'),
  ('LRN04','pool-0e8988ab5c2860eb1c4aab6459db8498d087c9b7bb3b7fafb50e59883005219b','7980ab549135780742b2213d0c42ad13073d8caf6d75c82589788498253d94d5','a10fada2f7218357f916c76466903351ed5042598ddc1af48d9a35d9de05e93e'),
  ('LRD04','pool-e283a35b6d3d08760b9c96fe575bb5e1c21d1079323a427ee4a1f5b91bf45fdc','59fd645ecaef320ccc049014c77076e9b8f4801f9f3fad2e25ca2bbb49dd74e7','95158e5e709cf44bcdc4578ea2b31cdec6fe7df35003b41b648ee869bc7fdf85'),
  ('LRM04','pool-df4ff9dbb32220da4334e1b731e9ad2338849333b5cbc40d11967379c9a08098','85b213f5b54840280e55fe849056adc9f3a051b24b505c16899af84c6ebbd769','25730c837e37a06aa9000c2155e1dd5a9d3c55f2af046f61126f1de6ae6dd07c'),
  ('LRG05','pool-d8a40bc6ab36f10e9976296836fd133b4dc1cf16777b808ee8009cc468bd364d','aab6b97e7904a0881b7a27d4f75185ed0c3c78b574ebbb3ea2f961c9e0293526','07cbcd24f7b5dd981e4363a6824b4762e8a1aebcb7c9e825474ac8670ff28cfe'),
  ('LRF05','pool-f5e6eb4317e06665e32efde574c686ef2ead631c30f4995f0a0abdba8eadc883','299dc17e734f1d0f6c9a5a912e32705f7ec45c414d68b2a1c477043a97a38a50','7713bb9b2f6bde64260c19add3bfad8412bf12d65bc53bba38b07ad450c4b753'),
  ('LRN05','pool-fb46e2dccf200e52045c01e3cdb09ad8a5e7015439d503d465c6e9658495eb87','6caabed5f41371f16caf9f418e746b54725ae624b71ac09a204601b5f0a80e92','6bb4328fb39aaaf7cbec20b61695f8e3bf686e2b747b00cea79ada94c8d64299'),
  ('LRD05','pool-38dbbcf6724f04a3eac0996d2feb7b5a889333668869129a2a634b35dbf7314f','43edaa35776dfe016c20defe64ccbc4cb53ca19446a8eb171bcc0a9c28e6b759','579f9efebae5cbb6cb8d02c6755ff58d37e611d434083de4a70a75b3006ebaa9'),
  ('LRM05','pool-2057c01950f64a9ce32c471a8a9ae7527a33ef7fe8018857f7ad351a3d9e17d0','fc939cd349ec0c044f00710cbbee66e415f8eaaae5ec4f258b34f6f49aa45845','be419694b83810dc887d3a1f1a5942d2d2cfd7b82229827299cea91cb8da8b11'),
  ('LRG06','pool-63433e67ba8f2d9074be74501b3d80de7a323e011220d17c6800588fc29b6a12','e325bf00147203305c7cf3589bcbae2d97a6af3eb1ad8dccfad4882712f8de3a','88c8372939b3c6f37943b0e12315a4755cb2e6c4d6fa512a614b063f399b0b00'),
  ('LRF06','pool-590464f186c99ea212a83080645906f37c7a254b59b61f2ce32df34254b23ab7','84d0626f18a09e1514e9c714a5110c54c0409c740e94700660585fc1f538667d','3a37df7495677c78fe136872dd909c2a85e592d75b724e3ab48b0f70bb980b37'),
  ('LRN06','pool-877b7ecad9b3833317a6bde897624e9b7d0808aeef6e6a0b574b1533383dfa23','959a2c281005c6c1c7c9dc6abbebda9172a64bb87d0961df33441f2f62275b06','357350e95bde2c82f2fe8576a5be394d2d52029b8a12e21cdbf23dd3291a4603'),
  ('LRD06','pool-aae0d39b64c0f334c4879082bd8b05314b91e82f2e0a523c1508aa8f5e4a1146','c8315a7e118ae0df832066879c7129c2620974172645a37452e2ee494158e04a','6f63a8256830f52629884debbc69dd4456b76a41b76d19a154c572226ea60eeb'),
  ('LRM06','pool-ea91f26d56d311ff7e9b73a9e8d7eb4cf5d342af4679919b70f7a542a3db18db','9272705e0444f238bec81dca411c8c4d9f0e79efb290e85bb268a4113a627c48','dd15555550df1705a2d22021c9b6e2e51cd8dfa00d26e10a7ee836c357696e25'),
  ('LRG07','pool-7762c30501424e98bb0c88f27dfaec918157377ca178ef60f753037c5b1468d4','bef435458844b523efe0d413e0ff27c452234145645dbb5a4afb1b1b2b3a7a35','e5dd6394482be954264168eb89870d635082136464c0e8397c51b4b73fe49b3e'),
  ('LRF07','pool-f42e4c4a39fbb403a515492a309f4ab345cd6e0effa56ebaa659f32c5de5f55d','412cb07d8b0dee7e46c61bad9f763ddfcf27ea97065e9ce4893a497f901738f5','aac799b25dbf4c5fc727c51f868abb1c995871d4fafe83f2afae6ab21617778e'),
  ('LRN07','pool-cbbe1828b9fca5b6aaa6fcabea8452f4843d72f1fe0eb8760ee571019f0937b3','2f68d6b48a9dc5acd34d0226a353da059f0d12ae1a39a39f7e48fbbabaf89baa','4c620a3a1059caefa84ee9c296d5db0615b3d386b1f56610487915d3bff98ad5'),
  ('LRD07','pool-af6f2401f771b9098b08bb8ad4d0e54425a5e637fe5ae25e039f328fe2c83789','362bfdbc2d6055c9ebb2a1776181243214d1d706c9d31530f3fbfc3f0a5e61ad','b95b0dc0f8ef54c1f83cdfea30937ef508b642be96c84a5dd2b404aa28dd05af'),
  ('LRM07','pool-29f39f2ab3e1a872a5cbe486b5e7768cecd2491e754bf7b8b98d25eb63debb1f','a26f3cfb948ee1e222e31c1425a2a4ce20c01ba26356459300478ffb6baeee4a','6123766e8825fc5a4a76d5bbf21c2b97aee6b245faad828d7eb2fd7e836d66cc'),
  ('LRG08','pool-268cd7439c8e70a0db004f9abbe0ab774e944b9f815b533b2a4ed59290dd1502','9befb626137ca95daf9f431c33b36f0d89b39aacd8db46d780c8e2b6ec646f32','bb0c640b7f1659aab8ebe34b63d48be4bce7f538281a0f4ffcee092527510b52'),
  ('LRF08','pool-b4245d7b16077f8ad282157508e05671a5abffa8ec66fca4835eab8391ba4ef2','e9ce63841e656f0162cd9fa6bc76a1af3c23406d454fc642701767c25d2186cf','34b8a29d395a1238a16cacd3575d9c96ef64be267d8ad849fb2f8604dd3fa4db'),
  ('LRN08','pool-c6d2367c0996f1427eef03bbad2b955ae7af1d128e01a25f9e3d3a2d1f7f7979','1f38fd8183c948ba63554b824964f449cffd956597951dd9e660eb92e19024c5','59501c2840afcd533a3c827d41687badd3c6c7708a694f7e1245a38cabb3d77a'),
  ('LRD08','pool-8bb90eb9492f2bcc3d9bc326d7f8ac7572e6b218cc92b20c2007e43dcdf8f949','a6aa2b50d312fdb28302e7fcfcdb2c5df63794ff1f2e036519fbb9517392c633','1eeef078ad95bbaae0b358dbb0e006eb325fbf5f84bf1fb85b0d72062352ae6b'),
  ('LRM08','pool-3420b77eba9fa5d4166b719e8a55ba8a47d0f5c9c17832f84eaa847c7ca68363','4493e14b43156223ade36af04f6e54db4ec32647b2a6c6f9e8a2209e21219307','5564cd62adc77759f0764470dde97f95a0912db5036a86d6949441bca27a7e3a'),
  ('LRG09','pool-48ca52dc38c2f993c347a7e53eba2632eef46091def4377b0f79337adab3ee3b','ffb508756d646fbc41e8457c53b5118234413c8a1b5c93e7d64dc759c455d264','c552adc3ccd090ab858e79302047f69a1fed6d444b4f938fd2bda570af186322'),
  ('LRF09','pool-bdc6b8968553a06dfcd982cd5c0738d6c59a0027911692efde516f4498fb986a','9b404e59d937880158ae84d58c320cf14c583b5dad027789b8b94650ef6451b5','40edb34245e11919bc1622bc65762c91f71a03ccceab4ca9f93ffed54b18a380'),
  ('LRN09','pool-ada1dc3a2cb46e742f877e47bb2073fb95f4a2574cf7a14ac7e6c0ec8cb2f974','6364d610109de5b329fdfd6106b1e2b17b5151ffffc6d8b09e1b7f4e98176f17','d18ccf7be6bf529ab234b04be7f3ce7c85d124bacdee019975933d6e976fdee8'),
  ('LRD09','pool-82d5bc8db287b301adcc8edc04d6c1b0641cb40e3964c5da972c53ba9f06744a','8a558862eaa30852369f92b4f9377c4654735003388c0365f263409a2086e8d2','a2411c7684e292350a04e3fc11cd95a4b06b1f18f17e0b0c9002ae5b9538a3a5'),
  ('LRM09','pool-839829016ecc9a65da17baaacbb5bf1d1123140b939f8d5ee31d8d8149aab236','d0bf99e72ada7af70dc3a53a23d57cac05a8b26244de951975b191ef230b511e','a2d8a11ffaf71d0c90973f43e223b3fe3910c4895ae4f15366d88f78dd0e5460'),
  ('LRG10','pool-b33bc7a09e095c5653d9f5668ca58eb64846e2e20299755b49c9517a3ea35e73','7804d4d09f38b4271af98aad57c04e1aebedb6649de847c64d5457f5b67998ef','ba5a50b145210b7bf393c90bf52eb3fc7ffe0cbf847f4d75e3288aa7188c1052'),
  ('LRF10','pool-d44cc13c07edccb2a9b7869191f974a5d524b64a0d3effe069f113d4b8404653','8b95f6a4eebfab7cce7729bc1811d61988cb2229c64bc4cd3ddb7b0f047db497','967ccd312470ed7fbfd77e1057a0166643ea827526e8f124233f6cc1968747b1'),
  ('LRN10','pool-8ae6a76cd15647598db62b7ad5342f2f53613105520adf3a61612467e5ea4cd8','31bdc36db40839609a22b059338e3bfc0f37290a295c3e6933e2ae8f4affb45c','b40fa760cfa3b5cf0c9e73cf3fb017253fae1ac91ed2169ac3a17088c834ea94'),
  ('LRD10','pool-f812fc31d7c37ba1f1c92617c6a0cffdc23c648a20bc34455571cca343468409','68d367b091e7129885243b5058f1277a19d1579fd0bebd456355163e84a85c19','98823359636b70d316b33c64f0ae7d4b01c2a383b80a58ff4c42b2075b1abf61'),
  ('LRM10','pool-18aba16e2752625c9bcfd244d530226b80b3ae7fb0c135472e5ab9271bb3c7f2','afdc44aedda88d62c1486aa98005a8afcdebc93667ec93cfbbe4e54c2b227077','b032546abd0c4f9d149c1a1ee03da54900d9494acdc5fc5517381343ae49253d'),
  ('LRG11','pool-39487cf5a3ccca1564f038e8550059eebecaec506365bb02e307134eb3297c84','86960680395ea8317d308e9523183734c752007af8c5db0692f88245897498d1','63246b39caae3edf8befb53b4127267ec0154a06e250d5a78b941ae0cbcafa9c'),
  ('LRF11','pool-7acfda8cf14152694e9ffb636444ef39e348f2c0508271aca0a7d0a904318734','f3d4514c0dedea5f07f29252dc1ffa717fe3cc61f3a0e615b88e5fa60c905164','ef5e180a6aa22210d6a7d6cff9c0d3aaa1bf1b70666ecd911bc5e5f148f93693'),
  ('LRN11','pool-43400799fedc62c9f3f1ceb50c57b07be473c3ddc119fba0ded9e9fa7fd1a54d','7ae24b98d5476efa4331350fbcfcf56081bfc00cb98d844442fec657e04d0708','fcdd840ba36233cfb4eab87ddbf4cf9e472385756f59dd4dc7b787e984973418'),
  ('LRD11','pool-20facc60915a23fc2580962b541e09d0767390c8b5118362b22beae0a011987d','aae6ef3b9d49f1d399d1cc8e5e5b17e3e939989e2c62a0735c3ac92829781247','7dc206231076b266ea2b27b6e130f11d2d0ce297062e5797e7a9c92d12ab0ad2'),
  ('LRM11','pool-ac8505bf0091ce48c79ac49ea45f3fc72e9f3dbe63850d53f2609dd578ddbd21','a53a4ca2344869867b72618d3f6849dff6ae9e753b0aea680c357ba4f1d863c9','9b3f1e22e41da74948ae83238d97c2343d002ef84d8d70c2f39479f74e652c33'),
  ('LRG12','pool-5cdd461300e7c8c4ef38d51f561574f240522321a9b365f66e227a2b02302696','e6ed4563eef5aade55714a7fc839c71de082c6bcc761b3f22ba5a55e9e4bb3f0','81d3a8344115370d6b57282a2f96d4897d27c5c6f435f8257f02bb184193de36'),
  ('LRF12','pool-723ebfe27a7e623c86c314ab44891f2238c0113583ff45a572675117a5547718','2dca6748da73c8c3c305a5e7ddd2a36593376c8c54563d1232bd6109db630f94','07c909a7a3a121600744f5eb614ff9e8c2db735cc103ae6f39879518f0852762'),
  ('LRN12','pool-8d97c222661768a504404313a5f9dac755924b5a8529e8db8deaa81edc5ac013','ff0ea19d48d1de29ce70c6efe683b3f888adb436f91513542faaa2cc14b25641','38c245d98d4b2624200c4bd23797508b70b7cd44797227f5bba00ec8eda358cb'),
  ('LRD12','pool-d0ba8557e5554c4e2dbf38d00fb2e84c52f6249ea1002fad0389ec0be2b769c7','93117c52b04ad68b8f9b34b4569f7c7e33bdee769c477f31c9a4065dcc20e723','93619935185e1517ead49803184b57559fd48887e18bf58fed4de6a48f303b48'),
  ('LRM12','pool-8a0f228655a4e106ba050d9e8009d67945bd90db2af05bf94768967989198b30','5fd1aae78092410b4385c7fda406ad4350c9bbf22fd4e6047591901027c9507b','e0e01167b924c4c0360f73f7c82727ff784e61f45cbe79d912629125322807e0');

DO $release$
DECLARE
  native_text constant text := $native${"grants_match": true, "held_provider": 13920000, "held_slots": 1200, "held_target": 18096000, "inventory_sha256": "62ba6578592d27ad1228831219b751ef29693d57234731f2040f99a7c317a851", "output_sha256": "5e71f656e54bcdeb169380334fd91fd60602fe8c830fdc465916a17d53ae2154", "previous_held": true, "rosters_match": true, "routes": {"D": {"accepted": 20, "canaries": 2, "canary_ok": true, "coordinates": 20, "failed": 0, "issued": 20, "matched": 20, "provider_total": 40586, "selected_count": 20, "target_total": 52770, "unaccounted": 0, "unresolved": 0}, "F": {"accepted": 20, "canaries": 2, "canary_ok": true, "coordinates": 20, "failed": 0, "issued": 20, "matched": 20, "provider_total": 28554, "selected_count": 20, "target_total": 37131, "unaccounted": 0, "unresolved": 0}, "G": {"accepted": 20, "canaries": 2, "canary_ok": true, "coordinates": 20, "failed": 0, "issued": 20, "matched": 20, "provider_total": 38599, "selected_count": 20, "target_total": 50188, "unaccounted": 0, "unresolved": 0}, "M": {"accepted": 20, "canaries": 2, "canary_ok": true, "coordinates": 20, "failed": 0, "issued": 20, "matched": 20, "provider_total": 20270, "selected_count": 20, "target_total": 26362, "unaccounted": 0, "unresolved": 0}, "N": {"accepted": 20, "canaries": 2, "canary_ok": true, "coordinates": 20, "failed": 0, "issued": 20, "matched": 20, "provider_total": 10371, "selected_count": 20, "target_total": 13492, "unaccounted": 0, "unresolved": 0}}, "signed_set_sha256": "fe669ade1fbf6b8a6ab296a0ed74a804b6657354a98580768fe06f6f78907d42", "slots_sha256": "75449371d7adbacf8a924b53400364708c7a1e27fa2867889054180e847a5223", "study": "linked-recipient-2026-12-23"}$native$;
  native_sha256 constant text := 'e7b91a6d0a370de66c33d1f9367f6e0fd43f41ab7df2c1d62bb0e34ad439f0a3';
  review_text constant text := $review${"actionable_error":true,"budget_sha256":"150c8a1367a194c9e084b29199038ca9408c413ca5a80b6a5521667845f0ead5","budget_verified":true,"canaries_reviewed":true,"capture_sha256":"086d9a37a7dd2fdcdba716f892a7f7bd92a924967084d227f8054e8dc77df17d","common_defect":false,"companies":5,"controls_passed":true,"custody_verified":true,"disputed":0,"duplicate":false,"error_companies":4,"exposure":false,"identity_drift":false,"independent_information_verified":true,"information_sha256":"de1248fbf9e76be1d529177a9cae4782d3e9396cbd217e1da8977f47ca029c8f","inventory_sha256":"62ba6578592d27ad1228831219b751ef29693d57234731f2040f99a7c317a851","output_sha256":"5e71f656e54bcdeb169380334fd91fd60602fe8c830fdc465916a17d53ae2154","paired_correct_companies":5,"prospective_provider":13920000,"prospective_target":18096000,"protocol_sha256":"96c97f624d47514ec95e43ac84736c1d98d50a4b3ed0649516e188e8c09ef6b3","provider_total":138380,"review_sha256":"54a4e4a4addffe0eac93aac4bd83812d77e531774a7a0ad5fe7ed1370cd4c3bd","route_sha256":"aeccd5f895ecf17d3f31a5a992fcb862d56b79928a9069c19064f69b2c7cf5e4","route_verified":true,"routes":{"D":{"issued":20,"reviewed":20,"stop":null,"valid":20,"verified_signatures":20},"F":{"issued":20,"reviewed":20,"stop":null,"valid":20,"verified_signatures":20},"G":{"issued":20,"reviewed":20,"stop":null,"valid":20,"verified_signatures":20},"M":{"issued":20,"reviewed":20,"stop":null,"valid":20,"verified_signatures":20},"N":{"issued":20,"reviewed":20,"stop":null,"valid":20,"verified_signatures":20}},"signature_check_sha256":"26e7b1b6e932e713983e793b28f450181b81a5c4b82b4f0af7134454d2378705","signatures_verified":true,"signed_set_sha256":"fe669ade1fbf6b8a6ab296a0ed74a804b6657354a98580768fe06f6f78907d42","slots_sha256":"75449371d7adbacf8a924b53400364708c7a1e27fa2867889054180e847a5223","study":"linked-recipient-2026-12-23","survivors":"GFNDM","target_total":179943,"unresolved":0}$review$;
  review_sha256 constant text := '95fb13c1e87c72d941704a46c36ff570ef49c78267094b3863ab3001ca39f94a';
  review constant jsonb := review_text::jsonb;
  ids constant text := review->>'survivors';
  observed jsonb;
  available text[];
  billed bigint; reward bigint; reserved bigint; reserved_reward bigint;
  changed integer;
BEGIN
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
  THEN RAISE EXCEPTION 'Linked recipient requires migrations 1094-1096'; END IF;

  IF encode(sha256(convert_to(native_text,'UTF8')),'hex') IS DISTINCT FROM native_sha256
     OR encode(sha256(convert_to(review_text,'UTF8')),'hex') IS DISTINCT FROM review_sha256
     OR (review @> '{"study":"linked-recipient-2026-12-23","companies":5,
            "protocol_sha256":"96c97f624d47514ec95e43ac84736c1d98d50a4b3ed0649516e188e8c09ef6b3",
            "inventory_sha256":"62ba6578592d27ad1228831219b751ef29693d57234731f2040f99a7c317a851",
            "common_defect":false,"duplicate":false,"exposure":false,"identity_drift":false,
            "custody_verified":true,"signatures_verified":true,"controls_passed":true,
            "canaries_reviewed":true,"route_verified":true,"budget_verified":true,
            "independent_information_verified":true,"actionable_error":true,"disputed":0,"unresolved":0}'::jsonb) IS NOT TRUE
     OR jsonb_typeof(review->'routes') IS DISTINCT FROM 'object'
     OR ids IS DISTINCT FROM 'GFNDM'
     OR EXISTS (SELECT FROM unnest(ARRAY['error_companies','paired_correct_companies','provider_total',
            'target_total','prospective_provider','prospective_target']) AS t(k)
            WHERE jsonb_typeof(review->k) IS DISTINCT FROM 'number' OR review->>k !~ '^[1-9][0-9]{0,7}$')
     OR (review->>'error_companies')::int NOT BETWEEN 2 AND 5
     OR (review->>'paired_correct_companies')::int NOT BETWEEN 1 AND 5
     OR (SELECT count(DISTINCT review->>k) FROM unnest(ARRAY[
            'review_sha256','capture_sha256','information_sha256','budget_sha256','route_sha256',
            'signature_check_sha256','slots_sha256','signed_set_sha256','output_sha256']) AS ev(k)
            WHERE review->>k ~ '^[a-f0-9]{64}$' AND review->>k<>repeat('0',64))<>9
  THEN RAISE EXCEPTION 'Linked recipient requires independent information, signature and budget evidence'; END IF;

  IF (SELECT count(*) FROM jsonb_object_keys(review->'routes'))<>5
     OR EXISTS (
        SELECT FROM unnest(ARRAY['G','F','N','D','M']) AS t(k)
         WHERE (review->'routes'->k @> '{"issued":20,"verified_signatures":20,"reviewed":20}'::jsonb) IS NOT TRUE
            OR (review->'routes'->k @> '{"stop":null,"valid":20}'::jsonb) IS NOT TRUE)
  THEN RAISE EXCEPTION 'Linked recipient requires complete routes and exact survivors'; END IF;

  PERFORM 1 FROM arena_ops.approved_scopes a
   WHERE a.scope_sha256 IN (SELECT pair FROM pg_temp.lr_reviewed UNION ALL SELECT more FROM pg_temp.lr_reviewed)
   ORDER BY a.scope_sha256 FOR UPDATE;
  IF NOT EXISTS (SELECT FROM pg_constraint WHERE conrelid='public.collection_jobs'::regclass
                   AND conname='collection_synthetic_key_scope' AND contype='c' AND convalidated)
     OR (SELECT count(*) FROM pg_temp.lr_reviewed)<>130
     OR (SELECT count(DISTINCT h) FROM (SELECT pair AS h FROM pg_temp.lr_reviewed
                                        UNION ALL SELECT more FROM pg_temp.lr_reviewed) t)<>260
  THEN RAISE EXCEPTION 'Linked recipient registration or synthetic guard drift'; END IF;

  -- Rebuild the exact read-only ledger projection after acquiring the same locks.
WITH pinned AS (SELECT * FROM pg_temp.lr_reviewed), terms(code,mdl,route,cap) AS (VALUES
  ('G','meta/muse-glimmer-1.5','deepinfra/fp4',23000),
  ('F','mistralai/mistral-5-flash','mistral/zdr',6000),
  ('N','mistralai/mistral-5-nano','mistral/zdr',3000),
  ('D','deepseek/deepseek-v4.1-flash-1214','parasail/fp8',23000),
  ('M','thinkingmachines/inkling-2-mini','primeintellect/flex',3000)
), blocks AS MATERIALIZED (
  SELECT p.*,t.*,left(prefix,2)='LR' AS linked,right(prefix,2)='00' AS opening,
         CASE WHEN left(prefix,2)='LR' THEN 'Linked recipient (linked-recipient-2026-12-23)'
              ELSE 'Commercial state repair (commercial-state-repair-2026-12-23)' END AS study
    FROM pinned p JOIN terms t ON substr(prefix,3,1)=t.code
), windows AS MATERIALIZED (
  SELECT b.*,v.scope,v.first_slot,v.n,
         format('%s %s %s window %s',study,prefix,substr(bid,6,12),v.part) AS label
    FROM blocks b CROSS JOIN LATERAL (VALUES(b.pair,0,2,1),(b.more,2,18,2)) v(scope,first_slot,n,part)
), window_check AS (
  SELECT w.*,a.enabled,
      ((a.purpose,a.slot_count,a.max_spend_microusd)
        IS NOT DISTINCT FROM (w.label,w.n,w.n*w.cap::bigint)) AS pinned,
      (SELECT count(*) FROM arena_ops.priority_audit x WHERE x.scope_sha256=w.scope) AS logs,
      (SELECT count(*) FROM arena_ops.priority_audit x WHERE x.scope_sha256=w.scope AND x.applied
         AND x.slot_count=w.n AND x.changed_count=w.n AND x.action_counts=jsonb_build_object('add',w.n)) AS applied,
      (SELECT count(*) FROM public.collection_selected_slots s WHERE s.batch_id=w.bid
           AND s.slot>=w.first_slot AND s.slot<w.first_slot+w.n) AS picked
    FROM windows w LEFT JOIN arena_ops.approved_scopes a ON a.scope_sha256=w.scope
), protected AS (
  SELECT count(*)=130 AND bool_and(pinned AND (opening OR (enabled IS FALSE AND logs=0 AND picked=0)))
    AND NOT EXISTS(SELECT FROM blocks b JOIN public.collection_jobs j ON j.batch_id=b.bid
                    WHERE NOT b.linked AND NOT b.opening)
    AND NOT EXISTS(SELECT FROM blocks b JOIN public.collection_selected_slots s ON s.batch_id=b.bid
                    WHERE NOT b.linked AND NOT b.opening) AS intact
   FROM window_check WHERE NOT linked
), rosters AS (
  SELECT count(*)=65 AND bool_and(coalesce(
   (r.namespace,r.purpose,r.route_map,r.slot_caps,r.canary_slots,r.max_unique_requests)
     =('evaluation','evaluation_chat_v1',jsonb_build_object(b.mdl,b.route),jsonb_build_object(b.mdl,b.cap),ARRAY[0,1],64)
   AND n.mode='live' AND n.harness_commit='2e32ac05d341f332599e5a56b9cfbc2c88993bd1'
   AND n.experiment_terms_hash='sha256:1655fcba4ba721aa1559c073e1430853450b1771ebf2dea7c74c5a74c4768df1'
   AND n.models=(SELECT jsonb_agg(b.mdl ORDER BY i) FROM generate_series(1,20) AS a(i))
   AND n.scenario_ids=(SELECT jsonb_agg(b.prefix||'-s'||i ORDER BY i) FROM generate_series(1,20) AS a(i))
   AND n.prices=jsonb_build_object(b.mdl,0) AND n.budgets=jsonb_build_object(b.mdl,b.cap),false)) AS intact
   FROM blocks b LEFT JOIN public.collection_evaluation_rosters r ON r.batch_id=b.bid
   LEFT JOIN public.collection_batches n ON n.batch_id=b.bid WHERE b.linked
), grant_state AS (
  SELECT count(*)=130 AND count(*) FILTER(WHERE enabled)=10
     AND bool_and(pinned AND enabled IS NOT DISTINCT FROM opening AND logs=applied AND logs<=1
                  AND picked=applied*n AND (opening OR logs=0) AND (NOT opening OR first_slot<>0 OR logs=1))
     AND (SELECT count(*) FROM arena_ops.approved_scopes WHERE purpose LIKE 'Linked recipient (linked-recipient-2026-12-23) %')=130
     AND NOT EXISTS(SELECT FROM blocks b JOIN public.collection_jobs j ON j.batch_id=b.bid
                     WHERE b.linked AND (NOT b.opening OR j.slot NOT BETWEEN 0 AND 19))
     AND NOT EXISTS(SELECT FROM blocks b JOIN public.collection_selected_slots s ON s.batch_id=b.bid
                     WHERE b.linked AND (NOT b.opening OR s.slot NOT BETWEEN 0 AND 19
                                    OR s.draw_cap IS DISTINCT FROM b.cap OR s.work_rank IS DISTINCT FROM 0))
     AND NOT EXISTS(SELECT FROM blocks b JOIN public.collection_standing_route_slots t
                     ON t.source_batch=b.bid OR t.successor_batch=b.bid WHERE b.linked) AS intact,
     sum(n) FILTER(WHERE NOT opening) AS held_slots,
     sum(n*cap) FILTER(WHERE NOT opening) AS held_provider,
     sum(n*((cap*13000::bigint+9999)/10000)) FILTER(WHERE NOT opening) AS held_target
    FROM window_check WHERE linked
), cells AS MATERIALIZED (
  SELECT b.bid,b.prefix,b.mdl,b.code,b.cap,x.slot,s.slot IS NOT NULL AS selected,
         j.job_id,j.attempt,j.mode,j.harness_commit,j.scenario_id,j.model,j.budget_microusd,j.reward_rate_bps,
         j.openrouter_key_id,j.deepline_key_id,j.status,j.finished_at,j.quality,j.price_microusd,j.artifact_sha256
    FROM blocks b CROSS JOIN generate_series(0,19) x(slot)
    LEFT JOIN public.collection_selected_slots s ON s.batch_id=b.bid AND s.slot=x.slot
    LEFT JOIN public.collection_jobs j ON j.batch_id=b.bid AND j.slot=x.slot
   WHERE b.linked AND b.opening
), duplicate_wires AS MATERIALIZED (
  SELECT a.request_hash FROM public.collection_calls a
  WHERE a.request_hash IN (SELECT c.request_hash FROM cells j JOIN public.collection_calls c USING(job_id))
  GROUP BY a.request_hash HAVING count(*)<>1
), evidence AS MATERIALIZED (
  SELECT j.*,d.receipt,r.response_hash,r.cost_microusd,
     (r.cost_microusd*13000::bigint+9999)/10000 AS target,
     coalesce(
      j.attempt=1 AND j.mode='live' AND j.harness_commit='2e32ac05d341f332599e5a56b9cfbc2c88993bd1'
      AND j.scenario_id=j.prefix||'-s'||(j.slot+1) AND j.model=j.mdl AND j.budget_microusd=j.cap
      AND j.finished_at IS NOT NULL AND j.reward_rate_bps=13000 AND j.deepline_key_id IS NULL
      AND j.selected AND c.provider='openrouter' AND c.key_id=j.openrouter_key_id
      AND c.reserved_microusd BETWEEN 1 AND j.cap AND r.cost_microusd BETWEEN 0 AND c.reserved_microusd
      AND (SELECT count(*) FROM public.collection_calls z WHERE z.job_id=j.job_id)=1
      AND NOT EXISTS (SELECT FROM duplicate_wires z WHERE z.request_hash=c.request_hash)
      AND (r.cost_microusd=0 OR (r.provider_id IS NOT NULL AND NOT EXISTS(
         SELECT FROM public.collection_call_receipts other WHERE other.provider_id=r.provider_id
            AND (other.job_id,other.request_id)<>(r.job_id,r.request_id))))
      AND ((j.status='accepted' AND j.artifact_sha256 IS NOT NULL
          AND j.quality='{"training_status":"evaluation_only","payment_rule":"verified_actual_cost_v1"}'::jsonb
          AND r.http_status=200 AND r.cost_microusd>0 AND j.price_microusd=public.collection_pool_target_v1(j.job_id)
          AND public.collection_verified_generator_bill_v1(j.job_id)=jsonb_build_object('calls',1,'cost_microusd',r.cost_microusd)
          AND j.price_microusd=(r.cost_microusd*13000::bigint+9999)/10000)
          OR (j.status IN ('failed','rejected') AND j.price_microusd=0))
      AND length(d.receipt->>'signature')>0 AND length(d.receipt->>'public_key')>0
      AND d.receipt#>>'{document,boot_id}'=d.boot::text AND d.receipt#>>'{document,standing_job}'=j.job_id::text
      AND d.receipt#>>'{document,standing_request}'=c.request_id AND d.receipt#>>'{document,provider}'=c.provider
      AND d.receipt#>>'{document,outcome}'='response' AND d.receipt#>>'{document,request_sha256}'=c.request_hash
      AND d.receipt#>>'{document,response_sha256}'=r.response_hash
      AND d.receipt#>>'{document,response_status}'=r.http_status::text
      AND d.receipt#>>'{document,generation_id}' IS NOT DISTINCT FROM r.provider_id,false) AS matched
    FROM cells j LEFT JOIN public.collection_calls c ON c.job_id=j.job_id AND c.request_id='eval-0'
    LEFT JOIN public.collection_vault_dispatches d ON d.job_id=c.job_id AND d.request_id=c.request_id
    LEFT JOIN public.collection_call_receipts r ON r.job_id=c.job_id AND r.request_id=c.request_id
), by_arm AS (
   SELECT code, count(*) AS coordinates,count(*) FILTER(WHERE selected) AS selected_count,
       count(*) FILTER(WHERE selected AND slot<2) AS canaries,
       count(job_id) AS issued, count(*) FILTER(WHERE status='accepted') AS accepted,
       count(*) FILTER(WHERE status IN ('failed','rejected')) AS failed,
       count(*) FILTER(WHERE job_id IS NOT NULL AND cost_microusd IS NULL) AS unresolved,
       count(*) FILTER(WHERE job_id IS NOT NULL AND matched) AS matched,
       count(*) FILTER(WHERE selected IS DISTINCT FROM (job_id IS NOT NULL)) AS unaccounted,
       public.collection_evaluation_canary_complete_v1(bid) AS canary_ok,
       sum(cost_microusd) AS provider_total,sum(target) AS target_total
     FROM evidence GROUP BY code,bid
)
SELECT jsonb_build_object(
   'study','linked-recipient-2026-12-23','inventory_sha256','62ba6578592d27ad1228831219b751ef29693d57234731f2040f99a7c317a851',
   'previous_held',(SELECT intact FROM protected),
   'rosters_match',(SELECT intact FROM rosters),'grants_match',(SELECT intact FROM grant_state),
   'held_slots',(SELECT held_slots FROM grant_state),'held_provider',(SELECT held_provider FROM grant_state),
   'held_target',(SELECT held_target FROM grant_state),
   'routes',(SELECT jsonb_object_agg(code,to_jsonb(a)-'code') FROM by_arm a),
   'slots_sha256',encode(sha256(convert_to(string_agg(bid||'|'||slot||'|'||selected::int||'|'||coalesce(status,'untouched'),
                       ',' ORDER BY bid COLLATE "C",slot),'UTF8')),'hex'),
   'signed_set_sha256',encode(sha256(convert_to(string_agg(encode(sha256(convert_to(receipt::text,'UTF8')),'hex'),
                     ',' ORDER BY bid COLLATE "C",slot),'UTF8')),'hex'),
   'output_sha256',encode(sha256(convert_to(string_agg(response_hash,',' ORDER BY bid COLLATE "C",slot),'UTF8')),'hex')
) INTO observed
FROM evidence;

  IF observed IS DISTINCT FROM native_text::jsonb
     OR (observed @> '{"study":"linked-recipient-2026-12-23","previous_held":true,"grants_match":true,
          "rosters_match":true,"held_slots":1200,"held_provider":13920000,"held_target":18096000}'::jsonb) IS NOT TRUE
     OR EXISTS (SELECT FROM unnest(ARRAY['slots_sha256','signed_set_sha256','output_sha256','inventory_sha256']) AS t(k)
                  WHERE observed->>k IS DISTINCT FROM review->>k)
     OR (SELECT count(*) FROM jsonb_each(observed->'routes'))<>5
     OR EXISTS (SELECT FROM unnest(ARRAY['G','F','N','D','M']) AS t(k)
         WHERE (observed->'routes'->k @> '{"coordinates":20,"selected_count":20,"canaries":2,"issued":20,
              "accepted":20,"failed":0,"matched":20,"unaccounted":0,"unresolved":0,"canary_ok":true}'::jsonb)
              IS NOT TRUE)
  THEN RAISE EXCEPTION 'Linked recipient original bills, signed delivery, holds or registration differ'; END IF;

  SELECT sum((value->>'provider_total')::bigint),sum((value->>'target_total')::bigint)
    INTO billed,reward FROM jsonb_each(observed->'routes');
  SELECT array_agg(a.scope_sha256 ORDER BY a.scope_sha256),
         sum(a.max_spend_microusd),
         sum(a.slot_count*((a.max_spend_microusd/a.slot_count*13000+9999)/10000))
    INTO available,reserved,reserved_reward
    FROM pg_temp.lr_reviewed w JOIN arena_ops.approved_scopes a ON a.scope_sha256 IN (w.pair,w.more)
   WHERE left(w.prefix,2)='LR' AND right(w.prefix,2)<>'00'
     AND strpos(ids,substr(w.prefix,3,1))>0 AND NOT a.enabled;
  IF cardinality(available) IS DISTINCT FROM 120
     OR reserved IS DISTINCT FROM 13920000 OR reserved_reward IS DISTINCT FROM 18096000
     OR billed IS DISTINCT FROM (review->>'provider_total')::bigint
     OR reward IS DISTINCT FROM (review->>'target_total')::bigint
     OR reserved IS DISTINCT FROM (review->>'prospective_provider')::bigint
     OR reserved_reward IS DISTINCT FROM (review->>'prospective_target')::bigint
     OR billed>1160000 OR reward>1508000 OR billed+reserved>15080000 OR reward+reserved_reward>19604000
  THEN RAISE EXCEPTION 'Linked recipient approved exposure differs'; END IF;

  UPDATE arena_ops.approved_scopes SET enabled=true
   WHERE scope_sha256=ANY(available) AND NOT enabled;
  GET DIAGNOSTICS changed=ROW_COUNT;
  IF changed<>cardinality(available)
     OR EXISTS (SELECT FROM pg_temp.lr_reviewed w JOIN arena_ops.approved_scopes a
                 ON a.scope_sha256 IN (w.pair,w.more)
                WHERE left(w.prefix,2)='LR' AND a.enabled IS DISTINCT FROM
                  (right(w.prefix,2)='00' OR strpos(ids,substr(w.prefix,3,1))>0))
  THEN RAISE EXCEPTION 'Linked recipient partial grant update'; END IF;
END $release$;
COMMIT;
