-- Commercial state repair (commercial-state-repair-2026-12-23).
-- Register 13 waves of five independent single-model rosters, 20 slots each.
-- Enable only the ten original wave 00 windows. Slots 2-19 still require two
-- accepted and billed canaries per model. Later waves need separate review.
-- Leave offers unstaged until migration and verification finish. No selections,
-- jobs, funding, backoff changes or updates to existing approvals.
BEGIN;
SET LOCAL search_path=pg_catalog;
SET LOCAL lock_timeout='5s';
SET LOCAL statement_timeout='60s';
SELECT pg_advisory_xact_lock(hashtextextended('lab-arena-claim-control',0));
SELECT pg_advisory_xact_lock(hashtextextended('collection_claim:finney:71',0));

CREATE TEMP TABLE eval_1097_acl ON COMMIT DROP AS
 SELECT nspacl,has_schema_privilege('lab_arena_owner','public','CREATE') AS had_create
 FROM pg_namespace WHERE nspname='public';
GRANT CREATE ON SCHEMA public TO lab_arena_owner;

-- Keep just the aggregate receipt commitments through the separate constraint scan.
CREATE TEMP TABLE eval_1097_windows (
  scope_sha256 text PRIMARY KEY, batch_id text NOT NULL, purpose text NOT NULL,
  slot_count integer NOT NULL, max_spend_microusd bigint NOT NULL, opening boolean NOT NULL
) ON COMMIT PRESERVE ROWS;

DO $register$
DECLARE
  inventory constant text := $pins${"batch":"pool-a3ec6f846926330d7750327aba23df5d7a2c6afc190ae915ee2eae50bb3ff42e","more":"21dd043fa21a358550014653352f28f920fcd2bdec950fc03d311e1db6ec050a","pair":"7e67e18e2057a16937d057248e468a30a527e5a32e51d78e5659b2d9c24084c3","prefix":"SRG00"}
{"batch":"pool-8f2d9ad846bdd9e7225f3dee5601d941f46b2032fc54b361bf641128fbbb40e6","more":"f285e833b52d51641c4f2073fc884ee52c8e7bc08ca9e7508e8153e01330a3cf","pair":"474771922490adc1c1a5b1650c32c28dd56f564492ffcc9ad72bbea01a303946","prefix":"SRF00"}
{"batch":"pool-b7d8e6d1aae356e1792d01176b35fa291b3a8f06e7d4997a82bef838a3d6e5bf","more":"ec126b66a410525537a0b30efe8182cd52f1dbd295b5c51bdac0c7f71bc1a8fb","pair":"7bf094175d1c53b3a3789ebe26ed35f0e36c0e43ab87936f03d4ac070f78c986","prefix":"SRN00"}
{"batch":"pool-924315c8a05291041d7b976e805fc6f4dbdc4db9fa22fda8c62ba3d6c23078a3","more":"7f0d351128f37b4b3283ab151703107161bc5b7787f81c98c4df8dea26b6211b","pair":"9153bc64c11e8628f8b2e80f917406a8f476f197af3cebbdeb2279d05271abdf","prefix":"SRD00"}
{"batch":"pool-3ee356d670be360e0321256c32d0500beab2cf59739509e5901b415dec667936","more":"9cf5cfdc6379b86c0065aa10c9f05077744812b3383cdff8d8be8db641689d0e","pair":"58d6db1a42946445b6b1eb6c704ca6cdcd486825f7aa9ff1838665b064c721a5","prefix":"SRM00"}
{"batch":"pool-77d788e807e0431d06ead9fcd37f2282e71534f1127118e347d84f219d099a1c","more":"0603c1f2a2221d93664b24753d330a3149bfe7935678db32ce73c829a2c4ff69","pair":"095ff2d1510eab982ca28be364abbfa10aff7e10f3b8ad4930859b3f609d11ff","prefix":"SRG01"}
{"batch":"pool-90ee647748aba819f0d0dbb7b2a17ca90877d4ffb917f1568be3efbc0abcadf7","more":"0b2bc3e9c8f651b2d6da11186a2b3c8282b0599f1b082943a9977c623dffb927","pair":"8b6253c27d32e225423ac3b3aa125cf1e65931449fc9f56681b46d6a046a4edc","prefix":"SRF01"}
{"batch":"pool-cf5d9f49d0f478a4f980684833c0504c1e97001fcff72e02fdd5438ae27c5bc3","more":"43bf1d6b4d01403dc0559a2cc9945bb1091e82fa346202f8851602ea64ca824a","pair":"fda502ae3275e2b1593547562f0fc6fdd161132014ab15c26c329092d305489d","prefix":"SRN01"}
{"batch":"pool-5d4ff7a920571378ce746796f178a689b1b197ae6e26de67d12ee3c5a0df75d6","more":"d8162b95f403fb5fd57922129ad4c56f6359107b511c1e9394c2c633af93b526","pair":"0fafd82926e9e1063f4ee208781d583cda24e0acf6d3566a263e5b01f56f61a8","prefix":"SRD01"}
{"batch":"pool-79337d9448bfeacc5c09482fe7545eb4c3ef7c70ce3e283c4b796d216d97e790","more":"72654582b028594c2e3639869c4df49fd3e416e32e8e1c24264d2ca6708e06f0","pair":"27c67d7c03f725ed22e6e8d8b1d45b52e98187539c483ef35179156ec2572604","prefix":"SRM01"}
{"batch":"pool-159ed021f626d9a074fdfc81491ecb794f70f6ea19586b9e6aa101f72e85fe0d","more":"c5aa718ae840a9bd776dd82ad9a107d795e1004a7fecf860e6762c5a7506442c","pair":"3763635d40f33aca56b56e01613f9c9cd8179ae4c33e36d16a7d35fec6b0777a","prefix":"SRG02"}
{"batch":"pool-613c04d5b1c9261c0bb85ac5079d6aca430c6a8b416029110ec90abc92727d01","more":"d5e2b38fa5f5fbc3e4d528243c0c4ecb5c547c6f7f135666de12573280dece02","pair":"e06855481cda636356c57431e8012f76c5a7a7411d033706ef2e00749ef401ea","prefix":"SRF02"}
{"batch":"pool-1a2a547f8fc3280c75f99cb6b09db120c30fdd16220e65f008a1f8f9c87c96b5","more":"7271508bd410852af415c7cc469408232e1d5b5e2511e9fdd8745430d0e63eef","pair":"02b49a7fb8daa0e465d02a1bee859c350fae33465d4caa9b4023fd19596e8043","prefix":"SRN02"}
{"batch":"pool-058155390d21c38ed7e19f10fb278c4d2218e336c284173b5a0070d3676b144c","more":"8e2156e6a573b24bc590c176370165c2f8a6fc39678f21825422f254ab328c60","pair":"0099852f89b836c7d6d90deb6e1de2be7df975420cb605b6c794141404a7150a","prefix":"SRD02"}
{"batch":"pool-f14d59984f0ddc24e6cc2e6ce591caaf85136d5c905c260b0136a3d2b8e65023","more":"724ee285de30e9c4df4b22a40127cda496c54b2f8fb84663c2227c714864a575","pair":"2abac71cd3e65c1a4025c543cc42430d704df847f6eda5e8e280b6585366dfb1","prefix":"SRM02"}
{"batch":"pool-e9831ba52ebb49bbd38b0f764cb0de6c3732cc16272757f32a3c33c7e5e0325c","more":"2a5838cbb801585383ebbf575ce23c347503c8501517bd9b70dce6e87062f47e","pair":"7de97650410c0c574453e1f759dfd580457e3ca3505a382c121414505f7ee4e0","prefix":"SRG03"}
{"batch":"pool-c4e3b7596084f3b707f97c5d5139f2baa83559c7e9aad5fe0f611e689eb90b9c","more":"c723a1d00169fcf6b9cde853d3d6e92b9f5b45ac4f518169b74965068b4f2254","pair":"5f9fb3978bdc3c3e0f64518272af0ff501210b69cbd40a11a44dd81d4d6cd1ef","prefix":"SRF03"}
{"batch":"pool-83f3e2ebe31df92db5c9cfc46752b29cbf9f2d23aa69006ca6ba5315a128839f","more":"fc8fe0b535e78b6f9916850a062c324f2c8b8c8e27655d63955cf8ee78623adc","pair":"a5d39db792011b33e49113453bbb1cb724c1ce62494f6f1682a83f17e36d811a","prefix":"SRN03"}
{"batch":"pool-b400f1fc16d251568c3a9ca0a4d85dfffe3e90cb2edf2bb7a493c5efdf240e92","more":"9cb5b5cc091ec978e9eed97b09afdc1a66031da728d9c7932eab4cfac09c7127","pair":"5bc804ab720d07aaef3f060c874d57dedbfcdfe6b8a2ab04556d67069bfb0b6d","prefix":"SRD03"}
{"batch":"pool-6bbe2e9d52938d7a4a8f0871b74b6f4186b7026e5628d5e0433d66b7a0de6a90","more":"5f3214238fb3beae5b6f4ac36b6087d866736e28e02384eb38c0730dfb2f6917","pair":"628046aee3921216098393e6b609598d24d4e739e87adb689e0db018662855e1","prefix":"SRM03"}
{"batch":"pool-c5731ccdbe39b3e1b171b27fc0c147f54c1078b3d90cbdc4790db87c11caa958","more":"790e69989a726e409ff0ca4ae442d7d29f163c0faf7d975c243fa2a19e0574e2","pair":"06df9e76cd1de5c4dd745b2bbe8aebf3cf80561e2efaa9b35e600343e601e8d3","prefix":"SRG04"}
{"batch":"pool-4f2d3b88c1b977b67769c07e58c358ae7bbe90bafe4bdd5d2fc4d7ffa57ce227","more":"26b60631e4b58c138eda7c5df46b6fe6dfae5c1dd772ea403d3a29b892c6e8c0","pair":"685c271d9dd0766034f12cb6e27f97334e4048cddfaf96e8e5027299473d8ffc","prefix":"SRF04"}
{"batch":"pool-6641cd1944512eb4615bf83582be723d61c780aaa9d67985377212bcf7b1f204","more":"686b8f2c1280c7a294a84a383819582e3f3042e5434bf82748d11ec089778f8e","pair":"ea683d747e9e173a06a79e6e7636616f3e36e1e6bbcbb887b2aba5ccfa50b898","prefix":"SRN04"}
{"batch":"pool-665d901b79559a4306a6b5fafca50ff1a84bbd574829750fd693ef3cef2d84b7","more":"7129cb822bdbbcc44ef7555112376d1a7c8fe89b5fe7cb9aad96348a7dbd5427","pair":"c3e0c0ce80bfd87f27def3cb05cc6c57de50388e0059b5b28f4f49f144aa5abf","prefix":"SRD04"}
{"batch":"pool-651c193f6c3d9baaf2e17f3e81ce4de6feaaca8c4b59355ab4d8f435d289f406","more":"bbe43196ed2b47ce5ea02050096c50969b51a9b7a56f52816b95465f947fb601","pair":"11f0a3910d4a9f4776164fbe8ed36ba28c991d204c565eee62a194471bce8a58","prefix":"SRM04"}
{"batch":"pool-4f0e16ebf5cc97e13c8505ed452b4efc6c9ebf22171e82cf58faea93a497a0d2","more":"d13556177413b800c54b0fe3db3135b29554cd5fca8f4b14d820b7208aa93ac8","pair":"c4427221465a3c1e530e02538025a6589f4173e867491d21396e24ee5e2dcb8b","prefix":"SRG05"}
{"batch":"pool-e5773a50a2444a2da3a837475cfe596fae07b2688310cef76408c92bf86bf958","more":"6c7d6b7b24b498d71828177ffecba1305e629c22c14f09e0806fe915466b255a","pair":"ee695795fa11bd80cdb1f886b39e83bb258fc4528dc8f5c3caff629e1fcba157","prefix":"SRF05"}
{"batch":"pool-6e0f1beba5f9bc73a0416958cddee4c140504ea87cbb7866f23d94265c25e3b0","more":"ab6fa8cd8f307e8f9151eb5816a7f0a02be3f2058143e4569f67101ef809adac","pair":"c906d718e7a986b208e5930aae52cfc5223f9f78e217ff7baf030797adc099f1","prefix":"SRN05"}
{"batch":"pool-18a859ebddf052c00f1b06aefa10c1e4f7c2cc85c1233ae24733275ab3eeb9ac","more":"fa9f08232b577db0a7f589af6d318bcadcb3e37c977f0c884bbdbbf1393b9b80","pair":"c70359d1afd107d6b6f0363619c8b3ad7f0f5a58f7260c9e3505f3f06066ea6d","prefix":"SRD05"}
{"batch":"pool-c56ba46ca1fee1859776ff15dc1b4aebb132555a0e8b42bf5bb1f14ee902a448","more":"e511d09021e5d679358e579ddd2e75d4f4b30cb1b0f94ffd62eb40577c0bfb57","pair":"6237df24803aa043469d709ae476553a4520f1671e02ccb7234ad293223a8fe1","prefix":"SRM05"}
{"batch":"pool-51ccb0333c651274eb83c993c1153f4cb0ed06460ec22ae742d852fef502b3e2","more":"c8fdf66fc5b2ca1b0dc7bbbb2452bebd4772f59d751e61dbcbc6a8b36fae761d","pair":"1b69d31e907849a53d2e80eb4781a329b8e0df6eecbf0931641bee5dda487fdc","prefix":"SRG06"}
{"batch":"pool-5ab4719edcc1144734f9b3018d033b3cdd580f58c43d521e80e989b46ad7a790","more":"ec3c37b69c2389058e774b6a6b99af0d2b9fc69462cbc5a9e60845b0b4ecd91f","pair":"c27c35aee070e41ae76b4b39361aa3e4748c1537fc253b9b34aa8eae4bfb5208","prefix":"SRF06"}
{"batch":"pool-e8689d9536cdcae135a24f10e248f62819abb7ead6a8905a50e278e435074d56","more":"dffbb82e2737409ec6a74f81cb731bd8143b090bf54889c650158edfd1f11143","pair":"1800df683ec176cb3ad81216d92c0a785c1d8eece44dd96d6cab4eb1d731c2c3","prefix":"SRN06"}
{"batch":"pool-e335f0ac35dbe7d9d9943ce1db47d9bcdff97e7affa84d2fb7cbc40aaee3d974","more":"81eb1a1d8f0e5d92db4a27e93e268f84d1eee1c91c09ceb3366e48ae6735422b","pair":"41312abf02a24b3c34e8beb7b527322017178638713cd7d8e2b79e7674eea00b","prefix":"SRD06"}
{"batch":"pool-5b4ec16ea4f6830f804889c4cc5a641865b58a53b54dcd72621ce0219fce76df","more":"35aee19111400b84d5765ba19e384f09db5213bac72a187af08c3096b6df084a","pair":"d5e59de62c907f75b5ca85be856eda8d7d726af977952168797213d13799740b","prefix":"SRM06"}
{"batch":"pool-52d5ef964d09ffbb1747f17c8f985b01ee8d9ec45e6658b6df93000df08c5ff3","more":"8ad37fc9ba9788f74aa245fbdf20b8210f950b162e7aa1b17d4017b4f5af60c2","pair":"9f7572c9115ed991774c654557f926650ac4ad6f34fa7aff1396a19815913aa1","prefix":"SRG07"}
{"batch":"pool-e368a0405e42aba811da692e919a0b280834876d2740a7771e278d7ec0eca7e3","more":"55a1365b680b29c53b18f746d0cbd33257e3769a4b5023156dcea98e5d7352d7","pair":"864e250b7bc3fa5f0629e4fb5078d3749053d0b42a7bfc4b32e07961a39c8b46","prefix":"SRF07"}
{"batch":"pool-61032eeff0bf9d3778941182b819c4f24b7fb69b07e34c15cf54c37b196d7efd","more":"d93faae231f135f5e8f414057faa72978dee236c99c22c06940654d5c5a896be","pair":"1a8471056bb17baeafe940cc769818facaadafd35d85c3ad6b4d584440bb95f3","prefix":"SRN07"}
{"batch":"pool-8ef8e2742bffe093d90f608603cf9e0e64cf9d8377694c80ba1de3f3772e5416","more":"521a7935a3e2afe383d37b449d3c74f984c624daa95d145291e996dde2ba887b","pair":"a73fde723d0b52fac4281851c9b2dcc33b993511cf1a0ac5b878224f418909cd","prefix":"SRD07"}
{"batch":"pool-eb896461327bd22b74dd582dbde4fe1353f3ed5fd5d530913613c2ec5498b285","more":"75cdc08e11f324e8aa0d295cc57d3cd6860c131920cdceae6e88d1a9e46e5089","pair":"cda5c3dc4b51c19b2d8dc2c04583de73ba209c365878a3704bb7cc87e8bff983","prefix":"SRM07"}
{"batch":"pool-a339a01cff25e1e80c88f514daf77a41735e2469619907cb8f0075b2d7b51380","more":"884ff77880ddc3ce37355f4bc64c62825b8d3158d52ff63c6152a46f0b5b8f55","pair":"1fdaa9a7360d20173711d7ed461b4bbc0de246eb68006cc7ddcf5080384d27c7","prefix":"SRG08"}
{"batch":"pool-9280af475f2620cd9fafbd2087a5b8d022713fdcd1dbfbbd999d3a93c4d0564a","more":"d63a1dbfb5485e4029a2f845819d11cb2e9e2982280ef65a6dc252827559b71c","pair":"a547d05c781bd418f44c45d58489832ab33cb61468aa4a8eb11e721576b299f1","prefix":"SRF08"}
{"batch":"pool-0311f52620a9cca68a80cb6b610b15c21b50760ef2e0278cbd27b8249aea3555","more":"e4a5b91d773144e8b26c9b871eee96134bfc18b16242c4be5961aeae96d41d01","pair":"0357b562966b04a7ec2e41b8fae9ea51b41b441512484455709bf048739d77ba","prefix":"SRN08"}
{"batch":"pool-272bcff4767d87d4595bf08716badc6334ee526038fcc8c1aa7eeaac0b408176","more":"61950ab1260b31e09c7f5145388968f294a268a2fc6e54b2695b2ed2a8bc810f","pair":"fdb17d1572ec1acdd1e7035233aa65ddbede4d466e0366ecc1a825a1cba8fc1e","prefix":"SRD08"}
{"batch":"pool-b945d7f7322c9799304cceaa2f65b1e6ffd2110e9ea7ef21565360790d402497","more":"ca1750c05494e9bac3718b7bc25d7906ea4caa379bf2099e737ad582ed97ec04","pair":"3cef49f86d856e4be2c79bc44f8bc65d7eb696251c2ad07a6158960fabbdabd9","prefix":"SRM08"}
{"batch":"pool-d206cc876a84501203b770951f3a5b4396c6c6b848762f185690708a982704d8","more":"ff8dc4ea607cf40e3340974b519eb964feffa4000cf3c50e98d28dafc5f48fc2","pair":"62ea496fdd6afaa943a628d7ba7d89a5850b8f4097a52ac51a27cf827483151e","prefix":"SRG09"}
{"batch":"pool-e843680bf30caa24029d6c5294b9f0d043a0d577018e9ef1a280337707a80ea8","more":"fd250dff03f5a633cbc0990c6076c5ba34dfe238bb04cddf316ddd775ffb7aa6","pair":"cfa52836964c7f181ce00dcccafce60c724f76d863184e328d766b742844d130","prefix":"SRF09"}
{"batch":"pool-802bfaadf484eca39974efe1a23e982a131e85d6ee087df1b5a6073e159fbcc7","more":"319aac56df8cb44e708969715810eb3c92f7ffa9e723eb939325df72777b6e81","pair":"44fdd16af19e72aae0f9fa9ea146b7c4c0a7cdab10176c4b071fc6c92112ebd7","prefix":"SRN09"}
{"batch":"pool-ce40adf1100a02c8bca37d635392456d54c6a14338ce60b582eb4e114765d91b","more":"616658a800672aaaec16c4aec088f31e52de711b44c3b23603f525fa4d88b25c","pair":"bdc77b85fe15ca68a7456263a95750e03eb92d23a544fa557afe3e4107102b0a","prefix":"SRD09"}
{"batch":"pool-8795dbec66d31a4c4b2b8a0502e85784b7f3dce921d03940f4bfd322cc99b53b","more":"9e8637d151be237f484cc91868161ce017f4780a29bebd738bf9d32c0a20f51e","pair":"46c071e06e0a8e4bdf624cc4c4342da84010c986ddb1fc1ad680bb5e712f05ed","prefix":"SRM09"}
{"batch":"pool-ab9b114c2ba388325c8a63abdb7504c19cd4c92c62bb7e7deab67da287ee0dfb","more":"981c7af3d08a075eaf26a88ff012020e1d11eec0b2bd40b1bca15181379e0d00","pair":"82ef2e128e7bd7ef61c11b982a44a1d8e60e015530e8e841835423b85359ed9a","prefix":"SRG10"}
{"batch":"pool-cd4a4d31e2e1f26651269e4b338457beeac97061c9835339dfd519b1dd35aac1","more":"3f897c8d4ee52b32ca68190ffdf303b93f45a73f8fa2a08fff9f843e43d441c0","pair":"a9265742ec47b70d9009b90379261a3ffbf6ca7cc35542ce0b129b4e6b3ba1ac","prefix":"SRF10"}
{"batch":"pool-e7c99707d47a1d373ebd50d3e66c3580fd22e1039bb8186ec61969ea7de11559","more":"ea3ad0695e05c4e90b91587ae158f76237ef258e9b3429774a26337a1a561b39","pair":"5db57f314de46424bf69738e8b4df0707a23e0dd1d207f6d944b07d49a886f53","prefix":"SRN10"}
{"batch":"pool-d6c02d3268934dad53745bf48718332be80620c9469dc5069e35596d70587ff6","more":"1e56a14e6e5d8e06786dc1ba854bac2c7aa519189bf828e9bfb21cfbc3b97f8f","pair":"e3d7d8be5c6071bcae67507ae9e601b577e8293fb53254bf9f5735695cb0e62f","prefix":"SRD10"}
{"batch":"pool-11afaec4827e76b63acf8bd78e7e98e65582cfdfd366de0f942eb06e7903170d","more":"273f1e36a2cb41207bb9b0b2aeaf9b555a8d2f0c150e295fe8a3ab26dc97a2f5","pair":"02e7e9527c0bd155e4b452b862477385845ed70d90f0f7a8fa1b671693894c65","prefix":"SRM10"}
{"batch":"pool-ee5a2e76bc313cf40b3e7cd0c0e878f474df055217e1fa5251903bb619c8b1d1","more":"536b8ec105e474daf747b49eb035f349ff0f3210229847e75411a694c31d6ec9","pair":"d2c0a5b36590299d142cb4a2609c2f4a9f994e8d0a2cf7c405028c11f2883655","prefix":"SRG11"}
{"batch":"pool-48f3b76005b405d2c78ff8bfdfb999f70e9473c2a99e60adf7dad8bb8ef85695","more":"acfabe26d43b4765d9aa12a065402e683ec11a35e0d89c271a51f90bf096ef7b","pair":"2dd7d0bf8b56519bfbc8d7474ec18e33944bef4bdf876905f6eec6379daa3557","prefix":"SRF11"}
{"batch":"pool-8f1b17ac836679b5b3058ebeaf21f024387f846e8107accb1f66b028b910613e","more":"22f0d5a804303b171d73baecb3e52f9691044cfa2b6774b4589a376d853f936d","pair":"484bd9e5e4fe6d01f89ae53b7df3f39b27886757e46493a74c54e444ddd42f25","prefix":"SRN11"}
{"batch":"pool-df6b7a6f33d7594c8ec220ae837b149db67ad40967cb70d841f548bbe422d1cf","more":"048980390c06a3a86252e677e4f4d2a39ac77c705779ecf37589485d31c31058","pair":"892a533e19436aa33639132a5aa5f18b4eceff61cf8d7b13bedeccb29d6e8846","prefix":"SRD11"}
{"batch":"pool-63475e8dfce577795487ef06fc0bc245a9f11ca138e36f400384ff212cc719be","more":"809ff417a628ba16e79e195be42887e375405a2dc9dcc8b2414eb04cea4e6c11","pair":"f91a4fc7b6c44975c816fd285dd85d83f712790322ac708f45eda6fe434ec9f1","prefix":"SRM11"}
{"batch":"pool-17b483bf3c98b0b663d834ba11fdf7850ab1fc65e598c1a5a76be1cd36511893","more":"d1392c6d2458e4ef7ec8f92bbdf016b831a64fa236e3dfc9a059f583a7a8aeef","pair":"465d7bed75c9a7fcc828ecbfbbecb2eb41221fcb41b48b36299dbc408928d245","prefix":"SRG12"}
{"batch":"pool-a08be086288dc0d255b12bbdfca10070d30bc233bc87ceaee3fe638001e6bee9","more":"956b0ac555f058fea81aa486ad2d75bd3372b10ef3d1a74dd8122fdb59213015","pair":"6769caaa0ba0482b047ee7a8f37dd627d89ccf94a885a7c53db73a2f091ab638","prefix":"SRF12"}
{"batch":"pool-5b7d3674a040803df411005bbce7716cb043256084fe7cf3b1199f18f590f557","more":"4b666fcdd643bea8ee93bba319aa96a0a15dd80b16d14d8c9f5400cc1db2a757","pair":"8d2e258a1b51d4ab3a81a7ff36ea83fa9bfbd791dc4c71b9f682de1e082988ca","prefix":"SRN12"}
{"batch":"pool-f7feb7a8a0e1cceca73d4eb36063910adfab7c0bd4c0e4266530b8eab3a95f09","more":"5b25e56ccd2eb7a4bace716666c0f8925d6cee15a5f6e9d166f985f8b22a4347","pair":"175956b23d178ff644bd7034273ec93702ae83155c32838836bed691c40be235","prefix":"SRD12"}
{"batch":"pool-1f903430057fb588c420e90da57cda77159ff22438edbe548e8b6b8c6fa85f56","more":"ab1e35adb9b27fd51da806d85e17d61bcac92d2c2775a96d0f1643bf09a2df61","pair":"36885cec11220c582fec9929ed192509d0227605498b6fe34f92be6e65cea9af","prefix":"SRM12"}$pins$;
  expected_inventory_sha256 constant text := '38957e8916a8311404803ef8f61dbdd48f6c531838745121a5f8860af30a9152';
  source_commit constant text := 'baa1dbc855e09094a0cfa7d84f896c3c72183b00';
  terms constant text := 'sha256:1655fcba4ba721aa1559c073e1430853450b1771ebf2dea7c74c5a74c4768df1';
  model_ids constant text[] := ARRAY['meta/muse-glimmer-1.5','mistralai/mistral-5-flash',
    'mistralai/mistral-5-nano','deepseek/deepseek-v4.1-flash-1214','thinkingmachines/inkling-2-mini'];
  route_ids constant text[] := ARRAY['deepinfra/fp4','mistral/zdr','mistral/zdr','parasail/fp8','primeintellect/flex'];
  per_slot constant bigint[] := ARRAY[23000,6000,3000,23000,3000];
  model_pos integer; model_id text; route_id text; slot_cap bigint;
  routes jsonb; caps jsonb; zero_prices jsonb;
  mini_ids text[] := '{}';
  -- Preserve the Sales, QD and AW/AR blocks through migration 1093 in their CASE order.
  predecessor_batches constant text[] := ARRAY[
    'pool-9adf2d751b7628638b04242a06a09cc40a12ff1fe818bac5d1883611c4d8e729',
    'pool-5062137e34aa70e1e1b40ec9387c38991498e4edb91adde635472373c2734a59',
    'pool-ed1e8b07bd62f2de2f3079f740cdea76ab893624c53739fd46bc0076f60082c7',
    'pool-f7f7b893cf545a9c82d78f23aa4711377e78ee3e1b72885bdde5439c31a4b2b1',
    'pool-b3e7f9de0feeda57f7e6fdfd5a6e8144baef746e3e3f0105e845066d52c02d8e',
    'pool-0649b0c262a340c68339ae3bfb59995c2682ddc36eca05d43dd522df7ad582e2',
    'pool-2233e260bcbc98b2ca6cdf1fa61da76133cfb72f2478c675596f51ba359c83a8',
    'pool-741efa1e53d7caa9c99db757251e8c14e95f36bf8208684376f31e2fd5bcceda',
    'pool-3861a8e2a2553720a114d3038f2cd73a0af304c692bddec0f338fbe26ea5a14d',
    'pool-fab068324a98e3e70d8e3e5584a7ac6089985f81e67de6a4f99929d1a0d1016f',
    'pool-cccc42427eeabac8dd64b00f98dc39bafec34081833be60294230b70454821d8',
    'pool-eb0a3f5d7e891f9efb0179e88372c3183dc5cebc1c7abfba7aaa9f8c27e6118c',
    'pool-92fb702767eb8cfb40bcdf3737b02a30a2a262ee41003262ce5a847b8c580d2a',
    'pool-506ab1c641889826bcde0ad312295e4aff9df8b3405f94e291664de088cc84e0',
    'pool-4532ea10bbedf03e4c89caa6d0f26642cf9fb0c1c0bf08044599057ba9c92bb3',
    'pool-ef93762a795c90ace8eb159e28261a1c9b6d86c0de8db12432516ccf5cffbefa',
    'pool-fca9bd69355bef32129ea55c38a2f583986b72a4b0015499afed2603b6913ff2',
    'pool-8d95428553e62470a2371546ce927f9857c73ef7f6de01ffb0305858a8c482df',
    'pool-016b75a7e5f676778dc7192e5566fc06556eb302fb7dd8e29978488eacce3805',
    'pool-1093d7b42572456f80f0b2bc1850805a0d91524734803986906ad18799a2da1a',
    'pool-5f0b075458e21755dde880ff0ea18509cbe22aae1d07e6179006311849b79d13',
    'pool-212454ba6e86289c8c4b777d3d93960cf83c9d1dc794f87f0012c70b14b67254',
    'pool-69cbf0aa76a0cd25bb97c75f92b1510e2e1a16ee9fd38e52dd0912514347cc73',
    'pool-3dc53dfa1f4d244a7878e2896926b147733c6e5885c9b53a05637585b22f9f90',
    'pool-dcb31fc44365104c4466b183f568064f08b01a3ac5512d18424f921e47929faf',
    'pool-7c59e779abb895eb8dd5321d669242ef2541574939e5caef3add706af34bf23a',
    'pool-c40a4031488add38c8c2a697c3fb58a38a5b500e250879d47e71a81ae2666fcd',
    'pool-bf9fdc45a741e95a2e7ea92f16be07e4e34cfce6741618f24fb0eb94b655e4e7',
    'pool-1c6403832113bc61827c608237331763af46012934ba87ed8bf026145b3023ae',
    'pool-de884e1fcb3619063c12e5c02f5fbf6c4b40f25e0b01c2e5e6087201e75b8d48',
    'pool-1d2feb22f0be377a861d8f02565870836e5e35e6b793bf6859b0d803dfa604ff',
    'pool-9c205c711f0bf17c9e99b86a18d66ad99345c9328510c90e4c67c9fb54813a78',
    'pool-94b6f066aa7443b11f6051aeb04cf06291b923e0697a42ffed0e308486fff780',
    'pool-09f8a54cfb21ad9c00c963266808e6684a35a704338900bc7d5947bc5ca2d90b',
    'pool-bc519164988a533d636891e471310af0d9d5344a64680e9ed73e96515ecfabd8',
    'pool-8ccec903b2d5fdf3cd995cb1572bacf7c60b13c021548607d3cf697fadbc8292',
    'pool-f548bfe5ebcd5663bf6aedbe96f7d7f1cbcd3ec989e1123724b8b60d4895d89b',
    'pool-84666cadc99b5340b4ed524042e318912d81123754db8708c303289a1f1bf9ed',
    'pool-9fd9a48714a7a5523e48a223971cdaa7c0a3c1d0ba5e781430ba8984c35922b9',
    'pool-89681e5a327e30a17c52033988d0fcb87da2bf32ebbdded3f198a1c27f6a2908',
    'pool-4ec836e30d63fcf5cd93c57f4159689caaf2b0b9710287c85915ba8667a5eb68',
    'pool-7afd3ad6e2c80f197cb65c564066a566fcc800fe58c10742d4faf838dd097d57',
    'pool-e27ab9acd195f768a1477de36baa418d63adefc4259c203329c2299ac5515713',
    'pool-fe9525dbb3f5c20558a7c2f0e189f91b2a615860ac5282f2bb931c3e1429462e',
    'pool-1a12a9db12c1146d2291edbad23e8d5d5b4d1f71e6ea13bdc521df03558a02b9',
    'pool-f3042704e80d8eac78239637768e4528b27e7b519247e89857e7b1480892553d',
    'pool-46c4b928a9ff35e86b0cd5a91cb2ce3c908b6326ab1377bbdbd0db68de57705e',
    'pool-4d81956c2078da7248ae05cf78a362b88e1bb4fc27d5cd41e7e92cf3c70bc819',
    'pool-b4a49c56ba04d2a558702d0a52cf4299572365afb64fcc111ac770b0b79a61d6',
    'pool-5379a0dff4ec143c1433c31d2f877e9af128acbe07f2ebfd9711acd2383c2dfc',
    'pool-5f6a6748f12e20cb83763989c557b600c921a5ffafc5b848d57996da751f7a9d',
    'pool-c836198a39338b3a4ee8b7c17e67b116f34fbcd7fae01dc2d1c2197d9c899ecb',
    'pool-f2bad906ceb2e3682158b2fd0941d51e62bc2e972d98ece6109258605c55a5b8',
    'pool-956d6cb9bf875d2191011e4cafe2219ab307f03a8708d1b518e74e57cc9d2b7c',
    'pool-2d488757cf663ad62382e0b9f202350ed9a99bd3293c5ee61008269095848ef8',
    'pool-346640ba8e1eb2599f6029eb7cb6e85560ba836de89291c39348f0d56ce7f85c',
    'pool-fa75c7d709cd87565aec727e3d3efe0795442cc33bd3ca992069ffcb36661ba0',
    'pool-a4f1135b524b0bc3375a46393c2ab72c14605375fbeb1c27a618f7320e538b65',
    'pool-adf6621c732181d9e624262099f03118e5613064ee50426b13c269c8197146cf',
    'pool-2e517ec5fd63f80872c97faad1d1793dec44c587bceb42f19c1b979ac450651c',
    'pool-d1fe3e49725e9fd048603da6d12571d8d375754aa8add7957076d253e8aa7cc0',
    'pool-00a289d06cfaf70e35453d42997fb1fb63c9f12555eab69ce47b577886934f28',
    'pool-707d46ecb2c7b4e7c1215db82404c695cff20650cb1524bb9686df6f8fd3fa89',
    'pool-be7d65dd06a7beab1b09c78938a159300adcbb972eba60e58ea762b79f966e05',
    'pool-2ebb9113dbfa6c3187c0d1172e54791a4f3d91f74f7f33e4e663f6ee5fba2da8',
    'pool-64db724c66c4a741dd672f570770bef98755e99fc235d5ea101f514cb1361282',
    'pool-6d1e9cdf23171db1684932985f4de4bd710c3fcdca2e930364e7cb2bd063f9de',
    'pool-7e48709141f670958eb448d7a4e9940110ad057d9b56c4b08f3accb2b2e2bb74',
    'pool-b44554bd31ff35511f16de1609e635f69ef48f5777fed7dce9e95b4420ca25a9',
    'pool-836611524be4c5f1b4c1ee78c8f08d2ea70a196f36c2dd74448193a981bbdac9',
    'pool-0fbce424393df488002aae95f17203eda0e6fda86911f854ee8effb902e07441',
    'pool-e22d935984f046592d131561e6a6c312db95d7cd1ab4fe7efeedb3d0045d759b',
    'pool-afa14cfd951b25770c80c77e6f0ac0829c563d9dcc1a7b537cd39a6802bdd41d',
    'pool-057530cd70e33ccf6adecee1fa38dc6477a87333e07aa328c2b5dfcc5afbd0ca',
    'pool-4ac82e338c721faee7c7282bca3c84f7e410040fd52f57c20d090d330dcd1ff1',
    'pool-a9feb23ab57bfb181f78228f0e702572f4bbfa8da793aa7768eeb5eeb4014a19',
    'pool-f1a06ce6d296088fb86f162908f3f8ca91869c91724c1220c90620f0c33e7514',
    'pool-fe15469b4558cf148c9b39e1cade94db87088ef2ea71eb0a2c13150eaac183cd',
    'pool-09ffe6273ee690f6b8310dacc6f83b7982b7fa218b9026f51bf4d28384ff1f14',
    'pool-ed7ef4a28499a2dab10a1c55f2611f8a1f3848efe0a2d9d037dff548ec50a2df',
    'pool-47f9faf9a78bee7ffce2f8ead291e676b27021baa87dd8b97731c71e2f0607b7'];
  predecessor_counts constant integer[] := ARRAY[12,12,12,262,262,12,12,12,12,12,12,12,12,12,12,12,12,12,12,262,262,10,10,10,10,10,10,10,10,10,10,10,10,10,10,10,10,10,10,10,10,10,10,10,10,10,10,10,10,10,10,10,10,10,10,10,10,10,10,10,10,10,10,10,10,10,10,10,10,10,10,10,10,10,10,10,10,10,10,10,10];
  last_pin constant text := quote_literal(predecessor_batches[81]);
  -- The Mini exclusion lists the 12 additions first, then 48 QD, then 15 Sales blocks.
  mini_gate constant text := format('(p_model=%L AND p_route=%L AND j.batch_id NOT IN (',model_ids[5],route_ids[5]);
  prior_mini text;
  prior_sales_mini constant text := $mini$'pool-8c892773aa4cc966bffb29eb177ca6d0bde3efc1b6c57fb03304113f2c0bf30d','pool-a137debded0a8c964095742566f99a1fc1252a2a07a50f44281592f3cea43c92','pool-166df93f6af34d19273d0f9a60979a3a430783adbeca6c1921fd36743654576d','pool-bba657f75cc10c18d711138001358547d1e775055a32a9fc89ab51df97ec62fc','pool-06af2a1072ca2c9b9b7325a24f5aefef058feb953cb7e1d2b5d7cb8031423fd8','pool-c9deac3748c8e32e28094158bf313b9ccea0074f1e9e4061cf4d27b6af5ff0e4','pool-38f70eb8baa3619d0ae852b89bab67ae8cd7c0a03a80732b4dcb14222e9da2eb','pool-f940095640f27c9a074545e7b05236da96d0a0decd338256cef79b3e2c78dd64','pool-0f48512b893964007b9302deae1aa2a707be6cca7798988541826189533789e6','pool-36e940011cb14e64dee84ed3b890f5a57ac474853dd3ad8090668ea92065c100','pool-9b50aa04d71486aec0a1b5e1b98baa409054d1a7ffb186becb66b947c2d5b25b','pool-3d2854b805874fa229db1561ef1359c61d771d9a2e1e69125cbdb318672c8207','pool-d6fcb5d42578b9c19285a4453ddbff008859e519111acd47ff77119372c92f2d','pool-9388414135e26f597842e8c55b35033eaaeb47cb38b4dfa31cec0174e86d5e2d','pool-13dbd0018c18c18eb4e8c0077aba2e82012ae3d4f678817083f88e0cd261a165'$mini$;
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
  SELECT string_agg(quote_literal(v),',' ORDER BY i)||','||prior_sales_mini INTO prior_mini
    FROM unnest(predecessor_batches[70:81]||predecessor_batches[22:69]) WITH ORDINALITY AS prior(v,i);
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
    RAISE EXCEPTION 'Commercial state repair 1097 binding payload differs from the reviewed inventory';
  END IF;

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
  THEN RAISE EXCEPTION 'Commercial state repair requires migrations 1094-1096'; END IF;

  IF NOT EXISTS (SELECT FROM public.collection_selected_slots)
  THEN RAISE EXCEPTION 'Commercial state repair 1097 requires restricted selection'; END IF;

  FOR r IN
    SELECT v.*,line.i
    FROM regexp_split_to_table(inventory,E'\n') WITH ORDINALITY AS line(doc,i)
    CROSS JOIN LATERAL jsonb_to_record(line.doc::jsonb) AS v(
      batch text,prefix text,pair text,more text)
    ORDER BY line.i
  LOOP
    model_pos := 1 + (r.i-1)%5;
    IF r.i>65 OR r.prefix IS DISTINCT FROM
       'SR'||substr('GFNDM',model_pos,1)||lpad(((r.i-1)/5)::text,2,'0')
       OR r.batch IS NULL OR r.batch !~ '^pool-[0-9a-f]{64}$'
       OR r.pair IS NULL OR r.pair !~ '^[0-9a-f]{64}$'
       OR r.more IS NULL OR r.more !~ '^[0-9a-f]{64}$'
    THEN RAISE EXCEPTION 'Commercial state repair 1097 invalid block %',r.i; END IF;

    model_id := model_ids[model_pos];
    route_id := route_ids[model_pos];
    slot_cap := per_slot[model_pos];
    IF model_pos=5 THEN mini_ids := array_append(mini_ids,r.batch); END IF;
    routes := jsonb_build_object(model_id,route_id);
    zero_prices := jsonb_build_object(model_id,0);
    caps := jsonb_build_object(model_id,slot_cap);
    names := array_append(names,r.batch);
    SELECT jsonb_agg(r.prefix||'-s'||i::text ORDER BY i),jsonb_agg(model_id ORDER BY i)
      INTO scenarios,models_list FROM generate_series(1,20) AS slots(i);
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
    ) THEN RAISE EXCEPTION 'Commercial state repair 1097 native roster differs for %',r.prefix; END IF;

    INSERT INTO pg_temp.eval_1097_windows
      SELECT w.id,r.batch,format('Commercial state repair (commercial-state-repair-2026-12-23) %s %s window %s',r.prefix,substr(r.batch,6,12),w.part),
             w.n,slot_cap*w.n,r.i<=5
      FROM (VALUES (r.pair,1,2),(r.more,2,18)) AS w(id,part,n);
    sizes := sizes || format(' WHEN b.batch_id=%L THEN total<>20',r.batch);
    depths := depths || format(' WHEN b.batch_id=%L THEN 1',r.batch);
    predicates := predicates || format($check$
      OR (batch_id=%L AND slot BETWEEN 0 AND 19 AND model=%L AND mode='live' AND attempt=1
          AND scenario_id=%L||(slot+1)::text AND budget_microusd=%s
          AND deepline_key_id IS NULL AND reward_rate_bps IS NOT DISTINCT FROM 13000)$check$,
          r.batch,model_id,r.prefix||'-s',slot_cap);
  END LOOP;

  IF cardinality(names)<>65 OR cardinality(mini_ids)<>13 OR (SELECT count(DISTINCT v) FROM unnest(names) v)<>65
     OR (SELECT count(*) FROM pg_temp.eval_1097_windows)<>130
     OR (SELECT sum(slot_count) FROM pg_temp.eval_1097_windows)<>1300
     OR (SELECT sum(max_spend_microusd) FROM pg_temp.eval_1097_windows)<>15080000
     OR (SELECT sum(slot_count*((max_spend_microusd/slot_count*13000+9999)/10000))
           FROM pg_temp.eval_1097_windows)<>19604000
     OR EXISTS (SELECT FROM public.collection_selected_slots WHERE batch_id=ANY(names))
     OR EXISTS (SELECT FROM public.collection_jobs WHERE batch_id=ANY(names))
     OR EXISTS (SELECT FROM public.collection_standing_route_slots
                 WHERE source_batch=ANY(names) OR successor_batch=ANY(names))
     OR EXISTS (SELECT FROM arena_ops.priority_audit JOIN pg_temp.eval_1097_windows USING(scope_sha256))
  THEN RAISE EXCEPTION 'Commercial state repair 1097 inventory or prior activity differs'; END IF;

  INSERT INTO arena_ops.approved_scopes(scope_sha256,purpose,slot_count,max_spend_microusd,enabled)
    SELECT scope_sha256,purpose,slot_count,max_spend_microusd,false FROM pg_temp.eval_1097_windows
    ON CONFLICT (scope_sha256) DO NOTHING;
  IF EXISTS (
    SELECT FROM pg_temp.eval_1097_windows w LEFT JOIN arena_ops.approved_scopes a USING(scope_sha256)
     WHERE (a.purpose,a.slot_count,a.max_spend_microusd)
           IS DISTINCT FROM (w.purpose,w.slot_count,w.max_spend_microusd)
        OR (a.enabled AND NOT w.opening)
  ) OR (SELECT count(*) FROM arena_ops.approved_scopes WHERE purpose LIKE 'Commercial state repair (commercial-state-repair-2026-12-23) %')<>130
    OR (SELECT count(*) FROM arena_ops.approved_scopes a JOIN pg_temp.eval_1097_windows w USING(scope_sha256)
         WHERE a.enabled) NOT IN (0,10)
  THEN RAISE EXCEPTION 'Commercial state repair 1097 scope conflict'; END IF;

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
          THEN RAISE EXCEPTION 'unexpected Commercial state repair 1097 evaluation-size predecessor'; END IF;
          patched := replace(body,size_anchor,new_size);
        END IF;
        IF EXISTS (SELECT FROM unnest(names) v WHERE cardinality(string_to_array(patched,v))<>2)
        THEN RAISE EXCEPTION 'partial Commercial state repair 1097 evaluation-size guard'; END IF;
      ELSE
        new_size := 'OR (CASE'||predecessor_sizes||sizes||first_sales||'total<>40';
        new_depth := 'IF turn_number >= (CASE'||predecessor_depths||depths||first_sales||'1 ';
        IF strpos(body,new_size)>0 AND strpos(body,new_depth)>0 THEN patched:=body;
        ELSE
          IF EXISTS (SELECT FROM unnest(names) v WHERE strpos(body,v)>0)
             OR cardinality(string_to_array(body,size_anchor))<>2
             OR cardinality(string_to_array(body,depth_anchor))<>2
          THEN RAISE EXCEPTION 'unexpected Commercial state repair 1097 evaluation-request predecessor'; END IF;
          patched := replace(body,size_anchor,new_size);
          patched := replace(patched,depth_anchor,new_depth);
        END IF;
        IF EXISTS (SELECT FROM unnest(names) v WHERE cardinality(string_to_array(patched,v))<>3)
        THEN RAISE EXCEPTION 'partial Commercial state repair 1097 evaluation-request guard'; END IF;
      END IF;
    ELSE
      IF strpos(body,last_pin||','||suffix)>0 THEN patched:=body;
      ELSE
        IF cardinality(string_to_array(body,last_pin))<>expected+1
           OR EXISTS (SELECT FROM unnest(names) v WHERE strpos(body,v)>0)
        THEN RAISE EXCEPTION 'unexpected Commercial state repair 1097 admission predecessor %',fn; END IF;
        patched:=replace(body,last_pin,last_pin||','||suffix);
      END IF;
      IF EXISTS (SELECT FROM unnest(names) v
                  WHERE cardinality(string_to_array(patched,v))<>expected+1)
      THEN RAISE EXCEPTION 'partial Commercial state repair 1097 admission roster in %',fn; END IF;
    END IF;
    IF patched<>body THEN EXECUTE patched; END IF;
    IF (SELECT to_jsonb(p)-'prosrc' FROM pg_proc p WHERE p.oid=fn) IS DISTINCT FROM attrs
    THEN RAISE EXCEPTION 'Commercial state repair 1097 evaluation function privileges changed in %',fn; END IF;
  END LOOP;

  SELECT pg_get_functiondef(p.oid) INTO STRICT body FROM pg_proc p
   WHERE p.oid='public.collection_consume_evaluation_request_v2(uuid,text,text,text,text,text,text,text,bigint,uuid,text,text,text)'::regprocedure;
  IF EXISTS (SELECT FROM unnest(names) v WHERE strpos(body,v)>0)
  THEN RAISE EXCEPTION 'Commercial state repair 1097 roster leaked into the v2 job-row path'; END IF;

  -- Extend the existing Mini Flex dispatch exclusion only for the 13 new Mini batches.
  SELECT string_agg(quote_literal(v),',' ORDER BY i) INTO suffix
    FROM unnest(mini_ids) WITH ORDINALITY AS t(v,i);
  fn:='public.collection_dispatch_vault_reservation_v1(uuid,text,text,text,text,text,text,text,bigint,uuid)'::regprocedure;
  SELECT pg_get_functiondef(p.oid),to_jsonb(p)-'prosrc' INTO STRICT body,attrs
    FROM pg_proc p WHERE p.oid=fn AND p.proowner='lab_arena_owner'::regrole;
  IF cardinality(string_to_array(body,mini_gate))<>2
  THEN RAISE EXCEPTION 'Commercial state repair 1097 unexpected Mini Flex gate'; END IF;
  IF strpos(body,mini_gate||suffix||','||prior_mini||',')>0 THEN patched:=body;
  ELSE
    IF strpos(body,mini_gate||prior_mini||',')=0
       OR EXISTS (SELECT FROM unnest(names) v WHERE strpos(body,v)>0)
    THEN RAISE EXCEPTION 'Commercial state repair 1097 unexpected Mini Flex predecessor'; END IF;
    patched:=replace(body,mini_gate,mini_gate||suffix||',');
  END IF;
  IF EXISTS (SELECT FROM unnest(names) v WHERE cardinality(string_to_array(patched,v))<>
             CASE WHEN v=ANY(mini_ids) THEN 2 ELSE 1 END)
  THEN RAISE EXCEPTION 'Commercial state repair 1097 partial Mini Flex dispatch'; END IF;
  IF patched<>body THEN EXECUTE patched; END IF;
  IF (SELECT to_jsonb(p)-'prosrc' FROM pg_proc p WHERE p.oid=fn) IS DISTINCT FROM attrs
  THEN RAISE EXCEPTION 'Commercial state repair 1097 Mini dispatch privileges changed'; END IF;

  SELECT pg_get_expr(conbin,conrelid) INTO STRICT body FROM pg_constraint
   WHERE conrelid='public.collection_jobs'::regclass
     AND conname='collection_synthetic_key_scope' AND contype='c';
  SELECT count(*) INTO registered FROM unnest(names) v WHERE strpos(body,v)>0;
  IF registered NOT IN (0,cardinality(names))
  THEN RAISE EXCEPTION 'partial Commercial state repair 1097 synthetic-key registration'; END IF;
  IF registered=0 THEN
    ALTER TABLE public.collection_jobs DROP CONSTRAINT collection_synthetic_key_scope;
    EXECUTE format('ALTER TABLE public.collection_jobs ADD CONSTRAINT collection_synthetic_key_scope CHECK ((%s)%s) NOT VALID',
                   body,predicates);
  END IF;
  SELECT pg_get_expr(conbin,conrelid) INTO STRICT body FROM pg_constraint
   WHERE conrelid='public.collection_jobs'::regclass
     AND conname='collection_synthetic_key_scope' AND contype='c';
  IF EXISTS (SELECT FROM unnest(names) v WHERE cardinality(string_to_array(body,v))<>2)
  THEN RAISE EXCEPTION 'Commercial state repair 1097 synthetic-key registration is partial or duplicated'; END IF;
END $register$;

DO $restore_acl$
DECLARE state record;
BEGIN
 SELECT * INTO STRICT state FROM eval_1097_acl;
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
  SELECT array_agg(DISTINCT batch_id) INTO batches FROM pg_temp.eval_1097_windows;
  PERFORM 1 FROM arena_ops.approved_scopes a JOIN pg_temp.eval_1097_windows w USING(scope_sha256)
    ORDER BY a.scope_sha256 FOR UPDATE OF a;
  IF NOT EXISTS (SELECT FROM pg_constraint WHERE conrelid='public.collection_jobs'::regclass
                  AND conname='collection_synthetic_key_scope' AND contype='c' AND convalidated)
     OR NOT EXISTS (SELECT FROM public.collection_selected_slots)
     OR EXISTS (SELECT FROM public.collection_selected_slots WHERE batch_id=ANY(batches))
     OR EXISTS (SELECT FROM public.collection_jobs WHERE batch_id=ANY(batches))
     OR EXISTS (SELECT FROM public.collection_standing_route_slots
                 WHERE source_batch=ANY(batches) OR successor_batch=ANY(batches))
     OR EXISTS (SELECT FROM arena_ops.priority_audit JOIN pg_temp.eval_1097_windows USING(scope_sha256))
     OR (SELECT count(*) FROM public.collection_evaluation_rosters JOIN public.collection_batches USING(batch_id)
          WHERE batch_id=ANY(batches))<>65
     OR (SELECT count(*) FROM arena_ops.approved_scopes WHERE purpose LIKE 'Commercial state repair (commercial-state-repair-2026-12-23) %')<>130
     OR (SELECT count(*) FROM arena_ops.approved_scopes a JOIN pg_temp.eval_1097_windows w USING(scope_sha256)
          WHERE a.enabled) NOT IN (0,10)
     OR EXISTS (
       SELECT FROM pg_temp.eval_1097_windows w LEFT JOIN arena_ops.approved_scopes a USING(scope_sha256)
        WHERE (a.purpose,a.slot_count,a.max_spend_microusd)
              IS DISTINCT FROM (w.purpose,w.slot_count,w.max_spend_microusd)
           OR (a.enabled AND NOT w.opening)
     )
  THEN RAISE EXCEPTION 'Commercial state repair 1097 opening drift or prior activity'; END IF;

  UPDATE arena_ops.approved_scopes a SET enabled=true FROM pg_temp.eval_1097_windows w
   WHERE a.scope_sha256=w.scope_sha256 AND w.opening AND NOT a.enabled;
  IF (SELECT count(*) FROM arena_ops.approved_scopes a JOIN pg_temp.eval_1097_windows w USING(scope_sha256)
       WHERE a.enabled AND w.opening)<>10
     OR (SELECT count(*) FROM arena_ops.approved_scopes a JOIN pg_temp.eval_1097_windows w USING(scope_sha256)
          WHERE NOT a.enabled AND NOT w.opening)<>120
     OR (SELECT sum(slot_count) FROM pg_temp.eval_1097_windows WHERE opening)<>100
     OR (SELECT sum(max_spend_microusd) FROM pg_temp.eval_1097_windows WHERE opening)<>1160000
     OR (SELECT sum(slot_count*((max_spend_microusd/slot_count*13000+9999)/10000))
           FROM pg_temp.eval_1097_windows WHERE opening)<>1508000
  THEN RAISE EXCEPTION 'Commercial state repair 1097 must enable exactly the five audit blocks'; END IF;
END $release$;
DROP TABLE pg_temp.eval_1097_windows;
COMMIT;
