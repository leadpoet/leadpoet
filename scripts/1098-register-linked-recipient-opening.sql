-- Linked recipient (linked-recipient-2026-12-23).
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

CREATE TEMP TABLE eval_1098_acl ON COMMIT DROP AS
 SELECT nspacl,has_schema_privilege('lab_arena_owner','public','CREATE') AS had_create
 FROM pg_namespace WHERE nspname='public';
GRANT CREATE ON SCHEMA public TO lab_arena_owner;

-- Keep just the aggregate receipt commitments through the separate constraint scan.
CREATE TEMP TABLE eval_1098_windows (
  scope_sha256 text PRIMARY KEY, batch_id text NOT NULL, purpose text NOT NULL,
  slot_count integer NOT NULL, max_spend_microusd bigint NOT NULL, opening boolean NOT NULL
) ON COMMIT PRESERVE ROWS;

DO $register$
DECLARE
  inventory constant text := $pins${"batch":"pool-16edcc1585a4e6748c89f1c4b8d5be52ba16f6e4d1c91c06ab04e92e55afd4eb","more":"28ca057284c58985e0422e7ab484502dd449b2ca2e7601f257fde3523b6cdfc3","pair":"827a8498950e83641e02f9bea4aa435c8561e0d722c57107e3cf7fddd217ea0d","prefix":"LRG00"}
{"batch":"pool-5226ddb51bfd98bdc0a748006b5983b0a9941c884bb04fbf3fc16bf91acb57b1","more":"926267e57ff2d61880861d9b0f37528f9084263ab07ede84d72a8afab03f3d2c","pair":"f7c53e1214758dbe1130bbdf6b21cf50a59bbca2bff7a3fa8d64287ea482aa31","prefix":"LRF00"}
{"batch":"pool-6e3d5ac712354a4dbe3738587ad2acaf6889f706333d126af30881f796196742","more":"5fd6bae3e13f10f67f0a7d61dea8114367d55403e0192c188d2191e4916e54b1","pair":"5972947ffa635e6146f457437186ba02113d48d5184a146d2f7544e2729c2a4b","prefix":"LRN00"}
{"batch":"pool-eb4fa618726006f161fbbe9f2ae0f3f1de8752a3aae10a40f83a20148fb2021a","more":"d78743032ae38047f6fb7dac672858970640211a72da75b2082d97bf1a983d72","pair":"86fc5d2dbcb3aec2dbe500e39ef3b3de396746400a4a73404e4b6015245e3907","prefix":"LRD00"}
{"batch":"pool-13d2edf79e0cecec9230a976e23479172cce411e7d1cdd2b23bd6c714b4c00e1","more":"19d0806c86510e4f59590f14c4a682306d11b9a868b73283463f6efd95fcb6fd","pair":"b2b82b87f0416609b4a4e4ee4edd1c3235117cbc4e71c47bac7e1a1a18744a09","prefix":"LRM00"}
{"batch":"pool-566d0226fc7667b1a069a5b184043106b386de1044043e42dde96bae8820500f","more":"8bd370d1cc026bafdfdce8fa151d7ebaa7a7184102fa8c18254da5f36fc11e68","pair":"699118ba3c5cbb42d699014894d8bee828ce01154123fa061adc1f9699b59150","prefix":"LRG01"}
{"batch":"pool-fa5f326718370dc22f2bf0dd3fef5ab03d8010e3c7d67b2b8e61f23a828e6cab","more":"05efd8d4fc1bea749cee6a310de6c6e4d4e3029a4d2cffdc7d8d732d6d02395b","pair":"038c84b258757122efae6574e01c80348328a5e37650ab0d009eefdbd7fdb3a9","prefix":"LRF01"}
{"batch":"pool-4d2974bb2bde9de5da6a138182cb18890044b2cab2c72a45ce7a5cee38b2bdaf","more":"33ec72736b1348116fc3f7e74d698bc5cb40088b8c5b825d6625c9bfa32e4f23","pair":"5ce8f48e8759dd5b2776b7cecc19c92ace7f4b7ccdd8116c7b6d16431e479a88","prefix":"LRN01"}
{"batch":"pool-fd9674c34f16fa84539020e5e2bf2595a8f8cf9df2e094419f05dbe987d57a34","more":"ad52771ee00a7523a3edcbe8525df40949a6d6a6998da7dc7eadf0292b74545b","pair":"091eb17a68707550e4630d119cf16577eee6a2565233defad4d8ab8a324f31fc","prefix":"LRD01"}
{"batch":"pool-1516dbcf4a3f62d81aa34a3bc02df3a4e4e77f6c43581272af318e73190f0e40","more":"f8ce72fd0b87e8a628c19dd3c1c0f91364defa4025406c78785c9b14c8de99fe","pair":"69eef6bbd41106841183a49a883832c828965d6e3b0cfa34e739245aa5cd92e2","prefix":"LRM01"}
{"batch":"pool-16d526fc47c31ee21ef614026d39fd1d7057701e8ac0de8afde3b4f6fdbd5442","more":"db8ebad357585b66f029420e796458aa65945ba545cd1dcacd79f927a2d4d5b2","pair":"99a9627010c5228ecefe9b9c9a3411435c2d28d35c4b27d5e5da3eb296889ca3","prefix":"LRG02"}
{"batch":"pool-04c13ce4aee12d4aca279f396718d62813048f926510e588ddbe05793b53561f","more":"ad977983151495c9c5e1eb40812b3c870e454488159d23a9209d4fd071b8b66f","pair":"2d90f6870e1bf534647c9732035de9beaff8ba41c0b66f643d47b5ccb4c2e17a","prefix":"LRF02"}
{"batch":"pool-08897c38eb984444a72cd5ce5d8b937276008ceb018110760e2a423e10513c9a","more":"ca8a5c616df8ff58625b52f08e4ca70296ab58fd8d3177e2efb74c67113af5e8","pair":"52f10ca0b6bfc94d51adc92f6a2a3d61b330f7c050eb7084f6245c79ef3e6f65","prefix":"LRN02"}
{"batch":"pool-b1121d74598481ff2b609de53b527ac40692b98a1da5d35696c6bf6f2d2d0d79","more":"913f0ceb8ba81d96bfb4399d6b560cf8be22d6bb194cdb2ea3b102eecdab9e6b","pair":"a567edd7dd7ef55ee03feab35702a472c66c90f7186fae8fe8432279fabd1782","prefix":"LRD02"}
{"batch":"pool-7f48c1ebdaedf1bb032d50e1c5bac444191c850e1e2308b02ff0b0d7d24ca880","more":"d3eba6b56433a1fc1d4dfc493578beed0cbdfd978dc37a97e634bd1fc348ccec","pair":"3f1dbd8ad200b7d8ec2da7f6dee1b35a9d5e7150ff2d3ba647e0281ebe77ae0c","prefix":"LRM02"}
{"batch":"pool-c40af81cf66b0904bfca74726d2a727c9e4b8bca8283abbbbe4cec0236429512","more":"0f40bcfc8453073f7eb2abf4d97b9233c5564b471e827dc7ad3a259cbe9c1560","pair":"05c32f013945b201de7f4b6e882c6cb1a966aaab75a0a0af24803f719b5eb26c","prefix":"LRG03"}
{"batch":"pool-6cd99fbc88f263605ce1b17e4ec714cfb11a352cb6a152da547d1d600d1b4610","more":"0b1d7788beece9ff80075c2dbe6c537c1a645e4fcfe2170c694ff70b4fb94f52","pair":"0745519e10d525b4b0bbfce19d1eca79e297d93b07dcc5decbec2906c2fbc9d0","prefix":"LRF03"}
{"batch":"pool-fdcf6f30a1a5538f6f504e4cb514d3ecd0891bf90efa7b387685d354fe40c479","more":"febe7e2fbc1effab8724a7c70a6d4d7c97343ad0178c56fdb6988726213c68f6","pair":"dd805d9d83f839163356d1206ba6a1a643def9fa25902ec3c76ba5a83a9f91ec","prefix":"LRN03"}
{"batch":"pool-249b0a97769f8be4b9a8beab64b2465d7677d4a7c70835fed4a0a3b3d8771855","more":"b899896a8da81f7c1f83e95218477a5ddccf5d2989fa9d2559abb41289990525","pair":"5fe84687e5443778b893601090c1caacadf79c5e81a84d7078cb5762de4fbdf9","prefix":"LRD03"}
{"batch":"pool-4774b61d8e3f4dbc32e1566a6cdaabbd19a2e7be399c605524f1c5c2ce31724c","more":"5246117f2d70fc195044e137be428b72dcff5ea7ea1fc973561b9fb00e624631","pair":"1fb1e5f512e8249840d79c0b95817afb0c7731e79a0350765b4e47f40d4cd1c3","prefix":"LRM03"}
{"batch":"pool-47a92a1422063c912b32627402cdc815575b123bc3b648cb8ed3adb2766e7739","more":"b78b805c991d04dac93886201e56a2f791937975ee7909b4fcb16a76ddb6d86a","pair":"d10f5c8c9c131db621bfd2bb6747a4df6f8158a9b93fb0e88d1fefea790cae46","prefix":"LRG04"}
{"batch":"pool-aca7f9a0286b2a6e783d4f88dd4d437bccc50e1186f9c7356d2310c652a5ad1a","more":"e2e9833e12af096b72556849186300530de20d8ff09653b114fa918cf294433b","pair":"c0a8d9550951b8fdeb3576240df3b509369d522100eace1ea391a8b17ac82abf","prefix":"LRF04"}
{"batch":"pool-0e8988ab5c2860eb1c4aab6459db8498d087c9b7bb3b7fafb50e59883005219b","more":"a10fada2f7218357f916c76466903351ed5042598ddc1af48d9a35d9de05e93e","pair":"7980ab549135780742b2213d0c42ad13073d8caf6d75c82589788498253d94d5","prefix":"LRN04"}
{"batch":"pool-e283a35b6d3d08760b9c96fe575bb5e1c21d1079323a427ee4a1f5b91bf45fdc","more":"95158e5e709cf44bcdc4578ea2b31cdec6fe7df35003b41b648ee869bc7fdf85","pair":"59fd645ecaef320ccc049014c77076e9b8f4801f9f3fad2e25ca2bbb49dd74e7","prefix":"LRD04"}
{"batch":"pool-df4ff9dbb32220da4334e1b731e9ad2338849333b5cbc40d11967379c9a08098","more":"25730c837e37a06aa9000c2155e1dd5a9d3c55f2af046f61126f1de6ae6dd07c","pair":"85b213f5b54840280e55fe849056adc9f3a051b24b505c16899af84c6ebbd769","prefix":"LRM04"}
{"batch":"pool-d8a40bc6ab36f10e9976296836fd133b4dc1cf16777b808ee8009cc468bd364d","more":"07cbcd24f7b5dd981e4363a6824b4762e8a1aebcb7c9e825474ac8670ff28cfe","pair":"aab6b97e7904a0881b7a27d4f75185ed0c3c78b574ebbb3ea2f961c9e0293526","prefix":"LRG05"}
{"batch":"pool-f5e6eb4317e06665e32efde574c686ef2ead631c30f4995f0a0abdba8eadc883","more":"7713bb9b2f6bde64260c19add3bfad8412bf12d65bc53bba38b07ad450c4b753","pair":"299dc17e734f1d0f6c9a5a912e32705f7ec45c414d68b2a1c477043a97a38a50","prefix":"LRF05"}
{"batch":"pool-fb46e2dccf200e52045c01e3cdb09ad8a5e7015439d503d465c6e9658495eb87","more":"6bb4328fb39aaaf7cbec20b61695f8e3bf686e2b747b00cea79ada94c8d64299","pair":"6caabed5f41371f16caf9f418e746b54725ae624b71ac09a204601b5f0a80e92","prefix":"LRN05"}
{"batch":"pool-38dbbcf6724f04a3eac0996d2feb7b5a889333668869129a2a634b35dbf7314f","more":"579f9efebae5cbb6cb8d02c6755ff58d37e611d434083de4a70a75b3006ebaa9","pair":"43edaa35776dfe016c20defe64ccbc4cb53ca19446a8eb171bcc0a9c28e6b759","prefix":"LRD05"}
{"batch":"pool-2057c01950f64a9ce32c471a8a9ae7527a33ef7fe8018857f7ad351a3d9e17d0","more":"be419694b83810dc887d3a1f1a5942d2d2cfd7b82229827299cea91cb8da8b11","pair":"fc939cd349ec0c044f00710cbbee66e415f8eaaae5ec4f258b34f6f49aa45845","prefix":"LRM05"}
{"batch":"pool-63433e67ba8f2d9074be74501b3d80de7a323e011220d17c6800588fc29b6a12","more":"88c8372939b3c6f37943b0e12315a4755cb2e6c4d6fa512a614b063f399b0b00","pair":"e325bf00147203305c7cf3589bcbae2d97a6af3eb1ad8dccfad4882712f8de3a","prefix":"LRG06"}
{"batch":"pool-590464f186c99ea212a83080645906f37c7a254b59b61f2ce32df34254b23ab7","more":"3a37df7495677c78fe136872dd909c2a85e592d75b724e3ab48b0f70bb980b37","pair":"84d0626f18a09e1514e9c714a5110c54c0409c740e94700660585fc1f538667d","prefix":"LRF06"}
{"batch":"pool-877b7ecad9b3833317a6bde897624e9b7d0808aeef6e6a0b574b1533383dfa23","more":"357350e95bde2c82f2fe8576a5be394d2d52029b8a12e21cdbf23dd3291a4603","pair":"959a2c281005c6c1c7c9dc6abbebda9172a64bb87d0961df33441f2f62275b06","prefix":"LRN06"}
{"batch":"pool-aae0d39b64c0f334c4879082bd8b05314b91e82f2e0a523c1508aa8f5e4a1146","more":"6f63a8256830f52629884debbc69dd4456b76a41b76d19a154c572226ea60eeb","pair":"c8315a7e118ae0df832066879c7129c2620974172645a37452e2ee494158e04a","prefix":"LRD06"}
{"batch":"pool-ea91f26d56d311ff7e9b73a9e8d7eb4cf5d342af4679919b70f7a542a3db18db","more":"dd15555550df1705a2d22021c9b6e2e51cd8dfa00d26e10a7ee836c357696e25","pair":"9272705e0444f238bec81dca411c8c4d9f0e79efb290e85bb268a4113a627c48","prefix":"LRM06"}
{"batch":"pool-7762c30501424e98bb0c88f27dfaec918157377ca178ef60f753037c5b1468d4","more":"e5dd6394482be954264168eb89870d635082136464c0e8397c51b4b73fe49b3e","pair":"bef435458844b523efe0d413e0ff27c452234145645dbb5a4afb1b1b2b3a7a35","prefix":"LRG07"}
{"batch":"pool-f42e4c4a39fbb403a515492a309f4ab345cd6e0effa56ebaa659f32c5de5f55d","more":"aac799b25dbf4c5fc727c51f868abb1c995871d4fafe83f2afae6ab21617778e","pair":"412cb07d8b0dee7e46c61bad9f763ddfcf27ea97065e9ce4893a497f901738f5","prefix":"LRF07"}
{"batch":"pool-cbbe1828b9fca5b6aaa6fcabea8452f4843d72f1fe0eb8760ee571019f0937b3","more":"4c620a3a1059caefa84ee9c296d5db0615b3d386b1f56610487915d3bff98ad5","pair":"2f68d6b48a9dc5acd34d0226a353da059f0d12ae1a39a39f7e48fbbabaf89baa","prefix":"LRN07"}
{"batch":"pool-af6f2401f771b9098b08bb8ad4d0e54425a5e637fe5ae25e039f328fe2c83789","more":"b95b0dc0f8ef54c1f83cdfea30937ef508b642be96c84a5dd2b404aa28dd05af","pair":"362bfdbc2d6055c9ebb2a1776181243214d1d706c9d31530f3fbfc3f0a5e61ad","prefix":"LRD07"}
{"batch":"pool-29f39f2ab3e1a872a5cbe486b5e7768cecd2491e754bf7b8b98d25eb63debb1f","more":"6123766e8825fc5a4a76d5bbf21c2b97aee6b245faad828d7eb2fd7e836d66cc","pair":"a26f3cfb948ee1e222e31c1425a2a4ce20c01ba26356459300478ffb6baeee4a","prefix":"LRM07"}
{"batch":"pool-268cd7439c8e70a0db004f9abbe0ab774e944b9f815b533b2a4ed59290dd1502","more":"bb0c640b7f1659aab8ebe34b63d48be4bce7f538281a0f4ffcee092527510b52","pair":"9befb626137ca95daf9f431c33b36f0d89b39aacd8db46d780c8e2b6ec646f32","prefix":"LRG08"}
{"batch":"pool-b4245d7b16077f8ad282157508e05671a5abffa8ec66fca4835eab8391ba4ef2","more":"34b8a29d395a1238a16cacd3575d9c96ef64be267d8ad849fb2f8604dd3fa4db","pair":"e9ce63841e656f0162cd9fa6bc76a1af3c23406d454fc642701767c25d2186cf","prefix":"LRF08"}
{"batch":"pool-c6d2367c0996f1427eef03bbad2b955ae7af1d128e01a25f9e3d3a2d1f7f7979","more":"59501c2840afcd533a3c827d41687badd3c6c7708a694f7e1245a38cabb3d77a","pair":"1f38fd8183c948ba63554b824964f449cffd956597951dd9e660eb92e19024c5","prefix":"LRN08"}
{"batch":"pool-8bb90eb9492f2bcc3d9bc326d7f8ac7572e6b218cc92b20c2007e43dcdf8f949","more":"1eeef078ad95bbaae0b358dbb0e006eb325fbf5f84bf1fb85b0d72062352ae6b","pair":"a6aa2b50d312fdb28302e7fcfcdb2c5df63794ff1f2e036519fbb9517392c633","prefix":"LRD08"}
{"batch":"pool-3420b77eba9fa5d4166b719e8a55ba8a47d0f5c9c17832f84eaa847c7ca68363","more":"5564cd62adc77759f0764470dde97f95a0912db5036a86d6949441bca27a7e3a","pair":"4493e14b43156223ade36af04f6e54db4ec32647b2a6c6f9e8a2209e21219307","prefix":"LRM08"}
{"batch":"pool-48ca52dc38c2f993c347a7e53eba2632eef46091def4377b0f79337adab3ee3b","more":"c552adc3ccd090ab858e79302047f69a1fed6d444b4f938fd2bda570af186322","pair":"ffb508756d646fbc41e8457c53b5118234413c8a1b5c93e7d64dc759c455d264","prefix":"LRG09"}
{"batch":"pool-bdc6b8968553a06dfcd982cd5c0738d6c59a0027911692efde516f4498fb986a","more":"40edb34245e11919bc1622bc65762c91f71a03ccceab4ca9f93ffed54b18a380","pair":"9b404e59d937880158ae84d58c320cf14c583b5dad027789b8b94650ef6451b5","prefix":"LRF09"}
{"batch":"pool-ada1dc3a2cb46e742f877e47bb2073fb95f4a2574cf7a14ac7e6c0ec8cb2f974","more":"d18ccf7be6bf529ab234b04be7f3ce7c85d124bacdee019975933d6e976fdee8","pair":"6364d610109de5b329fdfd6106b1e2b17b5151ffffc6d8b09e1b7f4e98176f17","prefix":"LRN09"}
{"batch":"pool-82d5bc8db287b301adcc8edc04d6c1b0641cb40e3964c5da972c53ba9f06744a","more":"a2411c7684e292350a04e3fc11cd95a4b06b1f18f17e0b0c9002ae5b9538a3a5","pair":"8a558862eaa30852369f92b4f9377c4654735003388c0365f263409a2086e8d2","prefix":"LRD09"}
{"batch":"pool-839829016ecc9a65da17baaacbb5bf1d1123140b939f8d5ee31d8d8149aab236","more":"a2d8a11ffaf71d0c90973f43e223b3fe3910c4895ae4f15366d88f78dd0e5460","pair":"d0bf99e72ada7af70dc3a53a23d57cac05a8b26244de951975b191ef230b511e","prefix":"LRM09"}
{"batch":"pool-b33bc7a09e095c5653d9f5668ca58eb64846e2e20299755b49c9517a3ea35e73","more":"ba5a50b145210b7bf393c90bf52eb3fc7ffe0cbf847f4d75e3288aa7188c1052","pair":"7804d4d09f38b4271af98aad57c04e1aebedb6649de847c64d5457f5b67998ef","prefix":"LRG10"}
{"batch":"pool-d44cc13c07edccb2a9b7869191f974a5d524b64a0d3effe069f113d4b8404653","more":"967ccd312470ed7fbfd77e1057a0166643ea827526e8f124233f6cc1968747b1","pair":"8b95f6a4eebfab7cce7729bc1811d61988cb2229c64bc4cd3ddb7b0f047db497","prefix":"LRF10"}
{"batch":"pool-8ae6a76cd15647598db62b7ad5342f2f53613105520adf3a61612467e5ea4cd8","more":"b40fa760cfa3b5cf0c9e73cf3fb017253fae1ac91ed2169ac3a17088c834ea94","pair":"31bdc36db40839609a22b059338e3bfc0f37290a295c3e6933e2ae8f4affb45c","prefix":"LRN10"}
{"batch":"pool-f812fc31d7c37ba1f1c92617c6a0cffdc23c648a20bc34455571cca343468409","more":"98823359636b70d316b33c64f0ae7d4b01c2a383b80a58ff4c42b2075b1abf61","pair":"68d367b091e7129885243b5058f1277a19d1579fd0bebd456355163e84a85c19","prefix":"LRD10"}
{"batch":"pool-18aba16e2752625c9bcfd244d530226b80b3ae7fb0c135472e5ab9271bb3c7f2","more":"b032546abd0c4f9d149c1a1ee03da54900d9494acdc5fc5517381343ae49253d","pair":"afdc44aedda88d62c1486aa98005a8afcdebc93667ec93cfbbe4e54c2b227077","prefix":"LRM10"}
{"batch":"pool-39487cf5a3ccca1564f038e8550059eebecaec506365bb02e307134eb3297c84","more":"63246b39caae3edf8befb53b4127267ec0154a06e250d5a78b941ae0cbcafa9c","pair":"86960680395ea8317d308e9523183734c752007af8c5db0692f88245897498d1","prefix":"LRG11"}
{"batch":"pool-7acfda8cf14152694e9ffb636444ef39e348f2c0508271aca0a7d0a904318734","more":"ef5e180a6aa22210d6a7d6cff9c0d3aaa1bf1b70666ecd911bc5e5f148f93693","pair":"f3d4514c0dedea5f07f29252dc1ffa717fe3cc61f3a0e615b88e5fa60c905164","prefix":"LRF11"}
{"batch":"pool-43400799fedc62c9f3f1ceb50c57b07be473c3ddc119fba0ded9e9fa7fd1a54d","more":"fcdd840ba36233cfb4eab87ddbf4cf9e472385756f59dd4dc7b787e984973418","pair":"7ae24b98d5476efa4331350fbcfcf56081bfc00cb98d844442fec657e04d0708","prefix":"LRN11"}
{"batch":"pool-20facc60915a23fc2580962b541e09d0767390c8b5118362b22beae0a011987d","more":"7dc206231076b266ea2b27b6e130f11d2d0ce297062e5797e7a9c92d12ab0ad2","pair":"aae6ef3b9d49f1d399d1cc8e5e5b17e3e939989e2c62a0735c3ac92829781247","prefix":"LRD11"}
{"batch":"pool-ac8505bf0091ce48c79ac49ea45f3fc72e9f3dbe63850d53f2609dd578ddbd21","more":"9b3f1e22e41da74948ae83238d97c2343d002ef84d8d70c2f39479f74e652c33","pair":"a53a4ca2344869867b72618d3f6849dff6ae9e753b0aea680c357ba4f1d863c9","prefix":"LRM11"}
{"batch":"pool-5cdd461300e7c8c4ef38d51f561574f240522321a9b365f66e227a2b02302696","more":"81d3a8344115370d6b57282a2f96d4897d27c5c6f435f8257f02bb184193de36","pair":"e6ed4563eef5aade55714a7fc839c71de082c6bcc761b3f22ba5a55e9e4bb3f0","prefix":"LRG12"}
{"batch":"pool-723ebfe27a7e623c86c314ab44891f2238c0113583ff45a572675117a5547718","more":"07c909a7a3a121600744f5eb614ff9e8c2db735cc103ae6f39879518f0852762","pair":"2dca6748da73c8c3c305a5e7ddd2a36593376c8c54563d1232bd6109db630f94","prefix":"LRF12"}
{"batch":"pool-8d97c222661768a504404313a5f9dac755924b5a8529e8db8deaa81edc5ac013","more":"38c245d98d4b2624200c4bd23797508b70b7cd44797227f5bba00ec8eda358cb","pair":"ff0ea19d48d1de29ce70c6efe683b3f888adb436f91513542faaa2cc14b25641","prefix":"LRN12"}
{"batch":"pool-d0ba8557e5554c4e2dbf38d00fb2e84c52f6249ea1002fad0389ec0be2b769c7","more":"93619935185e1517ead49803184b57559fd48887e18bf58fed4de6a48f303b48","pair":"93117c52b04ad68b8f9b34b4569f7c7e33bdee769c477f31c9a4065dcc20e723","prefix":"LRD12"}
{"batch":"pool-8a0f228655a4e106ba050d9e8009d67945bd90db2af05bf94768967989198b30","more":"e0e01167b924c4c0360f73f7c82727ff784e61f45cbe79d912629125322807e0","pair":"5fd1aae78092410b4385c7fda406ad4350c9bbf22fd4e6047591901027c9507b","prefix":"LRM12"}$pins$;
  expected_inventory_sha256 constant text := '62ba6578592d27ad1228831219b751ef29693d57234731f2040f99a7c317a851';
  source_commit constant text := '2e32ac05d341f332599e5a56b9cfbc2c88993bd1';
  terms constant text := 'sha256:1655fcba4ba721aa1559c073e1430853450b1771ebf2dea7c74c5a74c4768df1';
  model_ids constant text[] := ARRAY['meta/muse-glimmer-1.5','mistralai/mistral-5-flash',
    'mistralai/mistral-5-nano','deepseek/deepseek-v4.1-flash-1214','thinkingmachines/inkling-2-mini'];
  route_ids constant text[] := ARRAY['deepinfra/fp4','mistral/zdr','mistral/zdr','parasail/fp8','primeintellect/flex'];
  per_slot constant bigint[] := ARRAY[23000,6000,3000,23000,3000];
  model_pos integer; model_id text; route_id text; slot_cap bigint;
  routes jsonb; caps jsonb; zero_prices jsonb;
  mini_ids text[] := '{}';
  -- Keep the previous 81 CASE entries followed by all 65 blocks registered in 1097.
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
    'pool-47f9faf9a78bee7ffce2f8ead291e676b27021baa87dd8b97731c71e2f0607b7',
    'pool-a3ec6f846926330d7750327aba23df5d7a2c6afc190ae915ee2eae50bb3ff42e',
    'pool-8f2d9ad846bdd9e7225f3dee5601d941f46b2032fc54b361bf641128fbbb40e6',
    'pool-b7d8e6d1aae356e1792d01176b35fa291b3a8f06e7d4997a82bef838a3d6e5bf',
    'pool-924315c8a05291041d7b976e805fc6f4dbdc4db9fa22fda8c62ba3d6c23078a3',
    'pool-3ee356d670be360e0321256c32d0500beab2cf59739509e5901b415dec667936',
    'pool-77d788e807e0431d06ead9fcd37f2282e71534f1127118e347d84f219d099a1c',
    'pool-90ee647748aba819f0d0dbb7b2a17ca90877d4ffb917f1568be3efbc0abcadf7',
    'pool-cf5d9f49d0f478a4f980684833c0504c1e97001fcff72e02fdd5438ae27c5bc3',
    'pool-5d4ff7a920571378ce746796f178a689b1b197ae6e26de67d12ee3c5a0df75d6',
    'pool-79337d9448bfeacc5c09482fe7545eb4c3ef7c70ce3e283c4b796d216d97e790',
    'pool-159ed021f626d9a074fdfc81491ecb794f70f6ea19586b9e6aa101f72e85fe0d',
    'pool-613c04d5b1c9261c0bb85ac5079d6aca430c6a8b416029110ec90abc92727d01',
    'pool-1a2a547f8fc3280c75f99cb6b09db120c30fdd16220e65f008a1f8f9c87c96b5',
    'pool-058155390d21c38ed7e19f10fb278c4d2218e336c284173b5a0070d3676b144c',
    'pool-f14d59984f0ddc24e6cc2e6ce591caaf85136d5c905c260b0136a3d2b8e65023',
    'pool-e9831ba52ebb49bbd38b0f764cb0de6c3732cc16272757f32a3c33c7e5e0325c',
    'pool-c4e3b7596084f3b707f97c5d5139f2baa83559c7e9aad5fe0f611e689eb90b9c',
    'pool-83f3e2ebe31df92db5c9cfc46752b29cbf9f2d23aa69006ca6ba5315a128839f',
    'pool-b400f1fc16d251568c3a9ca0a4d85dfffe3e90cb2edf2bb7a493c5efdf240e92',
    'pool-6bbe2e9d52938d7a4a8f0871b74b6f4186b7026e5628d5e0433d66b7a0de6a90',
    'pool-c5731ccdbe39b3e1b171b27fc0c147f54c1078b3d90cbdc4790db87c11caa958',
    'pool-4f2d3b88c1b977b67769c07e58c358ae7bbe90bafe4bdd5d2fc4d7ffa57ce227',
    'pool-6641cd1944512eb4615bf83582be723d61c780aaa9d67985377212bcf7b1f204',
    'pool-665d901b79559a4306a6b5fafca50ff1a84bbd574829750fd693ef3cef2d84b7',
    'pool-651c193f6c3d9baaf2e17f3e81ce4de6feaaca8c4b59355ab4d8f435d289f406',
    'pool-4f0e16ebf5cc97e13c8505ed452b4efc6c9ebf22171e82cf58faea93a497a0d2',
    'pool-e5773a50a2444a2da3a837475cfe596fae07b2688310cef76408c92bf86bf958',
    'pool-6e0f1beba5f9bc73a0416958cddee4c140504ea87cbb7866f23d94265c25e3b0',
    'pool-18a859ebddf052c00f1b06aefa10c1e4f7c2cc85c1233ae24733275ab3eeb9ac',
    'pool-c56ba46ca1fee1859776ff15dc1b4aebb132555a0e8b42bf5bb1f14ee902a448',
    'pool-51ccb0333c651274eb83c993c1153f4cb0ed06460ec22ae742d852fef502b3e2',
    'pool-5ab4719edcc1144734f9b3018d033b3cdd580f58c43d521e80e989b46ad7a790',
    'pool-e8689d9536cdcae135a24f10e248f62819abb7ead6a8905a50e278e435074d56',
    'pool-e335f0ac35dbe7d9d9943ce1db47d9bcdff97e7affa84d2fb7cbc40aaee3d974',
    'pool-5b4ec16ea4f6830f804889c4cc5a641865b58a53b54dcd72621ce0219fce76df',
    'pool-52d5ef964d09ffbb1747f17c8f985b01ee8d9ec45e6658b6df93000df08c5ff3',
    'pool-e368a0405e42aba811da692e919a0b280834876d2740a7771e278d7ec0eca7e3',
    'pool-61032eeff0bf9d3778941182b819c4f24b7fb69b07e34c15cf54c37b196d7efd',
    'pool-8ef8e2742bffe093d90f608603cf9e0e64cf9d8377694c80ba1de3f3772e5416',
    'pool-eb896461327bd22b74dd582dbde4fe1353f3ed5fd5d530913613c2ec5498b285',
    'pool-a339a01cff25e1e80c88f514daf77a41735e2469619907cb8f0075b2d7b51380',
    'pool-9280af475f2620cd9fafbd2087a5b8d022713fdcd1dbfbbd999d3a93c4d0564a',
    'pool-0311f52620a9cca68a80cb6b610b15c21b50760ef2e0278cbd27b8249aea3555',
    'pool-272bcff4767d87d4595bf08716badc6334ee526038fcc8c1aa7eeaac0b408176',
    'pool-b945d7f7322c9799304cceaa2f65b1e6ffd2110e9ea7ef21565360790d402497',
    'pool-d206cc876a84501203b770951f3a5b4396c6c6b848762f185690708a982704d8',
    'pool-e843680bf30caa24029d6c5294b9f0d043a0d577018e9ef1a280337707a80ea8',
    'pool-802bfaadf484eca39974efe1a23e982a131e85d6ee087df1b5a6073e159fbcc7',
    'pool-ce40adf1100a02c8bca37d635392456d54c6a14338ce60b582eb4e114765d91b',
    'pool-8795dbec66d31a4c4b2b8a0502e85784b7f3dce921d03940f4bfd322cc99b53b',
    'pool-ab9b114c2ba388325c8a63abdb7504c19cd4c92c62bb7e7deab67da287ee0dfb',
    'pool-cd4a4d31e2e1f26651269e4b338457beeac97061c9835339dfd519b1dd35aac1',
    'pool-e7c99707d47a1d373ebd50d3e66c3580fd22e1039bb8186ec61969ea7de11559',
    'pool-d6c02d3268934dad53745bf48718332be80620c9469dc5069e35596d70587ff6',
    'pool-11afaec4827e76b63acf8bd78e7e98e65582cfdfd366de0f942eb06e7903170d',
    'pool-ee5a2e76bc313cf40b3e7cd0c0e878f474df055217e1fa5251903bb619c8b1d1',
    'pool-48f3b76005b405d2c78ff8bfdfb999f70e9473c2a99e60adf7dad8bb8ef85695',
    'pool-8f1b17ac836679b5b3058ebeaf21f024387f846e8107accb1f66b028b910613e',
    'pool-df6b7a6f33d7594c8ec220ae837b149db67ad40967cb70d841f548bbe422d1cf',
    'pool-63475e8dfce577795487ef06fc0bc245a9f11ca138e36f400384ff212cc719be',
    'pool-17b483bf3c98b0b663d834ba11fdf7850ab1fc65e598c1a5a76be1cd36511893',
    'pool-a08be086288dc0d255b12bbdfca10070d30bc233bc87ceaee3fe638001e6bee9',
    'pool-5b7d3674a040803df411005bbce7716cb043256084fe7cf3b1199f18f590f557',
    'pool-f7feb7a8a0e1cceca73d4eb36063910adfab7c0bd4c0e4266530b8eab3a95f09',
    'pool-1f903430057fb588c420e90da57cda77159ff22438edbe548e8b6b8c6fa85f56'];
  predecessor_counts constant integer[] := ARRAY[12,12,12,262,262,12,12,12,12,12,12,12,12,12,12,12,12,12,12,262,262,10,10,10,10,10,10,10,10,10,10,10,10,10,10,10,10,10,10,10,10,10,10,10,10,10,10,10,10,10,10,10,10,10,10,10,10,10,10,10,10,10,10,10,10,10,10,10,10,10,10,10,10,10,10,10,10,10,10,10,10]||array_fill(20,ARRAY[65]);
  last_pin constant text := quote_literal(predecessor_batches[146]);
  -- Keep all 13 prior Mini blocks from 1097 before the AW/AR, QD and Sales blocks.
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
    FROM unnest(ARRAY(SELECT predecessor_batches[n] FROM generate_series(86,146,5) AS m(n) ORDER BY n)
                ||predecessor_batches[70:81]||predecessor_batches[22:69]) WITH ORDINALITY AS prior(v,i);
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
    RAISE EXCEPTION 'Linked recipient 1098 binding payload differs from the reviewed inventory';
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
  THEN RAISE EXCEPTION 'Linked recipient 1098 requires restricted selection'; END IF;

  -- Card 501 stopped after its audit. This independent study cannot reopen it.
  IF (SELECT count(*) FROM arena_ops.approved_scopes
       WHERE purpose LIKE 'Commercial state repair (commercial-state-repair-2026-12-23) SR%')<>130
     OR EXISTS (SELECT FROM arena_ops.approved_scopes
       WHERE purpose LIKE 'Commercial state repair (commercial-state-repair-2026-12-23) SR%'
         AND enabled AND purpose NOT LIKE 'Commercial state repair (commercial-state-repair-2026-12-23) SR_00 %')
     OR EXISTS (SELECT FROM public.collection_selected_slots WHERE batch_id=ANY(predecessor_batches[87:146]))
     OR EXISTS (SELECT FROM public.collection_jobs WHERE batch_id=ANY(predecessor_batches[87:146]))
  THEN RAISE EXCEPTION 'Linked recipient 1098 requires the commercial state repair stop'; END IF;

  FOR r IN
    SELECT v.*,line.i
    FROM regexp_split_to_table(inventory,E'\n') WITH ORDINALITY AS line(doc,i)
    CROSS JOIN LATERAL jsonb_to_record(line.doc::jsonb) AS v(
      batch text,prefix text,pair text,more text)
    ORDER BY line.i
  LOOP
    model_pos := 1 + (r.i-1)%5;
    IF r.i>65 OR r.prefix IS DISTINCT FROM
       'LR'||substr('GFNDM',model_pos,1)||lpad(((r.i-1)/5)::text,2,'0')
       OR r.batch IS NULL OR r.batch !~ '^pool-[0-9a-f]{64}$'
       OR r.pair IS NULL OR r.pair !~ '^[0-9a-f]{64}$'
       OR r.more IS NULL OR r.more !~ '^[0-9a-f]{64}$'
    THEN RAISE EXCEPTION 'Linked recipient 1098 invalid block %',r.i; END IF;

    model_id := model_ids[model_pos];
    route_id := route_ids[model_pos];
    IF r.batch=ANY(predecessor_batches) OR r.batch=ANY(names)
    THEN RAISE EXCEPTION 'Linked recipient 1098 reused a registered block'; END IF;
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
    ) THEN RAISE EXCEPTION 'Linked recipient 1098 native roster differs for %',r.prefix; END IF;

    INSERT INTO pg_temp.eval_1098_windows
      SELECT w.id,r.batch,format('Linked recipient (linked-recipient-2026-12-23) %s %s window %s',r.prefix,substr(r.batch,6,12),w.part),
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
     OR (SELECT count(*) FROM pg_temp.eval_1098_windows)<>130
     OR (SELECT sum(slot_count) FROM pg_temp.eval_1098_windows)<>1300
     OR (SELECT sum(max_spend_microusd) FROM pg_temp.eval_1098_windows)<>15080000
     OR (SELECT sum(slot_count*((max_spend_microusd/slot_count*13000+9999)/10000))
           FROM pg_temp.eval_1098_windows)<>19604000
     OR EXISTS (SELECT FROM public.collection_selected_slots WHERE batch_id=ANY(names))
     OR EXISTS (SELECT FROM public.collection_jobs WHERE batch_id=ANY(names))
     OR EXISTS (SELECT FROM public.collection_standing_route_slots
                 WHERE source_batch=ANY(names) OR successor_batch=ANY(names))
     OR EXISTS (SELECT FROM arena_ops.priority_audit JOIN pg_temp.eval_1098_windows USING(scope_sha256))
  THEN RAISE EXCEPTION 'Linked recipient 1098 inventory or prior activity differs'; END IF;

  -- Refuse a second registration of the same scenario prefix under another manifest.
  IF EXISTS (SELECT FROM public.collection_batches b WHERE b.batch_id<>ALL(names)
              AND b.scenario_ids->>0 ~ '^LR[GFNDM](0[0-9]|1[0-2])-s1$')
  THEN RAISE EXCEPTION 'Linked recipient 1098 conflicting scenario identity'; END IF;

  INSERT INTO arena_ops.approved_scopes(scope_sha256,purpose,slot_count,max_spend_microusd,enabled)
    SELECT scope_sha256,purpose,slot_count,max_spend_microusd,false FROM pg_temp.eval_1098_windows
    ON CONFLICT (scope_sha256) DO NOTHING;
  IF EXISTS (
    SELECT FROM pg_temp.eval_1098_windows w LEFT JOIN arena_ops.approved_scopes a USING(scope_sha256)
     WHERE (a.purpose,a.slot_count,a.max_spend_microusd)
           IS DISTINCT FROM (w.purpose,w.slot_count,w.max_spend_microusd)
        OR (a.enabled AND NOT w.opening)
  ) OR (SELECT count(*) FROM arena_ops.approved_scopes WHERE purpose LIKE 'Linked recipient (linked-recipient-2026-12-23) %')<>130
    OR (SELECT count(*) FROM arena_ops.approved_scopes a JOIN pg_temp.eval_1098_windows w USING(scope_sha256)
         WHERE a.enabled) NOT IN (0,10)
  THEN RAISE EXCEPTION 'Linked recipient 1098 scope conflict'; END IF;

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
          THEN RAISE EXCEPTION 'unexpected Linked recipient 1098 evaluation-size predecessor'; END IF;
          patched := replace(body,size_anchor,new_size);
        END IF;
        IF EXISTS (SELECT FROM unnest(names) v WHERE cardinality(string_to_array(patched,v))<>2)
        THEN RAISE EXCEPTION 'partial Linked recipient 1098 evaluation-size guard'; END IF;
      ELSE
        new_size := 'OR (CASE'||predecessor_sizes||sizes||first_sales||'total<>40';
        new_depth := 'IF turn_number >= (CASE'||predecessor_depths||depths||first_sales||'1 ';
        IF strpos(body,new_size)>0 AND strpos(body,new_depth)>0 THEN patched:=body;
        ELSE
          IF EXISTS (SELECT FROM unnest(names) v WHERE strpos(body,v)>0)
             OR cardinality(string_to_array(body,size_anchor))<>2
             OR cardinality(string_to_array(body,depth_anchor))<>2
          THEN RAISE EXCEPTION 'unexpected Linked recipient 1098 evaluation-request predecessor'; END IF;
          patched := replace(body,size_anchor,new_size);
          patched := replace(patched,depth_anchor,new_depth);
        END IF;
        IF EXISTS (SELECT FROM unnest(names) v WHERE cardinality(string_to_array(patched,v))<>3)
        THEN RAISE EXCEPTION 'partial Linked recipient 1098 evaluation-request guard'; END IF;
      END IF;
    ELSE
      IF strpos(body,last_pin||','||suffix)>0 THEN patched:=body;
      ELSE
        IF cardinality(string_to_array(body,last_pin))<>expected+1
           OR EXISTS (SELECT FROM unnest(names) v WHERE strpos(body,v)>0)
        THEN RAISE EXCEPTION 'unexpected Linked recipient 1098 admission predecessor %',fn; END IF;
        patched:=replace(body,last_pin,last_pin||','||suffix);
      END IF;
      IF EXISTS (SELECT FROM unnest(names) v
                  WHERE cardinality(string_to_array(patched,v))<>expected+1)
      THEN RAISE EXCEPTION 'partial Linked recipient 1098 admission roster in %',fn; END IF;
    END IF;
    IF patched<>body THEN EXECUTE patched; END IF;
    IF (SELECT to_jsonb(p)-'prosrc' FROM pg_proc p WHERE p.oid=fn) IS DISTINCT FROM attrs
    THEN RAISE EXCEPTION 'Linked recipient 1098 evaluation function privileges changed in %',fn; END IF;
  END LOOP;

  SELECT pg_get_functiondef(p.oid) INTO STRICT body FROM pg_proc p
   WHERE p.oid='public.collection_consume_evaluation_request_v2(uuid,text,text,text,text,text,text,text,bigint,uuid,text,text,text)'::regprocedure;
  IF EXISTS (SELECT FROM unnest(names) v WHERE strpos(body,v)>0)
  THEN RAISE EXCEPTION 'Linked recipient 1098 roster leaked into the v2 job-row path'; END IF;

  -- Extend the existing Mini Flex dispatch exclusion only for the 13 new Mini batches.
  SELECT string_agg(quote_literal(v),',' ORDER BY i) INTO suffix
    FROM unnest(mini_ids) WITH ORDINALITY AS t(v,i);
  fn:='public.collection_dispatch_vault_reservation_v1(uuid,text,text,text,text,text,text,text,bigint,uuid)'::regprocedure;
  SELECT pg_get_functiondef(p.oid),to_jsonb(p)-'prosrc' INTO STRICT body,attrs
    FROM pg_proc p WHERE p.oid=fn AND p.proowner='lab_arena_owner'::regrole;
  IF cardinality(string_to_array(body,mini_gate))<>2
  THEN RAISE EXCEPTION 'Linked recipient 1098 unexpected Mini Flex gate'; END IF;
  IF strpos(body,mini_gate||suffix||','||prior_mini||',')>0 THEN patched:=body;
  ELSE
    IF strpos(body,mini_gate||prior_mini||',')=0
       OR EXISTS (SELECT FROM unnest(names) v WHERE strpos(body,v)>0)
    THEN RAISE EXCEPTION 'Linked recipient 1098 unexpected Mini Flex predecessor'; END IF;
    patched:=replace(body,mini_gate,mini_gate||suffix||',');
  END IF;
  IF EXISTS (SELECT FROM unnest(names) v WHERE cardinality(string_to_array(patched,v))<>
             CASE WHEN v=ANY(mini_ids) THEN 2 ELSE 1 END)
  THEN RAISE EXCEPTION 'Linked recipient 1098 partial Mini Flex dispatch'; END IF;
  IF patched<>body THEN EXECUTE patched; END IF;
  IF (SELECT to_jsonb(p)-'prosrc' FROM pg_proc p WHERE p.oid=fn) IS DISTINCT FROM attrs
  THEN RAISE EXCEPTION 'Linked recipient 1098 Mini dispatch privileges changed'; END IF;

  SELECT pg_get_expr(conbin,conrelid) INTO STRICT body FROM pg_constraint
   WHERE conrelid='public.collection_jobs'::regclass
     AND conname='collection_synthetic_key_scope' AND contype='c';
  SELECT count(*) INTO registered FROM unnest(names) v WHERE strpos(body,v)>0;
  IF registered NOT IN (0,cardinality(names))
  THEN RAISE EXCEPTION 'partial Linked recipient 1098 synthetic-key registration'; END IF;
  IF registered=0 THEN
    ALTER TABLE public.collection_jobs DROP CONSTRAINT collection_synthetic_key_scope;
    EXECUTE format('ALTER TABLE public.collection_jobs ADD CONSTRAINT collection_synthetic_key_scope CHECK ((%s)%s) NOT VALID',
                   body,predicates);
  END IF;
  SELECT pg_get_expr(conbin,conrelid) INTO STRICT body FROM pg_constraint
   WHERE conrelid='public.collection_jobs'::regclass
     AND conname='collection_synthetic_key_scope' AND contype='c';
  IF EXISTS (SELECT FROM unnest(names) v WHERE cardinality(string_to_array(body,v))<>2)
  THEN RAISE EXCEPTION 'Linked recipient 1098 synthetic-key registration is partial or duplicated'; END IF;
END $register$;

DO $restore_acl$
DECLARE state record;
BEGIN
 SELECT * INTO STRICT state FROM eval_1098_acl;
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
  SELECT array_agg(DISTINCT batch_id) INTO batches FROM pg_temp.eval_1098_windows;
  PERFORM 1 FROM arena_ops.approved_scopes a JOIN pg_temp.eval_1098_windows w USING(scope_sha256)
    ORDER BY a.scope_sha256 FOR UPDATE OF a;
  IF NOT EXISTS (SELECT FROM pg_constraint WHERE conrelid='public.collection_jobs'::regclass
                  AND conname='collection_synthetic_key_scope' AND contype='c' AND convalidated)
     OR NOT EXISTS (SELECT FROM public.collection_selected_slots)
     OR EXISTS (SELECT FROM public.collection_selected_slots WHERE batch_id=ANY(batches))
     OR EXISTS (SELECT FROM public.collection_jobs WHERE batch_id=ANY(batches))
     OR EXISTS (SELECT FROM public.collection_standing_route_slots
                 WHERE source_batch=ANY(batches) OR successor_batch=ANY(batches))
     OR EXISTS (SELECT FROM arena_ops.priority_audit JOIN pg_temp.eval_1098_windows USING(scope_sha256))
     OR (SELECT count(*) FROM public.collection_evaluation_rosters JOIN public.collection_batches USING(batch_id)
          WHERE batch_id=ANY(batches))<>65
     OR (SELECT count(*) FROM arena_ops.approved_scopes WHERE purpose LIKE 'Linked recipient (linked-recipient-2026-12-23) %')<>130
     OR (SELECT count(*) FROM arena_ops.approved_scopes a JOIN pg_temp.eval_1098_windows w USING(scope_sha256)
          WHERE a.enabled) NOT IN (0,10)
     OR EXISTS (
       SELECT FROM pg_temp.eval_1098_windows w LEFT JOIN arena_ops.approved_scopes a USING(scope_sha256)
        WHERE (a.purpose,a.slot_count,a.max_spend_microusd)
              IS DISTINCT FROM (w.purpose,w.slot_count,w.max_spend_microusd)
           OR (a.enabled AND NOT w.opening)
     )
  THEN RAISE EXCEPTION 'Linked recipient 1098 opening drift or prior activity'; END IF;

  UPDATE arena_ops.approved_scopes a SET enabled=true FROM pg_temp.eval_1098_windows w
   WHERE a.scope_sha256=w.scope_sha256 AND w.opening AND NOT a.enabled;
  IF (SELECT count(*) FROM arena_ops.approved_scopes a JOIN pg_temp.eval_1098_windows w USING(scope_sha256)
       WHERE a.enabled AND w.opening)<>10
     OR (SELECT count(*) FROM arena_ops.approved_scopes a JOIN pg_temp.eval_1098_windows w USING(scope_sha256)
          WHERE NOT a.enabled AND NOT w.opening)<>120
     OR (SELECT sum(slot_count) FROM pg_temp.eval_1098_windows WHERE opening)<>100
     OR (SELECT sum(max_spend_microusd) FROM pg_temp.eval_1098_windows WHERE opening)<>1160000
     OR (SELECT sum(slot_count*((max_spend_microusd/slot_count*13000+9999)/10000))
           FROM pg_temp.eval_1098_windows WHERE opening)<>1508000
  THEN RAISE EXCEPTION 'Linked recipient 1098 must enable exactly the five audit blocks'; END IF;
END $release$;
DROP TABLE pg_temp.eval_1098_windows;
COMMIT;
