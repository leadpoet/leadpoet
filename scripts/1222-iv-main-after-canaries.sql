-- Poet 878, only the remaining 18 original draws in IV006 through IV095 after signed openings.
-- Signed native export 0de9c920e05076697bddd3d0f7079caf64e95819b82acf88112ea98c271485b5
-- Only previously unselected original main windows. No resends or automatic selection.
-- Review 9ca7099f0f40e5a68472086369d5e1842aa32978d938a94d459e1870da8b6c19
-- Intake dd6d4ba6638bf847f110792d21fd9dac990f5f2289d8362869fcf9816d5cf7de
BEGIN;
SET LOCAL search_path=pg_catalog;
SET LOCAL lock_timeout='5s';
SET LOCAL statement_timeout='60s';
SELECT pg_advisory_xact_lock(hashtextextended('lab-arena-claim-control',0));
SELECT pg_advisory_xact_lock(hashtextextended('collection_refill:finney:71',0));
SELECT pg_advisory_xact_lock(hashtextextended('collection_claim:finney:71',0));

DO $release$
DECLARE
  label constant text := 'Muse IV (glimmer-intervention-value-2026-12-26) ';
  source_commit constant text := '731a9d485c0f502b1b29486a75d3924be5fcf7db';
  opening constant text := 'b437f67c7633467acfc88f722bafbde4109f7fc164136a3f1d0ee56c4f3498c7';
  model_id constant text := 'meta/muse-glimmer-1.5';
  caps constant jsonb := jsonb_build_object(model_id,22500);
  prior_scopes constant text[] := ARRAY[
    'b437f67c7633467acfc88f722bafbde4109f7fc164136a3f1d0ee56c4f3498c7',
    'b9ac62d61d02e613e7ed000b51fe825723b923da447f56ed90dd80951341d838',
    'be4931c66a58f97cf0a14f4d8a10b8b57d3a98d0f417cc92370ca68265a4973c',
    'd8429b1df19bb777fbb8a19ce39f92dd048685ce237e26e7b0f852e99a708114',
    'b10d752ca921d5e4ad3b27d3b4d3a1e0144af535fcb467e5291d0ec458288485',
    '5f64c505d91c0c2c9827e1e51f23546a598b9561f60766393ad51f406be53456',
    '0c9c09ba38b5fc86a4e18c7e7704e93a92e1e38b03e8eb7f043cb43db92b688d',
    '96dca71f893675e58b4220b210f6f9ca4dbf7fdfa78fb0c74c04782056ea040e',
    '989eb054fc52538e6cb3ed65485df36071181c404a680577589402fe904cec7d',
    'c3214fb49dc81beefd8500ef654c4c076ae19dbc92cca67b259bf3ddd7544a15',
    'b678e50b14029962bb160d4c91f6e8973f641ef496d1c94ba6895265467f1c5c',
    '7d61335812b87a844616950e3f25d979f86f0c0b8ebf3a33d5b32942e22a1f1f',
    '9c5bbd44cd5b39a30ced3bf7a004290ea5a8c153ce017415865fc361d2bd1ab0',
    '38961ff17c6a9f8f90bab7716cf203502e24817372052eb87c9cb9395379f760',
    '0652288189d21c8452605370c018a589e4316c5c650af1287b9db59d48c59fd2',
    '40ca38e4aa58d11b55ebe79cd5b5b1ad1acb5265ad2a454d6ce5d24a2ffdafbc',
    'eb6c1080a799868479351dcd372b049e0b7e592ab4e7e7449910ff84e9a78fdb',
    '7b809aafe505544ea1c13f395acf9278ea2dfa0bb1b73700c10958d817c58fd5',
    'ce0875520cf4e2e9378a168516e2b232dfacd1b728106caa8b6cc4a87653f927',
    'a2955bb8d61df5acc8a94410816fd1db18e9b7b548c7852eff9fe3aa60dc97d4',
    '4277be5daee99f107b91703bd5c29366a453c92b842862f83c3cec7ff06698e6',
    'da417f445a183f99883ab56fca0a6b584894cba59ccb86c2eb2b30c04ef2a08b',
    'e69058ff3b0f15d2e03843ac2f6fd1e3415545e56ee43e567fe9ca817f402fdd',
    'c077718c97268a3c357f7f8087c2489642672610b2d339ac92ff26870436d00a',
    'c2694aa2d809f2cfc531d4b699b545be363055e06d90e46fa9e69bc09fe45e66',
    '94142f4249c4b4c1be47e20c8957b65353e73c6046f56fb24a97aaace7e63616',
    '8e2cb099199627cc85be4545ba65a08fa2716752bc540ebc9092724e3b637f17',
    '6093e59bbd8bb85dd7e36f9ef19c74a5befa5479147095bc53c7a71e969c7427',
    'f41a4f2f4dbde7598bc7469b4da05cf13fd61489b955d5b5d56c734b5a7d1ac6',
    '22b537be5955a067ac629885532493eff6547159b42db797d979bc303f5473f0',
    '6499424bf68b5bf1de2ac846aae65467f3a419ca7fe86148e02cbe469d67cc5b',
    'b8293cfd4d1c45a8847d889387542fe1bbdacd90daf9447b7db80d6448f7bd3e',
    'ac9b87cfa4993d4aa48e334369eae8b1848ec40e044c3971570a3efad42bc270',
    '7c7f83d9c268bb3271a5bc444d552b574748d0630d6813535aa26094b861645f',
    '541e6e26374565236d522f6b50ae78925d62e1505660c2571c9fd9bb13b9e8e7',
    '83e43d111ba68daf357fd5b279b432220241bef5042281ee576d4e894e7dbb54',
    '26ac8fcc531f21e9c5f4bd4a0c32767e908229d9d283cd59eac3977756b929a0',
    '2fff61b7b395ebd015eb22e424761db41f215939e656107030819cce28db8238',
    'b433ed8ca9143b2092572698df8a21b2d16670e59bb86ec5cc685f077b90be35',
    '0389f41d633d05ad88876e26d3cb285174a63299593acf9c6b9e54be7ee96d98',
    '1161a530d87cf60337f410375caae51b58b551981c41ae42d7e3c4b843254d80',
    'b80dbf1af97c031ea37f4cfa76ebadad228542ce0657ab4579e71b1ff785ecd6',
    '8b6a4ac7c768eb7ec7a37711c43dfaacfc224c65bc033e01a7bfe4f3acd5ca55',
    'e6542d15ade2302e1505a59366b6f70c2059daaf3ea512c1ce3036c006389253',
    'dbb5780b0db9b4210ffc65b488b7e0e89958c5b1b8c8c558ab2f582a845c9073',
    '7f26764fb748f66149f92f9dad0f65a0c04b40a5101a9a63c6becd21939967b7',
    '45a413d20b85e6d4e87d65d4f985803916947620b1f97bb17b21711508607e49',
    '9e307edbe2b0150c28a83aa33828753d272beb0e2f4be30feddc6d9ec6cc08ab',
    'a796470c43c324d9a2a1e794aef95e69139011c30684d792cbaed68efbaa0de1',
    '1f7be98cd23da63dcc8dfd2bb1cb94729f58c8ce1e3cf232d8b87024cce39b47',
    'e31038d0f90d00e26fb3c15495dfab9dc1ad34e58cbe31ad678bf93b64a6e543',
    '43830d31ffe48aea66b921c8b0009d3fa41d1f96bf534c9f5745cd4805ee2b14',
    '3703a3e3e06ca7789fce5a6f2482ceb76ffb5ee8bd3d840b589d218f53dbb6ab',
    'c7244f7fb14f590f9bf67b97b091a6901ebf768c1a2f1d315409507a0e1ab761',
    '3a0159375c236a012991e5d75d1752235e443936cde044019e88b90252ee6147',
    '985d06e7d0561b9a38c7cd06f99d5434f305b0d23bc29d34565b256f6b366b90',
    '74fd765c14d044882aaa0eea548106038686c854d52e0c219e46740428f86356',
    'f13ab7565aa7031cff4a053bb6ede3422e2edffff74daba9ee1a2cf64ff80a6d',
    'cbd02c538459441ca5a1365a8dfff2321882d612e9ecf3e61439e79d16614510',
    '0bb03fd8c0ac80917a04abac6389ff090cb7b41712f694c501ad832e37c33aa8',
    '2075ae4b79436b0f563bdc8a8d5512cae33dcd8386399bc7e0f87e6b9478f520',
    'ea5d16b0d41db345c14935d981f2175aabfda6b81976a67031acb927da30ab4e',
    '1a53a3ccdd0a3f96114e7db0f1a8a5ebfd82c6f52b787239bca59e069cd86777',
    '43e8f90a7c5b0342832ffe5b164b9377758beac93581719d2bdc488732ab8d2b',
    '47c746b5f5b197113421f4916d250d6edb38a3658c3bb06e0195b5b6acf0adfb',
    'd2333587a859acfeb5b72f4554f5cc50789d5ed13ca0dd643ad8a9cd9e23e2a8',
    '4339bcc3aecfb5f2540c6d80ab1dfa2283916d11e7c4aa770c48a33657cd32ad',
    '9113834f4e15610c6738a30b959ae5a5b7ef966372fdde724361f73335a9ffe6',
    '9003efe94004b27ff059aef7324db9893de90841216f43a159a2901e959e9d97',
    'ac252456dca9b6aacf7e769d1aaae68d2a3944250e30e7186f7fd614eabae5a8',
    '3628820f9dc999a44e787546ee8044763d24e3677f7859573e572de44f343602',
    '6eb57bb2ea20ef807dfee3f668b04b68d88a1a78641dff0d59efbe97acb53c5d',
    '41d89c5a05b6ef2366b235e5903956d504fdbec9cdb6f588b49c47b09f455af6',
    'e1e1bf2400ba11d0a8842cf13e43dcaffe9b526ad9ce57a5f70cbfeba962fdf8',
    '9b09280cdb16a6fb52a1224e1e7c91c1f28405fd963163682dda155750f65654',
    'b0b3fc65f2f15bdd93159d5391f701127ddb424d8033f812e646a08d1b88c1cf',
    'b118f0bc5543e4f913be3ba19d7dcc8311ee60c2554b397c11c3156222a186e0',
    '1d602334e518a8632869dd566efcbabbf92443ba80dfce5b0baad2a321f86ec0',
    '93df239e7f0548c9401e0807ae740ef79b65f23680213f5aa77287e90ba1cc75',
    '59a84c9141ff667c52b0b8c8ac17fe0d237343df4eb1586541406b6446406806',
    '7182bceb5793b5dd1f8d10bd56bbf476bdeb75c781c0f1fe0ee1c0348bb71688',
    '313ec2bf246a8a79246aa8c082a5bf4d870637f03366ba6ec1ef508f2277f054',
    '6a97a68af9611b5ca6ce0dfd857c8dd9cca1393170270a11dad032ca923c3467',
    'c6fefd6edd4b61e5c6b5ece6231ef489d6b65b7c065ca4e3bf47a774e8379ac1',
    '7667ddca4c10bfe42377b10db882e36b714806738fae71efcedb099117332e02',
    '27c1328c1090a7864157b11f4322e2f04c68016df1755b1f4c59f8b730f8dc9b',
    '9998fc2def54d1e77e1a48c2a724ff24b0f2a2d3bc9efe577745f08220a59037',
    'ac8a5e8d92ec908592b89f2ca21a6daefe7b846791c5ffb5f7d1c3513db1781f',
    'd0295912a810ba1509942c20621ba6ce022816f5d9cfa69bcb54491be7c5b9a7',
    '5eb6a512b60dafde7ec5b3e2f859f4e00e8d4906df98f24be3d5b5e89b0da5f1',
    'd059feb350fa14c784b0c7eb477e70e63213403e06ed6bfeac8dc2576a6dc579',
    '4472c516d3798073eda32aba789133d83303b8fcd267e5bcd82f130b0f45c270',
    '0a721fb476cf8105d318cbd0af363325bce45fadb89cf3b7935042ff8ca6c338',
    '40b2dcfedc2e7800728cd54f3888b56972dad6156c6184534f6a55ac6b64c706',
    'c1f9a619c3745ed85a2fb03e9c6547cfe45d317b3d2fb6858201bf80914c79a9',
    '2b86d537c0e9454e6d4fa8f9a33711195b1acded0b6a30a900c3b36f8dbe2168',
    '21d182a79e245b4f5b448d8b08c8fd5e71bcc65197e730e72d55f5160b0175e1',
    '200b7edc1919da4495b98c6036a24ec33956de8d5fc7bf1bfa285b5f46007b2d',
    '727b1218023d378afbca9def4874f6316bf1478df22db428973db51a8404a977',
    'f089387534223fcd3ab607cbc6a9d771b09910328fc0af3a648607eea6dd624a',
    '89a0c33845cbbeccb493654c04be5776b78fde01306a9ec1a0195bf7b40029f9',
    '7910eb944d7eb5b0a82b14280bcb0b93bc9c673d047c13e4ccd4841e98b4e60b'];
  next_scopes constant text[] := ARRAY[
    'ec9ec9bacb5b9253c874eba60522bfc609623d03c5f6f6092e4918fdfbf4f756',
    '855bb96f7ba8ae3290875500463fc88e565aefe52968159bf1e97110f2166c9d',
    'becab115d4d4baf2642541e8c5c6093c69e222a6ab8b79355c410368f69155fa',
    '5e23c5b35c3f98203b1c558aeb2611f0e15e6686a3c9e9f4844de5cb0d4a262d',
    '4d58b134578ae00ca69680068d9721393429d79f2773eab06bf6e1ff6be770f6',
    '891a05f7d66df0e2654cfe17e1fa117b9fccb5296491657a0c0d9d07b1245199',
    '86d838b8dbb1268d5eaae62676091d6c53206d51cf55370a55f4cfa87725bdba',
    '0003b057364f29c31107a62b1028b14067e24f785c447bc775dfdec4534ab707',
    '2bbee0f63b43fe16e1db7554d08ced40c9f39bd29a2d358522bec5228bcbd4f6',
    'bc764560b3335ebf9f32ba597f0b7d91f083f2dd2840cd813265016ecafd2749',
    '75c6a079ae41f9708dfa062409453b788067c5650a6e5f395116a165b4549899',
    'c27a90e8654be38c8b88f8a22239fef4c9f0625c37db53c58cfa46224bc4addb',
    '65c97c35b3b60653cf375f68a08f74b155ecf25da63bb0488d84b2c4e211cf05',
    'dd8515ee5c391841efc52e012ee77ca3426abbb56109356baf047f1c4e560c0c',
    'df5ce584715bb90fdebd079055ebfa4b3ea14288b3b2bfcf544b87381886352b',
    '9736bb16ca1ff924aba630898cdcc9ca9ba45957a3a8ce8fe0b6616f652038f5',
    'ca7dd1037035d48737bf94779649cc40b922519020e932c2bef07ade56d116ae',
    '2bba07e16d2a0fbd0de1e438322984493083bf293e6fc0174a18a98e73dfb3e6',
    'c0d02fd336206cc6ac1b2fbd10ad4d9b4d60f0e2dfd6b077fd550b0ca66c7e5e',
    '828920c31dd74bd214b8613cc0ec618b8139435684aad04fb60983ed578766b9',
    'd51a352d14c5260c6f4c88988958d0eb7652aa3173a54742b5d5cb44d982f158',
    '91f0611ecced3206b049cbf6b1a4710391b4ecbd612392e3da7d3a15c278b08d',
    'ab0f48c7b18bfb3462ce2effd05c5abec837e121110543a32c7e3b011333d69d',
    'ad4231ac9d5b7b6bd8e4b3fd3a29222c98df22dbe090e12718c70b3027c6cd56',
    '3d80e0951cd34ece820b35589e62cb25ec5a2cab96caadadd9d8ffc209b0c13a',
    'ec877c7d623a20b47defda7458ad9b4a06c5d40362a0c9720f5a85518d7629ba',
    'c5381c892e89b5055911768c7e8a101ca061520edd4629685f7677dad2c303bf',
    '865ddfedb21f79582a5c0d57fefe1208eccd1d0769ccae34ca12577f207add2a',
    '3f3823f8f72234b0debaa2932f969c5ef43fb4f9098e11ab0d3ac8e68809de06',
    '0d1065f7b74773cd4797b80c7ebba3165e2c1ed6157fb2d9654538ee0d2217e7',
    'a6a15efa096debc7a31946333f01a029bc336df05491d8d77def779511d5d554',
    '747998bdbcfde6de64fde47f2fafeba6496729a2a723a12c77d594ce2e012bd3',
    'd40bf9a6c1c9bd22265c3ba54762fbaf5ce4d310610cc83531bf7ec18a61b6d6',
    '0354db258cb842d6f7b5609e9bf7eb22d3685d1c892e39549b2db808446daa73',
    'c49598f741a408ed15a91a6fc5dff055eec8cd7d894e384daf3072667a2232a1',
    'f4f0ad92563d944ec7c9fa71773d29880ad07bc07d5305bd5e67de4b6dc20ec4',
    '2b04cb0fb187184754ef7551899f0dba3d686d7db022203f0d2c1b5076b6c12a',
    'b4fce2af3998c48a8d840bd895a600980729ed71deea5b8a87ece6249e007e04',
    'a17fe4cf62a6395ef23076f22a85a517e3a7410eef0f040dabd7bfe582e723ab',
    '2e2316e5b55867bd3f23100603c95f664241efbbb94f3f63a23003aced928c63',
    '0b4ac796e736cd1e89b61aaceac3b029591e8e798ba1df05bcb1436bc224299d',
    '50a833bece29a807fc2437786739e92f1bd0c5bb6457af6c6eec8d1f7886ac25',
    '9ecc3c87a8cd836b4f0d130d6b9f3dd8e2c33361ad17e2a7edc885e962c15b36',
    '544747e774f6f5a220ac600d717d305bdc7697633fcb4f3330479332b7dcb533',
    '19f350ffd59fe4d9bdde2e22888c831de46fb045991d973bcac150aa72f293fa',
    'e00b2d3e172e47ce7e944710a8c612bdde2161843ce73ed1bac307caade156e3',
    'b24c96f8b5b5e444de5e4595ffaa38fc6db65ad407cdc6f2fb275faf119e1648',
    '5d509faa4fd9907f46725166cbe12dd3ad9c2f6a3bb9666cecb8ad1cd033fb3b',
    'a5a5a932fb06253b4e0113b8ef45c4099241d0e96b00dd8bd21bcde2b690d92d',
    'd32df77d1b83be9756c43204720938ce8d6fb918b1b98beb8ff8b09b5c475b1d',
    '9fec34db58c6fd22c58bcd3613aa95b9f889c64264a85f4437ccd37eb20d69f2',
    '3db9891bdef6b725f3083a86459d490f0521046dfc454573837b6574d6599930',
    'adb1bda3c0e8d03693cbbb2d817284223eedf8fe150308325def23c98ddee017',
    '4e1f6f7e891aedae5fbd6bb13928f637dfcaa12cdccdf8025ed6313fbea65cc6',
    '3d0d7f28e790222c9b6310abd070d2b48caf98d5fe4b8adfc2cbaea7cea9d764',
    'a631a3e92c5df09fa12008dba75f3abaf9276e879c4e6452d13a18bc80ad42ec',
    '20fe3a19618b59489c867d871d58ba4f734147a5c7674d383bc2a4743c339de6',
    '6b957bc5fb0485aec98220e1bef09179ad599de001cebe692668847cb1788b0e',
    '8a87eb831d53e3bfd19c8f693f69af86184789e272bfd7c74195815314cbd078',
    '30d3651f3be9e0c42553d4d8e1ca05691e32333a54720f70d84c2ba9d104e5a4',
    '2f56f7e110bf26ab0fa70379a8812b90a13c6c092cdf2dae141011db4ad85aa4',
    '87f749d5c095ae4cd9fe311d62e25a5e6902ab5a033bc99303928a5212aca3cf',
    '06e5137f0aeee9b28adf8a741f1d86776ee078fc98e9848fa877ba225953af5e',
    '027697ca67f8e57be9bcd31e1912c661721a039c30634b4235cf3ffd56cc2e43',
    'e5c5bffe2d8b383b352c08cb818a7a5d645ca7671640a819870c02dc012cd2e9',
    '97a10435eeb54b2efa2ca2233398c3c80348571eac34a141408266d127c82c56',
    'f9e6a08f09d0617b86e54bc988d2c5a3ed153a422a17f2b0da9be73300978da1',
    '6605ef317d7ff9de7a7ca33d3daccbf5e09e2f1b76430a5266bbb45dcbab895f',
    'c0836cb1ba3dcbebb2b48225351bcf2e56d0af1606e47fb38fdbf0d48f665d71',
    '7867a654bad7123a4692b3272d9c4744974198fc0f530238792cbddeab1e2b8d',
    '8d18a39491b62e688399ecd24fdf431d7c9f7821f0d43fc5d916c860916190a0',
    'ada3df99130e03f23e5a4d29ac3cff3db14a93c698bc5300b7cc93fa70312e93',
    '315c3b6dbd437b8f555dd0ee5314f8ac301ff2fc87cff3bc5fe67f9427902a8f',
    'd707744f2c82c5651fb0d7f780659d5397f2e38b1d27a0414748127e03596537',
    '38f9d3425a62e7a9f03572c5dca516574e060910f2e96ad581e121f2e1edc1b1',
    'b1110576879eb80ce4ee506096eded0afe4b42b2f962c5b84b8b64055d46117e',
    '91974f6b8911a840e042ce39c540a9e83f544705cd98827c90a3fe4ff4ab1a59',
    '295a19215674cd08edf3023b9ea29c6232e1f2e5983dfa564c47709285ee7c60',
    '62553eefe868d6c8d54cf9912130151c2947da2fe654b384c2074604c532b6b1',
    'fda48b41587deac54589d4d4ac8b62c8f94789d483d07cd4346643f36cb7e6dc',
    'a266c74dee6c4e830e6219c31790eb42549c127ae1dd382c2bc01000293a214a',
    '7216eb073e038bd1714e7f4c35d08f8d7130471645972c257af1aff4d394f4ae',
    'b44789d3177234ebefe9b1957400a7d58b63c66ed218a28648ec933b765453cb',
    '5fb65f9cfb54347ac466cab6c938c35b0a1724ee181a7e14bc3072042806f6cf',
    '1767d2d1a84a17811f7dafda8fe0cc6e76e4b8344fe46296c416f03d375f1d9e',
    'c5943536a452b5c0badd328a10be562ab9e5c10f126b634c510fe2bc184fd2bb',
    'c86ab9526b3427191dd9fceb750e33e39e7016ee35f9c0162c475b31ec5be919',
    '2fd6078f6943607cb57d0e11436a4c4407628337c812127087c725a79199771b',
    'c415472f7419a00612e9bad6cc5ad7ff36bffb9600ee51ca5e2c1cb32f5bd658',
    '613dddea07a46500e4faf75817b16066ba99f63e31869a94b0708e7d0e138fe4'];
  ids text[];
  observed text[];
  signed_jobs bigint; signed_slots bigint; generations bigint;
  provider_sum bigint; target_sum bigint; signed_digest text;
  slot_cap constant integer := 22500;
  verified_receipts constant text := '399bfd3e733d1ea1a4daa6d700805faec3bd91bfaf8ad979c5c37f8399f1d388';
  verified_provider constant bigint := 416573;
  verified_target constant bigint := 541683;
  scope_pin text;
  batches_pin text;
BEGIN
  PERFORM 1 FROM arena_ops.approved_scopes WHERE purpose LIKE label||'%'
      ORDER BY scope_sha256 FOR UPDATE;
  SELECT encode(sha256(convert_to(string_agg(
      split_part(purpose,' ',4)||':'||split_part(purpose,' ',5)||':'||scope_sha256||':'||
      slot_count::text||':'||max_spend_microusd::text,'|' ORDER BY purpose COLLATE "C"),'UTF8')),'hex')
    INTO scope_pin FROM arena_ops.approved_scopes WHERE purpose LIKE label||'%';
  IF scope_pin IS DISTINCT FROM 'e8d2350f47ab01549b14c26118f6f1a9ba9923c822b834aed88725a0b1af1110'
     OR NOT EXISTS (SELECT FROM arena_ops.approved_scopes WHERE scope_sha256=opening
                    AND enabled AND purpose=label||'IV000 canary' AND slot_count=2 AND max_spend_microusd=45000)
     OR EXISTS (SELECT FROM arena_ops.approved_scopes WHERE purpose LIKE label||'%'
                AND (enabled AND scope_sha256<>ALL(prior_scopes||next_scopes) OR purpose !~ ' IV[0-9]{3} (canary|held)$'))
  THEN RAISE EXCEPTION 'IV approval inventory differs'; END IF;

  IF (SELECT count(*) FROM arena_ops.approved_scopes WHERE scope_sha256=ANY(prior_scopes) AND enabled)<>cardinality(prior_scopes)
     OR (SELECT count(*) FROM arena_ops.approved_scopes WHERE scope_sha256=ANY(next_scopes) AND enabled) NOT IN (0,cardinality(next_scopes))
     OR (SELECT sum(slot_count) FROM arena_ops.approved_scopes WHERE scope_sha256=ANY(next_scopes))<>1620
     OR (SELECT count(*) FROM arena_ops.approved_scopes WHERE purpose LIKE label||'%' AND scope_sha256=ANY(next_scopes))<>cardinality(next_scopes)
  THEN RAISE EXCEPTION 'IV phase differs'; END IF;

  WITH registered AS (
    SELECT b.*,left(b.scenario_ids->>0,5) AS prefix
    FROM public.collection_batches b JOIN public.collection_evaluation_rosters r USING(batch_id)
    WHERE b.scenario_ids->>0 ~ '^IV[0-9]{3}-s1$'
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
  IF batches_pin IS DISTINCT FROM '04b982a8771aba7e281a3ff724d5f8d9410cbd56e56d78c660c8208a6da942b9'
     OR (SELECT count(*) FROM public.collection_batches WHERE scenario_ids->>0 ~ '^IV[0-9]{3}-s1$')<>96
     OR NOT EXISTS (SELECT FROM pg_constraint WHERE conrelid='public.collection_jobs'::regclass
                    AND conname='collection_synthetic_key_scope' AND contype='c' AND convalidated)
     OR NOT EXISTS (SELECT FROM public.collection_selected_slots)
     OR EXISTS (SELECT FROM public.collection_standing_route_slots
                WHERE source_batch=ANY(ids) OR successor_batch=ANY(ids))
  THEN RAISE EXCEPTION 'IV roster or transfer differs'; END IF;

  SELECT array_agg(batch_id) INTO observed FROM public.collection_batches
   WHERE batch_id=ANY(ids) AND left(scenario_ids->>0,5)=ANY(ARRAY['IV000','IV001','IV002','IV003','IV004','IV005','IV006','IV007','IV008','IV009','IV010','IV011','IV012','IV013','IV014','IV015','IV016','IV017','IV018','IV019','IV020','IV021','IV022','IV023','IV024','IV025','IV026','IV027','IV028','IV029','IV030','IV031','IV032','IV033','IV034','IV035','IV036','IV037','IV038','IV039','IV040','IV041','IV042','IV043','IV044','IV045','IV046','IV047','IV048','IV049','IV050','IV051','IV052','IV053','IV054','IV055','IV056','IV057','IV058','IV059','IV060','IV061','IV062','IV063','IV064','IV065','IV066','IV067','IV068','IV069','IV070','IV071','IV072','IV073','IV074','IV075','IV076','IV077','IV078','IV079','IV080','IV081','IV082','IV083','IV084','IV085','IV086','IV087','IV088','IV089','IV090','IV091','IV092','IV093','IV094','IV095']);
  IF cardinality(observed)<>96
     OR (SELECT count(*) FROM arena_ops.priority_audit a JOIN arena_ops.approved_scopes s USING(scope_sha256)
         WHERE s.purpose LIKE label||'%')<>cardinality(prior_scopes)
     OR (SELECT count(DISTINCT scope_sha256) FROM arena_ops.priority_audit a
         JOIN arena_ops.approved_scopes s USING(scope_sha256)
         WHERE scope_sha256=ANY(prior_scopes) AND a.applied AND a.slot_count=s.slot_count
           AND a.changed_count=s.slot_count AND a.action_counts=jsonb_build_object('add',s.slot_count))<>cardinality(prior_scopes)
     OR (SELECT count(*) FROM public.collection_selected_slots WHERE batch_id=ANY(ids))<>300
     OR (SELECT count(*) FROM public.collection_selected_slots j JOIN public.collection_batches b USING(batch_id)
         WHERE j.batch_id=ANY(observed) AND j.work_rank=0 AND j.draw_cap=slot_cap
          AND j.slot BETWEEN 0 AND CASE WHEN left(b.scenario_ids->>0,5) IN ('IV000','IV001','IV002','IV003','IV004','IV005') THEN 19 ELSE 1 END)<>300
     OR EXISTS (SELECT FROM unnest(observed) t(bid) WHERE public.collection_evaluation_canary_complete_v1(bid) IS NOT TRUE)
     OR (SELECT count(*) FROM public.collection_jobs WHERE batch_id=ANY(ids))<>300
     OR (SELECT count(*) FROM public.collection_calls JOIN public.collection_jobs USING(job_id) WHERE batch_id=ANY(ids))<>300
     OR (SELECT count(*) FROM public.collection_vault_dispatches JOIN public.collection_jobs USING(job_id) WHERE batch_id=ANY(ids))<>300
     OR (SELECT count(*) FROM public.collection_call_receipts JOIN public.collection_jobs USING(job_id) WHERE batch_id=ANY(ids))<>300
  THEN RAISE EXCEPTION 'IV requires only the approved original activity'; END IF;

    SELECT count(DISTINCT j.job_id),count(DISTINCT (j.batch_id,j.slot)),count(DISTINCT bill.provider_id),
           sum(bill.cost_microusd),sum(j.price_microusd),
           encode(sha256(convert_to(string_agg(encode(sha256(convert_to(d.receipt::text,'UTF8')),'hex'),
                    ',' ORDER BY j.batch_id COLLATE "C",j.slot),'UTF8')),'hex')
      INTO signed_jobs,signed_slots,generations,provider_sum,target_sum,signed_digest
      FROM public.collection_jobs j JOIN public.collection_batches b USING(batch_id)
      JOIN public.collection_calls c USING(job_id)
      JOIN public.collection_vault_dispatches d USING(job_id,request_id)
      JOIN public.collection_call_receipts bill USING(job_id,request_id)
     WHERE j.batch_id=ANY(observed) AND j.slot BETWEEN 0 AND CASE WHEN left(b.scenario_ids->>0,5) IN ('IV000','IV001','IV002','IV003','IV004','IV005') THEN 19 ELSE 1 END AND j.attempt=1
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
  IF signed_jobs<>300 OR signed_slots<>300 OR generations<>300
     OR signed_digest IS DISTINCT FROM verified_receipts
     OR provider_sum IS DISTINCT FROM verified_provider OR target_sum IS DISTINCT FROM verified_target
  THEN RAISE EXCEPTION 'IV signed evidence, bill or target differs'; END IF;
  UPDATE arena_ops.approved_scopes SET enabled=true WHERE scope_sha256=ANY(next_scopes) AND NOT enabled;
  IF (SELECT count(*) FROM arena_ops.approved_scopes WHERE purpose LIKE label||'%' AND enabled)<>cardinality(prior_scopes||next_scopes)
  THEN RAISE EXCEPTION 'IV new approval inventory differs'; END IF;
END $release$;
COMMIT;
