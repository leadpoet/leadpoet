-- Poet 876, original 1350 original main commercial remainders only. Approval of 1350 slots after 570 verified originals.
-- Signed native export f40cb7930175265a34113b031693c90fd57237e20fa7efa3fa4bb47637ec946e
-- Reviewed intake 09d8c11c5e9686ec68a4ae0192234c6bdee6253228e0263339ef2e7039fd6b11
-- No selection or retries. Require current funding, ordered windows and independent review.
-- Select in reviewed arm order, only after a fresh independent check of each preceding wave.
BEGIN;
SET LOCAL search_path=pg_catalog;
SET LOCAL lock_timeout='5s';
SET LOCAL statement_timeout='60s';
SELECT pg_advisory_xact_lock(hashtextextended('lab-arena-claim-control',0));
SELECT pg_advisory_xact_lock(hashtextextended('collection_refill:finney:71',0));
SELECT pg_advisory_xact_lock(hashtextextended('collection_claim:finney:71',0));

DO $release$
DECLARE
  label constant text := 'Muse EO (glimmer-evidence-origins-2026-12-26) ';
  source_commit constant text := '5a2164134e5a2a064aa0f7285fa1505dfbf40ffb';
  opening constant text := '01ae1b3343402f686b4a76849ebf456974619c5f6065908a938dd15e47f52e19';
  model_id constant text := 'meta/muse-glimmer-1.5';
  caps constant jsonb := jsonb_build_object(model_id,22500);
  prior_scopes constant text[] := ARRAY[
    '01ae1b3343402f686b4a76849ebf456974619c5f6065908a938dd15e47f52e19',
    'f4563d4d11d700f3c072a00b951e8e1b0a3ab82091940c572d32dfbd087930be',
    '7e9ad6fa3cd0aef6bb2c968f43821e17606da84ac306b5a11c9c97997c601d0c',
    'dd51a1308396daff524613b61250d3764e10ef9efc8dbb3d6b4672886f1b37d9',
    'd45535dc8cbb12bde9ed5aeb72833e812cb68d07840287ba2011124f39ae88a5',
    '4d79777570f7f81b2c0144d60fe6e6ca1286d885c8d362847de9e4609acb3d8f',
    '92c13431db7e5190d714085c8e796f69c605c319856b131b84317322d6f41b0f',
    '3255ee2cd49aec07778ccb3aa0ef821638a076e5fd953c14c6bbf37c3bb2c050',
    'f6dc75c77e1b57081b68fff6b6fc358b8e81ed055ad80d09076e252c4371fb60',
    '6b0cef669691b1146d10e0334f5157bb2dec10dd26778a1ac6969a3414aac61c',
    'bfd0bb5484a993004cdf746cb0018b49bf57b185b438eece682d6e436df30088',
    'bdcfb5a3204bc57e4a8cb13e894dbfddc0e7b48853eb419bed53012d2e2295b8',
    '25b696c4e24e9ddb859fbfc85595125cb67b234ef173b288e8b4e092911f822b',
    '20129baa68a263fd91ebb25d57cc3845abbd5ccf3ccd463fab3db78514b2051d',
    '7e9dac8cb359e5a38d1b547a431122a2f2e8f274f33b23ccde92f400b39441e6',
    '2bc8ed762d09d1aa8f5c50845f3f10ca30beee408f71df66ef5b532edf1ff3db',
    '233ef506ee53490a609b0ada27c2247eba90ee537a06301ef40d5dd36c4d61a4',
    '74752eba0c21dad3bfd6e4ed49ec55bf4ab251c63d16c085f7c64e3d74bb6e6c',
    'd929ef4d6fdc1a593aa678e11f04fd923c2ce851071cefb8eae6376569931102',
    '11b04ae62673bd20506d0355b12fed54ca29fab8970fa3bb8db1a1a21c1dd46d',
    '673f2ad0b750640fa7908d6bff809458ff03e9f519fa4c0dfe7f464c732c864d',
    '1286bf63964d0de167580ff8195c1f2392503979d41fb2f0710f8a97ffc7a205',
    'b68a18a20ee158d58cbab5c4efd23ad2f3cd1c2ab1d4a4f0c912a13328bf324a',
    'fa52c731e9286b5151939c7c793b5dcb9e7620eeac8a160bb1435ec3c6bf2721',
    'd4f741e24183157b4040844bcf41168e36d6b2fa56aa41cb3a813886104e9a48',
    '3bcb5c249a8aaed1407d16e60d297b4f3b653ab9c62df3c2a1be8dc16a28803b',
    '518bf25149d9c81e260e16466dc0856e101292d1f1c0dbd3e041ecc6a17d9a78',
    '983c525cc5f057098fae3ece8986b50e0db68ad12a786d877da4f7452467c443',
    'a8253c7d3102764397c4e6414981fc416b0d16ad297a28508a971aeb7eb42605',
    'c748db6bbdcb6077342a4b6e5bfdf7e4fecc8581633f8584f37fdcdf04d61dcc',
    'dc8a3d59a72a6eb5ee5aa4f47ab53c6f14b0354ad155cca6ee65e5d9ce655c35',
    'feecd422255d68e9435513d973077457744a38be90de6495a7b8d7d08ebca69c',
    '2b7f0580a5c45fd94085bff4ad424ed2ed829607a28d55831b55648058650872',
    'c903d584236b439efc582040427ede02a8ebf901d0f00af687781c25fc150b38',
    '31c559da95192630f8c5a1fcd0acb4d17b2246554b1af4eb94701b0b8ca0d790',
    'b6cd28f1499ef313c7a560e7de8e7b288c377083fe4667902f50d47f1370fea7',
    'ab18e78dc49ba0968830119f339a8cf9dcdf2a0651725c19ad8241ff844da091',
    'f1769359fdf343755c5b6a10c034a21fe443ddd7595401fa823efb5e8e3cda35',
    'f7cbaaf6e662b154bb3c1c5aea7bf70917adb49bef5b193fb8a95fd3aff1fe01',
    '2d99336d328e160e362eaa5fcf9eaa2733b03f005a7aca8ddea93d5c74a021b1',
    'afd3cd13c03308caa5ab04f33b00d23fe050a3fde54fd01b7cf22e89aa3a29b5',
    '57e403e5e2b6a51057149d9807780eb2a692c64447f93999108aa627d57a3590',
    'b9e5edb646c5d209a4738d856a1301320ec091a602028454cce9f5a17524c4da',
    'c8d2cde93c8698bf8e74fc7e4cc9bf0984cfeaf6dfc545b2a2f2a471ac1b46bd',
    '027a42609b3b5edd623bf1d09e0a857c49089d96ab969cd225270fb1b54501a9',
    'a7b3af9ef1ef71543d3a9b7320b1cbae06bd7177c079c34b29741fd2fc4fa522',
    'aa278953feca3276c5b12b79cb4b39c48dfe945b46e939160254fe3a57f9bfd4',
    '4d0502d05f095b4a8917e3b0e5634ca958a198353a82476d8527b18847768c8a',
    'b80b4b6b49272ea94ad3af0c2d8b35f0c7c479ff17b5ae104dcf90757f068f00',
    '889af8df48331096590d49b3f15dc19e4909566bf231c1592f6c5435152e098e',
    'aae6d35e072758b9b80ff7f7f11368b85bd3f223bd1c7759bdc0aeff3447088d',
    '45d9e1101786279a0e9cc5229b35f3b4ae6364921fe0482b33b4c9e038a0133a',
    'a21fd523744e32146292a5f7fa95da8f0c0bdcc9443cd2127ac3813cc498a1eb',
    '2b3d3afb61d98e60e16b4a28fede7b50e93d8ba738e59f53befb61bfbcdad5e1',
    '7a5f6d045602d7ba5f9511c6734b17e4284b9ede6a9ef37273794b8ec848c8a0',
    'c70653b18feb5f4c96f5fdb4946d487b721e48386c920c02c0da00c9609ecb9f',
    'b7daf826e9aad3f4b5bb4fa92d7c55bb13386bb678e269015d80fd71804ef9a7',
    '97e96363b4a6c5d5026a2bf7b1ae9037026663e51cbc7a0b292b0251655cf9b6',
    'c60906740086615de8602ece3ca33f2e611f5825c9d51f27f6f2b1baa405a507',
    '5a28ceda9cc300d54d9e2d0b1dc83f174e6e8a9611dd3089acd2c7016b90326c',
    '473e13aa1c9ce21b3d6b985361bd50e2d3eddebae31ab4311f93fb966b267371',
    'a8472809664b9992881b85c809a4659a195ffe14be9ca0a2e5698a30efe7fd48',
    '7af2b698e5b655b804ba1ba10665fd5d12f2e3c87879d8d351bff75b06931b9a',
    '83266b70d93e839a07650b853c9a54727ea3f72b4214e02b6c4833bd76e56a95',
    'ccf871e27d50a813396162bb1a021d8d9a225db9bf14f1efb4037a68e382587b',
    'c66d7146dc3f1a48437d3294bef3322b831aa1fb3d059be95a09f9fcd22e609d',
    '437368b78ce8bc67560245a2961e8dd5e8ae2b68adba7550a5f80c6786f0a9be',
    'd244a14d30f916b41b0a27eca88a37c035e418e790bfdae2a4e842527079b47b',
    '05291341993db1ccfab1df6a5edcb2ea196fdf9a9ecbc57d1ab633f4a546b4f9',
    '34f3964e0e868af49b4e8838956cd1694543ed7bff2bd8f10fddfb1e6eba2c6b',
    '22e49aeddd748ba5694b186f8a868dc092818f6685cbfdf39b4f2c1c0f8af9dc',
    '0dade59114035ab0e1608be3fb783d386416da8907e6d2c1b3fa404c8cd2f8a0',
    'e236ce3eefa38c52c559c8045dbdd163e2246238035e2577994524ee459b830b',
    '921d28606eae5b3932be8e36201c949c0211385b84291156da0b4548469e6e71',
    'a9b9e71c8fe4f077bef8bacb2d54982f0dc1f08e3e3fdc969c412c229bd6d55b',
    'a957e7b7cd141423c5b8975773f9b3826e6a8fadebde8b69e1498580817114d2',
    '714d33368bf17c4403c3978eabd8e3e84a8727c7516ec354d6ccb70c59b69d9c',
    '729470aec74acae6cc3c6a850acf6bff61d52b434ba2eff1ed1982df05351e3a',
    '6955877bb93a1766153ea1ed70896f4bffd31fa08b44626b40c9c2b04ee75ec2',
    '3c76a2291e6856cee98658b128c66f612d563656dbe769ee7fe7b42786d834a9',
    '1834632ee1d2c4ae9eb8bb45d3395bebeaa4d43b32d645df2fbad22d6220f84e',
    'b268b1b92d5acd94575eb45ae244dd9c853285bc2a27df344d1fd3c3646280fa',
    '4a6da541e1568eea9f3b2bc8fe7cc0ec25224dda8e29c5d0222e0c9a38a8d057',
    '13974ec6a61e7714048ab5dcbd705fa5786f790e021ddc79fc6071a63b6ffea6',
    'e8b7e4c4ba9d0658ec7c714f6169879e6dc0a364470986bff2ea418b7821ce9c',
    '8cb12bf5be380af31316e215380c791e2dbe86734749969097faabcffd75bfaa',
    '2c14d855286f460a13c56e96972916028490a0891680535ba032097fa36eb26a',
    '87a44fefe8df023903862d6c71f1ae54cb3330f63c237a17d245e0ff55c68b49',
    '84352af53cc2f5a6c21433ab7d0387549cbd5f3a8b624b49244575dba3c4a0c2',
    'b9e848eea26be64d3ae90bdd21714ceecfc675269f18fafeeee5947d42a49f34',
    'b22d28d86994eb320e565610260c95161056bda2fb4704deac2ed93fefe05bb9',
    'a846ab688003be96849d9b02f9d518d75e550895e5c908c1cf43977e0381a468',
    '6d1f4c55dd061291dabe4149729fcfd6757fd22aaf32eb81c04c25afd2aa0262',
    '4fe903807942f2ef1bb4f8ec211db23097e9ebbd9ffe86cea4c9e9d9c43f11f8',
    'ae43a5e9b42776df50ffcd7c7e08f030a67ded03af8f2be55fc22a39c203fc8f',
    '3e2c9fe52b4a4406248a71faf97aa21c1792528a8eb268734ca93934e42ed88d',
    'ac4953713f80c2570c0cf5d6535cecd2a048525ded537b1566f3710daf30df46',
    '2b10c329bc23c7942336259e3a3080655c620446b9b00cb9e94b47fb18f6354c',
    '5e4072e9eeb3d5ac6f299c6bb99f85a2dc620fca6ca2c823abee550099aabf44',
    '9f94c13836f427c9a3a0297895d44d2fb6ef78643c852ce12f8cec48c2c59dac',
    '27d45e8705f74ba285421f4928cecd4698929cb7907a87bb2412215fcc2565f1',
    'e244a61c23eaa12dd0d4c727036b1f8a4efaf5dc6d8a874d631afd894d7eccfa',
    'a0b9c49087df51bb28c1054e5f4a9d488a68326ceee0fc8c32598f660e21a8de',
    '3911631691c4d92a59763cdb6dccb54bff333b83563e3bca4124b74040f689c2',
    'b843da5b2800e6289fae2087924389279752b4c1ab4b7234d20169ae90ddaea1',
    'f1d5ca2e289f09510d99aec97dda54c5f070d034c6bbb64dd4d4d3312fcbe132',
    'c182f39042e84f542cd4ee32875c8ca9fdc7c888734108b7911d5ce55d3a5306',
    '0088d9ec39b2beeb126df5f8d713466e360d2e89bb7c2a7345dadf99d63e0016',
    '7dc60049c1a62694f002b52753db3bde108d3915bd805bbcad62455c856fe408',
    '502fae77a699d93205cc14fa70a8c0084e2510a1a3cd9c40d15c9b5995170713',
    '19d77a3a87639ab084002515383f3091d8c20096e5536141e0b4c77ebc1d3e97',
    '13149740e07c01a5e8028d3ea5206ca67d4a9dc8e0408baae73d51cd3f4fb186',
    '368611a5977386d6517c7c361f922edd0e71ca168fd026c9d17dc942254169ad',
    'a9990e9eec543a2a4dabf49ffb45130ee72da7df1d3cd4dfae40d8c0e0fb1703',
    'cfed7222a2d292339d5afa262ca0b8c65626406cb97bfd7c90804539c224050c',
    'b88eeb44949767ec1ae14b9983d08f0072116554d85b050e7ee00a25d0b09089',
    'c643e754ec90e7828d9abb15aecc18b51e3c72490f2152bc90b1c5c7feecfb25'];
  next_scopes constant text[] := ARRAY[
    'd600c16f1f7ce1adf923f1e69a99b6788c8981ec5a58bbf02da6c14b70cb4547',
    '2b52b05692f241b71513f6b5a00b646e0345daa0f28a26f8a2d2b73bac48157f',
    '02cd8154718de627cf75db9abfa09ac7df14536ba911f51089d55a8436e6ced6',
    '12f4c425a7fcfe77ca31b9aa04bea513591a0fdfe2e30f4baad06cf3ddd7ee21',
    'b52144b665e6e39b1fb9926a4aa20cf78a6afb022f076801140b6954154ef463',
    '92acdc813a24484574d640255c3757ade9311bbe7e16fa770908bd500a02968d',
    'bc72e04794841be4b189df04b78d0580480e2d5233b354631f39d4a25a3fa96e',
    'c04d66b2226f63874385686dd139b04c43fa0feb088a9cee09ab082886db578c',
    'ba851bbd348b0343fdb56dbe4f11c7c3a8323f51979e4740aaebf50439fd87dd',
    '0a2f15647558d0ae4fc863a5cf2a0481f2a09ba60893d41a9c19f0fbe0052edd',
    '15fc58f7151cf84eb0866ed9c26af0321c49f6e172312ae5c4cc5bd794988997',
    '1abe628030299a4f17eb8b773650f17ddaef445472c9859f9a281eda155ffecb',
    'a1896133ab27e604dd27ca61db784b572635c1c8368134c2f695260d85407747',
    '166c9b577f7589d9e8a6f6af243f7ea1675b2a459e637999a918ef5805d0c499',
    '3fab13e98be0692b8149b5733329c6ffb54e9e2ad9ce06ec85d296e7fac7776f',
    '942171cf3cf26fa8129a3ce3dca9009a5da190b6fadc51c0606b2c85ad5a5943',
    'd2fcfc8771d0ca5a35ee165a8c7c56acfe284ebc14746d59c60bc804e969fe06',
    'a46bf8a172b8528e0498d74e79ded73479df16621594871db6985952daba6051',
    '3b0ff52db351176dcb2f08c8c4287a7f117556e6b3dd6cde781779395be91c23',
    '4cedb028418022a0321b9b7d850995a6ad67e63d587faefb7dbdfbba139dccb9',
    '20883abfe51a271cbf4b165c8284d980a400305ebe38087769fea9acb8e05f53',
    '0563f9d63d95090d416fde4880ae8c1a1a90481ec667e4ad20446bef8ef76e57',
    '6519c36724c653688c1544f36b0138fe9623ba08f8b4e8e24c7c1167d975d27a',
    'ed955a73e0802ce469ed705666fd795af3b5051bba82dcbadd2a9d8d8e7b6dfe',
    '8594978ef4d41bb6f0f661400e7e3a3729b24c3d9a7a4a77380c2060f850040a',
    '977d7aa245d24b205499a51ae8cae80fbcf04ce5001c88507cdc0236a6e93514',
    '15e1eeec094f52e1a11d8285892c94e922436fe728bf732c7d7e418e73a772e9',
    'c56f6bc66897a9b8f25060be3628426767eb9d6e08703cfdf61084f299de63bb',
    'c61f220cff89b3380a31e24b090b9f9d16cc63b3e5c67010550b99a1f7c2a0fe',
    '23c56c94a36f262ccd011fce04b82697783af984dacf1a7fa0aea548f45561a6',
    '04939b509fd60cfc19b351fbead5a9ac8e3c45290b6329cf203d42ae1fbb0d10',
    'bb2ca8e2b71d6499a16babb76afb63c6bccc622b574d8f5fd5f115056d3162ef',
    '31fe99a40ebed92383dda1bbe4de3ba8ddc6633b3c334cb2daa7b53273fa18ef',
    'ac9b7b51fcdd38e1d81404e8ffefe74a10dd7fa0cab37fa3e03120bdf6cad462',
    'dc6258e2c5d6723927b57d95bd1dfc446714dc878c41763c9f4145272be1d03d',
    'bdefb60079cb92d410f47e4b844958cc2d9cab4c84f18edc1cee35a73f17d946',
    'cfdae9cc077ddb1e923996e3c5c5eeb979785548ab7ce406ac91b384dcdf1c30',
    'ed9db597db89a82b86def73ce243e16e1578e85d9777f86a8dc595a1ab307a71',
    'a55d6df2b765be5201fc74340c8bf8ece20180f7ac5125b3d9e7890589d447d9',
    'b7549e4aa40a10e46c7d7b79ee19ff24a8bfa60a92c47e339b3b2b3908a6bd01',
    'ad53b9eaeba5e88f73b3f93e3912680acb16bdffe52b1450d24dee75d87f4fda',
    '28f1d41febd27b9492cb064c4783d2a9079ab98d6d14d3b6f88e00b4cb96a0b7',
    '8047ef8e4a07940c225cbbdc602f62ed66b4069767684d49f267fe3407fe7393',
    '1f9f78391c13073f77f751477c178f7162f38b5130510d82c214153067048e2a',
    'a9ae097fbb7fcea9755f81bd63d898cf9dffccda59bbd6be03e571d7b2bd5ee8',
    '6527452467b5609765a3690b9e44ca8a69602541aab71b98931d26436b5dd017',
    'dd0204bc17f4b46e3fe40dff0242e81230b1ae887053e14fd6cf823385a4e19f',
    '7f5ec8b5728a507be2398380d93681e84bb173d6561ebd777c9118c40e242040',
    'ef8c9c79741f676d006e08232187fb472180dea92dafbe98e538ae922eec0304',
    '7f067319c1d742aba7749f49cdc51824657d6acd0ceb92f58eebf40d6b4393cd',
    '31fd18e6d23f90e03a633ca450098d5cccc5cef79a85fda13c8c9dc8a4f6306b',
    '236b1a05ae5f8794f73498692fe82e05c84e847c041b3641288a92063da6b493',
    '8e171bc5f3f5538099d8d50321f36922f2c04fcda5af2e0fb14140c4c0714923',
    'cc2006d09369866757ce55efda7d3719371dc29668bb6c92e203c96bf1507739',
    'a2be529ffee2c7a5f78a5662c207127b868bee27d0911dbc7de9734d2aca9f48',
    '0cb12ce4b0cb2df97751679da6653010cac0049252a85f7e3c2210a610338c2e',
    '09b6c869daebbe38a9f67f52948ee0ebcced322b184c429406a0a9acf6e5ab67',
    '5ac5de49b0f86342c30a61a0b033c58dd9551d3b6706928bb4be9bd27b6cef5a',
    '5cd8e7bbd048c7b3b313697de499579ef499bf1c8296f6240c94166de945d8a5',
    'e156869327619e8dea664cc9595410a9cf16a4f80cc2e3170cb7bcf3a104bb83',
    '3368bafbbbd10d34cbfc1cab7cf321b85ae517da5c10ea7e82a7b7d9d1cf61a4',
    '5f3ad6385d061f379208ffe98fbde1674cd3559bdbe4780e9bdbaa82005f02fd',
    '0a2ee9889d08ea57b7ea0fa7cfa21c1fe2521b5253b46bb6bde9ec958869c848',
    '6ebeb50c2e60a70dbe5d59570ef63bf1ebfe6bc6e002474072a67e1c003c3eac',
    'c48bdb7316e19960936923638ecedc50970866f90f2699927835e7216f6c4d55',
    '2132cb34d4813e752c15c4a4754362b80b5cc5c006f113ce6d4d3b41555b9dae',
    'c0d145510905b6bf47707b3c6a71d79e15702e2aa2874bf1fd7a70415b60c437',
    'fffe04d988855e7c6ca21ebc069bb47ed7474c33a1395d0a69cf8bffc03dc07e',
    '03451e96200e8f5f76a45fa35496cb78c473c5e5b076b3d9b94f322a106bcd0c',
    '384ec767c5ea64d177f292e18a8fdf9712ded1a2c869fa1aa3211a4a99573aac',
    '8a51e6436e74f0a049094f079084b4c36a8e8e2a23992f931c508ae48ce00591',
    '6c652035cb619b95a165c974c67951129a4137f0db041e47ba196804dd606ac2',
    'd56140f01522fe8f2283dee9a4419aeb68d59b844d68d89b6f851b78f7b9f97b',
    '2dbe3136e5863bbc235d6bf0d8ff7f8d2325f5bb0d95c92f77507b9916ba236f',
    'c7e114cb0f6128f73a8917ceeb51dd6cac069aceb93c9a7cd89959eefdbe98f8'];
  ids text[];
  observed text[];
  signed_jobs bigint; signed_slots bigint; generations bigint;
  provider_sum bigint; target_sum bigint; signed_digest text;
  slot_cap constant integer := 22500;
  verified_receipts constant text := 'bfc7f0c4e87164015553d3d2413eea48d8021ea403be14758df46f0b231024d1';
  verified_provider constant bigint := 534558;
  verified_target constant bigint := 695183;
  scope_pin text;
  batches_pin text;
BEGIN
  PERFORM 1 FROM arena_ops.approved_scopes WHERE purpose LIKE label||'%'
      ORDER BY scope_sha256 FOR UPDATE;
  SELECT encode(sha256(convert_to(string_agg(
      split_part(purpose,' ',4)||':'||split_part(purpose,' ',5)||':'||scope_sha256||':'||
      slot_count::text||':'||max_spend_microusd::text,'|' ORDER BY purpose COLLATE "C"),'UTF8')),'hex')
    INTO scope_pin FROM arena_ops.approved_scopes WHERE purpose LIKE label||'%';
  IF scope_pin IS DISTINCT FROM '63f8306cdf86e6e97eb9df95cd632fa725b9bfb4c13f679993767ec357c1d442'
     OR NOT EXISTS (SELECT FROM arena_ops.approved_scopes WHERE scope_sha256=opening
                    AND enabled AND purpose=label||'EO000 canary' AND slot_count=2 AND max_spend_microusd=45000)
     OR EXISTS (SELECT FROM arena_ops.approved_scopes WHERE purpose LIKE label||'%'
                AND (enabled AND scope_sha256<>ALL(prior_scopes||next_scopes) OR purpose !~ ' EO[0-9]{3} (canary|held)$'))
  THEN RAISE EXCEPTION 'EO approval inventory differs'; END IF;

  IF (SELECT count(*) FROM arena_ops.approved_scopes WHERE scope_sha256=ANY(prior_scopes) AND enabled)<>cardinality(prior_scopes)
     OR (SELECT count(*) FROM arena_ops.approved_scopes WHERE scope_sha256=ANY(next_scopes) AND enabled) NOT IN (0,cardinality(next_scopes))
     OR (SELECT sum(slot_count) FROM arena_ops.approved_scopes WHERE scope_sha256=ANY(next_scopes))<>1350
     OR (SELECT count(*) FROM arena_ops.approved_scopes WHERE purpose LIKE label||'%' AND scope_sha256=ANY(next_scopes))<>cardinality(next_scopes)
  THEN RAISE EXCEPTION 'EO phase differs'; END IF;

  WITH registered AS (
    SELECT b.*,left(b.scenario_ids->>0,5) AS prefix
    FROM public.collection_batches b JOIN public.collection_evaluation_rosters r USING(batch_id)
    WHERE b.scenario_ids->>0 ~ '^EO[0-9]{3}-s1$'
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
  IF batches_pin IS DISTINCT FROM '7e6dbe32302dbffe4202f510b0a9c7e2a09e2d9fca43fd576c305f7a211f6357'
     OR (SELECT count(*) FROM public.collection_batches WHERE scenario_ids->>0 ~ '^EO[0-9]{3}-s1$')<>96
     OR NOT EXISTS (SELECT FROM pg_constraint WHERE conrelid='public.collection_jobs'::regclass
                    AND conname='collection_synthetic_key_scope' AND contype='c' AND convalidated)
     OR NOT EXISTS (SELECT FROM public.collection_selected_slots)
     OR EXISTS (SELECT FROM public.collection_standing_route_slots
                WHERE source_batch=ANY(ids) OR successor_batch=ANY(ids))
  THEN RAISE EXCEPTION 'EO roster or transfer differs'; END IF;

  SELECT array_agg(batch_id) INTO observed FROM public.collection_batches
   WHERE batch_id=ANY(ids) AND left(scenario_ids->>0,5) BETWEEN 'EO000' AND 'EO095';
  IF cardinality(observed) IS DISTINCT FROM 96
     OR (SELECT count(*) FROM arena_ops.priority_audit a JOIN arena_ops.approved_scopes s USING(scope_sha256)
         WHERE s.purpose LIKE label||'%')<>cardinality(prior_scopes)
     OR (SELECT count(DISTINCT scope_sha256) FROM arena_ops.priority_audit a
         JOIN arena_ops.approved_scopes s USING(scope_sha256)
         WHERE scope_sha256=ANY(prior_scopes) AND a.applied AND a.slot_count=s.slot_count
           AND a.changed_count=s.slot_count AND a.action_counts=jsonb_build_object('add',s.slot_count))<>cardinality(prior_scopes)
     OR (SELECT count(*) FROM public.collection_selected_slots WHERE batch_id=ANY(ids))<>570
     OR (SELECT count(*) FROM public.collection_selected_slots j JOIN public.collection_batches b USING(batch_id)
         WHERE j.batch_id=ANY(observed) AND j.work_rank=0 AND j.draw_cap=slot_cap
          AND j.slot BETWEEN 0 AND CASE WHEN left(b.scenario_ids->>0,5)=ANY(ARRAY['EO000','EO001','EO002','EO003','EO004','EO005','EO006','EO007','EO008','EO009','EO010','EO011','EO012','EO013','EO014','EO015','EO016','EO017','EO018','EO019','EO020']) THEN 19 ELSE 1 END)<>570
     OR EXISTS (SELECT FROM unnest(observed) t(bid) WHERE public.collection_evaluation_canary_complete_v1(bid) IS NOT TRUE)
     OR (SELECT count(*) FROM public.collection_jobs WHERE batch_id=ANY(ids))<>570
     OR (SELECT count(*) FROM public.collection_calls JOIN public.collection_jobs USING(job_id) WHERE batch_id=ANY(ids))<>570
     OR (SELECT count(*) FROM public.collection_vault_dispatches JOIN public.collection_jobs USING(job_id) WHERE batch_id=ANY(ids))<>570
     OR (SELECT count(*) FROM public.collection_call_receipts JOIN public.collection_jobs USING(job_id) WHERE batch_id=ANY(ids))<>570
  THEN RAISE EXCEPTION 'EO requires only the approved original activity'; END IF;

    SELECT count(DISTINCT j.job_id),count(DISTINCT (j.batch_id,j.slot)),count(DISTINCT bill.provider_id),
           sum(bill.cost_microusd),sum(j.price_microusd),
           encode(sha256(convert_to(string_agg(encode(sha256(convert_to(d.receipt::text,'UTF8')),'hex'),
                    ',' ORDER BY j.batch_id COLLATE "C",j.slot),'UTF8')),'hex')
      INTO signed_jobs,signed_slots,generations,provider_sum,target_sum,signed_digest
      FROM public.collection_jobs j JOIN public.collection_batches b USING(batch_id)
      JOIN public.collection_calls c USING(job_id)
      JOIN public.collection_vault_dispatches d USING(job_id,request_id)
      JOIN public.collection_call_receipts bill USING(job_id,request_id)
     WHERE j.batch_id=ANY(observed) AND j.slot BETWEEN 0 AND CASE WHEN left(b.scenario_ids->>0,5)=ANY(ARRAY['EO000','EO001','EO002','EO003','EO004','EO005','EO006','EO007','EO008','EO009','EO010','EO011','EO012','EO013','EO014','EO015','EO016','EO017','EO018','EO019','EO020']) THEN 19 ELSE 1 END AND j.attempt=1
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
  IF signed_jobs<>570 OR signed_slots<>570 OR generations<>570
     OR signed_digest IS DISTINCT FROM verified_receipts
     OR provider_sum IS DISTINCT FROM verified_provider OR target_sum IS DISTINCT FROM verified_target
  THEN RAISE EXCEPTION 'EO signed evidence, bill or target differs'; END IF;
  UPDATE arena_ops.approved_scopes SET enabled=true WHERE scope_sha256=ANY(next_scopes) AND NOT enabled;
  IF (SELECT count(*) FROM arena_ops.approved_scopes WHERE purpose LIKE label||'%' AND enabled)<>cardinality(prior_scopes||next_scopes)
  THEN RAISE EXCEPTION 'EO new approval inventory differs'; END IF;
END $release$;
COMMIT;
