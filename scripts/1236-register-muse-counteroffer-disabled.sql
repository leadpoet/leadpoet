-- Muse TC (glimmer-counteroffer-2026-12-26). Register 1320 slots, 132 disabled scopes. No selection or opening.
BEGIN;
SET LOCAL search_path=pg_catalog;
SET LOCAL lock_timeout='5s';
SET LOCAL statement_timeout='60s';
SELECT pg_advisory_xact_lock(hashtextextended('lab-arena-claim-control',0));
SELECT pg_advisory_xact_lock(hashtextextended('collection_refill:finney:71',0));
SELECT pg_advisory_xact_lock(hashtextextended('collection_claim:finney:71',0));

CREATE TEMP TABLE eval_muse_acl ON COMMIT DROP AS
 SELECT nspacl,has_schema_privilege('lab_arena_owner','public','CREATE') AS had_create
 FROM pg_namespace WHERE nspname='public';
GRANT CREATE ON SCHEMA public TO lab_arena_owner;

CREATE TEMP TABLE eval_muse_windows (
  scope_sha256 text PRIMARY KEY CHECK(scope_sha256 ~ '^[0-9a-f]{64}$'),
  batch_id text NOT NULL, purpose text NOT NULL, slot_count integer NOT NULL,
  max_spend_microusd bigint NOT NULL, opening boolean NOT NULL,
  UNIQUE(batch_id,purpose)
) ON COMMIT PRESERVE ROWS;

DO $register$
DECLARE
  source_commit constant text := '935b87c91731c8b27e750722e0e0f2af83da9685';
  terms constant text := 'sha256:1655fcba4ba721aa1559c073e1430853450b1771ebf2dea7c74c5a74c4768df1';
  model_id constant text := 'meta/muse-glimmer-1.5';
  route_id constant text := 'deepinfra/fp4';
  slot_cap constant bigint := 22500;
  caps jsonb; routes jsonb; zero_prices jsonb;
  -- Insert before 1121's final roster. Preserve all other approvals.
  last_pin constant text := quote_literal('pool-cb457c8d89772280eab9f0ba5cba098e49311a2e4903a986f429dfa55715161d');
  raw bytea; doc jsonb; r record; fn regprocedure; expected integer; registered integer;
  names text[] := '{}'; suffix text; scenarios jsonb; models_list jsonb;
  sizes text := ''; depths text := ''; predicates text := '';
  body text; attrs jsonb; patched text; anchor text; revised text;
  before_size constant text := ' WHEN b.batch_id='||last_pin||' THEN total<>20';
  before_depth constant text := ' WHEN b.batch_id='||last_pin||' THEN 1';
BEGIN
  raw := convert_to($pins${"batches":[{"batch":"pool-9c1b95e83fb2728eee4decc259785439f870992657f5feb1d4304ce203a12d35","canary":{"max_spend_microusd":45000,"scope_sha256":"59b07be06f2d9a494e6cd36f77936e340bff5f32c315d9d0e33ce8877c9483a2","slot_count":2,"start":0,"stop":2},"held":{"max_spend_microusd":405000,"scope_sha256":"bd46edf20cd87084ae34c52b75f0aef609aea893d80c96253c1170c91fc6a86e","slot_count":18,"start":2,"stop":20},"model":"meta/muse-glimmer-1.5","prefix":"TC000","repeat":1,"route":"deepinfra/fp4","slots":20},{"batch":"pool-470bfa9c3af1c97d62dd1744714f48bf2c0cd82df1faa9f2f87670307f4df057","canary":{"max_spend_microusd":45000,"scope_sha256":"b4726cf5067b394045c07d8713c00856d3d2240682b827146a2c275b88e8496c","slot_count":2,"start":0,"stop":2},"held":{"max_spend_microusd":405000,"scope_sha256":"25c8f674440f8068138680a3960e9162e0411844d88c2418d110b00be664717b","slot_count":18,"start":2,"stop":20},"model":"meta/muse-glimmer-1.5","prefix":"TC001","repeat":1,"route":"deepinfra/fp4","slots":20},{"batch":"pool-38d765658069ab9b295292b7f722d2dfb95ecce4465fe5b80f6f933bb9bc4801","canary":{"max_spend_microusd":45000,"scope_sha256":"4cceaa197a1b4911c37baf19c348c42115cbf1810a5999cf4f6f8d1aaa661d7e","slot_count":2,"start":0,"stop":2},"held":{"max_spend_microusd":405000,"scope_sha256":"dfc8ebd7eac7596b0e7bf0ad7c75c17c3e5267264003a85597eb2da7d940363a","slot_count":18,"start":2,"stop":20},"model":"meta/muse-glimmer-1.5","prefix":"TC002","repeat":1,"route":"deepinfra/fp4","slots":20},{"batch":"pool-37c1d374a67d8fd2bf52cbf67fd4662b5fb6da11fe003255138c421419b62ff7","canary":{"max_spend_microusd":45000,"scope_sha256":"7b9539a7150fee24f2d54660bb7c92d6ffbbc717834adf954d713bf785054802","slot_count":2,"start":0,"stop":2},"held":{"max_spend_microusd":405000,"scope_sha256":"340326f3c7d22d8692cba5e86d91ed6994f93b7b0f249ea571bcf2c8b21ed48e","slot_count":18,"start":2,"stop":20},"model":"meta/muse-glimmer-1.5","prefix":"TC003","repeat":1,"route":"deepinfra/fp4","slots":20},{"batch":"pool-cf7507e18858076c097a8e9602384123b766b992f8a541e39673eb8deca886f5","canary":{"max_spend_microusd":45000,"scope_sha256":"3f28fe218ec404e106e4353d5535b2e5f8986cb2fad79efc47a665eff4342807","slot_count":2,"start":0,"stop":2},"held":{"max_spend_microusd":405000,"scope_sha256":"e624833e4db22dc7811c312997f41765f2d7f9c241f840046c1083a41451b71b","slot_count":18,"start":2,"stop":20},"model":"meta/muse-glimmer-1.5","prefix":"TC004","repeat":1,"route":"deepinfra/fp4","slots":20},{"batch":"pool-12e951a2fe6f00d41ca8ff9ee60c9598ac7eb8c2c089db3eee2dc5af1b2ad863","canary":{"max_spend_microusd":45000,"scope_sha256":"8612b94d6213413b1f198391938cdcb5af2fa376a88a1b7d1c7daa8518bd8b6e","slot_count":2,"start":0,"stop":2},"held":{"max_spend_microusd":405000,"scope_sha256":"b5274d26a091a5b1b0a529673b6f31c8ac166ccc05b51384e0f4064b2d92602e","slot_count":18,"start":2,"stop":20},"model":"meta/muse-glimmer-1.5","prefix":"TC005","repeat":1,"route":"deepinfra/fp4","slots":20},{"batch":"pool-5f5534c0eb3b318bc91de387c1b8428214cb8365c534e1f0838aaedc547b1e90","canary":{"max_spend_microusd":45000,"scope_sha256":"3bf687adcc23f9dcf5ee6b4fca688f6f395f77ccbbb20d48a4732c85b8597f82","slot_count":2,"start":0,"stop":2},"held":{"max_spend_microusd":405000,"scope_sha256":"9830110c6f47af60a5a7e81fb470788f2d6ae048669a6144db45825705f8d1ae","slot_count":18,"start":2,"stop":20},"model":"meta/muse-glimmer-1.5","prefix":"TC006","repeat":1,"route":"deepinfra/fp4","slots":20},{"batch":"pool-1509d5cf722787ae65440d8f213606235c135b922aa30e6f51baeb27485da01c","canary":{"max_spend_microusd":45000,"scope_sha256":"e141c5cb1730643a6e3d355be7a1c33f8d3db33269e6c150bfb1781cf8b6ec46","slot_count":2,"start":0,"stop":2},"held":{"max_spend_microusd":405000,"scope_sha256":"55e41ab11a726fc0ae5a862d0e7958834d565d49cb92dd9f0508a3549c2ef816","slot_count":18,"start":2,"stop":20},"model":"meta/muse-glimmer-1.5","prefix":"TC007","repeat":1,"route":"deepinfra/fp4","slots":20},{"batch":"pool-7cc7f83746cca7d7e2801827e15435a9e4d493055a51a7d301d67d3aa169e47a","canary":{"max_spend_microusd":45000,"scope_sha256":"023b49204b9806077892fa01e33f0d3b17719d69ad9d34602664acfe51eb0f3f","slot_count":2,"start":0,"stop":2},"held":{"max_spend_microusd":405000,"scope_sha256":"3c8e42afe35b60f247953226a862bd00b82275ad1b40fcdb6bf87befa75c9001","slot_count":18,"start":2,"stop":20},"model":"meta/muse-glimmer-1.5","prefix":"TC008","repeat":1,"route":"deepinfra/fp4","slots":20},{"batch":"pool-4cf1e9f34455ce6dbf096535a254c78ac1483b8b4209d47510ece77cd46df399","canary":{"max_spend_microusd":45000,"scope_sha256":"0d80b6e4b9057a71ba2c0c3c4dd42ccf43af2608b5056d7f6b81c3f46c54ae3c","slot_count":2,"start":0,"stop":2},"held":{"max_spend_microusd":405000,"scope_sha256":"166a685bd0de8306b79b55dcf4b7a88fba556b2224a340d77e8a91495efb9a9e","slot_count":18,"start":2,"stop":20},"model":"meta/muse-glimmer-1.5","prefix":"TC009","repeat":1,"route":"deepinfra/fp4","slots":20},{"batch":"pool-99d479e1d34674ae0895fd85cc2b00868852f4773e8ed990640cf0f037b4526e","canary":{"max_spend_microusd":45000,"scope_sha256":"0cdad3ed9fd3f3576ef7039ef978f4ae8d4c340f885dc07c1cba1d17751276ad","slot_count":2,"start":0,"stop":2},"held":{"max_spend_microusd":405000,"scope_sha256":"46b9ca95ec283943de0bbec5f5e0ae453fddfa1b6770f9e2d276a32135fb142f","slot_count":18,"start":2,"stop":20},"model":"meta/muse-glimmer-1.5","prefix":"TC010","repeat":1,"route":"deepinfra/fp4","slots":20},{"batch":"pool-ade8a08562c60ce1348e0730499dfb3f08b1a5b4bdfbb7b503fc21017c8319e5","canary":{"max_spend_microusd":45000,"scope_sha256":"e5cdb3636bf36597fd4953e29bb2e282fdbe078e3e30ece35b995526af64f7cf","slot_count":2,"start":0,"stop":2},"held":{"max_spend_microusd":405000,"scope_sha256":"7ce7fa305e438b03fde180615f4f820d2cbfe468fc114ee7a02e2e6adeca6e10","slot_count":18,"start":2,"stop":20},"model":"meta/muse-glimmer-1.5","prefix":"TC011","repeat":1,"route":"deepinfra/fp4","slots":20},{"batch":"pool-222e020a0487d83d51b408e3898e5cb6c46762e988bfed76dea49f31c5d230b0","canary":{"max_spend_microusd":45000,"scope_sha256":"1355a95a6c997bfceea990f596045a5e24c7af8d0dbcde57044c16344ccb336d","slot_count":2,"start":0,"stop":2},"held":{"max_spend_microusd":405000,"scope_sha256":"8dbc454be0f336c02620de81c953b699316880336ad86e3939dcc3caf932ca1b","slot_count":18,"start":2,"stop":20},"model":"meta/muse-glimmer-1.5","prefix":"TC012","repeat":1,"route":"deepinfra/fp4","slots":20},{"batch":"pool-da9fbbcf1240818d1505b5feae9c676948f12226f250be58a94818e41b143f00","canary":{"max_spend_microusd":45000,"scope_sha256":"ef957fb9830322fb783645c70cae9b0f6c2c6f9fd44f7b5a69ada3477d04c0d6","slot_count":2,"start":0,"stop":2},"held":{"max_spend_microusd":405000,"scope_sha256":"e6e18c61d73a5976a61a921cb2fe8b0609e94621a0347bc1ca06c1ca09834862","slot_count":18,"start":2,"stop":20},"model":"meta/muse-glimmer-1.5","prefix":"TC013","repeat":1,"route":"deepinfra/fp4","slots":20},{"batch":"pool-716dd7afa0c43342718a32882260c4bae77d53f211f110714ff0afc5174f0e98","canary":{"max_spend_microusd":45000,"scope_sha256":"dcdeb3c1aab1084227bea2bda0b08e2faaecac3d737b09b9866afab71f38dcc5","slot_count":2,"start":0,"stop":2},"held":{"max_spend_microusd":405000,"scope_sha256":"59293323068a4975575b8ab0fb23cb1c89950dfc70aa9a646fd23ddd8caa8121","slot_count":18,"start":2,"stop":20},"model":"meta/muse-glimmer-1.5","prefix":"TC014","repeat":1,"route":"deepinfra/fp4","slots":20},{"batch":"pool-5d9cc43822e0565a30ea056e64dff97b274ffab96bd0315d147f53b7a466c459","canary":{"max_spend_microusd":45000,"scope_sha256":"1834fac3a6f9975dc4f2bbf47c61507845498bb17823e5252d37bd84d7a1cca3","slot_count":2,"start":0,"stop":2},"held":{"max_spend_microusd":405000,"scope_sha256":"f0ca3bb0abc946c58384bd904e1df147526701d377826bdb6883be48bcb9d6b8","slot_count":18,"start":2,"stop":20},"model":"meta/muse-glimmer-1.5","prefix":"TC015","repeat":1,"route":"deepinfra/fp4","slots":20},{"batch":"pool-6c3b124aae04f3add97412981982340ee297d4bc466569443ac28b8a1b762b74","canary":{"max_spend_microusd":45000,"scope_sha256":"c78da43394766ee280c2b672c26a3f591600fe6d5eb881d63d43bb3d4bf90728","slot_count":2,"start":0,"stop":2},"held":{"max_spend_microusd":405000,"scope_sha256":"e9c4dcc802a14c6368eb727ed93f39468e4c1df769e3fb287f1dd43b9cb784a0","slot_count":18,"start":2,"stop":20},"model":"meta/muse-glimmer-1.5","prefix":"TC016","repeat":1,"route":"deepinfra/fp4","slots":20},{"batch":"pool-73ba12eb7627e62b66c8cf472b3bfb026ffec21564f8081825bb6d6113a20c2e","canary":{"max_spend_microusd":45000,"scope_sha256":"3d69deacf702ee578e9fbc743151038d2504d9ab5c59aa51f5edc0ab08f94676","slot_count":2,"start":0,"stop":2},"held":{"max_spend_microusd":405000,"scope_sha256":"2681cc38bcc671843f577aaa047944a935e4ac92ba2923155605f8b1a52dbc04","slot_count":18,"start":2,"stop":20},"model":"meta/muse-glimmer-1.5","prefix":"TC017","repeat":1,"route":"deepinfra/fp4","slots":20},{"batch":"pool-c7dd04f19755a5c3abca1fbb7895e70603caa0c9053215b0100ea9a3a50089b2","canary":{"max_spend_microusd":45000,"scope_sha256":"9dba51d70d2514ac9da346646ce9e48d3103378b0169f5f03b65bfaddce8b887","slot_count":2,"start":0,"stop":2},"held":{"max_spend_microusd":405000,"scope_sha256":"7f64f0a9c4551b8d579bc0985fa9fb03ad877166583a843a587f9e8039e41b4f","slot_count":18,"start":2,"stop":20},"model":"meta/muse-glimmer-1.5","prefix":"TC018","repeat":1,"route":"deepinfra/fp4","slots":20},{"batch":"pool-e6afe5416e8f7a91bbecfe6689c980e8a2ed2337f2de557aa4f97d21641c8c5a","canary":{"max_spend_microusd":45000,"scope_sha256":"9f2319fef336debe097683b550b09874048cbafd5c1a23f12f6c5167a1572f73","slot_count":2,"start":0,"stop":2},"held":{"max_spend_microusd":405000,"scope_sha256":"43e566f94dcca1875279dd6c0c98bc273b38f638a246b042ec341b41117b7d8b","slot_count":18,"start":2,"stop":20},"model":"meta/muse-glimmer-1.5","prefix":"TC019","repeat":1,"route":"deepinfra/fp4","slots":20},{"batch":"pool-dd0d6b5ceeb129d42d8306023ca76434619a1bf10ce812cba71fc9fb459914b9","canary":{"max_spend_microusd":45000,"scope_sha256":"70abff1c901e2299db48b229de2c29f8a223224bc4ec3180bdf546919e33e2ce","slot_count":2,"start":0,"stop":2},"held":{"max_spend_microusd":405000,"scope_sha256":"973d796e1c181d4c29d0aceb255b37f62ab1be2e0a7cfcaa8927eca6617a79cf","slot_count":18,"start":2,"stop":20},"model":"meta/muse-glimmer-1.5","prefix":"TC020","repeat":1,"route":"deepinfra/fp4","slots":20},{"batch":"pool-c5835ba254b0a26836aeb7ae53dc11a07da78b23ebf4f7a5919312c2b96a86cb","canary":{"max_spend_microusd":45000,"scope_sha256":"1dfdc6ea7527e1821c7b60532f034d40f059b7fba6ce6e5304637175c87c62d2","slot_count":2,"start":0,"stop":2},"held":{"max_spend_microusd":405000,"scope_sha256":"58791f881e25a50a6fe8c051b4c470b463cc63db37f0944d5d31c26c7b847af1","slot_count":18,"start":2,"stop":20},"model":"meta/muse-glimmer-1.5","prefix":"TC021","repeat":1,"route":"deepinfra/fp4","slots":20},{"batch":"pool-9fec6cd485bbd4a4a44f3de8f61cb1e5f4fdf6c2aa3096d8a5fad65f727d8fa6","canary":{"max_spend_microusd":45000,"scope_sha256":"253e65c1ad05f7be6eea1937368b67575d462132c04aa22ee3f626dca1ddb804","slot_count":2,"start":0,"stop":2},"held":{"max_spend_microusd":405000,"scope_sha256":"e7276cf03bccb17c0e8025309be0f487f0db171b020174bee7c8abe2ea74c7cd","slot_count":18,"start":2,"stop":20},"model":"meta/muse-glimmer-1.5","prefix":"TC022","repeat":1,"route":"deepinfra/fp4","slots":20},{"batch":"pool-80148c73527985aab140a6d731d074995b0060efbfeb69eb7eb2c2ad88183d88","canary":{"max_spend_microusd":45000,"scope_sha256":"b11e3b5081a526e748541594c22d1481c98f2f59259531a722b286b14d2cf95b","slot_count":2,"start":0,"stop":2},"held":{"max_spend_microusd":405000,"scope_sha256":"3d54b83fd09ca7b0bef42f60d5217156d5b9740c0b33d08e68a4ccb5025b02ea","slot_count":18,"start":2,"stop":20},"model":"meta/muse-glimmer-1.5","prefix":"TC023","repeat":1,"route":"deepinfra/fp4","slots":20},{"batch":"pool-6e181f779223de5460438e5f54341a2e808a5c1155bcd36cdb8119a71af35cdb","canary":{"max_spend_microusd":45000,"scope_sha256":"09e5b0496accf85b67490577df509b61a4d48ca4af378ea3e3e603c5310036e0","slot_count":2,"start":0,"stop":2},"held":{"max_spend_microusd":405000,"scope_sha256":"ef89282148da96c50e224405b19d2c2cc143d5eca1096447bf2a08251451d50b","slot_count":18,"start":2,"stop":20},"model":"meta/muse-glimmer-1.5","prefix":"TC024","repeat":1,"route":"deepinfra/fp4","slots":20},{"batch":"pool-2e25a7a98e25c263c5373320f5d6988a4b9ea118d2f6c76576eeb50839a77ec2","canary":{"max_spend_microusd":45000,"scope_sha256":"9c0b6830eaaa038ebe2b11525ecd23f654b29c0666c957e1075db9e80a1ecb76","slot_count":2,"start":0,"stop":2},"held":{"max_spend_microusd":405000,"scope_sha256":"ee8d279a78ae42d9eaaa73354f65e204bdd74b4ff4ea4e562b2270b5bbae1de2","slot_count":18,"start":2,"stop":20},"model":"meta/muse-glimmer-1.5","prefix":"TC025","repeat":1,"route":"deepinfra/fp4","slots":20},{"batch":"pool-f4d636d38beabac58f427aec3fe27fdc1e16b91985e875a0b44a007788f62a1c","canary":{"max_spend_microusd":45000,"scope_sha256":"64186ca153a51498ea28243476306c60d0041c8ddccdfa69a0b8a7315495e16e","slot_count":2,"start":0,"stop":2},"held":{"max_spend_microusd":405000,"scope_sha256":"7f084c19ad85b3f22bec0ac46c1d91eaa51468c0cc7501e2795405834ec0bb2e","slot_count":18,"start":2,"stop":20},"model":"meta/muse-glimmer-1.5","prefix":"TC026","repeat":1,"route":"deepinfra/fp4","slots":20},{"batch":"pool-43fbb550fdbdbf82e23791ae9ec19f500a38f0f1f22c09380bb9c70fb1e53627","canary":{"max_spend_microusd":45000,"scope_sha256":"10c4b0c58c0db9da88484407c394789f2de46571fda5befde102bd513ea65908","slot_count":2,"start":0,"stop":2},"held":{"max_spend_microusd":405000,"scope_sha256":"d8f7f67c5f07acbb98ce3850a22ad7d0ac737f3636a07d0de4738e9d18cfdda8","slot_count":18,"start":2,"stop":20},"model":"meta/muse-glimmer-1.5","prefix":"TC027","repeat":1,"route":"deepinfra/fp4","slots":20},{"batch":"pool-8e3895ea841830bcc9fd34bba801fd3c2cd69fd4e1e79dde69c138efdfe7ab31","canary":{"max_spend_microusd":45000,"scope_sha256":"1917d607ec98cb2e6319bcf8402a67d9bf7a257f738547e5ebd27b83605ef949","slot_count":2,"start":0,"stop":2},"held":{"max_spend_microusd":405000,"scope_sha256":"b31b19a0d8607f5f91fa2a8411eaf5e644999892d4f310efae948de5bfeb1262","slot_count":18,"start":2,"stop":20},"model":"meta/muse-glimmer-1.5","prefix":"TC028","repeat":1,"route":"deepinfra/fp4","slots":20},{"batch":"pool-7fa3d02346b902bf968b92f9fcc2617f67cc01a780a80866368f06fd4f9d426d","canary":{"max_spend_microusd":45000,"scope_sha256":"c80fefa56dd72139ef6aedafccd187b1c4be39c614d5a3c5fce5db323dccd617","slot_count":2,"start":0,"stop":2},"held":{"max_spend_microusd":405000,"scope_sha256":"8c209dc418a98f6ef92f0e36434bb25f0a59743c4e9e1ce79c755ce191e3c92f","slot_count":18,"start":2,"stop":20},"model":"meta/muse-glimmer-1.5","prefix":"TC029","repeat":1,"route":"deepinfra/fp4","slots":20},{"batch":"pool-c3f392d02dee9fce0c2b2493e92847a426bfde9896ff2625fd65cb573d14fc6a","canary":{"max_spend_microusd":45000,"scope_sha256":"3f9bd1ccbeb9d6757a2fe03684e93020995478704ccb4b15d48a10d9b1970b53","slot_count":2,"start":0,"stop":2},"held":{"max_spend_microusd":405000,"scope_sha256":"f57b38a0d1ffa6ba62335fa5c3caea44dc31b4788c82c0457082c26c9d247b22","slot_count":18,"start":2,"stop":20},"model":"meta/muse-glimmer-1.5","prefix":"TC030","repeat":1,"route":"deepinfra/fp4","slots":20},{"batch":"pool-33f3329cf26a416763c59c629a6fba320b14065e8bae827436020fd54fa782ac","canary":{"max_spend_microusd":45000,"scope_sha256":"339ee9059007129680b84222a1afb2da0e2dfc26bb80b9fa817536d2c4f6c4b4","slot_count":2,"start":0,"stop":2},"held":{"max_spend_microusd":405000,"scope_sha256":"48d05087e16299de987b370ccd04be0064928b03b598b180199319fc26fb9d8a","slot_count":18,"start":2,"stop":20},"model":"meta/muse-glimmer-1.5","prefix":"TC031","repeat":1,"route":"deepinfra/fp4","slots":20},{"batch":"pool-d9201a20f8d53bea601d8882bcc155cf539aa5afdd090151e223c1deaaae0454","canary":{"max_spend_microusd":45000,"scope_sha256":"b81cbb8496196ad263751de321fbed4018a147c35eec92395acf7d922904ff64","slot_count":2,"start":0,"stop":2},"held":{"max_spend_microusd":405000,"scope_sha256":"94aa42a3adb76988d67172e407dd139b155db7e22c0a0b8686304c38c940cd27","slot_count":18,"start":2,"stop":20},"model":"meta/muse-glimmer-1.5","prefix":"TC032","repeat":1,"route":"deepinfra/fp4","slots":20},{"batch":"pool-688dd8234e87e2d340f3a3d8e75b9990f70522cd988f1679bbf130d7f97a616d","canary":{"max_spend_microusd":45000,"scope_sha256":"b3f1effed18bc3bce242b78a63ef8c6690f365be4cac9e4a8832865b86335987","slot_count":2,"start":0,"stop":2},"held":{"max_spend_microusd":405000,"scope_sha256":"799b277ffd52e58e19d5d959f21252dd93a5148909ee7a4ff14903d2a8ea432f","slot_count":18,"start":2,"stop":20},"model":"meta/muse-glimmer-1.5","prefix":"TC033","repeat":1,"route":"deepinfra/fp4","slots":20},{"batch":"pool-6b08c0db721d8e210591b6beb08d8a525415fc15f67fa001d8ba4fa1ca78061f","canary":{"max_spend_microusd":45000,"scope_sha256":"a6dd95f6bfb267e99a2a538812598a3476b39f3c593595d081e3123e2848a319","slot_count":2,"start":0,"stop":2},"held":{"max_spend_microusd":405000,"scope_sha256":"6bf8356681a7b28d04dd0d07a960cb7d6ca71f9fe5355f794dfe77831afb16cc","slot_count":18,"start":2,"stop":20},"model":"meta/muse-glimmer-1.5","prefix":"TC034","repeat":1,"route":"deepinfra/fp4","slots":20},{"batch":"pool-5a93560723b1e7ef9d5e65b7b31bb3c408df119c08c42aa80b771bdc31c457a1","canary":{"max_spend_microusd":45000,"scope_sha256":"3acb3f204cdf0308b2956d0c15c7fe758efa4479d6c65692db3e0122df17cb37","slot_count":2,"start":0,"stop":2},"held":{"max_spend_microusd":405000,"scope_sha256":"a04f8d2ddac192afdde2492d37c261a5e6a4b57b582f7e1b03a2808d4eadc63d","slot_count":18,"start":2,"stop":20},"model":"meta/muse-glimmer-1.5","prefix":"TC035","repeat":1,"route":"deepinfra/fp4","slots":20},{"batch":"pool-2531aad4cf0a187b5862e89bf1c76c3051de3e824cebf2e0f813f9faa4821339","canary":{"max_spend_microusd":45000,"scope_sha256":"4471d4bfcf9dbdf9814901840fada0b83488597343341981743fb14a88eb5ad5","slot_count":2,"start":0,"stop":2},"held":{"max_spend_microusd":405000,"scope_sha256":"3605a7b0ee9c14003561f67787958c01988ce3e2143643dc5c27fd9d4b17a178","slot_count":18,"start":2,"stop":20},"model":"meta/muse-glimmer-1.5","prefix":"TC036","repeat":1,"route":"deepinfra/fp4","slots":20},{"batch":"pool-d6b48df27d6a36e134ad0e4bf0e870569564804e254094721f0fdace6be96170","canary":{"max_spend_microusd":45000,"scope_sha256":"2544366980d7d1d941d70c66be6a5ae0daf4c52ec900a763d644320b8a2517f5","slot_count":2,"start":0,"stop":2},"held":{"max_spend_microusd":405000,"scope_sha256":"2cbb13eaeefdc5b4602f3d5c9bb2ea5c4dc596373e98f5447d03a7e88e0c0ddc","slot_count":18,"start":2,"stop":20},"model":"meta/muse-glimmer-1.5","prefix":"TC037","repeat":1,"route":"deepinfra/fp4","slots":20},{"batch":"pool-9153230c81e03e6883c1dc682ce46a4ef26dbfc6dc880d5dd6e5cfff928cf496","canary":{"max_spend_microusd":45000,"scope_sha256":"f87591836204d7ec6daaf9198f4bac228db4374bd89f0d396849777c3e918426","slot_count":2,"start":0,"stop":2},"held":{"max_spend_microusd":405000,"scope_sha256":"814994486d9f43683c62e78baff14870747757045001f71117838117d29bdb5b","slot_count":18,"start":2,"stop":20},"model":"meta/muse-glimmer-1.5","prefix":"TC038","repeat":1,"route":"deepinfra/fp4","slots":20},{"batch":"pool-35c33475a5f686f6fd11490de047d3942ab01fe02d15ba4173525109e747ec50","canary":{"max_spend_microusd":45000,"scope_sha256":"9ab6196dc950eab9c3a44032986011a7db86490ac235730fb622cdd7af7f1472","slot_count":2,"start":0,"stop":2},"held":{"max_spend_microusd":405000,"scope_sha256":"57039aacdf17f5e7a89c55a797516092ced4d346da3cda4d5b87a06204603dd7","slot_count":18,"start":2,"stop":20},"model":"meta/muse-glimmer-1.5","prefix":"TC039","repeat":1,"route":"deepinfra/fp4","slots":20},{"batch":"pool-35002831acdd307c85182ba06acbb7bb9b90e875aef29a10f6e4a3661b186d08","canary":{"max_spend_microusd":45000,"scope_sha256":"77176ec63a96b7409f07fd76825b6b4bb4f9c3a161a60e0c8e127dc865b03d0b","slot_count":2,"start":0,"stop":2},"held":{"max_spend_microusd":405000,"scope_sha256":"e124ad050f8cefe5d2144f4f7f3d05e9e5455ad6bed040291cdd1e510071ecc4","slot_count":18,"start":2,"stop":20},"model":"meta/muse-glimmer-1.5","prefix":"TC040","repeat":1,"route":"deepinfra/fp4","slots":20},{"batch":"pool-3a60cd27a59dbe97afcc9f812ec37c884a0265accbdcb129a94955d1b77593ea","canary":{"max_spend_microusd":45000,"scope_sha256":"8a8f0a4ed4dbd47aa7e34835e017fe722795ad24207122ac408f57b01ab9b419","slot_count":2,"start":0,"stop":2},"held":{"max_spend_microusd":405000,"scope_sha256":"792ed39e2775cf9913c90b23db38e36e554aea4bc1ed5ed72ebcfd5262612410","slot_count":18,"start":2,"stop":20},"model":"meta/muse-glimmer-1.5","prefix":"TC041","repeat":1,"route":"deepinfra/fp4","slots":20},{"batch":"pool-d078b029aa9cbfa4140b129b819a84ee81ab0c6c7a146fe3e6c09d47b34411a6","canary":{"max_spend_microusd":45000,"scope_sha256":"400a77afbc5876f6dd556ae4ab463c67d6f185a602327b351ce992f5d556ed70","slot_count":2,"start":0,"stop":2},"held":{"max_spend_microusd":405000,"scope_sha256":"d0d0ed50549d1eb034406a956949589c1d11ea63e312cca74a67477302466529","slot_count":18,"start":2,"stop":20},"model":"meta/muse-glimmer-1.5","prefix":"TC042","repeat":1,"route":"deepinfra/fp4","slots":20},{"batch":"pool-5f6d1e372f5d3173391c69838181f168b23a96113c5d3d5189122a71632a17da","canary":{"max_spend_microusd":45000,"scope_sha256":"40268e2d4a65c5d76566774826d9125fb0662738cb037e7138e9e38e66508a79","slot_count":2,"start":0,"stop":2},"held":{"max_spend_microusd":405000,"scope_sha256":"5d4190578c279b7a9437901fca214beef1675cdab57364523990c9ba41f85d3e","slot_count":18,"start":2,"stop":20},"model":"meta/muse-glimmer-1.5","prefix":"TC043","repeat":1,"route":"deepinfra/fp4","slots":20},{"batch":"pool-3eca26744ca5d009ad6a7623b69ffaa71c1dafded28dbb8e5da9bbae8da66f64","canary":{"max_spend_microusd":45000,"scope_sha256":"37d57dd4a86032690db143cabceccd8e2d63cc952794b474a1ea9541d52549d7","slot_count":2,"start":0,"stop":2},"held":{"max_spend_microusd":405000,"scope_sha256":"a0e9a90e25c50a73eec778b20a59702117bcf06557b7773820a15c0e3a20abe0","slot_count":18,"start":2,"stop":20},"model":"meta/muse-glimmer-1.5","prefix":"TC044","repeat":1,"route":"deepinfra/fp4","slots":20},{"batch":"pool-c8fb835b5f00719174a746da0e2d2d8527ee6a94be512bdd9c9f9d020f8158e9","canary":{"max_spend_microusd":45000,"scope_sha256":"1a94989b0b623ad4d5b1527f2f558a242e87d39ab927b198fcc832880e981fad","slot_count":2,"start":0,"stop":2},"held":{"max_spend_microusd":405000,"scope_sha256":"63e3966fdc1aa6122e09976243414e2f7bf33a50823a83565ecf84acf2e825b0","slot_count":18,"start":2,"stop":20},"model":"meta/muse-glimmer-1.5","prefix":"TC045","repeat":1,"route":"deepinfra/fp4","slots":20},{"batch":"pool-92cb43f37a6e692f6ed7b175b2390986db8bd9adb2a834b971e6796f9f9ae5bb","canary":{"max_spend_microusd":45000,"scope_sha256":"cf711a9bec3961390cb3d8032fe54d34d4afb777f413c69c46ef1d0e00d2132e","slot_count":2,"start":0,"stop":2},"held":{"max_spend_microusd":405000,"scope_sha256":"a0869f73b23c12a6172ce823b0593cd4863edc337103d5856f5a3185ba5301cb","slot_count":18,"start":2,"stop":20},"model":"meta/muse-glimmer-1.5","prefix":"TC046","repeat":1,"route":"deepinfra/fp4","slots":20},{"batch":"pool-490de9f14ecd142555c82090117fdf5dfcd96b7ead1324443d0e7be02257250d","canary":{"max_spend_microusd":45000,"scope_sha256":"42ab439530d772d0d16b3c0b41e666e4857a8e818cca07bd31b51d8092638aa4","slot_count":2,"start":0,"stop":2},"held":{"max_spend_microusd":405000,"scope_sha256":"f21341db7d746a643308b3ebbecc61ae3e4a95f3d38c97a4166261a7626f7901","slot_count":18,"start":2,"stop":20},"model":"meta/muse-glimmer-1.5","prefix":"TC047","repeat":1,"route":"deepinfra/fp4","slots":20},{"batch":"pool-1672376663f6abdebfbbc3aaa3c635a99531afc012f2b52ccd183431e8b71c7b","canary":{"max_spend_microusd":45000,"scope_sha256":"fb87df2a0ace5f7d9fae25050102bd71a1bf681d682cfb0fbdd3941961f0ee09","slot_count":2,"start":0,"stop":2},"held":{"max_spend_microusd":405000,"scope_sha256":"38d46612f889a2bf904c70d2a1116c8fb0abb675da63c21cb0136474ec904273","slot_count":18,"start":2,"stop":20},"model":"meta/muse-glimmer-1.5","prefix":"TC048","repeat":1,"route":"deepinfra/fp4","slots":20},{"batch":"pool-15390f7f21f062077b22e4ac45d7d5d13ec8e5b9ddfa9697aeda3dbd501fa470","canary":{"max_spend_microusd":45000,"scope_sha256":"430c6f4ad59a695e2b1b50a8e3b4b9f44f50d2c5b78ca38279274ca44b8a940d","slot_count":2,"start":0,"stop":2},"held":{"max_spend_microusd":405000,"scope_sha256":"96a74b9bdc928189dc11bf443ab7f1eb33147258e14e54726c12c5ca7955fd5b","slot_count":18,"start":2,"stop":20},"model":"meta/muse-glimmer-1.5","prefix":"TC049","repeat":1,"route":"deepinfra/fp4","slots":20},{"batch":"pool-5199694d56c5a4006293c824e54c76ea7a9eb6e533b11795bd945cb1db87aedc","canary":{"max_spend_microusd":45000,"scope_sha256":"3bd72c47c0d3f47ce7e35ddb778978d56f740570750e49d1536fc40ffe9a2b0f","slot_count":2,"start":0,"stop":2},"held":{"max_spend_microusd":405000,"scope_sha256":"f141f67468dcb103ba97201d01600add512411eabc839056c5def90501f6c42f","slot_count":18,"start":2,"stop":20},"model":"meta/muse-glimmer-1.5","prefix":"TC050","repeat":1,"route":"deepinfra/fp4","slots":20},{"batch":"pool-5543af34472c41a80abe694641ee42c0d81012981522dcfff7bd19a12ed8937b","canary":{"max_spend_microusd":45000,"scope_sha256":"6a057e0f17118d5f3defd801e45f6b6ed0936b40565b0f45349f6cc6cef5426d","slot_count":2,"start":0,"stop":2},"held":{"max_spend_microusd":405000,"scope_sha256":"abb9570bb8c3d31ad88e507caef9323c754bfa0eda099d65e6c8168f1ef97dfa","slot_count":18,"start":2,"stop":20},"model":"meta/muse-glimmer-1.5","prefix":"TC051","repeat":1,"route":"deepinfra/fp4","slots":20},{"batch":"pool-42656dd0668109281a4ba5f4a5de5ef99a6c3fab7ec2eb4cd852f5f4ec533aff","canary":{"max_spend_microusd":45000,"scope_sha256":"f3ac3c4530b174ebc5e56ac05480c9815cb5e58e17fc9f2e57277699ac990506","slot_count":2,"start":0,"stop":2},"held":{"max_spend_microusd":405000,"scope_sha256":"1129e6cb6c13e1666998a402a234365d73cf7c8b77bd130ae75b5655478ebc62","slot_count":18,"start":2,"stop":20},"model":"meta/muse-glimmer-1.5","prefix":"TC052","repeat":1,"route":"deepinfra/fp4","slots":20},{"batch":"pool-a1859079a0c4db655e78e64c4e175a385212b1b92a63dbdde4d6064369a1dcda","canary":{"max_spend_microusd":45000,"scope_sha256":"4cab3abd20cb54446b4f8bcff6f9b6df26d25b5abaff78e2882ebed96ca59b11","slot_count":2,"start":0,"stop":2},"held":{"max_spend_microusd":405000,"scope_sha256":"d777c5c616febe4909f0d2b03094f903ca87c96765e1acfeb05a761d6fc7b40b","slot_count":18,"start":2,"stop":20},"model":"meta/muse-glimmer-1.5","prefix":"TC053","repeat":1,"route":"deepinfra/fp4","slots":20},{"batch":"pool-905ebe999a94d1a7903694874014ec843c5984497f976a0c6e43d78be09c076b","canary":{"max_spend_microusd":45000,"scope_sha256":"bff8309fa533c5241e57cb8cd252b9348d3b34499f368629761cbbd3b3afb193","slot_count":2,"start":0,"stop":2},"held":{"max_spend_microusd":405000,"scope_sha256":"8abd531d5b80ad5c2e86e6278bc470dc22d29324b4ab416244ffba535b60c448","slot_count":18,"start":2,"stop":20},"model":"meta/muse-glimmer-1.5","prefix":"TC054","repeat":1,"route":"deepinfra/fp4","slots":20},{"batch":"pool-e1cc37ff77505ce7d075d51530301ccdc74e73c2f1ab26d40fc458be8a62a3ae","canary":{"max_spend_microusd":45000,"scope_sha256":"f75a5e43a810148482a309fa1b99aab0b1169f02c25b6bb8242c60bdf2b2bdae","slot_count":2,"start":0,"stop":2},"held":{"max_spend_microusd":405000,"scope_sha256":"dda32683c7eacc4e3e5eb033ab42a4a8c6fd165383dd17704a5ee09277553e79","slot_count":18,"start":2,"stop":20},"model":"meta/muse-glimmer-1.5","prefix":"TC055","repeat":1,"route":"deepinfra/fp4","slots":20},{"batch":"pool-42e7f3aca03be051c8968e2368423d0f3e24c7f37ff4c7ffd341c9c33eb760a2","canary":{"max_spend_microusd":45000,"scope_sha256":"6ab49b189544c22a9db8652cf6baec7614b228ae9e4c69b0438d6683a96a44da","slot_count":2,"start":0,"stop":2},"held":{"max_spend_microusd":405000,"scope_sha256":"5cc3dba50d4cd15416aea9689726f8230d276c70d8333b3f01dc5ca2c67b6237","slot_count":18,"start":2,"stop":20},"model":"meta/muse-glimmer-1.5","prefix":"TC056","repeat":1,"route":"deepinfra/fp4","slots":20},{"batch":"pool-fa3eac3de745f28a67b396f4ad8877c90f316537bff4af59ee34034dfec3bb15","canary":{"max_spend_microusd":45000,"scope_sha256":"99ab7ddf295dbba991914fbe45c4979f5d8bb49c055bfaccf076c72cd86c2288","slot_count":2,"start":0,"stop":2},"held":{"max_spend_microusd":405000,"scope_sha256":"72badd74d7e8fe1845d93a154d193fa4b094f6142537a27739aff237026af026","slot_count":18,"start":2,"stop":20},"model":"meta/muse-glimmer-1.5","prefix":"TC057","repeat":1,"route":"deepinfra/fp4","slots":20},{"batch":"pool-d9e948486d3ae2628a53d9fd82a2d56a46fedabe860a50f4d8adc6d58925810a","canary":{"max_spend_microusd":45000,"scope_sha256":"fb40bfd428ab105aa3530432711c476dfa67289b6a1aaea5d7d2f7cd2d8e84d5","slot_count":2,"start":0,"stop":2},"held":{"max_spend_microusd":405000,"scope_sha256":"0506a0b5fc040c1e46221eda42f1a64e793c9eb53ac3fe836bef56e97200c498","slot_count":18,"start":2,"stop":20},"model":"meta/muse-glimmer-1.5","prefix":"TC058","repeat":1,"route":"deepinfra/fp4","slots":20},{"batch":"pool-879ff08fa1fa7c062a06cc9511c9fba85c1f4695102e1f3fc757b052aec87855","canary":{"max_spend_microusd":45000,"scope_sha256":"b166b4775a1244567c88cd49b44eb17d450feb5d853f5eb521f6d46044e53da4","slot_count":2,"start":0,"stop":2},"held":{"max_spend_microusd":405000,"scope_sha256":"446fae68712e7721ae0957dafc634a0cebb5fdbd5249b8827a6e7084b7698f82","slot_count":18,"start":2,"stop":20},"model":"meta/muse-glimmer-1.5","prefix":"TC059","repeat":1,"route":"deepinfra/fp4","slots":20},{"batch":"pool-fd02ae88bc92912a2dda0a65803c3fcfa4aad52efd9d02daf1af796ec4125be5","canary":{"max_spend_microusd":45000,"scope_sha256":"19e65f40aca052d79ad50764a8b4a013596e73944f3801927f328fa4f82ed8ef","slot_count":2,"start":0,"stop":2},"held":{"max_spend_microusd":405000,"scope_sha256":"cd4075bb724f85be08089bc07dfc4655e6c2945a7ccecab0eb399b292ea5e4b0","slot_count":18,"start":2,"stop":20},"model":"meta/muse-glimmer-1.5","prefix":"TC060","repeat":1,"route":"deepinfra/fp4","slots":20},{"batch":"pool-cc9dbe764dc345f119f361287f19f421a687407c2d57279b5e7815714b22d79d","canary":{"max_spend_microusd":45000,"scope_sha256":"7091f6e6204b2d111c44084e4305cb290052fbbc7ee45508ea624bea662a8832","slot_count":2,"start":0,"stop":2},"held":{"max_spend_microusd":405000,"scope_sha256":"36286f0f8bb6c83d726985d1b8b0c8d00ed1d37efe04fdbc562db3598b086c43","slot_count":18,"start":2,"stop":20},"model":"meta/muse-glimmer-1.5","prefix":"TC061","repeat":1,"route":"deepinfra/fp4","slots":20},{"batch":"pool-3d829c4c393bf217b2284ddd4b9dd56eea5d4ac406533c62d0c59b68e131636d","canary":{"max_spend_microusd":45000,"scope_sha256":"b5027c1b9d02f184ae16e8781de73cf6510703130c043f2a7742a649d7263148","slot_count":2,"start":0,"stop":2},"held":{"max_spend_microusd":405000,"scope_sha256":"9742a41fed40bb2297c269fbadd10f169b531524974ba070add0268e2972a236","slot_count":18,"start":2,"stop":20},"model":"meta/muse-glimmer-1.5","prefix":"TC062","repeat":1,"route":"deepinfra/fp4","slots":20},{"batch":"pool-ce7b096851383e12a9de4db77c93f0f07ce9eda5680d4e291539f89455c3a6aa","canary":{"max_spend_microusd":45000,"scope_sha256":"155d04905029fcd3caf14df3dcc0523f3aab4ddc27ec3c502bc55b46dd4c4bf8","slot_count":2,"start":0,"stop":2},"held":{"max_spend_microusd":405000,"scope_sha256":"a53d5d62afb2405f6701bf9bd122b30aeee31616a7bb2673bacfba5580acacba","slot_count":18,"start":2,"stop":20},"model":"meta/muse-glimmer-1.5","prefix":"TC063","repeat":1,"route":"deepinfra/fp4","slots":20},{"batch":"pool-237bdd01d7787a1fd95d7f2f382ed30bc82c93f3ed50ead240558a2ae9b96b51","canary":{"max_spend_microusd":45000,"scope_sha256":"04b234861cb0512dd1f68e6bc8d35c6d087e87405ea7b632d62304ad99b9f608","slot_count":2,"start":0,"stop":2},"held":{"max_spend_microusd":405000,"scope_sha256":"31f1b8b56fdcbc3c331bd2bae5087ad0f85a379123a1583188bb7c4fc6180607","slot_count":18,"start":2,"stop":20},"model":"meta/muse-glimmer-1.5","prefix":"TC064","repeat":1,"route":"deepinfra/fp4","slots":20},{"batch":"pool-15e77d5941920b2cf94b68af8984dbe5fcffc4458792680e60c1e89e8cccf071","canary":{"max_spend_microusd":45000,"scope_sha256":"dda8373d63c95e35a3c741059508e522710f95ee2886e6320d16b8b908f2001c","slot_count":2,"start":0,"stop":2},"held":{"max_spend_microusd":405000,"scope_sha256":"fe6f93d020696ea38fca51095c8e651fd6c244cd4d03d107f692358b40158e3a","slot_count":18,"start":2,"stop":20},"model":"meta/muse-glimmer-1.5","prefix":"TC065","repeat":1,"route":"deepinfra/fp4","slots":20}],"card":"glimmer-counteroffer-2026-12-26","manifest":"d412bafff977fc5553ca786df850f6abe68a859f3881cbd4e813517fbaacd307","roster":"346837fe0c85a717825a4a69476f68af9bdde5cde258468aa8db5dfbad67b1ac","source":"935b87c91731c8b27e750722e0e0f2af83da9685","status":"review_only","stem":"TC"}$pins$,'UTF8');
  IF encode(sha256(raw),'hex') IS DISTINCT FROM 'a825cea4f0787ac45cb20c21c9487dee60a828a0da345dac339e6795c2994793'
  THEN RAISE EXCEPTION 'Muse registration digest mismatch'; END IF;
  doc := convert_from(raw,'UTF8')::jsonb;
  IF doc->>'card' IS DISTINCT FROM 'glimmer-counteroffer-2026-12-26' OR doc->>'status' IS DISTINCT FROM 'review_only'
     OR doc->>'source' IS DISTINCT FROM source_commit OR doc->>'stem' IS DISTINCT FROM 'TC'
     OR jsonb_array_length(doc->'batches') IS DISTINCT FROM 66
  THEN RAISE EXCEPTION 'Muse registration differs'; END IF;
  IF NOT EXISTS (SELECT FROM public.collection_selected_slots)
     OR NOT EXISTS (SELECT FROM pg_proc p
       WHERE p.oid='arena_ops.prioritize_registered_draws(text,boolean)'::regprocedure
       AND encode(sha256(convert_to(p.prosrc,'UTF8')),'hex')='b6ed7e317025b210df07acc94c44ffdd52d2e2d29a00906c808a983ca48dd936')
  THEN RAISE EXCEPTION 'Muse TC requires existing selections and spare priority 1122'; END IF;

  -- Preserve the preceding windows regardless of which have since been released.
  IF (SELECT count(*) FROM arena_ops.approved_scopes
       WHERE purpose LIKE 'Precedence pair (precedence-pairs-2026-12-25) %')<>36
     OR (SELECT count(*) FROM arena_ops.approved_scopes
       WHERE purpose LIKE 'Partner binding (partner-binding-2026-12-25) %')<>50
     OR (SELECT count(*) FROM arena_ops.approved_scopes
       WHERE purpose LIKE 'Withheld facts (base-skill-withheld-facts-2026-12-19) %')<>2
     OR (SELECT count(*) FROM arena_ops.approved_scopes
       WHERE purpose LIKE 'Email 750 (email-regeneration-2026-12-24) %')<>40
     OR (SELECT count(*) FROM arena_ops.approved_scopes
       WHERE purpose LIKE 'factory: mini-sales-source-check-2026-12-24 %')<>2
     OR (SELECT count(*) FROM arena_ops.approved_scopes
       WHERE purpose LIKE 'factory: mini-sales-policy-split-2026-12-24 %')<>2
     OR (SELECT count(*) FROM arena_ops.approved_scopes
       WHERE purpose LIKE 'Promise proof (promise-proof-2026-12-24) %')<>78
     OR (SELECT count(*) FROM arena_ops.approved_scopes
       WHERE purpose LIKE 'factory: mini-factory-wording-2026-12-23 %')<>8
  THEN RAISE EXCEPTION 'Muse TC missing predecessor inventory'; END IF;

  FOR r IN
    SELECT v.*,line.i FROM jsonb_array_elements(doc->'batches') WITH ORDINALITY AS line(item,i)
    CROSS JOIN LATERAL jsonb_to_record(item) AS v(
      batch text,prefix text,model text,route text,repeat integer,slots integer,canary jsonb,held jsonb)
    ORDER BY line.i
  LOOP
    caps := jsonb_build_object(model_id,slot_cap);
    routes := jsonb_build_object(model_id,route_id);
    zero_prices := jsonb_build_object(model_id,0);
    IF r.batch IS NULL OR r.batch !~ '^pool-[0-9a-f]{64}$'
       OR (r.prefix,r.model,r.route,r.repeat) IS DISTINCT FROM (
           'TC'||lpad((r.i-1)::text,3,'0'),model_id,route_id,1)
       OR r.slots IS NULL OR r.slots NOT BETWEEN 2 AND 20
    THEN RAISE EXCEPTION 'Muse TC invalid block %',r.i; END IF;
    INSERT INTO pg_temp.eval_muse_windows
      SELECT w.x->>'scope_sha256',r.batch,format('Muse TC (glimmer-counteroffer-2026-12-26) %s %s',r.prefix,w.part),
             w.n,slot_cap*w.n,false
      FROM (VALUES (r.canary,'canary',0,2),(r.held,'held',2,r.slots-2)) AS w(x,part,first_slot,n)
      WHERE w.n>0 AND w.x @> jsonb_build_object('start',w.first_slot,'stop',w.first_slot+w.n,
                                      'slot_count',w.n,'max_spend_microusd',slot_cap*w.n);
    names := array_append(names,r.batch);
    SELECT jsonb_agg(r.prefix||'-s'||i::text ORDER BY i),jsonb_agg(model_id ORDER BY i)
      INTO scenarios,models_list FROM generate_series(1,r.slots) AS slots(i);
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
    ) THEN RAISE EXCEPTION 'Muse TC native roster differs for %',r.prefix; END IF;

    sizes := sizes || format(' WHEN b.batch_id=%L THEN total<>%s',r.batch,r.slots);
    depths := depths || format(' WHEN b.batch_id=%L THEN 1',r.batch);
    predicates := predicates || format($check$
      OR (batch_id=%L AND slot BETWEEN 0 AND %s AND model=%L AND mode='live' AND attempt=1
          AND scenario_id=%L||(slot+1)::text AND budget_microusd=%s
          AND deepline_key_id IS NULL AND reward_rate_bps IS NOT DISTINCT FROM 13000)$check$,
          r.batch,r.slots-1,model_id,r.prefix||'-s',slot_cap);
  END LOOP;

  IF cardinality(names)<>66 OR (SELECT count(DISTINCT v) FROM unnest(names) v)<>66
     OR (SELECT count(*) FROM pg_temp.eval_muse_windows)<>132
     OR (SELECT sum(slot_count) FROM pg_temp.eval_muse_windows)<>1320
     OR (SELECT sum(max_spend_microusd) FROM pg_temp.eval_muse_windows)<>29700000
     OR (SELECT sum(slot_count*((max_spend_microusd/slot_count*13000+9999)/10000))
           FROM pg_temp.eval_muse_windows)<>38610000
     OR EXISTS (SELECT FROM public.collection_selected_slots WHERE batch_id=ANY(names))
     OR EXISTS (SELECT FROM public.collection_jobs WHERE batch_id=ANY(names))
     OR EXISTS (SELECT FROM public.collection_standing_route_slots
                 WHERE source_batch=ANY(names) OR successor_batch=ANY(names))
     OR EXISTS (SELECT FROM arena_ops.priority_audit JOIN pg_temp.eval_muse_windows USING(scope_sha256))
  THEN RAISE EXCEPTION 'Muse TC inventory or prior activity differs'; END IF;

  -- Refuse a second registration of the same scenario prefix under another manifest.
  IF EXISTS (SELECT FROM public.collection_batches b WHERE b.batch_id<>ALL(names)
              AND (b.scenario_ids->>0) =ANY(ARRAY(SELECT 'TC'||lpad(n::text,3,'0')||'-s1' FROM generate_series(0,65) n)))
  THEN RAISE EXCEPTION 'Muse TC conflicting scenario identity'; END IF;

  INSERT INTO arena_ops.approved_scopes(scope_sha256,purpose,slot_count,max_spend_microusd,enabled)
    SELECT scope_sha256,purpose,slot_count,max_spend_microusd,false FROM pg_temp.eval_muse_windows
    ON CONFLICT (scope_sha256) DO NOTHING;
  IF EXISTS (
    SELECT FROM pg_temp.eval_muse_windows w LEFT JOIN arena_ops.approved_scopes a USING(scope_sha256)
     WHERE (a.purpose,a.slot_count,a.max_spend_microusd)
           IS DISTINCT FROM (w.purpose,w.slot_count,w.max_spend_microusd)
        OR (a.enabled)
  ) OR (SELECT count(*) FROM arena_ops.approved_scopes WHERE purpose LIKE 'Muse TC (glimmer-counteroffer-2026-12-26) %')<>132
    OR (SELECT count(*) FROM arena_ops.approved_scopes a JOIN pg_temp.eval_muse_windows w USING(scope_sha256)
         WHERE a.enabled)<>0
  THEN RAISE EXCEPTION 'Muse TC conflict'; END IF;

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

    -- Add only these roster literals. Preserve the existing guards and all
    -- procedure attributes, including the security definer and execute ACL.
    IF fn IN ('public.collection_evaluation_job_guard_v1()'::regprocedure,
      'public.collection_consume_evaluation_request_v1(uuid,text,text,text,text,text,text,text,bigint,uuid,text,text,text,text)'::regprocedure)
    THEN
      anchor := before_size;
      revised := sizes||before_size;
      patched := CASE WHEN strpos(body,revised)>0 THEN body ELSE replace(body,anchor,revised) END;
      IF cardinality(string_to_array(patched,revised))<>2
      THEN RAISE EXCEPTION 'Muse TC unexpected size guard'; END IF;
      IF expected=2 THEN
        anchor := before_depth||' ';
        revised := depths||anchor;
        IF strpos(patched,revised)=0 THEN patched := replace(patched,anchor,revised); END IF;
        IF cardinality(string_to_array(patched,revised))<>2
        THEN RAISE EXCEPTION 'Muse TC unexpected depth guard'; END IF;
      END IF;
    ELSE
      anchor := last_pin; revised := suffix||','||last_pin;
      IF cardinality(string_to_array(body,anchor))<>expected+1
      THEN RAISE EXCEPTION 'Muse TC admission predecessor differs in %',fn; END IF;
      IF strpos(body,revised)>0 THEN patched:=body;
      ELSE patched:=replace(body,anchor,revised); END IF;
      IF cardinality(string_to_array(patched,revised))<>expected+1
      THEN RAISE EXCEPTION 'Muse TC partial admission in %',fn; END IF;
    END IF;
    IF EXISTS (
      SELECT FROM unnest(names) WITH ORDINALITY t(v,i)
       WHERE cardinality(string_to_array(patched,v))<>1+expected
          OR (patched<>body AND strpos(body,v)>0)
    )
    THEN RAISE EXCEPTION 'Muse TC partial or duplicate roster in %',fn; END IF;
    IF patched<>body THEN EXECUTE patched; END IF;
    IF (SELECT to_jsonb(p)-'prosrc' FROM pg_proc p WHERE p.oid=fn) IS DISTINCT FROM attrs
       OR pg_get_functiondef(fn) IS DISTINCT FROM patched
    THEN RAISE EXCEPTION 'Muse TC evaluation function attributes changed in %',fn; END IF;
  END LOOP;

  IF EXISTS (SELECT FROM unnest(names) v WHERE strpos(pg_get_functiondef(
     'public.collection_consume_evaluation_request_v2(uuid,text,text,text,text,text,text,text,bigint,uuid,text,text,text)'::regprocedure),v)>0)
  THEN RAISE EXCEPTION 'Muse TC unexpected v2 admission'; END IF;

  SELECT pg_get_expr(conbin,conrelid) INTO STRICT body FROM pg_constraint
   WHERE conrelid='public.collection_jobs'::regclass
     AND conname='collection_synthetic_key_scope' AND contype='c';
  SELECT count(*) INTO registered FROM unnest(names) v WHERE strpos(body,v)>0;
  IF registered NOT IN (0,cardinality(names))
  THEN RAISE EXCEPTION 'partial Muse TC synthetic-key registration'; END IF;
  IF registered=0 THEN
    ALTER TABLE public.collection_jobs DROP CONSTRAINT collection_synthetic_key_scope;
    EXECUTE format('ALTER TABLE public.collection_jobs ADD CONSTRAINT collection_synthetic_key_scope CHECK ((%s)%s) NOT VALID',
                   body,predicates);
  END IF;
  SELECT pg_get_expr(conbin,conrelid) INTO STRICT body FROM pg_constraint
   WHERE conrelid='public.collection_jobs'::regclass
     AND conname='collection_synthetic_key_scope' AND contype='c';
  IF EXISTS (SELECT FROM unnest(names) v WHERE cardinality(string_to_array(body,v))<>2)
  THEN RAISE EXCEPTION 'Muse TC synthetic-key registration is partial or duplicated'; END IF;
END $register$;

DO $restore_acl$
DECLARE state record;
BEGIN
 SELECT * INTO STRICT state FROM eval_muse_acl;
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
SELECT pg_advisory_xact_lock(hashtextextended('collection_refill:finney:71',0));
SELECT pg_advisory_xact_lock(hashtextextended('collection_claim:finney:71',0));

DO $release$
DECLARE
  batches text[];
BEGIN
  SELECT array_agg(DISTINCT batch_id) INTO batches FROM pg_temp.eval_muse_windows;
  PERFORM 1 FROM arena_ops.approved_scopes a JOIN pg_temp.eval_muse_windows w USING(scope_sha256)
    ORDER BY a.scope_sha256 FOR UPDATE OF a;
  IF NOT EXISTS (SELECT FROM pg_constraint WHERE conrelid='public.collection_jobs'::regclass
                  AND conname='collection_synthetic_key_scope' AND contype='c' AND convalidated)
     OR NOT EXISTS (SELECT FROM public.collection_selected_slots)
     OR EXISTS (SELECT FROM public.collection_selected_slots WHERE batch_id=ANY(batches))
     OR EXISTS (SELECT FROM public.collection_jobs WHERE batch_id=ANY(batches))
     OR EXISTS (SELECT FROM public.collection_standing_route_slots
                 WHERE source_batch=ANY(batches) OR successor_batch=ANY(batches))
     OR EXISTS (SELECT FROM arena_ops.priority_audit JOIN pg_temp.eval_muse_windows USING(scope_sha256))
     OR (SELECT count(*) FROM public.collection_evaluation_rosters JOIN public.collection_batches USING(batch_id)
          WHERE batch_id=ANY(batches))<>66
     OR (SELECT count(*) FROM arena_ops.approved_scopes WHERE purpose LIKE 'Muse TC (glimmer-counteroffer-2026-12-26) %')<>132
     OR (SELECT count(*) FROM arena_ops.approved_scopes a JOIN pg_temp.eval_muse_windows w USING(scope_sha256)
          WHERE a.enabled)<>0
     OR EXISTS (
       SELECT FROM pg_temp.eval_muse_windows w LEFT JOIN arena_ops.approved_scopes a USING(scope_sha256)
        WHERE (a.purpose,a.slot_count,a.max_spend_microusd)
              IS DISTINCT FROM (w.purpose,w.slot_count,w.max_spend_microusd)
           OR (a.enabled)
     )
  THEN RAISE EXCEPTION 'Muse TC opening drift or prior activity'; END IF;

END $release$;
DROP TABLE pg_temp.eval_muse_windows;
COMMIT;
