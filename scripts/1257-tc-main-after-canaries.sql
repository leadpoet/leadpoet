-- Poet 909. Only the 1,080 TC006 to TC065 remainders, slots 2 through 19.
-- Require 240 verified originals. Transport proof 405eb8ab8e20c41a5eb3c2e3924722f65b896bdf8c8760db922a26fd6a027dc4
-- Keep the reviewed main release, full preflight, frozen inputs, live reader checks
-- and current funding requirements. Each window needs separate operator selection.
-- No selection, lease, retry, funding change, training authorization or transfer here.
-- Review a825cea4f0787ac45cb20c21c9487dee60a828a0da345dac339e6795c2994793
-- Private roster 346837fe0c85a717825a4a69476f68af9bdde5cde258468aa8db5dfbad67b1ac
-- Intake 6a5dcaf240b13bce82f7579adff4d3e985aa2dd9f82efabfe119aa1fdb847647
-- Disabled registration 1236 SHA256 02c405d9ba2128280bfb790b9dcae0f1effd191db19c2c5cf5a501e49b00d99c
BEGIN;
SET LOCAL search_path=pg_catalog;
SET LOCAL lock_timeout='5s';
SET LOCAL statement_timeout='60s';
SELECT pg_advisory_xact_lock(hashtextextended('lab-arena-claim-control',0));
SELECT pg_advisory_xact_lock(hashtextextended('collection_refill:finney:71',0));
SELECT pg_advisory_xact_lock(hashtextextended('collection_claim:finney:71',0));

DO $release$
DECLARE
  label constant text := 'Muse TC (glimmer-counteroffer-2026-12-26) ';
  original constant text := '935b87c91731c8b27e750722e0e0f2af83da9685';
  first_batch constant text := 'pool-9c1b95e83fb2728eee4decc259785439f870992657f5feb1d4304ce203a12d35';
  opening constant text := '59b07be06f2d9a494e6cd36f77936e340bff5f32c315d9d0e33ce8877c9483a2';
  model_id constant text := 'meta/muse-glimmer-1.5';
  caps constant jsonb := jsonb_build_object(model_id,22500);
  prior_scopes constant text[] := ARRAY[
    '59b07be06f2d9a494e6cd36f77936e340bff5f32c315d9d0e33ce8877c9483a2',
    'bd46edf20cd87084ae34c52b75f0aef609aea893d80c96253c1170c91fc6a86e',
    'b4726cf5067b394045c07d8713c00856d3d2240682b827146a2c275b88e8496c',
    '25c8f674440f8068138680a3960e9162e0411844d88c2418d110b00be664717b',
    '4cceaa197a1b4911c37baf19c348c42115cbf1810a5999cf4f6f8d1aaa661d7e',
    'dfc8ebd7eac7596b0e7bf0ad7c75c17c3e5267264003a85597eb2da7d940363a',
    '7b9539a7150fee24f2d54660bb7c92d6ffbbc717834adf954d713bf785054802',
    '340326f3c7d22d8692cba5e86d91ed6994f93b7b0f249ea571bcf2c8b21ed48e',
    '3f28fe218ec404e106e4353d5535b2e5f8986cb2fad79efc47a665eff4342807',
    'e624833e4db22dc7811c312997f41765f2d7f9c241f840046c1083a41451b71b',
    '8612b94d6213413b1f198391938cdcb5af2fa376a88a1b7d1c7daa8518bd8b6e',
    'b5274d26a091a5b1b0a529673b6f31c8ac166ccc05b51384e0f4064b2d92602e',
    '3bf687adcc23f9dcf5ee6b4fca688f6f395f77ccbbb20d48a4732c85b8597f82',
    'e141c5cb1730643a6e3d355be7a1c33f8d3db33269e6c150bfb1781cf8b6ec46',
    '023b49204b9806077892fa01e33f0d3b17719d69ad9d34602664acfe51eb0f3f',
    '0d80b6e4b9057a71ba2c0c3c4dd42ccf43af2608b5056d7f6b81c3f46c54ae3c',
    '0cdad3ed9fd3f3576ef7039ef978f4ae8d4c340f885dc07c1cba1d17751276ad',
    'e5cdb3636bf36597fd4953e29bb2e282fdbe078e3e30ece35b995526af64f7cf',
    '1355a95a6c997bfceea990f596045a5e24c7af8d0dbcde57044c16344ccb336d',
    'ef957fb9830322fb783645c70cae9b0f6c2c6f9fd44f7b5a69ada3477d04c0d6',
    'dcdeb3c1aab1084227bea2bda0b08e2faaecac3d737b09b9866afab71f38dcc5',
    '1834fac3a6f9975dc4f2bbf47c61507845498bb17823e5252d37bd84d7a1cca3',
    'c78da43394766ee280c2b672c26a3f591600fe6d5eb881d63d43bb3d4bf90728',
    '3d69deacf702ee578e9fbc743151038d2504d9ab5c59aa51f5edc0ab08f94676',
    '9dba51d70d2514ac9da346646ce9e48d3103378b0169f5f03b65bfaddce8b887',
    '9f2319fef336debe097683b550b09874048cbafd5c1a23f12f6c5167a1572f73',
    '70abff1c901e2299db48b229de2c29f8a223224bc4ec3180bdf546919e33e2ce',
    '1dfdc6ea7527e1821c7b60532f034d40f059b7fba6ce6e5304637175c87c62d2',
    '253e65c1ad05f7be6eea1937368b67575d462132c04aa22ee3f626dca1ddb804',
    'b11e3b5081a526e748541594c22d1481c98f2f59259531a722b286b14d2cf95b',
    '09e5b0496accf85b67490577df509b61a4d48ca4af378ea3e3e603c5310036e0',
    '9c0b6830eaaa038ebe2b11525ecd23f654b29c0666c957e1075db9e80a1ecb76',
    '64186ca153a51498ea28243476306c60d0041c8ddccdfa69a0b8a7315495e16e',
    '10c4b0c58c0db9da88484407c394789f2de46571fda5befde102bd513ea65908',
    '1917d607ec98cb2e6319bcf8402a67d9bf7a257f738547e5ebd27b83605ef949',
    'c80fefa56dd72139ef6aedafccd187b1c4be39c614d5a3c5fce5db323dccd617',
    '3f9bd1ccbeb9d6757a2fe03684e93020995478704ccb4b15d48a10d9b1970b53',
    '339ee9059007129680b84222a1afb2da0e2dfc26bb80b9fa817536d2c4f6c4b4',
    'b81cbb8496196ad263751de321fbed4018a147c35eec92395acf7d922904ff64',
    'b3f1effed18bc3bce242b78a63ef8c6690f365be4cac9e4a8832865b86335987',
    'a6dd95f6bfb267e99a2a538812598a3476b39f3c593595d081e3123e2848a319',
    '3acb3f204cdf0308b2956d0c15c7fe758efa4479d6c65692db3e0122df17cb37',
    '4471d4bfcf9dbdf9814901840fada0b83488597343341981743fb14a88eb5ad5',
    '2544366980d7d1d941d70c66be6a5ae0daf4c52ec900a763d644320b8a2517f5',
    'f87591836204d7ec6daaf9198f4bac228db4374bd89f0d396849777c3e918426',
    '9ab6196dc950eab9c3a44032986011a7db86490ac235730fb622cdd7af7f1472',
    '77176ec63a96b7409f07fd76825b6b4bb4f9c3a161a60e0c8e127dc865b03d0b',
    '8a8f0a4ed4dbd47aa7e34835e017fe722795ad24207122ac408f57b01ab9b419',
    '400a77afbc5876f6dd556ae4ab463c67d6f185a602327b351ce992f5d556ed70',
    '40268e2d4a65c5d76566774826d9125fb0662738cb037e7138e9e38e66508a79',
    '37d57dd4a86032690db143cabceccd8e2d63cc952794b474a1ea9541d52549d7',
    '1a94989b0b623ad4d5b1527f2f558a242e87d39ab927b198fcc832880e981fad',
    'cf711a9bec3961390cb3d8032fe54d34d4afb777f413c69c46ef1d0e00d2132e',
    '42ab439530d772d0d16b3c0b41e666e4857a8e818cca07bd31b51d8092638aa4',
    'fb87df2a0ace5f7d9fae25050102bd71a1bf681d682cfb0fbdd3941961f0ee09',
    '430c6f4ad59a695e2b1b50a8e3b4b9f44f50d2c5b78ca38279274ca44b8a940d',
    '3bd72c47c0d3f47ce7e35ddb778978d56f740570750e49d1536fc40ffe9a2b0f',
    '6a057e0f17118d5f3defd801e45f6b6ed0936b40565b0f45349f6cc6cef5426d',
    'f3ac3c4530b174ebc5e56ac05480c9815cb5e58e17fc9f2e57277699ac990506',
    '4cab3abd20cb54446b4f8bcff6f9b6df26d25b5abaff78e2882ebed96ca59b11',
    'bff8309fa533c5241e57cb8cd252b9348d3b34499f368629761cbbd3b3afb193',
    'f75a5e43a810148482a309fa1b99aab0b1169f02c25b6bb8242c60bdf2b2bdae',
    '6ab49b189544c22a9db8652cf6baec7614b228ae9e4c69b0438d6683a96a44da',
    '99ab7ddf295dbba991914fbe45c4979f5d8bb49c055bfaccf076c72cd86c2288',
    'fb40bfd428ab105aa3530432711c476dfa67289b6a1aaea5d7d2f7cd2d8e84d5',
    'b166b4775a1244567c88cd49b44eb17d450feb5d853f5eb521f6d46044e53da4',
    '19e65f40aca052d79ad50764a8b4a013596e73944f3801927f328fa4f82ed8ef',
    '7091f6e6204b2d111c44084e4305cb290052fbbc7ee45508ea624bea662a8832',
    'b5027c1b9d02f184ae16e8781de73cf6510703130c043f2a7742a649d7263148',
    '155d04905029fcd3caf14df3dcc0523f3aab4ddc27ec3c502bc55b46dd4c4bf8',
    '04b234861cb0512dd1f68e6bc8d35c6d087e87405ea7b632d62304ad99b9f608',
    'dda8373d63c95e35a3c741059508e522710f95ee2886e6320d16b8b908f2001c'];
  next_scopes constant text[] := ARRAY[
    '9830110c6f47af60a5a7e81fb470788f2d6ae048669a6144db45825705f8d1ae',
    '55e41ab11a726fc0ae5a862d0e7958834d565d49cb92dd9f0508a3549c2ef816',
    '3c8e42afe35b60f247953226a862bd00b82275ad1b40fcdb6bf87befa75c9001',
    '166a685bd0de8306b79b55dcf4b7a88fba556b2224a340d77e8a91495efb9a9e',
    '46b9ca95ec283943de0bbec5f5e0ae453fddfa1b6770f9e2d276a32135fb142f',
    '7ce7fa305e438b03fde180615f4f820d2cbfe468fc114ee7a02e2e6adeca6e10',
    '8dbc454be0f336c02620de81c953b699316880336ad86e3939dcc3caf932ca1b',
    'e6e18c61d73a5976a61a921cb2fe8b0609e94621a0347bc1ca06c1ca09834862',
    '59293323068a4975575b8ab0fb23cb1c89950dfc70aa9a646fd23ddd8caa8121',
    'f0ca3bb0abc946c58384bd904e1df147526701d377826bdb6883be48bcb9d6b8',
    'e9c4dcc802a14c6368eb727ed93f39468e4c1df769e3fb287f1dd43b9cb784a0',
    '2681cc38bcc671843f577aaa047944a935e4ac92ba2923155605f8b1a52dbc04',
    '7f64f0a9c4551b8d579bc0985fa9fb03ad877166583a843a587f9e8039e41b4f',
    '43e566f94dcca1875279dd6c0c98bc273b38f638a246b042ec341b41117b7d8b',
    '973d796e1c181d4c29d0aceb255b37f62ab1be2e0a7cfcaa8927eca6617a79cf',
    '58791f881e25a50a6fe8c051b4c470b463cc63db37f0944d5d31c26c7b847af1',
    'e7276cf03bccb17c0e8025309be0f487f0db171b020174bee7c8abe2ea74c7cd',
    '3d54b83fd09ca7b0bef42f60d5217156d5b9740c0b33d08e68a4ccb5025b02ea',
    'ef89282148da96c50e224405b19d2c2cc143d5eca1096447bf2a08251451d50b',
    'ee8d279a78ae42d9eaaa73354f65e204bdd74b4ff4ea4e562b2270b5bbae1de2',
    '7f084c19ad85b3f22bec0ac46c1d91eaa51468c0cc7501e2795405834ec0bb2e',
    'd8f7f67c5f07acbb98ce3850a22ad7d0ac737f3636a07d0de4738e9d18cfdda8',
    'b31b19a0d8607f5f91fa2a8411eaf5e644999892d4f310efae948de5bfeb1262',
    '8c209dc418a98f6ef92f0e36434bb25f0a59743c4e9e1ce79c755ce191e3c92f',
    'f57b38a0d1ffa6ba62335fa5c3caea44dc31b4788c82c0457082c26c9d247b22',
    '48d05087e16299de987b370ccd04be0064928b03b598b180199319fc26fb9d8a',
    '94aa42a3adb76988d67172e407dd139b155db7e22c0a0b8686304c38c940cd27',
    '799b277ffd52e58e19d5d959f21252dd93a5148909ee7a4ff14903d2a8ea432f',
    '6bf8356681a7b28d04dd0d07a960cb7d6ca71f9fe5355f794dfe77831afb16cc',
    'a04f8d2ddac192afdde2492d37c261a5e6a4b57b582f7e1b03a2808d4eadc63d',
    '3605a7b0ee9c14003561f67787958c01988ce3e2143643dc5c27fd9d4b17a178',
    '2cbb13eaeefdc5b4602f3d5c9bb2ea5c4dc596373e98f5447d03a7e88e0c0ddc',
    '814994486d9f43683c62e78baff14870747757045001f71117838117d29bdb5b',
    '57039aacdf17f5e7a89c55a797516092ced4d346da3cda4d5b87a06204603dd7',
    'e124ad050f8cefe5d2144f4f7f3d05e9e5455ad6bed040291cdd1e510071ecc4',
    '792ed39e2775cf9913c90b23db38e36e554aea4bc1ed5ed72ebcfd5262612410',
    'd0d0ed50549d1eb034406a956949589c1d11ea63e312cca74a67477302466529',
    '5d4190578c279b7a9437901fca214beef1675cdab57364523990c9ba41f85d3e',
    'a0e9a90e25c50a73eec778b20a59702117bcf06557b7773820a15c0e3a20abe0',
    '63e3966fdc1aa6122e09976243414e2f7bf33a50823a83565ecf84acf2e825b0',
    'a0869f73b23c12a6172ce823b0593cd4863edc337103d5856f5a3185ba5301cb',
    'f21341db7d746a643308b3ebbecc61ae3e4a95f3d38c97a4166261a7626f7901',
    '38d46612f889a2bf904c70d2a1116c8fb0abb675da63c21cb0136474ec904273',
    '96a74b9bdc928189dc11bf443ab7f1eb33147258e14e54726c12c5ca7955fd5b',
    'f141f67468dcb103ba97201d01600add512411eabc839056c5def90501f6c42f',
    'abb9570bb8c3d31ad88e507caef9323c754bfa0eda099d65e6c8168f1ef97dfa',
    '1129e6cb6c13e1666998a402a234365d73cf7c8b77bd130ae75b5655478ebc62',
    'd777c5c616febe4909f0d2b03094f903ca87c96765e1acfeb05a761d6fc7b40b',
    '8abd531d5b80ad5c2e86e6278bc470dc22d29324b4ab416244ffba535b60c448',
    'dda32683c7eacc4e3e5eb033ab42a4a8c6fd165383dd17704a5ee09277553e79',
    '5cc3dba50d4cd15416aea9689726f8230d276c70d8333b3f01dc5ca2c67b6237',
    '72badd74d7e8fe1845d93a154d193fa4b094f6142537a27739aff237026af026',
    '0506a0b5fc040c1e46221eda42f1a64e793c9eb53ac3fe836bef56e97200c498',
    '446fae68712e7721ae0957dafc634a0cebb5fdbd5249b8827a6e7084b7698f82',
    'cd4075bb724f85be08089bc07dfc4655e6c2945a7ccecab0eb399b292ea5e4b0',
    '36286f0f8bb6c83d726985d1b8b0c8d00ed1d37efe04fdbc562db3598b086c43',
    '9742a41fed40bb2297c269fbadd10f169b531524974ba070add0268e2972a236',
    'a53d5d62afb2405f6701bf9bd122b30aeee31616a7bb2673bacfba5580acacba',
    '31f1b8b56fdcbc3c331bd2bae5087ad0f85a379123a1583188bb7c4fc6180607',
    'fe6f93d020696ea38fca51095c8e651fd6c244cd4d03d107f692358b40158e3a'];
  slot_cap constant integer := 22500;
  verified_receipts constant text := '731ceb8630d75cd86e72b3a7987e50c7bee37a23be53f2faecac3881c295d06a';
  verified_provider constant bigint := 489239;
  verified_target constant bigint := 636118;
  signed_jobs bigint; signed_slots bigint; generations bigint;
  provider_sum bigint; target_sum bigint; signed_digest text;
  observed text[];
  batches text[];
  scopes text[];
  guard regprocedure;
  expected integer;
  body text;
BEGIN
  PERFORM 1 FROM arena_ops.approved_scopes WHERE starts_with(purpose,label)
    ORDER BY scope_sha256 FOR UPDATE;
  SELECT array_agg(a.scope_sha256 ORDER BY i, part.ord) INTO scopes
    FROM generate_series(0,65) AS block(i)
    CROSS JOIN (VALUES (1,'canary',2),(2,'held',18)) AS part(ord,kind,n)
    JOIN arena_ops.approved_scopes a
      ON a.purpose=label||'TC'||lpad(i::text,3,'0')||' '||part.kind
     AND a.slot_count=part.n AND a.max_spend_microusd=part.n*22500;
  IF (SELECT count(*) FROM arena_ops.approved_scopes WHERE starts_with(purpose,label))<>132
     OR cardinality(scopes) IS DISTINCT FROM 132 OR scopes[1] IS DISTINCT FROM opening
     OR encode(sha256(convert_to(array_to_string(scopes,','),'UTF8')),'hex') IS DISTINCT FROM
        '1e24dae500e542082f9133bf83a20b5b42f7d357f7e0a23d717c5625f97b3a5f'
     OR EXISTS (SELECT FROM arena_ops.approved_scopes WHERE scope_sha256=ANY(scopes)
                AND enabled AND scope_sha256<>ALL(prior_scopes||next_scopes))
     OR (SELECT count(*) FROM arena_ops.approved_scopes WHERE enabled AND scope_sha256=ANY(prior_scopes))<>cardinality(prior_scopes)
     OR (SELECT count(*) FROM arena_ops.approved_scopes WHERE enabled AND scope_sha256=ANY(next_scopes)) NOT IN (0,cardinality(next_scopes))
     OR NOT ((prior_scopes||next_scopes) <@ scopes)
  THEN RAISE EXCEPTION 'TC original scopes differ'; END IF;

  SELECT array_agg(batch_id ORDER BY (scenario_ids->>0) COLLATE "C") INTO batches
    FROM public.collection_batches WHERE (scenario_ids->>0) ~ '^TC[0-9]{3}-s1$';
  IF cardinality(batches) IS DISTINCT FROM 66 OR batches[1] IS DISTINCT FROM first_batch
     OR encode(sha256(convert_to(array_to_string(batches,','),'UTF8')),'hex') IS DISTINCT FROM
        'f73dd8767b69287bf04405ee1a6639c9f715d51dec35645cd81450f27edb6f07'
     OR (SELECT count(*) FROM unnest(batches) WITH ORDINALITY AS x(bid,n)
         JOIN public.collection_batches b ON b.batch_id=x.bid
         JOIN public.collection_evaluation_rosters r ON r.batch_id=x.bid
         WHERE r.namespace='evaluation' AND r.purpose='evaluation_chat_v1'
           AND r.canary_slots=ARRAY[0,1] AND r.slot_caps=caps AND r.max_unique_requests=64
           AND r.route_map=jsonb_build_object(model_id,'deepinfra/fp4')
           AND b.harness_commit=original AND b.mode='live' AND b.budgets=caps
           AND b.prices=jsonb_build_object(model_id,0)
           AND b.experiment_terms_hash='sha256:1655fcba4ba721aa1559c073e1430853450b1771ebf2dea7c74c5a74c4768df1'
           AND b.models=to_jsonb(array_fill(model_id,ARRAY[20]))
           AND b.scenario_ids=(SELECT jsonb_agg('TC'||lpad((x.n-1)::text,3,'0')||'-s'||i ORDER BY i)
                              FROM generate_series(1,20) i))<>66
  THEN RAISE EXCEPTION 'TC original batches or routes differ'; END IF;

  -- The disabled registration commits before validation. Check the completed
  -- constraint, restricted selection and original priority implementation again.
  SELECT pg_get_expr(conbin,conrelid) INTO body FROM pg_constraint
   WHERE conrelid='public.collection_jobs'::regclass
     AND conname='collection_synthetic_key_scope' AND contype='c' AND convalidated;
  IF body IS NULL OR EXISTS (SELECT FROM unnest(batches) v WHERE cardinality(string_to_array(body,v))<>2)
     OR NOT EXISTS (SELECT FROM public.collection_selected_slots)
     OR NOT EXISTS (SELECT FROM pg_proc p
       WHERE p.oid='arena_ops.prioritize_registered_draws(text,boolean)'::regprocedure
         AND p.proowner='lab_arena_owner'::regrole AND p.prosecdef AND p.proconfig=ARRAY['search_path=pg_catalog']
         AND encode(sha256(convert_to(p.prosrc,'UTF8')),'hex')='b6ed7e317025b210df07acc94c44ffdd52d2e2d29a00906c808a983ca48dd936')
  THEN RAISE EXCEPTION 'TC registration or priority guard incomplete'; END IF;

  -- Preserve the exact roster membership installed by 1236. No v2 admission.
  FOR guard,expected IN VALUES
    ('public.collection_governed_claim_v1(uuid,text,text,text,text,jsonb,jsonb,jsonb,jsonb,text,text,bigint,jsonb)'::regprocedure,1),
    ('public.collection_verified_generator_bill_v1(uuid)'::regprocedure,1),
    ('public.collection_reward_job_guard_v1()'::regprocedure,2),
    ('public.collection_evaluation_release_v1(text)'::regprocedure,2),
    ('public.collection_held_evaluation_draws_v1()'::regprocedure,1),
    ('public.collection_evaluation_job_guard_v1()'::regprocedure,1),
    ('public.collection_consume_evaluation_request_v1(uuid,text,text,text,text,text,text,text,bigint,uuid,text,text,text,text)'::regprocedure,2),
    ('public.collection_consume_evaluation_request_v2(uuid,text,text,text,text,text,text,text,bigint,uuid,text,text,text)'::regprocedure,0)
  LOOP
    SELECT p.prosrc INTO STRICT body FROM pg_proc p
     WHERE p.oid=guard AND p.proowner='lab_arena_owner'::regrole;
    IF EXISTS (SELECT FROM unnest(batches) v WHERE cardinality(string_to_array(body,v))<>1+expected)
    THEN RAISE EXCEPTION 'TC native admission differs in %',guard; END IF;
  END LOOP;

  observed := batches[1:66];
  IF EXISTS (SELECT FROM public.collection_standing_route_slots
              WHERE source_batch=ANY(batches) OR successor_batch=ANY(batches))
  THEN RAISE EXCEPTION 'TC unexpected route transfer'; END IF;
  IF cardinality(observed) IS DISTINCT FROM 66
     OR (SELECT count(*) FROM arena_ops.priority_audit a JOIN arena_ops.approved_scopes s USING(scope_sha256)
         WHERE s.purpose LIKE label||'%')<>cardinality(prior_scopes)
     OR (SELECT count(DISTINCT scope_sha256) FROM arena_ops.priority_audit a
         JOIN arena_ops.approved_scopes s USING(scope_sha256)
         WHERE scope_sha256=ANY(prior_scopes) AND a.applied AND a.slot_count=s.slot_count
           AND a.changed_count=s.slot_count AND a.action_counts=jsonb_build_object('add',s.slot_count))<>cardinality(prior_scopes)
     OR (SELECT count(*) FROM public.collection_selected_slots WHERE batch_id=ANY(batches))<>240
     OR (SELECT count(*) FROM public.collection_selected_slots j JOIN public.collection_batches b USING(batch_id)
         WHERE j.batch_id=ANY(observed) AND j.work_rank=0 AND j.draw_cap=slot_cap
          AND j.slot BETWEEN 0 AND CASE WHEN j.batch_id=ANY(batches[1:6]) THEN 19 ELSE 1 END)<>240
     OR EXISTS (SELECT FROM unnest(observed) t(bid) WHERE public.collection_evaluation_canary_complete_v1(bid) IS NOT TRUE)
     OR (SELECT count(*) FROM public.collection_jobs WHERE batch_id=ANY(batches))<>240
     OR (SELECT count(*) FROM public.collection_calls JOIN public.collection_jobs USING(job_id) WHERE batch_id=ANY(batches))<>240
     OR (SELECT count(*) FROM public.collection_vault_dispatches JOIN public.collection_jobs USING(job_id) WHERE batch_id=ANY(batches))<>240
     OR (SELECT count(*) FROM public.collection_call_receipts JOIN public.collection_jobs USING(job_id) WHERE batch_id=ANY(batches))<>240
  THEN RAISE EXCEPTION 'TC requires only the approved original activity'; END IF;

    SELECT count(DISTINCT j.job_id),count(DISTINCT (j.batch_id,j.slot)),count(DISTINCT bill.provider_id),
           sum(bill.cost_microusd),sum(j.price_microusd),
           encode(sha256(convert_to(string_agg(encode(sha256(convert_to(d.receipt::text,'UTF8')),'hex'),
                    ',' ORDER BY j.batch_id COLLATE "C",j.slot),'UTF8')),'hex')
      INTO signed_jobs,signed_slots,generations,provider_sum,target_sum,signed_digest
      FROM public.collection_jobs j JOIN public.collection_batches b USING(batch_id)
      JOIN public.collection_calls c USING(job_id)
      JOIN public.collection_vault_dispatches d USING(job_id,request_id)
      JOIN public.collection_call_receipts bill USING(job_id,request_id)
     WHERE j.batch_id=ANY(observed) AND j.slot BETWEEN 0 AND CASE WHEN j.batch_id=ANY(batches[1:6]) THEN 19 ELSE 1 END AND j.attempt=1
       AND j.mode='live' AND j.network='finney' AND j.netuid=71 AND j.harness_commit=original AND j.model=model_id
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
  IF signed_jobs<>240 OR signed_slots<>240 OR generations<>240
     OR signed_digest IS DISTINCT FROM verified_receipts
     OR provider_sum IS DISTINCT FROM verified_provider OR target_sum IS DISTINCT FROM verified_target
  THEN RAISE EXCEPTION 'TC signed evidence, bill or target differs'; END IF;
  UPDATE arena_ops.approved_scopes SET enabled=true
   WHERE starts_with(purpose,label) AND scope_sha256=ANY(next_scopes) AND NOT enabled;
  IF (SELECT count(*) FROM arena_ops.approved_scopes WHERE starts_with(purpose,label) AND enabled)
       <>cardinality(prior_scopes||next_scopes)
     OR (SELECT sum(slot_count) FROM arena_ops.approved_scopes WHERE enabled AND scope_sha256=ANY(next_scopes))
          IS DISTINCT FROM 1080::bigint
     OR (SELECT sum(max_spend_microusd) FROM arena_ops.approved_scopes WHERE enabled AND scope_sha256=ANY(next_scopes))
          IS DISTINCT FROM 24300000::numeric
  THEN RAISE EXCEPTION 'TC main remainder inventory differs'; END IF;
END $release$;
COMMIT;
