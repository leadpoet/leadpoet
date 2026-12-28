-- Poet opus-decision-2026-12-28. Register 3168 slots in 1 batches and 160 exact windows. Open only the 1 first-wave pairs.
-- templates 3fdb3ffd56801197618132d4358881d94e880bf1fc59611e1cd9b8a38e4747dc
-- design    84089cff9dd20c1c1ac5321e61ea26e75f0b70fe301f2eb4e902923adf85d556
-- Opens 1 windows, 2 slots, at most $0.384370 of SN71 provider charges.
-- Written by scripts/prepare_sales_study.py from 1182 to 1184. It selects, claims and dispatches nothing.
BEGIN;
SET LOCAL search_path=pg_catalog;
SET LOCAL lock_timeout='5s';
SET LOCAL statement_timeout='60s';
SELECT pg_advisory_xact_lock(hashtextextended('lab-arena-claim-control',0));
SELECT pg_advisory_xact_lock(hashtextextended('collection_refill:finney:71',0));
SELECT pg_advisory_xact_lock(hashtextextended('collection_claim:finney:71',0));

CREATE TEMP TABLE eval_1269_acl ON COMMIT DROP AS
 SELECT nspacl,has_schema_privilege('lab_arena_owner','public','CREATE') AS had_create
 FROM pg_namespace WHERE nspname='public';
GRANT CREATE ON SCHEMA public TO lab_arena_owner;

CREATE TEMP TABLE eval_1269_windows (
  scope_sha256 text PRIMARY KEY CHECK(scope_sha256 ~ '^[0-9a-f]{64}$'),
  batch_id text NOT NULL, purpose text NOT NULL, slot_count integer NOT NULL,
  max_spend_microusd bigint NOT NULL, opening boolean NOT NULL
) ON COMMIT PRESERVE ROWS;

DO $register$
DECLARE
  inventory constant text := $pins${"bid":"pool-0b62f29ac5bbbd32e514cec6d1f20b0433a73e140898891f9d4207a8f29d450a","cap":192185,"depth":1,"model":"anthropic/claude-opus-5.6","route":"google-vertex/global","scopes":["a05298f57e7d08255acd737c07d0d75f1e71d0f190057cf27ec671bc4b040157","fcac69f78e176a6072419f4af15420753f5ca49d8a21082373ca3fcf8a8843da","ea306ea66ddc2de65da31f2b60f9fdba58871c61873bb62a1f9cbc6030d93f0b","8524f985a425c21b63637b1788636a45c13b389fc74f737118b934e04ea4dce6","be47bca24752647e7563bb5f15c4a135bd81a5b8591ec2db8a3d2b36f5dda131","c278976536b0bcefc18c06f8190ea4a280a3c42588e613a796c14bec349c48ce","01d14aebb74ce8250316bda7d09291489e5b20cfdbc79930212f977353466192","47b216c2aa74ebaa7822318f4f736a7dd7e9fa9b15894921e68dc7a4d3f7ec7c","b7214f9750b5607668ce8f89cf4b4abf882655226c25355545beac6264cbe659","123d287c679f7b70daa2db9dea74a81712181321458c39fcef9df867b804bc1d","bc84146ea286c91b24ac73381c6857c0d23c384dd6965cd64fef407ae2978e36","09264bff5edcab08128f6faa883dba6f523941b628489ad507e0840e3f55a327","7cc480ab84a13f097c3ce726dc864b2573cdb655d6b3f8a6025342a4409ce5d8","7ee675e553ab4189a4deb03f8fcf290ed097b667469508ceac15cfa9f64cbedb","174206bdaaaf2210d0df4bdbc43cac352f8f719bbcd4253f6f3ed8dc5c15d972","54e2a25048b244bc76d4a145e60659fd8d085200f847d8586ec8a9ec98e30843","0a40193d70282321735a4e49844bf096b19651afd15de1bd0d62fe64a7ad8c9c","a4e6bea8d68c995d873e237a8d2344e3c6a385fda03b1f375c7a9ca694d18b2d","15e1d319e0b6e266553ec164c8ba55b7628bc57a7abf23e8cd21a515ea7675b0","2c8570943e88d1a7cdee02b1926068737cee57d733c594f2a4d5e3b2c107f429","ede61f4b11d060a3a28b4ea9f19a2a01ae0262f68d95df9dc24f22391b96fbf0","142433a20b0365d78d04aec0446248347766312374fe29e6a8e75a0bbe53c37f","b3492a6ce79ce8e45ff95b2252a8fffecfc8daad419b7d85d5a4ef22584d6708","dfa37f2361f606ed0ecb8705a45d2e059d05599bfad18739e427684ef112dc16","29eae3ba3fd81f91d54cc79d4c35f5f04116034c327d75ff9371042852e55d38","a6549b9c6ec691bcdc07594f1fb2a5a14cf3ca2515d349dd4086949e7e8d4054","b80096048d5821f5585f8775c1b3c1b9bb068c27f87cc39b17e32e2c74ea22d4","e1c91cb84e6bb305308f5636436d2dbc6d769274d4d1c447e638ec9329b62100","36042bc6af887cb9352aaf4490aa89577ec9ac83afd02863a62c866b9ca16f3b","a8732ba3c7d62169fc0cc8aef86b2ecf4b6253d418e76c85caa4db479e5c339e","537cee8067248b169960975b38645fd32aafb57c46ddb63ce231278b78cab292","ce0273c9e9992aacfad416dcefbb35163d0419b767079c61167a298cb4957071","b89df2ad8b1cae8ce352eb9a2d574646f6d3c568dc4a9cbd6fc91606143e5075","9b0fc24d30cc08e17fa83bb5df027f94cad563da916eb65a77da0cddf3625b0a","89fc5223f4c2a79abcd1996345cf58103c718723006edf9e576840ce2638d8ac","dc52981b8fa5c44d22a0539ac8a316556dae21f9bdbfd7fba2b34f904df2428a","4840a49585bc6d6afbc2172d2f88add528a4c8919ef1afcb3c95f5c4dc05fe6b","1643644d123264a503cb3fced055c6a722042529952331e5ef573d2ea4538651","8820aa11998a83b274fec712b2e0e76ad1eecf5898f0964bab121add655d039a","3cf2b58efe70ce3bfc85a630d16f9bf41043410a47989665c2566f7cb85bc648","21c220b9a3827f16cdb75ab51ec548a21388ed1633e2943b8c60ad9bfdf6155c","ea6660bc9200fd8e052fb97d9a7699e3ea0b96820832bd3afb510a6b3222bfcc","39135833d644ec88bd8a765f9a6b06a973617b327fad4cb6f97e98bc46bdaa9d","e2e975d009d550cf020b410f2d3559979a53e3111015d172e8cb0405cdfc473a","c01f3d1b4cab76277955ca10c49b32fc1195f087f7cf0587404fc1bcaa7a18ee","5a6b4d0209305eb1af562ab9d4b99e7f9ff30e91b909e694a0691e30e6462fd4","ad7785cedd4ff58da1387688904112b8e340c8d87a3b04604bca60418ea2dafd","128c7b776e01b4e749d718529d28bf66bd672a3b4cd3e06912404b3e23d186e7","79a96f7252f342bd6dcb96508ffbd1ae506120dcc5c72a21b944c2d9bd99a35a","14f5ff8d803a47100e265c9be202ac062d34f7cfa0f26b65c1d27b9bbb4a5290","b97da5b6a65aa10e4732126bd4fecc529c321cc3961ac427b8389f27499660da","a5016362f38343746e0dc09fe8a389cec53878a4f2b24ea26b8421d554235e7d","b70d03d6b9b4502848ef50554897347dcc4446a2651b06c8d97c2f02d1211995","8fd9b3388d2a67844d161a902b7a88d5d1a2a3ab8a99b245971484c458933246","b2d9c6472e5b5c90aaf9610f1c13c6b73748d8c62aa29eabf779d2455889fa40","202c49b0717e381b6f5ddf93533d2500a0365b879fccce40f5b29b3c7759964a","d639b476dc71439ec70bb09c304467b3aa19f53f28fbcd5b57935bf4d9b82ae2","8a12aa2029032a214a90a28d7d786880bb2abdb956d17e5177c2afe4ca48c8a6","cbfb078a7d71670f58ccc3f2e2fb309f7236f101fcb63814dad0a060651f25fe","c42c1af632f5c90893b630d78c643ed8302f65642feb1afc8583fe639beea585","258d93deab046f8016d756e9f3bfc75f28df3ebbc1521dbc6bf6167ea186631b","70fa392170f7c4d0030ffdc2fa3493161ca037343f352fd9bac14501fb6cc8dd","9ce2713e8e37ad68e3d5a36729d61df703d6f8c3f4cf715fc7252bfdc8d7c7b7","c457855a17a37373f7dca0bc0c421582384fa2eac3f2184aec1e41ea6e650308","81bae3d8cb5900a288241ff7b57df91f346c8dac19e0b228c39117db5f909373","1535812983916f5ca216fbe3c13e0b356b0f73ea9d37fa0f1d8f9e1f32768ccd","ecb0df0cb34eeb9af88c2749c99e0ddc7e9542c2a1a520a9440648179aa41a7e","3c5c5617ae4a4365bf249a525935ce5a16477f16df3fd2d73a7086b14e431b3a","e12da291ebdc117c2a832e85db2fb500f2f4f981f0afd03abd497b6b78a754c7","ac7668eb8ff4aac58381bae8cfdba4b3f336ea5ddc82adf0dd46de90fd5a7c1b","9a2315c2e15eb4151a28959b0766833b7e9db1467f0b895222b7e04eaa158c52","fcaea71fecdf08e214ef3638fa131936251b0b31043c718cbff77039fd8b9a71","980fb825b4076c6985b00a93101efd8edf04e0483dffd9c4ab52eabf76386b1d","01992ed6dc53804f403019e5b29d0134e4564c804f67a45abcc1535303e962d3","5e98900b88e50415f7fcd20e7989d763dbcc0922421ea0bd7cd69bb7c53a850a","e65be7451ccd73a36b3e48755d0b18e5f14a9e8bf754fe57d885d2b2fe5a6b17","cb92ecb8678d783922a92fc9e9d1caa2eb6abe8bc0d9c148b4041cdfb1e2ce55","acabd79f5a7671a10b5aa1797e156256db64b9027cc36028910a80b1576008be","c3cf7069dad1a03828255e341fa78259f7abb3a885cb09db794b3085eb14ed30","05fb758f0c059e5d12d95b6e0cd7bc2e5ab1047dd2f988f6d3d23ef27cfa62c4","da668bcea644bbe01d582dc15a0b82f668e1bb85442bd3947af961d9d1fc4636","1ea3c32e717b466b5fbdb38bb5ceee61d33edcc959136453d9444a529ba9df10","5bcc13d044ccef12b460e928363344043de00445be81cb34839447f8dd4e9b6e","de390ccd650a6ecf6e1e83b23b9dfb288521c15f85e545494e9d07ec4424a902","81ff7498be155d185a4740c4a68e782f19060689772e5198a0c5023ecbbd4ca0","ff8326dd0a43d8d718bda74b3ccc74df01a281ba3f2efa7db993ea08d0685919","0fb75a13c43f2aeeed0d4ffc4d1d74ca473807414850bf2b8cb4e59061d33d3f","dcbdf6f0aaaab67c754581a59f1ad9522085cd82c1b9937b473aa5df6ebabceb","0aca4dc38944b7f7a1f6d66fb547684155da4a3264e318890474722f47dba1d0","518342a3f3987ec42d01b736a9145a98130af232db0aa7ea0412ad2875d84ac7","c7ed20af8af88eb8a6624f619c9daa5e6b787b98d56466270a587b453f468bc6","eb8d4bc7fc2930e0a84b05fe2b203e0901103e3b88855d4ca870229c45860894","7ec931adca1034f043890925e0a52dbd1f9613333ff7953a3846f602f898ae7c","820c2c0275ec1a32836f07107ec68613ee64849a02fd095578f5742dd7d573b4","229f9bccd3917b8470fbf29c8aa83c29c38179a4dc95e6f70f9ab7bfb948e99d","ef28419464a8b2f0eca48a4dc16808d38eaf01d285a961d90a1dcc0b83be8192","8cbcd1cf323016afa34018140b5f1bc5cb7e09e50a503b2233a1776fb04a2505","2eb32a63fd036c0c44fe585a28df3b4ce7a6ebc8822a6b0e76bcc57396750d54","3615fbb1f2607269204ea301d1dfe86c6f1e7bcbbe142512f4e8c2e6d7f028b2","b25ef081826e05ec89b658403852e7c30b345f72d97f0c42758de44a136027ed","5ba8f24c1088eeb075ce6c1d01d618ab9e2be4a6defd8f5dda6beb13d609af22","f78736683db230a675e75121fc2e6e6403a290e117ff92fa7307cf84a05f5650","cb6f250c38163aea64369f4a33ef01a6d7956f24930b7e5ff17d55c03d7d4df0","3f98e246186256f605439da1f0a48c5974407607da333372f84fd19e5be258ff","fcef3f840db1e1d85a212c8d01036838775e4634e34917bfc285cbed9dd9d80d","f4c8e22beb8856e1e8a2e7b54d25512a6958616b38430a810f939fdc673a04bb","81ef4b618d652fa03dcb0ba37e25feeccc493a82df7836b1daaa4a71c84b4f8a","aece4540e5d5a27c621b9374c831b617fa3db4f4323fa410027e88984dea0835","f073c31ddb5b14ecb8a6ca065c735b79880415814ea8a7b140c8f78b5f343326","4673c6019cde72e21d92c9c7914fd184f5d50ffd023806a45214567ceec85368","0b30b75dfaba0fa893ffa38c5ee6a39c52fa3e5189cb61bb658d67c56d7460e7","1618f96dd4a7539241f6da33fe978695ff96aae8b19499efc837bc8e13d21f54","3093c9804bf543c032f9be5a83f3613154839a35b74486269828a0dc8870124e","646af9e5db135273d8e00fc8bb07e2ccaa94c6ebdd3bf99f6bc9df6297a249fa","42210a29a417253fc26ef72d70be30373c8e948966cebbe76048f28242f74f1b","4c03dbae1c3fefe209c6b7d07618d9bfb7ffd99c03f76ad7991b9b460c152d84","2464efa8c24b0e9bbb5943a0d9e2cab103ab89d0713713ff32aae05f60ac5e4b","e89328411b962aa91ce82065c0dc0ed2b6f8d2c27e044c9904ede57d96b03f82","d16e2ba66d8be2f590e5982de3b4848f4f371a17e2fb87c8a33b680201a53dba","29eb8a749563b9fff41fe08aefb5c1c446571a340060844bea4de8b2c9e0efda","c2bb8d8c593618a64f5070e60910f868f136e88ddefb846e008966bb04092628","2fef5cc80a45124ff40586403ca3d9d2bf1c9d2ad22c76722620022dc377c2f7","da05ccae1cc51581d3509582ace74c2ac7cf8c047492563269fa3d01f6abfe20","597898faf92ffc2689a9f73f0ddeb8a95d2814e598c21dc2173d4787fb0cb630","007b54d5fd37bbcd3f293d955971cfa2582777b31ac0d9372b48e8584a62df38","15834a2c466b76ff8eb763bc829d518bdb0c052dc08a1d56a160cf1f7eda552d","b222825b752b00c2eca177229e6c0d19d843acd25e35340e368d3984ab23b20d","305a2cf76393d033d391fdbf5bfe4d35d50dd9d535c06d26ec76c01f7eeb9228","c6d5016ae20b366882ad477d1649aeb8bf221518d5353a46b88ec858e886a980","a6ac63796afc90415654962d8230af993d0d511d22b66f019e077f74829aa95c","8015a2069569dc39be6402be8cb513afcaefa00eed122f6eb4a2639950dfdec3","f27f990ba0c59366968c9b143894d07224ac684e42321df15a792d9a3d28e2ea","77a23b6d93b03ea55d97608f5623b9d3cf162e16077dcbb0321d5c319ec8bbcf","2e7ab8655bf14f171bf15b2322307a067fc37ec007db0c668e7b1af085732e4e","c260eb3a7dc15f308789cfa13aac59e7b0baa438732896c4285e22f357744908","535403cd44ce32dfe1eb312096bc4b9f4a9790bb9dc75afab19ca9a53e31f38e","6fa257d529c04049bdb3c80fb8e7a20add18f199e28a58f9fe7b0005ceff815b","40d9a1f9776c4cbe6bd2fe4c8b0ff37d100c2fcbd8f3fbf0a28f7eab76630685","50914208fc669b264a50f8e807638cffa1f5de85e86413d0ed3835f29f7be805","0d4dcb8c84f7ac062163c4eeddf1f4c6a06072c0537767badeca02ac24d2a3a5","152312056ab8021010073fbf8859f3fb187d5e4fc37cd9935fcb709decf5f34f","d01aa4af49c97dafdc6636feeef2bbec24516473de0244e45ec344da6aac589c","cc5ad69b941625d1e9efef8542ea18ca98be6fda2a5455049df37e3de2840786","0a9a7456d3994bd0e646f003f14367cc463758a79d69e627b8b55feade1e7db2","e234e7a04c5519459c7b7a5a6d423a1f8707d1eb6a4b7eab69638dedbd19739d","7005f903310b7bc294a6f838380fbad808ed3e825ac6f4d7189d28a2d91448d2","7763316326d642c2316e0d9c6e094a183e385d0df806f1f859f7615cd85712e6","2d456176e33f7c8750575fad69f13d7f58451142298ae7dd2edb72f693402ac5","b3437f0f1e641ddea5a34a6d12f104d7ce10e05aed22d78ab069746d8c243139","7c775e317a924f844a9933dcd6e38cca2a33670b55285bba709a2451b98b88aa","3134d7c767f78bcd7ecb112d2877a87f70eaa647deac022870775c1e3ae787b1","d4de447d7d2efaad5c508a7974c83ad84dce97b64bb4776c99b1e7210a2c0040","adc82990015e4851303aee2a7547815b10198064d11baf159ec7f8be20513de1","95ba01f860a70bfe617f989d4d656c70ccc2fea6368af65dd5ccfef10fb99232","9f76d17bccdf761f6b3ec2e2850b413c67b3029e338137fb15339ba19894e527","fd8824d4993010bbf5e56263d8f177070283b1e77db220f8b553f6320fb116ca","4e043f5a084461b1cb42444c6581718df3169e121732b49bddec6ce282df8aa7","455d4d2de806854c542298c84fba0735105a3a65b88a0cabf8eaae3c2d3c6a82","afd41c1a957552fd70536a1d8d74380f5a3093ada354d467b0dad732896082a9","44dda0c535763cf75aff34f6041bb22b36b0e7c3003762e2a832f9dc336a5ec2"],"slots":3168,"wave":1}$pins$;
  pairs constant jsonb := '{"anthropic/claude-opus-5.6": "google-vertex/global"}'::jsonb;
  source_commit constant text := '97a3cd9813dc7eede867fd2a5c68a21872d9ca3d';
  terms constant text := 'sha256:1655fcba4ba721aa1559c073e1430853450b1771ebf2dea7c74c5a74c4768df1';
  routes jsonb; zero_prices jsonb;
  -- Insert before 1121's final roster. Preserve every other registration.
  last_pin constant text := quote_literal('pool-cb457c8d89772280eab9f0ba5cba098e49311a2e4903a986f429dfa55715161d');
  before_size constant text := ' WHEN b.batch_id='||last_pin||' THEN total<>20';
  before_depth constant text := ' WHEN b.batch_id='||last_pin||' THEN 1 ';
  names text[] := '{}'; suffix text; r record; prefix text;
  scenarios jsonb; models_list jsonb; caps jsonb;
  sizes text := ''; depths text := ''; predicates text := '';
  slots_total integer := 0; calls_total integer := 0; budget bigint := 0;
  fn regprocedure; expected integer; registered integer; attrs jsonb;
  body text; patched text; anchor text; revised text;
BEGIN
  IF encode(sha256(convert_to(inventory,'UTF8')),'hex')<>'ed40002c8f580abcdb562d989c43a431cb49c6c182acd1c3b06be67f86f3a006'
  THEN RAISE EXCEPTION 'Opus Decision 1252 registration digest differs'; END IF;
  IF NOT EXISTS (SELECT FROM public.collection_selected_slots)
  THEN RAISE EXCEPTION 'Opus Decision 1252 requires existing selections'; END IF;

  FOR r IN SELECT v.* FROM regexp_split_to_table(inventory,E'\n') line
    CROSS JOIN LATERAL jsonb_to_record(line::jsonb) v(
      bid text,wave integer,depth integer,model text,route text,cap bigint,slots integer,scopes text[])
  LOOP
    IF r.bid IS NULL OR r.bid !~ '^pool-[0-9a-f]{64}$' OR r.model IS NULL OR r.route IS NULL OR pairs->>r.model IS DISTINCT FROM r.route
       OR r.wave NOT BETWEEN 1 AND 3 OR r.depth NOT BETWEEN 1 AND 5 OR r.slots<2 OR r.cap<1
       OR cardinality(r.scopes)<>1+(r.slots-2+19)/20
    THEN RAISE EXCEPTION 'Opus Decision 1252 invalid batch'; END IF;
    names:=array_append(names,r.bid);
    slots_total:=slots_total+r.slots; calls_total:=calls_total+r.slots*r.depth; budget:=budget+r.slots*r.cap;
    prefix:=format('OpusOriginalDecisionw%sd%s-s',r.wave,r.depth);
    caps:=jsonb_build_object(r.model,r.cap); routes:=jsonb_build_object(r.model,r.route);
    zero_prices:=jsonb_build_object(r.model,0);
    SELECT jsonb_agg(prefix||i::text ORDER BY i),jsonb_agg(r.model ORDER BY i)
      INTO scenarios,models_list FROM generate_series(1,r.slots) slots(i);
    INSERT INTO pg_temp.eval_1269_windows
      SELECT id,r.bid,format('Opus Decision 1252 (opus-decision-2026-12-28) wave %s depth %s %s part %s',r.wave,r.depth,split_part(r.model,'/',2),i),
             w.n,r.cap*w.n,r.wave=1 AND i=1
        FROM unnest(r.scopes) WITH ORDINALITY AS a(id,i)
        CROSS JOIN LATERAL (SELECT CASE WHEN i=1 THEN 2 ELSE least(20,r.slots-2-(i-2)*20) END::integer AS n) w;
    INSERT INTO public.collection_evaluation_rosters
        (batch_id,namespace,purpose,route_map,slot_caps,canary_slots,max_unique_requests)
      VALUES (r.bid,'evaluation','evaluation_chat_v1',routes,caps,ARRAY[0,1],64)
      ON CONFLICT (batch_id) DO NOTHING;
    INSERT INTO public.collection_batches
        (batch_id,mode,harness_commit,scenario_ids,models,prices,budgets,experiment_terms_hash)
      VALUES (r.bid,'live',source_commit,scenarios,models_list,zero_prices,caps,terms)
      ON CONFLICT (batch_id) DO NOTHING;
    IF NOT EXISTS (SELECT FROM public.collection_evaluation_rosters e
       JOIN public.collection_batches b USING(batch_id) WHERE b.batch_id=r.bid
       AND (e.namespace,e.purpose,e.route_map,e.slot_caps,e.canary_slots,e.max_unique_requests)
         =('evaluation','evaluation_chat_v1',routes,caps,ARRAY[0,1],64)
       AND (b.mode,b.harness_commit,b.scenario_ids,b.models,b.prices,b.budgets,b.experiment_terms_hash)
         =('live',source_commit,scenarios,models_list,zero_prices,caps,terms))
    THEN RAISE EXCEPTION 'Opus Decision 1252 batch differs'; END IF;
    sizes:=sizes||format(' WHEN b.batch_id=%L THEN total<>%s',r.bid,r.slots);
    depths:=depths||format(' WHEN b.batch_id=%L THEN %s',r.bid,r.depth);
    predicates:=predicates||format($check$
      OR (batch_id=%L AND slot BETWEEN 0 AND %s AND model=%L AND mode='live' AND attempt=1
          AND scenario_id=%L||(slot+1)::text AND budget_microusd=%s
          AND deepline_key_id IS NULL AND reward_rate_bps IS NOT DISTINCT FROM 13000)$check$,
          r.bid,r.slots-1,r.model,prefix,r.cap);
  END LOOP;
  IF (SELECT count(DISTINCT v) FROM unnest(names) v)<>1 OR slots_total<>3168
     OR calls_total<>3168 OR budget<>608842080
     OR (SELECT (count(*),sum(slot_count),sum(max_spend_microusd)) FROM pg_temp.eval_1269_windows)
        IS DISTINCT FROM (160::bigint,3168::bigint,608842080::numeric)
     OR (SELECT (count(*),sum(slot_count)) FROM pg_temp.eval_1269_windows WHERE opening)
        IS DISTINCT FROM (1::bigint,2::bigint)
     OR EXISTS (SELECT FROM public.collection_selected_slots WHERE batch_id=ANY(names))
     OR EXISTS (SELECT FROM public.collection_jobs WHERE batch_id=ANY(names))
     OR EXISTS (SELECT FROM public.collection_standing_route_slots
                 WHERE source_batch=ANY(names) OR successor_batch=ANY(names))
     OR EXISTS (SELECT FROM arena_ops.priority_audit JOIN pg_temp.eval_1269_windows USING(scope_sha256))
  THEN RAISE EXCEPTION 'Opus Decision 1252 totals differ or prior activity exists'; END IF;

  INSERT INTO arena_ops.approved_scopes(scope_sha256,purpose,slot_count,max_spend_microusd,enabled)
    SELECT scope_sha256,purpose,slot_count,max_spend_microusd,false FROM pg_temp.eval_1269_windows
    ON CONFLICT (scope_sha256) DO NOTHING;
  IF EXISTS (SELECT FROM pg_temp.eval_1269_windows w LEFT JOIN arena_ops.approved_scopes a USING(scope_sha256)
              WHERE (a.purpose,a.slot_count,a.max_spend_microusd)
                    IS DISTINCT FROM (w.purpose,w.slot_count,w.max_spend_microusd)
                 OR (a.enabled AND NOT w.opening))
  THEN RAISE EXCEPTION 'Opus Decision 1252 scope differs'; END IF;

  SELECT string_agg(quote_literal(v),',' ORDER BY i) INTO suffix FROM unnest(names) WITH ORDINALITY AS t(v,i);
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
      revised:=sizes||before_size;
      patched:=CASE WHEN strpos(body,revised)>0 THEN body ELSE replace(body,before_size,revised) END;
      IF cardinality(string_to_array(patched,revised))<>2
      THEN RAISE EXCEPTION 'Opus Decision 1252 unexpected size guard'; END IF;
      IF expected=2 THEN
        revised:=depths||before_depth;
        IF strpos(patched,revised)=0 THEN patched:=replace(patched,before_depth,revised); END IF;
        IF cardinality(string_to_array(patched,revised))<>2
        THEN RAISE EXCEPTION 'Opus Decision 1252 unexpected turn guard'; END IF;
      END IF;
    ELSE
      anchor:=last_pin; revised:=suffix||','||last_pin;
      IF cardinality(string_to_array(body,anchor))<>expected+1
      THEN RAISE EXCEPTION 'Opus Decision 1252 admission predecessor differs in %',fn; END IF;
      patched:=CASE WHEN strpos(body,revised)>0 THEN body ELSE replace(body,anchor,revised) END;
    END IF;
    IF EXISTS (SELECT FROM unnest(names) v WHERE cardinality(string_to_array(patched,v))<>expected+1
               OR (patched<>body AND strpos(body,v)>0))
    THEN RAISE EXCEPTION 'Opus Decision 1252 partial or duplicate roster in %',fn; END IF;
    IF patched<>body THEN EXECUTE patched; END IF;
    IF (SELECT to_jsonb(p)-'prosrc' FROM pg_proc p WHERE p.oid=fn) IS DISTINCT FROM attrs
       OR pg_get_functiondef(fn) IS DISTINCT FROM patched
    THEN RAISE EXCEPTION 'Opus Decision 1252 function attributes changed in %',fn; END IF;
  END LOOP;

  SELECT pg_get_expr(conbin,conrelid) INTO STRICT body FROM pg_constraint
   WHERE conrelid='public.collection_jobs'::regclass AND conname='collection_synthetic_key_scope' AND contype='c';
  SELECT count(*) INTO registered FROM unnest(names) v WHERE strpos(body,v)>0;
  IF registered NOT IN (0,cardinality(names)) THEN RAISE EXCEPTION 'Opus Decision 1252 partial job constraint'; END IF;
  IF registered=0 THEN
    ALTER TABLE public.collection_jobs DROP CONSTRAINT collection_synthetic_key_scope;
    EXECUTE format('ALTER TABLE public.collection_jobs ADD CONSTRAINT collection_synthetic_key_scope CHECK ((%s)%s) NOT VALID',
                   body,predicates);
  END IF;
END $register$;

DO $restore_acl$
DECLARE state record;
BEGIN
 SELECT * INTO STRICT state FROM eval_1269_acl;
 IF NOT state.had_create THEN REVOKE CREATE ON SCHEMA public FROM lab_arena_owner; END IF;
 IF (SELECT nspacl FROM pg_namespace WHERE nspname='public') IS DISTINCT FROM state.nspacl THEN
   RAISE EXCEPTION 'public schema privileges changed';
 END IF;
END $restore_acl$;
NOTIFY pgrst,'reload schema';
COMMIT;
-- Scan earlier jobs without the access-exclusive lock. A failed scan leaves every window closed.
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
DO $open$
BEGIN
  IF NOT EXISTS (SELECT FROM pg_constraint WHERE conrelid='public.collection_jobs'::regclass
                  AND conname='collection_synthetic_key_scope' AND contype='c' AND convalidated)
     OR EXISTS (SELECT FROM public.collection_selected_slots JOIN pg_temp.eval_1269_windows USING(batch_id))
     OR EXISTS (SELECT FROM public.collection_jobs JOIN pg_temp.eval_1269_windows USING(batch_id))
     OR EXISTS (SELECT FROM arena_ops.priority_audit JOIN pg_temp.eval_1269_windows USING(scope_sha256))
  THEN RAISE EXCEPTION 'Opus Decision 1252 opening drift or prior activity'; END IF;
  UPDATE arena_ops.approved_scopes a SET enabled=true FROM pg_temp.eval_1269_windows w
   WHERE a.scope_sha256=w.scope_sha256 AND w.opening AND NOT a.enabled;
  IF (SELECT count(*) FROM arena_ops.approved_scopes a JOIN pg_temp.eval_1269_windows w USING(scope_sha256)
       WHERE a.enabled AND w.opening)<>1
     OR EXISTS (SELECT FROM arena_ops.approved_scopes a JOIN pg_temp.eval_1269_windows w USING(scope_sha256)
                 WHERE a.enabled AND NOT w.opening)
  THEN RAISE EXCEPTION 'Opus Decision 1252 must open exactly 1 pairs'; END IF;
END $open$;
DROP TABLE pg_temp.eval_1269_windows;
COMMIT;
