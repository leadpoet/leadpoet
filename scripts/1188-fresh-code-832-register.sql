-- Poet sales-fresh-2026-12-25. Register 2560 slots in 8 batches and 138 exact windows. Open only the 4 first-wave pairs.
-- templates f3ff004f8c5cbe0a150c36177363ba3afe28e9811d99453974de38ffa493d025
-- design    1d4e744d59136826bceb9cbf98ad5e0b5c4bcfea49e2422db1f36e150967a124
-- Opens 4 windows, 8 slots, at most $0.099744 of SN71 provider charges.
-- Written by scripts/prepare_sales_study.py from 1182 to 1184. It selects, claims and dispatches nothing.
BEGIN;
SET LOCAL search_path=pg_catalog;
SET LOCAL lock_timeout='5s';
SET LOCAL statement_timeout='60s';
SELECT pg_advisory_xact_lock(hashtextextended('lab-arena-claim-control',0));
SELECT pg_advisory_xact_lock(hashtextextended('collection_refill:finney:71',0));
SELECT pg_advisory_xact_lock(hashtextextended('collection_claim:finney:71',0));

CREATE TEMP TABLE eval_1188_acl ON COMMIT DROP AS
 SELECT nspacl,has_schema_privilege('lab_arena_owner','public','CREATE') AS had_create
 FROM pg_namespace WHERE nspname='public';
GRANT CREATE ON SCHEMA public TO lab_arena_owner;

CREATE TEMP TABLE eval_1188_windows (
  scope_sha256 text PRIMARY KEY CHECK(scope_sha256 ~ '^[0-9a-f]{64}$'),
  batch_id text NOT NULL, purpose text NOT NULL, slot_count integer NOT NULL,
  max_spend_microusd bigint NOT NULL, opening boolean NOT NULL
) ON COMMIT PRESERVE ROWS;

DO $register$
DECLARE
  inventory constant text := $pins${"bid":"pool-d9b69df6f03e9720b06195508fbc645c392213519d2ee2453b46400fca2be941","cap":12221,"depth":1,"model":"meta/muse-glimmer-1.5","route":"deepinfra/fp4","scopes":["1f8fc5b81785a9adf2dee7f44e999d0780b7e703501a29099673179acc127edf","e4321f0f90762973e2f32eda3ac359f289cf3ee44742082fa2b012a1806153e6","d442d86c9c75f272fe29317332a084a6dc1b5ba47cd20d3dd8a448015de4981e","1fdec07653244a812658bdbea2868789651602b4b8e64174947155d2c976e6e1","6868340782245a2d319e7592243b44f847cf3e4345cca2cccc3f4f3a3832ccaa"],"slots":70,"wave":1}
{"bid":"pool-9e20223c8a304699398cf69241b478902af5f64e776f1f5370ce2fc7faedbe7f","cap":3275,"depth":1,"model":"mistralai/mistral-5-flash","route":"mistral/zdr","scopes":["581633171042be9c4fe49d991cced1407d07af833da509d985586e3c3136cef5","32b0e2ee691b253440fa8beed759ee6343c8cdac85756a28513703fe83b1ed48","d28b2c1e20431cf35bc3a1782b20274e0fb6d0809b2e3d5f80f617d132319f72","4a2bad42a58d53e47eb4bb101e5126ad7ce6b8b9d4998432f31020e6d81b75bb","835c8b6e6be65e1cc7e2fb5c57d266c52536088e926e8c3f097bd3a6af5062d4"],"slots":70,"wave":1}
{"bid":"pool-5c6fdf73579cf58f6ce61ad7d9d8a6bad10b8abc0d3bf1a2ca3bfd5886dc772b","cap":26949,"depth":2,"model":"meta/muse-glimmer-1.5","route":"deepinfra/fp4","scopes":["3ea2c307465c568f2c0099ad0d1bbb392044b3912b3251aefbd8dafb2fbb92db","5edc072d5d1ea98b9cb7336e61ab3913435026eca360f9f87fe1b6022156df46","6d80ec7ac35b20b17b16eecac7a729dcafed0161bd8bde6473f520e32107b0fa"],"slots":30,"wave":1}
{"bid":"pool-60dd03728e98d72268cd96d39a5ff9c1254489eb3ad4a3e967c9ec093c53e3a4","cap":7427,"depth":2,"model":"mistralai/mistral-5-flash","route":"mistral/zdr","scopes":["c3ef3df143e1d4ed0716ccb1d84cd65eb25c2695fcc54fa6af0ee5e4d96e9177","60cb6fc509118530b5e15cdf3f8af27fab80c0b8694a3a9d21b279fe5925dadc","9971453448d327efa2bafa5ede81fd937fd1ea0930c2aefb32d2c0f6787b0e35"],"slots":30,"wave":1}
{"bid":"pool-678d15110adebf1aa81370e45eb8c0b015fe132cef98c1d556b48e17dbc2b510","cap":12221,"depth":1,"model":"meta/muse-glimmer-1.5","route":"deepinfra/fp4","scopes":["91cd913b18e32724d35b80238c09f4ede6ea08d2b8d20764cc33dd453277995f","1dfc2cbca2c9df786ce58d8c86b8952f3beda14eba3f83a46f93fdaf72ac4dcf","0540403eff8c3a20f598706aacb6997296bc5cbd98b7570c6eaae07bed7c8022","c63887ad5174c84777b47545d01e032d58cec9ba0ee40a316394e04e3bd17bd3","1b1a9a70fc510a0745b087959c9e2d156f40da4505394a68c5590ffb068d0967","b98e8bc8272639c0350caf934904bdd32d114fe0beeca639626090eb94cead4b","b98dde70f7899e34219ae4b5063289cac8cb5ea0ea26a442f5de0c8e60e58181","244bbaf6ca94d257c512bf1c73ed54b724b62d4993e20146db2db3371e2d6da7","600fa3fd99e9aff35e2729120f3cc794b332eca91332fab81e00046c9dd08953","860ba4d731cae7dd8d7d723c49bdb9e2e3656375e1bd76318c72316e2aee11f4","f6df08336f336bf31513ef2c0048198a836ba586bfcbf3e0fa6966e3b2f4caf3","44c66eb602e5181d7825cdebda1ceac3fd984004a86456a58a8f289eda06f2f9","7436ce6d624e4207e8647ee261843547ee98c3482f261f3820eb3a2acf818a50","55571cc9b1af9c9cb74c52cbcde78c41a5b70acb43d99a6bcbe9b4f2076998e7","b3e9b6b73c4886267613f5474c8d4dc0c366285d50938036c324308966613fac","24d52ab096b5d838cadb4edce657d61cf9e807146145fa04a76029fef9cc3172","1d017746396a934a455b774946b56f607fc84d55444533c4f3384cbba99588bb","ae83a68ff3eb0fe6fb2cd5e3c4c553f8c9605c3e88f2733e076e43271a8aac22","3dbac54b4f229c5b535d4438103186a7f16570933372eb4b1f5f16b211fd44c8","373b3c59cec1ea2ea9b51952f1d075b3211c4e3fdb90261903287cd50b85cb05","2fe00dfbc80ef1654a36474b8603b790d43457aeb09c5ceeb15bb4acf69c89a0","a8360cfaf0cdfaf280bbd480f90a538d2c893a98ce00f3c6e321ef2c7c6017e8","5f8766057ca24ce8020117e6bb93e688852da3b727182e7f85cc923b40e5c405","a855d815b5a692472bafe5032dd85d83b22ae5bc439f394eda53a0a0e0854ef2","812ac68f3bdf35d3547fad415aa1ed50f22221a7e3a3a629a6e39c954b0c8e22","5de4b79bae222e454689e816dd3af6abe6b5fac5ece0177906821add5dddd132","3324c3af5a50c3c1a0f8b9102287c27222b7626d38fad0d9e432da19c82e1264","4fc4e6f8862bb5871b07cea5a0a1bb32032d0de1fdbe0cecee2632dc0a12d579","f9ed0699f11053d2b3b2e26c20cca9945a1be2b15aa3319570eeeaeb66084283","5c92e7cfc4fd572de490bccb3137e5ed18d14f91056660c539f068032852982d","3a1cd6b96d0d746b3281fe117213037c84e2d71daf2a0cab94994d75b6eee4d7","236a7d3d4086f71888331656e81b3300637635c338c2d88726c8852173dba951","da63ee7da486259c6f8c664a3fdd2d8c3ebad4735261b003f294bd57f7e19dbc","ef14c36877c989d8154d75c2a0c2189cd46a21c1aa6ddf51ddbadd8964662ba6","286499605a364bda19c98f138d0e7b6f60bbd06b74ed225259623b8b397150ba","e85d4da0d5414a5333bc802e6b4e3b6fef6f7d17015c10a9f4915ff1f7041146","7971a9008a3e32fdccb995205554678f30296cee60909ee25a6b2b24bb5c25ee","67f4bf36d00bce66da18e26cdaf38b9a1da8681155febea5b09302478ea33b14","392b6180fb879d85c0fd87e94235105933037587fb25c0b1d20fab1447c39feb"],"slots":762,"wave":2}
{"bid":"pool-41a2578dc5f72f2f025b7de8812816de663b8718ea3fe2539e5acbdc7068cdad","cap":3275,"depth":1,"model":"mistralai/mistral-5-flash","route":"mistral/zdr","scopes":["b57a59e8ee2a56d0a8f2043342e34bc1cb3a31684724ed14dfa34dd5f5793bcc","e7ed7f9c14936db5988b7d70befa6e4d483e804ffd48963f2b75fdc909c92536","6a36935fa2fbbc2cf994e115ab56d960af6ee1479cc018ba97ed0261b6e88a74","1fbe065571ed4e4d9d0401388e2fe7856bdeac447a7d5fd6d9b028e3d8c4a177","24bf29195e6c3799d3f6e7785ec0775ebdf18d679abf7cfa034b1adb5f7bb516","bfbdf54ed1fa773d9a9b85ca7ec721710660a9bbc10b91a2f44d377edc6fdf84","c64ff2f23243a4c9b4eeae2eb7f194507805d3cf26639f2c3f4df0e235e8b210","6b1cc1f89d310c58d0003d266df63172972e6d45c8854daf2d9271681f4c4516","56a56a1b8caf8d6ae8a51f378974e05f12b6e9568deb52521acb941f8660481d","68e5132a06b7ebc50a68ee842c7c568dcaf5edf7e306e13f507c3f3c838887f4","58a9bc12b5e553a4182ccc76cf989d3828d731c934cbcef121bc220bebce961f","95fd07e7c9f199de191294a3243bbfdd8783a6c73e0843d2321a88177fc13501","d588bb4c56c94368d105f9ef8be60a7952722766840904c0a4dc80e9966ef061","77729e8ca289a48cb0be70b0a33a3e38d11513b2069d2ac044519c849c317c78","d537263e559f1eec9ade6821ad77931b4ed9b4581a7fa1be45086007aef2a546","23975ec8b206bf3cc75ec24c1b0ee22423d8a6942ae63be7e8942e32621c5dfe","bbd51ae2b70d16e619284a918d33aeefe99ee894ecea654e8355bab5b10fc0c3","b23a189837d1be44b8dac0bd8fe7d820f79401d419c3209930d441a5cdff2588","21d3018cea6b2c9f0e1b15d8ef08532cee590f62f13ea3f6e2567816060b9764","31d0e8a4d7e36dda0c10ef00cfc890b12edd6756c1d6db8a758652c3980f8ada","26140bca1f511c7e1c1a6f3a9e178e4d5f9a9506e3d8884631d49b8a7a84f926","3c3357546ee75b4cd88d7b5a10b24d64e2ca95b61ed213abc4313ef4759f9af3","9f21575d93355507747ada0b3c1e27a5d68f77ef76a54e8f58084c494a553414","5ead6ca2eeca7d4c71f6e1e8862c593a8685791de8b0e2eab6bec027b8489725","31e49c14c144dd5e815cb2fd972b53ec84355085d41dc71e9ef2b0486ee6e56e","c99a99ce47a02d5a31485933b92682d1869dff99d3cc04bb92c1af1366fb3d55","c74e75bb7cb6f0f69832f2df17993261c19c304aca21bc80b8fccdf343f977ae","ca0ca9d42ce9b50405d4185787f6899572f6edd7a7a91ed273b5c8d28d285d5f","009be353af7c7efec966e343b220abc6e9700230e0f2266587a66b49dc1a7a3b","f8263ae0babfc2eded69daaea742f0b7cd851f09f94baec1c6e624e5d6b59065","0da3734084d00a842f5877072e21783ed9a26ac3f9c946b27bc6235e3500b8b5","2780af578aae32dd62883f7db1aad968a29bcacef8cb5b8d1c2f5c8f5fbac9bb","4e9d2719256dd40a508a8cbfcb48ff3f0ab5bc9be4958ce49f6a4985b6936c87","935b61c4a1d053d7dde7710b566e15a17582d1e9e820e95ebee310247730b79e","e47a4109686cabc57c23bde6d6826c7f7b115e62c3f700c14ae65310e81aa1ef","9aa06fb8f3966e63c3750b0b189bb99e0145ad37307309dc894f42b96e145640","491015b8a37df4413dc0f394105b8d183fca1f7e6fa782ff06d1001411466455","6cc10085226fe3691d343606d7ee2bac4ad09ed88b6e43c4e52659482f20d669","b6578e002f4e4cf2e22eb69043c57bf9db0ac67f7c702b92e9c30bb73964f594"],"slots":762,"wave":2}
{"bid":"pool-d96680f40cf14d630c8825899d3aed9f684925dfa9bd7040aa5c462149a70799","cap":26949,"depth":2,"model":"meta/muse-glimmer-1.5","route":"deepinfra/fp4","scopes":["e89dcadc2051c0137737a177df51bfaef33888c8bc79a13080861604198c57d0","8b198821b7ec9d097718cdd8b834c94d091196949b8511380c337849f64507ce","7ca569633c34b605c87e2c76977c4ad8bb009e131ba0920b4d3ef5e6e860c454","5651451071a9877b7c870c5e13782b539e3ee66dbff0dd0fe6998fb3384c7665","9416e3af22cc4785c5500544aa3a77c021543b477151bc26062230d85643022a","8b2ddc2821865a85785d42aba180010b8f1ee1c5d6768ba43e763fa8c133ffd4","775ec188bc215b413d926252d095a7d7ae43f9f23c4fc43d5bd08473d3973e5c","23e6209623f1a7e2035b824163f3f9de5ec825936d899ca0c618ae8016b55deb","1d5834710738e93905d927830dfc13fff4e39971187ed82cad61a4fb587077da","7b10cf9be448e484e9406fe5b735413b53b5fff3f3cb29ebba8aed27f29b7545","134c87c79c20a4a260c6f95596e95090519ef22e0ab1709e66a6175cde961c52","80abd8d50e953353adf4f29ae12a3e03cc969c46c7fa4d43c08c0fe9e37d54fa","3647eb49953d8c7e5fc1ea72da097485797c1cc28f22bdf057ddc387c3fd76d5","080c5c3f832a8f44fd0a1116c76e9348f8bb65c204b2fbde171c584e0f0d7d36","700e44eaa3bd0e7d1580e51d434d08af2783dd17eb43c93c37fe1e3cadba38ff","6c8d983dd70dce967bad285e9d26ce12ec54f915adca302b44c0324303613143","2a7537c777b1280134b8c56d37074271b5c75b952ad40f408074932e3ad77ad2","7fef7012c5e1ad81f710694acf78f38853f26867b26246e5e72c6441475bb38f","2cacbbb6b993ed67e7caf14e81ecccacc5d96f2ab7623db9f09794870571556c","e7b60eeeabb83d1c79ae668a923deaf92aab795776f6a31f6170bc3f75ba4ed5","64d2a43a167cbbff397e4de6fd742ab94790760ed9d7ba7eced4a35a6d67e787","d255318b55432fd7a4a1bcceaeceea06dda94c05fd4fdbc8aac25b4e27662a84"],"slots":418,"wave":2}
{"bid":"pool-b1b5b1e24815f7da33a386c811c6f21e99c8907f5e5933e9845aa479bfb6d3cb","cap":7427,"depth":2,"model":"mistralai/mistral-5-flash","route":"mistral/zdr","scopes":["f94338b93de00536569debe1e17febc0fc6b0760526b89b683de425fe1821f95","0ec3d7a6315101913e17cf249eeeb84ec534435ca63c59aa21ac20a1c17e24ae","763ddbec22a8eaa7f0184e2f823671c97f796ec90a638773bc364b9e9ac0dbd6","775f73122e1ab1b1aa0282cc5726a21b187074457353ffe3910797a7b53b9b94","39a421154aaef459217b8c1e4c2e14f7c2fc2d25763f1032705561f144205cee","8e68445ccf1790342f1c7fb7f3c25b3f98120ad3358e72b4d69c9bc14898b369","4d5bc393faaa65f485b26f335b7c55c07d564e9e57f2bed45f2b26f61818fd3a","23440ef9c53974b9570cca24cbaa6ae0cb2507cc482c7452fb4f8ffb62fb6fa9","e2742736b88f8be521aa0611cf09f925e3bf4512a24ef6265bd931bb7c8cf9a9","9e95c7ee7f9b314a8022ba78dd5a749ed8b014df0232f38ece5d435a32c7800d","e1a9ce1a0b3895a97497b1c27634268ebe4aecd3fe36c06767823e2b39c95d60","4196242ab6e09986767b263306aa14782ba2dcfcd548bd4670295e3f60355f93","59d30b1518150b9620e8321b347fc9af7445a6d320912f73b7f35bfb0bffa34f","0f297c0f8d39057043dfc4f75900f79e3f8e06354aee7b8e725c0c61534049b0","9c77a0760311fc6100da5c390030fef867988846cd48d5ba43c5e23db22331e4","ecad34d69ad77b03a8ccc5bfa51ea6a415e1f0e7bd28d498028875b2ebc4054a","2a607280b47ffd308274f1f79135d263b2b4ce309e113ccdd7fdcd5c51bd53d3","bb687a1f7de7a08caa78b773645bfe309ae9e4571c6c78280056c45e1cf754a3","9ab1ea92536af57f906062218d625aae59a6e42dac51b3771f97093d6d0954d2","54dbccc7a43057b7f055e97037b24997cf9d1975369d8e7569cb21163f5c8476","32cc277e50a972963eece338b76769bbeb5c39c9b4211e67257fb3e490cf0df7","4b88ec2b19e31d63fa829a8c9ae5d36174d2a51dd40c9ffd6a7f5c5f01aa84fc"],"slots":418,"wave":2}$pins$;
  pairs constant jsonb := '{"meta/muse-glimmer-1.5": "deepinfra/fp4", "mistralai/mistral-5-flash": "mistral/zdr"}'::jsonb;
  source_commit constant text := 'd0dbfe6f8d88a25ff7e567dc8a0f666d041a5007';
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
  IF encode(sha256(convert_to(inventory,'UTF8')),'hex')<>'dd79836ca58f16f1eb6c9bb502e13d889f39573955845d7d5dc088f2bb2c33b2'
  THEN RAISE EXCEPTION 'Fresh code 832 registration digest differs'; END IF;
  IF NOT EXISTS (SELECT FROM public.collection_selected_slots)
  THEN RAISE EXCEPTION 'Fresh code 832 requires existing selections'; END IF;

  FOR r IN SELECT v.* FROM regexp_split_to_table(inventory,E'\n') line
    CROSS JOIN LATERAL jsonb_to_record(line::jsonb) v(
      bid text,wave integer,depth integer,model text,route text,cap bigint,slots integer,scopes text[])
  LOOP
    IF r.bid IS NULL OR r.bid !~ '^pool-[0-9a-f]{64}$' OR r.model IS NULL OR r.route IS NULL OR pairs->>r.model IS DISTINCT FROM r.route
       OR r.wave NOT BETWEEN 1 AND 3 OR r.depth NOT BETWEEN 1 AND 5 OR r.slots<2 OR r.cap<1
       OR cardinality(r.scopes)<>1+(r.slots-2+19)/20
    THEN RAISE EXCEPTION 'Fresh code 832 invalid batch'; END IF;
    names:=array_append(names,r.bid);
    slots_total:=slots_total+r.slots; calls_total:=calls_total+r.slots*r.depth; budget:=budget+r.slots*r.cap;
    prefix:=format('SalesFreshCodew%sd%s-s',r.wave,r.depth);
    caps:=jsonb_build_object(r.model,r.cap); routes:=jsonb_build_object(r.model,r.route);
    zero_prices:=jsonb_build_object(r.model,0);
    SELECT jsonb_agg(prefix||i::text ORDER BY i),jsonb_agg(r.model ORDER BY i)
      INTO scenarios,models_list FROM generate_series(1,r.slots) slots(i);
    INSERT INTO pg_temp.eval_1188_windows
      SELECT id,r.bid,format('Fresh code 832 (sales-fresh-2026-12-25) wave %s depth %s %s part %s',r.wave,r.depth,split_part(r.model,'/',2),i),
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
    THEN RAISE EXCEPTION 'Fresh code 832 batch differs'; END IF;
    sizes:=sizes||format(' WHEN b.batch_id=%L THEN total<>%s',r.bid,r.slots);
    depths:=depths||format(' WHEN b.batch_id=%L THEN %s',r.bid,r.depth);
    predicates:=predicates||format($check$
      OR (batch_id=%L AND slot BETWEEN 0 AND %s AND model=%L AND mode='live' AND attempt=1
          AND scenario_id=%L||(slot+1)::text AND budget_microusd=%s
          AND deepline_key_id IS NULL AND reward_rate_bps IS NOT DISTINCT FROM 13000)$check$,
          r.bid,r.slots-1,r.model,prefix,r.cap);
  END LOOP;
  IF (SELECT count(DISTINCT v) FROM unnest(names) v)<>8 OR slots_total<>2560
     OR calls_total<>3456 OR budget<>28293120
     OR (SELECT (count(*),sum(slot_count),sum(max_spend_microusd)) FROM pg_temp.eval_1188_windows)
        IS DISTINCT FROM (138::bigint,2560::bigint,28293120::numeric)
     OR (SELECT (count(*),sum(slot_count)) FROM pg_temp.eval_1188_windows WHERE opening)
        IS DISTINCT FROM (4::bigint,8::bigint)
     OR EXISTS (SELECT FROM public.collection_selected_slots WHERE batch_id=ANY(names))
     OR EXISTS (SELECT FROM public.collection_jobs WHERE batch_id=ANY(names))
     OR EXISTS (SELECT FROM public.collection_standing_route_slots
                 WHERE source_batch=ANY(names) OR successor_batch=ANY(names))
     OR EXISTS (SELECT FROM arena_ops.priority_audit JOIN pg_temp.eval_1188_windows USING(scope_sha256))
  THEN RAISE EXCEPTION 'Fresh code 832 totals differ or prior activity exists'; END IF;

  INSERT INTO arena_ops.approved_scopes(scope_sha256,purpose,slot_count,max_spend_microusd,enabled)
    SELECT scope_sha256,purpose,slot_count,max_spend_microusd,false FROM pg_temp.eval_1188_windows
    ON CONFLICT (scope_sha256) DO NOTHING;
  IF EXISTS (SELECT FROM pg_temp.eval_1188_windows w LEFT JOIN arena_ops.approved_scopes a USING(scope_sha256)
              WHERE (a.purpose,a.slot_count,a.max_spend_microusd)
                    IS DISTINCT FROM (w.purpose,w.slot_count,w.max_spend_microusd)
                 OR (a.enabled AND NOT w.opening))
  THEN RAISE EXCEPTION 'Fresh code 832 scope differs'; END IF;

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
      THEN RAISE EXCEPTION 'Fresh code 832 unexpected size guard'; END IF;
      IF expected=2 THEN
        revised:=depths||before_depth;
        IF strpos(patched,revised)=0 THEN patched:=replace(patched,before_depth,revised); END IF;
        IF cardinality(string_to_array(patched,revised))<>2
        THEN RAISE EXCEPTION 'Fresh code 832 unexpected turn guard'; END IF;
      END IF;
    ELSE
      anchor:=last_pin; revised:=suffix||','||last_pin;
      IF cardinality(string_to_array(body,anchor))<>expected+1
      THEN RAISE EXCEPTION 'Fresh code 832 admission predecessor differs in %',fn; END IF;
      patched:=CASE WHEN strpos(body,revised)>0 THEN body ELSE replace(body,anchor,revised) END;
    END IF;
    IF EXISTS (SELECT FROM unnest(names) v WHERE cardinality(string_to_array(patched,v))<>expected+1
               OR (patched<>body AND strpos(body,v)>0))
    THEN RAISE EXCEPTION 'Fresh code 832 partial or duplicate roster in %',fn; END IF;
    IF patched<>body THEN EXECUTE patched; END IF;
    IF (SELECT to_jsonb(p)-'prosrc' FROM pg_proc p WHERE p.oid=fn) IS DISTINCT FROM attrs
       OR pg_get_functiondef(fn) IS DISTINCT FROM patched
    THEN RAISE EXCEPTION 'Fresh code 832 function attributes changed in %',fn; END IF;
  END LOOP;

  SELECT pg_get_expr(conbin,conrelid) INTO STRICT body FROM pg_constraint
   WHERE conrelid='public.collection_jobs'::regclass AND conname='collection_synthetic_key_scope' AND contype='c';
  SELECT count(*) INTO registered FROM unnest(names) v WHERE strpos(body,v)>0;
  IF registered NOT IN (0,cardinality(names)) THEN RAISE EXCEPTION 'Fresh code 832 partial job constraint'; END IF;
  IF registered=0 THEN
    ALTER TABLE public.collection_jobs DROP CONSTRAINT collection_synthetic_key_scope;
    EXECUTE format('ALTER TABLE public.collection_jobs ADD CONSTRAINT collection_synthetic_key_scope CHECK ((%s)%s) NOT VALID',
                   body,predicates);
  END IF;
END $register$;

DO $restore_acl$
DECLARE state record;
BEGIN
 SELECT * INTO STRICT state FROM eval_1188_acl;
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
     OR EXISTS (SELECT FROM public.collection_selected_slots JOIN pg_temp.eval_1188_windows USING(batch_id))
     OR EXISTS (SELECT FROM public.collection_jobs JOIN pg_temp.eval_1188_windows USING(batch_id))
     OR EXISTS (SELECT FROM arena_ops.priority_audit JOIN pg_temp.eval_1188_windows USING(scope_sha256))
  THEN RAISE EXCEPTION 'Fresh code 832 opening drift or prior activity'; END IF;
  UPDATE arena_ops.approved_scopes a SET enabled=true FROM pg_temp.eval_1188_windows w
   WHERE a.scope_sha256=w.scope_sha256 AND w.opening AND NOT a.enabled;
  IF (SELECT count(*) FROM arena_ops.approved_scopes a JOIN pg_temp.eval_1188_windows w USING(scope_sha256)
       WHERE a.enabled AND w.opening)<>4
     OR EXISTS (SELECT FROM arena_ops.approved_scopes a JOIN pg_temp.eval_1188_windows w USING(scope_sha256)
                 WHERE a.enabled AND NOT w.opening)
  THEN RAISE EXCEPTION 'Fresh code 832 must open exactly 4 pairs'; END IF;
END $open$;
DROP TABLE pg_temp.eval_1188_windows;
COMMIT;
