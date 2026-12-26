-- Poet sales-fresh-2026-12-25. Register 1920 slots in 4 batches and 100 exact windows. Open only the 2 first-wave pairs.
-- templates 9e322ba8b89937e91b113e95298f2de0ef8ebf7de44e0e2a6afeb50ee1596a46
-- design    6d7372283f096910939ece870810474ea6acd52c8d9db4f0ea781c09d3d1a93f
-- Opens 2 windows, 4 slots, at most $0.030146 of SN71 provider charges.
-- Written by scripts/prepare_sales_study.py from 1182 to 1184. It selects, claims and dispatches nothing.
BEGIN;
SET LOCAL search_path=pg_catalog;
SET LOCAL lock_timeout='5s';
SET LOCAL statement_timeout='60s';
SELECT pg_advisory_xact_lock(hashtextextended('lab-arena-claim-control',0));
SELECT pg_advisory_xact_lock(hashtextextended('collection_refill:finney:71',0));
SELECT pg_advisory_xact_lock(hashtextextended('collection_claim:finney:71',0));

CREATE TEMP TABLE eval_1191_acl ON COMMIT DROP AS
 SELECT nspacl,has_schema_privilege('lab_arena_owner','public','CREATE') AS had_create
 FROM pg_namespace WHERE nspname='public';
GRANT CREATE ON SCHEMA public TO lab_arena_owner;

CREATE TEMP TABLE eval_1191_windows (
  scope_sha256 text PRIMARY KEY CHECK(scope_sha256 ~ '^[0-9a-f]{64}$'),
  batch_id text NOT NULL, purpose text NOT NULL, slot_count integer NOT NULL,
  max_spend_microusd bigint NOT NULL, opening boolean NOT NULL
) ON COMMIT PRESERVE ROWS;

DO $register$
DECLARE
  inventory constant text := $pins${"bid":"pool-75197f05d0aca2323758512c20417e7e59b647d53222880eb44870aa93a549e3","cap":11908,"depth":1,"model":"meta/muse-glimmer-1.5","route":"deepinfra/fp4","scopes":["8158e56aeef880d7f2a2ccc81fad5181f2d5eaf662d722ddbe23f42e912e53e1","d6e0e86b585ef2f65f4e86edcac4647157b7e0efeb530e6593cd26cda20ddb16","ff4845b82de10ca036d7b9c65ef161d17a80043303cfef0f0927406936e8521d","053912fd9f8f3fc6da36bfb698c7208e3e80fc6abf52eb8bdbf0c516d502df29","4b13591c37d876a6f8997e7b004caa5bc4867db1fea0798ce370f736e1208bd0","097ee255bb1c13357a927dde2ac176e242d007c82551f134f630b5d643de10af"],"slots":100,"wave":1}
{"bid":"pool-42b30e5c27a51d556c0baf4f9054c3b3882f76ee2a1a78e28aecfcc01d9aff5a","cap":3165,"depth":1,"model":"mistralai/mistral-5-flash","route":"mistral/zdr","scopes":["8e437939282b04d9811a481e7de513b895c688a85a424a2bfd4626b1c276aff4","2741348525ec378b42716ccf0ea8e5890d4885b391bd8b7f7060000b2c42c236","47054afb3a3405a58c57c1c72f96568d3be144b65d3f2994538a5f22be0dc5c9","ed8b2779d67bbfc087fc7db31a299f7dc90200fda51f1bb0e6ce93435647799c","170f2870361754ff798326203388edfa0c676f75fdf6fa0ec9dc9fd91c21964e","8618b96980a568225145e6911f4eb036a5c6debf360208df2c2832a484a438c0"],"slots":100,"wave":1}
{"bid":"pool-3b67bf7835770974bb76b0b7979d2d61b22589c76f2e47e3e56fe7b3910b0406","cap":11908,"depth":1,"model":"meta/muse-glimmer-1.5","route":"deepinfra/fp4","scopes":["73d5d6e959a89dff3290cff769b1698a0a22411c809451081ca8fb8110e12ae2","98535bfa906586de6e5c717a3aae5a71725d381908d0ffb075a21c67c3496137","e481013cf4ed32fc4d05497a2d966931865e6f0fb76771b4ac865eb579ccda78","2571b64c2a969e1dd5e0a8e6d8bcec47c4a448226928ad6020e5dbb9a35db3da","a3014938df7a17dfb63203a004fd71cee5dc6a08ac212427b5f397a05915ba3c","d88e3a9adf2740abdad02a9c320713db3786f710206cce2ce45200c8b48cbf9d","a656b922e2fd265e85de42149f42a46360b550fec355bc8da06d51dd58ce36ec","7185109dd684ac3cdb5dd9aaf8399017d0b9d8d25431316b5f3ec7000c6a1e18","dc5a7bfe96779f0cf28d82ba415c9f73ba86c2ee648f11bb67ee411a0b8ee6a7","b23af52483988d1eceba362818ef619a1cf6842ce67d4268ab72a9128862bc10","55d1b5ec59e243f99c7109bb684edda86bc4354a33caded52e1e9488d179dd73","81145e2a448abbf9f19b750dcda337f71e1c83757b11404e2a0543b1d08caf84","a8e98318a1d6ab28a38111c49a19e579742d592a8e916fe951055de181140734","bd958d1f56365d6eab7852a82e090d42b55f35fbd6f7a2035e2b1bd79c689163","13de90baea813c74621b47688f8e3d71aab90069395863581521436b425ba3e8","52673038ce94736f5b0fe1a47dcf7bde8b509ffdc90b1a26568ffe0cf0605a43","0095fe43c53d9cf36a2b59f260445be43496a38ec4eebd0fbb138e631430d3f6","baa17c7a4f751d28730909dc46800e229ff79cc01be4075179a7dc97722dbbab","11f252cbfbfa66a085f484b72d4e4b097b50da07f0ffc5e799999d35e29d3c09","a53845e3fdcdacb8cb6cb33182ca0a8469c70251d07bd687a452425a606b25fa","0a929b51ae3c2cecde6733e08044d8fe0b9b918258430ddfe091e8c755309497","2900bd78026b32e174cd8eb93105105c60269e4d081ba4cc84616d703ddfafe7","466860d5370f6f9b6e9d2a050e8576c491b8514054b14357e1da8eec443095c4","2270a3cf27372d106a9706354a3cf1c4dbc6ace1a43c4d048977a4d19c6cda9d","e01a35731fb5acf3021df3cbbd5b51658f93bb137053c9907a5a8ac78b3d5d7d","b74655603a908882eb1aeb3a18df5549b7550be11c7147e15c82633d64ad4b3b","c113b4da17daf1518989188009060d7631a6ae349b3de0294cc2414a3c54aa64","3d1b237b801292af02f65c8a8e9c0836319055857f4704a2db1a42739e8d62ba","949ec028d1d7c1667c2a57ddd1e58c8bfef4f497a3958d0e0c51152f9dda99df","e2d2de2aa7bd43b8b192230bb91bdf26717b68a8de93dc0fe56bcb1857a7824a","d4c1ad7095e2a7526be6f065df891cdad5222e400de00027a515b3bacf3a7fc6","01045c0e9af12f2c6689b7838df43be8f329ccd3fa099408d2df95bd64c3ad75","56f86d000193eebf438dea5166844dfcfaeb129050be34613bf014b350917d8b","2fb8d1ad71c859c9cd4dc23fba4e14bbc5889915fa75fae64132de667345bdce","10f6cbd70485e061ec3ad5344ccdd41767f325e60cdfdacbecb2bc86bfa11d8f","9a9e20165a8db155aaef3e86b8b3229b32dc5177371a6b91d44feb297deab0e6","05e5101f454033b3f01116dccffb675fad52c0aa8f4856a674dcf0701de418b8","c55d53314b58bf1b99600eb3f4f64f89264a3d6cbff6109118aa84879a6c5a57","c06aac7a475af9c48bc478b3ef0c8f4d76a1166d9c48e561cfe190984023b2b6","17333ac6236714fe11b688de4135ed6ae5e54418658446a251c3d3d6155ef84e","d9ffa979780b944f9bcfa7b4305031ffa298df5351922115972e29970c05ba1c","44b591fa481cb3e18ffdca7afc63d993bbf6d55ffc01fd0a351f2c592284a95e","ae92e6888a237ca9ec94f91189adc7b5318a0d703f70ae51a9aa8ffd48486e65","ca7f086810520653a7d3908cdc4d31f27966e6e5fc7a31c0d6e43f9fc91896f8"],"slots":860,"wave":2}
{"bid":"pool-d656826a9d7f44e71a0dc33dc70b6ce82783fb0e035c351908e9438d53e3995f","cap":3165,"depth":1,"model":"mistralai/mistral-5-flash","route":"mistral/zdr","scopes":["222f0cec45954d1749f0d7675002aba31efbd20691013293b0ccdbcaf514256b","4741d8e93f0c586a35ce3a6d0a0ac1a444d0ed21e503e856148099117f107a0f","9db4c2491400cea41249a26da985e83b655592a61655af159cfee538ca5482d1","ab5dd9a9e74e8f11567a539d5a7a624c5f27eb71747f957da1cba8a0d08da79b","c14c34a3ec919560c77218c1b9ec88a2528f124e22eaf098104cdbbc2dbb34c9","2ae89934741e1f26e689d3367a247ea716f4f7178ab755f12784487c47a15002","235aae06b50d5eaa706adb1621c9b694b9815a0c2e374102e8963ffcdb9700ee","81b279db6811013c98b64069bd0f246cb91596b362e61e6c38de6743588845ee","89a0979325e724dafbe0586b65a1caf70073222c60916874c3180566f4049ad2","835905e4f2a3ddf80cf0c4bec0e268c56f54519f7a061ea7791eb48b4f032415","b4654c0a958bd9ece7cfec06290bc9a7a243c7f4249b98f90fdc1820920d1f0c","d8364cb2053e8922a7c52397d761c8e5cfbf0463f29d28956c9350080fa1d536","64217fdd6d1d2b2d533fe5a7666fc62a26145cb51084ddd20555a0edf100d237","b98b4ae1566900be7191ffbd2edf5d9bb950cb2cde8787cedce3dfc12e24b949","c455491b50863aef7c04668dfe90ccb5b78d2d1ab2c1e898694ca3e0468d1e05","1398a39082ffe552f58b6a85da783daac5b714bd7ffe2f46a191c2b08aacef23","b35316e5d46dbb002e8539265e906111448ffd3da6d1ebc468aa08e5bc134556","34a00b12294657e5730137ddfc01bf53243737c1354c14a25ab4123890df4ff1","7c25ac8e812f7f0938bdfa4ada0a78df3daf37c3579c31a47a0dbbf2775b2e91","9b857197551ba911f0c0baa17d6fe6e9c6a0df8959b2c51161246af3c45bb393","a816353c8ce3cc0b62d668bb9965139efb13f853e003c61cc63b5fe559ca6dfb","457c0409022c2f3f75fcf7c40273563a3f1300f8718a752dec6bb97affd61697","6fc7aaa53b0abcd688b8fe6c26d62dccb271435874086cf5f578e56943850ba6","2d769db6f8ea16f21036bc56cc9bf28bf4675984dad76eb3ddc959c145d67e5d","5914ff5106c9e060b153f5806e6488992605b5633f629655c3fad0a706c3ba84","29c1a0f5f779a4f2c43474ee36c7e31f2ba6abbd8ba3cba252047d015b7eeb0f","efb4298a8463ba957cacb95b2ee7dd00b4c031cc940ac7dc2ef13b35f09b741f","2e63bb3b200fa1f373a1c61bc49dbda54079219d3077d30276c1dc3a1f226f1b","8cf1210a73d1cd2cf94885b9a974885b5c835ff7f61e9edf6565878b22008e78","280e0228afd6de274a98dc12f86ce2bf66cf768530f7d2d9fe71f8629bc0166d","a3b092e4feba4d2f796d03de7027fe4cfc200da133e8c9dbb39d471e07dd0c15","4d269f705b7b538040c9d1684354363c18d729cdb20f442c9a624a83c7ee0269","a601c1775b2ed3cf4430de94c087360fdbe953f5f58c7d2c83d165883f76e8ef","97a2801678516afd67297fece2f0359c3f5e3d830df0ab01cbb83f5cc1ae73f7","9ec8422b77fabbe2e42d783824c3ed35dbf70fa6119430c54b26538c58989300","33c50c80b293d9fbd46fc20252da62f9ff14109923adb150c2d7005c291e161c","6b0a85053c6596a8dfa362f54ee9ef31291414db4d36f50e8fe0251676bfd05a","7812dac1e41881185fb88ae76551191ec0686cb61fbe79cc5fc801db18bdae3b","956a32c9091ade51f628d910030564529ee33d3eaa7bc5db55b0d0530fba0ca4","069f9bfb43d23c6603f1db363c6eec2d1062c342c4adfb67d10c7d2960c7ef11","95d6e09c15779f4f54673749f0853528b37ab1a19bbf57dde26345cfd3ca86be","a28684190d66ff017b9610ef6f3012af849152a6eadad4f6d040d03fccab372c","79cd14c7d722c28d84a1ed9189d80af63353450d0aae7bf954c98e10cde0d1a4","01be325c296f47b9690c66f370cbd9340ef492a2d52868849390d3a8a982157b"],"slots":860,"wave":2}$pins$;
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
  IF encode(sha256(convert_to(inventory,'UTF8')),'hex')<>'dd55a10efa0244b2727e853c508bcba5905edfe935ef5d229d0fa4bdcef09452'
  THEN RAISE EXCEPTION 'Fresh writing 832 registration digest differs'; END IF;
  IF NOT EXISTS (SELECT FROM public.collection_selected_slots)
  THEN RAISE EXCEPTION 'Fresh writing 832 requires existing selections'; END IF;

  FOR r IN SELECT v.* FROM regexp_split_to_table(inventory,E'\n') line
    CROSS JOIN LATERAL jsonb_to_record(line::jsonb) v(
      bid text,wave integer,depth integer,model text,route text,cap bigint,slots integer,scopes text[])
  LOOP
    IF r.bid IS NULL OR r.bid !~ '^pool-[0-9a-f]{64}$' OR r.model IS NULL OR r.route IS NULL OR pairs->>r.model IS DISTINCT FROM r.route
       OR r.wave NOT BETWEEN 1 AND 3 OR r.depth NOT BETWEEN 1 AND 5 OR r.slots<2 OR r.cap<1
       OR cardinality(r.scopes)<>1+(r.slots-2+19)/20
    THEN RAISE EXCEPTION 'Fresh writing 832 invalid batch'; END IF;
    names:=array_append(names,r.bid);
    slots_total:=slots_total+r.slots; calls_total:=calls_total+r.slots*r.depth; budget:=budget+r.slots*r.cap;
    prefix:=format('SalesFreshWritingw%sd%s-s',r.wave,r.depth);
    caps:=jsonb_build_object(r.model,r.cap); routes:=jsonb_build_object(r.model,r.route);
    zero_prices:=jsonb_build_object(r.model,0);
    SELECT jsonb_agg(prefix||i::text ORDER BY i),jsonb_agg(r.model ORDER BY i)
      INTO scenarios,models_list FROM generate_series(1,r.slots) slots(i);
    INSERT INTO pg_temp.eval_1191_windows
      SELECT id,r.bid,format('Fresh writing 832 (sales-fresh-2026-12-25) wave %s depth %s %s part %s',r.wave,r.depth,split_part(r.model,'/',2),i),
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
    THEN RAISE EXCEPTION 'Fresh writing 832 batch differs'; END IF;
    sizes:=sizes||format(' WHEN b.batch_id=%L THEN total<>%s',r.bid,r.slots);
    depths:=depths||format(' WHEN b.batch_id=%L THEN %s',r.bid,r.depth);
    predicates:=predicates||format($check$
      OR (batch_id=%L AND slot BETWEEN 0 AND %s AND model=%L AND mode='live' AND attempt=1
          AND scenario_id=%L||(slot+1)::text AND budget_microusd=%s
          AND deepline_key_id IS NULL AND reward_rate_bps IS NOT DISTINCT FROM 13000)$check$,
          r.bid,r.slots-1,r.model,prefix,r.cap);
  END LOOP;
  IF (SELECT count(DISTINCT v) FROM unnest(names) v)<>4 OR slots_total<>1920
     OR calls_total<>1920 OR budget<>14470080
     OR (SELECT (count(*),sum(slot_count),sum(max_spend_microusd)) FROM pg_temp.eval_1191_windows)
        IS DISTINCT FROM (100::bigint,1920::bigint,14470080::numeric)
     OR (SELECT (count(*),sum(slot_count)) FROM pg_temp.eval_1191_windows WHERE opening)
        IS DISTINCT FROM (2::bigint,4::bigint)
     OR EXISTS (SELECT FROM public.collection_selected_slots WHERE batch_id=ANY(names))
     OR EXISTS (SELECT FROM public.collection_jobs WHERE batch_id=ANY(names))
     OR EXISTS (SELECT FROM public.collection_standing_route_slots
                 WHERE source_batch=ANY(names) OR successor_batch=ANY(names))
     OR EXISTS (SELECT FROM arena_ops.priority_audit JOIN pg_temp.eval_1191_windows USING(scope_sha256))
  THEN RAISE EXCEPTION 'Fresh writing 832 totals differ or prior activity exists'; END IF;

  INSERT INTO arena_ops.approved_scopes(scope_sha256,purpose,slot_count,max_spend_microusd,enabled)
    SELECT scope_sha256,purpose,slot_count,max_spend_microusd,false FROM pg_temp.eval_1191_windows
    ON CONFLICT (scope_sha256) DO NOTHING;
  IF EXISTS (SELECT FROM pg_temp.eval_1191_windows w LEFT JOIN arena_ops.approved_scopes a USING(scope_sha256)
              WHERE (a.purpose,a.slot_count,a.max_spend_microusd)
                    IS DISTINCT FROM (w.purpose,w.slot_count,w.max_spend_microusd)
                 OR (a.enabled AND NOT w.opening))
  THEN RAISE EXCEPTION 'Fresh writing 832 scope differs'; END IF;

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
      THEN RAISE EXCEPTION 'Fresh writing 832 unexpected size guard'; END IF;
      IF expected=2 THEN
        revised:=depths||before_depth;
        IF strpos(patched,revised)=0 THEN patched:=replace(patched,before_depth,revised); END IF;
        IF cardinality(string_to_array(patched,revised))<>2
        THEN RAISE EXCEPTION 'Fresh writing 832 unexpected turn guard'; END IF;
      END IF;
    ELSE
      anchor:=last_pin; revised:=suffix||','||last_pin;
      IF cardinality(string_to_array(body,anchor))<>expected+1
      THEN RAISE EXCEPTION 'Fresh writing 832 admission predecessor differs in %',fn; END IF;
      patched:=CASE WHEN strpos(body,revised)>0 THEN body ELSE replace(body,anchor,revised) END;
    END IF;
    IF EXISTS (SELECT FROM unnest(names) v WHERE cardinality(string_to_array(patched,v))<>expected+1
               OR (patched<>body AND strpos(body,v)>0))
    THEN RAISE EXCEPTION 'Fresh writing 832 partial or duplicate roster in %',fn; END IF;
    IF patched<>body THEN EXECUTE patched; END IF;
    IF (SELECT to_jsonb(p)-'prosrc' FROM pg_proc p WHERE p.oid=fn) IS DISTINCT FROM attrs
       OR pg_get_functiondef(fn) IS DISTINCT FROM patched
    THEN RAISE EXCEPTION 'Fresh writing 832 function attributes changed in %',fn; END IF;
  END LOOP;

  SELECT pg_get_expr(conbin,conrelid) INTO STRICT body FROM pg_constraint
   WHERE conrelid='public.collection_jobs'::regclass AND conname='collection_synthetic_key_scope' AND contype='c';
  SELECT count(*) INTO registered FROM unnest(names) v WHERE strpos(body,v)>0;
  IF registered NOT IN (0,cardinality(names)) THEN RAISE EXCEPTION 'Fresh writing 832 partial job constraint'; END IF;
  IF registered=0 THEN
    ALTER TABLE public.collection_jobs DROP CONSTRAINT collection_synthetic_key_scope;
    EXECUTE format('ALTER TABLE public.collection_jobs ADD CONSTRAINT collection_synthetic_key_scope CHECK ((%s)%s) NOT VALID',
                   body,predicates);
  END IF;
END $register$;

DO $restore_acl$
DECLARE state record;
BEGIN
 SELECT * INTO STRICT state FROM eval_1191_acl;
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
     OR EXISTS (SELECT FROM public.collection_selected_slots JOIN pg_temp.eval_1191_windows USING(batch_id))
     OR EXISTS (SELECT FROM public.collection_jobs JOIN pg_temp.eval_1191_windows USING(batch_id))
     OR EXISTS (SELECT FROM arena_ops.priority_audit JOIN pg_temp.eval_1191_windows USING(scope_sha256))
  THEN RAISE EXCEPTION 'Fresh writing 832 opening drift or prior activity'; END IF;
  UPDATE arena_ops.approved_scopes a SET enabled=true FROM pg_temp.eval_1191_windows w
   WHERE a.scope_sha256=w.scope_sha256 AND w.opening AND NOT a.enabled;
  IF (SELECT count(*) FROM arena_ops.approved_scopes a JOIN pg_temp.eval_1191_windows w USING(scope_sha256)
       WHERE a.enabled AND w.opening)<>2
     OR EXISTS (SELECT FROM arena_ops.approved_scopes a JOIN pg_temp.eval_1191_windows w USING(scope_sha256)
                 WHERE a.enabled AND NOT w.opening)
  THEN RAISE EXCEPTION 'Fresh writing 832 must open exactly 2 pairs'; END IF;
END $open$;
DROP TABLE pg_temp.eval_1191_windows;
COMMIT;
