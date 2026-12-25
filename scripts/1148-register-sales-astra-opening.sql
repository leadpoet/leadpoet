-- Poet sales-1000-astra-2026-12-25. Register GPT-6.3 Astra (low reasoning, OpenAI, named safety-retention exception) on the corrected Sales 1000 cases.
-- templates 87faa89343b462392eee7538d9aaf5749dddf6a6451479ba28a9ee3b99f12fc0
-- design    d1591058bc748bdbcf8e4549e62ccc1d8a4b256b03311dec4ce9c558f8225ef1
-- Fifteen batches, 1,000 slots, 71 exact windows. Open only the five wave-1 pairs (10 slots).
-- This neither selects slots nor claims or dispatches jobs. Earlier Sales rows stay untouched.
BEGIN;
SET LOCAL search_path=pg_catalog;
SET LOCAL lock_timeout='5s';
SET LOCAL statement_timeout='60s';
SELECT pg_advisory_xact_lock(hashtextextended('lab-arena-claim-control',0));
SELECT pg_advisory_xact_lock(hashtextextended('collection_refill:finney:71',0));
SELECT pg_advisory_xact_lock(hashtextextended('collection_claim:finney:71',0));

CREATE TEMP TABLE eval_1148_acl ON COMMIT DROP AS
 SELECT nspacl,has_schema_privilege('lab_arena_owner','public','CREATE') AS had_create
 FROM pg_namespace WHERE nspname='public';
GRANT CREATE ON SCHEMA public TO lab_arena_owner;

CREATE TEMP TABLE eval_1148_windows (
  scope_sha256 text PRIMARY KEY CHECK(scope_sha256 ~ '^[0-9a-f]{64}$'),
  batch_id text NOT NULL, purpose text NOT NULL, slot_count integer NOT NULL,
  max_spend_microusd bigint NOT NULL, opening boolean NOT NULL
) ON COMMIT PRESERVE ROWS;

DO $register$
DECLARE
  inventory constant text := $pins${"bid":"pool-9449f9bfa8193efbeab0cf069cd9c6ed6d2863daedb96a7ac67b5e5773ebe141","cap":384369,"depth":1,"model":"openai/gpt-6.3-astra","route":"openai","scopes":["9e9cfb5bc46070ccf0506fd238ad4a66921a0a33ebcc061ed8e49537f99d1c1b","efc13e56e91bf44b92ba6e19c2d56d7f07bab75c6a083e5365e1d14cb3b67859","5665087895b356b1b10ea11f5f7b6f52b9ef592359cfd3f42a6e9481c130b121"],"slots":40,"wave":1}
{"bid":"pool-61d3495889b9ec06a73491a9fc1e6f3b11d945c597889a72727d2fbc847e8720","cap":835585,"depth":2,"model":"openai/gpt-6.3-astra","route":"openai","scopes":["e715c232c879c31bfa8055c5dd205506ad21d4ba2880f72418f31ec76ca7b702","984a28cc7e074f6b520b43ee6e36560044cc5b97f5b0151ddbc86ebd59f8f90f","8285014ae62aa54b9a14029329963cd30b87f50fba36c62c1cca560aecceb269","59252cdf414a71a5a8c78a0eadc6f9ddae9f2f2509ea98a80e29a34947e7556b"],"slots":47,"wave":1}
{"bid":"pool-8a7939a0aab5a3149ed3de1287b4546d75f9d0571be7fb5c9b6c13c9c5593504","cap":1353648,"depth":3,"model":"openai/gpt-6.3-astra","route":"openai","scopes":["106f7895543eb7c82d4dd5627207d44d7e75875e0f4e3f54e70c791bb75384c7","dc318f2375a89927406924d13529d0bb16e2ed3b03bcba0d362ef294f232b7be"],"slots":3,"wave":1}
{"bid":"pool-edfbc978022cad4b79c4ec1e10d91bec7504cc1d2324a867a16073266a5c1f23","cap":1938557,"depth":4,"model":"openai/gpt-6.3-astra","route":"openai","scopes":["ac64a053f9725d72cfa3a38c895ab3925b595e3b8849015b1b62d19006addae8","9492d7d86a988b65a132f4fd52074c0b78ca18d5ab71638d31cefbfa6a97b159"],"slots":8,"wave":1}
{"bid":"pool-2b3c9c4d64f1ce721bf119a3167b35653393688abab840f44ad87cd72f11aa1b","cap":2590313,"depth":5,"model":"openai/gpt-6.3-astra","route":"openai","scopes":["e338048cdee148725a9961297353684c7a6233fb561690c21f898d28404b69f7"],"slots":2,"wave":1}
{"bid":"pool-29d5bf963ed8e7304a73e37288b99aa9732743dcd2cc29cce99f812196d20b5c","cap":384369,"depth":1,"model":"openai/gpt-6.3-astra","route":"openai","scopes":["3146ce7c7f5becfeb42d98bd9c61418bdac207aed85ad6c8526117ffc8f27ac8","17e286674c06af83d484834f836672c04a3b3e4c064b89f3598fc71d86d28252","bdeaf2d68217460b20f77dc2928d6c11852bb462ce20ae381cf0da10e9608ff1","92ac91ef86dd3fd36d2db797d00791eaffc35f190e98065ad3298ae495eebaad","60957c6a2ff87e9aa409df8503ffdc57eb705ac858cb458383a1db0d022d6463","8b674dfd5caecc6b4dad5eead7b903b8f4ee04ff18923e89d9435944c1efa39b","a393c501e30cf144c325427cc17597dc565db7daa3397d11ccd803b083c80256","12fcb8b8dfc631e1a5032ca3f6208f9baa3919a40570e9c9c65aabb69a0953ec","0134199112e72671554db668156f73dff52e32500366a11e8a74ee0073825af8"],"slots":157,"wave":2}
{"bid":"pool-c478380a2186a23575b43def3657c70d592ae2ac070376ed6b47eb9ef51a5db6","cap":835585,"depth":2,"model":"openai/gpt-6.3-astra","route":"openai","scopes":["1882273a7e972cc0b62e40d86d2b272c9ca6476439a58bc1583436ab0dc89e9b","112da79bc64d21182fc6787ff87123b1acc834309471897ad48e56ea796d0e53","881e7875acc0647071c38b788b863b87f4133c48cabe93f687e9f648b9cf52ca","1bdf146eac8f02452b5d2f35a50ca53c4c485755084e74829d3ec8c44af5a0c5","8f03bc68d05108ba3094beb4f090b04135b83855a3d20aab8dbd73a909e9195f","4c48c4dd2f916a407bfb9ea952c9069d48df2bb36ad41087b83a98ae3d26e039","551c3e116fe8269331da825652a5a51fbc647486e44cb252115d7a1f049f19cc","ae71367faee73a796878fa965d90e081f99bc4a4eee08baca413e936c4381746","1381d9f08b62432fbc96cfb5dc6e2258a5c101e9708045a6e82dc79d97aebfd2","8393897898992a272730c8c7ed0810fac78a8b012ab94c8c8834ae1ea54efb10","7d14f15d3841a952505f769c9a3f73e0bfbce911a4ec817bddea7ae5469aa4b3"],"slots":191,"wave":2}
{"bid":"pool-7483139dccf7dbc1315e49646c87131754eaa7e444f3d2fac545025abbf9b1a4","cap":1353648,"depth":3,"model":"openai/gpt-6.3-astra","route":"openai","scopes":["af175179b00a37a00b463eccde1b7771779915377c2d68d1f9c4acc53fd8206f","0034b8e1a61aadb94fc1609aaa6c7cfbba300e9390ca77186ce5a409de1a0815"],"slots":12,"wave":2}
{"bid":"pool-91dbe9b1091e98266512160ea3d6031cb525357a8486df594f9516ef3d64731b","cap":1938557,"depth":4,"model":"openai/gpt-6.3-astra","route":"openai","scopes":["a525d33f933a36635e44c311184814156966d119ea220fd7f7bba75dfa441828","fe3cb007d1aa5e4655f8563c04b412624e4bde968e1042dfee632c77ef2ca1c9","f9949a3855f8bf9a58233d72f2d2970f1210ff02875372e56eda7ee7ccd8955b"],"slots":35,"wave":2}
{"bid":"pool-ea369e55dd95238d0eed667491a94e49a61ceb68b7663b16260c5cade5258528","cap":2590313,"depth":5,"model":"openai/gpt-6.3-astra","route":"openai","scopes":["ebd12bcb666f61648977086159401a2b472dd5da2712d587b18327a35e6e4d57","591b5097a379f9b7fe39e71258a3dceb0428232965e827665a6fc1709c248213"],"slots":5,"wave":2}
{"bid":"pool-23195f6e4a0e507651634c19b504a973cb1ba1985973e09103f19e0ca796cc45","cap":384369,"depth":1,"model":"openai/gpt-6.3-astra","route":"openai","scopes":["d5e235c519aad33c2d28140c0f223b031052dcce9bd5c7fbe074e09fda36b81c","92343dc5b310ad2848cffe3983fe6b5d0f305460b72ea2997d387d16fbf60957","8a2a561f078c47a7ae9a2004060345903f72ede788dd4a2044c5b2a3a1399fb5","70355a30051c2bf4153587a7ee4081d59ff209edfa029bc2f2f7b4a0a1bbdf28","2bd82d2f7d6562b85ea02dc8c672e28671f35491bca0fe531081919ea69efc79","6e491986db1424000a90aa378b696a934c6e0af5ac761a4d6de75b5695e52dae","396e86a82fca22c7f6e2ca95c6b979a65d190bf41e7ca6a15526cae772d2594f","562298a97ac808e2f3f617ee4752926c6574cf5ae4b6cd85637c4f6901d8299d","51c4645f47244bcc6965ff171f0a32e7e4e3b5f2ac36b8c921d762022b8da191","ad7c3bd208dac4763e9a3879c6d86603d15e0eb359125801468042de57a57aa9","963789ed68a03360c9942ed624a1b99b69d2deceb50edfeab260521fdfd70dd0"],"slots":197,"wave":3}
{"bid":"pool-097511cb7f6562b54fc0d4115a165cde5bebf1325b0a8c864e7e51aa0c15b530","cap":835585,"depth":2,"model":"openai/gpt-6.3-astra","route":"openai","scopes":["2055c1e0fd55d4c1bfec4b5f70d1947d7e05e40663eb15d075dde4ba135e2f58","dc71aaee8f372cf68fdc175a26539a8cc216c69f42da046f4c18ebb572417518","ab57f20a44699904e38599cbd7c84b942d536a1e07b028d699668af98f26af3e","29e72e1afd8598b0c2d375f4f64b7cce50c40114b1fb3901675763bdfe6bbc24","58531f499d84c740f432ebe4133260944dd122fc2b981e145493aa7e8e1cef02","a824556c69c220574f2170c3e45a8e9a937e3bb7b25718b89c6f648ce6527d08","94358eeaa283e95f4b6505f13d2c5b4a436cd8bb4a1268e8e4e655046d0af50e","511168e7724a77bbcd8806078d73fa39a9fb27d7ec819c5316ed0639bab17713","a11c17cb7f213ddadd804284af63273782bb5899c888b2ba5988c8792ab3027d","e0cfa7452623eb3389f505795904bbdcd28e7f2030b298ee96c0aa4672d5f7de","32731f57c98c2c7e8af9679c8bda39f997a475c1bffe58b689142284587421a7","9b50123885a15a86edbb1bc5656f9d8c306b7bac697d4b63d8532e6f784c01de","227447b468617e5088ecc67009928ecb1ba349245d7898672f00277dfd47156c"],"slots":238,"wave":3}
{"bid":"pool-a02aac5d0de9f3faa89edc898b13e3e8254eafc02a92a8d6da65b9991e6b8c05","cap":1353648,"depth":3,"model":"openai/gpt-6.3-astra","route":"openai","scopes":["ed86451cf7e920b88f34198ec081fad52bb4ca43d62faf45a7e05bb84ddf5a31","83e0a75bf92773bc17729246a296c587c381b12860579fc0dffa59a355475d91"],"slots":15,"wave":3}
{"bid":"pool-63d5e31c8d49c44a7839bfdb9b41a2019d2c630c322aac4bdce5b66abf1801a2","cap":1938557,"depth":4,"model":"openai/gpt-6.3-astra","route":"openai","scopes":["46774ad6c848b6196b5ad33706d9e9d4055e44680a69be5648e6f364c2ff1fd6","5a73bbcb21446ae2a3cdc3f52b8387f72a732397e2ca72849db136c023889286","ccdeb8291c6802ce3f1336d168045af538978aee47e4868287e349787b07d2d2","a0cb6603524787851974c8986bbfde2a135b9fe19731e28ffb517af69ada85bd"],"slots":47,"wave":3}
{"bid":"pool-e0df4a2a569199e37032652b08ba1ca50edeba909ca0d2cb8317dd8d7b8a8534","cap":2590313,"depth":5,"model":"openai/gpt-6.3-astra","route":"openai","scopes":["226a60dda07635ca8dfcb97699b2d65ce2b73b0d7c79982a5b77110b128682f3","77008a2474b27ca1f86230cbb64df1b83ad676eb982e74f94de3f9db748f2b62"],"slots":3,"wave":3}$pins$;
  model_id constant text := 'openai/gpt-6.3-astra';
  route_id constant text := 'openai';
  source_commit constant text := '710f23f26484a49f71d22547100812c91faeea7a';
  terms constant text := 'sha256:1655fcba4ba721aa1559c073e1430853450b1771ebf2dea7c74c5a74c4768df1';
  routes constant jsonb := jsonb_build_object(model_id,route_id);
  zero_prices constant jsonb := jsonb_build_object(model_id,0);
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
  IF encode(sha256(convert_to(inventory,'UTF8')),'hex')<>'b9a661121a65447e26f7661e8c86efda48e55f406f4deb7ee39fd8aa33e0ce98'
  THEN RAISE EXCEPTION 'Sales Astra registration digest differs'; END IF;
  IF NOT EXISTS (SELECT FROM public.collection_selected_slots)
  THEN RAISE EXCEPTION 'Sales Astra requires existing selections'; END IF;

  FOR r IN SELECT v.* FROM regexp_split_to_table(inventory,E'\n') line
    CROSS JOIN LATERAL jsonb_to_record(line::jsonb) v(
      bid text,wave integer,depth integer,model text,route text,cap bigint,slots integer,scopes text[])
  LOOP
    IF r.bid IS NULL OR r.bid !~ '^pool-[0-9a-f]{64}$' OR (r.model,r.route) IS DISTINCT FROM (model_id,route_id)
       OR r.wave NOT BETWEEN 1 AND 3 OR r.depth NOT BETWEEN 1 AND 5 OR r.slots<2 OR r.cap<1
       OR cardinality(r.scopes)<>1+(r.slots-2+19)/20
    THEN RAISE EXCEPTION 'Sales Astra invalid batch'; END IF;
    names:=array_append(names,r.bid);
    slots_total:=slots_total+r.slots; calls_total:=calls_total+r.slots*r.depth; budget:=budget+r.slots*r.cap;
    prefix:=format('Sales1000w%sd%s-s',r.wave,r.depth);
    caps:=jsonb_build_object(model_id,r.cap);
    SELECT jsonb_agg(prefix||i::text ORDER BY i),jsonb_agg(model_id ORDER BY i)
      INTO scenarios,models_list FROM generate_series(1,r.slots) slots(i);
    INSERT INTO pg_temp.eval_1148_windows
      SELECT id,r.bid,format('Sales 1000 Astra (sales-1000-astra-2026-12-25) wave %s depth %s part %s',r.wave,r.depth,i),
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
    THEN RAISE EXCEPTION 'Sales Astra batch differs'; END IF;
    sizes:=sizes||format(' WHEN b.batch_id=%L THEN total<>%s',r.bid,r.slots);
    depths:=depths||format(' WHEN b.batch_id=%L THEN %s',r.bid,r.depth);
    predicates:=predicates||format($check$
      OR (batch_id=%L AND slot BETWEEN 0 AND %s AND model=%L AND mode='live' AND attempt=1
          AND scenario_id=%L||(slot+1)::text AND budget_microusd=%s
          AND deepline_key_id IS NULL AND reward_rate_bps IS NOT DISTINCT FROM 13000)$check$,
          r.bid,r.slots-1,model_id,prefix,r.cap);
  END LOOP;
  IF (SELECT count(DISTINCT v) FROM unnest(names) v)<>15 OR slots_total<>1000
     OR calls_total<>1846 OR budget<>790162546
     OR (SELECT (count(*),sum(slot_count),sum(max_spend_microusd)) FROM pg_temp.eval_1148_windows)
        IS DISTINCT FROM (71::bigint,1000::bigint,790162546::numeric)
     OR (SELECT (count(*),sum(slot_count)) FROM pg_temp.eval_1148_windows WHERE opening)
        IS DISTINCT FROM (5::bigint,10::bigint)
     OR EXISTS (SELECT FROM public.collection_selected_slots WHERE batch_id=ANY(names))
     OR EXISTS (SELECT FROM public.collection_jobs WHERE batch_id=ANY(names))
     OR EXISTS (SELECT FROM public.collection_standing_route_slots
                 WHERE source_batch=ANY(names) OR successor_batch=ANY(names))
     OR EXISTS (SELECT FROM arena_ops.priority_audit JOIN pg_temp.eval_1148_windows USING(scope_sha256))
  THEN RAISE EXCEPTION 'Sales Astra totals differ or prior activity exists'; END IF;

  INSERT INTO arena_ops.approved_scopes(scope_sha256,purpose,slot_count,max_spend_microusd,enabled)
    SELECT scope_sha256,purpose,slot_count,max_spend_microusd,false FROM pg_temp.eval_1148_windows
    ON CONFLICT (scope_sha256) DO NOTHING;
  IF EXISTS (SELECT FROM pg_temp.eval_1148_windows w LEFT JOIN arena_ops.approved_scopes a USING(scope_sha256)
              WHERE (a.purpose,a.slot_count,a.max_spend_microusd)
                    IS DISTINCT FROM (w.purpose,w.slot_count,w.max_spend_microusd)
                 OR (a.enabled AND NOT w.opening))
  THEN RAISE EXCEPTION 'Sales Astra scope differs'; END IF;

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
      THEN RAISE EXCEPTION 'Sales Astra unexpected size guard'; END IF;
      IF expected=2 THEN
        revised:=depths||before_depth;
        IF strpos(patched,revised)=0 THEN patched:=replace(patched,before_depth,revised); END IF;
        IF cardinality(string_to_array(patched,revised))<>2
        THEN RAISE EXCEPTION 'Sales Astra unexpected turn guard'; END IF;
      END IF;
    ELSE
      anchor:=last_pin; revised:=suffix||','||last_pin;
      IF cardinality(string_to_array(body,anchor))<>expected+1
      THEN RAISE EXCEPTION 'Sales Astra admission predecessor differs in %',fn; END IF;
      patched:=CASE WHEN strpos(body,revised)>0 THEN body ELSE replace(body,anchor,revised) END;
    END IF;
    IF EXISTS (SELECT FROM unnest(names) v WHERE cardinality(string_to_array(patched,v))<>expected+1
               OR (patched<>body AND strpos(body,v)>0))
    THEN RAISE EXCEPTION 'Sales Astra partial or duplicate roster in %',fn; END IF;
    IF patched<>body THEN EXECUTE patched; END IF;
    IF (SELECT to_jsonb(p)-'prosrc' FROM pg_proc p WHERE p.oid=fn) IS DISTINCT FROM attrs
       OR pg_get_functiondef(fn) IS DISTINCT FROM patched
    THEN RAISE EXCEPTION 'Sales Astra function attributes changed in %',fn; END IF;
  END LOOP;

  SELECT pg_get_expr(conbin,conrelid) INTO STRICT body FROM pg_constraint
   WHERE conrelid='public.collection_jobs'::regclass AND conname='collection_synthetic_key_scope' AND contype='c';
  SELECT count(*) INTO registered FROM unnest(names) v WHERE strpos(body,v)>0;
  IF registered NOT IN (0,cardinality(names)) THEN RAISE EXCEPTION 'Sales Astra partial job constraint'; END IF;
  IF registered=0 THEN
    ALTER TABLE public.collection_jobs DROP CONSTRAINT collection_synthetic_key_scope;
    EXECUTE format('ALTER TABLE public.collection_jobs ADD CONSTRAINT collection_synthetic_key_scope CHECK ((%s)%s) NOT VALID',
                   body,predicates);
  END IF;
END $register$;

DO $restore_acl$
DECLARE state record;
BEGIN
 SELECT * INTO STRICT state FROM eval_1148_acl;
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
     OR EXISTS (SELECT FROM public.collection_selected_slots JOIN pg_temp.eval_1148_windows USING(batch_id))
     OR EXISTS (SELECT FROM public.collection_jobs JOIN pg_temp.eval_1148_windows USING(batch_id))
     OR EXISTS (SELECT FROM arena_ops.priority_audit JOIN pg_temp.eval_1148_windows USING(scope_sha256))
  THEN RAISE EXCEPTION 'Sales Astra opening drift or prior activity'; END IF;
  UPDATE arena_ops.approved_scopes a SET enabled=true FROM pg_temp.eval_1148_windows w
   WHERE a.scope_sha256=w.scope_sha256 AND w.opening AND NOT a.enabled;
  IF (SELECT count(*) FROM arena_ops.approved_scopes a JOIN pg_temp.eval_1148_windows w USING(scope_sha256)
       WHERE a.enabled AND w.opening)<>5
     OR EXISTS (SELECT FROM arena_ops.approved_scopes a JOIN pg_temp.eval_1148_windows w USING(scope_sha256)
                 WHERE a.enabled AND NOT w.opening)
  THEN RAISE EXCEPTION 'Sales Astra must open exactly five pairs'; END IF;
END $open$;
DROP TABLE pg_temp.eval_1148_windows;
COMMIT;
