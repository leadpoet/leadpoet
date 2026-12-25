-- Poet sales-1000-glm-2026-12-25. Register GLM 5.4 (Prime Intellect, zero retention) on the corrected Sales 1000 cases.
-- templates c7a41561816ba6f4a657459ae9a271ccebd0b35e17cf50c5f991673a01b4b53a
-- design    12b187cc53b2f829a914359e5153eeb29e35d8c8ff73385e9047f2fe5bc7d59d
-- Fifteen batches, 1,000 slots, 71 exact windows. Open only the five wave-1 pairs (10 slots).
-- This neither selects slots nor claims or dispatches jobs. Earlier Sales rows stay untouched.
BEGIN;
SET LOCAL search_path=pg_catalog;
SET LOCAL lock_timeout='5s';
SET LOCAL statement_timeout='60s';
SELECT pg_advisory_xact_lock(hashtextextended('lab-arena-claim-control',0));
SELECT pg_advisory_xact_lock(hashtextextended('collection_refill:finney:71',0));
SELECT pg_advisory_xact_lock(hashtextextended('collection_claim:finney:71',0));

CREATE TEMP TABLE eval_1158_acl ON COMMIT DROP AS
 SELECT nspacl,has_schema_privilege('lab_arena_owner','public','CREATE') AS had_create
 FROM pg_namespace WHERE nspname='public';
GRANT CREATE ON SCHEMA public TO lab_arena_owner;

CREATE TEMP TABLE eval_1158_windows (
  scope_sha256 text PRIMARY KEY CHECK(scope_sha256 ~ '^[0-9a-f]{64}$'),
  batch_id text NOT NULL, purpose text NOT NULL, slot_count integer NOT NULL,
  max_spend_microusd bigint NOT NULL, opening boolean NOT NULL
) ON COMMIT PRESERVE ROWS;

DO $register$
DECLARE
  inventory constant text := $pins${"bid":"pool-dd0c13facc5cb3de23c9379b4c0e4f9da2a940df0d145641900a7e7015fbb127","cap":45540,"depth":1,"model":"z-ai/glm-5.4","route":"primeintellect","scopes":["082138e68f93aa749b8c50ad9b96893318815c440a01168d719813e697b1176a","9719f273937982adab850e3eb00c71f858e6a8b0fe0c0805bbb17b12319056a0","327479378be65c4fcb52ca97f27638d8fb3111ca3b659f91bc4681860b24e269"],"slots":40,"wave":1}
{"bid":"pool-2f21af7fcec081ae72d773d0b80f28ddd34c74c12b0a84261343d1d4603966d5","cap":102778,"depth":2,"model":"z-ai/glm-5.4","route":"primeintellect","scopes":["a99a26430c6b8854cc483bf30984be4b81e8495c15ef528f4fee418276f3cd8a","556f752fe35f9c9623b86966d293d4a41d6c2eb7b3923bebcaabc137d8485199","463ae6a4e108ad9296194955630eaddc6c4d9de09c0d4f0201e9db980050a72e","ea5308b7b3ad20c704f6cf59c61d96a7ff99a33326187c35f330c1fd14e608a8"],"slots":47,"wave":1}
{"bid":"pool-08c15459266d4bdc713490d15d919d877584d33902160ecd1033cd975dbb885c","cap":171714,"depth":3,"model":"z-ai/glm-5.4","route":"primeintellect","scopes":["b2720b49fa1e20cfb81e087200a4a7a9e9081156aa0e2ebeead31f3ef9fb4833","d9a2b7910d9ce08310bfa4414d42928b24d1961446f364626b334e355da96174"],"slots":3,"wave":1}
{"bid":"pool-40ba8eade20e63662ee21e0d404c885b8fe2f755de08f3b0068c6d6b7fa7111c","cap":252348,"depth":4,"model":"z-ai/glm-5.4","route":"primeintellect","scopes":["b9c0208bafe985a9e60324dab85d7a6aedc86930504c0cee0768a20cf081cfca","f2b2653e892351dc850ae9f6f7b42bf6e5505c763357f894cf21ffb63c9cc6d7"],"slots":8,"wave":1}
{"bid":"pool-7d944b410bda871be35ee8624eac50640d51b21119ab879f7b5d198d75f5899c","cap":344681,"depth":5,"model":"z-ai/glm-5.4","route":"primeintellect","scopes":["bd079e4ca10ef3392d83b7bff90db69abd8fcfd2701fe5db6cb7f83d95b5f474"],"slots":2,"wave":1}
{"bid":"pool-5e40a2330be625c8c2c3f8775cfa840e84de2f724d84e9c071d31eb54430ee2d","cap":45540,"depth":1,"model":"z-ai/glm-5.4","route":"primeintellect","scopes":["e7e458613477d1aadd109e33b317306792126a98db64a752115c08961bd99a56","2064290d61fa8cc210387dccea791323c88f5aa2ad92a9a491584c288c47c3b7","e9fd191be8bef2db692dd93cd6723dd41c6843eac18cfc1df783086a6ee525e4","98457ab5b3d724d63ac3dc82091f9dbb6dc411664deb7436607874de26afec09","c1b0cfb16786c7da0bdedbb099f40a6342b3bfde88a27f34dede77e14aa7d514","f73f75005fb2334cb614faaed0a3996609c4742f2493608622ebadadcd3866f1","171d308a475e96c77a7f00b4f84fa6c75e5410bc39cdbb1cc78b0c2869935439","d5a55eb59ff67532a01e8c3dc8a18b6fc84a3fd7b9ae01099f00340754f75564","2400a97b2dfe116b342ddaf306faa2d7982249f968fbc3cae1ea0fb45dae7fe0"],"slots":157,"wave":2}
{"bid":"pool-c5a91c9d501e2d1df3d300538219faa0820be30bb0f6ef3b5e2254f8fd943d08","cap":102778,"depth":2,"model":"z-ai/glm-5.4","route":"primeintellect","scopes":["d08856ff66824ca9b03414088fbd39be80966b3dfc122700fa9bd055a978b5a9","c5df8ef5b293f2b61d65ce81b9ea2daa09dc91ae14b1b5ea2b17e7ced5271f7d","8658bfc4e20da15d09efa58adb9b4f8d5f59d19e46701387e0eafdaa27645dcd","3077eee612882b5abb371482f81132d32f926014ad92d647dc1da01573016870","7bbe34f538f61998c2ff479ebd6ed0b9ddca63b52fd095132e81063f183439e8","026ead98730ca4a28042489a187fbf8057c1266c581d540adec7cc1c33df367d","b7ec01666cc5c4a1805f49b7115c1bfd0e51d45c3051cbc492dab9f06a76e77b","7c218a241a02c37df0b94ab79d684e3e4add8eb945c68f5b0a12a9765f2596a5","d0fe70399d54a914ee28d20063c9fc21bde6bf1acc9921a7f23dc0ed2b95b614","438511a373ceeb945e2fd68c25cc2f1ccee46858fc381fac90efd657100c1e92","da10e92acb33354f2f99b67ac356e29f55352c07e5b74e8da411e59fed5f6822"],"slots":191,"wave":2}
{"bid":"pool-1c5fd7b8c0c722ec95eba4b0128e663faa41bf2886f6f1e8969bd570001c3ef5","cap":171714,"depth":3,"model":"z-ai/glm-5.4","route":"primeintellect","scopes":["f59db58e2df99b516212bc665c095913d801587fd35487a8b3f592d8d3796fc9","b33ac3ad7e5669ddb162d2846b81f5e6a8e4d8565c27ec788aeda9cd045a9360"],"slots":12,"wave":2}
{"bid":"pool-a50010642ce8c7a79f90e7f30b75b6c76de764f8de799afaf010cbb7baf5c034","cap":252348,"depth":4,"model":"z-ai/glm-5.4","route":"primeintellect","scopes":["3c42e3de4e69e36f02205518c9f00c455823c45911170cbde9530ff3083d3ccd","df41735bd425e1fb4bb225f73ff3108e7dc6da908c9526d19b2251f1e878a11c","cbcfa7d52037221d02f5208b7ecfa12402e4accdd0c48a23429399237ae0adac"],"slots":35,"wave":2}
{"bid":"pool-a72a292109233a38e2173c4522a828b08c4b672ff9c64df1f7a9015018285e5c","cap":344681,"depth":5,"model":"z-ai/glm-5.4","route":"primeintellect","scopes":["226759883c961f57dda19d0a4367bc1ee4d3909695bb36987b87422a8b3c28bd","7d3611ea14209fbab45a2ce8c949e589cc2fcd9465bc8d959f6b59008169e76c"],"slots":5,"wave":2}
{"bid":"pool-dcb199b04672cafd49ee74bc422a7896643d0fb3173c210748f80ed612dc75e6","cap":45540,"depth":1,"model":"z-ai/glm-5.4","route":"primeintellect","scopes":["08599fd487b1b400254e52b8193c07ce77315de4f1f923b854e67232a0a34b2e","cd052115f64fd52228630c4bb400da10e31c15685b92995e34e53c19e26f18bf","34a79962460b2a1ee4108782d01f8850ef7e9df1cce5ce5156f8800c55a7c686","282f3f004105a823350ddc0d474588c6c0a66fa2916df0be098a8e61f28cdf0b","b2e3f82b075d4cf1d48cebfdb16bce59d8588a466806a75e4e8e7f2fbb145517","c9b2c6457a94cd3402bbd4434a7cc3088fe0175a968478eeff46331fa3d1686f","af8eaaf0d6f762d4be143e055d5b0a39a5110164f30676112f20f6d2e28122ed","bc853fcdbb254de072f64297926c436601745a59a632be2f871fe36c9e85b3d9","1b8d87359550378c41f8994a7525f3f3a37a949c8c4a1e73eff64f4d14d9088f","d6e2dd8186f25c50af32a620d5cb8ff4cf188a0d14031d78e6bdd5798bdb8385","4c78e2852d8fd4bdeb396c4fbb9e094aa1a7e4aed1cd963b4154377bf0c5e1fd"],"slots":197,"wave":3}
{"bid":"pool-3c77805adb0033b117da08463587026a79364e0202c265b3d70f54a42808143b","cap":102778,"depth":2,"model":"z-ai/glm-5.4","route":"primeintellect","scopes":["73649a9d343c23d2d6e0482201da887e9dbb2049d24d85e7843587b253d82489","2020a6d271a77a3ffabaeef73e62827b7e6010c8a948c92a4bf1457c6b4e018f","8d1c85723a318b16959b5129c6435ff14bdfb17878213e2515e68eeb32d5aca3","7b031a1bc1c5ade86a3fd140cbf2bbe807dba8528cee9373537282dc9b71c449","03eb0e725dd841e2ebcdd77081faf60f1cf1fbf9ef260c97516211f9d9aa37c6","09b45fc9b2830c22cc489bb036fe363c0f1b5070aed2379bd702f94b3828485c","8e3410d2aa9bf6302838163670f47e522351682edcc0d49796129a147a7c46e9","1573f2367d2e73cf97be68de6b3dc3ae9e8dbd09e8fb1d1ff0a3e45cb2eebdfe","d449faff02f1b97cb2607442f2bb6d904eb66086a74cb92a5e493251214391ff","21bc50100d35d0b174e2a0c759a858d9929482023057665027818abb68162db7","55ec2e2d7e20bd96e194e32da0260cc96625b3eaa432224298afde701592bf28","93de5d5db9a5950a4a1af2d190ea850739efa47ebb3832b277dac7bfa939c523","9296278737f648774a168e36849d572ff831be0ef2abcc13ecd3e15405a70b2b"],"slots":238,"wave":3}
{"bid":"pool-b749719f58f6a74adc46f305625d9a33d7a411df36bef9f83441b6d9bbc61165","cap":171714,"depth":3,"model":"z-ai/glm-5.4","route":"primeintellect","scopes":["3a07f70f8625509801199505a97d6a15bc4d24bf91fe9905c24f72a0751a6e99","1335b1bcf76cba02ed790fda01cfa56ef245b1acedf98b9f7747adf4e09cb228"],"slots":15,"wave":3}
{"bid":"pool-a4ecb6b657cd2ef48cf2e734dc16eefecd344f82e86fb439461294c9b5ec4002","cap":252348,"depth":4,"model":"z-ai/glm-5.4","route":"primeintellect","scopes":["35e8d255709edfbe7b9f99aefa19dd73ddab6168360f710789db2a86c6fbec6d","100f7f0d997b0e6291f9598456a116f11bb385ac59c2940f25d876320c4ff24a","24904e50246d98fb79df8647c59d165809bd063409f98be5b05b6c4379261ca0","b7f8d5ad328960648652d892b4347851df2668dcc9720aff68658abe3019345f"],"slots":47,"wave":3}
{"bid":"pool-a91fcf28d9bb16ad52915be4950f0602f0a0b667bfbfb7b0adb9eef99880a91f","cap":344681,"depth":5,"model":"z-ai/glm-5.4","route":"primeintellect","scopes":["0a6b3d6bda32fa27d84d9717e36bbeb075aa04561eac93d00f1b9f3fe3bac36f","e2c665a1f3c50fb1fcd738ff9240be7e36f7374914b9b28cffc3680d651f4d18"],"slots":3,"wave":3}$pins$;
  model_id constant text := 'z-ai/glm-5.4';
  route_id constant text := 'primeintellect';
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
  IF encode(sha256(convert_to(inventory,'UTF8')),'hex')<>'8fae11723927a5a0afb97fbda4a11f6686a744be4ecb1419ae8fa594cff8aabb'
  THEN RAISE EXCEPTION 'Sales GLM registration digest differs'; END IF;
  IF NOT EXISTS (SELECT FROM public.collection_selected_slots)
  THEN RAISE EXCEPTION 'Sales GLM requires existing selections'; END IF;

  FOR r IN SELECT v.* FROM regexp_split_to_table(inventory,E'\n') line
    CROSS JOIN LATERAL jsonb_to_record(line::jsonb) v(
      bid text,wave integer,depth integer,model text,route text,cap bigint,slots integer,scopes text[])
  LOOP
    IF r.bid IS NULL OR r.bid !~ '^pool-[0-9a-f]{64}$' OR (r.model,r.route) IS DISTINCT FROM (model_id,route_id)
       OR r.wave NOT BETWEEN 1 AND 3 OR r.depth NOT BETWEEN 1 AND 5 OR r.slots<2 OR r.cap<1
       OR cardinality(r.scopes)<>1+(r.slots-2+19)/20
    THEN RAISE EXCEPTION 'Sales GLM invalid batch'; END IF;
    names:=array_append(names,r.bid);
    slots_total:=slots_total+r.slots; calls_total:=calls_total+r.slots*r.depth; budget:=budget+r.slots*r.cap;
    prefix:=format('Sales1000w%sd%s-s',r.wave,r.depth);
    caps:=jsonb_build_object(model_id,r.cap);
    SELECT jsonb_agg(prefix||i::text ORDER BY i),jsonb_agg(model_id ORDER BY i)
      INTO scenarios,models_list FROM generate_series(1,r.slots) slots(i);
    INSERT INTO pg_temp.eval_1158_windows
      SELECT id,r.bid,format('Sales 1000 GLM (sales-1000-glm-2026-12-25) wave %s depth %s part %s',r.wave,r.depth,i),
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
    THEN RAISE EXCEPTION 'Sales GLM batch differs'; END IF;
    sizes:=sizes||format(' WHEN b.batch_id=%L THEN total<>%s',r.bid,r.slots);
    depths:=depths||format(' WHEN b.batch_id=%L THEN %s',r.bid,r.depth);
    predicates:=predicates||format($check$
      OR (batch_id=%L AND slot BETWEEN 0 AND %s AND model=%L AND mode='live' AND attempt=1
          AND scenario_id=%L||(slot+1)::text AND budget_microusd=%s
          AND deepline_key_id IS NULL AND reward_rate_bps IS NOT DISTINCT FROM 13000)$check$,
          r.bid,r.slots-1,model_id,prefix,r.cap);
  END LOOP;
  IF (SELECT count(DISTINCT v) FROM unnest(names) v)<>15 OR slots_total<>1000
     OR calls_total<>1846 OR budget<>98174638
     OR (SELECT (count(*),sum(slot_count),sum(max_spend_microusd)) FROM pg_temp.eval_1158_windows)
        IS DISTINCT FROM (71::bigint,1000::bigint,98174638::numeric)
     OR (SELECT (count(*),sum(slot_count)) FROM pg_temp.eval_1158_windows WHERE opening)
        IS DISTINCT FROM (5::bigint,10::bigint)
     OR EXISTS (SELECT FROM public.collection_selected_slots WHERE batch_id=ANY(names))
     OR EXISTS (SELECT FROM public.collection_jobs WHERE batch_id=ANY(names))
     OR EXISTS (SELECT FROM public.collection_standing_route_slots
                 WHERE source_batch=ANY(names) OR successor_batch=ANY(names))
     OR EXISTS (SELECT FROM arena_ops.priority_audit JOIN pg_temp.eval_1158_windows USING(scope_sha256))
  THEN RAISE EXCEPTION 'Sales GLM totals differ or prior activity exists'; END IF;

  INSERT INTO arena_ops.approved_scopes(scope_sha256,purpose,slot_count,max_spend_microusd,enabled)
    SELECT scope_sha256,purpose,slot_count,max_spend_microusd,false FROM pg_temp.eval_1158_windows
    ON CONFLICT (scope_sha256) DO NOTHING;
  IF EXISTS (SELECT FROM pg_temp.eval_1158_windows w LEFT JOIN arena_ops.approved_scopes a USING(scope_sha256)
              WHERE (a.purpose,a.slot_count,a.max_spend_microusd)
                    IS DISTINCT FROM (w.purpose,w.slot_count,w.max_spend_microusd)
                 OR (a.enabled AND NOT w.opening))
  THEN RAISE EXCEPTION 'Sales GLM scope differs'; END IF;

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
      THEN RAISE EXCEPTION 'Sales GLM unexpected size guard'; END IF;
      IF expected=2 THEN
        revised:=depths||before_depth;
        IF strpos(patched,revised)=0 THEN patched:=replace(patched,before_depth,revised); END IF;
        IF cardinality(string_to_array(patched,revised))<>2
        THEN RAISE EXCEPTION 'Sales GLM unexpected turn guard'; END IF;
      END IF;
    ELSE
      anchor:=last_pin; revised:=suffix||','||last_pin;
      IF cardinality(string_to_array(body,anchor))<>expected+1
      THEN RAISE EXCEPTION 'Sales GLM admission predecessor differs in %',fn; END IF;
      patched:=CASE WHEN strpos(body,revised)>0 THEN body ELSE replace(body,anchor,revised) END;
    END IF;
    IF EXISTS (SELECT FROM unnest(names) v WHERE cardinality(string_to_array(patched,v))<>expected+1
               OR (patched<>body AND strpos(body,v)>0))
    THEN RAISE EXCEPTION 'Sales GLM partial or duplicate roster in %',fn; END IF;
    IF patched<>body THEN EXECUTE patched; END IF;
    IF (SELECT to_jsonb(p)-'prosrc' FROM pg_proc p WHERE p.oid=fn) IS DISTINCT FROM attrs
       OR pg_get_functiondef(fn) IS DISTINCT FROM patched
    THEN RAISE EXCEPTION 'Sales GLM function attributes changed in %',fn; END IF;
  END LOOP;

  SELECT pg_get_expr(conbin,conrelid) INTO STRICT body FROM pg_constraint
   WHERE conrelid='public.collection_jobs'::regclass AND conname='collection_synthetic_key_scope' AND contype='c';
  SELECT count(*) INTO registered FROM unnest(names) v WHERE strpos(body,v)>0;
  IF registered NOT IN (0,cardinality(names)) THEN RAISE EXCEPTION 'Sales GLM partial job constraint'; END IF;
  IF registered=0 THEN
    ALTER TABLE public.collection_jobs DROP CONSTRAINT collection_synthetic_key_scope;
    EXECUTE format('ALTER TABLE public.collection_jobs ADD CONSTRAINT collection_synthetic_key_scope CHECK ((%s)%s) NOT VALID',
                   body,predicates);
  END IF;
END $register$;

DO $restore_acl$
DECLARE state record;
BEGIN
 SELECT * INTO STRICT state FROM eval_1158_acl;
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
     OR EXISTS (SELECT FROM public.collection_selected_slots JOIN pg_temp.eval_1158_windows USING(batch_id))
     OR EXISTS (SELECT FROM public.collection_jobs JOIN pg_temp.eval_1158_windows USING(batch_id))
     OR EXISTS (SELECT FROM arena_ops.priority_audit JOIN pg_temp.eval_1158_windows USING(scope_sha256))
  THEN RAISE EXCEPTION 'Sales GLM opening drift or prior activity'; END IF;
  UPDATE arena_ops.approved_scopes a SET enabled=true FROM pg_temp.eval_1158_windows w
   WHERE a.scope_sha256=w.scope_sha256 AND w.opening AND NOT a.enabled;
  IF (SELECT count(*) FROM arena_ops.approved_scopes a JOIN pg_temp.eval_1158_windows w USING(scope_sha256)
       WHERE a.enabled AND w.opening)<>5
     OR EXISTS (SELECT FROM arena_ops.approved_scopes a JOIN pg_temp.eval_1158_windows w USING(scope_sha256)
                 WHERE a.enabled AND NOT w.opening)
  THEN RAISE EXCEPTION 'Sales GLM must open exactly five pairs'; END IF;
END $open$;
DROP TABLE pg_temp.eval_1158_windows;
COMMIT;
