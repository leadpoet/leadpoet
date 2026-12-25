-- Poet sales-1000-glm2-2026-12-25. Register GLM 5.4 (Prime Intellect, zero retention) again on the corrected Sales 1000 cases,
-- with new assignments. Its first registration (1158) stopped before sending and stays closed.
-- templates b1ac7dfbf69f3458eab34b417a3376af3beaf020680122d473e06476dd58d562
-- design    49364a7eeddebd96a51bb8c142d10e00053d7b623cf157a9f23ec262b8ec2cfa
-- Fifteen batches, 1,000 slots, 71 exact windows. Open only the five wave-1 pairs (10 slots).
-- This neither selects slots nor claims or dispatches jobs. Earlier Sales rows stay untouched.
BEGIN;
SET LOCAL search_path=pg_catalog;
SET LOCAL lock_timeout='5s';
SET LOCAL statement_timeout='60s';
SELECT pg_advisory_xact_lock(hashtextextended('lab-arena-claim-control',0));
SELECT pg_advisory_xact_lock(hashtextextended('collection_refill:finney:71',0));
SELECT pg_advisory_xact_lock(hashtextextended('collection_claim:finney:71',0));

CREATE TEMP TABLE eval_1179_acl ON COMMIT DROP AS
 SELECT nspacl,has_schema_privilege('lab_arena_owner','public','CREATE') AS had_create
 FROM pg_namespace WHERE nspname='public';
GRANT CREATE ON SCHEMA public TO lab_arena_owner;

CREATE TEMP TABLE eval_1179_windows (
  scope_sha256 text PRIMARY KEY CHECK(scope_sha256 ~ '^[0-9a-f]{64}$'),
  batch_id text NOT NULL, purpose text NOT NULL, slot_count integer NOT NULL,
  max_spend_microusd bigint NOT NULL, opening boolean NOT NULL
) ON COMMIT PRESERVE ROWS;

DO $register$
DECLARE
  inventory constant text := $pins${"bid":"pool-ab6a6d7c6759b0b72e1796754e53b4eb4bf677c185cd475e794924ae03f7c7be","cap":45540,"depth":1,"model":"z-ai/glm-5.4","route":"primeintellect","scopes":["1afb2c79f0f547eef1edb776f5c50db42fa582ad4530100b7366760bd80971b7","208251a24ee4bf133558d641e389852a0d680df29a3f4a3218f4dbdf2a0a94be","160e82046e4929cb45bb374bd54e1b90defa31818a0d4966316b61df1131d2d7"],"slots":40,"wave":1}
{"bid":"pool-2ae858d5724d4c0a8d84a137fec00d73b75930a7bec21b32af34344d675a2437","cap":102778,"depth":2,"model":"z-ai/glm-5.4","route":"primeintellect","scopes":["065683098e68d9919d5d191750ce4c350f8b44170c70e04e2c2cce6caa7703b9","1f2d5929236b1bc2dd0612449fd3a341db9af6d8d2a2d6f5823ebfb50e00e49d","55353020638e360f75c3c61dd224bdae8e43770ca5bbac3bf5561ed9bf9478c9","d62d4652610d64d5fe12d17af938b9971b9da248ee0324b53fc2dca52576c047"],"slots":47,"wave":1}
{"bid":"pool-ed979869d6981a2b38b8686d42f390e8e6aaf4837523906709ebfe3a588acca4","cap":171714,"depth":3,"model":"z-ai/glm-5.4","route":"primeintellect","scopes":["775821f7b5faa82929a75cc68a77de3e8244f83e85455a2225d70aa035813078","56665c4f0fdc71dcefc2719ee5c7e61732fc36c95dc74989514d9eb498716767"],"slots":3,"wave":1}
{"bid":"pool-aec61e9bf8bcb3428e73c1c11f790007c967eb449e87323ae4e38333500f763c","cap":252348,"depth":4,"model":"z-ai/glm-5.4","route":"primeintellect","scopes":["5f0227efa7055484f062908cd5a54269f4a0e63f74ee458721072dd56e2fe341","ffe121c0b8c6d53e8da80e7314d9e9ed7fca4a216c1847fe31e5d1921de16760"],"slots":8,"wave":1}
{"bid":"pool-39d04749b4d94040fca8f1c488aa87a9a7546ae4d13c93fa57ec84c3973b54bf","cap":344681,"depth":5,"model":"z-ai/glm-5.4","route":"primeintellect","scopes":["5334820147ebf1b742f80ce3b57cbdf56c2b3099b441aa0f0218aa4272943f34"],"slots":2,"wave":1}
{"bid":"pool-7f7835c190de56f9b629bb18b0bb79d882eb3c9675225d60e9bd40f30435db9f","cap":45540,"depth":1,"model":"z-ai/glm-5.4","route":"primeintellect","scopes":["0031443d2730b6bb1327a939cc710c820f1601b7e95db1fca801eee3ec8af385","3db6a2e659417fe84d7fb898e5e401753df5b690b197e6925a071e5d869dc2b1","ccedd48dd09c4c9ec8e127da75abddb01328950e1dd803d2183b605d4c0a1a9e","92b908e842992e655a25ce9dfcfdb6a054545d1b61b0ae288cec06795e22d37e","f07eb4d06f6cb0e165b4bca57c277dc09bd05387abc4f91e35fb196f155568f9","e62f1bec776203b731487fac3ae419a72fec6ac155b15562f74ac4482b902a11","d8edc0c8d31f25aa915adcf3b33c49d25db1457b5eb366db559d076acdda46ff","93034d4283f73a53fdf2f520533734b8c46ca8b59263818f447eda97ab7414b0","323beaf3aaa42fe631228889fb401101fd2ba97939676df85f7a2dfe05fc59e5"],"slots":157,"wave":2}
{"bid":"pool-695e18b2ac4154d8783be54059acf3e449e65087dad961bc0594c5fc8ff7fe2e","cap":102778,"depth":2,"model":"z-ai/glm-5.4","route":"primeintellect","scopes":["7430e6d3de13b2918f166e6db59b4183ce97aef88258ce76d29bb237315a4a30","c8545f22b581f047980ad8725572d1a54ddc98973eada51db9866e566454ba61","6109b411cd7df7ad26f35942ef8f94a178dfca9b4334f68b3eaff64e510abdb8","b0dd6c26250928a7818c27f0722270e94c3f1255d7eae4d5289ab53cbc607c94","9d6b17898fcf3896c05c143f3e6f1e1a182d451ece2455ec3c0ef5ce71b9e3a1","5e181a76a75d6cc6734b73967053b000caf14e0b8d11d3d237797f7444dc727b","8c3b84c021d65194575bbd81cbfab4fa4152965301ccee04e05cca151d63e54d","a457b9ca2731d2966d5a564b269d9e96899387faceb7a364b85216c768d07556","576cf98e02205ee2a89141454836005c0c6306d68ef9254f4002ea589ad137a9","d45b47e5c33d71e4a0c23c76d5ec9ba5d09c87eb72950b3f8f859689a7accf58","2ccbbd7fe1205dc09b99c880cdf9d38945a6c499a92a89e0d95397f8f03b1b78"],"slots":191,"wave":2}
{"bid":"pool-bcbaf2c2dbe7bae1adc3b533b55acde1192539209b03363a9d80568586c697ce","cap":171714,"depth":3,"model":"z-ai/glm-5.4","route":"primeintellect","scopes":["33dfe44a5c8073a7811be2d80bde57983c2f276b6f43c31891d3960a1be13172","d20dd98382f95fc49c4a86db20e298bea862225797464b702d970001bd710c72"],"slots":12,"wave":2}
{"bid":"pool-847984605d81d0f04931c92f7cca535409fca99ad776469a5167e02f453a86ab","cap":252348,"depth":4,"model":"z-ai/glm-5.4","route":"primeintellect","scopes":["ed0d977d5004a6d827f5a6ee59b1c4b6f46102c3e0e9e91da67f6408f93396c2","8a0a58767eed5f1c58f1a0ea8ba355b245d84947949076c20bfc4ce6564dd5e9","09db045a904a9d795cbff0b0ba5a4316e00606f78049896f823c09b939e40b33"],"slots":35,"wave":2}
{"bid":"pool-a6c88d388541b67b8b03a06edc785bb710a1207cca034325ba3cfe5b37a439f5","cap":344681,"depth":5,"model":"z-ai/glm-5.4","route":"primeintellect","scopes":["5986a8d8aafa29b274c6cd6f91b05640b851daab1e3f4ee10bbdff5dd35c0109","359864b79842ef3a8f99c27006f96a6619b021de1b1070cbb624fa7c67c8648e"],"slots":5,"wave":2}
{"bid":"pool-ca9f94b48ee2dc0c6bd7ac5c1c20d10c4332281cc782a4c6a7225de66b671e6c","cap":45540,"depth":1,"model":"z-ai/glm-5.4","route":"primeintellect","scopes":["34b24eb765da95a620a43660f4744c0dbb58125f4d6e003ba7d10aef6910d03f","b94c8a469365e289d861573e4461a69966cc2ad97dc22f114e4118a258150117","e0fb994226e6f57a942f3e975d78643a4a2604f1d1c1d60f693c950d396e6b5d","cffdede3339fc4b65443095be7ada76ac2f4879fcb8793b38cbfdc7f3c4e0df4","f2fb7c0ca8f4888b18d077731c37f9a205a23fccd32b32e7d2a98807c670c9ff","2ca9519e2a14a64c31becb775c70a046d136f80ac17a75d81bad04737d81f8e5","37654ea6f02c21dd95567f53c9e6d6f247cee12c8aab6b62891128048e7c477a","7fbc1780de0cb88a46b98ea65971bfa313faba962fcb841c307cd6103f665305","d95930e593edde0284ca14f7d6d7be0bfaaa16c15e58a5618e5112e30e648049","0a1399eb50812c660e68898451e393a658bf2aa595b62c5f9991ad157f40eab4","416afef07ca69b83b827733cfaff17e09bc0061dec9187c1ad628afd1e6ddfd8"],"slots":197,"wave":3}
{"bid":"pool-fb5e87a0488369c3b92ad9e3b0356ecb4cb41c4c345674b35cea6f8567fca11d","cap":102778,"depth":2,"model":"z-ai/glm-5.4","route":"primeintellect","scopes":["c287c2d7b33cdefa158d241b2744a039aeffea945a257136dd36fd5a516247f9","af57f001e63d3d1458b0536dcad3d788e46607cfdf5bb8b437adebabe9dc534f","7ba0167e6b0d8a776b2454be0b3767986b7320b6be5cb9c38c200a15a9b32339","043cdefdfbad6190b9e00d9b2e8dd647931b50844196146275723b7cbe24de84","e4ccc80c50d00a8fe51f4687a7f4387b3d465b311a8a87ef85b308eea8aa71e7","e02d24baa4fc8d8e5be3be9f8b862387587d2b53747e2a6ef8237e2f3a4c40d8","0acd5388f3ebf8f6b9523d8fe684fe990b25828ef9c46c67062442fb354e13ff","84b4203d8f628c0e88964b3fef64adcf741e2b906405748150550a9a757950d0","baefbd971287392c26c943ab68f57320268ee92a56f84da4c9e74f2578f04701","8becbf4831cc1109cae047d4a1e91cdd0a11e6856276faf7d9ffadc1a158b953","f5ae0c6657a79b67b5b9bf3f9ca6f02daf4fb661157336989ce9db9ba8924407","ca044d8e655c53fd3abf468325445ef586263cb403b3e7f32bb7460d2ae84285","1b770371daff18e5d5e10935942f9a1d7c2d55dc4574ef2362fa68b2e0da1bb9"],"slots":238,"wave":3}
{"bid":"pool-c02674eb818e28e89091c8ddab553e168d0a8678b60df5334d87ad5ef8cfc3ca","cap":171714,"depth":3,"model":"z-ai/glm-5.4","route":"primeintellect","scopes":["8c9cfc63f55814e8b277b5a9ab11a1b2f41c8861b84301c877bbb4a2121e8903","088bb6495a63bf1d9c2f54c0566c7a45fcaba2ad934d8888311d76156eedaa54"],"slots":15,"wave":3}
{"bid":"pool-f6ce8e0c68e0890d302fbe2e684ea934af247fa9fdf56a19a8ea318a542ddd12","cap":252348,"depth":4,"model":"z-ai/glm-5.4","route":"primeintellect","scopes":["7f1a247e12beb586b9e2145de137641c02b02b11aae6c75e4e228afba2a2aa31","a5b890817015c4b806b0feb3d88228d3247d3999422fc5bbc1da154af7c92fe8","d65100f81d8c4bdc604438cd319f14b692fa891736a8e3fe6152e45be38a721d","b3b87e0db6c19a34d69add444736293ba454a4029709b5caacf9041f9e6f935c"],"slots":47,"wave":3}
{"bid":"pool-f212520a80849d10bdb2b0ea9c2a95cae10686731adf9cecf055d2e0e2b4a537","cap":344681,"depth":5,"model":"z-ai/glm-5.4","route":"primeintellect","scopes":["d2e251fb99c3daf464a0bce37d6e55884d7d32eb37cec340c1c483ec1fee57af","52dad6f718bdd9a454912f66a0edc9f098c90341071f60a23ea05024fa821168"],"slots":3,"wave":3}$pins$;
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
  IF encode(sha256(convert_to(inventory,'UTF8')),'hex')<>'213d0b7b54a2f6c69d802ddf987a9bad66d08ae6b1f679809e4c458494e90a33'
  THEN RAISE EXCEPTION 'Sales GLM2 registration digest differs'; END IF;
  IF NOT EXISTS (SELECT FROM public.collection_selected_slots)
  THEN RAISE EXCEPTION 'Sales GLM2 requires existing selections'; END IF;

  FOR r IN SELECT v.* FROM regexp_split_to_table(inventory,E'\n') line
    CROSS JOIN LATERAL jsonb_to_record(line::jsonb) v(
      bid text,wave integer,depth integer,model text,route text,cap bigint,slots integer,scopes text[])
  LOOP
    IF r.bid IS NULL OR r.bid !~ '^pool-[0-9a-f]{64}$' OR (r.model,r.route) IS DISTINCT FROM (model_id,route_id)
       OR r.wave NOT BETWEEN 1 AND 3 OR r.depth NOT BETWEEN 1 AND 5 OR r.slots<2 OR r.cap<1
       OR cardinality(r.scopes)<>1+(r.slots-2+19)/20
    THEN RAISE EXCEPTION 'Sales GLM2 invalid batch'; END IF;
    names:=array_append(names,r.bid);
    slots_total:=slots_total+r.slots; calls_total:=calls_total+r.slots*r.depth; budget:=budget+r.slots*r.cap;
    prefix:=format('Sales1000w%sd%s-s',r.wave,r.depth);
    caps:=jsonb_build_object(model_id,r.cap);
    SELECT jsonb_agg(prefix||i::text ORDER BY i),jsonb_agg(model_id ORDER BY i)
      INTO scenarios,models_list FROM generate_series(1,r.slots) slots(i);
    INSERT INTO pg_temp.eval_1179_windows
      SELECT id,r.bid,format('Sales 1000 GLM2 (sales-1000-glm2-2026-12-25) wave %s depth %s part %s',r.wave,r.depth,i),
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
    THEN RAISE EXCEPTION 'Sales GLM2 batch differs'; END IF;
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
     OR (SELECT (count(*),sum(slot_count),sum(max_spend_microusd)) FROM pg_temp.eval_1179_windows)
        IS DISTINCT FROM (71::bigint,1000::bigint,98174638::numeric)
     OR (SELECT (count(*),sum(slot_count)) FROM pg_temp.eval_1179_windows WHERE opening)
        IS DISTINCT FROM (5::bigint,10::bigint)
     OR EXISTS (SELECT FROM public.collection_selected_slots WHERE batch_id=ANY(names))
     OR EXISTS (SELECT FROM public.collection_jobs WHERE batch_id=ANY(names))
     OR EXISTS (SELECT FROM public.collection_standing_route_slots
                 WHERE source_batch=ANY(names) OR successor_batch=ANY(names))
     OR EXISTS (SELECT FROM arena_ops.priority_audit JOIN pg_temp.eval_1179_windows USING(scope_sha256))
  THEN RAISE EXCEPTION 'Sales GLM2 totals differ or prior activity exists'; END IF;

  INSERT INTO arena_ops.approved_scopes(scope_sha256,purpose,slot_count,max_spend_microusd,enabled)
    SELECT scope_sha256,purpose,slot_count,max_spend_microusd,false FROM pg_temp.eval_1179_windows
    ON CONFLICT (scope_sha256) DO NOTHING;
  IF EXISTS (SELECT FROM pg_temp.eval_1179_windows w LEFT JOIN arena_ops.approved_scopes a USING(scope_sha256)
              WHERE (a.purpose,a.slot_count,a.max_spend_microusd)
                    IS DISTINCT FROM (w.purpose,w.slot_count,w.max_spend_microusd)
                 OR (a.enabled AND NOT w.opening))
  THEN RAISE EXCEPTION 'Sales GLM2 scope differs'; END IF;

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
      THEN RAISE EXCEPTION 'Sales GLM2 unexpected size guard'; END IF;
      IF expected=2 THEN
        revised:=depths||before_depth;
        IF strpos(patched,revised)=0 THEN patched:=replace(patched,before_depth,revised); END IF;
        IF cardinality(string_to_array(patched,revised))<>2
        THEN RAISE EXCEPTION 'Sales GLM2 unexpected turn guard'; END IF;
      END IF;
    ELSE
      anchor:=last_pin; revised:=suffix||','||last_pin;
      IF cardinality(string_to_array(body,anchor))<>expected+1
      THEN RAISE EXCEPTION 'Sales GLM2 admission predecessor differs in %',fn; END IF;
      patched:=CASE WHEN strpos(body,revised)>0 THEN body ELSE replace(body,anchor,revised) END;
    END IF;
    IF EXISTS (SELECT FROM unnest(names) v WHERE cardinality(string_to_array(patched,v))<>expected+1
               OR (patched<>body AND strpos(body,v)>0))
    THEN RAISE EXCEPTION 'Sales GLM2 partial or duplicate roster in %',fn; END IF;
    IF patched<>body THEN EXECUTE patched; END IF;
    IF (SELECT to_jsonb(p)-'prosrc' FROM pg_proc p WHERE p.oid=fn) IS DISTINCT FROM attrs
       OR pg_get_functiondef(fn) IS DISTINCT FROM patched
    THEN RAISE EXCEPTION 'Sales GLM2 function attributes changed in %',fn; END IF;
  END LOOP;

  SELECT pg_get_expr(conbin,conrelid) INTO STRICT body FROM pg_constraint
   WHERE conrelid='public.collection_jobs'::regclass AND conname='collection_synthetic_key_scope' AND contype='c';
  SELECT count(*) INTO registered FROM unnest(names) v WHERE strpos(body,v)>0;
  IF registered NOT IN (0,cardinality(names)) THEN RAISE EXCEPTION 'Sales GLM2 partial job constraint'; END IF;
  IF registered=0 THEN
    ALTER TABLE public.collection_jobs DROP CONSTRAINT collection_synthetic_key_scope;
    EXECUTE format('ALTER TABLE public.collection_jobs ADD CONSTRAINT collection_synthetic_key_scope CHECK ((%s)%s) NOT VALID',
                   body,predicates);
  END IF;
END $register$;

DO $restore_acl$
DECLARE state record;
BEGIN
 SELECT * INTO STRICT state FROM eval_1179_acl;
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
     OR EXISTS (SELECT FROM public.collection_selected_slots JOIN pg_temp.eval_1179_windows USING(batch_id))
     OR EXISTS (SELECT FROM public.collection_jobs JOIN pg_temp.eval_1179_windows USING(batch_id))
     OR EXISTS (SELECT FROM arena_ops.priority_audit JOIN pg_temp.eval_1179_windows USING(scope_sha256))
  THEN RAISE EXCEPTION 'Sales GLM2 opening drift or prior activity'; END IF;
  UPDATE arena_ops.approved_scopes a SET enabled=true FROM pg_temp.eval_1179_windows w
   WHERE a.scope_sha256=w.scope_sha256 AND w.opening AND NOT a.enabled;
  IF (SELECT count(*) FROM arena_ops.approved_scopes a JOIN pg_temp.eval_1179_windows w USING(scope_sha256)
       WHERE a.enabled AND w.opening)<>5
     OR EXISTS (SELECT FROM arena_ops.approved_scopes a JOIN pg_temp.eval_1179_windows w USING(scope_sha256)
                 WHERE a.enabled AND NOT w.opening)
  THEN RAISE EXCEPTION 'Sales GLM2 must open exactly five pairs'; END IF;
END $open$;
DROP TABLE pg_temp.eval_1179_windows;
COMMIT;
