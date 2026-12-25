-- Poet sales-1000-kimi-2026-12-25. Register Kimi K3.1 Pro (DeepInfra, zero retention) on the corrected Sales 1000 cases.
-- templates 537069d492ea03e9efc0c172917d2ee450d5d6aee9c1ef639ace12573d3521a0
-- design    1560a22fa451863f95961d7e2aa25ce55cec76665b2ef8613316c4f4cf6e1b13
-- Fifteen batches, 1,000 slots, 71 exact windows. Open only the five wave-1 pairs (10 slots).
-- This neither selects slots nor claims or dispatches jobs. Earlier Sales rows stay untouched.
BEGIN;
SET LOCAL search_path=pg_catalog;
SET LOCAL lock_timeout='5s';
SET LOCAL statement_timeout='60s';
SELECT pg_advisory_xact_lock(hashtextextended('lab-arena-claim-control',0));
SELECT pg_advisory_xact_lock(hashtextextended('collection_refill:finney:71',0));
SELECT pg_advisory_xact_lock(hashtextextended('collection_claim:finney:71',0));

CREATE TEMP TABLE eval_1157_acl ON COMMIT DROP AS
 SELECT nspacl,has_schema_privilege('lab_arena_owner','public','CREATE') AS had_create
 FROM pg_namespace WHERE nspname='public';
GRANT CREATE ON SCHEMA public TO lab_arena_owner;

CREATE TEMP TABLE eval_1157_windows (
  scope_sha256 text PRIMARY KEY CHECK(scope_sha256 ~ '^[0-9a-f]{64}$'),
  batch_id text NOT NULL, purpose text NOT NULL, slot_count integer NOT NULL,
  max_spend_microusd bigint NOT NULL, opening boolean NOT NULL
) ON COMMIT PRESERVE ROWS;

DO $register$
DECLARE
  inventory constant text := $pins${"bid":"pool-fba771f6fb4a80343da13fc2b2cc5436ff8d7ceb2d742dd0def871f186d94e92","cap":99226,"depth":1,"model":"moonshotai/kimi-k3.1-pro","route":"deepinfra/bf16","scopes":["d9a6f99ef1f7e4df245ee767ea27bddb04e52e968da282a7ca9ea63f466c84fd","59616debcc593c12095fdce3cb75a289e41fca0e7c8ac7c113155ccc3d3affb3","7fed83e0c7be4861369b7209998241cfb194b556718d18ee5239ca7fb725c6cd"],"slots":40,"wave":1}
{"bid":"pool-f9d9fbbfa3af87ac5e41492bf6f7a7cb65b3b9300f05725946bc063fa36a24a2","cap":219342,"depth":2,"model":"moonshotai/kimi-k3.1-pro","route":"deepinfra/bf16","scopes":["90f66194cf8c61446b81e313930a77f0b7c328af414eadbe7319d778566ec67e","6ba5bfe2c51029002cd2becfb2141be303e8d89fc816708a57ea81f127188178","f104d44a1a06876bf91cf076e6b778bde3d05d0a6c9db25bb145f5bac34a507c","92bd6327b446a7214ed4c5065a855976d350adc327bc90f49bbb3c3b7a869402"],"slots":47,"wave":1}
{"bid":"pool-93036be8df552c3f0a8d6101183e749682572e0c320470dd959d5bcff115f42e","cap":360347,"depth":3,"model":"moonshotai/kimi-k3.1-pro","route":"deepinfra/bf16","scopes":["3df5c32b22601828f5f22f3a5cebfb5db246ec2d07dced20b2eefb573769013c","d09602153f33ad2265c68ec83dc74c1afd4831c4813d3f738f5a08f4d8c5ef60"],"slots":3,"wave":1}
{"bid":"pool-c834ada55f9f5d50139a419b48074287ae0428068d5d4df0ce811802fb659b7b","cap":522242,"depth":4,"model":"moonshotai/kimi-k3.1-pro","route":"deepinfra/bf16","scopes":["65a500e654453bff9d2ba4760e641a2a53258f42028134d6a4fa8a58453a3b3d","77382b9e851626ffca299fc0deacc060992bf13a638891aed8d8b9a20224d7be"],"slots":8,"wave":1}
{"bid":"pool-de4adec361b3f0df9010794292ba6ff24d3b89b42a8ba392740821b61ad2a742","cap":705026,"depth":5,"model":"moonshotai/kimi-k3.1-pro","route":"deepinfra/bf16","scopes":["867755d8bc1d250e264b9cea02a6fe2b499143eefd37d69365e9e2eab0ca1d55"],"slots":2,"wave":1}
{"bid":"pool-ab4d78704aa4c50fe32a60bb3fd4a64dc8d6468e8ae450c017ebde5b27ab53d2","cap":99226,"depth":1,"model":"moonshotai/kimi-k3.1-pro","route":"deepinfra/bf16","scopes":["62ce66f4afbe8815e0b1f8c8e1d7ff61acbff821243a55cacf1beeeb27437c4b","a8800cee36c8e48278d324d1f83a0138db831ac44b5e663d78184a648d692742","f59eb5da56f832c856dd92b21d5a3a70c526ed2579b0b304b00c3861476dd407","74345446026a08feb6425e9a541ae8707dfd93afb22ff8b42b0adff1756873c5","22afd2bfb5d848faa5e4f8f3ae5c459415ebeec8d950116372513ffbd4d1e818","3565ed31802f109bc53b875a557da023c32c86501de164b11f46b50d0ddde356","a2a72063940d310b0f692d0c2ff80e2083c18fef7b2c7e4588229e090e3b2a32","f72d2e230e6751298ed3f8230581cd4f12e2bcd89267346e646da81416180f28","712a5f96dd6b2d59ffde46c28548a25e10a2657ea5c3247e0b9c09d0968c8b1e"],"slots":157,"wave":2}
{"bid":"pool-0de69bb2f0f5b131f2b67a1e0c7c3dd3bd154d2decea6881fff309737a72e11b","cap":219342,"depth":2,"model":"moonshotai/kimi-k3.1-pro","route":"deepinfra/bf16","scopes":["c8fc388b0c8b76a27ab334a53025b3f444f41d4ab76eb7cee009c75c2ae57a58","b490d5e48c857d69e8ab28cdbc0996692239bb536f81c3c003cb5ef1b4b24eb3","4c8ab5834351fab0ab32df0e2859656fb82b02e4f871a649b8204277e6b9c9e9","84192d57fd125a4733e2eaedddcf5547d18b82d0be2e2accca33087bded1c8ef","979506b3d8e759589f3a5a906b2f587170d7649b0ee37979a65ef792d3885514","0a2fb95613a82bdbd3a10474b963cfdbf1cb38f3070caa30a77ee6a183b118e4","e1535ffd4e03980dddaf2a325bff8893ed4f1297526e17d3d32a52bca2ee88da","91c03fda4e5713d03602681e7a36f537ea3c3f6066d7259e98e47a339805006d","d3fa5c7970a558ea266f532358557d822e75c94c5cc821b2e47b54a1f5b2bef8","708aa793c78d6359b311228822bdb3cff59ef89493a82069101d712efef4bbe0","762ab2d4b8fe42a95758e57953d17d5e783fa9e5023c480c40cb82814da0d340"],"slots":191,"wave":2}
{"bid":"pool-eae82d7947bd18e5eda37b779ebeb5f2f79f6fefac785c26aac102777b443482","cap":360347,"depth":3,"model":"moonshotai/kimi-k3.1-pro","route":"deepinfra/bf16","scopes":["2bf59f57212cdef5c9473a914e7826ba8edd74c6a42bbddfdc2bb3df1ffe14f3","8d7d982158a2d2edfcf5438184f52f11073ab76e5fac141bf68dcb4f806177a9"],"slots":12,"wave":2}
{"bid":"pool-99a3d5fa544fad11117c4988461062f14279bf7aa7e7ebcc3037f8231289ab1a","cap":522242,"depth":4,"model":"moonshotai/kimi-k3.1-pro","route":"deepinfra/bf16","scopes":["6d5e0fc65e57169b8dc26deadc2277b1af612e5ed46a959080e3cc89efc8601a","297f5808b2cb425c66013552d3bb179a6c23f0c8decf23dbc21a86e3d1ab0cfa","3ddeedaa891dfa838927637a8a36b5895c583e9cb25204e67feb19999ffe5de9"],"slots":35,"wave":2}
{"bid":"pool-ba3e20e188038d977faf7be8defc824dec131e3fb5e7ee1125ec1e52841d8500","cap":705026,"depth":5,"model":"moonshotai/kimi-k3.1-pro","route":"deepinfra/bf16","scopes":["2c1a67ec143316cf84b93f77e6e2dadb3d235a7f5f897494efde93864c4fb53d","2621f200a8f4560879e0e247de1e2f8d7e2b0fe3fce2340cf6a9f2b7bc712de0"],"slots":5,"wave":2}
{"bid":"pool-6620ea24ab886c5daa08a7593c8c0a36c4cd2e0fc1527b03922811fe688cdc55","cap":99226,"depth":1,"model":"moonshotai/kimi-k3.1-pro","route":"deepinfra/bf16","scopes":["f99ae0955e41f92b0b127e509d01df621b96a3bdfc823e433e452fa568e45989","e0d951c1f2f31442da91b3c4cea26e0dbb416f3c6f541d5e79a18d5fc4548784","1c6560a8e7b69229c5513557284471a26917b8d18b0d89b694874651c55c347e","c482335a3ebdb9b855cd0c4dbe102d1cc21eab89ac24f7e1f9337ecf94f45c20","c69867330de37b8ea0685e31d0d4bf7177706f9580dcda1dcac2a342bc0773e0","876d57e6f3264920d2be30c486c00cfeb2e1d3c82a858753d96f1fd954339107","a6a6ea2430ac1ca9d2234f369443b4c47638b6182673d797d2c1fc845f9fef81","25c944fea6e0f35606b596e1f58238f24224be26091d5553dacf08c87d291e79","155742852e76391ac01e399b447eac168d1817ad49697d247f18d6ffa80e1633","3acde702dd4e1f45abfa7cca2111344f1c3c771756dad11b9595dd8d5a4e43b6","50c7cbcf66e1954d35542d900ce65f3e54f81d3ad93573d823be8ea4e4678315"],"slots":197,"wave":3}
{"bid":"pool-ae29823d5ebf8238e7d54db9b7ac952ba65fd4d20b335c7fa9f57cb27b810ef6","cap":219342,"depth":2,"model":"moonshotai/kimi-k3.1-pro","route":"deepinfra/bf16","scopes":["db9af2f3d558fa725a8ae38d6bd1d58fc2d970c05ba020815edafcb5b8b08510","91bfd1318acb5d04608f8f7d5ea7e57e1bf60fd7ba6f6c6b520e5bf8ea6e02da","590cd6f194c7b42c980eb1c1513e6edac0e6bf2bdb8629d7bbb9c12240f655c8","ab39f7586de7aa89261ca8086004bb531ad6216557e34b302c267e155c3730d5","49e60caa8e57572bc4ca57447918bd0c4af64744412e548e0da73e45991d80e0","2b98f4b357efbfad50a12cbadfefe5c56e64d32389ffeb408c903d1b57f850c0","551b23d8842e3f81d152a0ca2e1a98e43184275feb70fcf0615fab0cf7be633b","c2591c0ea3a4cd928c2669c53adc9b2a8260cf075be0e8920da56003d0e9a492","3aa68927577b5e6695b77929a05e5dad4665ce58d893bb6ddd40016a8f20a416","45631bf593770eb2122be7d9e05bdec2df289aea9943ff6508ba0c44e3ec585d","3796edd110dccf8a16df04bb2d10247d3e182821f253b92c57d225664904cce3","7649115bf151f87c783aa7a0ec8b9097284bd9960178f14f65fc24af4419f840","87d18eb4b12463b1e4c3e47fece670256f10870240c0f11328dd150e0a16d702"],"slots":238,"wave":3}
{"bid":"pool-bad955536b8f18fcdc3d10cc789dbb7de29e5137e5d814e016f5d66d1ad3142d","cap":360347,"depth":3,"model":"moonshotai/kimi-k3.1-pro","route":"deepinfra/bf16","scopes":["311c6b301318afc3718232ab4b75d8bb1037e58394fe15792b54ef046a3cb362","de3cdeeea6c9c1b1bcb529d1978da423b69fb7b8289cb8024df0ea4ac7813ef7"],"slots":15,"wave":3}
{"bid":"pool-12ea18b13f34d6da7c72b2b56fe87242279d359dcf27dccf357455b54703816c","cap":522242,"depth":4,"model":"moonshotai/kimi-k3.1-pro","route":"deepinfra/bf16","scopes":["45f6a5810934f5099233d86d77327e4494f586906b445df609a7940ce64f6e74","f5ba71f9f31f641b528532907382f2fd90aa6781587971918c93abf1d69d2482","6291e9a919198d6aab3d4dcae33e683ec7990be451f14086326e42dbf84221a3","0e8c00bbb62db04c67b13c6914f8d0c571a57eaeb72574edaa97ffcf890aed7d"],"slots":47,"wave":3}
{"bid":"pool-6285f87e0f92e4bea8b41a66f9700d95788701b5615e0c9f62c677e311d9ee40","cap":705026,"depth":5,"model":"moonshotai/kimi-k3.1-pro","route":"deepinfra/bf16","scopes":["df810224f60bafd1df477f3230247efb3ab02600d6312e76e50acbd6765994bc","33566bdc7eec62d9cb61430727bc86710cfc6f03a6a73d6e151b1bf25e77a5bb"],"slots":3,"wave":3}$pins$;
  model_id constant text := 'moonshotai/kimi-k3.1-pro';
  route_id constant text := 'deepinfra/bf16';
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
  IF encode(sha256(convert_to(inventory,'UTF8')),'hex')<>'670b0f6da7f9512b268454841251f4d3e1da9f6ef495fe9f010eb3ee92f33281'
  THEN RAISE EXCEPTION 'Sales Kimi registration digest differs'; END IF;
  IF NOT EXISTS (SELECT FROM public.collection_selected_slots)
  THEN RAISE EXCEPTION 'Sales Kimi requires existing selections'; END IF;

  FOR r IN SELECT v.* FROM regexp_split_to_table(inventory,E'\n') line
    CROSS JOIN LATERAL jsonb_to_record(line::jsonb) v(
      bid text,wave integer,depth integer,model text,route text,cap bigint,slots integer,scopes text[])
  LOOP
    IF r.bid IS NULL OR r.bid !~ '^pool-[0-9a-f]{64}$' OR (r.model,r.route) IS DISTINCT FROM (model_id,route_id)
       OR r.wave NOT BETWEEN 1 AND 3 OR r.depth NOT BETWEEN 1 AND 5 OR r.slots<2 OR r.cap<1
       OR cardinality(r.scopes)<>1+(r.slots-2+19)/20
    THEN RAISE EXCEPTION 'Sales Kimi invalid batch'; END IF;
    names:=array_append(names,r.bid);
    slots_total:=slots_total+r.slots; calls_total:=calls_total+r.slots*r.depth; budget:=budget+r.slots*r.cap;
    prefix:=format('Sales1000w%sd%s-s',r.wave,r.depth);
    caps:=jsonb_build_object(model_id,r.cap);
    SELECT jsonb_agg(prefix||i::text ORDER BY i),jsonb_agg(model_id ORDER BY i)
      INTO scenarios,models_list FROM generate_series(1,r.slots) slots(i);
    INSERT INTO pg_temp.eval_1157_windows
      SELECT id,r.bid,format('Sales 1000 Kimi (sales-1000-kimi-2026-12-25) wave %s depth %s part %s',r.wave,r.depth,i),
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
    THEN RAISE EXCEPTION 'Sales Kimi batch differs'; END IF;
    sizes:=sizes||format(' WHEN b.batch_id=%L THEN total<>%s',r.bid,r.slots);
    depths:=depths||format(' WHEN b.batch_id=%L THEN %s',r.bid,r.depth);
    predicates:=predicates||format($check$
      OR (batch_id=%L AND slot BETWEEN 0 AND %s AND model=%L AND mode='live' AND attempt=1
          AND scenario_id=%L||(slot+1)::text AND budget_microusd=%s
          AND deepline_key_id IS NULL AND reward_rate_bps IS NOT DISTINCT FROM 13000)$check$,
          r.bid,r.slots-1,model_id,prefix,r.cap);
  END LOOP;
  IF (SELECT count(DISTINCT v) FROM unnest(names) v)<>15 OR slots_total<>1000
     OR calls_total<>1846 OR budget<>208364286
     OR (SELECT (count(*),sum(slot_count),sum(max_spend_microusd)) FROM pg_temp.eval_1157_windows)
        IS DISTINCT FROM (71::bigint,1000::bigint,208364286::numeric)
     OR (SELECT (count(*),sum(slot_count)) FROM pg_temp.eval_1157_windows WHERE opening)
        IS DISTINCT FROM (5::bigint,10::bigint)
     OR EXISTS (SELECT FROM public.collection_selected_slots WHERE batch_id=ANY(names))
     OR EXISTS (SELECT FROM public.collection_jobs WHERE batch_id=ANY(names))
     OR EXISTS (SELECT FROM public.collection_standing_route_slots
                 WHERE source_batch=ANY(names) OR successor_batch=ANY(names))
     OR EXISTS (SELECT FROM arena_ops.priority_audit JOIN pg_temp.eval_1157_windows USING(scope_sha256))
  THEN RAISE EXCEPTION 'Sales Kimi totals differ or prior activity exists'; END IF;

  INSERT INTO arena_ops.approved_scopes(scope_sha256,purpose,slot_count,max_spend_microusd,enabled)
    SELECT scope_sha256,purpose,slot_count,max_spend_microusd,false FROM pg_temp.eval_1157_windows
    ON CONFLICT (scope_sha256) DO NOTHING;
  IF EXISTS (SELECT FROM pg_temp.eval_1157_windows w LEFT JOIN arena_ops.approved_scopes a USING(scope_sha256)
              WHERE (a.purpose,a.slot_count,a.max_spend_microusd)
                    IS DISTINCT FROM (w.purpose,w.slot_count,w.max_spend_microusd)
                 OR (a.enabled AND NOT w.opening))
  THEN RAISE EXCEPTION 'Sales Kimi scope differs'; END IF;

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
      THEN RAISE EXCEPTION 'Sales Kimi unexpected size guard'; END IF;
      IF expected=2 THEN
        revised:=depths||before_depth;
        IF strpos(patched,revised)=0 THEN patched:=replace(patched,before_depth,revised); END IF;
        IF cardinality(string_to_array(patched,revised))<>2
        THEN RAISE EXCEPTION 'Sales Kimi unexpected turn guard'; END IF;
      END IF;
    ELSE
      anchor:=last_pin; revised:=suffix||','||last_pin;
      IF cardinality(string_to_array(body,anchor))<>expected+1
      THEN RAISE EXCEPTION 'Sales Kimi admission predecessor differs in %',fn; END IF;
      patched:=CASE WHEN strpos(body,revised)>0 THEN body ELSE replace(body,anchor,revised) END;
    END IF;
    IF EXISTS (SELECT FROM unnest(names) v WHERE cardinality(string_to_array(patched,v))<>expected+1
               OR (patched<>body AND strpos(body,v)>0))
    THEN RAISE EXCEPTION 'Sales Kimi partial or duplicate roster in %',fn; END IF;
    IF patched<>body THEN EXECUTE patched; END IF;
    IF (SELECT to_jsonb(p)-'prosrc' FROM pg_proc p WHERE p.oid=fn) IS DISTINCT FROM attrs
       OR pg_get_functiondef(fn) IS DISTINCT FROM patched
    THEN RAISE EXCEPTION 'Sales Kimi function attributes changed in %',fn; END IF;
  END LOOP;

  SELECT pg_get_expr(conbin,conrelid) INTO STRICT body FROM pg_constraint
   WHERE conrelid='public.collection_jobs'::regclass AND conname='collection_synthetic_key_scope' AND contype='c';
  SELECT count(*) INTO registered FROM unnest(names) v WHERE strpos(body,v)>0;
  IF registered NOT IN (0,cardinality(names)) THEN RAISE EXCEPTION 'Sales Kimi partial job constraint'; END IF;
  IF registered=0 THEN
    ALTER TABLE public.collection_jobs DROP CONSTRAINT collection_synthetic_key_scope;
    EXECUTE format('ALTER TABLE public.collection_jobs ADD CONSTRAINT collection_synthetic_key_scope CHECK ((%s)%s) NOT VALID',
                   body,predicates);
  END IF;
END $register$;

DO $restore_acl$
DECLARE state record;
BEGIN
 SELECT * INTO STRICT state FROM eval_1157_acl;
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
     OR EXISTS (SELECT FROM public.collection_selected_slots JOIN pg_temp.eval_1157_windows USING(batch_id))
     OR EXISTS (SELECT FROM public.collection_jobs JOIN pg_temp.eval_1157_windows USING(batch_id))
     OR EXISTS (SELECT FROM arena_ops.priority_audit JOIN pg_temp.eval_1157_windows USING(scope_sha256))
  THEN RAISE EXCEPTION 'Sales Kimi opening drift or prior activity'; END IF;
  UPDATE arena_ops.approved_scopes a SET enabled=true FROM pg_temp.eval_1157_windows w
   WHERE a.scope_sha256=w.scope_sha256 AND w.opening AND NOT a.enabled;
  IF (SELECT count(*) FROM arena_ops.approved_scopes a JOIN pg_temp.eval_1157_windows w USING(scope_sha256)
       WHERE a.enabled AND w.opening)<>5
     OR EXISTS (SELECT FROM arena_ops.approved_scopes a JOIN pg_temp.eval_1157_windows w USING(scope_sha256)
                 WHERE a.enabled AND NOT w.opening)
  THEN RAISE EXCEPTION 'Sales Kimi must open exactly five pairs'; END IF;
END $open$;
DROP TABLE pg_temp.eval_1157_windows;
COMMIT;
