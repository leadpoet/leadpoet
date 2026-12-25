-- Poet sales-1000-opus-2026-12-25. Register Claude Opus 5.6 (Google, named retention exception) on the corrected Sales 1000 cases.
-- templates 3beb1424cdb35df1f5bb7527cb2dd4be86dcf768169bc2207ce0001d4be832fe
-- design    e7fbf4280094ee583a053f225170ebf64c6eb41ab917c092eb057259422e1767
-- Fifteen batches, 1,000 slots, 71 exact windows. Open only the five wave-1 pairs (10 slots).
-- Apply only after both the gateway and the vault build that carry zero_retention in their claim are live.
-- With either one older, these requests are refused, and each slot has one attempt, so an early draw would close its batch for good.
-- This neither selects slots nor claims or dispatches jobs. Earlier Sales rows stay untouched.
BEGIN;
SET LOCAL search_path=pg_catalog;
SET LOCAL lock_timeout='5s';
SET LOCAL statement_timeout='60s';
SELECT pg_advisory_xact_lock(hashtextextended('lab-arena-claim-control',0));
SELECT pg_advisory_xact_lock(hashtextextended('collection_refill:finney:71',0));
SELECT pg_advisory_xact_lock(hashtextextended('collection_claim:finney:71',0));

CREATE TEMP TABLE eval_1173_acl ON COMMIT DROP AS
 SELECT nspacl,has_schema_privilege('lab_arena_owner','public','CREATE') AS had_create
 FROM pg_namespace WHERE nspname='public';
GRANT CREATE ON SCHEMA public TO lab_arena_owner;

CREATE TEMP TABLE eval_1173_windows (
  scope_sha256 text PRIMARY KEY CHECK(scope_sha256 ~ '^[0-9a-f]{64}$'),
  batch_id text NOT NULL, purpose text NOT NULL, slot_count integer NOT NULL,
  max_spend_microusd bigint NOT NULL, opening boolean NOT NULL
) ON COMMIT PRESERVE ROWS;

DO $register$
DECLARE
  inventory constant text := $pins${"bid":"pool-91ac45281ca2afa7298c643fd6dfd2b75bebdd607029516383336680e0d0c955","cap":192185,"depth":1,"model":"anthropic/claude-opus-5.6","route":"google-vertex/global","scopes":["886706248cb13faabddd4378b10405988ab0a4057c7a19b3afb42d152e4ff556","2cf9db48d8f09dcae3e293e292f33c0e476b65865518768b5133e273097ff08d","dc998c3999f5812242fbc6bcc4ee1c0e1bf20858d1d3c9463de0f15f59209c12"],"slots":40,"wave":1}
{"bid":"pool-1ed8442fc8fca6b09aba0b8ed09d6c9a50505ef1d44be6b21f72951f5888d79f","cap":417793,"depth":2,"model":"anthropic/claude-opus-5.6","route":"google-vertex/global","scopes":["ece401dc2ee256233d423788d2f68e7492299c6dddd37d8a14c1a3752bd1653b","b5f501cba9f3ef47f671402e46b63aee2f171b32f61a2cfc4759dbd1643ea855","16cfc01458b74d3f562f488fb9c459965d0ebb309a6b773c64cffa17c8967ca8","3cfaa8c2082f0bc88f583961a5245cbac491766ba3ac03c52d246a3736f6f338"],"slots":47,"wave":1}
{"bid":"pool-fee3e7a50799d1ee8de0fa695ab7b59857c0abdaa230940290a76d837f9b79b4","cap":676825,"depth":3,"model":"anthropic/claude-opus-5.6","route":"google-vertex/global","scopes":["bd10516e06abc62597fc4d7d90d3e6ff1d1aad86b4151483a034db07c4121741","cff653c0f1113a0faef4a4cb2941664f8cefd059e657916d6f59dd3c80b8e17b"],"slots":3,"wave":1}
{"bid":"pool-bacfb2a30c86fa2e83620d527581c83de15b48218634b97f4d0850602829d465","cap":969280,"depth":4,"model":"anthropic/claude-opus-5.6","route":"google-vertex/global","scopes":["79f7c154aea6f34d83ed37dcdd5d2a51e7222d1ae7336af512e29ee157a22068","6da26d48c89d0a640b6cc449d13959836fab5ed484ce6c5992e8c5030642b407"],"slots":8,"wave":1}
{"bid":"pool-2535d32e31c7b137069d5d691bd59e4048f6c7febf221cbb349cdb458d9ac174","cap":1295158,"depth":5,"model":"anthropic/claude-opus-5.6","route":"google-vertex/global","scopes":["359f560502a078639a26618c007040be729c718487ae8d42c6146a8426da3fff"],"slots":2,"wave":1}
{"bid":"pool-c272f55563556bfca16c205ac067339967a007c0f01715e58204c208f11c6a68","cap":192185,"depth":1,"model":"anthropic/claude-opus-5.6","route":"google-vertex/global","scopes":["e40ce8d5a472f371a3590dcc088582dfa0bb98adedef9405763ebc7bef1e8946","ff1a00a7eb04d3f79b2e9ce5133919d655b0025bc87300b7c1153248286e0d92","88032a8734cebe6bcc2c116a2ea091fb4f2c14630882b4cc2df3312fdca10ccf","33e81c0928743a64bcae578921bd19c05c002ce60ff30704fb6f4189e70e8f91","1d22569704e0fc93a9f2f86b560f23dfbe536eb36b8909fe1b9b4bdc25903d33","849f97dabcf2b4e09aab3efe45d190b663868718e0b15747143e29554e99b681","95dd51bfb41645b338c7ccdfa2a5f2cd1f2d4c5c87e046f46dc3a139fc4ce99b","0d162fa0f43095140c46e663bee20a3fa8d2791f81af67681a10cee5390aa7f6","ae942a9748ced6f042b6615b931603a4e7936fc50e77c36968f9a4032554fafc"],"slots":157,"wave":2}
{"bid":"pool-f6b40b9386daa0a0ca9ee58705673f086fcd6da3cd17f89416476451dd550a12","cap":417793,"depth":2,"model":"anthropic/claude-opus-5.6","route":"google-vertex/global","scopes":["7cc27f2020a63d5fa25fcffa6408ea7cb6987a271f8e8acbcedacc26247ac6e6","016f422fda5c22e71ab628cb4e3dcb413ae3185e8b75e822ee6cf696f987a5a4","9c3cab7a411b4ea90517bac9b758f076ec8bcc74d8bc1012160db8adcefbdcf1","ff49b8768d319c23af2f2f6a776de833a0bf4ca0a233b648b7f31c05cd58006f","a203b873214b1316ab927cfb8fdf3f04637ece697fa1e3530aadc67e8fb48932","466a5d3e7465ca72f173e56554a93cbe054a21a2157e5b4cc89c1f47f10fff03","3c157b77803687aabb3948ad4fb6dbdda40ee601840c6a93ff8f4154dc3644af","7e2d74791d00e0c543f460615dc932cb8fc2ccbbf88c1cb1e1f8435b683a7a6e","eb23e7337f43839c48978116e24bc3aee09d60e4606cd2e0dc89771a1d6ab668","30cfd7467054dcb1e0a7b03cb296963a553e406eecaa525db9008c9e06e2be2e","fc7793b89ed488ae0dca305e448a5e919ff84eaa2ea88c4166c86f34dba91ac2"],"slots":191,"wave":2}
{"bid":"pool-0f68ec6de1ce439c592155b79f46bf88e8ea4e2bd45491936f72afb686787184","cap":676825,"depth":3,"model":"anthropic/claude-opus-5.6","route":"google-vertex/global","scopes":["b76ac79816620c860f7724ef28a18d0099921b8a7f60fa75e1e508cf98a0bb39","69368ff0de543a7b87ca1d4aceb1b9a6f4e502d3fe3d764e2751f686fec010a0"],"slots":12,"wave":2}
{"bid":"pool-237340cfcef6b135887a043ef184e2e759f7a9c907c9bacf3e9d3dfd75f5716a","cap":969280,"depth":4,"model":"anthropic/claude-opus-5.6","route":"google-vertex/global","scopes":["a42503ebaf6e5e8fbd16cefd5e2c45683e31e47425b2e8121c34500dcd871e47","791e7e1a5429784d0a4a60336b2fe9d5c4a600ad946822ece29b4220c0c79987","a35d5eedd81753d4cb6ea338348c7550473aee0564ef87ad5ddc40d9ed439566"],"slots":35,"wave":2}
{"bid":"pool-9a2459e5fb433d0b01c0b596da3af301fb487a22b6b443ce0c135b6dc61de693","cap":1295158,"depth":5,"model":"anthropic/claude-opus-5.6","route":"google-vertex/global","scopes":["2aa3b20e73f358cd5b2b5520f03269483dc11e21d14f6a2cc7c60cdda6fe359a","fd9b27c33a61d9b6d94904e2078db270527c67a628f78c5943965c14aca3304c"],"slots":5,"wave":2}
{"bid":"pool-d6d8346d7b37e59021619ba7bf8c4a099b0fec99b648f09468cc33ab8c4b8fa0","cap":192185,"depth":1,"model":"anthropic/claude-opus-5.6","route":"google-vertex/global","scopes":["697aaccb53863deb322427f837d52c17bd00003f0ce6d14b800fa229664b8e6c","077e2cfdec6038abba99e4c393a15829c379ef4f3cb89732f8b563e0a9296372","b7e1db15b82175ee96503ae4f13755ece17fdb27624018a8ecb04bf2673148f6","df944350c62f6ad1ec4e0e0135815a7689e6d10f3471e61da1a9ba9fcd2c7d8f","c9f02f0e40c630e564fbe505f34098e85b9f3e865baaeffbf9b2d4205e54421b","fbbb163e39b2399c8855ef80c828f15876ad5b2bfc73f5f049691a7330a6084f","852504798c894f549bccea0948c4291e1f955ad6e44d048186fc190a834d6a0c","1be29a32a91b21c61aec17de8edaa9d33f22c4625bd5d301410841c88a7eba74","a1e661c0b245ede6ff8c348eb707b631b7d1541ac042e80298a46e0d1050e6c4","cb1864aa3c713cc46c3d065399cd4e60249fe6c5732b713f9bf8a1cefbdadc1b","7b64ef22fa272ccb9d52352656d8a625ee7aec42a084b4795b5b9a7460d9ac86"],"slots":197,"wave":3}
{"bid":"pool-329ceb7df3f2c0882d3f27275e0c1965c4a1ae2bb337b6f10aa0a03237f83dab","cap":417793,"depth":2,"model":"anthropic/claude-opus-5.6","route":"google-vertex/global","scopes":["89b7cca2104c6f5438edbc5dd7e468095f6ae2a0cba7bc0f40b42abbe0c47a4e","af5e3350284f7f90ff38392f749d1a3f4801299e58734ef387129ccfa3c87fa2","4f950f516f46c64fcdc1eea606d4a3925952a8c2933247ad0dfc50dd9dbe5fc7","e214be66081769b919b8cb4d3c84742e839bdcf43e0e0b3872508baede85e08d","e68147df2d4beb0f1188ccd5b1cd5104a44935b78581c84a2a3a89cd86778bb1","aec7e2052f50e8a4311b62c3d45cf3a28875d2b4af3451b2c888dd0284df9478","7fe066e132790e6faf4f63606994f3bbf887a424a0d8b68b40b168c6cf77b13f","e72d312dee26b825f5046fc76d53b275ca7aab0e2946552aae01706f632b9852","9ea6ecb8e6b046b46095bffe4ffbd6bd8bb6cd2bdd0fd868c605e75336565912","2551fddbcf5387328ac4ad3b0111625f6e18a51a67bf3611f4fd91d2284c66d0","5f8947b9d10e8c6958cb7b2691e9bad8dc253d1b0e0e47f2195426703ba5e5ce","eab0a10e9d5c50ef72f70fe06cfa330c81404fdb0e672b705b27472b6cc04798","46f5d56cfa54c72032532b9396e82f5b7789531312805ec257b52f0a3ba0326d"],"slots":238,"wave":3}
{"bid":"pool-e73a68f4f43286c10ad609ddab4344814f9cc5ca32b673c3f494525029b02083","cap":676825,"depth":3,"model":"anthropic/claude-opus-5.6","route":"google-vertex/global","scopes":["d177b25e18cb66dc299e831e8ed19d9a383ada83a85550597fcfa5b099a40f0f","21cc28cf3800b54270c419e7b1ebedc3b57a163e7fa14638391cccf2031c7405"],"slots":15,"wave":3}
{"bid":"pool-dd9ed035e30d0b16d9174437f5a71a67d976ae50d517419ce637ac1e743d68b4","cap":969280,"depth":4,"model":"anthropic/claude-opus-5.6","route":"google-vertex/global","scopes":["2f4ca15b24eb4c35b34c626695fa106f3f2783dcf99a38aed5b7df00a1a21f91","23bbc668256423357c66df0649822f8892c73aee439b62b87895d05cf45d4719","c4c00e1f4905572063045ab0817d20a1ade35a901a88f91dfbf115b321a43eea","b12571356f35c132b26ffcf6379ba2c4b4e440a4ffb18c272ba4ed440c4aaab7"],"slots":47,"wave":3}
{"bid":"pool-e73cb29c66bcfa3ce5095111d11c04454c5cc1dcf56be635fe2171fab48026ae","cap":1295158,"depth":5,"model":"anthropic/claude-opus-5.6","route":"google-vertex/global","scopes":["f89e910627b997d70bbf2f3c1ed8d242df5c29fc696083d1e277f1df2119ff47","36191165c34cc8f798f360d8be9cf8ca02c1c181118585e2a749644ed5c0f7aa"],"slots":3,"wave":3}$pins$;
  model_id constant text := 'anthropic/claude-opus-5.6';
  route_id constant text := 'google-vertex/global';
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
  IF encode(sha256(convert_to(inventory,'UTF8')),'hex')<>'e2223dd2101fe3eee4c208bbe69bb9436ad043fab74b2c284d78c1e805131f25'
  THEN RAISE EXCEPTION 'Sales Opus registration digest differs'; END IF;
  IF NOT EXISTS (SELECT FROM public.collection_selected_slots)
  THEN RAISE EXCEPTION 'Sales Opus requires existing selections'; END IF;

  FOR r IN SELECT v.* FROM regexp_split_to_table(inventory,E'\n') line
    CROSS JOIN LATERAL jsonb_to_record(line::jsonb) v(
      bid text,wave integer,depth integer,model text,route text,cap bigint,slots integer,scopes text[])
  LOOP
    IF r.bid IS NULL OR r.bid !~ '^pool-[0-9a-f]{64}$' OR (r.model,r.route) IS DISTINCT FROM (model_id,route_id)
       OR r.wave NOT BETWEEN 1 AND 3 OR r.depth NOT BETWEEN 1 AND 5 OR r.slots<2 OR r.cap<1
       OR cardinality(r.scopes)<>1+(r.slots-2+19)/20
    THEN RAISE EXCEPTION 'Sales Opus invalid batch'; END IF;
    names:=array_append(names,r.bid);
    slots_total:=slots_total+r.slots; calls_total:=calls_total+r.slots*r.depth; budget:=budget+r.slots*r.cap;
    prefix:=format('Sales1000w%sd%s-s',r.wave,r.depth);
    caps:=jsonb_build_object(model_id,r.cap);
    SELECT jsonb_agg(prefix||i::text ORDER BY i),jsonb_agg(model_id ORDER BY i)
      INTO scenarios,models_list FROM generate_series(1,r.slots) slots(i);
    INSERT INTO pg_temp.eval_1173_windows
      SELECT id,r.bid,format('Sales 1000 Opus (sales-1000-opus-2026-12-25) wave %s depth %s part %s',r.wave,r.depth,i),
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
    THEN RAISE EXCEPTION 'Sales Opus batch differs'; END IF;
    sizes:=sizes||format(' WHEN b.batch_id=%L THEN total<>%s',r.bid,r.slots);
    depths:=depths||format(' WHEN b.batch_id=%L THEN %s',r.bid,r.depth);
    predicates:=predicates||format($check$
      OR (batch_id=%L AND slot BETWEEN 0 AND %s AND model=%L AND mode='live' AND attempt=1
          AND scenario_id=%L||(slot+1)::text AND budget_microusd=%s
          AND deepline_key_id IS NULL AND reward_rate_bps IS NOT DISTINCT FROM 13000)$check$,
          r.bid,r.slots-1,model_id,prefix,r.cap);
  END LOOP;
  IF (SELECT count(DISTINCT v) FROM unnest(names) v)<>15 OR slots_total<>1000
     OR calls_total<>1846 OR budget<>395081888
     OR (SELECT (count(*),sum(slot_count),sum(max_spend_microusd)) FROM pg_temp.eval_1173_windows)
        IS DISTINCT FROM (71::bigint,1000::bigint,395081888::numeric)
     OR (SELECT (count(*),sum(slot_count)) FROM pg_temp.eval_1173_windows WHERE opening)
        IS DISTINCT FROM (5::bigint,10::bigint)
     OR EXISTS (SELECT FROM public.collection_selected_slots WHERE batch_id=ANY(names))
     OR EXISTS (SELECT FROM public.collection_jobs WHERE batch_id=ANY(names))
     OR EXISTS (SELECT FROM public.collection_standing_route_slots
                 WHERE source_batch=ANY(names) OR successor_batch=ANY(names))
     OR EXISTS (SELECT FROM arena_ops.priority_audit JOIN pg_temp.eval_1173_windows USING(scope_sha256))
  THEN RAISE EXCEPTION 'Sales Opus totals differ or prior activity exists'; END IF;

  INSERT INTO arena_ops.approved_scopes(scope_sha256,purpose,slot_count,max_spend_microusd,enabled)
    SELECT scope_sha256,purpose,slot_count,max_spend_microusd,false FROM pg_temp.eval_1173_windows
    ON CONFLICT (scope_sha256) DO NOTHING;
  IF EXISTS (SELECT FROM pg_temp.eval_1173_windows w LEFT JOIN arena_ops.approved_scopes a USING(scope_sha256)
              WHERE (a.purpose,a.slot_count,a.max_spend_microusd)
                    IS DISTINCT FROM (w.purpose,w.slot_count,w.max_spend_microusd)
                 OR (a.enabled AND NOT w.opening))
  THEN RAISE EXCEPTION 'Sales Opus scope differs'; END IF;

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
      THEN RAISE EXCEPTION 'Sales Opus unexpected size guard'; END IF;
      IF expected=2 THEN
        revised:=depths||before_depth;
        IF strpos(patched,revised)=0 THEN patched:=replace(patched,before_depth,revised); END IF;
        IF cardinality(string_to_array(patched,revised))<>2
        THEN RAISE EXCEPTION 'Sales Opus unexpected turn guard'; END IF;
      END IF;
    ELSE
      anchor:=last_pin; revised:=suffix||','||last_pin;
      IF cardinality(string_to_array(body,anchor))<>expected+1
      THEN RAISE EXCEPTION 'Sales Opus admission predecessor differs in %',fn; END IF;
      patched:=CASE WHEN strpos(body,revised)>0 THEN body ELSE replace(body,anchor,revised) END;
    END IF;
    IF EXISTS (SELECT FROM unnest(names) v WHERE cardinality(string_to_array(patched,v))<>expected+1
               OR (patched<>body AND strpos(body,v)>0))
    THEN RAISE EXCEPTION 'Sales Opus partial or duplicate roster in %',fn; END IF;
    IF patched<>body THEN EXECUTE patched; END IF;
    IF (SELECT to_jsonb(p)-'prosrc' FROM pg_proc p WHERE p.oid=fn) IS DISTINCT FROM attrs
       OR pg_get_functiondef(fn) IS DISTINCT FROM patched
    THEN RAISE EXCEPTION 'Sales Opus function attributes changed in %',fn; END IF;
  END LOOP;

  SELECT pg_get_expr(conbin,conrelid) INTO STRICT body FROM pg_constraint
   WHERE conrelid='public.collection_jobs'::regclass AND conname='collection_synthetic_key_scope' AND contype='c';
  SELECT count(*) INTO registered FROM unnest(names) v WHERE strpos(body,v)>0;
  IF registered NOT IN (0,cardinality(names)) THEN RAISE EXCEPTION 'Sales Opus partial job constraint'; END IF;
  IF registered=0 THEN
    ALTER TABLE public.collection_jobs DROP CONSTRAINT collection_synthetic_key_scope;
    EXECUTE format('ALTER TABLE public.collection_jobs ADD CONSTRAINT collection_synthetic_key_scope CHECK ((%s)%s) NOT VALID',
                   body,predicates);
  END IF;
END $register$;

DO $restore_acl$
DECLARE state record;
BEGIN
 SELECT * INTO STRICT state FROM eval_1173_acl;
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
     OR EXISTS (SELECT FROM public.collection_selected_slots JOIN pg_temp.eval_1173_windows USING(batch_id))
     OR EXISTS (SELECT FROM public.collection_jobs JOIN pg_temp.eval_1173_windows USING(batch_id))
     OR EXISTS (SELECT FROM arena_ops.priority_audit JOIN pg_temp.eval_1173_windows USING(scope_sha256))
  THEN RAISE EXCEPTION 'Sales Opus opening drift or prior activity'; END IF;
  UPDATE arena_ops.approved_scopes a SET enabled=true FROM pg_temp.eval_1173_windows w
   WHERE a.scope_sha256=w.scope_sha256 AND w.opening AND NOT a.enabled;
  IF (SELECT count(*) FROM arena_ops.approved_scopes a JOIN pg_temp.eval_1173_windows w USING(scope_sha256)
       WHERE a.enabled AND w.opening)<>5
     OR EXISTS (SELECT FROM arena_ops.approved_scopes a JOIN pg_temp.eval_1173_windows w USING(scope_sha256)
                 WHERE a.enabled AND NOT w.opening)
  THEN RAISE EXCEPTION 'Sales Opus must open exactly five pairs'; END IF;
END $open$;
DROP TABLE pg_temp.eval_1173_windows;
COMMIT;
