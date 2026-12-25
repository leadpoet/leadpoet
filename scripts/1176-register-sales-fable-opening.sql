-- Poet sales-1000-fable-2026-12-25. Register Claude Fable 5.2 (low reasoning, Google, named retention exception) on the corrected Sales 1000 cases.
-- templates d5907caa5964495bb5ecc4d84db7e157be662f5f43fc614b291bc6e127b079c3
-- design    c9e517345a14022fe609bbf9d5563e21ff44d62bfa0f1ef111b492721c356643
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

CREATE TEMP TABLE eval_1176_acl ON COMMIT DROP AS
 SELECT nspacl,has_schema_privilege('lab_arena_owner','public','CREATE') AS had_create
 FROM pg_namespace WHERE nspname='public';
GRANT CREATE ON SCHEMA public TO lab_arena_owner;

CREATE TEMP TABLE eval_1176_windows (
  scope_sha256 text PRIMARY KEY CHECK(scope_sha256 ~ '^[0-9a-f]{64}$'),
  batch_id text NOT NULL, purpose text NOT NULL, slot_count integer NOT NULL,
  max_spend_microusd bigint NOT NULL, opening boolean NOT NULL
) ON COMMIT PRESERVE ROWS;

DO $register$
DECLARE
  inventory constant text := $pins${"bid":"pool-2f10b9fcd084c2a7b3badfe1961f5043155b36958ce8ae78f7bd63f9b318e9fc","cap":384369,"depth":1,"model":"anthropic/claude-fable-5.2","route":"google-vertex/global","scopes":["16f5e7fe71638f9cfa0207864fb661ccafc72cb457f287e62f672cd777bf25a1","18e0323c1ea5d88ac782503316b3bcd4d7bd720b0d2f251ea91960287519ddb1","4678a1ce36214b0659c46eed0c97ea6a578a5204e434f1b4dd349c11018591f1"],"slots":40,"wave":1}
{"bid":"pool-d2c332ae66c37f6725f3eb86d28e23efb403b91b3261f98d74415decf0a9ff17","cap":835585,"depth":2,"model":"anthropic/claude-fable-5.2","route":"google-vertex/global","scopes":["1fe3053a81cfe9e2278247a5e7b8fbb6e8997aaa42b196784ee1d770812a05a0","280d8fc613c5a5a613b1cbbe50824bf9963fb98ea62aaa73c95f33bf844d7e5f","81f66e29dcc9e4a5cc492f5542c0342d9b924e99f1c815bbc8964f4e5785c0f3","90feb9414e58050b4b45e11df93df95cf8ec3e7bacc0c942b2c3ebe635264a82"],"slots":47,"wave":1}
{"bid":"pool-2548de8331d16a654797ae89d35295e9ab62546df76499e0335e150f643fe39e","cap":1353648,"depth":3,"model":"anthropic/claude-fable-5.2","route":"google-vertex/global","scopes":["e689af1cfa50aa2c234261707726559445e581111a1193fd7da5ca63cdf8c0a4","c42cd64d295e9d5bcb40c77aee977c31ea993c4926f88f47e9d967e8ae2c40bc"],"slots":3,"wave":1}
{"bid":"pool-311633f7c0558729bd04daad58dc2e66e8a2ebfbbc1277935b59067f9706f8af","cap":1938557,"depth":4,"model":"anthropic/claude-fable-5.2","route":"google-vertex/global","scopes":["06787395439786e0fcc4990c823ea6a90124c3023db2a0c3c51148ebcfa357b0","d7a1119d3f995f63b9ab31bb328ddebda2d922d50920d1b0e7abdd70606eacfd"],"slots":8,"wave":1}
{"bid":"pool-07735e14c303249efdd4530e636a4d64a1be75ea7fed20f99a79addb5a8e2ad5","cap":2590313,"depth":5,"model":"anthropic/claude-fable-5.2","route":"google-vertex/global","scopes":["3002211e6a616f97532657df69d54fe77a74f7b5083a3c5f9cad50fc25ffea71"],"slots":2,"wave":1}
{"bid":"pool-550b4ac46772e6b1e772c7006e087e96713d98827695e73934ad8d7d9f94f483","cap":384369,"depth":1,"model":"anthropic/claude-fable-5.2","route":"google-vertex/global","scopes":["db8409ab227d2432b148df92e329b00be13f01a0cedddcd21e3ea09ae918699b","a7f55fe712f4dbbd320b18c6d98a7e202204278f9d22af1a5842dca7d7378e4b","bbc6bcf4075c94de86b0c298e338d41ca380fdcb596e2b7cfcd8576a1741b9be","2dd718be4d17748c0b7a95ca19fbd15e3342bdc99d442cfd351f6a34809cfe78","e3de30419f8027815d34fa6ed97ed7f4647c3695f1fd29fb47df5dff55abe661","128aaf65753a26b85a6aadb2a0443e827a91108e19e4a970d49ea0fbf1362bcc","a7366cfa8b40f3535ac49a0cea8fc759edfafa9b3ec913e9bcd6635ae2bf5915","d77de6d2122157fb7f6370567d20ad91957552c2c7eb39f451b233ec25b6791a","f8be5a9cdcee10661df5b06b359e08a8760e4451a3e8f712fcd969a97beffad4"],"slots":157,"wave":2}
{"bid":"pool-f4a5f1a3d0c7ed16bdf1d196aaeb4fa12ce458c55c865f688f24321dc67ac814","cap":835585,"depth":2,"model":"anthropic/claude-fable-5.2","route":"google-vertex/global","scopes":["b4deb55df1c13d730a00230413c89d0d282e024fcd47340360bd3355ac89cf06","b3c02a4990f3968311154702b3593f5766b6b6fb63f475db29b8aa60266a16c9","61fc8275bfd87fd7200fb947e1bf1ca5978d251d5e6e35437c80d8e04a006206","ae8549eea9d9121f5a68f84be81bdad62ea011f42b6668c7fe829b8e58f8f457","0bcf1cf741950d09cc6e5c220321558bd76e752fa7fb3793637c1ddd13018055","11f7269bb460cd10fcc8e8c3211f838a8e7a71bd87ebbd2162dbc0b5d4891d8d","ee57dde7ade5b0c41a38a404a25b63be9e14bd031855d9fcd7f5814db603fa83","6d1a2d161017275d389e0d4978fe4de2c1afbb52cc0353b9f3835b447d3b1718","cff3fdb76212befb89523b5c700ffe519c1b8ae1444143d1de68137c0e7b98ca","5083612c4ee39358410077491b20603c1ba0a4ad583d1e0d1eb9929f8036fcd0","f9b8b8e7f072186da6be785c2da760872ccce6a736649289249d7dffdc9c75c2"],"slots":191,"wave":2}
{"bid":"pool-f103fd6f1dda0958ada5f75390a57c24f0e269649c7f63813b6a6a6140640eb3","cap":1353648,"depth":3,"model":"anthropic/claude-fable-5.2","route":"google-vertex/global","scopes":["12ae137c9ffa6d6fafdf32f96be7dac3ca086ed7e039e6ac155448e16e4c34f8","3890ed0ef2b75315ea1e24f71b59dd725b30b6a1654d21f72fbf3f7c82794903"],"slots":12,"wave":2}
{"bid":"pool-a01df9d4b981246d447bdc2335e5af72d96e82733f4e043bfcf96c0ab1098dfb","cap":1938557,"depth":4,"model":"anthropic/claude-fable-5.2","route":"google-vertex/global","scopes":["bbf33e782e65cca43c4a6d4dca1951ddbe81293c903e693a4080ca5c32bf384e","2ea9e071e5060c1b1cc67552c1379c3913c1ab37041f15d368415b51f82a3010","0fcdb7ea7440c3a3145e2740199d50ded7a57cb8adb8f9eaf60d8b3ed59afc51"],"slots":35,"wave":2}
{"bid":"pool-c927c455a36fae614c14281d21615500fd0f4b320b03e9d63946287503ac01a3","cap":2590313,"depth":5,"model":"anthropic/claude-fable-5.2","route":"google-vertex/global","scopes":["608838c5467430ed24fa53b58d5bd1c962b5f5fba0a231fd93a42a5ef5faaafc","b7d947553f7fd6e1e625259bb74cdbf324a76a100686f6c2994dbc60d47cc1d0"],"slots":5,"wave":2}
{"bid":"pool-f35ba4408f397c852b6679cf167e37d09f787b1610a257ff0078d473cc15dce9","cap":384369,"depth":1,"model":"anthropic/claude-fable-5.2","route":"google-vertex/global","scopes":["87fb387738f585bf5495f60725d5a48f637946c87b1f8b3564da86a8b7b6da5f","2cab556b8da539396fee75baf3952cc2eaa59a6176b76643fffa557f0e28db0d","535c1dff3751ee12835dae4e9a9da99991566cfd3d7d1d34c2c0d53baf8e1ebd","3b1a4c05e05e208610e9fb3a9044ce4932fd560a380036a9b709551965931053","2af11c454a4e32e7ea1347b8f3d5bb16af03e5eb402913dc0d5ef30d0bab9b2b","09ee3389d5c5acce0b86ee9e65d7c60b7261d130f68bd29d3bb99f18160698e1","5997167d170d049a605d918d6938d37f6ba433fc0315ae089b6ece3acb5c1b5f","4ea6a7939c9b3c22a5b6d2e01e505fe739aecb9934ff1200449e74c4190a148a","f7ef7a8138c67ed25836fd60703fddd390645ea3925be5592a42a3c943d627a7","b7773e64eecd99d447c38dd68b2bafc9142d45ed248ac864a6a557bd2892001a","7ba8f5aafd602cee91efe6d157e785315e1fd3d86976f115a55dc945fd46f046"],"slots":197,"wave":3}
{"bid":"pool-2f1a3c22619d9d716dc4a51a03a4d8440e37a4ea9e0a0b9f0102e8cfa8ae6879","cap":835585,"depth":2,"model":"anthropic/claude-fable-5.2","route":"google-vertex/global","scopes":["0ab43e48aea33912459d43a44d68155b68287134d836c49b09da2da8a3bb992e","f6d9d840a2f86e1ff10d88f90f0e2d7e71545bb804d12f79fbf4f8df3e93cea3","8bd298bb629e57a71a7a3abada5e51ea03b4e86d306a0916541b8ef57622e4bc","2d628434b6ff679cfb871ea04a6809184ccb35681b6fef138b74aa0000c4508e","fe992928e484bb5c2cd2734b7b75e419605cbfc73c188ce15338c0f3f4467e2a","614d50465aebff3d02e04bb2784c3f560f0eef9d982dd4821274ee03e5685d2e","80e25c91ff500fe00380f7c76d0dc4eefc1291460e2735027c41b2505d2408fe","61bb3e0f6c9e8ca171967a492e5de1e78b995a25b93eaaac20630b19a70e8681","2385a7f90608f4a43e2b3ac96aba5175fec7bb07b4af7ee25060c51bbe99aec8","672373f7fd6b082c7ebf5fba92869d91de234492b694a2506e75b59381ec2d92","bcc4b385b709cea93c42835de63dc7875b32425f53b61dcf678f7a03f9287688","787033b81b191c343083d3a03064843d767a0e5967839c893f8824259638d1da","2c25150ad0dd82b167d5b8a05f4cdb3db7ef0eeeac8bc541edb0e2cb8680757f"],"slots":238,"wave":3}
{"bid":"pool-29830f278ce4fd33a6061513cffce1c6f4b034d81d0ebda340d20d2c326deaad","cap":1353648,"depth":3,"model":"anthropic/claude-fable-5.2","route":"google-vertex/global","scopes":["00df448746427b2c612d091168e28e1cb48b69b4adba6b956beee8b5550c8959","3623d6efe3d10d6084fef1a26b4decc2523e407355fdef3f8a04cf99ed519e11"],"slots":15,"wave":3}
{"bid":"pool-14d588b5af7257b78cb5bd89525a300019dcc458478ac8d766b3beadf0d10045","cap":1938557,"depth":4,"model":"anthropic/claude-fable-5.2","route":"google-vertex/global","scopes":["d317b41c9283a40e7e303c3ff29ab4e68c77eac9b1ba350fe2868dc57bc49d84","18ba90fc70587926f985bd35cb45ae6e2bf23dcd2eeac14eda1a335fa7189a21","9d54b71b3e3f4a56c2706e664418dd3ae4a55d956fc156c5d5c056d5545ccbcd","4178c3a8c4a5ad74033ff861f87d35fcfe31a984d7398415a49c920e0373175d"],"slots":47,"wave":3}
{"bid":"pool-ac663382df6adf3cd82cf4c79dcca3cbe79b2a770a55aa7ae0222985ba23a7a8","cap":2590313,"depth":5,"model":"anthropic/claude-fable-5.2","route":"google-vertex/global","scopes":["11e06778cedb9e9a79ba3c13da33cc8b97adf42241ff44d6e6c4f9e344653d49","eb1a5f5616cd9336f10ea46501918240d18eb854992b82bc9087433bf4e8150e"],"slots":3,"wave":3}$pins$;
  model_id constant text := 'anthropic/claude-fable-5.2';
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
  IF encode(sha256(convert_to(inventory,'UTF8')),'hex')<>'8df01f249bf09bd9f3268a77f604f3b8c9d0807576790ae8bda6cdae82d5d8d1'
  THEN RAISE EXCEPTION 'Sales Fable registration digest differs'; END IF;
  IF NOT EXISTS (SELECT FROM public.collection_selected_slots)
  THEN RAISE EXCEPTION 'Sales Fable requires existing selections'; END IF;

  FOR r IN SELECT v.* FROM regexp_split_to_table(inventory,E'\n') line
    CROSS JOIN LATERAL jsonb_to_record(line::jsonb) v(
      bid text,wave integer,depth integer,model text,route text,cap bigint,slots integer,scopes text[])
  LOOP
    IF r.bid IS NULL OR r.bid !~ '^pool-[0-9a-f]{64}$' OR (r.model,r.route) IS DISTINCT FROM (model_id,route_id)
       OR r.wave NOT BETWEEN 1 AND 3 OR r.depth NOT BETWEEN 1 AND 5 OR r.slots<2 OR r.cap<1
       OR cardinality(r.scopes)<>1+(r.slots-2+19)/20
    THEN RAISE EXCEPTION 'Sales Fable invalid batch'; END IF;
    names:=array_append(names,r.bid);
    slots_total:=slots_total+r.slots; calls_total:=calls_total+r.slots*r.depth; budget:=budget+r.slots*r.cap;
    prefix:=format('Sales1000w%sd%s-s',r.wave,r.depth);
    caps:=jsonb_build_object(model_id,r.cap);
    SELECT jsonb_agg(prefix||i::text ORDER BY i),jsonb_agg(model_id ORDER BY i)
      INTO scenarios,models_list FROM generate_series(1,r.slots) slots(i);
    INSERT INTO pg_temp.eval_1176_windows
      SELECT id,r.bid,format('Sales 1000 Fable (sales-1000-fable-2026-12-25) wave %s depth %s part %s',r.wave,r.depth,i),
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
    THEN RAISE EXCEPTION 'Sales Fable batch differs'; END IF;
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
     OR (SELECT (count(*),sum(slot_count),sum(max_spend_microusd)) FROM pg_temp.eval_1176_windows)
        IS DISTINCT FROM (71::bigint,1000::bigint,790162546::numeric)
     OR (SELECT (count(*),sum(slot_count)) FROM pg_temp.eval_1176_windows WHERE opening)
        IS DISTINCT FROM (5::bigint,10::bigint)
     OR EXISTS (SELECT FROM public.collection_selected_slots WHERE batch_id=ANY(names))
     OR EXISTS (SELECT FROM public.collection_jobs WHERE batch_id=ANY(names))
     OR EXISTS (SELECT FROM public.collection_standing_route_slots
                 WHERE source_batch=ANY(names) OR successor_batch=ANY(names))
     OR EXISTS (SELECT FROM arena_ops.priority_audit JOIN pg_temp.eval_1176_windows USING(scope_sha256))
  THEN RAISE EXCEPTION 'Sales Fable totals differ or prior activity exists'; END IF;

  INSERT INTO arena_ops.approved_scopes(scope_sha256,purpose,slot_count,max_spend_microusd,enabled)
    SELECT scope_sha256,purpose,slot_count,max_spend_microusd,false FROM pg_temp.eval_1176_windows
    ON CONFLICT (scope_sha256) DO NOTHING;
  IF EXISTS (SELECT FROM pg_temp.eval_1176_windows w LEFT JOIN arena_ops.approved_scopes a USING(scope_sha256)
              WHERE (a.purpose,a.slot_count,a.max_spend_microusd)
                    IS DISTINCT FROM (w.purpose,w.slot_count,w.max_spend_microusd)
                 OR (a.enabled AND NOT w.opening))
  THEN RAISE EXCEPTION 'Sales Fable scope differs'; END IF;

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
      THEN RAISE EXCEPTION 'Sales Fable unexpected size guard'; END IF;
      IF expected=2 THEN
        revised:=depths||before_depth;
        IF strpos(patched,revised)=0 THEN patched:=replace(patched,before_depth,revised); END IF;
        IF cardinality(string_to_array(patched,revised))<>2
        THEN RAISE EXCEPTION 'Sales Fable unexpected turn guard'; END IF;
      END IF;
    ELSE
      anchor:=last_pin; revised:=suffix||','||last_pin;
      IF cardinality(string_to_array(body,anchor))<>expected+1
      THEN RAISE EXCEPTION 'Sales Fable admission predecessor differs in %',fn; END IF;
      patched:=CASE WHEN strpos(body,revised)>0 THEN body ELSE replace(body,anchor,revised) END;
    END IF;
    IF EXISTS (SELECT FROM unnest(names) v WHERE cardinality(string_to_array(patched,v))<>expected+1
               OR (patched<>body AND strpos(body,v)>0))
    THEN RAISE EXCEPTION 'Sales Fable partial or duplicate roster in %',fn; END IF;
    IF patched<>body THEN EXECUTE patched; END IF;
    IF (SELECT to_jsonb(p)-'prosrc' FROM pg_proc p WHERE p.oid=fn) IS DISTINCT FROM attrs
       OR pg_get_functiondef(fn) IS DISTINCT FROM patched
    THEN RAISE EXCEPTION 'Sales Fable function attributes changed in %',fn; END IF;
  END LOOP;

  SELECT pg_get_expr(conbin,conrelid) INTO STRICT body FROM pg_constraint
   WHERE conrelid='public.collection_jobs'::regclass AND conname='collection_synthetic_key_scope' AND contype='c';
  SELECT count(*) INTO registered FROM unnest(names) v WHERE strpos(body,v)>0;
  IF registered NOT IN (0,cardinality(names)) THEN RAISE EXCEPTION 'Sales Fable partial job constraint'; END IF;
  IF registered=0 THEN
    ALTER TABLE public.collection_jobs DROP CONSTRAINT collection_synthetic_key_scope;
    EXECUTE format('ALTER TABLE public.collection_jobs ADD CONSTRAINT collection_synthetic_key_scope CHECK ((%s)%s) NOT VALID',
                   body,predicates);
  END IF;
END $register$;

DO $restore_acl$
DECLARE state record;
BEGIN
 SELECT * INTO STRICT state FROM eval_1176_acl;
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
     OR EXISTS (SELECT FROM public.collection_selected_slots JOIN pg_temp.eval_1176_windows USING(batch_id))
     OR EXISTS (SELECT FROM public.collection_jobs JOIN pg_temp.eval_1176_windows USING(batch_id))
     OR EXISTS (SELECT FROM arena_ops.priority_audit JOIN pg_temp.eval_1176_windows USING(scope_sha256))
  THEN RAISE EXCEPTION 'Sales Fable opening drift or prior activity'; END IF;
  UPDATE arena_ops.approved_scopes a SET enabled=true FROM pg_temp.eval_1176_windows w
   WHERE a.scope_sha256=w.scope_sha256 AND w.opening AND NOT a.enabled;
  IF (SELECT count(*) FROM arena_ops.approved_scopes a JOIN pg_temp.eval_1176_windows w USING(scope_sha256)
       WHERE a.enabled AND w.opening)<>5
     OR EXISTS (SELECT FROM arena_ops.approved_scopes a JOIN pg_temp.eval_1176_windows w USING(scope_sha256)
                 WHERE a.enabled AND NOT w.opening)
  THEN RAISE EXCEPTION 'Sales Fable must open exactly five pairs'; END IF;
END $open$;
DROP TABLE pg_temp.eval_1176_windows;
COMMIT;
