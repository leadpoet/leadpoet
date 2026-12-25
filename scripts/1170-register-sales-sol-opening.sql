-- Poet sales-1000-sol-2026-12-25. Register GPT-6.2 Sol (OpenAI, named safety-retention exception) on the corrected Sales 1000 cases.
-- templates 8997edf72319e0ddd97d628c01567c3b2367def40c9b30abb529be186f175dfe
-- design    152e14cf12025e2cfbc155bf9509dee5f66b605e8625f796948e34c45282692a
-- Fifteen batches, 1,000 slots, 71 exact windows. Open only the five wave-1 pairs (10 slots).
-- This neither selects slots nor claims or dispatches jobs. Earlier Sales rows stay untouched.
BEGIN;
SET LOCAL search_path=pg_catalog;
SET LOCAL lock_timeout='5s';
SET LOCAL statement_timeout='60s';
SELECT pg_advisory_xact_lock(hashtextextended('lab-arena-claim-control',0));
SELECT pg_advisory_xact_lock(hashtextextended('collection_refill:finney:71',0));
SELECT pg_advisory_xact_lock(hashtextextended('collection_claim:finney:71',0));

CREATE TEMP TABLE eval_1170_acl ON COMMIT DROP AS
 SELECT nspacl,has_schema_privilege('lab_arena_owner','public','CREATE') AS had_create
 FROM pg_namespace WHERE nspname='public';
GRANT CREATE ON SCHEMA public TO lab_arena_owner;

CREATE TEMP TABLE eval_1170_windows (
  scope_sha256 text PRIMARY KEY CHECK(scope_sha256 ~ '^[0-9a-f]{64}$'),
  batch_id text NOT NULL, purpose text NOT NULL, slot_count integer NOT NULL,
  max_spend_microusd bigint NOT NULL, opening boolean NOT NULL
) ON COMMIT PRESERVE ROWS;

DO $register$
DECLARE
  inventory constant text := $pins${"bid":"pool-11711cebaa3425fa147292cd6b693f750ba552900120ccc19655c8bda864ab32","cap":150406,"depth":1,"model":"openai/gpt-6.2-sol","route":"openai","scopes":["ca4f6ca45b8314ea569a17a72c19cff58fe65ecdbd0afcd7f870d2b40d15c97a","19773212356897e00ddb73aef630a442c53fb92edd875a3dbd1b3d9eb98f6525","1273400992aba61ccad0796283f727bc7a9b299dfbf77872f82b13bf6d11f96e"],"slots":40,"wave":1}
{"bid":"pool-c692744229dac6f161b251086ea216897f738152b59f0c9654f8353a1649a744","cap":334235,"depth":2,"model":"openai/gpt-6.2-sol","route":"openai","scopes":["68c5081a839cbaa762aa744f60ac9142d9e572ed70d418c806412001d566bef5","f07e1122fd1bffc13a0df9330fe668935203acc930d8980f77174b355fb627a6","3835920dd0e9d2b7913e5b15199d3a57753f885c9e4393cb17f758f9e54ca9bc","ea23cc7657082472e8b95742ed227902367cbc300aa17e41d8c410ee2d87b600"],"slots":47,"wave":1}
{"bid":"pool-95d8774407fbcd6e7f2f88645bd40776a64d9014cb7f5444b3a696e7dc5031b3","cap":551487,"depth":3,"model":"openai/gpt-6.2-sol","route":"openai","scopes":["ec4fb993ce8d3feb18dca78ff136a2a0c48ea37df12ac96cabfc8f9bbbf8dba8","6976d5bba581b10d47ff5cb1f02779f8be37bc4542a17131d517c7cc26567559"],"slots":3,"wave":1}
{"bid":"pool-13b2b6f602951b6b238fa09ed7dda65fc5d112eabcef2d28acaa2d045abf821c","cap":802163,"depth":4,"model":"openai/gpt-6.2-sol","route":"openai","scopes":["bd28339bd67b84a1ea41bb7ff819e0e30ef864a4dc076072edb340f8281c7b8d","fd37ace6586a86652d20a3161797570649fbe506275e16015c86debe0d5f4f85"],"slots":8,"wave":1}
{"bid":"pool-79b88daf4e0226bfdc4cfa877aea0a244020b110f72c317aa3dd9a670c68b22e","cap":1086262,"depth":5,"model":"openai/gpt-6.2-sol","route":"openai","scopes":["c7befd3e9a1846f1ea7d322ed97ccb00997e9da49318e3ef78dda48ea787fad7"],"slots":2,"wave":1}
{"bid":"pool-88b6e5332cb658630bbf04952b6f35860c9251e153db911bcecffe726151a3c0","cap":150406,"depth":1,"model":"openai/gpt-6.2-sol","route":"openai","scopes":["d1bb1e36b1c1fc97c97c2d9d99a76943a47b6d321d303073e0b3c71e5f232a14","4f2122297beffe13617dc8d2a2768d86148c9f994991d0a8b7f69d73a970de56","e6825cbb5b7af36989925fbd690574bfb94f2dcc057c914a6a6414fccc7c19f8","39f417756e791dc33a0e2fc4ce5ff56293966f0e9f4cf0b70d28fbf2194dce2a","b1d4b44c31b5e915c77c51ea89fc9d84c812811c7076856ecbd3caa94ee4c45f","ed55cbbe6a2ed73a4ff153172837be90cf8d46e8197a2b5666c40b30da12c94f","31fa7666a34a4dee29486cb24a2cc8d56b9394080ed6444175697ff09f1c14f4","789df7ba0561911aad3e1fef5025f9a0db7a192ede2effc64739ea019f3a6b86","c520802734f60c4b0e16660981875c4c7ccfacc4579c44ca7d0d4fe958943a99"],"slots":157,"wave":2}
{"bid":"pool-fc4320a3037b0fd169e8ec849aa2993159f35470a81b2f39ffa99ec09ee75a9a","cap":334235,"depth":2,"model":"openai/gpt-6.2-sol","route":"openai","scopes":["ec65e8a3b930ed34f55fffeefe4769ee6fb88332ddd35004ff9efb368c7c4599","507b26ea4b096d96f9dc04bf0f3df3ad7de800f7dbde56e59bed9329509cd71e","ce8e468483dc9bf91478902858dc0622daae6f19e719637e22f93d3a4b1babf5","38a96143eb1f7576f4dd7560ad1e000e49cd642db57aaffbc20726e1da47f2bc","f9f6053a777e7742126e54d9fae46996cef7ff8e8f4f70a57b452e697a5c5576","7b7cdc994f8d5cc7c3eefdcce6ad70bad64cd4583d88c47ed89fee6a0d7aa673","47e50a7a5424e6d3d9b15d4a0904f5c88b56ed2ada9d866a2250aa56f278d0ba","4a7f9a0ddf8d8c860e464808b7f15b59a270531374943f2ced53aedc18bcf33e","2374aa420422b58433cf0cc1bf51c1575b82abaec208014dcc81f3e170debc20","ea94534fba5dc6af0ec65829c3f92175b87bd694bf558cfe8a4e409413163a38","35cc9ea86c908615f6f2dcb5773fae26162421c217658494f2633d8ed30a54ba"],"slots":191,"wave":2}
{"bid":"pool-4a058901efd10020c52813db4e6146c88459de9c54985509734049b471260676","cap":551487,"depth":3,"model":"openai/gpt-6.2-sol","route":"openai","scopes":["fe31eeec72617e2480f6ce418834469838ccf90a82c5220cb716d9ebfbbde3fd","51255fe28aa59d9a216e77274d8411ecef946ec7fdf28eeb9a59996e56bad2f1"],"slots":12,"wave":2}
{"bid":"pool-f77574c7a7b2342d229e6b4deafac5500034c5a56a4c104ecf92400a8c1c4c8a","cap":802163,"depth":4,"model":"openai/gpt-6.2-sol","route":"openai","scopes":["f3abdc2b707408908ce8915cf9eaf06a41fb9441f2cb2d2a53cf680b49eb8d65","798a14fbe9169229d9e29011f2ece5299b8491bc34edb3dffbc2cf4ca4d1287b","5ccf931f8dd13ac1c487e74081d67d67e88934929628a34e37a3de9056e6cf6f"],"slots":35,"wave":2}
{"bid":"pool-29eeb43f8c0b3c03075c55b97fe1daa9537dff064b46dd09502438a8ae59d16f","cap":1086262,"depth":5,"model":"openai/gpt-6.2-sol","route":"openai","scopes":["90673adad2ae84f67cf4412881088825fd5cbd5bb538d5fb05bb67efac66ad8d","b5f0b27d53e98f14e5fa1a767cc40c5eb867471d9b07dbc824dd76c85dbdcf39"],"slots":5,"wave":2}
{"bid":"pool-7ecc726d9a7d6b1d447174a67742ba126803760be633f8088eaaa21eeb06e057","cap":150406,"depth":1,"model":"openai/gpt-6.2-sol","route":"openai","scopes":["b2ce36cdb2d0cc7a5154aed787105a4f2ec0597d1a02600ff271846170cc2012","9baa48c600f8e1b9620b62b39ca89970e8b1ce4cc99b9d31755344964b3fa897","341e205ced4af26cf90ca506b374e6a9b5411ca7affd6fdc9e41802cf1bc1031","2179bc26e1f7ccc7baf99d3bf7ace4a46afeda3b20da75d52b8bf1390d39274a","7a1f9e1dcf0388bcec673386b53db9eac1213588b8e3b31d315599ee657a302d","21c4e7d5ab3df95c659bcac81de9ce8a2955f76fa341f9ad486468b93ad116f5","de4b32c9d10169e6d36866acfa02bc234fd6150d29d2dd78a67cb82e65663cdb","6c69a4f3d8bd4cd21501dc1f04f8aa326c1bf296c052b008e5920041d30adec7","a887a089e2c160a37125aa9f84b2ec2a16ef2bf9792191b854d38a1c8b42ea7f","6267b26dec7b53bca3283ef4191e3df013f07036fd2d99b9c7102cb0980c0943","d20243aa154532acd9f1cbcfe58122f132e543603750f3c44d45324e43855eb3"],"slots":197,"wave":3}
{"bid":"pool-cff4a9aff887de98bbfbdc372d07a5f7931caa454f678f392e6c293fe199e44e","cap":334235,"depth":2,"model":"openai/gpt-6.2-sol","route":"openai","scopes":["b849d89e74a19c0508cd1700b77eb8331337b98470b073197b63f2d4f3650316","62474a2d345b1d8a1a911163b3afd139802b735b61c0ae1e3411f526f61bbc3a","7b7c9707bab259c80a6aaff747a627ed69259f4272369c7b900a6d2c853d79f6","9e32bb0b479cce01d54a98ee1f686746ab08df7f72c27be82c016b9ddfd9c3f5","7b5c0807aa8d70afb0180ac99796b77c85359579d7c3e1cbff97180068804332","92eac25f163a074ba92eff4b224fbe9a66784fd9750d842b1a24570b1533c6c2","f8ef07735798fe41e557bec1b295c28483fe6ab74ce12ad919bd3fef928c8f2f","47f0c5ac9ae5aeaac76254c6114204dfbfce42dc0bbbbb1b533a5ae42af3b2d2","e302e72e8ff7ed6c7f375da7033f3ceaa1b959d6d9faab5897b08f1756589154","d18d0ff5b150b59363b34cb8cb666f9fefaa9a27779a4def24e8fd11e8816fee","218bbcacbdbe2d51293746353656340801f3343026ac0e921da7c1662bb0ea10","a1b733b3280bb13a25cdf3e1e59f9868e7f4f6b471fbcacd22c8a7542a1c89d4","2e71fceedce628929e895b81fb46d94e6b3490f22bd90e2e536715bd610ad3e4"],"slots":238,"wave":3}
{"bid":"pool-09304f24a90af99370c400a88ab12d75b65d9d798681a9e9fc34a143a119c730","cap":551487,"depth":3,"model":"openai/gpt-6.2-sol","route":"openai","scopes":["dbf8716a9be4f0ab0dfc79b29d0a04b44ca5b35bf01577eedbcc95c3a79e3d00","570045867a98bbd5ef9a790aeb491ed75d8953c21858eb89c41001adfe5511c8"],"slots":15,"wave":3}
{"bid":"pool-36357b1d7c8edd82b4c4e76cc42d96bc69d37118c33cafaf8ac3fef9b25e9343","cap":802163,"depth":4,"model":"openai/gpt-6.2-sol","route":"openai","scopes":["bf29f658cabdbe03eb4642fa3450cdea8cd54279c5a2c72aa39e50b15f6a8faf","b07c08eb7f88e7d596e93119ad86747a1c4e02d8ecf8f0a635c69c2f149daa6e","b6824afd5378389227336f0b48b4298a6f97d0f9ce92a04b5342163445f4ca90","19be652ce2397fe6d0d4c8ee3f0ad8a93d6671f309c38ed13e431374fb871860"],"slots":47,"wave":3}
{"bid":"pool-f7b96bd0ad1b8a06e60b847241a996b3ccff6a294b7ce027e8281c1745cf6add","cap":1086262,"depth":5,"model":"openai/gpt-6.2-sol","route":"openai","scopes":["71cb09b93682e8b3fb5fd1f36867cdbba619c6c7478a65f1251483b9d3c0148c","1e9ff81adee03a75e01255d5cbdba796e9843ecc09f1b63f77d84da8058e6638"],"slots":3,"wave":3}$pins$;
  model_id constant text := 'openai/gpt-6.2-sol';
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
  IF encode(sha256(convert_to(inventory,'UTF8')),'hex')<>'299e7a1ba00bed70e61518028140d2a6537300176bb8b20f90849a37b6e7c7d2'
  THEN RAISE EXCEPTION 'Sales Sol registration digest differs'; END IF;
  IF NOT EXISTS (SELECT FROM public.collection_selected_slots)
  THEN RAISE EXCEPTION 'Sales Sol requires existing selections'; END IF;

  FOR r IN SELECT v.* FROM regexp_split_to_table(inventory,E'\n') line
    CROSS JOIN LATERAL jsonb_to_record(line::jsonb) v(
      bid text,wave integer,depth integer,model text,route text,cap bigint,slots integer,scopes text[])
  LOOP
    IF r.bid IS NULL OR r.bid !~ '^pool-[0-9a-f]{64}$' OR (r.model,r.route) IS DISTINCT FROM (model_id,route_id)
       OR r.wave NOT BETWEEN 1 AND 3 OR r.depth NOT BETWEEN 1 AND 5 OR r.slots<2 OR r.cap<1
       OR cardinality(r.scopes)<>1+(r.slots-2+19)/20
    THEN RAISE EXCEPTION 'Sales Sol invalid batch'; END IF;
    names:=array_append(names,r.bid);
    slots_total:=slots_total+r.slots; calls_total:=calls_total+r.slots*r.depth; budget:=budget+r.slots*r.cap;
    prefix:=format('Sales1000w%sd%s-s',r.wave,r.depth);
    caps:=jsonb_build_object(model_id,r.cap);
    SELECT jsonb_agg(prefix||i::text ORDER BY i),jsonb_agg(model_id ORDER BY i)
      INTO scenarios,models_list FROM generate_series(1,r.slots) slots(i);
    INSERT INTO pg_temp.eval_1170_windows
      SELECT id,r.bid,format('Sales 1000 Sol (sales-1000-sol-2026-12-25) wave %s depth %s part %s',r.wave,r.depth,i),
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
    THEN RAISE EXCEPTION 'Sales Sol batch differs'; END IF;
    sizes:=sizes||format(' WHEN b.batch_id=%L THEN total<>%s',r.bid,r.slots);
    depths:=depths||format(' WHEN b.batch_id=%L THEN %s',r.bid,r.depth);
    predicates:=predicates||format($check$
      OR (batch_id=%L AND slot BETWEEN 0 AND %s AND model=%L AND mode='live' AND attempt=1
          AND scenario_id=%L||(slot+1)::text AND budget_microusd=%s
          AND deepline_key_id IS NULL AND reward_rate_bps IS NOT DISTINCT FROM 13000)$check$,
          r.bid,r.slots-1,model_id,prefix,r.cap);
  END LOOP;
  IF (SELECT count(DISTINCT v) FROM unnest(names) v)<>15 OR slots_total<>1000
     OR calls_total<>1846 OR budget<>317957724
     OR (SELECT (count(*),sum(slot_count),sum(max_spend_microusd)) FROM pg_temp.eval_1170_windows)
        IS DISTINCT FROM (71::bigint,1000::bigint,317957724::numeric)
     OR (SELECT (count(*),sum(slot_count)) FROM pg_temp.eval_1170_windows WHERE opening)
        IS DISTINCT FROM (5::bigint,10::bigint)
     OR EXISTS (SELECT FROM public.collection_selected_slots WHERE batch_id=ANY(names))
     OR EXISTS (SELECT FROM public.collection_jobs WHERE batch_id=ANY(names))
     OR EXISTS (SELECT FROM public.collection_standing_route_slots
                 WHERE source_batch=ANY(names) OR successor_batch=ANY(names))
     OR EXISTS (SELECT FROM arena_ops.priority_audit JOIN pg_temp.eval_1170_windows USING(scope_sha256))
  THEN RAISE EXCEPTION 'Sales Sol totals differ or prior activity exists'; END IF;

  INSERT INTO arena_ops.approved_scopes(scope_sha256,purpose,slot_count,max_spend_microusd,enabled)
    SELECT scope_sha256,purpose,slot_count,max_spend_microusd,false FROM pg_temp.eval_1170_windows
    ON CONFLICT (scope_sha256) DO NOTHING;
  IF EXISTS (SELECT FROM pg_temp.eval_1170_windows w LEFT JOIN arena_ops.approved_scopes a USING(scope_sha256)
              WHERE (a.purpose,a.slot_count,a.max_spend_microusd)
                    IS DISTINCT FROM (w.purpose,w.slot_count,w.max_spend_microusd)
                 OR (a.enabled AND NOT w.opening))
  THEN RAISE EXCEPTION 'Sales Sol scope differs'; END IF;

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
      THEN RAISE EXCEPTION 'Sales Sol unexpected size guard'; END IF;
      IF expected=2 THEN
        revised:=depths||before_depth;
        IF strpos(patched,revised)=0 THEN patched:=replace(patched,before_depth,revised); END IF;
        IF cardinality(string_to_array(patched,revised))<>2
        THEN RAISE EXCEPTION 'Sales Sol unexpected turn guard'; END IF;
      END IF;
    ELSE
      anchor:=last_pin; revised:=suffix||','||last_pin;
      IF cardinality(string_to_array(body,anchor))<>expected+1
      THEN RAISE EXCEPTION 'Sales Sol admission predecessor differs in %',fn; END IF;
      patched:=CASE WHEN strpos(body,revised)>0 THEN body ELSE replace(body,anchor,revised) END;
    END IF;
    IF EXISTS (SELECT FROM unnest(names) v WHERE cardinality(string_to_array(patched,v))<>expected+1
               OR (patched<>body AND strpos(body,v)>0))
    THEN RAISE EXCEPTION 'Sales Sol partial or duplicate roster in %',fn; END IF;
    IF patched<>body THEN EXECUTE patched; END IF;
    IF (SELECT to_jsonb(p)-'prosrc' FROM pg_proc p WHERE p.oid=fn) IS DISTINCT FROM attrs
       OR pg_get_functiondef(fn) IS DISTINCT FROM patched
    THEN RAISE EXCEPTION 'Sales Sol function attributes changed in %',fn; END IF;
  END LOOP;

  SELECT pg_get_expr(conbin,conrelid) INTO STRICT body FROM pg_constraint
   WHERE conrelid='public.collection_jobs'::regclass AND conname='collection_synthetic_key_scope' AND contype='c';
  SELECT count(*) INTO registered FROM unnest(names) v WHERE strpos(body,v)>0;
  IF registered NOT IN (0,cardinality(names)) THEN RAISE EXCEPTION 'Sales Sol partial job constraint'; END IF;
  IF registered=0 THEN
    ALTER TABLE public.collection_jobs DROP CONSTRAINT collection_synthetic_key_scope;
    EXECUTE format('ALTER TABLE public.collection_jobs ADD CONSTRAINT collection_synthetic_key_scope CHECK ((%s)%s) NOT VALID',
                   body,predicates);
  END IF;
END $register$;

DO $restore_acl$
DECLARE state record;
BEGIN
 SELECT * INTO STRICT state FROM eval_1170_acl;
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
     OR EXISTS (SELECT FROM public.collection_selected_slots JOIN pg_temp.eval_1170_windows USING(batch_id))
     OR EXISTS (SELECT FROM public.collection_jobs JOIN pg_temp.eval_1170_windows USING(batch_id))
     OR EXISTS (SELECT FROM arena_ops.priority_audit JOIN pg_temp.eval_1170_windows USING(scope_sha256))
  THEN RAISE EXCEPTION 'Sales Sol opening drift or prior activity'; END IF;
  UPDATE arena_ops.approved_scopes a SET enabled=true FROM pg_temp.eval_1170_windows w
   WHERE a.scope_sha256=w.scope_sha256 AND w.opening AND NOT a.enabled;
  IF (SELECT count(*) FROM arena_ops.approved_scopes a JOIN pg_temp.eval_1170_windows w USING(scope_sha256)
       WHERE a.enabled AND w.opening)<>5
     OR EXISTS (SELECT FROM arena_ops.approved_scopes a JOIN pg_temp.eval_1170_windows w USING(scope_sha256)
                 WHERE a.enabled AND NOT w.opening)
  THEN RAISE EXCEPTION 'Sales Sol must open exactly five pairs'; END IF;
END $open$;
DROP TABLE pg_temp.eval_1170_windows;
COMMIT;
