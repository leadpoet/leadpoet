-- Poet sales-1000-glm-flash-2026-12-25. Register GLM 5.3 Flash (Hyperbolic, zero retention) on the corrected Sales 1000 cases.
-- templates 0e2edba1dc3a950a2c5a144c64408ee21b4797e760678cdad169aa63d17189f3
-- design    28fdafad22e707b1ba41848ebac28f3c3397476d51d5837f1041c8ae12f5f371
-- Fifteen batches, 1,000 slots, 71 exact windows. Open only the five wave-1 pairs (10 slots).
-- This neither selects slots nor claims or dispatches jobs. Earlier Sales rows stay untouched.
BEGIN;
SET LOCAL search_path=pg_catalog;
SET LOCAL lock_timeout='5s';
SET LOCAL statement_timeout='60s';
SELECT pg_advisory_xact_lock(hashtextextended('lab-arena-claim-control',0));
SELECT pg_advisory_xact_lock(hashtextextended('collection_refill:finney:71',0));
SELECT pg_advisory_xact_lock(hashtextextended('collection_claim:finney:71',0));

CREATE TEMP TABLE eval_1185_acl ON COMMIT DROP AS
 SELECT nspacl,has_schema_privilege('lab_arena_owner','public','CREATE') AS had_create
 FROM pg_namespace WHERE nspname='public';
GRANT CREATE ON SCHEMA public TO lab_arena_owner;

CREATE TEMP TABLE eval_1185_windows (
  scope_sha256 text PRIMARY KEY CHECK(scope_sha256 ~ '^[0-9a-f]{64}$'),
  batch_id text NOT NULL, purpose text NOT NULL, slot_count integer NOT NULL,
  max_spend_microusd bigint NOT NULL, opening boolean NOT NULL
) ON COMMIT PRESERVE ROWS;

DO $register$
DECLARE
  inventory constant text := $pins${"bid":"pool-57b28025e69c474e975470b5458d659fcd9c6221810fceb4f5704676bcfe81c5","cap":4095,"depth":1,"model":"z-ai/glm-5.3-flash","route":"hyperbolic/zdr/bf16","scopes":["6d2f55577379ca5ab8c54016259d4f60210788e1453f8a5df29316f75b77db7f","5e86d17ad7797a240cdc2ffd22a54df8821f5650242d2d9cce1aff6b02593ca9","5c32d7638b2a461ccc4a80e04c139a473662cefedc717f918d2b73d67871172c"],"slots":40,"wave":1}
{"bid":"pool-bdc157821f736a1692f03d41d668a4fa6424a641d3d6f0696e18407b173616f8","cap":9193,"depth":2,"model":"z-ai/glm-5.3-flash","route":"hyperbolic/zdr/bf16","scopes":["34d6feede44b538cfd84c4a8b99d2d340b72cfa581fc21f5f3c2b3837e12a915","4febf57d05ad76fe5115be0d5e7abb13154271e2ae0fb8065319a1d37e5b0ea7","daf168a6baa822869dc95259cab4fb86bcd1f8afe662c556ed16229d1ec0b24e","174f8bdf66c4eee9b306265fef396530390dd384b9743a6f3d382ea25c40aa5e"],"slots":47,"wave":1}
{"bid":"pool-b0596f340f79b38585f112e3d69ea23eab8f66365fdf9e60cc674ea2d7a2c8b7","cap":15293,"depth":3,"model":"z-ai/glm-5.3-flash","route":"hyperbolic/zdr/bf16","scopes":["a6c95521e470a647cfe6d9d41a3fb7e1b1a07c7dec716175642d6abe22282cf0","7707413f44bdd45d72fad6840b4ad2cdc015fa355c5aec4e7997eb3ef9f7e4c5"],"slots":3,"wave":1}
{"bid":"pool-1896958899b9fc363a0c13666673d709c13622afc182f9242d5a98c0aa5329d2","cap":22396,"depth":4,"model":"z-ai/glm-5.3-flash","route":"hyperbolic/zdr/bf16","scopes":["ffd2d96019deb949af6d682e76a673cb78e2005072cd5eced60d2e3283fa00ac","19dbf1b7c2a274df2373566ee353ed96917ee973103ad643226778b995f5e076"],"slots":8,"wave":1}
{"bid":"pool-c5f3cb0d880aecea9160ad14fb30aa413d2fbb954bf50883e4021d0ae6a106f1","cap":30502,"depth":5,"model":"z-ai/glm-5.3-flash","route":"hyperbolic/zdr/bf16","scopes":["9073ab8cc5fdc8dac75a81d54f579232dd8dbac2e885d84b18379ca2dfbec84e"],"slots":2,"wave":1}
{"bid":"pool-91807d8f090e65f3b934e90f7abc77f9b7076213003a78b6c024e0d0e9e04c33","cap":4095,"depth":1,"model":"z-ai/glm-5.3-flash","route":"hyperbolic/zdr/bf16","scopes":["64a71ce91ed5768bc8ed9f6b9eee15ca0e8aad0c10adc7c4978f8fb882fc707a","5d6335c5bf557bb1c23cd1506c9ae56476cb0ea20fbd50eb7e2581705f5f5bf9","7d6d9c27b90bfef0012f2265995efaf6d35991ae33cc4712b560b6f615d56057","dd8d5774bfe46ccc6d24a16d6f6f4f0b67a6973bec41c36abb4e210db514ba17","e716c752ecbe8f0493974e181c670ed85c757ee65043616c1247f0a645c6ef41","85c801c1469bb14ef39929ca0ebf3886d2a0456f455cd3a5603bb807a65d88dd","9e43a87573b095f81a06a4e46020be3c5cf47eaef6a7b3279790a751d0340471","5b779037084babc34fb5bd0b83a8be6a2740e4af7ec460451088fd03c2173ea0","97ca0d781ba96a321ef9ba11a4019a5e6e8a7fc44156b341f159b1f72b74268f"],"slots":157,"wave":2}
{"bid":"pool-1c3e35fc460f9d8da88c9cca1ee93352494b6e409198c90254fd408d352c3e57","cap":9193,"depth":2,"model":"z-ai/glm-5.3-flash","route":"hyperbolic/zdr/bf16","scopes":["21111c7523cb51ae5ed186c247bb1c4ba772f605faca67b3f55befa70bea01e2","292ebf5561c34caef01cd5553a0ebe70275014bdcf97b3129de097f47fa064db","7931b8d4ff9bda67a485dbdde2609ecf40ea17640aa0911d385679be7c7c3d6f","15de7a44aba6c8b0c890432ab28329d32956239d28bb301937eea53152e251b5","a3e11b0ac54eff9873d511a5de045eb988adc45c313418724d61d7bbe73d9cac","34f2af61fa56196bd79236781bc7e249ed81fe92956bec54ceb642d1374ecf72","b4cfd183b53ac174fdb2cdade6aab2ae6f845d480c40f9db9119b718ca0d4d46","987199d529c133ae4964354ab2b8c1eb0b96d89d04faf55ef86c71c00f32a890","5a88af31a0e12b63af86e230c1e595d5814493d9627322defa3adf426dabe82d","fcf2fc4428ce204110031e4f88ad6a551c87451b3a7eaf80c24df0d6fae5ba33","0e5d265aa8e5c5dd1e70748bb830b8ba0dd6ebe57914d4a5c19f7e1c81b26ee7"],"slots":191,"wave":2}
{"bid":"pool-0abb2d92e228b426008f1f2f9e4c1ba2fa3613017d2805223e9b22e5b6c3d8eb","cap":15293,"depth":3,"model":"z-ai/glm-5.3-flash","route":"hyperbolic/zdr/bf16","scopes":["44aa76cf21ebcfb814bf8b14c8aea584c708e190b24eee5486ca6f47ed39ce92","4102e4edb73232e9f6c9a01eb82ff68eea790a0ce17b816412d0ee38c9895b63"],"slots":12,"wave":2}
{"bid":"pool-256382b92a77ae0476a0e19c00b343ed228611be29fdbc64b597f40a09bef20d","cap":22396,"depth":4,"model":"z-ai/glm-5.3-flash","route":"hyperbolic/zdr/bf16","scopes":["42ccad96a5219042fe6414f84bfaeb34e7f08a11f091bff6d3babeefe47102bc","bc75dc4761089e2fc23bdd81e5a25a4365028dc6013afaf5b4297f1b5a7612a6","b932f3eea53034a1c1f3ff549d9b9e5fed3fb91e38c1de7cfe690c274c72297a"],"slots":35,"wave":2}
{"bid":"pool-6124cfd6778dbaec717b037d8e612cf7c108af387997556a46904f7143ed272f","cap":30502,"depth":5,"model":"z-ai/glm-5.3-flash","route":"hyperbolic/zdr/bf16","scopes":["5fad4e64fd29a6eea7dc6daa89186662fbf5813ca329fbca01f2849cf8cc246c","26d7fe79aebaeeb8645a517b97d3131e22aab7b6a01d621795ca041e4fb35653"],"slots":5,"wave":2}
{"bid":"pool-117267dfe0bbb150794781a0c49e51f7ebeabf35cbda4e9dae859d86160006a3","cap":4095,"depth":1,"model":"z-ai/glm-5.3-flash","route":"hyperbolic/zdr/bf16","scopes":["aab1b6d7a6091edd8ca3227bfb68b058194a693b41a5c7c7aff040b1222d4ddb","fa33013d77cad51088e26e991d99ad7994e96e9f6c57b9a57f2c1217c97ccf20","e25770142b233461227fcf7a10d9e35d5d5e8fbf55364c2109eb99765c6561ce","e0df8283874ede3c9bdefcb25b0a88d627ef7950a63a42f8ce48e7b60be502af","7437f0dc76c2ff2ad0f8c08408888d391f29ce7da546df27ab328f48e6071500","a3dd9af985a76d790a5940052bf967138638d182a19bcbb89e2b8ec741dc246f","ff25a0d78c043efeced9e763f6a36581578a32cbcf4f6688146130f4adc513db","6c81637df06ae0c0710fcbe309bfe0aa5c0a7b2f01ecc8ec59a71f6321cd47fe","a17989f5a71cefa402586445d508a82920d5687ca791e2fa6e4c4d71812c2e1b","4022f4d3060568c72760a07e03c019b3b65248a5a813b68011d912f10de4e17d","773dd606050df2e1d6e7c4c2bce8400701e7e82938140e89c5c9c70794c588b2"],"slots":197,"wave":3}
{"bid":"pool-954039580529800e8ca208ca30b839a63aadd65d66f1a346b4a3c0f288a9c8f1","cap":9193,"depth":2,"model":"z-ai/glm-5.3-flash","route":"hyperbolic/zdr/bf16","scopes":["e9f00d5611da27500f222e32e79181446a2306ea8d5bb23fe76ede76cffd3205","95fd7db60a3f698b76c3f0e89e4151ad9fde76d60757dbf6e74e73d8c56a014a","f419f357a1276e0d99f783b600ee057ff4fdd0487b40d13ddac3c722a833d155","e3bf05bf0ba8d41f934e950cb760ae2246681069cdbf5363068614e9df7ab476","06994c762a183e656ed1616c3fce17b605f536aae0e2ed8795faa4d69b30dadf","177fca111a6571fbdf9eaf763b68b12f846a9f37b050d2045242b6305affc71c","54626ff7512686a9c3f7333b2d8b17e8dbd108d8efa0999ef6275bcad0f17d2e","bbd60a4ccb7fbf2d52614926eb2c758b08dc6495a04066f39c667daa393f8358","bf069793d027bad1f426da4e9af92458a061d017ed582334f733a779a84d3f82","7b4c841d8302d7b00e536d06c426f21e976608fadaa9b1d3ad7f2890fea122eb","2448a482c2cc383fbd95ee8b04c9997db42106a9f3d43e37a25a4b3a493a1be0","0d0afefeb6f92a7910184b655d136f2cc98b6abe58848e6bc83bffeaedf7e585","4b403209cd9d4daae04ac04ab7e7f9a9491d6df68e151dda9e0513bdc781d2a1"],"slots":238,"wave":3}
{"bid":"pool-54e322eb32f76bb8234d8587141a172ed08667670e3488aad4a3936c3cd29380","cap":15293,"depth":3,"model":"z-ai/glm-5.3-flash","route":"hyperbolic/zdr/bf16","scopes":["0f872e06a0802d417849ead1a177fcaa763fea64930369b61e78d6b27fa16cb9","666e76dae1a6599b3fbd2a441d87b97692af3abf2b2cd4109ca5def7fc223616"],"slots":15,"wave":3}
{"bid":"pool-3ccc08aec41326d84624462fe96aecb17c2180920067de52242f02b2102a1db7","cap":22396,"depth":4,"model":"z-ai/glm-5.3-flash","route":"hyperbolic/zdr/bf16","scopes":["09c9ae4c48c7bdf043182ccdc8cb67863f22ad386aaa9364bbe777926d18d047","d9b27c984632494a3f317b46b61330f3a04692e455eab3f049d7d7ea0f547d69","e61d38b4ed0c87a17c5c8a9d7cf343910b246d2fac053ccb32a1a000d0343c18","53b58bf77e3de26899c35609a1ebc7176cc39cbee4027c0de4914f0b3d4e221e"],"slots":47,"wave":3}
{"bid":"pool-76d6535ee96a6aa59549e1514968d8a3a2f77ec7dfc7d2076804193cb0fb8b46","cap":30502,"depth":5,"model":"z-ai/glm-5.3-flash","route":"hyperbolic/zdr/bf16","scopes":["91c4ae761beaffbe9758164334e4bb2f96e197eef284c53302585d5376ee7f1f","f331a971eb8a1a6d32fa4b9e61f8a9d8fec00bab4d01f264f5c17b4e803d98d5"],"slots":3,"wave":3}$pins$;
  model_id constant text := 'z-ai/glm-5.3-flash';
  route_id constant text := 'hyperbolic/zdr/bf16';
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
  IF encode(sha256(convert_to(inventory,'UTF8')),'hex')<>'b85d99064d54c0b38f8df88547029b6fd452d28019e194fc58ed414daf86c902'
  THEN RAISE EXCEPTION 'Sales GLM-Flash registration digest differs'; END IF;
  IF NOT EXISTS (SELECT FROM public.collection_selected_slots)
  THEN RAISE EXCEPTION 'Sales GLM-Flash requires existing selections'; END IF;

  FOR r IN SELECT v.* FROM regexp_split_to_table(inventory,E'\n') line
    CROSS JOIN LATERAL jsonb_to_record(line::jsonb) v(
      bid text,wave integer,depth integer,model text,route text,cap bigint,slots integer,scopes text[])
  LOOP
    IF r.bid IS NULL OR r.bid !~ '^pool-[0-9a-f]{64}$' OR (r.model,r.route) IS DISTINCT FROM (model_id,route_id)
       OR r.wave NOT BETWEEN 1 AND 3 OR r.depth NOT BETWEEN 1 AND 5 OR r.slots<2 OR r.cap<1
       OR cardinality(r.scopes)<>1+(r.slots-2+19)/20
    THEN RAISE EXCEPTION 'Sales GLM-Flash invalid batch'; END IF;
    names:=array_append(names,r.bid);
    slots_total:=slots_total+r.slots; calls_total:=calls_total+r.slots*r.depth; budget:=budget+r.slots*r.cap;
    prefix:=format('Sales1000w%sd%s-s',r.wave,r.depth);
    caps:=jsonb_build_object(model_id,r.cap);
    SELECT jsonb_agg(prefix||i::text ORDER BY i),jsonb_agg(model_id ORDER BY i)
      INTO scenarios,models_list FROM generate_series(1,r.slots) slots(i);
    INSERT INTO pg_temp.eval_1185_windows
      SELECT id,r.bid,format('Sales 1000 GLM-Flash (sales-1000-glm-flash-2026-12-25) wave %s depth %s part %s',r.wave,r.depth,i),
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
    THEN RAISE EXCEPTION 'Sales GLM-Flash batch differs'; END IF;
    sizes:=sizes||format(' WHEN b.batch_id=%L THEN total<>%s',r.bid,r.slots);
    depths:=depths||format(' WHEN b.batch_id=%L THEN %s',r.bid,r.depth);
    predicates:=predicates||format($check$
      OR (batch_id=%L AND slot BETWEEN 0 AND %s AND model=%L AND mode='live' AND attempt=1
          AND scenario_id=%L||(slot+1)::text AND budget_microusd=%s
          AND deepline_key_id IS NULL AND reward_rate_bps IS NOT DISTINCT FROM 13000)$check$,
          r.bid,r.slots-1,model_id,prefix,r.cap);
  END LOOP;
  IF (SELECT count(DISTINCT v) FROM unnest(names) v)<>15 OR slots_total<>1000
     OR calls_total<>1846 OR budget<>8768748
     OR (SELECT (count(*),sum(slot_count),sum(max_spend_microusd)) FROM pg_temp.eval_1185_windows)
        IS DISTINCT FROM (71::bigint,1000::bigint,8768748::numeric)
     OR (SELECT (count(*),sum(slot_count)) FROM pg_temp.eval_1185_windows WHERE opening)
        IS DISTINCT FROM (5::bigint,10::bigint)
     OR EXISTS (SELECT FROM public.collection_selected_slots WHERE batch_id=ANY(names))
     OR EXISTS (SELECT FROM public.collection_jobs WHERE batch_id=ANY(names))
     OR EXISTS (SELECT FROM public.collection_standing_route_slots
                 WHERE source_batch=ANY(names) OR successor_batch=ANY(names))
     OR EXISTS (SELECT FROM arena_ops.priority_audit JOIN pg_temp.eval_1185_windows USING(scope_sha256))
  THEN RAISE EXCEPTION 'Sales GLM-Flash totals differ or prior activity exists'; END IF;

  INSERT INTO arena_ops.approved_scopes(scope_sha256,purpose,slot_count,max_spend_microusd,enabled)
    SELECT scope_sha256,purpose,slot_count,max_spend_microusd,false FROM pg_temp.eval_1185_windows
    ON CONFLICT (scope_sha256) DO NOTHING;
  IF EXISTS (SELECT FROM pg_temp.eval_1185_windows w LEFT JOIN arena_ops.approved_scopes a USING(scope_sha256)
              WHERE (a.purpose,a.slot_count,a.max_spend_microusd)
                    IS DISTINCT FROM (w.purpose,w.slot_count,w.max_spend_microusd)
                 OR (a.enabled AND NOT w.opening))
  THEN RAISE EXCEPTION 'Sales GLM-Flash scope differs'; END IF;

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
      THEN RAISE EXCEPTION 'Sales GLM-Flash unexpected size guard'; END IF;
      IF expected=2 THEN
        revised:=depths||before_depth;
        IF strpos(patched,revised)=0 THEN patched:=replace(patched,before_depth,revised); END IF;
        IF cardinality(string_to_array(patched,revised))<>2
        THEN RAISE EXCEPTION 'Sales GLM-Flash unexpected turn guard'; END IF;
      END IF;
    ELSE
      anchor:=last_pin; revised:=suffix||','||last_pin;
      IF cardinality(string_to_array(body,anchor))<>expected+1
      THEN RAISE EXCEPTION 'Sales GLM-Flash admission predecessor differs in %',fn; END IF;
      patched:=CASE WHEN strpos(body,revised)>0 THEN body ELSE replace(body,anchor,revised) END;
    END IF;
    IF EXISTS (SELECT FROM unnest(names) v WHERE cardinality(string_to_array(patched,v))<>expected+1
               OR (patched<>body AND strpos(body,v)>0))
    THEN RAISE EXCEPTION 'Sales GLM-Flash partial or duplicate roster in %',fn; END IF;
    IF patched<>body THEN EXECUTE patched; END IF;
    IF (SELECT to_jsonb(p)-'prosrc' FROM pg_proc p WHERE p.oid=fn) IS DISTINCT FROM attrs
       OR pg_get_functiondef(fn) IS DISTINCT FROM patched
    THEN RAISE EXCEPTION 'Sales GLM-Flash function attributes changed in %',fn; END IF;
  END LOOP;

  SELECT pg_get_expr(conbin,conrelid) INTO STRICT body FROM pg_constraint
   WHERE conrelid='public.collection_jobs'::regclass AND conname='collection_synthetic_key_scope' AND contype='c';
  SELECT count(*) INTO registered FROM unnest(names) v WHERE strpos(body,v)>0;
  IF registered NOT IN (0,cardinality(names)) THEN RAISE EXCEPTION 'Sales GLM-Flash partial job constraint'; END IF;
  IF registered=0 THEN
    ALTER TABLE public.collection_jobs DROP CONSTRAINT collection_synthetic_key_scope;
    EXECUTE format('ALTER TABLE public.collection_jobs ADD CONSTRAINT collection_synthetic_key_scope CHECK ((%s)%s) NOT VALID',
                   body,predicates);
  END IF;
END $register$;

DO $restore_acl$
DECLARE state record;
BEGIN
 SELECT * INTO STRICT state FROM eval_1185_acl;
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
     OR EXISTS (SELECT FROM public.collection_selected_slots JOIN pg_temp.eval_1185_windows USING(batch_id))
     OR EXISTS (SELECT FROM public.collection_jobs JOIN pg_temp.eval_1185_windows USING(batch_id))
     OR EXISTS (SELECT FROM arena_ops.priority_audit JOIN pg_temp.eval_1185_windows USING(scope_sha256))
  THEN RAISE EXCEPTION 'Sales GLM-Flash opening drift or prior activity'; END IF;
  UPDATE arena_ops.approved_scopes a SET enabled=true FROM pg_temp.eval_1185_windows w
   WHERE a.scope_sha256=w.scope_sha256 AND w.opening AND NOT a.enabled;
  IF (SELECT count(*) FROM arena_ops.approved_scopes a JOIN pg_temp.eval_1185_windows w USING(scope_sha256)
       WHERE a.enabled AND w.opening)<>5
     OR EXISTS (SELECT FROM arena_ops.approved_scopes a JOIN pg_temp.eval_1185_windows w USING(scope_sha256)
                 WHERE a.enabled AND NOT w.opening)
  THEN RAISE EXCEPTION 'Sales GLM-Flash must open exactly five pairs'; END IF;
END $open$;
DROP TABLE pg_temp.eval_1185_windows;
COMMIT;
