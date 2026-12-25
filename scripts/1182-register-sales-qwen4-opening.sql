-- Poet sales-1000-qwen4-2026-12-25. Register Qwen4-35B-A3B (CoreWeave, zero retention) on the corrected Sales 1000 cases.
-- templates 08160560680f07e03be440e4cbbd6e357b0e17df2b4440bdf9fd03f6ef3ae61a
-- design    4b905a065ea1865d0f431b7796ee1b620d1f74912d5eab9e6b92d04719e907f0
-- Fifteen batches, 1,000 slots, 71 exact windows. Open only the five wave-1 pairs (10 slots).
-- This neither selects slots nor claims or dispatches jobs. Earlier Sales rows stay untouched.
BEGIN;
SET LOCAL search_path=pg_catalog;
SET LOCAL lock_timeout='5s';
SET LOCAL statement_timeout='60s';
SELECT pg_advisory_xact_lock(hashtextextended('lab-arena-claim-control',0));
SELECT pg_advisory_xact_lock(hashtextextended('collection_refill:finney:71',0));
SELECT pg_advisory_xact_lock(hashtextextended('collection_claim:finney:71',0));

CREATE TEMP TABLE eval_1182_acl ON COMMIT DROP AS
 SELECT nspacl,has_schema_privilege('lab_arena_owner','public','CREATE') AS had_create
 FROM pg_namespace WHERE nspname='public';
GRANT CREATE ON SCHEMA public TO lab_arena_owner;

CREATE TEMP TABLE eval_1182_windows (
  scope_sha256 text PRIMARY KEY CHECK(scope_sha256 ~ '^[0-9a-f]{64}$'),
  batch_id text NOT NULL, purpose text NOT NULL, slot_count integer NOT NULL,
  max_spend_microusd bigint NOT NULL, opening boolean NOT NULL
) ON COMMIT PRESERVE ROWS;

DO $register$
DECLARE
  inventory constant text := $pins${"bid":"pool-e9194b62f6642d70d71b01adc53d121d920b96c58271dd3fd0f43b3e8e97b86d","cap":3385,"depth":1,"model":"qwen/qwen4-35b-a3b","route":"coreweave/bf16","scopes":["f7ce86f2df197edf4a2a2a67e9466a6f6a08862eb303d4ffcb76506d49cc5545","adc29ea1a287ff57919cf80726e661a3876043a92c371f9769b3eb37497326f7","edf37a6193a7f49cf6893e763372cfa62972fe29cc0957297084d3b4875df80b"],"slots":40,"wave":1}
{"bid":"pool-69416b6e1a9bccce7769e0447ea7f26f16b0ea678a932f2689beb933baccc5b7","cap":7271,"depth":2,"model":"qwen/qwen4-35b-a3b","route":"coreweave/bf16","scopes":["a5a7dc3b524d31cbe6d9e85fce6f70c11088254cf21bfb28af31542ab0b18fd0","0b1b0990f51eca963e5166396463fcd239685304b6bc098b00228b3f09f0db2f","0ee4faf0508d103f894227e0bfcb33053bc4755bf97711900ed1ace1edc8d58e","01c350fdd17ef0a19bf4bcf1b2f396a26585f82662fcb0d0f222fa2a8d61a6a0"],"slots":47,"wave":1}
{"bid":"pool-554ed28390953968bd224751960b61f1149b9c6fe9ced2ea465c64d406577c0b","cap":11658,"depth":3,"model":"qwen/qwen4-35b-a3b","route":"coreweave/bf16","scopes":["aee3685dc8462a3f8c43b3cd2ebeb0a3c0768c9291615ad7066a6ef386470638","34ed7efbcb99a61d2206b66f180f401e24c548a84b66ad2b6a90e96c67ea8888"],"slots":3,"wave":1}
{"bid":"pool-86ae11c5792e77cc6f71b1aa71735da2872c504cc038bdd8f8f208e64ac705a5","cap":16547,"depth":4,"model":"qwen/qwen4-35b-a3b","route":"coreweave/bf16","scopes":["b9fc8ee73b8c31070ace7d7983543a6fcadf23085f6dce7f8fdcbbfb4da8523c","63edae1562c71f795d1f8d95712d38cdfa0349d546f65f6679777dc8dcefcd7d"],"slots":8,"wave":1}
{"bid":"pool-714459b4810d9a82abce86d54fd575dc0dc0d6684ff1cac176a157bbbd6e0440","cap":21937,"depth":5,"model":"qwen/qwen4-35b-a3b","route":"coreweave/bf16","scopes":["1891dc17e6a56a3a1fbc51a6a2bf8ea8f22969a1f00fddea15f666d41789d48f"],"slots":2,"wave":1}
{"bid":"pool-4f40079dc5c76a980e5995ce0a59d02c57a36206210c121d0fa17399245f2c5f","cap":3385,"depth":1,"model":"qwen/qwen4-35b-a3b","route":"coreweave/bf16","scopes":["a22ac962c9c8468bbe7d109fd1c4cfb0f1adf476fd8ca05fd39cfe64c294a087","92a4e8460d66f6055b37f4a8f1c5e3479d510184a15eb0a2895cae05730c4d1c","8ea4c584826d8b74cfc526d3d42ae0467f7caefbcc99ac56baf428a5dce414e8","178300bfb8a297ed652ee24830392ea385bec0e15ed90e989a134d6dc9b0229d","1f2489b98479dcaea1fb4b0faf1bc52b0bbbaa8618f4081f7aa9ec1584eca25e","63e3568df117d43e8552c5f5b9e17883e633c89dec61db2bbb2b6ed28df991ca","da2ad2392485093376261115390ec65d87f7f5e12794656b9ba3aca53f8ac2b6","0f9b8f0e582a8f73c1149b53340dbda79bd9c50a62b9dd538fe75d5f58e53f4b","8636d8d8758d59802f6492d78532a6a1ca1c56f5ce61394e0c3f158384fb7f7d"],"slots":157,"wave":2}
{"bid":"pool-ea38f600ee3169ea9a85f5b376c2f9cf9754fd8ce4a41ca2a3cecbf48f8dedb3","cap":7271,"depth":2,"model":"qwen/qwen4-35b-a3b","route":"coreweave/bf16","scopes":["2b44a80a918526e82d97a17cd0f7f042f97292582136af597edc0c2807d3dbf6","9156fa5f89ac74a521b97a4e80d78ab8c1a92e4237397584c5f879e9abe70f42","1e53958d9e6623feff49229db914454588f98a5e1c43d714716efbcd191fc784","bfaeb639728557395c0c2441a927ae98dcf41248396ff85400b17377e0e7b3e9","74e465011a262935bb1bad6b04fa905889fb89da4d044136149bc6d2ae2c792e","fa506ce2ca50d471e5eb101d3de7d712aa5038ed5e169d2c79361154777f142f","9ed264543c7dc4d168ce0d1b17254352df3887cf744dbea717e8e0665e4b600f","c3e5b3c666c9d627ff48b39d27d466545f99286858ca721ece62d3f27071f191","e30ba0bdd502dc533d0fd102dbe8b5e86013c1223c1f8cb4fa3dc350d2380e0c","a7b391c35b3ee81ddf6aa2cf0297ab60dc825602be09ac21677af36d8e1a3b02","c4d81aec9942c2a245cceb6785b05724cddb02642d462ed4ce4d031a66c2b27d"],"slots":191,"wave":2}
{"bid":"pool-68b20f5b5a0dd3b580c7d4ffebd90a887f1e0bd51d6bb0380896335970ca84f3","cap":11658,"depth":3,"model":"qwen/qwen4-35b-a3b","route":"coreweave/bf16","scopes":["3a694866ff574f0eca6bcbcf9978ecccfcd16281afceaf72021518445ba3073b","0d3e8f25725b29b9ca88f1b3fb8269f3f2df1bcb145368e46539ad3251eb9bd5"],"slots":12,"wave":2}
{"bid":"pool-0b5f1074757aac8ccae6058a368314b24aea80d95a20cceddee83a625a427cf4","cap":16547,"depth":4,"model":"qwen/qwen4-35b-a3b","route":"coreweave/bf16","scopes":["796444755227b15903d2a9a914a5d553f9ba2704d36cfa30d36c382e544deaa3","dd4a8ae83cf6de15bec6e59f823c4d194d5508076cc14ae208e81127976c8dfc","c7fcb2a723b745b2f9f18d3da8ecebff3bae4c28de6f6197d6061b71712b2c67"],"slots":35,"wave":2}
{"bid":"pool-035ff2940ec7b1b41ab4706de5af0059a72dfa98777876b4b1b596de52a7e25a","cap":21937,"depth":5,"model":"qwen/qwen4-35b-a3b","route":"coreweave/bf16","scopes":["299ac302a33aa3c7d782a7afb79ed960b063af3f7c3eb285b814916e2b2c4472","d268886b8302bdbcf05806c01001d363a56d457f9b5da00fde01db66cff8f824"],"slots":5,"wave":2}
{"bid":"pool-2b2f691f55ce1f04e91f2530de43d6c67c2464bc72d10a6b533061888dc8bd37","cap":3385,"depth":1,"model":"qwen/qwen4-35b-a3b","route":"coreweave/bf16","scopes":["73fd17f6c8ed4a54327149fb377079a58b47994495cc54832530cf577fcf3a13","81e3a01e9273a43c043c7cd09a4d45181faeac876b463a4cfd604f37af9071b7","ce146a39f3825e42d648767294bf644b3962c0aa09f27d4562e73e4c39b7d200","246483eb3c3f6ef7e8358843c7e6972b48bc1230b14b3f033b1fc4b9fb9f5022","b6e84b51ec18bc1600d5b72a431197bafc6e49b43bab55e0cef6b85a253fed81","205b7a3a69c3c75fc7c5d07a39bb2e52cf2f2df94ec02340256ea48e0abbcca8","5f3608527cba32dab19906a4d5da7cb9e861367358424a7db0a15e05b9bc4781","09ba21005dc16c1a88755c43b1c810328898115eefa3d8938d6f525427a41d7d","f81fcefaeca7c8ed54d2dd80c8e597c25742f9913bdfa4c6812b9266c4cb9533","a255546f8d57f8fddb411f4c52924cca04052671891e17e9bcc038c246b99b7b","89e59a2620440eafaf64be38c91eeeb485feea3a873622982e98a4d70206c08a"],"slots":197,"wave":3}
{"bid":"pool-e5bf086809cf874652708f6c28fb9c0e47092b71cab7a21e911bdaff4e473991","cap":7271,"depth":2,"model":"qwen/qwen4-35b-a3b","route":"coreweave/bf16","scopes":["44b77982adfc21e07a9b244e820bc31253bc96bd8b8078e85eea3008d7c6474a","aae3dc77faf30760ddafc19fb2894007d319541df003b86c351f7895ba18ed07","684e2216e594cc825296e805a0c82271dd7c4b2ee85358cb9a3a48e3e0a9f6cb","ab8f0ea4ac037ce7b2ff528c9f475db8ee45f52fef1b4225de0f11533ec2c5e3","9038dcf036dfe55c9f90c37639ef571042113ab9be1ca41e1de87a1543a8d9e8","0b4e2bc9c5dc521b8b4aa51f30429fe4838b018b142fd017758bc08bdfad150f","b1a063e258feed877c951a3654c3371adc6acdfcad7f0db7245202b16d73e39e","59290e9d4909e915e9d38ba2352f2a0fd5b164cd65c046e3b2ea41571d3452fc","9ca8293c65d329f14ffb2133bcdbf932e00bb2110727801642f989e59e9b0abf","0537e90296d4bfbd1dd4b4e7d6fc7ebeaaed840a013fa0840ac21ff94d259484","b02ef44e3444d87b43e1ba3146ede84c63429dde9b39b1dba7a0a9e60010567b","befe8119b1f8d8bb9fcdb3c5dc860265ce1a367c7d8579e2d23c3c6b2f6b9524","ce78c051e9e9cec62e4809c3706f9e09f9bef0c0e3683c73f698c51e00afff4f"],"slots":238,"wave":3}
{"bid":"pool-0ace1067ceeda90c27b086718c5ccf8e1231af143635c0d8b07cf66af2b7719f","cap":11658,"depth":3,"model":"qwen/qwen4-35b-a3b","route":"coreweave/bf16","scopes":["6ad0d8f8b3e64e5cc904413e8267e06a212f872be8a2814fe3d86150cce94af7","38bf954f18ca74e4b432d0e5ee2f75e32213cbbfe4fc3d8a804e68cb21c107d6"],"slots":15,"wave":3}
{"bid":"pool-d3316de931a9d9ad65af06701cee959274dfbc0e7081b41e2b6003cb321eedf4","cap":16547,"depth":4,"model":"qwen/qwen4-35b-a3b","route":"coreweave/bf16","scopes":["66d0dd2e66db8c2619ea1168d5839760575e1d84505bb73982be664f668c0a21","d38c33e5c5e1a7df00e5749136dc95cd7f5d423dd59e5df74d9bf75eb41d5ce2","c3fcf08b5fd801f44f7bfb5d375709b8b2aeae61c13e98c9f2714925a983137b","97d68f86792568b89e637e64d0b671a2e6e11726f430de2664980e1fd20e681c"],"slots":47,"wave":3}
{"bid":"pool-64fde8aba6d323888214d4921520ea7b2c1e9f2388741281d9f3c1e0368404c0","cap":21937,"depth":5,"model":"qwen/qwen4-35b-a3b","route":"coreweave/bf16","scopes":["8f7a11f097ee6aaa439277155a7eee846e23cdf242be63d24adccd7b6b539fd3","d26d6dbf162222b667ad57039f20485006f17f70a4431e25fdcbdb6697b0e9bd"],"slots":3,"wave":3}$pins$;
  model_id constant text := 'qwen/qwen4-35b-a3b';
  route_id constant text := 'coreweave/bf16';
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
  IF encode(sha256(convert_to(inventory,'UTF8')),'hex')<>'721e05be180be8dadf8b04289f28d0e7f4953ab1c8572ade7d089cec8a804427'
  THEN RAISE EXCEPTION 'Sales Qwen4 registration digest differs'; END IF;
  IF NOT EXISTS (SELECT FROM public.collection_selected_slots)
  THEN RAISE EXCEPTION 'Sales Qwen4 requires existing selections'; END IF;

  FOR r IN SELECT v.* FROM regexp_split_to_table(inventory,E'\n') line
    CROSS JOIN LATERAL jsonb_to_record(line::jsonb) v(
      bid text,wave integer,depth integer,model text,route text,cap bigint,slots integer,scopes text[])
  LOOP
    IF r.bid IS NULL OR r.bid !~ '^pool-[0-9a-f]{64}$' OR (r.model,r.route) IS DISTINCT FROM (model_id,route_id)
       OR r.wave NOT BETWEEN 1 AND 3 OR r.depth NOT BETWEEN 1 AND 5 OR r.slots<2 OR r.cap<1
       OR cardinality(r.scopes)<>1+(r.slots-2+19)/20
    THEN RAISE EXCEPTION 'Sales Qwen4 invalid batch'; END IF;
    names:=array_append(names,r.bid);
    slots_total:=slots_total+r.slots; calls_total:=calls_total+r.slots*r.depth; budget:=budget+r.slots*r.cap;
    prefix:=format('Sales1000w%sd%s-s',r.wave,r.depth);
    caps:=jsonb_build_object(model_id,r.cap);
    SELECT jsonb_agg(prefix||i::text ORDER BY i),jsonb_agg(model_id ORDER BY i)
      INTO scenarios,models_list FROM generate_series(1,r.slots) slots(i);
    INSERT INTO pg_temp.eval_1182_windows
      SELECT id,r.bid,format('Sales 1000 Qwen4 (sales-1000-qwen4-2026-12-25) wave %s depth %s part %s',r.wave,r.depth,i),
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
    THEN RAISE EXCEPTION 'Sales Qwen4 batch differs'; END IF;
    sizes:=sizes||format(' WHEN b.batch_id=%L THEN total<>%s',r.bid,r.slots);
    depths:=depths||format(' WHEN b.batch_id=%L THEN %s',r.bid,r.depth);
    predicates:=predicates||format($check$
      OR (batch_id=%L AND slot BETWEEN 0 AND %s AND model=%L AND mode='live' AND attempt=1
          AND scenario_id=%L||(slot+1)::text AND budget_microusd=%s
          AND deepline_key_id IS NULL AND reward_rate_bps IS NOT DISTINCT FROM 13000)$check$,
          r.bid,r.slots-1,model_id,prefix,r.cap);
  END LOOP;
  IF (SELECT count(DISTINCT v) FROM unnest(names) v)<>15 OR slots_total<>1000
     OR calls_total<>1846 OR budget<>6853026
     OR (SELECT (count(*),sum(slot_count),sum(max_spend_microusd)) FROM pg_temp.eval_1182_windows)
        IS DISTINCT FROM (71::bigint,1000::bigint,6853026::numeric)
     OR (SELECT (count(*),sum(slot_count)) FROM pg_temp.eval_1182_windows WHERE opening)
        IS DISTINCT FROM (5::bigint,10::bigint)
     OR EXISTS (SELECT FROM public.collection_selected_slots WHERE batch_id=ANY(names))
     OR EXISTS (SELECT FROM public.collection_jobs WHERE batch_id=ANY(names))
     OR EXISTS (SELECT FROM public.collection_standing_route_slots
                 WHERE source_batch=ANY(names) OR successor_batch=ANY(names))
     OR EXISTS (SELECT FROM arena_ops.priority_audit JOIN pg_temp.eval_1182_windows USING(scope_sha256))
  THEN RAISE EXCEPTION 'Sales Qwen4 totals differ or prior activity exists'; END IF;

  INSERT INTO arena_ops.approved_scopes(scope_sha256,purpose,slot_count,max_spend_microusd,enabled)
    SELECT scope_sha256,purpose,slot_count,max_spend_microusd,false FROM pg_temp.eval_1182_windows
    ON CONFLICT (scope_sha256) DO NOTHING;
  IF EXISTS (SELECT FROM pg_temp.eval_1182_windows w LEFT JOIN arena_ops.approved_scopes a USING(scope_sha256)
              WHERE (a.purpose,a.slot_count,a.max_spend_microusd)
                    IS DISTINCT FROM (w.purpose,w.slot_count,w.max_spend_microusd)
                 OR (a.enabled AND NOT w.opening))
  THEN RAISE EXCEPTION 'Sales Qwen4 scope differs'; END IF;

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
      THEN RAISE EXCEPTION 'Sales Qwen4 unexpected size guard'; END IF;
      IF expected=2 THEN
        revised:=depths||before_depth;
        IF strpos(patched,revised)=0 THEN patched:=replace(patched,before_depth,revised); END IF;
        IF cardinality(string_to_array(patched,revised))<>2
        THEN RAISE EXCEPTION 'Sales Qwen4 unexpected turn guard'; END IF;
      END IF;
    ELSE
      anchor:=last_pin; revised:=suffix||','||last_pin;
      IF cardinality(string_to_array(body,anchor))<>expected+1
      THEN RAISE EXCEPTION 'Sales Qwen4 admission predecessor differs in %',fn; END IF;
      patched:=CASE WHEN strpos(body,revised)>0 THEN body ELSE replace(body,anchor,revised) END;
    END IF;
    IF EXISTS (SELECT FROM unnest(names) v WHERE cardinality(string_to_array(patched,v))<>expected+1
               OR (patched<>body AND strpos(body,v)>0))
    THEN RAISE EXCEPTION 'Sales Qwen4 partial or duplicate roster in %',fn; END IF;
    IF patched<>body THEN EXECUTE patched; END IF;
    IF (SELECT to_jsonb(p)-'prosrc' FROM pg_proc p WHERE p.oid=fn) IS DISTINCT FROM attrs
       OR pg_get_functiondef(fn) IS DISTINCT FROM patched
    THEN RAISE EXCEPTION 'Sales Qwen4 function attributes changed in %',fn; END IF;
  END LOOP;

  SELECT pg_get_expr(conbin,conrelid) INTO STRICT body FROM pg_constraint
   WHERE conrelid='public.collection_jobs'::regclass AND conname='collection_synthetic_key_scope' AND contype='c';
  SELECT count(*) INTO registered FROM unnest(names) v WHERE strpos(body,v)>0;
  IF registered NOT IN (0,cardinality(names)) THEN RAISE EXCEPTION 'Sales Qwen4 partial job constraint'; END IF;
  IF registered=0 THEN
    ALTER TABLE public.collection_jobs DROP CONSTRAINT collection_synthetic_key_scope;
    EXECUTE format('ALTER TABLE public.collection_jobs ADD CONSTRAINT collection_synthetic_key_scope CHECK ((%s)%s) NOT VALID',
                   body,predicates);
  END IF;
END $register$;

DO $restore_acl$
DECLARE state record;
BEGIN
 SELECT * INTO STRICT state FROM eval_1182_acl;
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
     OR EXISTS (SELECT FROM public.collection_selected_slots JOIN pg_temp.eval_1182_windows USING(batch_id))
     OR EXISTS (SELECT FROM public.collection_jobs JOIN pg_temp.eval_1182_windows USING(batch_id))
     OR EXISTS (SELECT FROM arena_ops.priority_audit JOIN pg_temp.eval_1182_windows USING(scope_sha256))
  THEN RAISE EXCEPTION 'Sales Qwen4 opening drift or prior activity'; END IF;
  UPDATE arena_ops.approved_scopes a SET enabled=true FROM pg_temp.eval_1182_windows w
   WHERE a.scope_sha256=w.scope_sha256 AND w.opening AND NOT a.enabled;
  IF (SELECT count(*) FROM arena_ops.approved_scopes a JOIN pg_temp.eval_1182_windows w USING(scope_sha256)
       WHERE a.enabled AND w.opening)<>5
     OR EXISTS (SELECT FROM arena_ops.approved_scopes a JOIN pg_temp.eval_1182_windows w USING(scope_sha256)
                 WHERE a.enabled AND NOT w.opening)
  THEN RAISE EXCEPTION 'Sales Qwen4 must open exactly five pairs'; END IF;
END $open$;
DROP TABLE pg_temp.eval_1182_windows;
COMMIT;
