-- Poet sales-1000-luna-2026-12-25. Register GPT-6 Luna on the corrected Sales 1000 cases.
-- templates 72eba5c9d3d26a1bf5023ce246702487e34e694dcc2e9c995868bc627e95d93b
-- design    229895fbdd5d44ca9cff7c84adf0884167612e99340d0c7090da54b09b5aa228
-- Fifteen batches, 1,000 slots, 71 exact windows. Open only the five wave-1 pairs (10 slots).
-- This neither selects slots nor claims or dispatches jobs. Earlier Sales rows stay untouched.
BEGIN;
SET LOCAL search_path=pg_catalog;
SET LOCAL lock_timeout='5s';
SET LOCAL statement_timeout='60s';
SELECT pg_advisory_xact_lock(hashtextextended('lab-arena-claim-control',0));
SELECT pg_advisory_xact_lock(hashtextextended('collection_refill:finney:71',0));
SELECT pg_advisory_xact_lock(hashtextextended('collection_claim:finney:71',0));

CREATE TEMP TABLE eval_1147_acl ON COMMIT DROP AS
 SELECT nspacl,has_schema_privilege('lab_arena_owner','public','CREATE') AS had_create
 FROM pg_namespace WHERE nspname='public';
GRANT CREATE ON SCHEMA public TO lab_arena_owner;

CREATE TEMP TABLE eval_1147_windows (
  scope_sha256 text PRIMARY KEY CHECK(scope_sha256 ~ '^[0-9a-f]{64}$'),
  batch_id text NOT NULL, purpose text NOT NULL, slot_count integer NOT NULL,
  max_spend_microusd bigint NOT NULL, opening boolean NOT NULL
) ON COMMIT PRESERVE ROWS;

DO $register$
DECLARE
  inventory constant text := $pins${"bid":"pool-5b5d1635e6fe06eaa8d73b2e83e7755345170582163a0b349c1c25123bf251e1","cap":7521,"depth":1,"model":"openai/gpt-6-luna","route":"azure","scopes":["03b3f0e3cb813a570837cf0659d60422c516f758ceada9a628e0441ad21aa42d","78086568dc876d3410d3da674f612364494053ac2ff5c20ef13a371392bcef11","6a6e87b70f919e7f877e0a0fea00b23a5dd20af5a6f252b668026a65e336aa54"],"slots":40,"wave":1}
{"bid":"pool-b787c427b27a8e6bb8362d73c52be67b56300836f860a44e3fa813660c9616d0","cap":16713,"depth":2,"model":"openai/gpt-6-luna","route":"azure","scopes":["168b90189fdb7a42ab0cc328a3594bc7d6964fcd0a5805c63bc700fa29aff5ed","4de83872a068f0c9e408c684f14e77449f2614f920e1fcecb85daa75a24eab2e","5148ed6fd9a07445848c8a424a1e8c928e7d93f9b622c939223f2668d7afe374","51f14b6ba28c7bab562f26b9f4c215b127e8a1a67ef3d94c1c86659227e5bcf4"],"slots":47,"wave":1}
{"bid":"pool-d74b0425378133ad2cdbf152e15b019243febc4d7066555bb5eff7aa627811c8","cap":27576,"depth":3,"model":"openai/gpt-6-luna","route":"azure","scopes":["d1c0632c820803c1b218ef94962ce287b3bf0e670f635e3397cc23c1a890b9ec","e8d34c11845ff23cdb4c29b28a29fcb248d3fda982d092398d95a131b81db5ef"],"slots":3,"wave":1}
{"bid":"pool-368b2b1f37707820001dbece7f4265ecf36c5a7c3bf096c10455891934c55af2","cap":40110,"depth":4,"model":"openai/gpt-6-luna","route":"azure","scopes":["57375addb047b893c16e4af4ac558bc2d86bbb5c1652d43d96d4dc6779f32283","25984aeb54318512104d7ea881c0770c1fa4a0257e59cba79312895953ae9325"],"slots":8,"wave":1}
{"bid":"pool-c2f3658f58dc1999bfd6f7dbd10031fc4056f70da97be020583034ea1b4d2a33","cap":54315,"depth":5,"model":"openai/gpt-6-luna","route":"azure","scopes":["ede77d51f6a4943af135566f3b9bb9303ecc8736b7ee33fe757addc153d37908"],"slots":2,"wave":1}
{"bid":"pool-fd7e639209e2669e8f3db01b3ddd182eab59dcbcb468464c5807bbc2fd21ff00","cap":7521,"depth":1,"model":"openai/gpt-6-luna","route":"azure","scopes":["e685417f43ea569e15690a5375eb0e28e79b0195067a8da8d17c2ad0151c5216","14c6b518303d14813fd44be218f954b201f750236a890f7af78483b3ad0e8726","b9b8783ff424e07980ed19c2940599032d713b725c0679b5002fbea47c40dc37","32e751e21808c509325866282e99efddcd2acff19bda7d1f47d00f478a8cdbb0","177618c532e89a9ff7d8b31be1da6e6680197305f3c06fc5eca03d5fd6c0fd16","ad6da6889d0248da40872a1bbbf0593bb48e8a98581a07ee6ffb5d573f5b699d","e76a9f81a7f5e2b03d4a69c86ee411dfc4900861f5ac2406942e843b1cbe2dd1","a951c3bbb6c5ad01824df04169246c11c0816fb9835fce2d05cd24a85afc7d5f","b01dd52427f72bd790d9208f70a8feefd1b462350c056343b2094e0693ffcebe"],"slots":157,"wave":2}
{"bid":"pool-89a9b76ac20ffe00f18f6ae7797a02f8e0d8eb2356e815561a1fd39315f54058","cap":16713,"depth":2,"model":"openai/gpt-6-luna","route":"azure","scopes":["b88b5b0e85251799515db26ea89a1b835501b81315c41e144bec4dccc8b00885","d87220f98064eb97583771d1da67d4965d479fcd5426efd2c938e8b3df85b8ba","ec00772981eeb4ab35855318430864ed4055f42d86c9da9815a2be97c480e345","924e2e166fe87e9ff93898e0235179c7d926af001f1f09bd4331043648154e3d","0cd0ca107e88953c670ea62b7bd55d0268573d23e12986ab9449a08fdf12ec4a","698aa20145fb469297567343a138d745ffc81127091eabca34ca7a82041fc9bd","6a9b05975184175531c75daf19e48970eeda92f3855b2381b91e78ad9797be48","acf5beea12d2277c3ae777506dc92e963b54d0ceb5fe5a17b1441bb7716303ae","eedf4ce72efd2d7f62bb9e31672701c67bab89034177b813a78764dad7a07267","f987124639af27f5d3c43873d7cd69ae2ecc0fc7d573110acf88d8a9cd02af1d","2c911e27c61bc9c0191b386c636e9dffb98946fd8eea02e2e1da312b8ff3ee39"],"slots":191,"wave":2}
{"bid":"pool-76a1b4fce83c468ec3ea17d9c6e2c84d5d83d80cf6aee76f1a0ea0f2b1f8dd7b","cap":27576,"depth":3,"model":"openai/gpt-6-luna","route":"azure","scopes":["0a96f22e5dcb4d95217268edfc69e4c0aadd1a69e213147327a7542107223eda","2af83bd23c6ab3cdac13882e86fddf6524f70cb40121e3ce74dd2f4e61283e39"],"slots":12,"wave":2}
{"bid":"pool-3ca48054d15de8d898b8a3a8883c67b01df0c608065f54539c4743244688c219","cap":40110,"depth":4,"model":"openai/gpt-6-luna","route":"azure","scopes":["3084fc8f6cd106d2fa7359c9a87604225bc34b71965a4cf2f180f7adefecea8f","d31048666810433438b6a1de5f80185d67df0defc3d5636719313503380ba43d","2bd7b592b9700719dbfd5fc4ec1d0ef15b57b1539e6c349d823441db6b4c208b"],"slots":35,"wave":2}
{"bid":"pool-bf89e50cbe7d93774c5ade42cbedde9730284319b26f681e577eb8ca0afa7314","cap":54315,"depth":5,"model":"openai/gpt-6-luna","route":"azure","scopes":["7773a7d0e9d0f3fd54545bc3cc65b113232bd006844f139d625036318340effb","e68b4dd37fb9166ae01285db5445e4d275c9d76c54b13f3a401e5208f313bd9b"],"slots":5,"wave":2}
{"bid":"pool-b1b6a3c5db7719cc1183da0bfb540ceeaefe4a02a31d2be93c2413d035b5d55a","cap":7521,"depth":1,"model":"openai/gpt-6-luna","route":"azure","scopes":["fe9325bb73d33cb929ab6d8db3babfec7f864c2dad756c23261e78bac97f9d49","af87866ebd29f8848674357af2ffc621855b80c595fb27a5c9c60f9e2f7366a9","6d241f284705084a490984e594eb227f2258c3ff4ee3f4ca2a7fe051975ff4e0","961bc92cdae309abcb2599a5e83d1541faa85c788ad38e95e3ddb7f0347cd6b6","b5bf33f51d0f5fb8065123d7f3c9164ffc42553559b4297096ec97661e49aaa2","24352a4831b9108d93b70a6c58653bad2717ce17cd70d3574478a20c199995f7","3261978a9fc80ca25d51e87037b9f314c655e3325ca901e0095e574342487cf3","3822c501f936bc5503446d0f080fc9046518b2d5ef769e3b5762aa40b9929adc","9ae6f550e073d900bed1510e33b0a9653a8dccaecf00e25bc7f609c522c90a8f","fba55d6814fcad06ef1788c4e836bf07ec86038f389ed31cd4921cd43037da49","68ba1be5440128cfbe11a789e5e1d05cbf23a7eb052eb2f12f8fbe788f693cd8"],"slots":197,"wave":3}
{"bid":"pool-968e592c1caf4b398f16045e7e218111335ef24da23e1f1a727a12fb272cf9f9","cap":16713,"depth":2,"model":"openai/gpt-6-luna","route":"azure","scopes":["b6639387cbfef662563bdf3415fe1bb87b93a184f1876893d9c3b549c1e5ade9","c16367acb2f49bfc220aae6c9f0ca9e03ccaafc95f5714aae0c1e051823503f8","62a02ccce59682ba797e78d44338fbd5a67edf81e36ca829a46a5009d66ddaa1","1759d81c0ee800093d98af029dd3be5f319902952d9bd6178547fa1c9d9a8417","48576379418e270f7f299e624226d972edfe0d270f96b0eac3927246ae6d5287","769337b4cc90466f13c0d6388147fb50a3b34c5114da010bfdf35b319a239ffa","75dcfb02c5f3a55e8a4e8bedd470d7206176bec9350c53da917d99180fb7707f","32a9ad1338f314f4e348d578803c3ced3c56302495031d09928cdcf54a9e70f4","f6e653420aa30268ec81af0009a529c26a5bdeed58f80d8ceada58df93c3ef6e","7c625c6728febe4d3bcf2b74b158e264347545e926ccff21af2de1cab1b9949b","8686d92413384eb2e8ecc38245e4976f2a50cf0301faf595bd69b2ac955c0410","5a8a66c057c156c8e6bcacbef4a6f839797f197e3fedda3a0112a10a44dc651c","9af26c1b4503091724a32cd284fc5dd2e32c048809149e705be90f8d78ef7d62"],"slots":238,"wave":3}
{"bid":"pool-f71255292a86524af74d7aff97e0362d3590191f47cf78973408fedd8749b370","cap":27576,"depth":3,"model":"openai/gpt-6-luna","route":"azure","scopes":["f9f7a2fbd4e45f48ea9fb885411ac279b9bf2634826374e9565f84cd415f8db5","92af5c35173874aeba15e94e1b69dac70491477c385fc7f60bbd1b954dcd331a"],"slots":15,"wave":3}
{"bid":"pool-851c552862ab490731c93fb2d3b09f5f1ab49029105cbaf9e10df5d32e61db67","cap":40110,"depth":4,"model":"openai/gpt-6-luna","route":"azure","scopes":["497ab4241612ca1f86d69794e3810ca079e3c31adbe3ee83775a68e775ab63ab","d87d1d9c89e22f87dfc39906f443c4085f6b9006a0af69c4d30dc69c60e36d1c","37f7e90900df4ada171f88a8e6bf9bfc52476747b8c12fde25b89b7d897de12f","f00754d780b149dae12e7fa75ecd7bde8766e6d488324b54ca1d585a5bdcc597"],"slots":47,"wave":3}
{"bid":"pool-b48866feeff1cd19469b53b3f43fbb69dc89847cd8810125bc98313dfaf199c8","cap":54315,"depth":5,"model":"openai/gpt-6-luna","route":"azure","scopes":["57a43726971b72e73eb670ec1c5d01f2b9c83ae53a58aa848121d094921979c6","a083cacef3ab755e71e489d6b97d3c0efd058ea2925859c2c92c0ffb739c0ca6"],"slots":3,"wave":3}$pins$;
  model_id constant text := 'openai/gpt-6-luna';
  route_id constant text := 'azure';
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
  IF encode(sha256(convert_to(inventory,'UTF8')),'hex')<>'dc159bdf4d6c9c705cdc91e82db27d4ec2bb262be7208a27097bf1ec2cd299b9'
  THEN RAISE EXCEPTION 'Sales Luna registration digest differs'; END IF;
  IF NOT EXISTS (SELECT FROM public.collection_selected_slots)
  THEN RAISE EXCEPTION 'Sales Luna requires existing selections'; END IF;

  FOR r IN SELECT v.* FROM regexp_split_to_table(inventory,E'\n') line
    CROSS JOIN LATERAL jsonb_to_record(line::jsonb) v(
      bid text,wave integer,depth integer,model text,route text,cap bigint,slots integer,scopes text[])
  LOOP
    IF r.bid IS NULL OR r.bid !~ '^pool-[0-9a-f]{64}$' OR (r.model,r.route) IS DISTINCT FROM (model_id,route_id)
       OR r.wave NOT BETWEEN 1 AND 3 OR r.depth NOT BETWEEN 1 AND 5 OR r.slots<2 OR r.cap<1
       OR cardinality(r.scopes)<>1+(r.slots-2+19)/20
    THEN RAISE EXCEPTION 'Sales Luna invalid batch'; END IF;
    names:=array_append(names,r.bid);
    slots_total:=slots_total+r.slots; calls_total:=calls_total+r.slots*r.depth; budget:=budget+r.slots*r.cap;
    prefix:=format('Sales1000w%sd%s-s',r.wave,r.depth);
    caps:=jsonb_build_object(model_id,r.cap);
    SELECT jsonb_agg(prefix||i::text ORDER BY i),jsonb_agg(model_id ORDER BY i)
      INTO scenarios,models_list FROM generate_series(1,r.slots) slots(i);
    INSERT INTO pg_temp.eval_1147_windows
      SELECT id,r.bid,format('Sales 1000 Luna (sales-1000-luna-2026-12-25) wave %s depth %s part %s',r.wave,r.depth,i),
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
    THEN RAISE EXCEPTION 'Sales Luna batch differs'; END IF;
    sizes:=sizes||format(' WHEN b.batch_id=%L THEN total<>%s',r.bid,r.slots);
    depths:=depths||format(' WHEN b.batch_id=%L THEN %s',r.bid,r.depth);
    predicates:=predicates||format($check$
      OR (batch_id=%L AND slot BETWEEN 0 AND %s AND model=%L AND mode='live' AND attempt=1
          AND scenario_id=%L||(slot+1)::text AND budget_microusd=%s
          AND deepline_key_id IS NULL AND reward_rate_bps IS NOT DISTINCT FROM 13000)$check$,
          r.bid,r.slots-1,model_id,prefix,r.cap);
  END LOOP;
  IF (SELECT count(DISTINCT v) FROM unnest(names) v)<>15 OR slots_total<>1000
     OR calls_total<>1846 OR budget<>15898992
     OR (SELECT (count(*),sum(slot_count),sum(max_spend_microusd)) FROM pg_temp.eval_1147_windows)
        IS DISTINCT FROM (71::bigint,1000::bigint,15898992::numeric)
     OR (SELECT (count(*),sum(slot_count)) FROM pg_temp.eval_1147_windows WHERE opening)
        IS DISTINCT FROM (5::bigint,10::bigint)
     OR EXISTS (SELECT FROM public.collection_selected_slots WHERE batch_id=ANY(names))
     OR EXISTS (SELECT FROM public.collection_jobs WHERE batch_id=ANY(names))
     OR EXISTS (SELECT FROM public.collection_standing_route_slots
                 WHERE source_batch=ANY(names) OR successor_batch=ANY(names))
     OR EXISTS (SELECT FROM arena_ops.priority_audit JOIN pg_temp.eval_1147_windows USING(scope_sha256))
  THEN RAISE EXCEPTION 'Sales Luna totals differ or prior activity exists'; END IF;

  INSERT INTO arena_ops.approved_scopes(scope_sha256,purpose,slot_count,max_spend_microusd,enabled)
    SELECT scope_sha256,purpose,slot_count,max_spend_microusd,false FROM pg_temp.eval_1147_windows
    ON CONFLICT (scope_sha256) DO NOTHING;
  IF EXISTS (SELECT FROM pg_temp.eval_1147_windows w LEFT JOIN arena_ops.approved_scopes a USING(scope_sha256)
              WHERE (a.purpose,a.slot_count,a.max_spend_microusd)
                    IS DISTINCT FROM (w.purpose,w.slot_count,w.max_spend_microusd)
                 OR (a.enabled AND NOT w.opening))
  THEN RAISE EXCEPTION 'Sales Luna scope differs'; END IF;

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
      THEN RAISE EXCEPTION 'Sales Luna unexpected size guard'; END IF;
      IF expected=2 THEN
        revised:=depths||before_depth;
        IF strpos(patched,revised)=0 THEN patched:=replace(patched,before_depth,revised); END IF;
        IF cardinality(string_to_array(patched,revised))<>2
        THEN RAISE EXCEPTION 'Sales Luna unexpected turn guard'; END IF;
      END IF;
    ELSE
      anchor:=last_pin; revised:=suffix||','||last_pin;
      IF cardinality(string_to_array(body,anchor))<>expected+1
      THEN RAISE EXCEPTION 'Sales Luna admission predecessor differs in %',fn; END IF;
      patched:=CASE WHEN strpos(body,revised)>0 THEN body ELSE replace(body,anchor,revised) END;
    END IF;
    IF EXISTS (SELECT FROM unnest(names) v WHERE cardinality(string_to_array(patched,v))<>expected+1
               OR (patched<>body AND strpos(body,v)>0))
    THEN RAISE EXCEPTION 'Sales Luna partial or duplicate roster in %',fn; END IF;
    IF patched<>body THEN EXECUTE patched; END IF;
    IF (SELECT to_jsonb(p)-'prosrc' FROM pg_proc p WHERE p.oid=fn) IS DISTINCT FROM attrs
       OR pg_get_functiondef(fn) IS DISTINCT FROM patched
    THEN RAISE EXCEPTION 'Sales Luna function attributes changed in %',fn; END IF;
  END LOOP;

  SELECT pg_get_expr(conbin,conrelid) INTO STRICT body FROM pg_constraint
   WHERE conrelid='public.collection_jobs'::regclass AND conname='collection_synthetic_key_scope' AND contype='c';
  SELECT count(*) INTO registered FROM unnest(names) v WHERE strpos(body,v)>0;
  IF registered NOT IN (0,cardinality(names)) THEN RAISE EXCEPTION 'Sales Luna partial job constraint'; END IF;
  IF registered=0 THEN
    ALTER TABLE public.collection_jobs DROP CONSTRAINT collection_synthetic_key_scope;
    EXECUTE format('ALTER TABLE public.collection_jobs ADD CONSTRAINT collection_synthetic_key_scope CHECK ((%s)%s) NOT VALID',
                   body,predicates);
  END IF;
END $register$;

DO $restore_acl$
DECLARE state record;
BEGIN
 SELECT * INTO STRICT state FROM eval_1147_acl;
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
     OR EXISTS (SELECT FROM public.collection_selected_slots JOIN pg_temp.eval_1147_windows USING(batch_id))
     OR EXISTS (SELECT FROM public.collection_jobs JOIN pg_temp.eval_1147_windows USING(batch_id))
     OR EXISTS (SELECT FROM arena_ops.priority_audit JOIN pg_temp.eval_1147_windows USING(scope_sha256))
  THEN RAISE EXCEPTION 'Sales Luna opening drift or prior activity'; END IF;
  UPDATE arena_ops.approved_scopes a SET enabled=true FROM pg_temp.eval_1147_windows w
   WHERE a.scope_sha256=w.scope_sha256 AND w.opening AND NOT a.enabled;
  IF (SELECT count(*) FROM arena_ops.approved_scopes a JOIN pg_temp.eval_1147_windows w USING(scope_sha256)
       WHERE a.enabled AND w.opening)<>5
     OR EXISTS (SELECT FROM arena_ops.approved_scopes a JOIN pg_temp.eval_1147_windows w USING(scope_sha256)
                 WHERE a.enabled AND NOT w.opening)
  THEN RAISE EXCEPTION 'Sales Luna must open exactly five pairs'; END IF;
END $open$;
DROP TABLE pg_temp.eval_1147_windows;
COMMIT;
