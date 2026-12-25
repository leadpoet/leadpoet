-- Poet sales-1000-mistral-2026-12-25. Register Mistral 5 Flash (Mistral, zero retention) on the corrected Sales 1000 cases.
-- templates 689fa3198602d15e91aa5816f31ecbfbd7413c382eeafdfd1aea0a123bae77bb
-- design    8430e9a82dfffd1391dbdf76f265b90d3893eba6360d350124c2aaf0c7556c1e
-- Fifteen batches, 1,000 slots, 71 exact windows. Open only the five wave-1 pairs (10 slots).
-- This neither selects slots nor claims or dispatches jobs. Earlier Sales rows stay untouched.
BEGIN;
SET LOCAL search_path=pg_catalog;
SET LOCAL lock_timeout='5s';
SET LOCAL statement_timeout='60s';
SELECT pg_advisory_xact_lock(hashtextextended('lab-arena-claim-control',0));
SELECT pg_advisory_xact_lock(hashtextextended('collection_refill:finney:71',0));
SELECT pg_advisory_xact_lock(hashtextextended('collection_claim:finney:71',0));

CREATE TEMP TABLE eval_1159_acl ON COMMIT DROP AS
 SELECT nspacl,has_schema_privilege('lab_arena_owner','public','CREATE') AS had_create
 FROM pg_namespace WHERE nspname='public';
GRANT CREATE ON SCHEMA public TO lab_arena_owner;

CREATE TEMP TABLE eval_1159_windows (
  scope_sha256 text PRIMARY KEY CHECK(scope_sha256 ~ '^[0-9a-f]{64}$'),
  batch_id text NOT NULL, purpose text NOT NULL, slot_count integer NOT NULL,
  max_spend_microusd bigint NOT NULL, opening boolean NOT NULL
) ON COMMIT PRESERVE ROWS;

DO $register$
DECLARE
  inventory constant text := $pins${"bid":"pool-4330c009b8f0d1ca2d15a0f0725bdbfa820c3b150483fd59ef81ab3ab27f3644","cap":3165,"depth":1,"model":"mistralai/mistral-5-flash","route":"mistral/zdr","scopes":["af823bcb87914435354f61fafbc250b9d844a4c2c13f8f9f29f76e82849ce855","a2fda2e93291f15ecd202f2a1571fe1d2ee52f09eab93f6e3c54c638cddf2371","2ebd43cf9b2fc973db8feeac18cdf55bec0c66593312ed6d371cc97f10bd94a1"],"slots":40,"wave":1}
{"bid":"pool-5225aab8b1ea120d2277de1ef0f10b90b963964b10c07cd65f3d16b09eabbc19","cap":7208,"depth":2,"model":"mistralai/mistral-5-flash","route":"mistral/zdr","scopes":["90fd2aae50c7d448009a1438d18512e8a4925468866badad857fc0daa638b141","5c7f32778cfd7bbee5c3dadf99ff08805aae5b7ff7bd6eafbda2e78721f0e26c","f9c36a82573dafff3c4a727e262f361ee187b4966214298f3f8997c46cff6657","3ef32b294a99b98227027619c609ce67d3c0cacaf199183285d602806d167329"],"slots":47,"wave":1}
{"bid":"pool-aafcede1ee101e35b748e01b366192bcd4f6a4fc3e74fa10f023700c0b2cc0bd","cap":12128,"depth":3,"model":"mistralai/mistral-5-flash","route":"mistral/zdr","scopes":["aba845e58010261b7488363b502efea40d87f34e58e3872a0cd60449986efd04","4fde896ddd3e2f0f8258deb64709c291aafb6d7a6f412e83a854714dd023b748"],"slots":3,"wave":1}
{"bid":"pool-c25f07ac72e0afe8bede1cd50af23c1fc6469e35b64410133d0a6fb84c269983","cap":17925,"depth":4,"model":"mistralai/mistral-5-flash","route":"mistral/zdr","scopes":["b41d6a3175c055d05bcf6c4628b3864d5529563a887e3d65b42cd6c11d63ce5a","4f902f39918503080fd4b83b8597a3c6523c4ef06663f5439e5382209455e349"],"slots":8,"wave":1}
{"bid":"pool-4086357935a06e508f6afd9dab53833acc67c9d746dcd367161ee5b759276442","cap":24600,"depth":5,"model":"mistralai/mistral-5-flash","route":"mistral/zdr","scopes":["ef0f29c0361f53aafa649845c5431cf1f0bf5f9652f0a1855b21d1bc0c6f6fae"],"slots":2,"wave":1}
{"bid":"pool-c84703871f07fc6cc84ffea8c0900ef73ce15e43fe50f599546d29016a460cde","cap":3165,"depth":1,"model":"mistralai/mistral-5-flash","route":"mistral/zdr","scopes":["41d68e6f124320ec60223178008dcec82123fb6d1fa08d6b03fb99ee70ac579a","95ac7fc741a3ab8278d2b8073fea7048984c497fb52abfd5ba6815ce0d4d7b51","16b7f8e2159e85dc6f29b64744677ff54546c8316d6c3214495da460eb1216d1","e491c7319b4aa639e5bf3148db50c494e0be336b08e74c001bcf9fbe332bd391","308dbc14613953b8efe9294d35df2b6e96ba9d25c3eb145511c41a2f49f0cb39","70e4b53240bf94fda3f166b100b66e33998243745d9355156d07d62784227c98","0950f45d623bdad88a1e69047127ebbc0075c52ffbc5f2458d100d8c431562d8","403d33161755152f6f697bce2bfdf64f26da0e17a64dda4c3917b714543d3c8b","3493947c954dce643dbd17b957ce0f3b52aea59735f9087e29c129381d44628d"],"slots":157,"wave":2}
{"bid":"pool-d34aab10fd04946c6aac8d451cd5a7f17d7d4305cf69b616e07b172ad574d9a6","cap":7208,"depth":2,"model":"mistralai/mistral-5-flash","route":"mistral/zdr","scopes":["9c3facb99662bda24a63348279e20d19f8f0f3156b05bb88e3bda67fe83b21f6","445eb1dce172e9ad75d29d60c46694f3962557b53518d7c1057fb96f5fe58acf","5c9d5df4b590ed4ab1ec56fdf82b7a5e5ba95b1090bede5adcfa410ac8383be7","945792115af27e1e831a645904c9049821ae856449e8dbaef3d01be1a505bc55","9e85fbf7a456fcfc4577a9e9a541eb6ab9ec8a3098898f2f47636cfae3d6000f","048767ebdbdb22d318f8e82940ebb30be1d6856f769826bc8d2a914fda120f3b","d91432899a2bc1844116516f30835d755541835b0fc4be1b6009a2cc7bc4206a","190bb89201ddcc4d0da94463c65967a776014241b19a8a47f6e9d053e305fb3e","5e42ac2eed05c51b3391d59ef0ffcce242ae1fbe27bf3b3bed7eacae10f9fe2e","f2d406e8cc2c67b1e31ceed45ee12d139b2766dcbf8ded181bc93b1ed99ef0d6","8e4cc46afb03216299ee0e698f5093352430cfb85bab6bdb2b50abbe106f7704"],"slots":191,"wave":2}
{"bid":"pool-fce2ce0a736f1dc0ae725d56e019e51745d28e6c8f9de387d04a974cb6587a6b","cap":12128,"depth":3,"model":"mistralai/mistral-5-flash","route":"mistral/zdr","scopes":["8357ec790663e0151f5e07bd9bf15a475efc13033c3c5e37547eeea0eb273b5c","9b81865498938a408d98234170076635f17fa8cb59770390e22519bdc35bf5e7"],"slots":12,"wave":2}
{"bid":"pool-d410a3b612b671ac25d02cb4d6b5f5d9b771d6b8772f9ba6d59336080fffa35f","cap":17925,"depth":4,"model":"mistralai/mistral-5-flash","route":"mistral/zdr","scopes":["b82dd5cc9e91f782d620737c53fe2473829a5d2af2641d5b42d6a7738889b748","fa73330a58bbfe260f2dcef29bc5312210403bd0d7b762c2e2bfa5e186aef435","5fff4d38b9e94b4ef3090d4e78ae71bd616ebd7c79d32469cd8d82768177ba4b"],"slots":35,"wave":2}
{"bid":"pool-7c53769e228d7a344bdb51e74d7d3f8640eda5324880558819c21d25702d81b8","cap":24600,"depth":5,"model":"mistralai/mistral-5-flash","route":"mistral/zdr","scopes":["5680e166a27b3e50f7c43b5b28ccf39b76e698f74c306f5eccee486da5226f7b","46957c5754c65c9480c684d79fc5220f2dfce8acc9aabf42f3a6e8c9a54005fe"],"slots":5,"wave":2}
{"bid":"pool-a54647cb61faeeb103c73beb3c8ce1e9f54dcabf196b67860da8ed537252ab33","cap":3165,"depth":1,"model":"mistralai/mistral-5-flash","route":"mistral/zdr","scopes":["965fc77464501b44b983c743b2f97a44f6e491e52a5ecd727f1c9cf25d374fd1","b2c9eae4fbd099de28a4ebf1a17e48d9d7dc41df172efabe5424602bc235111f","2fe0e58994ea8701952f2d9e7f7bedd42f85dd67d0cc45bd697845f54c44aa22","efa59bc0f0086cb8635cfd559b32e704dc903498ede64b54105130b0edb5fd84","5e054f26607fa2e7c8280f6000e6396b9bbe7e94f55876467726830f0f34c1ad","5647280d83a8d07c1727d02f7ee4f4ce1a1ee2745bd627d77cadcb25a44a647c","1a726f204b43fc51a038a62aeff6a77bd39826372457cebf846cfb9aece2f8e1","4d6ea2294b88268ce3f10680d014ef6cc780d0800530734bb3ddea137a7c20e0","99132b5f96c177485a9fff5eb6118d146429e219cff62281531475b6ea5a2925","3270a78ef97e78d14c3df244e93d0239fe6aac31f71e05688d59c257783196ec","3ce8c12dd40b1a7a70ddf81cb1cbb98d6dc3269573af7501aa8a7a956f73da91"],"slots":197,"wave":3}
{"bid":"pool-450162e04e03ee235efa9cbdc2dedb9c7258aa842cff5bd6069333b16cd522a9","cap":7208,"depth":2,"model":"mistralai/mistral-5-flash","route":"mistral/zdr","scopes":["cef251ec8658808c5ae00f9294c047a02a181eecdfbcb79241db9aa64d5a0492","649b481ea808256858ba0908465c56d31b9bcc56de0d869cf5b67e3083b09f9b","749bffe0d89d67a6dc9791503f44ee95901fc6aa9bc42bb4b06f2f749090aa41","592b06e8a874ee6c70988d8df147e46259a27bbfc26ddb0700bc92478a7d5973","546b1ed9cebe155b4b33484928a7e6e2e07b3d672b5c72d4ead9def4caca1dd4","243dfba23bb8f7aa21739de9dc73ae097f845481aa52bdb51b8b1d336c6063b3","b40bc7eefcc3d05786499764ca9c68d5ad36b01210f47636b2131e66891cc973","8d404f9b7b7c3b3e1d00edadb36ea0c6ad3f5ddb1985b304c4de0173251a3b04","668c22060f6832e91e8369227e3effa11649257a4d9e38eac8bb88dedfc1bc6c","1260859181fdc1061b03f6a75fc968c2e00d87371f05daf4ec8130025ef47196","424ae5d70c7e39d0723f791904a821d6f6c9aa110920df322ac342e4b95bd384","a0b7278658e453d3d86b4e6d063d0fef88be4a4f5a2ce26847be3adf3774b2f6","c8c42b4687f02f97a165e635fff96f055d5eb3df91d0221abbd762d7702cef30"],"slots":238,"wave":3}
{"bid":"pool-615d89597ea89fffddc08bf203c45835a0e12a505ba1fae552e10f9b8408159e","cap":12128,"depth":3,"model":"mistralai/mistral-5-flash","route":"mistral/zdr","scopes":["20208d9b2fece526ebf61801228567ad6c956710bb1c958923097918efdf6532","c724800e6fd489c0ed4da2c767bd2c7cc8b010576257084119c830523970ef23"],"slots":15,"wave":3}
{"bid":"pool-81b89e6ab12d62625f84e504ff1e374621fce29c048e13cfc1b90dd385b7e814","cap":17925,"depth":4,"model":"mistralai/mistral-5-flash","route":"mistral/zdr","scopes":["1040b57e627b3ebe4bd8ad5c350b133fe5d10c9784a45e213fe5f25fec3763f1","2e8394d81e8a9e525340b9a8e02f87a064d2d63e3b70beff7741c31a1e26d4b5","afcc52e57b5883974d3c536933d78e9f041119cc0c3dbf729ea90a294fada8ff","3ca212edaa3592dde7ca1a2f088aadfa22be78f1e88e5f056fa428d587225b64"],"slots":47,"wave":3}
{"bid":"pool-c54c7b7fe175c414b721eb3e53fb21e98f89f0f324dab87e8a35da531d212dd5","cap":24600,"depth":5,"model":"mistralai/mistral-5-flash","route":"mistral/zdr","scopes":["1ca46606a2536b280975769cf8b30232aa1eefb0292063246b822c8ace6cc8c3","188cbc5a6dda2b451ba6890ac120aa094e9f2737c2172564f65db20d456dc732"],"slots":3,"wave":3}$pins$;
  model_id constant text := 'mistralai/mistral-5-flash';
  route_id constant text := 'mistral/zdr';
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
  IF encode(sha256(convert_to(inventory,'UTF8')),'hex')<>'ce8e00b3daf4834772e58da69fa9671db2e6be26116a391a38301a4e69db1e6a'
  THEN RAISE EXCEPTION 'Sales Mistral registration digest differs'; END IF;
  IF NOT EXISTS (SELECT FROM public.collection_selected_slots)
  THEN RAISE EXCEPTION 'Sales Mistral requires existing selections'; END IF;

  FOR r IN SELECT v.* FROM regexp_split_to_table(inventory,E'\n') line
    CROSS JOIN LATERAL jsonb_to_record(line::jsonb) v(
      bid text,wave integer,depth integer,model text,route text,cap bigint,slots integer,scopes text[])
  LOOP
    IF r.bid IS NULL OR r.bid !~ '^pool-[0-9a-f]{64}$' OR (r.model,r.route) IS DISTINCT FROM (model_id,route_id)
       OR r.wave NOT BETWEEN 1 AND 3 OR r.depth NOT BETWEEN 1 AND 5 OR r.slots<2 OR r.cap<1
       OR cardinality(r.scopes)<>1+(r.slots-2+19)/20
    THEN RAISE EXCEPTION 'Sales Mistral invalid batch'; END IF;
    names:=array_append(names,r.bid);
    slots_total:=slots_total+r.slots; calls_total:=calls_total+r.slots*r.depth; budget:=budget+r.slots*r.cap;
    prefix:=format('Sales1000w%sd%s-s',r.wave,r.depth);
    caps:=jsonb_build_object(model_id,r.cap);
    SELECT jsonb_agg(prefix||i::text ORDER BY i),jsonb_agg(model_id ORDER BY i)
      INTO scenarios,models_list FROM generate_series(1,r.slots) slots(i);
    INSERT INTO pg_temp.eval_1159_windows
      SELECT id,r.bid,format('Sales 1000 Mistral (sales-1000-mistral-2026-12-25) wave %s depth %s part %s',r.wave,r.depth,i),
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
    THEN RAISE EXCEPTION 'Sales Mistral batch differs'; END IF;
    sizes:=sizes||format(' WHEN b.batch_id=%L THEN total<>%s',r.bid,r.slots);
    depths:=depths||format(' WHEN b.batch_id=%L THEN %s',r.bid,r.depth);
    predicates:=predicates||format($check$
      OR (batch_id=%L AND slot BETWEEN 0 AND %s AND model=%L AND mode='live' AND attempt=1
          AND scenario_id=%L||(slot+1)::text AND budget_microusd=%s
          AND deepline_key_id IS NULL AND reward_rate_bps IS NOT DISTINCT FROM 13000)$check$,
          r.bid,r.slots-1,model_id,prefix,r.cap);
  END LOOP;
  IF (SELECT count(DISTINCT v) FROM unnest(names) v)<>15 OR slots_total<>1000
     OR calls_total<>1846 OR budget<>6901108
     OR (SELECT (count(*),sum(slot_count),sum(max_spend_microusd)) FROM pg_temp.eval_1159_windows)
        IS DISTINCT FROM (71::bigint,1000::bigint,6901108::numeric)
     OR (SELECT (count(*),sum(slot_count)) FROM pg_temp.eval_1159_windows WHERE opening)
        IS DISTINCT FROM (5::bigint,10::bigint)
     OR EXISTS (SELECT FROM public.collection_selected_slots WHERE batch_id=ANY(names))
     OR EXISTS (SELECT FROM public.collection_jobs WHERE batch_id=ANY(names))
     OR EXISTS (SELECT FROM public.collection_standing_route_slots
                 WHERE source_batch=ANY(names) OR successor_batch=ANY(names))
     OR EXISTS (SELECT FROM arena_ops.priority_audit JOIN pg_temp.eval_1159_windows USING(scope_sha256))
  THEN RAISE EXCEPTION 'Sales Mistral totals differ or prior activity exists'; END IF;

  INSERT INTO arena_ops.approved_scopes(scope_sha256,purpose,slot_count,max_spend_microusd,enabled)
    SELECT scope_sha256,purpose,slot_count,max_spend_microusd,false FROM pg_temp.eval_1159_windows
    ON CONFLICT (scope_sha256) DO NOTHING;
  IF EXISTS (SELECT FROM pg_temp.eval_1159_windows w LEFT JOIN arena_ops.approved_scopes a USING(scope_sha256)
              WHERE (a.purpose,a.slot_count,a.max_spend_microusd)
                    IS DISTINCT FROM (w.purpose,w.slot_count,w.max_spend_microusd)
                 OR (a.enabled AND NOT w.opening))
  THEN RAISE EXCEPTION 'Sales Mistral scope differs'; END IF;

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
      THEN RAISE EXCEPTION 'Sales Mistral unexpected size guard'; END IF;
      IF expected=2 THEN
        revised:=depths||before_depth;
        IF strpos(patched,revised)=0 THEN patched:=replace(patched,before_depth,revised); END IF;
        IF cardinality(string_to_array(patched,revised))<>2
        THEN RAISE EXCEPTION 'Sales Mistral unexpected turn guard'; END IF;
      END IF;
    ELSE
      anchor:=last_pin; revised:=suffix||','||last_pin;
      IF cardinality(string_to_array(body,anchor))<>expected+1
      THEN RAISE EXCEPTION 'Sales Mistral admission predecessor differs in %',fn; END IF;
      patched:=CASE WHEN strpos(body,revised)>0 THEN body ELSE replace(body,anchor,revised) END;
    END IF;
    IF EXISTS (SELECT FROM unnest(names) v WHERE cardinality(string_to_array(patched,v))<>expected+1
               OR (patched<>body AND strpos(body,v)>0))
    THEN RAISE EXCEPTION 'Sales Mistral partial or duplicate roster in %',fn; END IF;
    IF patched<>body THEN EXECUTE patched; END IF;
    IF (SELECT to_jsonb(p)-'prosrc' FROM pg_proc p WHERE p.oid=fn) IS DISTINCT FROM attrs
       OR pg_get_functiondef(fn) IS DISTINCT FROM patched
    THEN RAISE EXCEPTION 'Sales Mistral function attributes changed in %',fn; END IF;
  END LOOP;

  SELECT pg_get_expr(conbin,conrelid) INTO STRICT body FROM pg_constraint
   WHERE conrelid='public.collection_jobs'::regclass AND conname='collection_synthetic_key_scope' AND contype='c';
  SELECT count(*) INTO registered FROM unnest(names) v WHERE strpos(body,v)>0;
  IF registered NOT IN (0,cardinality(names)) THEN RAISE EXCEPTION 'Sales Mistral partial job constraint'; END IF;
  IF registered=0 THEN
    ALTER TABLE public.collection_jobs DROP CONSTRAINT collection_synthetic_key_scope;
    EXECUTE format('ALTER TABLE public.collection_jobs ADD CONSTRAINT collection_synthetic_key_scope CHECK ((%s)%s) NOT VALID',
                   body,predicates);
  END IF;
END $register$;

DO $restore_acl$
DECLARE state record;
BEGIN
 SELECT * INTO STRICT state FROM eval_1159_acl;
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
     OR EXISTS (SELECT FROM public.collection_selected_slots JOIN pg_temp.eval_1159_windows USING(batch_id))
     OR EXISTS (SELECT FROM public.collection_jobs JOIN pg_temp.eval_1159_windows USING(batch_id))
     OR EXISTS (SELECT FROM arena_ops.priority_audit JOIN pg_temp.eval_1159_windows USING(scope_sha256))
  THEN RAISE EXCEPTION 'Sales Mistral opening drift or prior activity'; END IF;
  UPDATE arena_ops.approved_scopes a SET enabled=true FROM pg_temp.eval_1159_windows w
   WHERE a.scope_sha256=w.scope_sha256 AND w.opening AND NOT a.enabled;
  IF (SELECT count(*) FROM arena_ops.approved_scopes a JOIN pg_temp.eval_1159_windows w USING(scope_sha256)
       WHERE a.enabled AND w.opening)<>5
     OR EXISTS (SELECT FROM arena_ops.approved_scopes a JOIN pg_temp.eval_1159_windows w USING(scope_sha256)
                 WHERE a.enabled AND NOT w.opening)
  THEN RAISE EXCEPTION 'Sales Mistral must open exactly five pairs'; END IF;
END $open$;
DROP TABLE pg_temp.eval_1159_windows;
COMMIT;
