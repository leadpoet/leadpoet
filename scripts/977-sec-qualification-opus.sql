-- Register the frozen one-call Opus SEC qualification roster for evaluation only.
-- This migration binds the generated batch, source, slots, route and receipts;
-- it does not select slots, create jobs, dispatch requests or fund work.
BEGIN;
SET LOCAL search_path=pg_catalog;
SET LOCAL lock_timeout='5s';
SET LOCAL statement_timeout='60s';
SELECT pg_advisory_xact_lock(hashtextextended('lab-arena-claim-control',0));
SELECT pg_advisory_xact_lock(hashtextextended('collection_claim:finney:71',0));

DO $register$
DECLARE
 sec constant text:='pool-7b62bb0bad4f3963ca8c75bda46d27476010582c84374d8b6fdda78edbe669b4';
 scorecard constant text:='pool-19bc4d2455ac432bc0ba0c2d267a68ce08c7410465cc1d47483b3db954d2e384';
 source_commit constant text:='c775747ac19ba06cecff81cc573805fb6bde8f52';
 terms constant text:='sha256:1655fcba4ba721aa1559c073e1430853450b1771ebf2dea7c74c5a74c4768df1';
 opus constant text:='anthropic/claude-opus-5.5';
 route constant text:='google-vertex/global';
 cap constant bigint:=150000;
 scenarios jsonb; roster_models jsonb; roster_prices jsonb; roster_budgets jsonb;
 tail_marker text; tail_extended text; body text; attrs jsonb; scope text;
 turn_marker constant text:='CASE WHEN total IN (96,160,200,600,1240) AND b.batch_id NOT IN (';
 old_gate constant text:=format('IF p_batch=%L AND cardinality(eligible_slots)>0 THEN',scorecard);
 new_gate constant text:=format($sec$
   IF p_batch=%L AND cardinality(eligible_slots)>0 AND (interrupted>0 OR EXISTS (
       SELECT FROM public.collection_jobs j JOIN public.collection_calls c USING(job_id)
        WHERE j.batch_id=p_batch AND c.request_id IS DISTINCT FROM 'eval-0')) THEN
     reason:='receipt_review'; eligible_slots:='{}';
   END IF;
   IF p_batch IN (%L,%L) AND cardinality(eligible_slots)>0 THEN$sec$,sec,scorecard,sec);
 sec_scopes constant text[]:=ARRAY[
  '831fe1e63e081a68ba795d247af4e9568c9fe6aa45f7c64c9c79e8b751ea0819',
  'b650c24a9444b1212db842cf3c28362416c77d3deca12cf63b683e11ee279242',
  'aa14ff20f3cbede31f80f298edcb0b1201da4a13ad7eb3025d1d95979b008e43',
  '27835a6b6dd075311c9dde1b9ca5c90699c1bf43deb7ce41f15c15ea9ca033b0',
  '8bfd53012234e08fc20da31728fab23e5baf38901d4985a7a372053b5663da7f',
  'bc8ae1ecfa6d65b0f538899e7eeb71ad5bdd9975b6db6a09b3bebb8bdbcf9b3e',
  '4191367acb2b02085673607fecde1ae48c7040438c452366329cd8e898ee64a7',
  '6309c92267c8bdd541e91dd4d14055e843700245e3de512e1f328b9333172daf',
  'e9cb14c618c4ae9f1521f799035be22047d8705d9299cbbfd439c1fb897ad343',
  '2113e2873551f0eb4068b40fd56b6abf0073a635cb2bcc5f322f6a62b71bf820',
  '0aec4bba5461beed67207780b757a8ec15354eff3202f893fa706f50d4c1773f',
  '88fa90c31482aeb1fe226a87f1fc8d50fbd12e913ed29dfe8de159497c74988f',
  '1ab0a838677c82c94689d65fb769a317f4435ca8c0c484cfe8b3018ef1195a53',
  'bed39c79a0b9578abf0bbac16b1cffd2c580721e066a8101d546151ad382bc5d',
  'b7cf5c3f922bc4b2cf1f9a66fcf8a09fb7b56ee71fef01ccfdba55c4d692f517',
  '2fdbbb1bed20d962ef5883d88dffda3fd4cde49864024ebdf4d9205c9824ae1d',
  '81abba4c0e8593f9133c79b9f266d6ed4d86029e5211859599ef2cf346538a58',
  '0d4efe02e22badfd9de83b0ad2bb16230749be107359e0722c0735ec02e653f8',
  'a4e1fbd6554771b51ec370535c7b07c9595035672e496c822c8fc32461b7d838',
  '6a4e9327e64c9cbf63292bfb486c1da810d2c8356209b6b2b8f2017d6a2da247',
  'e1289047711022d5d510e7337ee0d7afbce8a6dab2acee21ad2d00c82fb21ebb',
  '48da123baf8ef41ee45451d0a9349df749ad24bedd51c64188e8bfa28eaf8a3e',
  '49b4c5735ae169f94e266aa2d3bfc5b1d1f379c1e4f9c901c5842aec10e62ec7',
  '1b4ffa6ade85567075f9fb956c918901ed8cec6576394b479a67e011f8bfa0f9',
  '75f01bc82f2e586273588f5630121568daaab135ee1d6db5a02633583118da05',
  '815b8a4cc7aedff3ac59e9e074fb65f10beaff94a76578682457a18b1e04c44e',
  'd422b0a4ba5c8f7b2cf36ef65e5e3dcc2f8dbaec2e6c82f472a187b964549b7f',
  'e418902a549aed6080d19c32af019e7421b9108feacb661758c357220d57bfcb',
  '4a3a4e83482f5d3d18fca7981a17932b8b1eb6f6cf3030532e26b8b1912e9f89',
  '854c133bcbba5db96deb3769095b677d9151fae889da3221dcba6593b8229397',
  '7d54f06de30bf9f78dbca798d22e496212bccd75509ac68eb2119e225e4f3048',
  '3a198ca98c5fe685fd3af6999748374034ef7362f1989ae7f02b625cd2a141ad',
  'b69aeeb88f053474a14b8ae86d8f2206f2f8e35a4cce251a671ad6020467d8bf',
  '73256e484133396d53360e80d8168334710b995c9969d5d2230a6a37c53f3bb7',
  'cd436b4650d4bfc0b8853642fb0514b0ce7e6fb6e6f84db25c8f492408def6bb',
  'c7f2dd56349e09448dd762b1d921616c2327c4777dd605d95d3258ba5d6f110b',
  '1c6f29222ea65b23d47ad023ededb7ddcfe7a34db4e2434519e6bf398bf1bd42',
  '55e6e9bd8d50b98fa90cf691bdf372acf4b470fcb8eae1102fcafc1140a79394',
  '1c07a1385b4dd49dac0ba02c5054c1c294cb64bad70b1c18bcb9ebd2f6e51fdb',
  'e094c27b94c9e3f2d174030cfb46a2aaaa408c9e3617c9f883913e971540911a',
  '12ebe740707b7d7001093804fc1eccd398e09fc497975f99eef67b07a597c53b'
 ];
 starts constant integer[]:=ARRAY[0,2,22,42,62,82,102,122,142,162,182,202,222,242,262,282,302,322,342,362,382,402,422,442,462,482,502,522,542,562,582,602,622,642,662,682,702,722,742,762,782];
 stops constant integer[]:=ARRAY[2,22,42,62,82,102,122,142,162,182,202,222,242,262,282,302,322,342,362,382,402,422,442,462,482,502,522,542,562,582,602,622,642,662,682,702,722,742,762,782,800];
 i integer; f regprocedure;
BEGIN
 SELECT jsonb_agg(format('SEC-s%s',slot+1) ORDER BY slot), jsonb_agg(opus ORDER BY slot)
 INTO scenarios,roster_models FROM generate_series(0,799) AS slots(slot);
 roster_prices:=jsonb_build_object(opus,0);
 roster_budgets:=jsonb_build_object(opus,cap);

 INSERT INTO public.collection_evaluation_rosters
   (batch_id,namespace,purpose,route_map,slot_caps,canary_slots,max_unique_requests)
 VALUES(sec,'evaluation','evaluation_chat_v1',jsonb_build_object(opus,route),
        jsonb_build_object(opus,cap),ARRAY[0,1],64)
 ON CONFLICT (batch_id) DO NOTHING;
 IF NOT EXISTS (SELECT FROM public.collection_evaluation_rosters r WHERE r.batch_id=sec
   AND (r.namespace,r.purpose,r.route_map,r.slot_caps,r.canary_slots,r.max_unique_requests)=
       ('evaluation','evaluation_chat_v1',jsonb_build_object(opus,route),jsonb_build_object(opus,cap),ARRAY[0,1],64))
 THEN RAISE EXCEPTION 'SEC evaluation roster conflict'; END IF;

 INSERT INTO public.collection_batches
   (batch_id,mode,harness_commit,scenario_ids,models,prices,budgets,experiment_terms_hash)
 VALUES(sec,'live',source_commit,scenarios,roster_models,roster_prices,roster_budgets,terms)
 ON CONFLICT (batch_id) DO NOTHING;
 IF NOT EXISTS (SELECT FROM public.collection_batches b WHERE b.batch_id=sec
   AND (b.mode,b.harness_commit,b.scenario_ids,b.models,b.prices,b.budgets,b.experiment_terms_hash)=
       ('live',source_commit,scenarios,roster_models,roster_prices,roster_budgets,terms))
 THEN RAISE EXCEPTION 'SEC batch conflict'; END IF;

 -- 974's scorecard batch is the installed predecessor in every named-batch tail.
 tail_marker:=quote_literal('pool-78179a7c7f608d6631e1bab22092ea4b4b81c262e090b6954c99a1ba7d5c0e39')||','||
   quote_literal('pool-8deb6b2e5a641b01f2fa7b5c6f34a8916ee3cb3312797fa4e8adfddd42b770c6')||','||
   quote_literal('pool-dcb64b6c0543a2ffba3b7cdcdf52d5b2dbf972027aa390c805563719ef4e18bb')||','||
   quote_literal('pool-534d3744da40f4f98b290e359ee96aadcd931773c4f6124558148b8176d12c0a')||','||
   quote_literal('pool-fd7c1714db0a7f2fdc81ecbbaa4e0a78320b35205ad58234395d5fcd5543bceb')||','||
   quote_literal(scorecard)||')';
 tail_extended:=replace(tail_marker,')',','||quote_literal(sec)||')');
 FOR f, i IN SELECT * FROM (VALUES
   ('public.collection_governed_claim_v1(uuid,text,text,text,text,jsonb,jsonb,jsonb,jsonb,text,text,bigint,jsonb)'::regprocedure,1),
   ('public.collection_verified_generator_bill_v1(uuid)'::regprocedure,1),
   ('public.collection_reward_job_guard_v1()'::regprocedure,2),
   ('public.collection_evaluation_release_v1(text)'::regprocedure,2),
   ('public.collection_held_evaluation_draws_v1()'::regprocedure,1)
 ) AS targets(fn,n) LOOP
   SELECT pg_get_functiondef(p.oid),to_jsonb(p)-'prosrc' INTO STRICT body,attrs FROM pg_proc p
    WHERE p.oid=f AND p.proowner='lab_arena_owner'::regrole;
   IF strpos(body,tail_extended)>0 THEN CONTINUE; END IF;
   IF cardinality(string_to_array(body,tail_marker))<>i+1 OR strpos(body,sec)>0
   THEN RAISE EXCEPTION 'unexpected SEC evaluation predecessor in %',f; END IF;
   EXECUTE replace(body,tail_marker,tail_extended);
   IF (SELECT to_jsonb(p)-'prosrc' FROM pg_proc p WHERE p.oid=f) IS DISTINCT FROM attrs
   THEN RAISE EXCEPTION 'SEC evaluation function privileges changed in %',f; END IF;
 END LOOP;

 -- SEC is the only 800-slot roster admitted to the one-call branch. The
 -- existing 800-slot roster remains multi-turn and its generic size guard is unchanged.
 SELECT pg_get_functiondef(p.oid),to_jsonb(p)-'prosrc' INTO STRICT body,attrs FROM pg_proc p
  WHERE p.oid='public.collection_consume_evaluation_request_v1(uuid,text,text,text,text,text,text,text,bigint,uuid,text,text,text,text)'::regprocedure
    AND p.proowner='lab_arena_owner'::regrole;
 IF strpos(body,sec)=0 THEN
   IF cardinality(string_to_array(body,turn_marker))<>2
   THEN RAISE EXCEPTION 'unexpected SEC one-call predecessor'; END IF;
   EXECUTE replace(body,turn_marker,format('CASE WHEN b.batch_id=%L THEN 1 %s',sec,substr(turn_marker,6)));
   IF (SELECT to_jsonb(p)-'prosrc' FROM pg_proc p WHERE p.oid='public.collection_consume_evaluation_request_v1(uuid,text,text,text,text,text,text,text,bigint,uuid,text,text,text,text)'::regprocedure) IS DISTINCT FROM attrs
   THEN RAISE EXCEPTION 'SEC turn guard privileges changed'; END IF;
 END IF;

 -- Keep the v2 job-row path and all retry machinery unchanged.
 SELECT pg_get_functiondef(p.oid) INTO STRICT body FROM pg_proc p
  WHERE p.oid='public.collection_consume_evaluation_request_v2(uuid,text,text,text,text,text,text,text,bigint,uuid,text,text,text)'::regprocedure;
 IF strpos(body,sec)>0 THEN RAISE EXCEPTION 'SEC leaked into the v2 job-row path'; END IF;
 SELECT pg_get_expr(conbin,conrelid) INTO STRICT body FROM pg_constraint
  WHERE conrelid='public.collection_jobs'::regclass AND conname='collection_synthetic_key_scope' AND contype='c';
 IF strpos(body,sec)=0 THEN
   IF strpos(body,'pool-19bc4d2455ac432bc0ba0c2d267a68ce08c7410465cc1d47483b3db954d2e384')=0
   THEN RAISE EXCEPTION 'unexpected SEC synthetic key predecessor'; END IF;
   scope:=format($guard$(%s) OR (batch_id=%L AND mode='live' AND slot BETWEEN 0 AND 799
     AND scenario_id='SEC-s'||(slot+1)::text AND model=%L AND budget_microusd=150000
     AND deepline_key_id IS NULL AND reward_rate_bps IS NOT DISTINCT FROM 13000)$guard$,body,sec,opus);
   ALTER TABLE public.collection_jobs DROP CONSTRAINT collection_synthetic_key_scope;
   EXECUTE format('ALTER TABLE public.collection_jobs ADD CONSTRAINT collection_synthetic_key_scope CHECK (%s) NOT VALID',scope);
 END IF;

 -- Reuse the scorecard's exact wave, receipt and reward-adjusted $30 ceiling.
 f:='public.collection_evaluation_release_v1(text)'::regprocedure;
 SELECT pg_get_functiondef(p.oid),to_jsonb(p)-'prosrc' INTO STRICT body,attrs FROM pg_proc p
  WHERE p.oid=f AND p.proowner='lab_arena_owner'::regrole;
 IF strpos(body,'scorecard_budget_or_bill')=0 OR strpos(body,'active AS (SELECT min(slot/20) AS wave FROM remaining)')=0
    OR strpos(body,'(pending+cardinality(eligible_slots))*195000 <= 30000000')=0
 THEN RAISE EXCEPTION 'missing scorecard wave or reward budget'; END IF;
 IF strpos(body,new_gate)=0 THEN
   IF cardinality(string_to_array(body,old_gate))<>2
   THEN RAISE EXCEPTION 'unexpected SEC release predecessor'; END IF;
   EXECUTE replace(body,old_gate,new_gate);
   IF (SELECT to_jsonb(p)-'prosrc' FROM pg_proc p WHERE p.oid=f) IS DISTINCT FROM attrs
   THEN RAISE EXCEPTION 'SEC budget guard privileges changed'; END IF;
 END IF;

 IF to_regclass('arena_ops.approved_scopes') IS NULL THEN
   RAISE EXCEPTION 'missing approved scope registry';
 ELSE
   IF cardinality(sec_scopes)<>cardinality(starts) OR cardinality(starts)<>cardinality(stops)
   THEN RAISE EXCEPTION 'SEC scope plan cardinality differs'; END IF;
   FOR i IN 1..cardinality(sec_scopes) LOOP
     INSERT INTO arena_ops.approved_scopes(scope_sha256,purpose,slot_count,max_spend_microusd)
     VALUES(sec_scopes[i],format('SN71 SEC qualification Opus 5.5 one-call strict-schema receipt %s:%s (SEC-s%s..SEC-s%s)',starts[i],stops[i],starts[i]+1,stops[i]),stops[i]-starts[i],(stops[i]-starts[i])*cap)
     ON CONFLICT (scope_sha256) DO NOTHING;
   END LOOP;
   IF (SELECT count(*) FROM arena_ops.approved_scopes WHERE enabled AND scope_sha256=ANY(sec_scopes))<>cardinality(sec_scopes)
   THEN RAISE EXCEPTION 'SEC approved scope is disabled'; END IF;
   FOR i IN 1..cardinality(sec_scopes) LOOP
     IF NOT EXISTS (SELECT FROM arena_ops.approved_scopes s WHERE s.scope_sha256=sec_scopes[i]
       AND s.slot_count=stops[i]-starts[i] AND s.max_spend_microusd=(stops[i]-starts[i])*cap
       AND s.purpose=format('SN71 SEC qualification Opus 5.5 one-call strict-schema receipt %s:%s (SEC-s%s..SEC-s%s)',starts[i],stops[i],starts[i]+1,stops[i]) AND s.enabled)
     THEN RAISE EXCEPTION 'SEC approved scope differs at index %',i; END IF;
   END LOOP;
 END IF;
END $register$;
ALTER TABLE public.collection_jobs VALIDATE CONSTRAINT collection_synthetic_key_scope;
NOTIFY pgrst,'reload schema';
COMMIT;
