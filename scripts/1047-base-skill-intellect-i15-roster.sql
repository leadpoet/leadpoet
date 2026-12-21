-- Poet-26B base-skill INTELLECT-4 I15326, card 137 follow-up.
-- Register 18 slots with only the 0-1 canary enabled; slots 2-17 remain held.
-- No slot selection, job creation, claim, release or payment.
BEGIN;
SET LOCAL search_path=pg_catalog;
SET LOCAL lock_timeout='5s';
SET LOCAL statement_timeout='60s';
SELECT pg_advisory_xact_lock(hashtextextended('lab-arena-claim-control',0));
SELECT pg_advisory_xact_lock(hashtextextended('collection_claim:finney:71',0));

CREATE TEMP TABLE eval_1047_acl ON COMMIT DROP AS
 SELECT nspacl,has_schema_privilege('lab_arena_owner','public','CREATE') AS had_create
 FROM pg_namespace WHERE nspname='public';
GRANT CREATE ON SCHEMA public TO lab_arena_owner;

DO $register$
DECLARE
  v_batch_id constant text := 'pool-c30cf84a00c16aaa1935ffc8557671f51994cf47bc607e18016230dac1031505';
  v_prefix constant text := 'I15326';
  v_model constant text := 'prime-intellect/intellect-4';
  v_route constant text := 'primeintellect/mxfp8';
  v_cap constant bigint := 20000;
  v_slots constant integer := 18;
  v_canary_scope constant text := '35c03ba6a93740e41cebae9a3350709b2d3b10e63470ad2aeb174d4d40a943df';
  v_remainder_scope constant text := '7ed461228aa3092ffb1438bbbe9b335da09054cbc3f09d0086bc64ab8a4b26b2';
  v_harness constant text := '23a0d71f0c4a70909e9f1096a3dff54cbb32eeb9';
  v_terms constant text := 'sha256:1655fcba4ba721aa1559c073e1430853450b1771ebf2dea7c74c5a74c4768df1';
  flash_ids constant text[] := ARRAY[
    'pool-300adb9c520f1b6ba50a4f377939f2aac20e1e440418fc457adaf60387931bff',
    'pool-823c19a64caa4544de5d58283ed1f8285ea3ec3ef74306dc3c5249096046d749',
    'pool-428c599f754c9511bdeca9860ded99fcbac69c3f1b33189b5ab0b89085ea948e',
    'pool-9d8ffe49e4a176beb48521f9048831535c08ec5f4e64a5e4107aed12806e9ae3'];
  old_size constant text := ' THEN 20 ELSE 10 END ELSE total NOT IN (72,80,96,160,200,600,800,1240,1520)';
  predecessor text;
  current_ids text;
  extended text;
  size_after_1040 text;
  size_after_1047 text;
  body text;
  patched text;
  attrs jsonb;
  fn regprocedure;
  expected integer;
  sized boolean;
  registered integer;
  scenarios jsonb;
  models_list jsonb;
  routes jsonb := jsonb_build_object(v_model,v_route);
  caps jsonb := jsonb_build_object(v_model,v_cap);
  zero_prices jsonb := jsonb_build_object(v_model,0);
  predicates text;
BEGIN
  SELECT pg_get_functiondef('public.collection_verified_generator_bill_v1(uuid)'::regprocedure) INTO body;
  predecessor := substr(body, strpos(body,quote_literal('pool-d7a28778da9dc48513c81f348e2f425706791f7ec3434abf7eb2187410f898d7')), 47303);
  IF encode(sha256(convert_to(predecessor,'UTF8')),'hex') <> 'b8ddbb881a21b1fd5cbc2bd80b42dc6e8a21e3e0a496171eaa8604be88dee346'
  THEN RAISE EXCEPTION 'unexpected 1034 roster predecessor'; END IF;
  SELECT predecessor||','||string_agg(quote_literal(v),',' ORDER BY i) INTO current_ids
    FROM unnest(flash_ids) WITH ORDINALITY AS t(v,i);
  extended := current_ids||','||quote_literal(v_batch_id);
  size_after_1040 := replace(old_size,' ELSE 10 END',format(
      ' WHEN b.batch_id=%L THEN 18 WHEN b.batch_id IN (%L,%L) THEN 20 ELSE 10 END',
      flash_ids[2],flash_ids[3],flash_ids[4]));
  size_after_1047 := replace(size_after_1040,' ELSE 10 END',format(' WHEN b.batch_id=%L THEN 18 ELSE 10 END',v_batch_id));

  SELECT jsonb_agg(format('%s-s%s',v_prefix,i) ORDER BY i),jsonb_agg(v_model ORDER BY i)
    INTO scenarios,models_list FROM generate_series(1,v_slots) AS slot(i);
  IF jsonb_array_length(scenarios)<>18 OR jsonb_array_length(models_list)<>18
  THEN RAISE EXCEPTION 'invalid I15326 manifest shape'; END IF;

  INSERT INTO public.collection_evaluation_rosters
    (batch_id,namespace,purpose,route_map,slot_caps,canary_slots,max_unique_requests)
  VALUES (v_batch_id,'evaluation','evaluation_chat_v1',routes,caps,ARRAY[0,1],64)
  ON CONFLICT (batch_id) DO NOTHING;
  IF NOT EXISTS (
    SELECT FROM public.collection_evaluation_rosters e WHERE e.batch_id=v_batch_id
      AND (e.namespace,e.purpose,e.route_map,e.slot_caps,e.canary_slots,e.max_unique_requests)
        = ('evaluation','evaluation_chat_v1',routes,caps,ARRAY[0,1],64)
  ) THEN RAISE EXCEPTION 'I15326 roster conflict'; END IF;

  INSERT INTO public.collection_batches
    (batch_id,mode,harness_commit,scenario_ids,models,prices,budgets,experiment_terms_hash)
  VALUES (v_batch_id,'live',v_harness,scenarios,models_list,zero_prices,caps,v_terms)
  ON CONFLICT (batch_id) DO NOTHING;
  IF NOT EXISTS (
    SELECT FROM public.collection_batches b WHERE b.batch_id=v_batch_id
      AND (b.mode,b.harness_commit,b.scenario_ids,b.models,b.prices,b.budgets,b.experiment_terms_hash)
        = ('live',v_harness,scenarios,models_list,zero_prices,caps,v_terms)
  ) THEN RAISE EXCEPTION 'I15326 batch conflict'; END IF;

  INSERT INTO arena_ops.approved_scopes(scope_sha256,purpose,slot_count,max_spend_microusd,enabled)
  VALUES
    (v_canary_scope,format('SN71 base-skill INTELLECT-4 I15326 %s canary, slots 0-1',substr(v_batch_id,6,8)),2,40000,true),
    (v_remainder_scope,format('SN71 base-skill INTELLECT-4 I15326 %s remainder, slots 2-17',substr(v_batch_id,6,8)),16,320000,false)
  ON CONFLICT (scope_sha256) DO NOTHING;
  IF NOT EXISTS (
    SELECT FROM arena_ops.approved_scopes a WHERE a.scope_sha256=v_canary_scope AND a.enabled
      AND (a.purpose,a.slot_count,a.max_spend_microusd)
        = (format('SN71 base-skill INTELLECT-4 I15326 %s canary, slots 0-1',substr(v_batch_id,6,8)),2,40000)
  ) OR NOT EXISTS (
    SELECT FROM arena_ops.approved_scopes a WHERE a.scope_sha256=v_remainder_scope AND NOT a.enabled
      AND (a.purpose,a.slot_count,a.max_spend_microusd)
        = (format('SN71 base-skill INTELLECT-4 I15326 %s remainder, slots 2-17',substr(v_batch_id,6,8)),16,320000)
  ) THEN RAISE EXCEPTION 'I15326 scope conflict'; END IF;

  IF EXISTS (SELECT FROM public.collection_selected_slots WHERE batch_id=v_batch_id)
     OR EXISTS (SELECT FROM public.collection_jobs WHERE batch_id=v_batch_id)
     OR EXISTS (SELECT FROM arena_ops.priority_audit WHERE scope_sha256 IN (v_canary_scope,v_remainder_scope))
  THEN RAISE EXCEPTION 'I15326 has prior activity'; END IF;

  predicates := format($check$
        OR (batch_id=%L AND mode='live' AND slot BETWEEN 0 AND 17 AND attempt=1
            AND scenario_id=%L||(slot+1)::text AND model=%L
            AND budget_microusd=20000 AND deepline_key_id IS NULL
            AND reward_rate_bps IS NOT DISTINCT FROM 13000)$check$,v_batch_id,v_prefix||'-s',v_model);
  FOR fn,expected IN SELECT * FROM (VALUES
    ('public.collection_governed_claim_v1(uuid,text,text,text,text,jsonb,jsonb,jsonb,jsonb,text,text,bigint,jsonb)'::regprocedure,1),
    ('public.collection_verified_generator_bill_v1(uuid)'::regprocedure,1),
    ('public.collection_reward_job_guard_v1()'::regprocedure,2),
    ('public.collection_evaluation_release_v1(text)'::regprocedure,2),
    ('public.collection_held_evaluation_draws_v1()'::regprocedure,1),
    ('public.collection_evaluation_job_guard_v1()'::regprocedure,1),
    ('public.collection_consume_evaluation_request_v1(uuid,text,text,text,text,text,text,text,bigint,uuid,text,text,text,text)'::regprocedure,2)
  ) AS target(fn,n) LOOP
    SELECT pg_get_functiondef(p.oid),to_jsonb(p)-'prosrc' INTO STRICT body,attrs
      FROM pg_proc p WHERE p.oid=fn AND p.proowner='lab_arena_owner'::regrole;
    IF cardinality(string_to_array(body,predecessor))<>expected+1
    THEN RAISE EXCEPTION 'unexpected 1034 predecessor in %',fn; END IF;
    sized := fn IN (
      'public.collection_evaluation_job_guard_v1()'::regprocedure,
      'public.collection_consume_evaluation_request_v1(uuid,text,text,text,text,text,text,text,bigint,uuid,text,text,text,text)'::regprocedure);
    IF cardinality(string_to_array(body,extended))=expected+1 THEN
      IF sized THEN
        IF cardinality(string_to_array(body,size_after_1047))<>2
        THEN RAISE EXCEPTION 'unexpected installed I15326 size check in %',fn; END IF;
        -- The size expression contains the batch ID too; normalize it before
        -- checking that the roster predicate appears exactly once.
        body := replace(body,size_after_1047,size_after_1040);
      END IF;
      IF strpos(replace(body,extended,''),v_batch_id)>0
      THEN RAISE EXCEPTION 'extra I15326 predicate in %',fn; END IF;
      CONTINUE;
    END IF;
    IF cardinality(string_to_array(body,current_ids))<>expected+1 OR strpos(body,v_batch_id)>0
    THEN RAISE EXCEPTION 'unexpected 1040 predecessor in %',fn; END IF;
    patched := replace(body,current_ids,extended);
    IF sized THEN
      IF cardinality(string_to_array(body,size_after_1040))<>2
      THEN RAISE EXCEPTION 'unexpected prior size check in %',fn; END IF;
      patched := replace(patched,size_after_1040,size_after_1047);
    END IF;
    EXECUTE patched;
    IF (SELECT to_jsonb(p)-'prosrc' FROM pg_proc p WHERE p.oid=fn) IS DISTINCT FROM attrs
    THEN RAISE EXCEPTION 'evaluation function privileges changed in %',fn; END IF;
  END LOOP;

  SELECT pg_get_functiondef(p.oid) INTO STRICT body FROM pg_proc p
   WHERE p.oid='public.collection_consume_evaluation_request_v2(uuid,text,text,text,text,text,text,text,bigint,uuid,text,text,text)'::regprocedure;
  IF strpos(body,v_batch_id)>0 THEN RAISE EXCEPTION 'I15326 roster leaked into v2 job-row path'; END IF;

  SELECT pg_get_expr(conbin,conrelid) INTO STRICT body FROM pg_constraint
   WHERE conrelid='public.collection_jobs'::regclass
     AND conname='collection_synthetic_key_scope' AND contype='c';
  SELECT count(*) INTO registered FROM unnest(ARRAY[v_batch_id]) v WHERE strpos(body,v)>0;
  IF registered NOT IN (0,1)
     OR EXISTS (SELECT FROM unnest(flash_ids) v WHERE strpos(body,v)=0)
     OR EXISTS (SELECT FROM unnest(string_to_array(predecessor,',')) v
                 WHERE strpos(body,replace(v,chr(39),''))=0)
  THEN RAISE EXCEPTION 'unexpected synthetic-key scope predecessor'; END IF;
  IF registered=0 THEN
    ALTER TABLE public.collection_jobs DROP CONSTRAINT collection_synthetic_key_scope;
    EXECUTE format('ALTER TABLE public.collection_jobs ADD CONSTRAINT collection_synthetic_key_scope CHECK ((%s)%s) NOT VALID',
                   body,predicates);
  END IF;
END $register$;

DO $restore_acl$
DECLARE state record;
BEGIN
 SELECT * INTO STRICT state FROM eval_1047_acl;
 IF NOT state.had_create THEN REVOKE CREATE ON SCHEMA public FROM lab_arena_owner; END IF;
 IF (SELECT nspacl FROM pg_namespace WHERE nspname='public') IS DISTINCT FROM state.nspacl THEN
   RAISE EXCEPTION 'public schema privileges changed';
 END IF;
END $restore_acl$;
NOTIFY pgrst,'reload schema';
COMMIT;
-- Do not hold an access-exclusive lock during the existing-row scan.
-- Offer installation and queue selection require successful validation.
ALTER TABLE public.collection_jobs VALIDATE CONSTRAINT collection_synthetic_key_scope;
