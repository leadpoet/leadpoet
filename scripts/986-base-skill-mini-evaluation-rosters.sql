-- Register the two frozen base-skill Mini scorecards.
-- This migration admits immutable roster identities and four signed queue
-- scopes only. It creates no selected slots, jobs, receipts or dispatches.
-- The canary slots (0 and 1) must settle before the remainder is released.
BEGIN;
SET LOCAL search_path=pg_catalog;
SET LOCAL lock_timeout='5s';
SET LOCAL statement_timeout='60s';
SELECT pg_advisory_xact_lock(hashtextextended('lab-arena-claim-control',0));
SELECT pg_advisory_xact_lock(hashtextextended('collection_claim:finney:71',0));

CREATE TEMP TABLE eval_986_acl ON COMMIT DROP AS
 SELECT nspacl,has_schema_privilege('lab_arena_owner','public','CREATE') AS had_create
 FROM pg_namespace WHERE nspname='public';
GRANT CREATE ON SCHEMA public TO lab_arena_owner;

DO $register$
DECLARE
  qualification constant text := 'pool-d7a28778da9dc48513c81f348e2f425706791f7ec3434abf7eb2187410f898d7';
  workflow constant text := 'pool-c790079fbfcfef2e748a1dd7c95fb62aa607b379c0e3198fa556273d26fc22bd';
  harness constant text := '1851d78b685886bc94320e3e76b2be539c2fcde4';
  terms constant text := 'sha256:1655fcba4ba721aa1559c073e1430853450b1771ebf2dea7c74c5a74c4768df1';
  mini constant text := 'thinkingmachines/inkling-2-mini';
  route constant text := 'primeintellect/flex';
  cap constant bigint := 5000;
  routes jsonb := jsonb_build_object(mini,route);
  caps jsonb := jsonb_build_object(mini,cap);
  zero_prices jsonb := jsonb_build_object(mini,0);
  q_scenarios jsonb;
  w_scenarios jsonb;
  frozen_models jsonb;
  scope record;
  old_marker text;
  new_marker text;
  old_turn_marker text;
  new_turn_marker text;
  size_marker constant text := 'total NOT IN (72,80,96,160,200,600,800,1240,1520)';
  size_extended constant text := format(
    '(CASE WHEN b.batch_id IN (%L,%L) THEN total <> 10 ELSE %s END)',
    qualification,workflow,size_marker);
  body text;
  attrs jsonb;
  f regprocedure;
  expected integer;
BEGIN
  SELECT jsonb_agg(format('BQ-s%s',slot+1) ORDER BY slot),
         jsonb_agg(mini ORDER BY slot)
    INTO q_scenarios,frozen_models
    FROM generate_series(0,9) AS slots(slot);
  SELECT jsonb_agg(format('BW-s%s',slot+1) ORDER BY slot)
    INTO w_scenarios
    FROM generate_series(0,9) AS slots(slot);

  INSERT INTO public.collection_evaluation_rosters
    (batch_id,namespace,purpose,route_map,slot_caps,canary_slots,max_unique_requests)
  VALUES
    (qualification,'evaluation','evaluation_chat_v1',routes,caps,ARRAY[0,1],64),
    (workflow,'evaluation','evaluation_chat_v1',routes,caps,ARRAY[0,1],64)
  ON CONFLICT (batch_id) DO NOTHING;
  IF EXISTS (
    SELECT FROM public.collection_evaluation_rosters r
     WHERE r.batch_id IN (qualification,workflow)
       AND (r.namespace,r.purpose,r.route_map,r.slot_caps,r.canary_slots,r.max_unique_requests)
         IS DISTINCT FROM ('evaluation','evaluation_chat_v1',routes,caps,ARRAY[0,1],64)
  ) THEN RAISE EXCEPTION 'base-skill evaluation roster conflict'; END IF;

  INSERT INTO public.collection_batches
    (batch_id,mode,harness_commit,scenario_ids,models,prices,budgets,experiment_terms_hash)
  VALUES
    (qualification,'live',harness,q_scenarios,frozen_models,zero_prices,caps,terms),
    (workflow,'live',harness,w_scenarios,frozen_models,zero_prices,caps,terms)
  ON CONFLICT (batch_id) DO NOTHING;
  IF EXISTS (
    SELECT FROM public.collection_batches b
     WHERE b.batch_id IN (qualification,workflow)
       AND (b.mode,b.harness_commit,b.scenario_ids,b.models,b.prices,b.budgets,b.experiment_terms_hash)
         IS DISTINCT FROM (
           'live',harness,
           CASE WHEN b.batch_id=qualification THEN q_scenarios ELSE w_scenarios END,
           frozen_models,zero_prices,caps,terms)
  ) THEN RAISE EXCEPTION 'base-skill evaluation batch conflict'; END IF;

  -- 985's four-entry roster suffix are the exact predecessor. Extend each finite
  -- allow-list atomically and fail closed on drift or a partial prior apply.
  old_marker := quote_literal('pool-421f3f266207fe4d3d7d0d8db992be6531d522ff778a2ff7da97da16f5f88675')||','||
                quote_literal('pool-c19195adda52fb71b1750193e0eead358c99bf2e0b730ff6aab415a9fec1d16e')||','||
                quote_literal('pool-4be62dd206c5afc41f9b2dfb0515361fa49f88175f184d7fb37d2b604daa1721')||','||
                quote_literal('pool-c676ce74efb3dbdd73dd395974889e4b3a9cc197944d2f572b0ddb5ee96ea7ae');
  new_marker := old_marker||','||quote_literal(qualification)||','||quote_literal(workflow);
  FOR f,expected IN SELECT * FROM (VALUES
    ('public.collection_governed_claim_v1(uuid,text,text,text,text,jsonb,jsonb,jsonb,jsonb,text,text,bigint,jsonb)'::regprocedure,1),
    ('public.collection_verified_generator_bill_v1(uuid)'::regprocedure,1),
    ('public.collection_reward_job_guard_v1()'::regprocedure,2),
    ('public.collection_evaluation_release_v1(text)'::regprocedure,2),
    ('public.collection_held_evaluation_draws_v1()'::regprocedure,1)
  ) AS target(fn,n) LOOP
    SELECT pg_get_functiondef(p.oid),to_jsonb(p)-'prosrc' INTO STRICT body,attrs
      FROM pg_proc p WHERE p.oid=f AND p.proowner='lab_arena_owner'::regrole;
    IF cardinality(string_to_array(body,old_marker))<>expected+1
    THEN RAISE EXCEPTION 'unexpected 985 predecessor in %',f; END IF;
    IF cardinality(string_to_array(body,new_marker))=expected+1 THEN CONTINUE; END IF;
    IF strpos(body,qualification)>0 OR strpos(body,workflow)>0
    THEN RAISE EXCEPTION 'partial base-skill predicate in %',f; END IF;
    EXECUTE replace(body,old_marker,new_marker);
    IF (SELECT to_jsonb(p)-'prosrc' FROM pg_proc p WHERE p.oid=f) IS DISTINCT FROM attrs
    THEN RAISE EXCEPTION 'evaluation function privileges changed in %',f; END IF;
  END LOOP;

  -- The inner vault separately admits Mini on Prime Intellect Flex only for
  -- named batches. Pin both ends of migration 940's specific route predicate.
  f := 'public.collection_dispatch_vault_reservation_v1(uuid,text,text,text,text,text,text,text,bigint,uuid)'::regprocedure;
  SELECT pg_get_functiondef(p.oid),to_jsonb(p)-'prosrc' INTO STRICT body,attrs
    FROM pg_proc p WHERE p.oid=f AND p.proowner='lab_arena_owner'::regrole;
  old_marker := format('%L,%L))',
      'pool-04db66531b1318264cea04c6e40f14500b43436efb488b12d224803a1511397b',
      'pool-482694d46c8644059ac316ebd0bb564489380791ff4ef0f6d01d5353c4b763e7');
  new_marker := left(old_marker,-2)||format(',%L,%L))',qualification,workflow);
  IF strpos(body,new_marker)=0 THEN
    IF cardinality(string_to_array(body,old_marker))<>2
       OR strpos(body,qualification)>0 OR strpos(body,workflow)>0
       OR strpos(body,format('(p_model=%L AND p_route=%L AND j.batch_id NOT IN (',mini,route))=0
    THEN RAISE EXCEPTION 'unexpected Mini Flex dispatch predecessor'; END IF;
    EXECUTE replace(body,old_marker,new_marker);
    IF (SELECT to_jsonb(p)-'prosrc' FROM pg_proc p WHERE p.oid=f) IS DISTINCT FROM attrs
    THEN RAISE EXCEPTION 'Mini dispatch privileges changed'; END IF;
  END IF;

  -- These scorecards use the explicit p_batch, single-turn v1 gateway path.
  -- Extend only 977's one-call turn gate; never add either batch to v2.
  SELECT pg_get_functiondef(p.oid),to_jsonb(p)-'prosrc' INTO STRICT body,attrs
    FROM pg_proc p
   WHERE p.oid='public.collection_consume_evaluation_request_v1(uuid,text,text,text,text,text,text,text,bigint,uuid,text,text,text,text)'::regprocedure
     AND p.proowner='lab_arena_owner'::regrole;
  old_turn_marker := format(
    'CASE WHEN b.batch_id=%L THEN 1 WHEN total IN (96,160,200,600,1240) AND b.batch_id NOT IN (',
    'pool-7b62bb0bad4f3963ca8c75bda46d27476010582c84374d8b6fdda78edbe669b4');
  new_turn_marker := format(
    'CASE WHEN b.batch_id IN (%L,%L) THEN 1 WHEN b.batch_id=%L THEN 1 WHEN total IN (96,160,200,600,1240) AND b.batch_id NOT IN (',
    qualification,workflow,'pool-7b62bb0bad4f3963ca8c75bda46d27476010582c84374d8b6fdda78edbe669b4');
  IF cardinality(string_to_array(body,new_turn_marker))<>2 THEN
    IF cardinality(string_to_array(body,old_turn_marker))<>2
    THEN RAISE EXCEPTION 'unexpected 977 single-turn predecessor'; END IF;
    IF strpos(body,qualification)>0 OR strpos(body,workflow)>0
    THEN RAISE EXCEPTION 'partial base-skill single-turn predicate'; END IF;
    EXECUTE replace(body,old_turn_marker,new_turn_marker);
    IF (SELECT to_jsonb(p)-'prosrc' FROM pg_proc p WHERE p.oid='public.collection_consume_evaluation_request_v1(uuid,text,text,text,text,text,text,text,bigint,uuid,text,text,text,text)'::regprocedure) IS DISTINCT FROM attrs
    THEN RAISE EXCEPTION 'single-turn consume wrapper privileges changed'; END IF;
  END IF;

  -- A ten-slot scorecard must pass both the insert trigger and the named
  -- single-turn consume guard. This is only an admission size; p_batch and
  -- the frozen arrays below remain the identity gates.
  FOR f IN SELECT * FROM (VALUES
    ('public.collection_evaluation_job_guard_v1()'::regprocedure),
    ('public.collection_consume_evaluation_request_v1(uuid,text,text,text,text,text,text,text,bigint,uuid,text,text,text,text)'::regprocedure)
  ) AS target(fn) LOOP
    SELECT pg_get_functiondef(p.oid),to_jsonb(p)-'prosrc' INTO STRICT body,attrs
      FROM pg_proc p WHERE p.oid=f AND p.proowner='lab_arena_owner'::regrole;
    IF strpos(body,size_extended)>0 THEN CONTINUE; END IF;
    IF cardinality(string_to_array(body,size_marker))<>2
    THEN RAISE EXCEPTION 'unexpected ten-slot size predecessor in %',f; END IF;
    EXECUTE replace(body,size_marker,size_extended);
    IF (SELECT to_jsonb(p)-'prosrc' FROM pg_proc p WHERE p.oid=f) IS DISTINCT FROM attrs
    THEN RAISE EXCEPTION 'ten-slot guard privileges changed in %',f; END IF;
  END LOOP;

  -- A named scorecard batch must not become claimable through the ranked
  -- multi-turn job-row path. Keep this rejection explicit for future drift.
  SELECT pg_get_functiondef(p.oid) INTO STRICT body
    FROM pg_proc p
   WHERE p.oid='public.collection_consume_evaluation_request_v2(uuid,text,text,text,text,text,text,text,bigint,uuid,text,text,text)'::regprocedure;
  IF strpos(body,qualification)>0 OR strpos(body,workflow)>0
  THEN RAISE EXCEPTION 'base-skill roster leaked into v2 job-row path'; END IF;

  IF to_regclass('arena_ops.approved_scopes') IS NULL THEN
    RAISE EXCEPTION 'missing approved scope registry';
  ELSE
    FOR scope IN SELECT * FROM (VALUES
      ('4b668c374f990e5571392ef98be08d6436d641cffe6ff92c40961e36c861ecb6','SN71 base-skill qualification canary, slots 0-1',2,10000),
      ('898073f870b83e96f5a98263ad6e20273b1c8b3a48fde6efcd35f5b559f4e32b','SN71 base-skill qualification remainder, slots 2-9',8,40000),
      ('08d5b410c60a1841f8f33d22b4c951cab080d82b6b315353b0098b62a4993ad0','SN71 base-skill workflow canary, slots 0-1',2,10000),
      ('9622778637ad0b6e96f122f23a0c222cc7686147ba27b6e005c9a6b7199e4497','SN71 base-skill workflow remainder, slots 2-9',8,40000)
    ) AS approved(digest,description,n,spend) LOOP
      INSERT INTO arena_ops.approved_scopes(scope_sha256,purpose,slot_count,max_spend_microusd)
      VALUES (scope.digest,scope.description,scope.n,scope.spend)
      ON CONFLICT (scope_sha256) DO NOTHING;
      IF NOT EXISTS (
        SELECT FROM arena_ops.approved_scopes a
         WHERE a.enabled AND a.scope_sha256=scope.digest
           AND (a.purpose,a.slot_count,a.max_spend_microusd)=
               (scope.description,scope.n,scope.spend)
      ) THEN RAISE EXCEPTION 'base-skill approved scope conflict'; END IF;
    END LOOP;
    IF (SELECT count(*) FROM arena_ops.approved_scopes
         WHERE enabled AND scope_sha256 IN (
           '4b668c374f990e5571392ef98be08d6436d641cffe6ff92c40961e36c861ecb6',
           '898073f870b83e96f5a98263ad6e20273b1c8b3a48fde6efcd35f5b559f4e32b',
           '08d5b410c60a1841f8f33d22b4c951cab080d82b6b315353b0098b62a4993ad0',
           '9622778637ad0b6e96f122f23a0c222cc7686147ba27b6e005c9a6b7199e4497'
         )) <> 4
    THEN RAISE EXCEPTION 'base-skill approved scope set differs'; END IF;
  END IF;

  -- Admit only the frozen single-turn identities. No selection or dispatch is
  -- performed here; queue operators must submit the signed receipts later.
  SELECT pg_get_expr(conbin,conrelid) INTO STRICT body
    FROM pg_constraint
   WHERE conrelid='public.collection_jobs'::regclass
     AND conname='collection_synthetic_key_scope' AND contype='c';
  IF (strpos(body,qualification)=0) <> (strpos(body,workflow)=0)
  THEN RAISE EXCEPTION 'partial base-skill synthetic-key predicate'; END IF;
  IF strpos(body,qualification)=0 THEN
    IF strpos(body,'pool-c676ce74efb3dbdd73dd395974889e4b3a9cc197944d2f572b0ddb5ee96ea7ae')=0
    THEN RAISE EXCEPTION 'unexpected synthetic-key predecessor'; END IF;
    ALTER TABLE public.collection_jobs DROP CONSTRAINT collection_synthetic_key_scope;
    EXECUTE format($constraint$ALTER TABLE public.collection_jobs
      ADD CONSTRAINT collection_synthetic_key_scope CHECK ((%s)
        OR (batch_id=%L AND mode='live' AND slot BETWEEN 0 AND 9
            AND scenario_id='BQ-s'||(slot+1)::text AND model=%L
            AND budget_microusd=%s AND deepline_key_id IS NULL
            AND reward_rate_bps IS NOT DISTINCT FROM 13000)
        OR (batch_id=%L AND mode='live' AND slot BETWEEN 0 AND 9
            AND scenario_id='BW-s'||(slot+1)::text AND model=%L
            AND budget_microusd=%s AND deepline_key_id IS NULL
            AND reward_rate_bps IS NOT DISTINCT FROM 13000)
      ) NOT VALID$constraint$,
      body,qualification,mini,cap,workflow,mini,cap);
  END IF;
END $register$;

DO $restore_acl$
DECLARE state record;
BEGIN
 SELECT * INTO STRICT state FROM eval_986_acl;
 IF NOT state.had_create THEN REVOKE CREATE ON SCHEMA public FROM lab_arena_owner; END IF;
 IF (SELECT nspacl FROM pg_namespace WHERE nspname='public') IS DISTINCT FROM state.nspacl THEN
   RAISE EXCEPTION 'public schema privileges changed';
 END IF;
END $restore_acl$;
NOTIFY pgrst,'reload schema';
COMMIT;
ALTER TABLE public.collection_jobs VALIDATE CONSTRAINT collection_synthetic_key_scope;
