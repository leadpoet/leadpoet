-- Poet 746, mini-sales-source-check-2026-12-24. Register the private
-- ten-source roster and its two exact windows. Open only the two-slot canary.
BEGIN;
SET LOCAL search_path=pg_catalog;
SET LOCAL lock_timeout='5s';
SET LOCAL statement_timeout='60s';
SELECT pg_advisory_xact_lock(hashtextextended('lab-arena-claim-control',0));
SELECT pg_advisory_xact_lock(hashtextextended('collection_refill:finney:71',0));
SELECT pg_advisory_xact_lock(hashtextextended('collection_claim:finney:71',0));

CREATE TEMP TABLE eval_1128_acl ON COMMIT DROP AS
 SELECT nspacl,has_schema_privilege('lab_arena_owner','public','CREATE') AS had_create
 FROM pg_namespace WHERE nspname='public';
GRANT CREATE ON SCHEMA public TO lab_arena_owner;

CREATE TEMP TABLE eval_1128_windows (
  scope_sha256 text PRIMARY KEY CHECK(scope_sha256 ~ '^[0-9a-f]{64}$'),
  batch_id text NOT NULL, purpose text NOT NULL, slot_count integer NOT NULL,
  max_spend_microusd bigint NOT NULL, opening boolean NOT NULL,
  UNIQUE(batch_id,opening)
) ON COMMIT PRESERVE ROWS;

DO $register$
DECLARE
  source_commit constant text := 'b6b76836ad8fc3e73d6c3f1c17fa278b80c79c18';
  terms constant text := 'sha256:1655fcba4ba721aa1559c073e1430853450b1771ebf2dea7c74c5a74c4768df1';
  model_id constant text := 'thinkingmachines/inkling-2-mini';
  route_id constant text := 'primeintellect/flex';
  slot_cap constant integer := 5000;
  caps constant jsonb := jsonb_build_object(model_id,slot_cap);
  routes constant jsonb := jsonb_build_object(model_id,route_id);
  zero_prices constant jsonb := jsonb_build_object(model_id,0);
  -- Keep the 1121 anchor and preserve the 1127 MSP1 registration and grants.
  last_pin constant text := quote_literal('pool-cb457c8d89772280eab9f0ba5cba098e49311a2e4903a986f429dfa55715161d');
  mini_gate constant text := format('(p_model=%L AND p_route=%L AND j.batch_id NOT IN (',model_id,route_id);
  raw bytea; doc jsonb; r record; fn regprocedure; expected integer; registered integer;
  names text[] := '{}'; suffix text; scenarios jsonb; models_list jsonb;
  sizes text := ''; depths text := ''; predicates text := '';
  body text; attrs jsonb; patched text; anchor text; revised text;
  before_size constant text := ' WHEN b.batch_id='||last_pin||' THEN total<>20';
  before_depth constant text := ' WHEN b.batch_id='||last_pin||' THEN 1';
BEGIN
  SELECT decode(wire_hex,'hex') INTO STRICT raw FROM pg_temp.wording_review;
  IF encode(sha256(raw),'hex') IS DISTINCT FROM 'd54ec22249b7c720849b44d2a40cff67af7eef297f561239c4e99d9fe7ef7afb'
  THEN RAISE EXCEPTION '746 review digest mismatch'; END IF;
  doc := convert_from(raw,'UTF8')::jsonb;
  IF doc->>'card' IS DISTINCT FROM 'mini-sales-source-check-2026-12-24'
     OR doc->>'status' IS DISTINCT FROM 'review_only'
     OR doc->>'worker' IS DISTINCT FROM source_commit
     OR doc->>'inputs' IS DISTINCT FROM '7fc4fff5da6eafbcb4a4d9bf137f8786df60e85e3026161a43605a2f35008ac9'
     OR jsonb_array_length(doc->'scopes') IS DISTINCT FROM 2
     OR (doc->'pins' @> jsonb_build_object('ID','base-skills-mini-sales-policy-2-a135','prefix','MSP2',
          'MODEL',model_id,'SOURCE',source_commit,'COUNT',10,'MAX_TOKENS',4096,'CAP_MICROUSD',slot_cap,
          'lane','sales-policy','arm','A135')) IS NOT TRUE
  THEN RAISE EXCEPTION '746 unexpected review'; END IF;
  IF NOT EXISTS (SELECT FROM public.collection_selected_slots)
     OR NOT EXISTS (SELECT FROM pg_proc p
       WHERE p.oid='arena_ops.prioritize_registered_draws(text,boolean)'::regprocedure
       AND encode(sha256(convert_to(p.prosrc,'UTF8')),'hex')='b6ed7e317025b210df07acc94c44ffdd52d2e2d29a00906c808a983ca48dd936')
  THEN RAISE EXCEPTION '746 requires existing selections and spare priority 1122'; END IF;

  IF (SELECT count(*) FROM arena_ops.approved_scopes
       WHERE purpose LIKE 'Promise proof (promise-proof-2026-12-24) %')<>78
     OR (SELECT count(*) FROM arena_ops.approved_scopes
       WHERE purpose LIKE 'factory: mini-factory-wording-2026-12-23 %')<>8
     OR (SELECT count(*) FROM arena_ops.approved_scopes
          WHERE purpose LIKE 'factory: mini-sales-policy-split-2026-12-24 MSP1 %')<>2
     OR NOT EXISTS (SELECT FROM arena_ops.approved_scopes
          WHERE purpose='factory: mini-sales-policy-split-2026-12-24 MSP1 held'
            AND NOT enabled AND slot_count=8 AND max_spend_microusd=40000)
     OR EXISTS (SELECT FROM public.collection_batches b JOIN public.collection_selected_slots s USING(batch_id)
          WHERE b.scenario_ids->>0='MSP1-s1' AND s.slot>=2)
     OR EXISTS (SELECT FROM public.collection_batches b JOIN public.collection_jobs j USING(batch_id)
          WHERE b.scenario_ids->>0='MSP1-s1' AND j.slot>=2)
  THEN RAISE EXCEPTION '746 missing predecessor inventory'; END IF;

  -- The exact private registration.json comes from the approved Poet rehearsal.
  -- Its receipt digests commit to this one immutable native batch and its slots.
  FOR r IN
    SELECT 'pool-ff2720a69f032350c16043d46317ab15ae3ca0e1d094aefe5320b6c09a786d00'::text AS batch,doc#>>'{pins,prefix}' AS prefix,
           doc#>'{scopes,0}' AS canary,doc#>'{scopes,1}' AS held
  LOOP
    INSERT INTO pg_temp.eval_1128_windows
      SELECT w.x->>'scope_sha256',r.batch,format('factory: mini-sales-source-check-2026-12-24 %s %s',r.prefix,w.part),
             w.n,slot_cap*w.n,w.first_slot=0
      FROM (VALUES (r.canary,'canary',0,2),(r.held,'held',2,8)) AS w(x,part,first_slot,n)
      WHERE w.x @> jsonb_build_object('start',w.first_slot,'stop',w.first_slot+w.n,
                                      'selected_slots',w.n,'selected_cap_microusd',slot_cap*w.n);
    names := array_append(names,r.batch);
    SELECT jsonb_agg(r.prefix||'-s'||i::text ORDER BY i),jsonb_agg(model_id ORDER BY i)
      INTO scenarios,models_list FROM generate_series(1,10) AS slots(i);
    INSERT INTO public.collection_evaluation_rosters
      (batch_id,namespace,purpose,route_map,slot_caps,canary_slots,max_unique_requests)
    VALUES (r.batch,'evaluation','evaluation_chat_v1',routes,caps,ARRAY[0,1],64)
    ON CONFLICT (batch_id) DO NOTHING;
    INSERT INTO public.collection_batches
      (batch_id,mode,harness_commit,scenario_ids,models,prices,budgets,experiment_terms_hash)
    VALUES (r.batch,'live',source_commit,scenarios,models_list,zero_prices,caps,terms)
    ON CONFLICT (batch_id) DO NOTHING;
    IF NOT EXISTS (
      SELECT FROM public.collection_evaluation_rosters e JOIN public.collection_batches b USING(batch_id)
      WHERE b.batch_id=r.batch
        AND (e.namespace,e.purpose,e.route_map,e.slot_caps,e.canary_slots,e.max_unique_requests)
          = ('evaluation','evaluation_chat_v1',routes,caps,ARRAY[0,1],64)
        AND (b.mode,b.harness_commit,b.scenario_ids,b.models,b.prices,b.budgets,b.experiment_terms_hash)
          = ('live',source_commit,scenarios,models_list,zero_prices,caps,terms)
    ) THEN RAISE EXCEPTION '746 native roster differs for %',r.prefix; END IF;

    sizes := sizes || format(' WHEN b.batch_id=%L THEN total<>10',r.batch);
    depths := depths || format(' WHEN b.batch_id=%L THEN 1',r.batch);
    predicates := predicates || format($check$
      OR (batch_id=%L AND slot BETWEEN 0 AND 9 AND model=%L AND mode='live' AND attempt=1
          AND scenario_id=%L||(slot+1)::text AND budget_microusd=%s
          AND deepline_key_id IS NULL AND reward_rate_bps IS NOT DISTINCT FROM 13000)$check$,
          r.batch,model_id,r.prefix||'-s',slot_cap);
  END LOOP;

  IF cardinality(names)<>1 OR (SELECT count(DISTINCT v) FROM unnest(names) v)<>1
     OR (SELECT count(*) FROM pg_temp.eval_1128_windows)<>2
     OR (SELECT sum(slot_count) FROM pg_temp.eval_1128_windows)<>10
     OR (SELECT sum(max_spend_microusd) FROM pg_temp.eval_1128_windows)<>50000
     OR (SELECT sum(slot_count*((max_spend_microusd/slot_count*13000+9999)/10000))
           FROM pg_temp.eval_1128_windows)<>65000
     OR EXISTS (SELECT FROM public.collection_selected_slots WHERE batch_id=ANY(names))
     OR EXISTS (SELECT FROM public.collection_jobs WHERE batch_id=ANY(names))
     OR EXISTS (SELECT FROM public.collection_standing_route_slots
                 WHERE source_batch=ANY(names) OR successor_batch=ANY(names))
     OR EXISTS (SELECT FROM arena_ops.priority_audit JOIN pg_temp.eval_1128_windows USING(scope_sha256))
  THEN RAISE EXCEPTION '746 inventory or prior activity differs'; END IF;

  -- Refuse a second registration of the same scenario prefix under another manifest.
  IF EXISTS (SELECT FROM public.collection_batches b WHERE b.batch_id<>ALL(names)
              AND b.scenario_ids->>0 = 'MSP2-s1')
  THEN RAISE EXCEPTION '746 conflicting scenario identity'; END IF;

  INSERT INTO arena_ops.approved_scopes(scope_sha256,purpose,slot_count,max_spend_microusd,enabled)
    SELECT scope_sha256,purpose,slot_count,max_spend_microusd,false FROM pg_temp.eval_1128_windows
    ON CONFLICT (scope_sha256) DO NOTHING;
  IF EXISTS (
    SELECT FROM pg_temp.eval_1128_windows w LEFT JOIN arena_ops.approved_scopes a USING(scope_sha256)
     WHERE (a.purpose,a.slot_count,a.max_spend_microusd)
           IS DISTINCT FROM (w.purpose,w.slot_count,w.max_spend_microusd)
        OR (a.enabled AND NOT w.opening)
  ) OR (SELECT count(*) FROM arena_ops.approved_scopes WHERE purpose LIKE 'factory: mini-sales-source-check-2026-12-24 %')<>2
    OR (SELECT count(*) FROM arena_ops.approved_scopes a JOIN pg_temp.eval_1128_windows w USING(scope_sha256)
         WHERE a.enabled) NOT IN (0,1)
  THEN RAISE EXCEPTION '746 scope conflict'; END IF;

  SELECT string_agg(quote_literal(v),',' ORDER BY i) INTO suffix
    FROM unnest(names) WITH ORDINALITY AS t(v,i);
  FOR fn,expected IN SELECT * FROM (VALUES
    ('public.collection_governed_claim_v1(uuid,text,text,text,text,jsonb,jsonb,jsonb,jsonb,text,text,bigint,jsonb)'::regprocedure,1),
    ('public.collection_verified_generator_bill_v1(uuid)'::regprocedure,1),
    ('public.collection_reward_job_guard_v1()'::regprocedure,2),
    ('public.collection_evaluation_release_v1(text)'::regprocedure,2),
    ('public.collection_held_evaluation_draws_v1()'::regprocedure,1),
    ('public.collection_evaluation_job_guard_v1()'::regprocedure,1),
    ('public.collection_consume_evaluation_request_v1(uuid,text,text,text,text,text,text,text,bigint,uuid,text,text,text,text)'::regprocedure,2),
    ('public.collection_dispatch_vault_reservation_v1(uuid,text,text,text,text,text,text,text,bigint,uuid)'::regprocedure,1)
  ) AS target(target_fn,n) LOOP
    SELECT pg_get_functiondef(p.oid),to_jsonb(p)-'prosrc' INTO STRICT body,attrs
      FROM pg_proc p WHERE p.oid=fn AND p.proowner='lab_arena_owner'::regrole;

    -- Add only this roster literal. Preserve the existing guards and all
    -- procedure attributes, including the security definer and execute ACL.
    IF fn IN ('public.collection_evaluation_job_guard_v1()'::regprocedure,
      'public.collection_consume_evaluation_request_v1(uuid,text,text,text,text,text,text,text,bigint,uuid,text,text,text,text)'::regprocedure)
    THEN
      anchor := before_size;
      revised := sizes||before_size;
      patched := CASE WHEN strpos(body,revised)>0 THEN body ELSE replace(body,anchor,revised) END;
      IF cardinality(string_to_array(patched,revised))<>2
      THEN RAISE EXCEPTION '746 unexpected size guard'; END IF;
      IF expected=2 THEN
        anchor := before_depth||' ';
        revised := depths||anchor;
        IF strpos(patched,revised)=0 THEN patched := replace(patched,anchor,revised); END IF;
        IF cardinality(string_to_array(patched,revised))<>2
        THEN RAISE EXCEPTION '746 unexpected depth guard'; END IF;
      END IF;
    ELSE
      IF fn='public.collection_dispatch_vault_reservation_v1(uuid,text,text,text,text,text,text,text,bigint,uuid)'::regprocedure THEN
        anchor := mini_gate;
        revised := mini_gate||suffix||',';
      ELSE
        anchor := last_pin;
        revised := suffix||','||last_pin;
      END IF;
      IF cardinality(string_to_array(body,anchor))<>expected+1
      THEN RAISE EXCEPTION '746 admission predecessor differs in %',fn; END IF;
      IF strpos(body,revised)>0 THEN patched:=body;
      ELSE patched:=replace(body,anchor,revised); END IF;
      IF cardinality(string_to_array(patched,revised))<>expected+1
      THEN RAISE EXCEPTION '746 partial admission in %',fn; END IF;
    END IF;
    IF EXISTS (SELECT FROM unnest(names) v WHERE cardinality(string_to_array(patched,v))<>expected+1
               OR (patched<>body AND strpos(body,v)>0))
    THEN RAISE EXCEPTION '746 partial or duplicate roster in %',fn; END IF;
    IF patched<>body THEN EXECUTE patched; END IF;
    IF (SELECT to_jsonb(p)-'prosrc' FROM pg_proc p WHERE p.oid=fn) IS DISTINCT FROM attrs
       OR pg_get_functiondef(fn) IS DISTINCT FROM patched
    THEN RAISE EXCEPTION '746 evaluation function attributes changed in %',fn; END IF;
  END LOOP;

  IF EXISTS (SELECT FROM unnest(names) v WHERE strpos(pg_get_functiondef(
     'public.collection_consume_evaluation_request_v2(uuid,text,text,text,text,text,text,text,bigint,uuid,text,text,text)'::regprocedure),v)>0)
  THEN RAISE EXCEPTION '746 unexpected v2 admission'; END IF;

  SELECT pg_get_expr(conbin,conrelid) INTO STRICT body FROM pg_constraint
   WHERE conrelid='public.collection_jobs'::regclass
     AND conname='collection_synthetic_key_scope' AND contype='c';
  SELECT count(*) INTO registered FROM unnest(names) v WHERE strpos(body,v)>0;
  IF registered NOT IN (0,cardinality(names))
  THEN RAISE EXCEPTION 'partial 746 synthetic-key registration'; END IF;
  IF registered=0 THEN
    ALTER TABLE public.collection_jobs DROP CONSTRAINT collection_synthetic_key_scope;
    EXECUTE format('ALTER TABLE public.collection_jobs ADD CONSTRAINT collection_synthetic_key_scope CHECK ((%s)%s) NOT VALID',
                   body,predicates);
  END IF;
  SELECT pg_get_expr(conbin,conrelid) INTO STRICT body FROM pg_constraint
   WHERE conrelid='public.collection_jobs'::regclass
     AND conname='collection_synthetic_key_scope' AND contype='c';
  IF EXISTS (SELECT FROM unnest(names) v WHERE cardinality(string_to_array(body,v))<>2)
  THEN RAISE EXCEPTION '746 synthetic-key registration is partial or duplicated'; END IF;
END $register$;

DO $restore_acl$
DECLARE state record;
BEGIN
 SELECT * INTO STRICT state FROM eval_1128_acl;
 IF NOT state.had_create THEN REVOKE CREATE ON SCHEMA public FROM lab_arena_owner; END IF;
 IF (SELECT nspacl FROM pg_namespace WHERE nspname='public') IS DISTINCT FROM state.nspacl THEN
   RAISE EXCEPTION 'public schema privileges changed';
 END IF;
END $restore_acl$;
NOTIFY pgrst,'reload schema';
COMMIT;
-- Release the access-exclusive lock before scanning earlier jobs. A failed scan
-- leaves the new scopes disabled. Recheck both claim locks before opening.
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

DO $release$
DECLARE
  batches text[];
BEGIN
  SELECT array_agg(DISTINCT batch_id) INTO batches FROM pg_temp.eval_1128_windows;
  PERFORM 1 FROM arena_ops.approved_scopes a JOIN pg_temp.eval_1128_windows w USING(scope_sha256)
    ORDER BY a.scope_sha256 FOR UPDATE OF a;
  IF NOT EXISTS (SELECT FROM pg_constraint WHERE conrelid='public.collection_jobs'::regclass
                  AND conname='collection_synthetic_key_scope' AND contype='c' AND convalidated)
     OR NOT EXISTS (SELECT FROM public.collection_selected_slots)
     OR EXISTS (SELECT FROM public.collection_selected_slots WHERE batch_id=ANY(batches))
     OR EXISTS (SELECT FROM public.collection_jobs WHERE batch_id=ANY(batches))
     OR EXISTS (SELECT FROM public.collection_standing_route_slots
                 WHERE source_batch=ANY(batches) OR successor_batch=ANY(batches))
     OR EXISTS (SELECT FROM arena_ops.priority_audit JOIN pg_temp.eval_1128_windows USING(scope_sha256))
     OR (SELECT count(*) FROM public.collection_evaluation_rosters JOIN public.collection_batches USING(batch_id)
          WHERE batch_id=ANY(batches))<>1
     OR (SELECT count(*) FROM arena_ops.approved_scopes WHERE purpose LIKE 'factory: mini-sales-source-check-2026-12-24 %')<>2
     OR (SELECT count(*) FROM arena_ops.approved_scopes a JOIN pg_temp.eval_1128_windows w USING(scope_sha256)
          WHERE a.enabled) NOT IN (0,1)
     OR EXISTS (
       SELECT FROM pg_temp.eval_1128_windows w LEFT JOIN arena_ops.approved_scopes a USING(scope_sha256)
        WHERE (a.purpose,a.slot_count,a.max_spend_microusd)
              IS DISTINCT FROM (w.purpose,w.slot_count,w.max_spend_microusd)
           OR (a.enabled AND NOT w.opening)
     )
     OR (SELECT count(*) FROM arena_ops.approved_scopes
          WHERE purpose LIKE 'factory: mini-sales-policy-split-2026-12-24 MSP1 %')<>2
     OR NOT EXISTS (SELECT FROM arena_ops.approved_scopes
          WHERE purpose='factory: mini-sales-policy-split-2026-12-24 MSP1 held'
            AND NOT enabled AND slot_count=8 AND max_spend_microusd=40000)
     OR EXISTS (SELECT FROM public.collection_batches b JOIN public.collection_selected_slots s USING(batch_id)
          WHERE b.scenario_ids->>0='MSP1-s1' AND s.slot>=2)
     OR EXISTS (SELECT FROM public.collection_batches b JOIN public.collection_jobs j USING(batch_id)
          WHERE b.scenario_ids->>0='MSP1-s1' AND j.slot>=2)
  THEN RAISE EXCEPTION '746 opening drift or prior activity'; END IF;

  UPDATE arena_ops.approved_scopes a SET enabled=true FROM pg_temp.eval_1128_windows w
   WHERE a.scope_sha256=w.scope_sha256 AND w.opening AND NOT a.enabled;
  IF (SELECT count(*) FROM arena_ops.approved_scopes a JOIN pg_temp.eval_1128_windows w USING(scope_sha256)
       WHERE a.enabled AND w.opening)<>1
     OR (SELECT count(*) FROM arena_ops.approved_scopes a JOIN pg_temp.eval_1128_windows w USING(scope_sha256)
          WHERE NOT a.enabled AND NOT w.opening)<>1
     OR (SELECT sum(slot_count) FROM pg_temp.eval_1128_windows WHERE opening)<>2
     OR (SELECT sum(max_spend_microusd) FROM pg_temp.eval_1128_windows WHERE opening)<>10000
     OR (SELECT sum(slot_count*((max_spend_microusd/slot_count*13000+9999)/10000))
           FROM pg_temp.eval_1128_windows WHERE opening)<>13000
  THEN RAISE EXCEPTION '746 must enable exactly one canary window'; END IF;
END $release$;
DROP TABLE pg_temp.eval_1128_windows;
COMMIT;
