-- Poet 754 (partner-binding-2026-12-25). Register 25 private rosters.
-- Enable only slots 0 and 1 of ZA00, ZB00, ZC00, ZD00 and ZG00 for operator selection.
BEGIN;
SET LOCAL search_path=pg_catalog;
SET LOCAL lock_timeout='5s';
SET LOCAL statement_timeout='60s';
SELECT pg_advisory_xact_lock(hashtextextended('lab-arena-claim-control',0));
SELECT pg_advisory_xact_lock(hashtextextended('collection_refill:finney:71',0));
SELECT pg_advisory_xact_lock(hashtextextended('collection_claim:finney:71',0));

CREATE TEMP TABLE eval_1133_acl ON COMMIT DROP AS
 SELECT nspacl,has_schema_privilege('lab_arena_owner','public','CREATE') AS had_create
 FROM pg_namespace WHERE nspname='public';
GRANT CREATE ON SCHEMA public TO lab_arena_owner;

CREATE TEMP TABLE eval_1133_windows (
  scope_sha256 text PRIMARY KEY CHECK(scope_sha256 ~ '^[0-9a-f]{64}$'),
  batch_id text NOT NULL, purpose text NOT NULL, slot_count integer NOT NULL,
  max_spend_microusd bigint NOT NULL, opening boolean NOT NULL,
  UNIQUE(batch_id,slot_count)
) ON COMMIT PRESERVE ROWS;

DO $register$
DECLARE
  source_commit constant text := 'f3ad60ffe6488da42748ca80fc784cd3cb4cffd0';
  terms constant text := 'sha256:1655fcba4ba721aa1559c073e1430853450b1771ebf2dea7c74c5a74c4768df1';
  mini constant text := 'thinkingmachines/inkling-2-mini';
  glimmer constant text := 'meta/muse-glimmer-1.5';
  model_id text; route_id text; slot_cap bigint;
  caps jsonb; routes jsonb; zero_prices jsonb;
  mini_suffix text;
  -- Insert before 1121's final roster. Preserve all other approvals.
  last_pin constant text := quote_literal('pool-cb457c8d89772280eab9f0ba5cba098e49311a2e4903a986f429dfa55715161d');
  mini_gate constant text := format('(p_model=%L AND p_route=%L AND j.batch_id NOT IN (',mini,'primeintellect/flex');
  raw bytea; doc jsonb; r record; fn regprocedure; expected integer; registered integer;
  names text[] := '{}'; suffix text; scenarios jsonb; models_list jsonb;
  sizes text := ''; depths text := ''; predicates text := '';
  body text; attrs jsonb; patched text; anchor text; revised text;
  before_size constant text := ' WHEN b.batch_id='||last_pin||' THEN total<>20';
  before_depth constant text := ' WHEN b.batch_id='||last_pin||' THEN 1';
BEGIN
  SELECT decode(wire_hex,'hex') INTO STRICT raw FROM pg_temp.wording_review;
  IF encode(sha256(raw),'hex') IS DISTINCT FROM 'd14fc95f72b174aef096091634780ed49212658b5709b341d2f8f28964a09d98'
  THEN RAISE EXCEPTION 'partner binding review digest mismatch'; END IF;
  doc := convert_from(raw,'UTF8')::jsonb;
  IF doc->>'card' IS DISTINCT FROM 'partner-binding-2026-12-25'
     OR doc->>'status' IS DISTINCT FROM 'review_only'
     OR jsonb_array_length(doc->'batches') IS DISTINCT FROM 25
  THEN RAISE EXCEPTION 'partner binding unexpected review'; END IF;
  IF NOT EXISTS (SELECT FROM public.collection_selected_slots)
     OR NOT EXISTS (SELECT FROM pg_proc p
       WHERE p.oid='arena_ops.prioritize_registered_draws(text,boolean)'::regprocedure
       AND encode(sha256(convert_to(p.prosrc,'UTF8')),'hex')='b6ed7e317025b210df07acc94c44ffdd52d2e2d29a00906c808a983ca48dd936')
  THEN RAISE EXCEPTION 'partner binding requires existing selections and spare priority 1122'; END IF;

  IF (SELECT count(*) FROM arena_ops.approved_scopes
       WHERE purpose LIKE 'Withheld facts (base-skill-withheld-facts-2026-12-19) %')<>2
     OR (SELECT count(*) FROM arena_ops.approved_scopes
       WHERE purpose LIKE 'Email 750 (email-regeneration-2026-12-24) %')<>40
     OR (SELECT count(*) FROM arena_ops.approved_scopes
       WHERE purpose LIKE 'factory: mini-sales-source-check-2026-12-24 %')<>2
     OR (SELECT count(*) FROM arena_ops.approved_scopes
       WHERE purpose LIKE 'factory: mini-sales-policy-split-2026-12-24 %')<>2
     OR (SELECT count(*) FROM arena_ops.approved_scopes
       WHERE purpose LIKE 'Promise proof (promise-proof-2026-12-24) %')<>78
     OR (SELECT count(*) FROM arena_ops.approved_scopes
       WHERE purpose LIKE 'factory: mini-factory-wording-2026-12-23 %')<>8
  THEN RAISE EXCEPTION 'partner binding missing predecessor inventory'; END IF;

  FOR r IN
    SELECT v.*,line.i FROM jsonb_array_elements(doc->'batches') WITH ORDINALITY AS line(item,i)
    CROSS JOIN LATERAL jsonb_to_record(item) AS v(
      batch text,prefix text,model text,route text,repeat integer,canary jsonb,held jsonb)
    ORDER BY line.i
  LOOP
    model_id := CASE WHEN r.i%5=0 THEN glimmer ELSE mini END;
    route_id := CASE WHEN r.i%5=0 THEN 'deepinfra/fp4' ELSE 'primeintellect/flex' END;
    slot_cap := CASE WHEN r.i%5=0 THEN 13250 ELSE 1750 END;
    caps := jsonb_build_object(model_id,slot_cap);
    routes := jsonb_build_object(model_id,route_id);
    zero_prices := jsonb_build_object(model_id,0);
    IF r.batch IS NULL OR r.batch !~ '^pool-[0-9a-f]{64}$'
       OR (r.prefix,r.model,r.route,r.repeat) IS DISTINCT FROM (
           'Z'||substr('ABCDG',((r.i-1)%5+1)::int,1)||lpad(((r.i-1)/5)::text,2,'0'),model_id,route_id,1)
    THEN RAISE EXCEPTION 'partner binding invalid block %',r.i; END IF;
    INSERT INTO pg_temp.eval_1133_windows
      SELECT w.x->>'scope_sha256',r.batch,format('Partner binding (partner-binding-2026-12-25) %s %s',r.prefix,w.part),
             w.n,slot_cap*w.n,r.i<=5 AND w.first_slot=0
      FROM (VALUES (r.canary,'canary',0,2),(r.held,'held',2,18)) AS w(x,part,first_slot,n)
      WHERE w.x @> jsonb_build_object('start',w.first_slot,'stop',w.first_slot+w.n,
                                      'slot_count',w.n,'max_spend_microusd',slot_cap*w.n);
    names := array_append(names,r.batch);
    SELECT jsonb_agg(r.prefix||'-s'||i::text ORDER BY i),jsonb_agg(model_id ORDER BY i)
      INTO scenarios,models_list FROM generate_series(1,20) AS slots(i);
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
    ) THEN RAISE EXCEPTION 'partner binding native roster differs for %',r.prefix; END IF;

    sizes := sizes || format(' WHEN b.batch_id=%L THEN total<>20',r.batch);
    depths := depths || format(' WHEN b.batch_id=%L THEN 1',r.batch);
    predicates := predicates || format($check$
      OR (batch_id=%L AND slot BETWEEN 0 AND 19 AND model=%L AND mode='live' AND attempt=1
          AND scenario_id=%L||(slot+1)::text AND budget_microusd=%s
          AND deepline_key_id IS NULL AND reward_rate_bps IS NOT DISTINCT FROM 13000)$check$,
          r.batch,model_id,r.prefix||'-s',slot_cap);
  END LOOP;

  IF cardinality(names)<>25 OR (SELECT count(DISTINCT v) FROM unnest(names) v)<>25
     OR (SELECT count(*) FROM pg_temp.eval_1133_windows)<>50
     OR (SELECT sum(slot_count) FROM pg_temp.eval_1133_windows)<>500
     OR (SELECT sum(max_spend_microusd) FROM pg_temp.eval_1133_windows)<>2025000
     OR (SELECT sum(slot_count*((max_spend_microusd/slot_count*13000+9999)/10000))
           FROM pg_temp.eval_1133_windows)<>2632500
     OR EXISTS (SELECT FROM public.collection_selected_slots WHERE batch_id=ANY(names))
     OR EXISTS (SELECT FROM public.collection_jobs WHERE batch_id=ANY(names))
     OR EXISTS (SELECT FROM public.collection_standing_route_slots
                 WHERE source_batch=ANY(names) OR successor_batch=ANY(names))
     OR EXISTS (SELECT FROM arena_ops.priority_audit JOIN pg_temp.eval_1133_windows USING(scope_sha256))
  THEN RAISE EXCEPTION 'partner binding inventory or prior activity differs'; END IF;

  -- Refuse a second registration of the same scenario prefix under another manifest.
  IF EXISTS (SELECT FROM public.collection_batches b WHERE b.batch_id<>ALL(names)
              AND (b.scenario_ids->>0) ~ '^Z[ABCDG]0[0-4]-s1$')
  THEN RAISE EXCEPTION 'partner binding conflicting scenario identity'; END IF;

  INSERT INTO arena_ops.approved_scopes(scope_sha256,purpose,slot_count,max_spend_microusd,enabled)
    SELECT scope_sha256,purpose,slot_count,max_spend_microusd,false FROM pg_temp.eval_1133_windows
    ON CONFLICT (scope_sha256) DO NOTHING;
  IF EXISTS (
    SELECT FROM pg_temp.eval_1133_windows w LEFT JOIN arena_ops.approved_scopes a USING(scope_sha256)
     WHERE (a.purpose,a.slot_count,a.max_spend_microusd)
           IS DISTINCT FROM (w.purpose,w.slot_count,w.max_spend_microusd)
        OR (a.enabled AND NOT w.opening)
  ) OR (SELECT count(*) FROM arena_ops.approved_scopes WHERE purpose LIKE 'Partner binding (partner-binding-2026-12-25) %')<>50
    OR (SELECT count(*) FROM arena_ops.approved_scopes a JOIN pg_temp.eval_1133_windows w USING(scope_sha256)
         WHERE a.enabled) NOT IN (0,5)
  THEN RAISE EXCEPTION 'partner binding scope conflict'; END IF;

  SELECT string_agg(quote_literal(v),',' ORDER BY i) INTO suffix
    FROM unnest(names) WITH ORDINALITY AS t(v,i);
  -- Mini's general route shares its provider with ICP. Only Mini batches need the exclusion.
  SELECT string_agg(quote_literal(v),',' ORDER BY i) INTO mini_suffix
    FROM unnest(names) WITH ORDINALITY AS t(v,i) WHERE i%5<>0;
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

    -- Add only these roster literals. Preserve the existing guards and all
    -- procedure attributes, including the security definer and execute ACL.
    IF fn IN ('public.collection_evaluation_job_guard_v1()'::regprocedure,
      'public.collection_consume_evaluation_request_v1(uuid,text,text,text,text,text,text,text,bigint,uuid,text,text,text,text)'::regprocedure)
    THEN
      anchor := before_size;
      revised := sizes||before_size;
      patched := CASE WHEN strpos(body,revised)>0 THEN body ELSE replace(body,anchor,revised) END;
      IF cardinality(string_to_array(patched,revised))<>2
      THEN RAISE EXCEPTION 'partner binding unexpected size guard'; END IF;
      IF expected=2 THEN
        anchor := before_depth||' ';
        revised := depths||anchor;
        IF strpos(patched,revised)=0 THEN patched := replace(patched,anchor,revised); END IF;
        IF cardinality(string_to_array(patched,revised))<>2
        THEN RAISE EXCEPTION 'partner binding unexpected depth guard'; END IF;
      END IF;
    ELSE
      IF fn='public.collection_dispatch_vault_reservation_v1(uuid,text,text,text,text,text,text,text,bigint,uuid)'::regprocedure THEN
        anchor := mini_gate;
        revised := mini_gate||mini_suffix||',';
      ELSE
        anchor := last_pin;
        revised := suffix||','||last_pin;
      END IF;
      IF cardinality(string_to_array(body,anchor))<>expected+1
      THEN RAISE EXCEPTION 'partner binding admission predecessor differs in %',fn; END IF;
      IF strpos(body,revised)>0 THEN patched:=body;
      ELSE patched:=replace(body,anchor,revised); END IF;
      IF cardinality(string_to_array(patched,revised))<>expected+1
      THEN RAISE EXCEPTION 'partner binding partial admission in %',fn; END IF;
    END IF;
    IF EXISTS (
      SELECT FROM unnest(names) WITH ORDINALITY t(v,i)
       WHERE cardinality(string_to_array(patched,v))<>1+CASE
                WHEN anchor=mini_gate AND i%5=0 THEN 0 ELSE expected END
          OR (patched<>body AND strpos(body,v)>0)
    )
    THEN RAISE EXCEPTION 'partner binding partial or duplicate roster in %',fn; END IF;
    IF patched<>body THEN EXECUTE patched; END IF;
    IF (SELECT to_jsonb(p)-'prosrc' FROM pg_proc p WHERE p.oid=fn) IS DISTINCT FROM attrs
       OR pg_get_functiondef(fn) IS DISTINCT FROM patched
    THEN RAISE EXCEPTION 'partner binding evaluation function attributes changed in %',fn; END IF;
  END LOOP;

  IF EXISTS (SELECT FROM unnest(names) v WHERE strpos(pg_get_functiondef(
     'public.collection_consume_evaluation_request_v2(uuid,text,text,text,text,text,text,text,bigint,uuid,text,text,text)'::regprocedure),v)>0)
  THEN RAISE EXCEPTION 'partner binding unexpected v2 admission'; END IF;

  SELECT pg_get_expr(conbin,conrelid) INTO STRICT body FROM pg_constraint
   WHERE conrelid='public.collection_jobs'::regclass
     AND conname='collection_synthetic_key_scope' AND contype='c';
  SELECT count(*) INTO registered FROM unnest(names) v WHERE strpos(body,v)>0;
  IF registered NOT IN (0,cardinality(names))
  THEN RAISE EXCEPTION 'partial partner binding synthetic-key registration'; END IF;
  IF registered=0 THEN
    ALTER TABLE public.collection_jobs DROP CONSTRAINT collection_synthetic_key_scope;
    EXECUTE format('ALTER TABLE public.collection_jobs ADD CONSTRAINT collection_synthetic_key_scope CHECK ((%s)%s) NOT VALID',
                   body,predicates);
  END IF;
  SELECT pg_get_expr(conbin,conrelid) INTO STRICT body FROM pg_constraint
   WHERE conrelid='public.collection_jobs'::regclass
     AND conname='collection_synthetic_key_scope' AND contype='c';
  IF EXISTS (SELECT FROM unnest(names) v WHERE cardinality(string_to_array(body,v))<>2)
  THEN RAISE EXCEPTION 'partner binding synthetic-key registration is partial or duplicated'; END IF;
END $register$;

DO $restore_acl$
DECLARE state record;
BEGIN
 SELECT * INTO STRICT state FROM eval_1133_acl;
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
  SELECT array_agg(DISTINCT batch_id) INTO batches FROM pg_temp.eval_1133_windows;
  PERFORM 1 FROM arena_ops.approved_scopes a JOIN pg_temp.eval_1133_windows w USING(scope_sha256)
    ORDER BY a.scope_sha256 FOR UPDATE OF a;
  IF NOT EXISTS (SELECT FROM pg_constraint WHERE conrelid='public.collection_jobs'::regclass
                  AND conname='collection_synthetic_key_scope' AND contype='c' AND convalidated)
     OR NOT EXISTS (SELECT FROM public.collection_selected_slots)
     OR EXISTS (SELECT FROM public.collection_selected_slots WHERE batch_id=ANY(batches))
     OR EXISTS (SELECT FROM public.collection_jobs WHERE batch_id=ANY(batches))
     OR EXISTS (SELECT FROM public.collection_standing_route_slots
                 WHERE source_batch=ANY(batches) OR successor_batch=ANY(batches))
     OR EXISTS (SELECT FROM arena_ops.priority_audit JOIN pg_temp.eval_1133_windows USING(scope_sha256))
     OR (SELECT count(*) FROM public.collection_evaluation_rosters JOIN public.collection_batches USING(batch_id)
          WHERE batch_id=ANY(batches))<>25
     OR (SELECT count(*) FROM arena_ops.approved_scopes WHERE purpose LIKE 'Partner binding (partner-binding-2026-12-25) %')<>50
     OR (SELECT count(*) FROM arena_ops.approved_scopes a JOIN pg_temp.eval_1133_windows w USING(scope_sha256)
          WHERE a.enabled) NOT IN (0,5)
     OR EXISTS (
       SELECT FROM pg_temp.eval_1133_windows w LEFT JOIN arena_ops.approved_scopes a USING(scope_sha256)
        WHERE (a.purpose,a.slot_count,a.max_spend_microusd)
              IS DISTINCT FROM (w.purpose,w.slot_count,w.max_spend_microusd)
           OR (a.enabled AND NOT w.opening)
     )
  THEN RAISE EXCEPTION 'partner binding opening drift or prior activity'; END IF;

  UPDATE arena_ops.approved_scopes a SET enabled=true FROM pg_temp.eval_1133_windows w
   WHERE a.scope_sha256=w.scope_sha256 AND w.opening AND NOT a.enabled;
  IF (SELECT count(*) FROM arena_ops.approved_scopes a JOIN pg_temp.eval_1133_windows w USING(scope_sha256)
       WHERE a.enabled AND w.opening)<>5
     OR (SELECT count(*) FROM arena_ops.approved_scopes a JOIN pg_temp.eval_1133_windows w USING(scope_sha256)
          WHERE NOT a.enabled AND NOT w.opening)<>45
     OR (SELECT sum(slot_count) FROM pg_temp.eval_1133_windows WHERE opening)<>10
     OR (SELECT sum(max_spend_microusd) FROM pg_temp.eval_1133_windows WHERE opening)<>40500
     OR (SELECT sum(slot_count*((max_spend_microusd/slot_count*13000+9999)/10000))
           FROM pg_temp.eval_1133_windows WHERE opening)<>52650
  THEN RAISE EXCEPTION 'partner binding must enable only the five first canary windows'; END IF;
END $release$;
DROP TABLE pg_temp.eval_1133_windows;
COMMIT;
