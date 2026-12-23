-- Poet-26B base-skill-workflow-mistral-5-flash-2026-12-20.
-- Register the 10 shared starters, 18 additional starters and two scored blocks.
-- All eight scopes stay disabled. No selection, dispatch, claim or approval.
BEGIN;
SET LOCAL search_path=pg_catalog;
SET LOCAL lock_timeout='5s';
SET LOCAL statement_timeout='60s';
SELECT pg_advisory_xact_lock(hashtextextended('lab-arena-claim-control',0));
SELECT pg_advisory_xact_lock(hashtextextended('collection_claim:finney:71',0));

CREATE TEMP TABLE eval_1040_acl ON COMMIT DROP AS
 SELECT nspacl,has_schema_privilege('lab_arena_owner','public','CREATE') AS had_create
 FROM pg_namespace WHERE nspname='public';
GRANT CREATE ON SCHEMA public TO lab_arena_owner;

DO $register$
DECLARE
  old_size constant text := ' THEN 20 ELSE 10 END ELSE total NOT IN (72,80,96,160,200,600,800,1240,1520)';
  new_size text;
  sized boolean;
  patched text;
  prior text[];
  harness constant text := '9f3206401fc7b8b9fbc7b36252556dc762637755';
  terms constant text := 'sha256:1655fcba4ba721aa1559c073e1430853450b1771ebf2dea7c74c5a74c4768df1';
  r record;
  scope record;
  scenarios jsonb;
  models_list jsonb;
  routes jsonb;
  caps jsonb;
  zero_prices jsonb;
  ids text[] := '{}';
  digests text[] := '{}';
  bindings text[] := '{}';
  predicates text := '';
  predecessor text;
  extended text;
  body text;
  attrs jsonb;
  f regprocedure;
  expected integer;
  registered integer;
  inventory bigint := 0;
BEGIN
  -- Verify the full ordered 1034 list byte for byte without duplicating 657 literals.
  SELECT pg_get_functiondef('public.collection_verified_generator_bill_v1(uuid)'::regprocedure) INTO body;
  predecessor := substr(body, strpos(body,quote_literal('pool-d7a28778da9dc48513c81f348e2f425706791f7ec3434abf7eb2187410f898d7')), 47303);
  IF encode(sha256(convert_to(predecessor,'UTF8')),'hex') <> 'b8ddbb881a21b1fd5cbc2bd80b42dc6e8a21e3e0a496171eaa8604be88dee346'
  THEN RAISE EXCEPTION 'unexpected 1034 roster predecessor'; END IF;
  prior := string_to_array(replace(predecessor,chr(39),''),',');
  FOR r IN SELECT * FROM (VALUES
    ('pool-300adb9c520f1b6ba50a4f377939f2aac20e1e440418fc457adaf60387931bff','F00328','mistralai/mistral-5-flash','mistral/zdr',12000,10,
     ARRAY['da7ec4064e399a0b306e837e7bcbc27e3500f4258822e703dc0b240d83bc584a',
           'ff3ef3e8b3810a1c645788c32d59539832d9b604437930673797239acab391f5']),
    ('pool-823c19a64caa4544de5d58283ed1f8285ea3ec3ef74306dc3c5249096046d749','F01328','mistralai/mistral-5-flash','mistral/zdr',12000,18,
     ARRAY['5af4f51d6e055cca7a9a1aa8a3350fc77603cf2c95b55151a3e4c7ee49fcec95',
           'ecaf6586fabb0cfe6757f09f2958405892835e62f490735a5640c4a8b07833cd']),
    ('pool-428c599f754c9511bdeca9860ded99fcbac69c3f1b33189b5ab0b89085ea948e','F02328','mistralai/mistral-5-flash','mistral/zdr',12000,20,
     ARRAY['72385d22f58121c7da2cd0679047cb8471e09143a2fda253f44a082f4aafcf35',
           '157a56faae82953fcf70482eb4f7bb4d1c9fcb5f48f18cdd03cc36f8f20f2030']),
    ('pool-9d8ffe49e4a176beb48521f9048831535c08ec5f4e64a5e4107aed12806e9ae3','F03328','mistralai/mistral-5-flash','mistral/zdr',12000,20,
     ARRAY['27052a26decc350f43a89ec00bd01163c5a5f2f142d4d8a056868d79a4ad18d2',
           '56bb95b295d4d4aadd0422ab6d44dc603b296af3de62f867bde427f63713188c'])
  ) AS pins(bid,prefix,model,route,cap,slots,scopes) LOOP
    ids := array_append(ids,r.bid);
    bindings := array_append(bindings,concat_ws('|',r.bid,r.prefix,r.model,r.route,r.cap,r.slots,array_to_string(r.scopes,'|')));
    IF r.model<>'mistralai/mistral-5-flash' OR r.route<>'mistral/zdr'
       OR cardinality(r.scopes)<>2 OR r.prefix !~ '^F0[0-3]328$'
       OR r.slots<>(CASE r.prefix WHEN 'F00328' THEN 10 WHEN 'F01328' THEN 18 ELSE 20 END) THEN
      RAISE EXCEPTION 'invalid Mistral 5 Flash group %',r.prefix;
    END IF;
    IF r.cap<>12000 OR r.bid=ANY(prior) THEN
      RAISE EXCEPTION 'invalid Mistral 5 Flash cap or prior batch';
    END IF;
    inventory := inventory + r.slots*r.cap;
    SELECT jsonb_agg(format('%s-s%s',r.prefix,i) ORDER BY i),jsonb_agg(r.model ORDER BY i)
      INTO scenarios,models_list FROM generate_series(1,r.slots) AS slots(i);
    routes := jsonb_build_object(r.model,r.route);
    caps := jsonb_build_object(r.model,r.cap);
    zero_prices := jsonb_build_object(r.model,0);
    INSERT INTO public.collection_evaluation_rosters
      (batch_id,namespace,purpose,route_map,slot_caps,canary_slots,max_unique_requests)
    VALUES (r.bid,'evaluation','evaluation_chat_v1',routes,caps,ARRAY[0,1],64)
    ON CONFLICT (batch_id) DO NOTHING;
    IF NOT EXISTS (
      SELECT FROM public.collection_evaluation_rosters e WHERE e.batch_id=r.bid
        AND (e.namespace,e.purpose,e.route_map,e.slot_caps,e.canary_slots,e.max_unique_requests)
          = ('evaluation','evaluation_chat_v1',routes,caps,ARRAY[0,1],64)
    ) THEN RAISE EXCEPTION 'Mistral 5 Flash roster conflict %',r.prefix; END IF;

    INSERT INTO public.collection_batches
      (batch_id,mode,harness_commit,scenario_ids,models,prices,budgets,experiment_terms_hash)
    VALUES (r.bid,'live',harness,scenarios,models_list,zero_prices,caps,terms)
    ON CONFLICT (batch_id) DO NOTHING;
    IF NOT EXISTS (
      SELECT FROM public.collection_batches b WHERE b.batch_id=r.bid
        AND (b.mode,b.harness_commit,b.scenario_ids,b.models,b.prices,b.budgets,b.experiment_terms_hash)
          = ('live',harness,scenarios,models_list,zero_prices,caps,terms)
    ) THEN RAISE EXCEPTION 'Mistral 5 Flash batch conflict %',r.prefix; END IF;

    FOR scope IN
      SELECT id AS digest,format('SN71 base-skill Mistral 5 Flash %s %s %s, slots %s-%s',
               r.prefix,substr(r.bid,6,8),CASE WHEN i=1 THEN 'canary' ELSE 'remainder' END,
               first_slot,first_slot+n-1) AS description,n
      FROM unnest(r.scopes) WITH ORDINALITY AS candidate(id,i)
      CROSS JOIN LATERAL (SELECT CASE WHEN i=1 THEN 0 ELSE 2 END AS first_slot) a
      CROSS JOIN LATERAL (SELECT CASE WHEN i=1 THEN 2 ELSE r.slots-2 END AS n) b
    LOOP
      digests := array_append(digests,scope.digest);
      INSERT INTO arena_ops.approved_scopes(scope_sha256,purpose,slot_count,max_spend_microusd,enabled)
      VALUES (scope.digest,scope.description,scope.n,r.cap*scope.n,false)
      ON CONFLICT (scope_sha256) DO NOTHING;
      IF NOT EXISTS (
        SELECT FROM arena_ops.approved_scopes a WHERE NOT a.enabled AND a.scope_sha256=scope.digest
          AND (a.purpose,a.slot_count,a.max_spend_microusd)=(scope.description,scope.n,r.cap*scope.n)
      ) THEN RAISE EXCEPTION 'Mistral 5 Flash scope conflict %',r.prefix; END IF;
    END LOOP;

    predicates := predicates || format($check$
        OR (batch_id=%L AND mode='live' AND slot BETWEEN 0 AND %s AND attempt=1
            AND scenario_id=%L||(slot+1)::text AND model=%L
            AND budget_microusd=%s AND deepline_key_id IS NULL
            AND reward_rate_bps IS NOT DISTINCT FROM 13000)$check$,
        r.bid,r.slots-1,r.prefix||'-s',r.model,r.cap);
  END LOOP;
  IF (SELECT count(DISTINCT v) FROM unnest(ids) v) <> 4
     OR (SELECT count(DISTINCT v) FROM unnest(digests) v) <> 8
     OR inventory <> 816000
     OR (SELECT encode(sha256(convert_to(string_agg(b,',' ORDER BY b COLLATE "C"),'UTF8')),'hex')
           FROM unnest(bindings) b) <> 'c04905444940c9a3681fffcb0a5fe6de2d2d90938c0c276d748eeea900df5237'
  THEN RAISE EXCEPTION 'Mistral 5 Flash registration binding, count or ceiling changed'; END IF;

  -- Block registration even when prior work is no longer present in the selection table.
  IF EXISTS (SELECT FROM public.collection_selected_slots WHERE batch_id = ANY(ids))
     OR EXISTS (SELECT FROM public.collection_jobs WHERE batch_id = ANY(ids))
     OR EXISTS (SELECT FROM arena_ops.priority_audit WHERE scope_sha256 = ANY(digests) AND applied)
  THEN RAISE EXCEPTION 'Mistral 5 Flash has prior activity'; END IF;

  -- Keep ten as the default. Only three new batches need a different size.
  new_size := replace(old_size,' ELSE 10 END',format(
      ' WHEN b.batch_id=%L THEN 18 WHEN b.batch_id IN (%L,%L) THEN 20 ELSE 10 END',
      ids[2],ids[3],ids[4]));
  SELECT predecessor||','||string_agg(quote_literal(v),',' ORDER BY i) INTO extended
    FROM unnest(ids) WITH ORDINALITY AS t(v,i);
  FOR f,expected IN SELECT * FROM (VALUES
    ('public.collection_governed_claim_v1(uuid,text,text,text,text,jsonb,jsonb,jsonb,jsonb,text,text,bigint,jsonb)'::regprocedure,1),
    ('public.collection_verified_generator_bill_v1(uuid)'::regprocedure,1),
    ('public.collection_reward_job_guard_v1()'::regprocedure,2),
    ('public.collection_evaluation_release_v1(text)'::regprocedure,2),
    ('public.collection_held_evaluation_draws_v1()'::regprocedure,1),
    ('public.collection_evaluation_job_guard_v1()'::regprocedure,1),
    ('public.collection_consume_evaluation_request_v1(uuid,text,text,text,text,text,text,text,bigint,uuid,text,text,text,text)'::regprocedure,2)
  ) AS target(fn,n) LOOP
    SELECT pg_get_functiondef(p.oid),to_jsonb(p)-'prosrc' INTO STRICT body,attrs
      FROM pg_proc p WHERE p.oid=f AND p.proowner='lab_arena_owner'::regrole;
    IF cardinality(string_to_array(body,predecessor))<>expected+1
    THEN RAISE EXCEPTION 'unexpected 1034 predecessor in %',f; END IF;
    sized := f IN (
      'public.collection_evaluation_job_guard_v1()'::regprocedure,
      'public.collection_consume_evaluation_request_v1(uuid,text,text,text,text,text,text,text,bigint,uuid,text,text,text,text)'::regprocedure);
    IF cardinality(string_to_array(body,extended))=expected+1 THEN
      IF sized THEN
        IF cardinality(string_to_array(body,new_size))<>2
        THEN RAISE EXCEPTION 'unexpected installed size check in %',f; END IF;
        body := replace(body,new_size,old_size);
      END IF;
      IF EXISTS (SELECT FROM unnest(ids) v WHERE strpos(replace(body,extended,''),v)>0)
      THEN RAISE EXCEPTION 'extra Mistral 5 Flash predicate in %',f; END IF;
      CONTINUE;
    END IF;
    IF EXISTS (SELECT FROM unnest(ids) v WHERE strpos(body,v)>0)
    THEN RAISE EXCEPTION 'partial Mistral 5 Flash predicate in %',f; END IF;
    patched := replace(body,predecessor,extended);
    IF sized THEN
      IF cardinality(string_to_array(body,old_size))<>2
      THEN RAISE EXCEPTION 'unexpected prior size check in %',f; END IF;
      patched := replace(patched,old_size,new_size);
    END IF;
    EXECUTE patched;
    IF (SELECT to_jsonb(p)-'prosrc' FROM pg_proc p WHERE p.oid=f) IS DISTINCT FROM attrs
    THEN RAISE EXCEPTION 'evaluation function privileges changed in %',f; END IF;
  END LOOP;
  SELECT pg_get_functiondef(p.oid) INTO STRICT body FROM pg_proc p
   WHERE p.oid='public.collection_consume_evaluation_request_v2(uuid,text,text,text,text,text,text,text,bigint,uuid,text,text,text)'::regprocedure;
  IF EXISTS (SELECT FROM unnest(ids) v WHERE strpos(body,v)>0)
  THEN RAISE EXCEPTION 'Mistral 5 Flash roster leaked into v2 job-row path'; END IF;

  SELECT pg_get_expr(conbin,conrelid) INTO STRICT body FROM pg_constraint
   WHERE conrelid='public.collection_jobs'::regclass
     AND conname='collection_synthetic_key_scope' AND contype='c';
  SELECT count(*) INTO registered FROM unnest(ids) v WHERE strpos(body,v)>0;
  IF registered NOT IN (0,4) OR EXISTS (SELECT FROM unnest(prior) v WHERE strpos(body,v)=0)
  THEN RAISE EXCEPTION 'unexpected Mistral 5 Flash synthetic-key predecessor'; END IF;
  IF registered=0 THEN
    ALTER TABLE public.collection_jobs DROP CONSTRAINT collection_synthetic_key_scope;
    EXECUTE format('ALTER TABLE public.collection_jobs ADD CONSTRAINT collection_synthetic_key_scope CHECK ((%s)%s) NOT VALID',
                   body,predicates);
  END IF;
END $register$;

DO $restore_acl$
DECLARE state record;
BEGIN
 SELECT * INTO STRICT state FROM eval_1040_acl;
 IF NOT state.had_create THEN REVOKE CREATE ON SCHEMA public FROM lab_arena_owner; END IF;
 IF (SELECT nspacl FROM pg_namespace WHERE nspname='public') IS DISTINCT FROM state.nspacl THEN
   RAISE EXCEPTION 'public schema privileges changed';
 END IF;
END $restore_acl$;
NOTIFY pgrst,'reload schema';
COMMIT;
-- Avoid holding an access-exclusive lock during the existing-row scan.
-- Offer installation and queue selection require successful validation.
ALTER TABLE public.collection_jobs VALIDATE CONSTRAINT collection_synthetic_key_scope;
