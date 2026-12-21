-- Poet-26B card 205, base-skill-workflow-astra-low-2026-12-21.
-- Register four exact matched blocks. All eight scopes stay disabled.
-- No selection, dispatch, claim or approval.
BEGIN;
SET LOCAL search_path=pg_catalog;
SET LOCAL lock_timeout='5s';
SET LOCAL statement_timeout='60s';
SELECT pg_advisory_xact_lock(hashtextextended('lab-arena-claim-control',0));
SELECT pg_advisory_xact_lock(hashtextextended('collection_claim:finney:71',0));

CREATE TEMP TABLE eval_1056_acl ON COMMIT DROP AS
 SELECT nspacl,has_schema_privilege('lab_arena_owner','public','CREATE') AS had_create
 FROM pg_namespace WHERE nspname='public';
GRANT CREATE ON SCHEMA public TO lab_arena_owner;

DO $register$
DECLARE
  old_size constant text := ' THEN 20 ELSE 10 END ELSE total NOT IN (72,80,96,160,200,600,800,1240,1520)';
  flash_ids constant text[] := ARRAY[
    'pool-300adb9c520f1b6ba50a4f377939f2aac20e1e440418fc457adaf60387931bff',
    'pool-823c19a64caa4544de5d58283ed1f8285ea3ec3ef74306dc3c5249096046d749',
    'pool-428c599f754c9511bdeca9860ded99fcbac69c3f1b33189b5ab0b89085ea948e',
    'pool-9d8ffe49e4a176beb48521f9048831535c08ec5f4e64a5e4107aed12806e9ae3'];
  i15_id constant text := 'pool-c30cf84a00c16aaa1935ffc8557671f51994cf47bc607e18016230dac1031505';
  nano_ids constant text[] := ARRAY[
    'pool-60e9cdf641831488320db5dec3811d8a136ad73642a17a56bba5c3c920f678ec',
    'pool-63b547d2569d11bd1f55b39096a828eb379c39ee0c953bb2584695a79a17969a',
    'pool-966baccec0f2c77ce80de51e280b534b943b0be8811d10a698a7b483387683bc',
    'pool-0634e7964a7b8aecafa79a9c753f71125f64cd48381968099c44ef6f8f755223'];
  harness constant text := '0c811aa95e6a515f3fbe0f718ee97390d91d47b8';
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
  prior text[];
  predicates text := '';
  predecessor text;
  current_ids text;
  extended text;
  size_after_1040 text;
  size_after_1047 text;
  size_after_1051 text;
  new_size text;
  body text;
  patched text;
  attrs jsonb;
  fn regprocedure;
  expected integer;
  registered integer;
  inventory bigint := 0;
  sized boolean;
BEGIN
  -- Verify the frozen predecessor and the exact Flash, I15 and Nano suffix.
  SELECT pg_get_functiondef('public.collection_verified_generator_bill_v1(uuid)'::regprocedure) INTO body;
  predecessor := substr(body, strpos(body,quote_literal('pool-d7a28778da9dc48513c81f348e2f425706791f7ec3434abf7eb2187410f898d7')), 47303);
  IF encode(sha256(convert_to(predecessor,'UTF8')),'hex') <> 'b8ddbb881a21b1fd5cbc2bd80b42dc6e8a21e3e0a496171eaa8604be88dee346'
  THEN RAISE EXCEPTION 'unexpected 1034 roster predecessor'; END IF;
  prior := string_to_array(replace(predecessor,chr(39),''),',');
  size_after_1040 := replace(old_size,' ELSE 10 END',format(
      ' WHEN b.batch_id=%L THEN 18 WHEN b.batch_id IN (%L,%L) THEN 20 ELSE 10 END',
      flash_ids[2],flash_ids[3],flash_ids[4]));
  size_after_1047 := replace(size_after_1040,' ELSE 10 END',
      format(' WHEN b.batch_id=%L THEN 18 ELSE 10 END',i15_id));
  size_after_1051 := replace(size_after_1047,' ELSE 10 END',format(
      ' WHEN b.batch_id=%L THEN 18 WHEN b.batch_id IN (%L,%L) THEN 20 ELSE 10 END',
      nano_ids[2],nano_ids[3],nano_ids[4]));

  SELECT predecessor||','||string_agg(quote_literal(v),',' ORDER BY i) INTO current_ids
    FROM unnest(ARRAY[flash_ids[1],flash_ids[2],flash_ids[3],flash_ids[4],i15_id,
                      nano_ids[1],nano_ids[2],nano_ids[3],nano_ids[4]]) WITH ORDINALITY AS t(v,i);

  FOR r IN SELECT * FROM (VALUES
    ('pool-dcee2b0be81c20beae92f54cf323ccd292e9f9a0d55bb79cee415bb062864f72','G00330','openai/gpt-6.3-astra','openai',1440000,10,
     ARRAY['55b09e4675ffc9cd0556521b7619a06f8a75101d7b7909d71b08b5f162b9367e',
           '8c2da5130e7cd8c17c3dca4e54a7f949d7900a7aa0bad0cbacc2bd0a6178f619']),
    ('pool-f4fc4ac205cc198de03a367da15a808841aad42f948bb861f91f2ba08b18410f','G01330','openai/gpt-6.3-astra','openai',1440000,18,
     ARRAY['3c91b387a506ad17c69310aca9efe44298bb23300c51fab7b8f1e75afda2eb10',
           '0d8f877cd6cebd177274224e3827ae15311e92d663f648374be11faf02d36fb3']),
    ('pool-bc20ab81f5e5eb8d7b7ee74443ff231811bacc98ea32bd2034ee53dfe497ac37','G02330','openai/gpt-6.3-astra','openai',1440000,20,
     ARRAY['a510e8b7f0230b1e9bcee74cc0d5de1e24ecb888e8944ce120dce705a15d1927',
           '903976dfe81e8fee77bae07ec996019c521628587734b1eb5f26c44559aab8a6']),
    ('pool-919b4a245773c7c22e2f6ab626cbd3a5afc6fa8ce125e3e7c2096d7a50b7fd7a','G03330','openai/gpt-6.3-astra','openai',1440000,20,
     ARRAY['f6a17b85b36d0a189b87ebf0f19ff94286c4ee459f6a1f7d95e680d92509c6d3',
           '24f7046230e8aa28eacfbcd9ba5e22d0af996db0fcd67875463f501de96884ee'])
  ) AS pins(bid,prefix,model,route,cap,slots,scopes) LOOP
    ids := array_append(ids,r.bid);
    bindings := array_append(bindings,concat_ws('|',r.bid,r.prefix,r.model,r.route,r.cap,r.slots,array_to_string(r.scopes,'|')));
    IF r.model<>'openai/gpt-6.3-astra' OR r.route<>'openai'
       OR cardinality(r.scopes)<>2 OR r.prefix !~ '^G0[0-3]330$'
       OR r.slots<>(CASE r.prefix WHEN 'G00330' THEN 10 WHEN 'G01330' THEN 18 ELSE 20 END) THEN
      RAISE EXCEPTION 'invalid GPT-6.3 Astra cohort %',r.prefix;
    END IF;
    IF r.cap<>1440000 OR r.bid=ANY(prior) OR r.bid=ANY(flash_ids) OR r.bid=i15_id OR r.bid=ANY(nano_ids) THEN
      RAISE EXCEPTION 'invalid GPT-6.3 Astra cap or prior batch';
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
    ) THEN RAISE EXCEPTION 'GPT-6.3 Astra roster conflict %',r.prefix; END IF;

    INSERT INTO public.collection_batches
      (batch_id,mode,harness_commit,scenario_ids,models,prices,budgets,experiment_terms_hash)
    VALUES (r.bid,'live',harness,scenarios,models_list,zero_prices,caps,terms)
    ON CONFLICT (batch_id) DO NOTHING;
    IF NOT EXISTS (
      SELECT FROM public.collection_batches b WHERE b.batch_id=r.bid
        AND (b.mode,b.harness_commit,b.scenario_ids,b.models,b.prices,b.budgets,b.experiment_terms_hash)
          = ('live',harness,scenarios,models_list,zero_prices,caps,terms)
    ) THEN RAISE EXCEPTION 'GPT-6.3 Astra batch conflict %',r.prefix; END IF;

    FOR scope IN
      SELECT id AS digest,format('SN71 base-skill GPT-6.3 Astra low %s %s %s, slots %s-%s',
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
      ) THEN RAISE EXCEPTION 'GPT-6.3 Astra scope conflict %',r.prefix; END IF;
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
     OR inventory <> 97920000
     OR (SELECT encode(sha256(convert_to(string_agg(b,',' ORDER BY b COLLATE "C"),'UTF8')),'hex')
           FROM unnest(bindings) b) <> '6dabc60cffaffe707f5e98d939e05650356c95a4d580f2aea6216cfa613fce74'
  THEN RAISE EXCEPTION 'GPT-6.3 Astra registration binding, count or ceiling changed'; END IF;

  IF EXISTS (SELECT FROM public.collection_selected_slots WHERE batch_id = ANY(ids))
     OR EXISTS (SELECT FROM public.collection_jobs WHERE batch_id = ANY(ids))
     OR EXISTS (SELECT FROM arena_ops.priority_audit WHERE scope_sha256 = ANY(digests) AND applied)
  THEN RAISE EXCEPTION 'GPT-6.3 Astra has prior activity'; END IF;

  new_size := replace(size_after_1051,' ELSE 10 END',format(
      ' WHEN b.batch_id=%L THEN 18 WHEN b.batch_id IN (%L,%L) THEN 20 ELSE 10 END',
      ids[2],ids[3],ids[4]));
  SELECT current_ids||','||string_agg(quote_literal(v),',' ORDER BY i) INTO extended
    FROM unnest(ids) WITH ORDINALITY AS t(v,i);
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
    IF cardinality(string_to_array(body,current_ids))<>expected+1
       AND cardinality(string_to_array(body,extended))<>expected+1
    THEN RAISE EXCEPTION 'unexpected Nano 5 roster predecessor in %',fn; END IF;
    sized := fn IN (
      'public.collection_evaluation_job_guard_v1()'::regprocedure,
      'public.collection_consume_evaluation_request_v1(uuid,text,text,text,text,text,text,text,bigint,uuid,text,text,text,text)'::regprocedure);
    IF cardinality(string_to_array(body,extended))=expected+1 THEN
      IF sized THEN
        IF cardinality(string_to_array(body,new_size))<>2
        THEN RAISE EXCEPTION 'unexpected installed GPT-6.3 Astra size check in %',fn; END IF;
        body := replace(body,new_size,'');
      END IF;
      IF EXISTS (SELECT FROM unnest(ids) v WHERE strpos(replace(body,extended,''),v)>0)
      THEN RAISE EXCEPTION 'extra GPT-6.3 Astra predicate in %',fn; END IF;
      CONTINUE;
    END IF;
    IF EXISTS (SELECT FROM unnest(ids) v WHERE strpos(body,v)>0)
    THEN RAISE EXCEPTION 'partial GPT-6.3 Astra predicate in %',fn; END IF;
    patched := replace(body,current_ids,extended);
    IF sized THEN
      IF cardinality(string_to_array(body,size_after_1051))<>2
      THEN RAISE EXCEPTION 'unexpected prior size check in %',fn; END IF;
      patched := replace(patched,size_after_1051,new_size);
    END IF;
    EXECUTE patched;
    IF (SELECT to_jsonb(p)-'prosrc' FROM pg_proc p WHERE p.oid=fn) IS DISTINCT FROM attrs
    THEN RAISE EXCEPTION 'evaluation function privileges changed in %',fn; END IF;
  END LOOP;
  SELECT pg_get_functiondef(p.oid) INTO STRICT body FROM pg_proc p
   WHERE p.oid='public.collection_consume_evaluation_request_v2(uuid,text,text,text,text,text,text,text,bigint,uuid,text,text,text)'::regprocedure;
  IF EXISTS (SELECT FROM unnest(ids) v WHERE strpos(body,v)>0)
  THEN RAISE EXCEPTION 'GPT-6.3 Astra roster leaked into v2 job-row path'; END IF;

  SELECT pg_get_expr(conbin,conrelid) INTO STRICT body FROM pg_constraint
   WHERE conrelid='public.collection_jobs'::regclass
     AND conname='collection_synthetic_key_scope' AND contype='c';
  SELECT count(*) INTO registered FROM unnest(ids) v WHERE strpos(body,v)>0;
  IF registered NOT IN (0,4)
     OR EXISTS (SELECT FROM unnest(prior) v WHERE strpos(body,v)=0)
     OR EXISTS (SELECT FROM unnest(ARRAY[flash_ids[1],flash_ids[2],flash_ids[3],flash_ids[4],i15_id]) v
                 WHERE strpos(body,v)=0)
     OR EXISTS (SELECT FROM unnest(nano_ids) v WHERE strpos(body,v)=0)
  THEN RAISE EXCEPTION 'unexpected GPT-6.3 Astra synthetic-key predecessor'; END IF;
  IF registered=0 THEN
    ALTER TABLE public.collection_jobs DROP CONSTRAINT collection_synthetic_key_scope;
    EXECUTE format('ALTER TABLE public.collection_jobs ADD CONSTRAINT collection_synthetic_key_scope CHECK ((%s)%s) NOT VALID',
                   body,predicates);
  END IF;
END $register$;

DO $restore_acl$
DECLARE state record;
BEGIN
 SELECT * INTO STRICT state FROM eval_1056_acl;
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
