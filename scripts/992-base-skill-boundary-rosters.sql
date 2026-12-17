-- Frozen boundary workflow comparison. Registration only:
-- each canary and each remainder needs its own signed queue selection.
BEGIN;
SET LOCAL search_path=pg_catalog;
SET LOCAL lock_timeout='5s';
SET LOCAL statement_timeout='60s';
SELECT pg_advisory_xact_lock(hashtextextended('lab-arena-claim-control',0));
SELECT pg_advisory_xact_lock(hashtextextended('collection_claim:finney:71',0));

CREATE TEMP TABLE eval_992_acl ON COMMIT DROP AS
 SELECT nspacl,has_schema_privilege('lab_arena_owner','public','CREATE') AS had_create
 FROM pg_namespace WHERE nspname='public';
GRANT CREATE ON SCHEMA public TO lab_arena_owner;

DO $register$
DECLARE
  prior_a constant text := 'pool-5b74bad92ed32e68a438d091a6d503b445b5f2f6b54c0da62e9cc1ca5203641c';
  prior_b constant text := 'pool-9ab6d22e6430cd5a16ef6163479ab7bede151f1bc17e8a02864bcc849e50563b';
  harness constant text := '2edf7f93afb4623836780c2bd195723611b08fec';
  terms constant text := 'sha256:1655fcba4ba721aa1559c073e1430853450b1771ebf2dea7c74c5a74c4768df1';
  r record;
  scope record;
  scenarios jsonb;
  models_list jsonb;
  routes jsonb;
  caps jsonb;
  zero_prices jsonb;
  ids text[] := '{}';
  mini_ids text[] := '{}';
  digests text[] := '{}';
  predicates text := '';
  predecessor text;
  extended text;
  body text;
  attrs jsonb;
  f regprocedure;
  expected integer;
  dispatch constant regprocedure :=
    'public.collection_dispatch_vault_reservation_v1(uuid,text,text,text,text,text,text,text,bigint,uuid)'::regprocedure;
  registered integer;
  ceiling bigint := 0;
BEGIN
  FOR r IN SELECT * FROM (VALUES
    ('pool-2ee5324005ba9aa39d890b738a1b020226d575fa10745336875b09ff035ac303','FW097','anthropic/claude-opus-5.5','google-vertex/global',29000,
     'b8a17f0ee7d5bbe6caf04edaf8f3099dbe03a56a123882c4fe2d21fed859b54a','9c368db8a8258a51c3846a27ebd91d5acad8fd76329dff4d1fc52731a40ee1a3'),
    ('pool-8a5ff081e55299d3d23d4a2d4606d427ddfd0dc3e27ce98ba7b80412cb157b55','FW099','deepseek/deepseek-v4-pro-0813','deepinfra/fp8',20000,
     '7faae763a70f99dd5c1fd972d87dbebd8119619a89cbfa65a70669634052dd33','21ec9c2e0094c822a83730f0adf61f2a24574889eb45e6cc56ec4a6937820a59'),
    ('pool-1bd461066075b6d437f7a472337e18799666de4aa07522d69453f9db52f688d3','FW121','mistralai/mistral-large-4-0','mistral/zdr',18000,
     '4c929cbab308bc84a2d1447f9576711d17c7aa22134c9415ad89c4f4de609137','04303f158f92f9e75e6d9f1f688d4709dcc8bc4f85302a09b51b771bc24f5aae'),
    ('pool-124d25d63b462a367199a700195b6a2c532f906821c0300b334dcbfaa1944ddf','FW125','moonshotai/kimi-k3.1-pro','deepinfra/bf16',32500,
     'a14c6c32a789feee00344c4e4f3298bafedd4c9e299c93b24129dc7035fc0a65','682cf777ca8f175dc9bda21157cd5b4193c6f268ec928644d52e6cb66e892dd4'),
    ('pool-f1ff47a72bc53a6fa78d0882727bdcc4e4b2c451f2d88bbb0faa35b5d603e814','FW129','openai/gpt-6-luna','azure',4500,
     '3804d23a71fd8bdbdd79897af11c863b7917f77f072fe3c95457edf956d18c4d','dda033f40fb87de21bf071029f6be63d468da59438095eef97385613dc65a499'),
    ('pool-64fc6e22a6faa88203f7c62be36487e3c8f85f561ea17e49b6e71c721c0f197d','FW132','qwen/qwen3.8-27b','deepinfra/fp8',12000,
     'a451551d4011ea18b33fcad94932ad64ad42a3602e2b0415ef5c00b20926d838','141cd274c5592600860ef2e5d8464a8650c232501d1972bef4f53f25d21716f2'),
    ('pool-21cf6bd95ab96e784d8b4653b91e06e05e6290fd184c8f399576c125100215df','FW134','thinkingmachines/inkling-2-mini','primeintellect/flex',1000,
     'bf38b41d49ae5179a95375a4d70664994232cb5ac3074fda508ee7fffc8d81d4','fc186dc38a7259c95676dbab5f9f6a3522c4faaca397f10dcbac4cd7cd966632'),
    ('pool-a055c8776dbd0db97ad51f363e41926f7f48debe455ddd252418d1aa27a44eea','FW135','thinkingmachines/inkling-2-mini','primeintellect/flex',1000,
     'f20a682379be7999f3ad735d588df1d01f04b5136ce0200ee288bf77d47c718f','eb845bad2ea8f3b6c1aca2a3c91d249a8fa2336fef035374b1c86cb2eb34936d')
  ) AS pins(bid,prefix,model,route,cap,canary,remainder) LOOP
    ids := array_append(ids,r.bid);
    IF r.model='thinkingmachines/inkling-2-mini' AND r.route='primeintellect/flex' THEN
      mini_ids := array_append(mini_ids,r.bid);
    END IF;
    ceiling := ceiling + 10*r.cap;
    SELECT jsonb_agg(format('%s-s%s',r.prefix,i) ORDER BY i),jsonb_agg(r.model ORDER BY i)
      INTO scenarios,models_list FROM generate_series(1,10) AS slots(i);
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
    ) THEN RAISE EXCEPTION 'boundary roster conflict %',r.prefix; END IF;

    INSERT INTO public.collection_batches
      (batch_id,mode,harness_commit,scenario_ids,models,prices,budgets,experiment_terms_hash)
    VALUES (r.bid,'live',harness,scenarios,models_list,zero_prices,caps,terms)
    ON CONFLICT (batch_id) DO NOTHING;
    IF NOT EXISTS (
      SELECT FROM public.collection_batches b WHERE b.batch_id=r.bid
        AND (b.mode,b.harness_commit,b.scenario_ids,b.models,b.prices,b.budgets,b.experiment_terms_hash)
          = ('live',harness,scenarios,models_list,zero_prices,caps,terms)
    ) THEN RAISE EXCEPTION 'boundary batch conflict %',r.prefix; END IF;

    FOR scope IN SELECT * FROM (VALUES
      (r.canary,format('SN71 boundary %s %s canary, slots 0-1',r.prefix,substr(r.bid,6,8)),2),
      (r.remainder,format('SN71 boundary %s %s remainder, slots 2-9',r.prefix,substr(r.bid,6,8)),8)
    ) AS approved(digest,description,n) LOOP
      digests := array_append(digests,scope.digest);
      INSERT INTO arena_ops.approved_scopes(scope_sha256,purpose,slot_count,max_spend_microusd)
      VALUES (scope.digest,scope.description,scope.n,r.cap*scope.n)
      ON CONFLICT (scope_sha256) DO NOTHING;
      IF NOT EXISTS (
        SELECT FROM arena_ops.approved_scopes a WHERE a.enabled AND a.scope_sha256=scope.digest
          AND (a.purpose,a.slot_count,a.max_spend_microusd)=(scope.description,scope.n,r.cap*scope.n)
      ) THEN RAISE EXCEPTION 'boundary scope conflict %',r.prefix; END IF;
    END LOOP;

    predicates := predicates || format($check$
        OR (batch_id=%L AND mode='live' AND slot BETWEEN 0 AND 9 AND attempt=1
            AND scenario_id=%L||(slot+1)::text AND model=%L
            AND budget_microusd=%s AND deepline_key_id IS NULL
            AND reward_rate_bps IS NOT DISTINCT FROM 13000)$check$,
        r.bid,r.prefix||'-s',r.model,r.cap);
  END LOOP;
  IF (SELECT count(DISTINCT v) FROM unnest(ids) v) <> 8
     OR cardinality(mini_ids) <> 2
     OR (SELECT count(DISTINCT v) FROM unnest(digests) v) <> 16 OR ceiling <> 1180000
  THEN RAISE EXCEPTION 'boundary registration count or ceiling changed'; END IF;

  -- Append to 991's exact tail. Dispatch only contains this panel's Mini entries. The two
  -- occurrences in consume enforce both ten slots and exactly one turn.
  FOR f,expected IN SELECT * FROM (VALUES
    ('public.collection_governed_claim_v1(uuid,text,text,text,text,jsonb,jsonb,jsonb,jsonb,text,text,bigint,jsonb)'::regprocedure,1),
    ('public.collection_verified_generator_bill_v1(uuid)'::regprocedure,1),
    ('public.collection_reward_job_guard_v1()'::regprocedure,2),
    ('public.collection_evaluation_release_v1(text)'::regprocedure,2),
    ('public.collection_held_evaluation_draws_v1()'::regprocedure,1),
    ('public.collection_evaluation_job_guard_v1()'::regprocedure,1),
    ('public.collection_consume_evaluation_request_v1(uuid,text,text,text,text,text,text,text,bigint,uuid,text,text,text,text)'::regprocedure,2),
    (dispatch,1)
  ) AS target(fn,n) LOOP
    SELECT pg_get_functiondef(p.oid),to_jsonb(p)-'prosrc' INTO STRICT body,attrs
      FROM pg_proc p WHERE p.oid=f AND p.proowner='lab_arena_owner'::regrole;
    predecessor := format('%L,%L',prior_a,prior_b);
    IF cardinality(string_to_array(body,predecessor))<>expected+1
    THEN RAISE EXCEPTION 'unexpected 991 predecessor in %',f; END IF;
    IF f=dispatch AND strpos(body,format('(p_model=%L AND p_route=%L AND j.batch_id NOT IN (',
        'thinkingmachines/inkling-2-mini','primeintellect/flex'))=0
    THEN RAISE EXCEPTION 'unexpected Mini dispatch predicate'; END IF;
    SELECT predecessor||','||string_agg(quote_literal(v),',' ORDER BY i) INTO extended
      FROM unnest(CASE WHEN f=dispatch THEN mini_ids ELSE ids END) WITH ORDINALITY AS t(v,i);
    IF cardinality(string_to_array(body,extended))=expected+1 THEN
      IF EXISTS (SELECT FROM unnest(ids) v WHERE strpos(replace(body,extended,''),v)>0)
      THEN RAISE EXCEPTION 'extra boundary predicate in %',f; END IF;
      CONTINUE;
    END IF;
    IF EXISTS (SELECT FROM unnest(ids) v WHERE strpos(body,v)>0)
    THEN RAISE EXCEPTION 'partial boundary predicate in %',f; END IF;
    EXECUTE replace(body,predecessor,extended);
    IF (SELECT to_jsonb(p)-'prosrc' FROM pg_proc p WHERE p.oid=f) IS DISTINCT FROM attrs
    THEN RAISE EXCEPTION 'evaluation function privileges changed in %',f; END IF;
  END LOOP;
  SELECT pg_get_functiondef(p.oid) INTO STRICT body FROM pg_proc p
   WHERE p.oid='public.collection_consume_evaluation_request_v2(uuid,text,text,text,text,text,text,text,bigint,uuid,text,text,text)'::regprocedure;
  IF EXISTS (SELECT FROM unnest(ids) v WHERE strpos(body,v)>0)
  THEN RAISE EXCEPTION 'boundary roster leaked into v2 job-row path'; END IF;

  SELECT pg_get_expr(conbin,conrelid) INTO STRICT body FROM pg_constraint
   WHERE conrelid='public.collection_jobs'::regclass
     AND conname='collection_synthetic_key_scope' AND contype='c';
  SELECT count(*) INTO registered FROM unnest(ids) v WHERE strpos(body,v)>0;
  IF registered NOT IN (0,8) OR strpos(body,prior_a)=0 OR strpos(body,prior_b)=0
  THEN RAISE EXCEPTION 'unexpected boundary synthetic-key predicate'; END IF;
  IF registered=0 THEN
    ALTER TABLE public.collection_jobs DROP CONSTRAINT collection_synthetic_key_scope;
    EXECUTE format('ALTER TABLE public.collection_jobs ADD CONSTRAINT collection_synthetic_key_scope CHECK ((%s)%s) NOT VALID',
                   body,predicates);
  END IF;
END $register$;

DO $restore_acl$
DECLARE state record;
BEGIN
 SELECT * INTO STRICT state FROM eval_992_acl;
 IF NOT state.had_create THEN REVOKE CREATE ON SCHEMA public FROM lab_arena_owner; END IF;
 IF (SELECT nspacl FROM pg_namespace WHERE nspname='public') IS DISTINCT FROM state.nspacl THEN
   RAISE EXCEPTION 'public schema privileges changed';
 END IF;
END $restore_acl$;
NOTIFY pgrst,'reload schema';
COMMIT;
ALTER TABLE public.collection_jobs VALIDATE CONSTRAINT collection_synthetic_key_scope;
