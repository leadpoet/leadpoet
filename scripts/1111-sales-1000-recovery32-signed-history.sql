-- Bind five unissued Haiku continuations to their original signed boundary. No selection.
BEGIN;
SET LOCAL search_path = pg_catalog;
SET LOCAL lock_timeout = '5s';
SET LOCAL statement_timeout = '60s';
SELECT pg_advisory_xact_lock(hashtextextended('lab-arena-claim-control', 0));
SELECT pg_advisory_xact_lock(hashtextextended('collection_claim:finney:71', 0));
DO $history$
DECLARE
  fn regprocedure; body text; old text; patch text; attrs jsonb;
  targets constant text[] := ARRAY['pool-8300e75e24f9c71c7256bc10af6640dd1f159a554bdede594cdff6ecd26a5f54','pool-1d1de44dd079e6397bfc8904dd1bb338ff9fb4fe73692e0f0b4498e92ee6042b','pool-b68b33c35acf5ef4be1849ae9b34232b380c36e82e9ae3ebcae0cb6748d96210'];
BEGIN
  IF (SELECT count(*) FROM public.collection_evaluation_recovery_links
      WHERE batch_id=ANY(targets) AND first_recovery_turn IN (1,3) AND parent_attempt=1)<>5
    OR EXISTS(SELECT FROM public.collection_selected_slots WHERE batch_id=ANY(targets))
    OR EXISTS(SELECT FROM public.collection_jobs WHERE batch_id=ANY(targets))
    OR (SELECT count(*) FROM arena_ops.approved_scopes
        WHERE purpose LIKE 'Sales 1000 recovery32 disabled group % tail' AND NOT enabled)<>3
    OR (SELECT count(*) FROM (VALUES
      ('8b60d0aa493190c20cfe2cfe62bb1ab2820e0041dd0641099cd4e835e6e5a5b1',2,1,97137),
      ('d25c4800bef41aede0d2b426f4295d58a9d06b4e19fa25534cb1178d2b7ea022',7,3,84603),
      ('74bb9731b0d7d61f97b20c050244eca580f4715ccc6250b71475a1dad832c289',11,1,36557)) expected(key,n,slots,cap)
         JOIN arena_ops.approved_scopes scope ON scope.scope_sha256=expected.key
        WHERE NOT scope.enabled AND scope.slot_count=expected.slots AND scope.max_spend_microusd=expected.cap
          AND scope.purpose=format('Sales 1000 recovery32 disabled group %s tail',expected.n)
          AND NOT EXISTS(SELECT FROM arena_ops.priority_audit a WHERE a.scope_sha256=expected.key))<>3
  THEN RAISE EXCEPTION 'unexpected history scope or prior issuance'; END IF;
  SELECT pg_get_expr(conbin,conrelid) INTO STRICT body FROM pg_constraint
    WHERE conrelid='public.collection_jobs'::regclass AND conname='collection_synthetic_key_scope'
      AND contype='c' AND convalidated;
  IF EXISTS (SELECT FROM unnest(targets) t WHERE strpos(body,t)>0)
  THEN RAISE EXCEPTION 'already registered history'; END IF;
  ALTER TABLE public.collection_jobs DROP CONSTRAINT collection_synthetic_key_scope;
  EXECUTE format($check$ALTER TABLE public.collection_jobs ADD CONSTRAINT collection_synthetic_key_scope CHECK (
    (%s) OR (mode='live' AND attempt=1 AND model='anthropic/claude-haiku-5.5'
      AND deepline_key_id IS NULL AND reward_rate_bps IS NOT DISTINCT FROM 13000 AND ((batch_id='pool-8300e75e24f9c71c7256bc10af6640dd1f159a554bdede594cdff6ecd26a5f54' AND slot BETWEEN 0 AND 2 AND budget_microusd=28201 AND scenario_id='SalesRecovery32d2t1-s'||(slot+1)::text) OR (batch_id='pool-1d1de44dd079e6397bfc8904dd1bb338ff9fb4fe73692e0f0b4498e92ee6042b' AND slot BETWEEN 0 AND 0 AND budget_microusd=97137 AND scenario_id='SalesRecovery32d4t1-s'||(slot+1)::text) OR (batch_id='pool-b68b33c35acf5ef4be1849ae9b34232b380c36e82e9ae3ebcae0cb6748d96210' AND slot BETWEEN 0 AND 0 AND budget_microusd=36557 AND scenario_id='SalesRecovery32d4t3-s'||(slot+1)::text)))) NOT VALID$check$,body);
  ALTER TABLE public.collection_jobs VALIDATE CONSTRAINT collection_synthetic_key_scope;

  SELECT oid::regprocedure,pg_get_functiondef(oid),to_jsonb(p)-'prosrc' INTO STRICT fn,body,attrs
    FROM pg_proc p WHERE p.proname='collection_evaluation_job_guard_v1' AND p.pronamespace='public'::regnamespace
       AND p.proowner='lab_arena_owner'::regrole AND p.prosecdef;
  IF EXISTS (SELECT FROM unnest(targets) t WHERE strpos(body,t)>0)
  THEN RAISE EXCEPTION 'unexpected history registration for %',fn; END IF;
  old:=$old$OR (CASE WHEN b.batch_id=$old$;
  patch:=$new$OR (CASE WHEN b.batch_id='pool-8300e75e24f9c71c7256bc10af6640dd1f159a554bdede594cdff6ecd26a5f54' THEN total<>3 WHEN b.batch_id='pool-1d1de44dd079e6397bfc8904dd1bb338ff9fb4fe73692e0f0b4498e92ee6042b' THEN total<>1 WHEN b.batch_id='pool-b68b33c35acf5ef4be1849ae9b34232b380c36e82e9ae3ebcae0cb6748d96210' THEN total<>1 WHEN b.batch_id=$new$;
  IF cardinality(string_to_array(body,old))<>2 THEN RAISE EXCEPTION 'history patch 0 differs in %',fn; END IF;
  body:=replace(body,old,patch);
  old:=$old$ RETURN NEW;
END $function$$old$;
  patch:=$new$ IF NEW.batch_id IN ('pool-8300e75e24f9c71c7256bc10af6640dd1f159a554bdede594cdff6ecd26a5f54','pool-1d1de44dd079e6397bfc8904dd1bb338ff9fb4fe73692e0f0b4498e92ee6042b','pool-b68b33c35acf5ef4be1849ae9b34232b380c36e82e9ae3ebcae0cb6748d96210') AND NOT EXISTS (
   SELECT FROM public.collection_evaluation_recovery_links l JOIN public.collection_jobs p ON p.job_id=l.parent_job_id
    WHERE l.batch_id=NEW.batch_id AND l.slot=NEW.slot AND p.batch_id=l.parent_batch_id AND p.slot=l.parent_slot
       AND p.status='failed' AND p.attempt=l.parent_attempt AND p.attempt=1 AND NEW.attempt=1
       AND l.first_recovery_turn>0 AND p.registration_id=NEW.registration_id AND p.openrouter_key_id=NEW.openrouter_key_id
       AND p.miner_hotkey=NEW.miner_hotkey AND p.model=NEW.model AND NEW.model='anthropic/claude-haiku-5.5'
       AND NEW.budget_microusd=(SELECT sum(cap) FROM unnest(l.per_turn_provider_caps_microusd) cap))
 THEN RAISE EXCEPTION 'missing original continuation binding'; END IF;
 RETURN NEW;
END $function$$new$;
  IF cardinality(string_to_array(body,old))<>2 THEN RAISE EXCEPTION 'history patch 1 differs in %',fn; END IF;
  body:=replace(body,old,patch);
  EXECUTE body;
  IF (SELECT to_jsonb(p)-'prosrc' FROM pg_proc p WHERE p.oid=fn) IS DISTINCT FROM attrs
  THEN RAISE EXCEPTION 'changed function authority in %',fn; END IF;

  SELECT oid::regprocedure,pg_get_functiondef(oid),to_jsonb(p)-'prosrc' INTO STRICT fn,body,attrs
    FROM pg_proc p WHERE p.proname='collection_consume_evaluation_request_v1' AND p.pronamespace='public'::regnamespace
       AND p.proowner='lab_arena_owner'::regrole AND p.prosecdef;
  IF EXISTS (SELECT FROM unnest(targets) t WHERE strpos(body,t)>0)
  THEN RAISE EXCEPTION 'unexpected history registration for %',fn; END IF;
  old:=$old$turn_number integer; total integer;$old$;
  patch:=$new$turn_number integer; total integer; history_parent uuid;$new$;
  IF cardinality(string_to_array(body,old))<>2 THEN RAISE EXCEPTION 'history patch 0 differs in %',fn; END IF;
  body:=replace(body,old,patch);
  old:=$old$turn_number:=substring(p_request from 6)::integer;$old$;
  patch:=$new$turn_number:=substring(p_request from 6)::integer;
 IF p_batch IN ('pool-8300e75e24f9c71c7256bc10af6640dd1f159a554bdede594cdff6ecd26a5f54','pool-1d1de44dd079e6397bfc8904dd1bb338ff9fb4fe73692e0f0b4498e92ee6042b','pool-b68b33c35acf5ef4be1849ae9b34232b380c36e82e9ae3ebcae0cb6748d96210') THEN RETURN NULL; END IF;
 IF EXISTS(SELECT FROM public.collection_jobs WHERE job_id=p_job AND batch_id IN ('pool-8300e75e24f9c71c7256bc10af6640dd1f159a554bdede594cdff6ecd26a5f54','pool-1d1de44dd079e6397bfc8904dd1bb338ff9fb4fe73692e0f0b4498e92ee6042b','pool-b68b33c35acf5ef4be1849ae9b34232b380c36e82e9ae3ebcae0cb6748d96210')) THEN
   SELECT CASE WHEN turn_number=l.first_recovery_turn THEN p.job_id ELSE NULL END,
          x.batch_id,x.scenario_id INTO history_parent,p_batch,p_scenario
     FROM public.collection_jobs x
     JOIN public.collection_evaluation_recovery_links l ON (l.batch_id,l.slot)=(x.batch_id,x.slot)
     JOIN public.collection_jobs p ON p.job_id=l.parent_job_id
     JOIN public.collection_calls c ON c.job_id=p.job_id AND c.request_id='eval-'||l.first_recovery_turn::text
     JOIN public.collection_call_receipts r ON r.job_id=c.job_id AND r.request_id=c.request_id
     JOIN public.collection_vault_dispatches d ON d.job_id=c.job_id AND d.request_id=c.request_id
    WHERE x.job_id=p_job AND x.batch_id IN ('pool-8300e75e24f9c71c7256bc10af6640dd1f159a554bdede594cdff6ecd26a5f54','pool-1d1de44dd079e6397bfc8904dd1bb338ff9fb4fe73692e0f0b4498e92ee6042b','pool-b68b33c35acf5ef4be1849ae9b34232b380c36e82e9ae3ebcae0cb6748d96210') AND x.attempt=1 AND x.status='running'
       AND x.mode='live' AND x.model='anthropic/claude-haiku-5.5' AND p_route='google-vertex/global'
       AND x.model=p.model AND p.attempt=l.parent_attempt AND p.attempt=1 AND p.status='failed'
       AND x.registration_id=p.registration_id AND x.openrouter_key_id=p.openrouter_key_id AND x.miner_hotkey=p.miner_hotkey
       AND (p.batch_id,p.slot)=(l.parent_batch_id,l.parent_slot) AND p_batch=p.batch_id AND p_scenario=p.scenario_id
       AND l.first_recovery_turn>0 AND turn_number>=l.first_recovery_turn AND turn_number<l.workflow_depth
       AND (turn_number>l.first_recovery_turn OR p_hash=l.parent_request_hash)
       AND c.key_id=x.openrouter_key_id AND c.provider='openrouter' AND c.request_hash=l.parent_request_hash
       AND r.http_status=429 AND r.cost_microusd IS NULL
       AND d.receipt#>>'{document,standing_job}'=p.job_id::text
       AND d.receipt#>>'{document,standing_request}'=c.request_id
       AND d.receipt#>>'{document,request_sha256}'=c.request_hash
       AND d.receipt#>>'{document,response_sha256}'=r.response_hash
       AND d.receipt#>>'{document,response_status}'='429'
       AND d.receipt#>>'{document,generation_id}'=r.provider_id;
   IF NOT FOUND THEN RETURN NULL; END IF;
 END IF;$new$;
  IF cardinality(string_to_array(body,old))<>2 THEN RAISE EXCEPTION 'history patch 1 differs in %',fn; END IF;
  body:=replace(body,old,patch);
  old:=$old$OR (CASE WHEN b.batch_id=$old$;
  patch:=$new$OR (CASE WHEN b.batch_id='pool-8300e75e24f9c71c7256bc10af6640dd1f159a554bdede594cdff6ecd26a5f54' THEN total<>3 WHEN b.batch_id='pool-1d1de44dd079e6397bfc8904dd1bb338ff9fb4fe73692e0f0b4498e92ee6042b' THEN total<>1 WHEN b.batch_id='pool-b68b33c35acf5ef4be1849ae9b34232b380c36e82e9ae3ebcae0cb6748d96210' THEN total<>1 WHEN b.batch_id=$new$;
  IF cardinality(string_to_array(body,old))<>2 THEN RAISE EXCEPTION 'history patch 2 differs in %',fn; END IF;
  body:=replace(body,old,patch);
  old:=$old$IF turn_number >= (CASE WHEN b.batch_id=$old$;
  patch:=$new$IF turn_number >= (CASE WHEN b.batch_id='pool-8300e75e24f9c71c7256bc10af6640dd1f159a554bdede594cdff6ecd26a5f54' THEN 2 WHEN b.batch_id='pool-1d1de44dd079e6397bfc8904dd1bb338ff9fb4fe73692e0f0b4498e92ee6042b' THEN 4 WHEN b.batch_id='pool-b68b33c35acf5ef4be1849ae9b34232b380c36e82e9ae3ebcae0cb6748d96210' THEN 4 WHEN b.batch_id=$new$;
  IF cardinality(string_to_array(body,old))<>2 THEN RAISE EXCEPTION 'history patch 3 differs in %',fn; END IF;
  body:=replace(body,old,patch);
  old:=$old$WHERE d.job_id=p_job AND d.request_id='eval-'||(turn_number-1)::text$old$;
  patch:=$new$WHERE d.job_id=coalesce(history_parent,p_job) AND d.request_id='eval-'||(turn_number-1)::text
        AND (history_parent IS NULL OR (
             d.receipt#>>'{document,standing_job}'=history_parent::text
         AND d.receipt#>>'{document,standing_request}'=d.request_id
         AND d.receipt#>>'{document,response_status}'='200'
         AND d.receipt#>>'{document,response_sha256}'=r.response_hash
         AND d.receipt#>>'{document,boot_id}'=d.boot::text
         AND d.receipt->>'signature' ~ '^([0-9a-f]{140}|[0-9a-f]{142}|[0-9a-f]{144})$'))$new$;
  IF cardinality(string_to_array(body,old))<>2 THEN RAISE EXCEPTION 'history patch 4 differs in %',fn; END IF;
  body:=replace(body,old,patch);
  EXECUTE body;
  IF (SELECT to_jsonb(p)-'prosrc' FROM pg_proc p WHERE p.oid=fn) IS DISTINCT FROM attrs
  THEN RAISE EXCEPTION 'changed function authority in %',fn; END IF;

  SELECT oid::regprocedure,pg_get_functiondef(oid),to_jsonb(p)-'prosrc' INTO STRICT fn,body,attrs
    FROM pg_proc p WHERE p.proname='collection_governed_claim_v1' AND p.pronamespace='public'::regnamespace
       AND p.proowner='lab_arena_owner'::regrole AND p.prosecdef;
  IF EXISTS (SELECT FROM unnest(targets) t WHERE strpos(body,t)>0)
  THEN RAISE EXCEPTION 'unexpected history registration for %',fn; END IF;
  old:=$old$IF p_expected_model IS NULL THEN RETURN jsonb_build_object('model',generator); END IF;$old$;
  patch:=$new$IF p_batch IN ('pool-8300e75e24f9c71c7256bc10af6640dd1f159a554bdede594cdff6ecd26a5f54','pool-1d1de44dd079e6397bfc8904dd1bb338ff9fb4fe73692e0f0b4498e92ee6042b','pool-b68b33c35acf5ef4be1849ae9b34232b380c36e82e9ae3ebcae0cb6748d96210') AND NOT EXISTS (
   SELECT FROM public.collection_evaluation_recovery_links l
   JOIN public.collection_jobs p ON p.job_id=l.parent_job_id
   WHERE (l.batch_id,l.slot)=(p_batch,n) AND p.status='failed' AND p.attempt=1
     AND l.parent_attempt=1 AND l.first_recovery_turn>0
     AND (l.parent_batch_id,l.parent_slot)=(p.batch_id,p.slot)
     AND p.model=generator AND generator='anthropic/claude-haiku-5.5'
     AND enrollment.openrouter_key_id=p.openrouter_key_id AND enrollment.registration_id=p.registration_id
     AND enrollment.miner_hotkey=p.miner_hotkey
 ) THEN RETURN NULL; END IF;
 IF p_expected_model IS NULL THEN RETURN jsonb_build_object('model',generator); END IF;$new$;
  IF cardinality(string_to_array(body,old))<>2 THEN RAISE EXCEPTION 'history patch 0 differs in %',fn; END IF;
  body:=replace(body,old,patch);
  old:=$old$|| CASE WHEN job.batch_id IN ($old$;
  patch:=$new$|| CASE WHEN job.batch_id IN ('pool-8300e75e24f9c71c7256bc10af6640dd1f159a554bdede594cdff6ecd26a5f54','pool-1d1de44dd079e6397bfc8904dd1bb338ff9fb4fe73692e0f0b4498e92ee6042b','pool-b68b33c35acf5ef4be1849ae9b34232b380c36e82e9ae3ebcae0cb6748d96210') AND job.attempt=1 THEN
           jsonb_build_object('sales_recovery_link',
              (SELECT to_jsonb(h)-'created_at' FROM public.collection_evaluation_recovery_links h
                WHERE h.batch_id=job.batch_id AND h.slot=job.slot AND h.first_recovery_turn IN (1,3)))
         ELSE '{}'::jsonb END
      || CASE WHEN job.batch_id IN ($new$;
  IF cardinality(string_to_array(body,old))<>3 THEN RAISE EXCEPTION 'history patch 1 differs in %',fn; END IF;
  body:=replace(body,old,patch);
  EXECUTE body;
  IF (SELECT to_jsonb(p)-'prosrc' FROM pg_proc p WHERE p.oid=fn) IS DISTINCT FROM attrs
  THEN RAISE EXCEPTION 'changed function authority in %',fn; END IF;
END
$history$;
DO $rosters$
DECLARE
  ids constant text[] := ARRAY['pool-8300e75e24f9c71c7256bc10af6640dd1f159a554bdede594cdff6ecd26a5f54','pool-1d1de44dd079e6397bfc8904dd1bb338ff9fb4fe73692e0f0b4498e92ee6042b','pool-b68b33c35acf5ef4be1849ae9b34232b380c36e82e9ae3ebcae0cb6748d96210'];
  anchor constant text := quote_literal('pool-cdee88411edaf34cfb9253409c5296d564935aeaf0d4bd493682514521a6c8aa')||','||quote_literal('pool-278d246327e615b545d1c6c16f5999784e8d1f44db49e6227adaabfb33668afd');
  fn regprocedure; expected integer; body text; patched text; attrs jsonb; fragment text;
  installed boolean;
BEGIN
  SELECT anchor||','||string_agg(quote_literal(v),',' ORDER BY i) INTO fragment
    FROM unnest(ids) WITH ORDINALITY AS t(v,i);
  FOR fn,expected IN SELECT * FROM (VALUES
    ('public.collection_governed_claim_v1(uuid,text,text,text,text,jsonb,jsonb,jsonb,jsonb,text,text,bigint,jsonb)'::regprocedure,1),
    ('public.collection_verified_generator_bill_v1(uuid)'::regprocedure,1),
    ('public.collection_reward_job_guard_v1()'::regprocedure,2),
    ('public.collection_evaluation_release_v1(text)'::regprocedure,2),
    ('public.collection_held_evaluation_draws_v1()'::regprocedure,1)
  ) AS targets(proc,n) LOOP
    SELECT pg_get_functiondef(p.oid),to_jsonb(p)-'prosrc' INTO STRICT body,attrs
      FROM pg_proc p WHERE p.oid=fn AND p.proowner='lab_arena_owner'::regrole;
    -- History IDs also appear twice in the claim proof and once in the payer check.
    IF cardinality(string_to_array(body,anchor))<>expected+1
       OR (expected=1 AND fn::text LIKE '%collection_governed_claim_v1(%'
           AND strpos(body,'sales_recovery_link')=0)
    THEN RAISE EXCEPTION '1111 unexpected predecessor in %',fn; END IF;
    IF installed IS NULL THEN installed:=strpos(body,fragment)>0; END IF;
    IF installed IS DISTINCT FROM (strpos(body,fragment)>0)
    THEN RAISE EXCEPTION '1111 partial installation'; END IF;
    patched:=CASE WHEN installed THEN body ELSE replace(body,anchor,fragment) END;
    IF cardinality(string_to_array(patched,fragment))<>expected+1
       OR EXISTS (SELECT FROM unnest(ids) v WHERE cardinality(string_to_array(patched,quote_literal(v)))
          <> expected+1+CASE WHEN fn::text LIKE '%collection_governed_claim_v1(%' THEN 3 ELSE 0 END)
    THEN RAISE EXCEPTION '1111 unexpected evaluation membership in %',fn; END IF;
    IF patched<>body THEN EXECUTE patched; END IF;
    IF (SELECT to_jsonb(p)-'prosrc' FROM pg_proc p WHERE p.oid=fn) IS DISTINCT FROM attrs
    THEN RAISE EXCEPTION '1111 changed privileges in %',fn; END IF;
  END LOOP;
END
$rosters$;
COMMIT;
