-- Admit only the six first-turn recovery openings from Sales 1000 #468.
-- The original wire keeps its parent batch/scenario identity; the native child
-- job is remapped only after an immutable 1104 link and signed failure verify.
-- All #468 queue scopes remain disabled. No selection, funding, grant or call.
BEGIN;
SET LOCAL search_path = pg_catalog;
SET LOCAL lock_timeout = '5s';
SET LOCAL statement_timeout = '60s';
SELECT pg_advisory_xact_lock(hashtextextended('lab-arena-claim-control', 0));
SELECT pg_advisory_xact_lock(hashtextextended('collection_claim:finney:71', 0));

DO $preflight$
DECLARE
  mini constant text := 'pool-940634e5196116921625d2618760ca0209d4a1434d198db0cc913e9849a54966';
  haiku constant text := 'pool-8a7189834851fcb6d409c6a1add1810aa91f4a0d2849ca5c0bf4f5aa1885b246';
  nano constant text := 'pool-49c8d0d6909eac686107271e2d6577beae7e071c4c27d342941d2ef027b79609';
BEGIN
  IF to_regclass('public.collection_evaluation_recovery_links') IS NULL
     OR to_regclass('public.collection_evaluation_rosters') IS NULL
     OR to_regclass('public.collection_batches') IS NULL
     OR to_regclass('public.collection_jobs') IS NULL
     OR to_regclass('public.collection_governed_jobs') IS NULL
     OR to_regclass('public.collection_calls') IS NULL
     OR to_regclass('public.collection_call_receipts') IS NULL
     OR to_regclass('public.collection_vault_dispatches') IS NULL
     OR to_regprocedure('public.collection_evaluation_job_guard_v1()') IS NULL
     OR to_regprocedure('public.collection_consume_evaluation_request_v1(uuid,text,text,text,text,text,text,text,bigint,uuid,text,text,text,text)') IS NULL
     OR to_regprocedure('public.collection_dispatch_vault_reservation_v1(uuid,text,text,text,text,text,text,text,bigint,uuid)') IS NULL
     OR to_regprocedure('public.collection_governed_claim_v1(uuid,text,text,text,text,jsonb,jsonb,jsonb,jsonb,text,text,bigint,jsonb)') IS NULL
     OR (SELECT count(*) FROM public.collection_evaluation_recovery_links
          WHERE batch_id IN (mini,haiku,nano) AND slot IN (0,1)
            AND parent_attempt=1 AND first_recovery_turn=0) <> 6
     OR (SELECT count(*) FROM public.collection_evaluation_recovery_links
          WHERE batch_id IN (mini,haiku,nano)) <> 11
     OR EXISTS (SELECT FROM public.collection_batches b WHERE b.batch_id=mini
                AND jsonb_array_length(b.models)<>2)
     OR EXISTS (SELECT FROM public.collection_batches b WHERE b.batch_id=haiku
                AND jsonb_array_length(b.models)<>3)
     OR EXISTS (SELECT FROM public.collection_batches b WHERE b.batch_id=nano
                AND jsonb_array_length(b.models)<>6)
     OR EXISTS (SELECT FROM public.collection_selected_slots WHERE batch_id IN (mini,haiku,nano))
     OR EXISTS (SELECT FROM public.collection_jobs WHERE batch_id IN (mini,haiku,nano))
     OR EXISTS (SELECT FROM public.collection_calls c JOIN public.collection_jobs j ON j.job_id=c.job_id
                WHERE j.batch_id IN (mini,haiku,nano))
     OR EXISTS (SELECT FROM public.collection_vault_dispatches d JOIN public.collection_jobs j ON j.job_id=d.job_id
                WHERE j.batch_id IN (mini,haiku,nano))
     OR (SELECT count(*) FROM arena_ops.approved_scopes
          WHERE purpose LIKE 'Sales 1000 recovery32 disabled group %'
            AND NOT enabled AND slot_count > 0 AND max_spend_microusd > 0) <> 11
  THEN
    RAISE EXCEPTION '1106 requires the exact untouched, disabled #468 opening registration';
  END IF;

  IF EXISTS (
    SELECT FROM public.collection_evaluation_recovery_links l
    JOIN public.collection_jobs p ON p.job_id=l.parent_job_id
    JOIN public.collection_batches cb ON cb.batch_id=l.batch_id
    JOIN public.collection_evaluation_rosters cr ON cr.batch_id=l.batch_id
    JOIN public.collection_evaluation_rosters pr ON pr.batch_id=l.parent_batch_id
    JOIN public.collection_governed_jobs pg ON pg.job_id=p.job_id
    WHERE l.batch_id IN (mini,haiku,nano) AND l.slot IN (0,1)
      AND (l.parent_batch_id IS NULL OR l.parent_attempt<>1 OR l.first_recovery_turn<>0
        OR l.workflow_depth IS DISTINCT FROM CASE l.batch_id WHEN mini THEN 2 WHEN nano THEN 2 WHEN haiku THEN 4 END
        OR l.per_turn_provider_caps_microusd IS DISTINCT FROM CASE l.batch_id
             WHEN mini THEN ARRAY[1489,1802]::bigint[]
             WHEN nano THEN ARRAY[1583,2022]::bigint[]
             WHEN haiku THEN ARRAY[24024,28201,32379,36557]::bigint[] END
        OR p.status IS DISTINCT FROM 'failed' OR p.attempt IS DISTINCT FROM 1
        OR p.model IS DISTINCT FROM CASE l.batch_id
             WHEN mini THEN 'thinkingmachines/inkling-2-mini'
             WHEN nano THEN 'mistralai/mistral-5-nano'
             WHEN haiku THEN 'anthropic/claude-haiku-5.5' END
        OR p.network IS DISTINCT FROM 'finney' OR p.netuid IS DISTINCT FROM 71
        OR pg.route IS DISTINCT FROM CASE l.batch_id
             WHEN mini THEN 'primeintellect/flex' WHEN nano THEN 'mistral/zdr'
             WHEN haiku THEN 'google-vertex/global' END
        OR cr.route_map->>p.model IS DISTINCT FROM pg.route
        OR pr.route_map->>p.model IS DISTINCT FROM pg.route
        OR cb.models->l.slot IS DISTINCT FROM to_jsonb(p.model)
        OR cb.scenario_ids->>l.slot IS DISTINCT FROM
             format('SalesRecovery32d%st0-s%s',l.workflow_depth,l.slot+1)
        OR cr.slot_caps->>p.model IS DISTINCT FROM
             (SELECT sum(cap)::text FROM unnest(l.per_turn_provider_caps_microusd) AS caps(cap))
        OR cb.budgets->>p.model IS DISTINCT FROM
             (SELECT sum(cap)::text FROM unnest(l.per_turn_provider_caps_microusd) AS caps(cap)))
  ) THEN
    RAISE EXCEPTION '1106 opening link, attempt, model, route, depth, or cap differs';
  END IF;
END
$preflight$;

-- Admit only the six opening job shapes to the existing synthetic-key CHECK.
DO $synthetic_scope$
DECLARE
  mini constant text := 'pool-940634e5196116921625d2618760ca0209d4a1434d198db0cc913e9849a54966';
  haiku constant text := 'pool-8a7189834851fcb6d409c6a1add1810aa91f4a0d2849ca5c0bf4f5aa1885b246';
  nano constant text := 'pool-49c8d0d6909eac686107271e2d6577beae7e071c4c27d342941d2ef027b79609';
  expression text;
  ids text[] := ARRAY[mini,haiku,nano];
  registered integer;
BEGIN
  SELECT pg_get_expr(conbin,conrelid) INTO STRICT expression
    FROM pg_constraint
   WHERE conrelid='public.collection_jobs'::regclass
     AND conname='collection_synthetic_key_scope' AND contype='c';
  SELECT count(*) INTO registered FROM unnest(ids) batch_id WHERE strpos(expression,batch_id)>0;
  IF registered=0 THEN
    ALTER TABLE public.collection_jobs DROP CONSTRAINT collection_synthetic_key_scope;
    EXECUTE format($check$ALTER TABLE public.collection_jobs
      ADD CONSTRAINT collection_synthetic_key_scope CHECK ((%s)
       OR (batch_id=%L AND mode='live' AND slot BETWEEN 0 AND 1 AND attempt=1
           AND scenario_id='SalesRecovery32d2t0-s'||(slot+1)::text
           AND model='thinkingmachines/inkling-2-mini' AND budget_microusd=3291
           AND deepline_key_id IS NULL AND reward_rate_bps IS NOT DISTINCT FROM 13000)
       OR (batch_id=%L AND mode='live' AND slot BETWEEN 0 AND 1 AND attempt=1
           AND scenario_id='SalesRecovery32d4t0-s'||(slot+1)::text
           AND model='anthropic/claude-haiku-5.5' AND budget_microusd=121161
           AND deepline_key_id IS NULL AND reward_rate_bps IS NOT DISTINCT FROM 13000)
       OR (batch_id=%L AND mode='live' AND slot BETWEEN 0 AND 1 AND attempt=1
           AND scenario_id='SalesRecovery32d2t0-s'||(slot+1)::text
           AND model='mistralai/mistral-5-nano' AND budget_microusd=3605
           AND deepline_key_id IS NULL AND reward_rate_bps IS NOT DISTINCT FROM 13000)) NOT VALID$check$,
      expression,mini,haiku,nano);
  ELSIF registered<>cardinality(ids) THEN
    RAISE EXCEPTION '1106 partial recovery synthetic-key registration';
  END IF;
  SELECT pg_get_expr(conbin,conrelid) INTO STRICT expression
    FROM pg_constraint
   WHERE conrelid='public.collection_jobs'::regclass
     AND conname='collection_synthetic_key_scope' AND contype='c';
  IF EXISTS (SELECT FROM unnest(ids) batch_id WHERE cardinality(string_to_array(expression,batch_id))<>2) THEN
    RAISE EXCEPTION '1106 duplicate recovery synthetic-key registration';
  END IF;
END
$synthetic_scope$;
ALTER TABLE public.collection_jobs VALIDATE CONSTRAINT collection_synthetic_key_scope;

DO $patch$
DECLARE
  mini constant text := 'pool-940634e5196116921625d2618760ca0209d4a1434d198db0cc913e9849a54966';
  haiku constant text := 'pool-8a7189834851fcb6d409c6a1add1810aa91f4a0d2849ca5c0bf4f5aa1885b246';
  nano constant text := 'pool-49c8d0d6909eac686107271e2d6577beae7e071c4c27d342941d2ef027b79609';
  opening_ids constant text := format('%L,%L,%L',mini,haiku,nano);
  fn regprocedure;
  body text;
  attrs jsonb;
  patched text;
  marker text;
  replacement text;
  signature_check constant text := $proof$
          AND d.boot IS NOT NULL AND d.receipt IS NOT NULL
          AND d.receipt->>'signature' ~ '^([0-9a-f]{140}|[0-9a-f]{142}|[0-9a-f]{144})$'
          AND d.receipt->>'public_key' ~ '^(02|03)[0-9a-f]{64}$'
          AND d.receipt#>>'{document,boot_id}'=d.boot::text
          AND d.receipt#>>'{document,standing_job}'=p.job_id::text
          AND d.receipt#>>'{document,standing_request}'=c.request_id
          AND d.receipt#>>'{document,provider}'='openrouter'
          AND d.receipt#>>'{document,outcome}'='response'
          AND d.receipt#>>'{document,response_status}'=r.http_status::text
          AND d.receipt#>>'{document,request_sha256}'=c.request_hash
          AND d.receipt#>>'{document,response_sha256}'=r.response_hash
          AND d.receipt#>>'{document,generation_id}'=r.provider_id
$proof$;
  opening_job_check text;
  opening_consume_check text;
  claim_before text;
  claim_after text;
BEGIN
  opening_job_check := format($guard$
 IF NEW.batch_id IN (%s) THEN
   IF NEW.slot NOT IN (0,1) OR NEW.attempt IS DISTINCT FROM 1 OR NOT EXISTS (
     SELECT FROM public.collection_evaluation_recovery_links l
     JOIN public.collection_jobs p ON p.job_id=l.parent_job_id
     JOIN public.collection_batches pb ON pb.batch_id=l.parent_batch_id
     JOIN public.collection_evaluation_rosters cr ON cr.batch_id=l.batch_id
     JOIN public.collection_evaluation_rosters pr ON pr.batch_id=l.parent_batch_id
     JOIN public.collection_governed_jobs pg ON pg.job_id=p.job_id
     JOIN public.collection_calls c ON c.job_id=p.job_id AND c.request_id='eval-0' AND c.provider='openrouter'
     JOIN public.collection_call_receipts r ON r.job_id=c.job_id AND r.request_id=c.request_id
     JOIN public.collection_vault_dispatches d ON d.job_id=c.job_id AND d.request_id=c.request_id
     WHERE l.batch_id=NEW.batch_id AND l.slot=NEW.slot AND l.parent_attempt=1
       AND l.first_recovery_turn=0
       AND l.workflow_depth=CASE l.batch_id WHEN %L THEN 2 WHEN %L THEN 2 WHEN %L THEN 4 END
       AND l.per_turn_provider_caps_microusd=CASE l.batch_id
            WHEN %L THEN ARRAY[1489,1802]::bigint[]
            WHEN %L THEN ARRAY[1583,2022]::bigint[]
            WHEN %L THEN ARRAY[24024,28201,32379,36557]::bigint[] END
       AND NEW.model=CASE l.batch_id WHEN %L THEN 'thinkingmachines/inkling-2-mini'
             WHEN %L THEN 'mistralai/mistral-5-nano' WHEN %L THEN 'anthropic/claude-haiku-5.5' END
       AND p.status='failed' AND p.attempt=1 AND p.batch_id=l.parent_batch_id AND p.slot=l.parent_slot
       AND p.model=NEW.model
       AND p.network='finney' AND p.netuid=71
       AND pb.models->l.parent_slot IS NOT DISTINCT FROM to_jsonb(p.model)
       AND pb.scenario_ids->l.parent_slot IS NOT DISTINCT FROM to_jsonb(p.scenario_id)
       AND NEW.budget_microusd=(SELECT sum(cap) FROM unnest(l.per_turn_provider_caps_microusd) AS caps(cap))
       AND cr.route_map->>NEW.model=CASE l.batch_id WHEN %L THEN 'primeintellect/flex'
             WHEN %L THEN 'mistral/zdr' WHEN %L THEN 'google-vertex/global' END
       AND cr.route_map->>NEW.model=pr.route_map->>NEW.model AND pg.route=cr.route_map->>NEW.model
       AND r.http_status=CASE l.batch_id WHEN %L THEN 429 WHEN %L THEN 404 WHEN %L THEN 429 END
       AND r.cost_microusd IS NULL
       %s
   ) THEN RAISE EXCEPTION 'Sales recovery opening job lacks its exact signed parent link'; END IF;
 END IF;
$guard$,opening_ids,mini,nano,haiku,mini,nano,haiku,mini,nano,haiku,
        mini,nano,haiku,mini,nano,haiku,signature_check);

  -- Job roster census. Add only three two-slot rosters to the existing exact-size CASE.
  fn := 'public.collection_evaluation_job_guard_v1()'::regprocedure;
  SELECT pg_get_functiondef(p.oid),to_jsonb(p)-'prosrc' INTO STRICT body,attrs
    FROM pg_proc p WHERE p.oid=fn AND p.proowner='lab_arena_owner'::regrole AND p.prosecdef;
  marker := 'OR (CASE WHEN b.batch_id=';
  replacement := format('OR (CASE WHEN b.batch_id=%L THEN total<>2 WHEN b.batch_id=%L THEN total<>3 WHEN b.batch_id=%L THEN total<>6 WHEN b.batch_id=',mini,haiku,nano);
  IF cardinality(string_to_array(body,marker))<>2
     OR EXISTS (SELECT FROM unnest(ARRAY[mini,haiku,nano]) v WHERE strpos(body,v)>0) THEN
    RAISE EXCEPTION '1106 unexpected job-guard size predecessor';
  END IF;
  patched := replace(body,marker,replacement);
  marker := ' RETURN NEW;' || E'\nEND $function$';
  IF cardinality(string_to_array(patched,marker))<>2 THEN
    RAISE EXCEPTION '1106 unexpected job-guard tail';
  END IF;
  patched := replace(patched,marker,opening_job_check||marker);
  IF strpos(patched,format('WHEN b.batch_id=%L THEN total<>2',mini))=0
     OR strpos(patched,format('WHEN b.batch_id=%L THEN total<>3',haiku))=0
     OR strpos(patched,format('WHEN b.batch_id=%L THEN total<>6',nano))=0
     OR strpos(patched,opening_job_check)=0
     OR (SELECT to_jsonb(p)-'prosrc' FROM pg_proc p WHERE p.oid=fn) IS DISTINCT FROM attrs THEN
    RAISE EXCEPTION '1106 job-guard roster or authority differs';
  END IF;
  EXECUTE patched;

  -- The provider wire is parent-bound. Only exact linked child jobs are remapped.
  opening_consume_check := format($guard$
 IF p_batch IN (%s) THEN RETURN NULL; END IF;
 IF EXISTS (SELECT FROM public.collection_jobs x WHERE x.job_id=p_job AND x.batch_id IN (%s)) THEN
   IF NOT EXISTS (
     SELECT FROM public.collection_jobs x
     JOIN public.collection_evaluation_recovery_links l ON l.batch_id=x.batch_id AND l.slot=x.slot
     JOIN public.collection_jobs p ON p.job_id=l.parent_job_id
     JOIN public.collection_batches pb ON pb.batch_id=l.parent_batch_id
     JOIN public.collection_evaluation_rosters cr ON cr.batch_id=l.batch_id
     JOIN public.collection_evaluation_rosters pr ON pr.batch_id=l.parent_batch_id
     JOIN public.collection_governed_jobs pg ON pg.job_id=p.job_id
     JOIN public.collection_calls c ON c.job_id=p.job_id AND c.request_id='eval-0' AND c.provider='openrouter'
     JOIN public.collection_call_receipts r ON r.job_id=c.job_id AND r.request_id=c.request_id
     JOIN public.collection_vault_dispatches d ON d.job_id=c.job_id AND d.request_id=c.request_id
     WHERE x.job_id=p_job AND x.mode='live' AND x.status='running' AND x.attempt=1
       AND x.lease_token_hash=p_lease AND x.miner_hotkey=p_hotkey AND x.model=p_model
       AND x.lease_expires_at>clock_timestamp()
       AND l.batch_id IN (%s) AND l.slot IN (0,1) AND l.parent_attempt=1
       AND l.first_recovery_turn=0
       AND l.workflow_depth=CASE l.batch_id WHEN %L THEN 2 WHEN %L THEN 2 WHEN %L THEN 4 END
       AND l.per_turn_provider_caps_microusd=CASE l.batch_id
            WHEN %L THEN ARRAY[1489,1802]::bigint[]
            WHEN %L THEN ARRAY[1583,2022]::bigint[]
            WHEN %L THEN ARRAY[24024,28201,32379,36557]::bigint[] END
       AND x.model=CASE l.batch_id WHEN %L THEN 'thinkingmachines/inkling-2-mini'
            WHEN %L THEN 'mistralai/mistral-5-nano' WHEN %L THEN 'anthropic/claude-haiku-5.5' END
       AND x.budget_microusd=(SELECT sum(cap) FROM unnest(l.per_turn_provider_caps_microusd) AS caps(cap))
       AND p.status='failed' AND p.attempt=1 AND p.batch_id=l.parent_batch_id AND p.slot=l.parent_slot
       AND p.model=x.model AND p.network='finney' AND p.netuid=71
       AND pb.models->l.parent_slot IS NOT DISTINCT FROM to_jsonb(p.model)
       AND pb.scenario_ids->l.parent_slot IS NOT DISTINCT FROM to_jsonb(p.scenario_id)
       AND p_batch=l.parent_batch_id AND p_scenario=p.scenario_id
       AND p_hash IS NOT DISTINCT FROM CASE WHEN turn_number=0 THEN l.parent_request_hash ELSE p_hash END
       AND cr.route_map->>x.model=CASE l.batch_id WHEN %L THEN 'primeintellect/flex'
            WHEN %L THEN 'mistral/zdr' WHEN %L THEN 'google-vertex/global' END
       AND cr.route_map->>x.model=pr.route_map->>x.model AND pg.route=cr.route_map->>x.model
       AND turn_number < l.workflow_depth
       AND r.http_status=CASE l.batch_id WHEN %L THEN 429 WHEN %L THEN 404 WHEN %L THEN 429 END
       AND r.cost_microusd IS NULL
       %s
   ) THEN RETURN NULL; END IF;
   SELECT x.* INTO j FROM public.collection_jobs x WHERE x.job_id=p_job;
   p_batch:=j.batch_id;
   p_scenario:=j.scenario_id;
 END IF;
$guard$,opening_ids,opening_ids,opening_ids,mini,nano,haiku,mini,nano,haiku,mini,nano,haiku,
        mini,nano,haiku,mini,nano,haiku,signature_check);

  fn := 'public.collection_consume_evaluation_request_v1(uuid,text,text,text,text,text,text,text,bigint,uuid,text,text,text,text)'::regprocedure;
  SELECT pg_get_functiondef(p.oid),to_jsonb(p)-'prosrc' INTO STRICT body,attrs
    FROM pg_proc p WHERE p.oid=fn AND p.proowner='lab_arena_owner'::regrole AND p.prosecdef;
  marker := 'turn_number:=substring(p_request from 6)::integer;';
  IF cardinality(string_to_array(body,marker))<>2 THEN
    RAISE EXCEPTION '1106 unexpected evaluation-consumer request parser';
  END IF;
  patched := replace(body,marker,marker||E'\n'||opening_consume_check);
  marker := 'OR (CASE WHEN b.batch_id=';
  replacement := format('OR (CASE WHEN b.batch_id=%L THEN total<>2 WHEN b.batch_id=%L THEN total<>3 WHEN b.batch_id=%L THEN total<>6 WHEN b.batch_id=',mini,haiku,nano);
  IF cardinality(string_to_array(patched,marker))<>2 THEN
    RAISE EXCEPTION '1106 unexpected evaluation-consumer size predecessor';
  END IF;
  patched := replace(patched,marker,replacement);
  marker := 'IF turn_number >= (CASE WHEN b.batch_id=';
  replacement := format('IF turn_number >= (CASE WHEN b.batch_id=%L THEN 2 WHEN b.batch_id=%L THEN 2 WHEN b.batch_id=%L THEN 4 WHEN b.batch_id=',mini,nano,haiku);
  IF cardinality(string_to_array(patched,marker))<>2 THEN
    RAISE EXCEPTION '1106 unexpected evaluation-consumer depth predecessor';
  END IF;
  patched := replace(patched,marker,replacement);
  IF strpos(patched,format('WHEN b.batch_id=%L THEN total<>2',mini))=0
     OR strpos(patched,format('WHEN b.batch_id=%L THEN total<>3',haiku))=0
     OR strpos(patched,format('WHEN b.batch_id=%L THEN total<>6',nano))=0
     OR strpos(patched,format('WHEN b.batch_id=%L THEN 2',mini))=0
     OR strpos(patched,format('WHEN b.batch_id=%L THEN 4',haiku))=0
     OR strpos(patched,format('WHEN b.batch_id=%L THEN 2',nano))=0
     OR strpos(patched,opening_consume_check)=0
     OR (SELECT to_jsonb(p)-'prosrc' FROM pg_proc p WHERE p.oid=fn) IS DISTINCT FROM attrs THEN
    RAISE EXCEPTION '1106 evaluation-consumer roster or authority differs';
  END IF;
  EXECUTE patched;

  -- Preserve the existing Mini Flex deny-list, allowing only its linked child batch.
  fn := 'public.collection_dispatch_vault_reservation_v1(uuid,text,text,text,text,text,text,text,bigint,uuid)'::regprocedure;
  SELECT pg_get_functiondef(p.oid),to_jsonb(p)-'prosrc' INTO STRICT body,attrs
    FROM pg_proc p WHERE p.oid=fn AND p.proowner='lab_arena_owner'::regrole AND p.prosecdef;
  marker := format('(p_model=%L AND p_route=%L AND j.batch_id NOT IN (',
                   'thinkingmachines/inkling-2-mini','primeintellect/flex');
  IF cardinality(string_to_array(body,marker))<>2
     OR strpos(body,mini)>0 OR strpos(body,haiku)>0 OR strpos(body,nano)>0 THEN
    RAISE EXCEPTION '1106 unexpected Mini Flex dispatch predecessor';
  END IF;
  patched := replace(body,marker,marker||quote_literal(mini)||',');
  IF cardinality(string_to_array(patched,mini))<>2
     OR (SELECT to_jsonb(p)-'prosrc' FROM pg_proc p WHERE p.oid=fn) IS DISTINCT FROM attrs THEN
    RAISE EXCEPTION '1106 Mini Flex dispatch authority or allowlist differs';
  END IF;
  EXECUTE patched;

  -- Return immutable native parent proof only with an exact opening child job.
  fn := 'public.collection_governed_claim_v1(uuid,text,text,text,text,jsonb,jsonb,jsonb,jsonb,text,text,bigint,jsonb)'::regprocedure;
  SELECT pg_get_functiondef(p.oid),to_jsonb(p)-'prosrc' INTO STRICT body,attrs
    FROM pg_proc p WHERE p.oid=fn AND p.proowner='lab_arena_owner'::regrole AND p.prosecdef;
  claim_before := $before$RETURN ((CASE WHEN job.reward_rate_bps IS NULL THEN to_jsonb(job)-'reward_rate_bps' ELSE to_jsonb(job) END)-'lease_token_hash') || jsonb_build_object('owner_coldkey',
   (SELECT owner_coldkey FROM public.collection_registrations WHERE registration_id=job.registration_id));$before$;
  claim_after := format($after$RETURN (
   (((CASE WHEN job.reward_rate_bps IS NULL THEN to_jsonb(job)-'reward_rate_bps' ELSE to_jsonb(job) END)-'lease_token_hash')
      || jsonb_build_object('owner_coldkey',
         (SELECT owner_coldkey FROM public.collection_registrations WHERE registration_id=job.registration_id)))
      || CASE WHEN job.batch_id IN (%s) AND job.slot IN (0,1)
              AND EXISTS (SELECT FROM public.collection_evaluation_recovery_links l
                           WHERE l.batch_id=job.batch_id AND l.slot=job.slot)
         THEN jsonb_build_object('sales_recovery_link',
              (SELECT to_jsonb(l)-'created_at' FROM public.collection_evaluation_recovery_links l
                WHERE l.batch_id=job.batch_id AND l.slot=job.slot))
         ELSE '{}'::jsonb END
  );$after$,opening_ids);
  IF cardinality(string_to_array(body,claim_after))=3 THEN
    patched:=body;
  ELSIF cardinality(string_to_array(body,claim_before))=3 THEN
    patched := replace(body,claim_before,claim_after);
    IF cardinality(string_to_array(patched,claim_after))<>3 THEN
      RAISE EXCEPTION '1106 governed-claim result proof count differs';
    END IF;
  ELSE
    RAISE EXCEPTION '1106 unexpected governed-claim result predecessor';
  END IF;
  IF (SELECT to_jsonb(p)-'prosrc' FROM pg_proc p WHERE p.oid=fn) IS DISTINCT FROM attrs THEN
    RAISE EXCEPTION '1106 governed-claim authority changed';
  END IF;
  IF patched<>body THEN EXECUTE patched; END IF;
END
$patch$;

DO $postflight$
DECLARE
  mini constant text := 'pool-940634e5196116921625d2618760ca0209d4a1434d198db0cc913e9849a54966';
  haiku constant text := 'pool-8a7189834851fcb6d409c6a1add1810aa91f4a0d2849ca5c0bf4f5aa1885b246';
  nano constant text := 'pool-49c8d0d6909eac686107271e2d6577beae7e071c4c27d342941d2ef027b79609';
BEGIN
  IF EXISTS (SELECT FROM arena_ops.approved_scopes
              WHERE purpose LIKE 'Sales 1000 recovery32 disabled group %' AND enabled)
     OR (SELECT count(*) FROM public.collection_selected_slots WHERE batch_id IN (mini,haiku,nano)) <> 0
     OR (SELECT count(*) FROM public.collection_jobs WHERE batch_id IN (mini,haiku,nano)) <> 0
     OR (SELECT count(*) FROM public.collection_evaluation_recovery_links
          WHERE batch_id IN (mini,haiku,nano) AND slot IN (0,1)) <> 6 THEN
    RAISE EXCEPTION '1106 changed held recovery work or enabled a scope';
  END IF;
END
$postflight$;
COMMIT;
