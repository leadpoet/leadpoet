-- Extend #468 guards to 21 first-turn rows. No release.
BEGIN;
SET LOCAL search_path=pg_catalog;
SET LOCAL lock_timeout='5s';
SET LOCAL statement_timeout='60s';
SELECT pg_advisory_xact_lock(hashtextextended('lab-arena-claim-control',0));
SELECT pg_advisory_xact_lock(hashtextextended('collection_claim:finney:71',0));

CREATE TEMP TABLE pg_temp.sales_recovery32_tail_expected (
 batch_id text NOT NULL, slot integer NOT NULL, scenario_id text NOT NULL,
 model text NOT NULL, route text NOT NULL, depth integer NOT NULL, caps bigint[] NOT NULL,
 PRIMARY KEY(batch_id,slot)) ON COMMIT DROP;
INSERT INTO pg_temp.sales_recovery32_tail_expected VALUES
 ('pool-49c8d0d6909eac686107271e2d6577beae7e071c4c27d342941d2ef027b79609',2,'SalesRecovery32d2t0-s3','mistralai/mistral-5-nano','mistral/zdr',2,ARRAY[1583,2022]::bigint[]),
 ('pool-49c8d0d6909eac686107271e2d6577beae7e071c4c27d342941d2ef027b79609',3,'SalesRecovery32d2t0-s4','mistralai/mistral-5-nano','mistral/zdr',2,ARRAY[1583,2022]::bigint[]),
 ('pool-49c8d0d6909eac686107271e2d6577beae7e071c4c27d342941d2ef027b79609',4,'SalesRecovery32d2t0-s5','mistralai/mistral-5-nano','mistral/zdr',2,ARRAY[1583,2022]::bigint[]),
 ('pool-49c8d0d6909eac686107271e2d6577beae7e071c4c27d342941d2ef027b79609',5,'SalesRecovery32d2t0-s6','mistralai/mistral-5-nano','mistral/zdr',2,ARRAY[1583,2022]::bigint[]),
 ('pool-8a7189834851fcb6d409c6a1add1810aa91f4a0d2849ca5c0bf4f5aa1885b246',2,'SalesRecovery32d4t0-s3','anthropic/claude-haiku-5.5','google-vertex/global',4,ARRAY[24024,28201,32379,36557]::bigint[]),
 ('pool-54b5fed92d9ec393daee7ae240f66cb5fe754a8175c3b48d25ac706aa4cc4635',0,'SalesRecovery32d1t0-s1','mistralai/mistral-5-nano','mistral/zdr',1,ARRAY[1583]::bigint[]),
 ('pool-54b5fed92d9ec393daee7ae240f66cb5fe754a8175c3b48d25ac706aa4cc4635',1,'SalesRecovery32d1t0-s2','mistralai/mistral-5-nano','mistral/zdr',1,ARRAY[1583]::bigint[]),
 ('pool-54b5fed92d9ec393daee7ae240f66cb5fe754a8175c3b48d25ac706aa4cc4635',2,'SalesRecovery32d1t0-s3','mistralai/mistral-5-nano','mistral/zdr',1,ARRAY[1583]::bigint[]),
 ('pool-54b5fed92d9ec393daee7ae240f66cb5fe754a8175c3b48d25ac706aa4cc4635',3,'SalesRecovery32d1t0-s4','mistralai/mistral-5-nano','mistral/zdr',1,ARRAY[1583]::bigint[]),
 ('pool-54b5fed92d9ec393daee7ae240f66cb5fe754a8175c3b48d25ac706aa4cc4635',4,'SalesRecovery32d1t0-s5','mistralai/mistral-5-nano','mistral/zdr',1,ARRAY[1583]::bigint[]),
 ('pool-54b5fed92d9ec393daee7ae240f66cb5fe754a8175c3b48d25ac706aa4cc4635',5,'SalesRecovery32d1t0-s6','mistralai/mistral-5-nano','mistral/zdr',1,ARRAY[1583]::bigint[]),
 ('pool-54b5fed92d9ec393daee7ae240f66cb5fe754a8175c3b48d25ac706aa4cc4635',6,'SalesRecovery32d1t0-s7','mistralai/mistral-5-nano','mistral/zdr',1,ARRAY[1583]::bigint[]),
 ('pool-54b5fed92d9ec393daee7ae240f66cb5fe754a8175c3b48d25ac706aa4cc4635',7,'SalesRecovery32d1t0-s8','mistralai/mistral-5-nano','mistral/zdr',1,ARRAY[1583]::bigint[]),
 ('pool-54b5fed92d9ec393daee7ae240f66cb5fe754a8175c3b48d25ac706aa4cc4635',8,'SalesRecovery32d1t0-s9','mistralai/mistral-5-nano','mistral/zdr',1,ARRAY[1583]::bigint[]),
 ('pool-54b5fed92d9ec393daee7ae240f66cb5fe754a8175c3b48d25ac706aa4cc4635',9,'SalesRecovery32d1t0-s10','mistralai/mistral-5-nano','mistral/zdr',1,ARRAY[1583]::bigint[]),
 ('pool-72b41e597cb569bf5589677cfea6bac91cddbaf236aa48c974b44cbf7fd9d9b8',0,'SalesRecovery32d1t0-s1','thinkingmachines/inkling-2-mini','primeintellect/flex',1,ARRAY[1489]::bigint[]),
 ('pool-72b41e597cb569bf5589677cfea6bac91cddbaf236aa48c974b44cbf7fd9d9b8',1,'SalesRecovery32d1t0-s2','thinkingmachines/inkling-2-mini','primeintellect/flex',1,ARRAY[1489]::bigint[]),
 ('pool-72b41e597cb569bf5589677cfea6bac91cddbaf236aa48c974b44cbf7fd9d9b8',2,'SalesRecovery32d1t0-s3','thinkingmachines/inkling-2-mini','primeintellect/flex',1,ARRAY[1489]::bigint[]),
 ('pool-72b41e597cb569bf5589677cfea6bac91cddbaf236aa48c974b44cbf7fd9d9b8',3,'SalesRecovery32d1t0-s4','thinkingmachines/inkling-2-mini','primeintellect/flex',1,ARRAY[1489]::bigint[]),
 ('pool-01a4b21f7e0807e03b1952b754e342af66b8f4c8527662e6c1e0fce5a4712b29',0,'SalesRecovery32d2t0-s1','anthropic/claude-haiku-5.5','google-vertex/global',2,ARRAY[24024,28201]::bigint[]),
 ('pool-01a4b21f7e0807e03b1952b754e342af66b8f4c8527662e6c1e0fce5a4712b29',1,'SalesRecovery32d2t0-s2','anthropic/claude-haiku-5.5','google-vertex/global',2,ARRAY[24024,28201]::bigint[]);

DO $preflight$
DECLARE
 mini constant text := 'pool-940634e5196116921625d2618760ca0209d4a1434d198db0cc913e9849a54966';
 haiku constant text := 'pool-8a7189834851fcb6d409c6a1add1810aa91f4a0d2849ca5c0bf4f5aa1885b246';
 nano constant text := 'pool-49c8d0d6909eac686107271e2d6577beae7e071c4c27d342941d2ef027b79609';
BEGIN
 IF (SELECT count(*) FROM pg_temp.sales_recovery32_tail_expected)<>21
    OR (SELECT count(*) FROM public.collection_evaluation_recovery_links)<>32
    OR (SELECT count(*) FROM public.collection_evaluation_recovery_links WHERE first_recovery_turn>0)<>5
    OR (SELECT count(*) FROM public.collection_evaluation_recovery_links l
         JOIN pg_temp.sales_recovery32_tail_expected t USING(batch_id,slot)
         JOIN public.collection_jobs p ON p.job_id=l.parent_job_id
         JOIN public.collection_batches pb ON pb.batch_id=l.parent_batch_id
         JOIN public.collection_batches cb ON cb.batch_id=l.batch_id
         JOIN public.collection_evaluation_rosters cr ON cr.batch_id=l.batch_id
         JOIN public.collection_evaluation_rosters pr ON pr.batch_id=l.parent_batch_id
         JOIN public.collection_governed_jobs pg ON pg.job_id=p.job_id
         JOIN public.collection_calls c ON c.job_id=p.job_id AND c.request_id='eval-0' AND c.provider='openrouter'
         JOIN public.collection_call_receipts r ON r.job_id=c.job_id AND r.request_id=c.request_id
         JOIN public.collection_vault_dispatches d ON d.job_id=c.job_id AND d.request_id=c.request_id
        WHERE l.parent_attempt=1 AND l.first_recovery_turn=0 AND l.workflow_depth=t.depth
          AND l.per_turn_provider_caps_microusd=t.caps AND p.status='failed' AND p.attempt=1
          AND p.batch_id=l.parent_batch_id AND p.slot=l.parent_slot AND p.model=t.model
          AND p.network='finney' AND p.netuid=71
          AND cb.models->l.slot IS NOT DISTINCT FROM to_jsonb(t.model) AND cb.scenario_ids->>l.slot=t.scenario_id
          AND cr.route_map->>t.model=t.route AND pr.route_map->>t.model=t.route AND pg.route=t.route
          AND r.http_status=CASE t.model WHEN 'mistralai/mistral-5-nano' THEN 404 ELSE 429 END
          AND r.cost_microusd IS NULL AND c.request_hash=l.parent_request_hash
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
          AND d.receipt#>>'{document,generation_id}'=r.provider_id)<>21
    OR EXISTS (SELECT FROM pg_temp.sales_recovery32_tail_expected t
                JOIN public.collection_selected_slots s USING(batch_id,slot))
    OR EXISTS (SELECT FROM pg_temp.sales_recovery32_tail_expected t
                JOIN public.collection_jobs j USING(batch_id,slot))
    OR NOT public.collection_evaluation_canary_complete_v1(mini)
    OR NOT public.collection_evaluation_canary_complete_v1(haiku)
    OR NOT public.collection_evaluation_canary_complete_v1(nano)
    OR (SELECT count(*) FROM public.collection_evaluation_recovery_links l
          JOIN public.collection_jobs j ON j.batch_id=l.batch_id AND j.slot=l.slot
         WHERE l.batch_id=ANY(ARRAY[mini,haiku,nano]) AND l.slot IN(0,1) AND l.first_recovery_turn=0
           AND j.status='accepted' AND j.finished_at IS NOT NULL AND j.artifact_sha256 IS NOT NULL
           AND public.collection_verified_generator_bill_v1(j.job_id) IS NOT NULL)<>6
    OR (SELECT count(*) FROM arena_ops.approved_scopes a
          JOIN (VALUES
            ('Sales 1000 recovery32 disabled group 1 tail',2,104450::bigint),
            ('Sales 1000 recovery32 disabled group 4 tail',4,14420::bigint),
            ('Sales 1000 recovery32 disabled group 5 tail',10,15830::bigint),
            ('Sales 1000 recovery32 disabled group 6 tail',4,5956::bigint),
            ('Sales 1000 recovery32 disabled group 9 tail',1,121161::bigint)) e(purpose,slot_count,cap)
            ON a.purpose=e.purpose AND a.slot_count=e.slot_count AND a.max_spend_microusd=e.cap
         WHERE NOT a.enabled)<>5
    OR EXISTS (SELECT FROM arena_ops.approved_scopes a
                JOIN (VALUES ('Sales 1000 recovery32 disabled group 1 tail'),
                             ('Sales 1000 recovery32 disabled group 4 tail'),
                             ('Sales 1000 recovery32 disabled group 5 tail'),
                             ('Sales 1000 recovery32 disabled group 6 tail'),
                             ('Sales 1000 recovery32 disabled group 9 tail')) e(purpose) USING(purpose)
                WHERE a.enabled)
    OR EXISTS (SELECT FROM arena_ops.priority_audit p JOIN arena_ops.approved_scopes a USING(scope_sha256)
                WHERE a.purpose IN ('Sales 1000 recovery32 disabled group 1 tail',
                                    'Sales 1000 recovery32 disabled group 4 tail',
                                    'Sales 1000 recovery32 disabled group 5 tail',
                                    'Sales 1000 recovery32 disabled group 6 tail',
                                    'Sales 1000 recovery32 disabled group 9 tail'))
 THEN RAISE EXCEPTION '1109 requires six billed opening canaries and exact untouched first-turn links'; END IF;
END
$preflight$;

DO $synthetic_scope$
DECLARE
 nano constant text := 'pool-49c8d0d6909eac686107271e2d6577beae7e071c4c27d342941d2ef027b79609';
 haiku constant text := 'pool-8a7189834851fcb6d409c6a1add1810aa91f4a0d2849ca5c0bf4f5aa1885b246';
 new_nano constant text := 'pool-54b5fed92d9ec393daee7ae240f66cb5fe754a8175c3b48d25ac706aa4cc4635';
 new_mini constant text := 'pool-72b41e597cb569bf5589677cfea6bac91cddbaf236aa48c974b44cbf7fd9d9b8';
 new_haiku constant text := 'pool-01a4b21f7e0807e03b1952b754e342af66b8f4c8527662e6c1e0fce5a4712b29';
 expression text;
BEGIN
 SELECT pg_get_expr(conbin,conrelid) INTO STRICT expression FROM pg_constraint
  WHERE conrelid='public.collection_jobs'::regclass AND conname='collection_synthetic_key_scope' AND contype='c';
 IF strpos(expression,new_nano)>0 OR strpos(expression,new_mini)>0 OR strpos(expression,new_haiku)>0 THEN
   IF strpos(expression,new_nano)=0 OR strpos(expression,new_mini)=0 OR strpos(expression,new_haiku)=0
      OR strpos(expression,'SalesRecovery32d1t0-s')=0
      OR cardinality(string_to_array(expression,nano))<>3
      OR cardinality(string_to_array(expression,haiku))<>3 THEN
     RAISE EXCEPTION '1109 partial or unexpected synthetic-key predecessor';
   END IF;
 ELSE
   ALTER TABLE public.collection_jobs DROP CONSTRAINT collection_synthetic_key_scope;
   EXECUTE format($check$ALTER TABLE public.collection_jobs
     ADD CONSTRAINT collection_synthetic_key_scope CHECK ((%s)
       OR (batch_id=%L AND mode='live' AND slot BETWEEN 2 AND 5 AND attempt=1
           AND scenario_id='SalesRecovery32d2t0-s'||(slot+1)::text
           AND model='mistralai/mistral-5-nano' AND budget_microusd=3605
           AND deepline_key_id IS NULL AND reward_rate_bps IS NOT DISTINCT FROM 13000)
       OR (batch_id=%L AND mode='live' AND slot=2 AND attempt=1
           AND scenario_id='SalesRecovery32d4t0-s3'
           AND model='anthropic/claude-haiku-5.5' AND budget_microusd=121161
           AND deepline_key_id IS NULL AND reward_rate_bps IS NOT DISTINCT FROM 13000)
       OR (batch_id=%L AND mode='live' AND slot BETWEEN 0 AND 9 AND attempt=1
           AND scenario_id='SalesRecovery32d1t0-s'||(slot+1)::text
           AND model='mistralai/mistral-5-nano' AND budget_microusd=1583
           AND deepline_key_id IS NULL AND reward_rate_bps IS NOT DISTINCT FROM 13000)
       OR (batch_id=%L AND mode='live' AND slot BETWEEN 0 AND 3 AND attempt=1
           AND scenario_id='SalesRecovery32d1t0-s'||(slot+1)::text
           AND model='thinkingmachines/inkling-2-mini' AND budget_microusd=1489
           AND deepline_key_id IS NULL AND reward_rate_bps IS NOT DISTINCT FROM 13000)
       OR (batch_id=%L AND mode='live' AND slot BETWEEN 0 AND 1 AND attempt=1
           AND scenario_id='SalesRecovery32d2t0-s'||(slot+1)::text
           AND model='anthropic/claude-haiku-5.5' AND budget_microusd=52225
           AND deepline_key_id IS NULL AND reward_rate_bps IS NOT DISTINCT FROM 13000)) NOT VALID$check$,
       expression,nano,haiku,new_nano,new_mini,new_haiku);
   ALTER TABLE public.collection_jobs VALIDATE CONSTRAINT collection_synthetic_key_scope;
 END IF;
END
$synthetic_scope$;

DO $guard_patch$
DECLARE
 mini constant text := 'pool-940634e5196116921625d2618760ca0209d4a1434d198db0cc913e9849a54966';
 haiku constant text := 'pool-8a7189834851fcb6d409c6a1add1810aa91f4a0d2849ca5c0bf4f5aa1885b246';
 nano constant text := 'pool-49c8d0d6909eac686107271e2d6577beae7e071c4c27d342941d2ef027b79609';
 new_nano constant text := 'pool-54b5fed92d9ec393daee7ae240f66cb5fe754a8175c3b48d25ac706aa4cc4635';
 new_mini constant text := 'pool-72b41e597cb569bf5589677cfea6bac91cddbaf236aa48c974b44cbf7fd9d9b8';
 new_haiku constant text := 'pool-01a4b21f7e0807e03b1952b754e342af66b8f4c8527662e6c1e0fce5a4712b29';
 open_ids text;
 fn regprocedure;
 body text;
 patched text;
 attrs jsonb;
 marker text;
 replacement text;
 tail_job_check text;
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
BEGIN
 open_ids:=format('%L,%L,%L',mini,haiku,nano);
 tail_job_check:=format($guard$
 IF ((NEW.batch_id=%L AND NEW.slot BETWEEN 2 AND 5)
     OR (NEW.batch_id=%L AND NEW.slot=2)
     OR (NEW.batch_id=%L AND NEW.slot BETWEEN 0 AND 9)
     OR (NEW.batch_id=%L AND NEW.slot BETWEEN 0 AND 3)
     OR (NEW.batch_id=%L AND NEW.slot BETWEEN 0 AND 1)) THEN
   IF NEW.mode<>'live' OR NEW.network<>'finney' OR NEW.netuid<>71 OR NEW.attempt IS DISTINCT FROM 1
      OR NEW.deepline_key_id IS NOT NULL OR NEW.reward_rate_bps IS DISTINCT FROM 13000
      OR NOT EXISTS (
       SELECT FROM public.collection_evaluation_recovery_links l
       JOIN public.collection_jobs p ON p.job_id=l.parent_job_id
       JOIN public.collection_batches pb ON pb.batch_id=l.parent_batch_id
       JOIN public.collection_batches cb ON cb.batch_id=l.batch_id
       JOIN public.collection_evaluation_rosters cr ON cr.batch_id=l.batch_id
       JOIN public.collection_evaluation_rosters pr ON pr.batch_id=l.parent_batch_id
       JOIN public.collection_governed_jobs pg ON pg.job_id=p.job_id
       JOIN public.collection_calls c ON c.job_id=p.job_id AND c.request_id='eval-0' AND c.provider='openrouter'
       JOIN public.collection_call_receipts r ON r.job_id=c.job_id AND r.request_id=c.request_id
       JOIN public.collection_vault_dispatches d ON d.job_id=c.job_id AND d.request_id=c.request_id
       WHERE l.batch_id=NEW.batch_id AND l.slot=NEW.slot AND l.parent_attempt=1 AND l.first_recovery_turn=0
         AND l.workflow_depth=CASE l.batch_id WHEN %L THEN 2 WHEN %L THEN 4 WHEN %L THEN 1 WHEN %L THEN 1 WHEN %L THEN 2 END
         AND l.per_turn_provider_caps_microusd=CASE l.batch_id
           WHEN %L THEN ARRAY[1583,2022]::bigint[] WHEN %L THEN ARRAY[24024,28201,32379,36557]::bigint[]
           WHEN %L THEN ARRAY[1583]::bigint[] WHEN %L THEN ARRAY[1489]::bigint[]
           WHEN %L THEN ARRAY[24024,28201]::bigint[] END
         AND NEW.model=CASE l.batch_id WHEN %L THEN 'mistralai/mistral-5-nano'
           WHEN %L THEN 'anthropic/claude-haiku-5.5' WHEN %L THEN 'mistralai/mistral-5-nano'
           WHEN %L THEN 'thinkingmachines/inkling-2-mini' WHEN %L THEN 'anthropic/claude-haiku-5.5' END
         AND NEW.budget_microusd=(SELECT sum(cap) FROM unnest(l.per_turn_provider_caps_microusd) AS caps(cap))
         AND NEW.scenario_id=format('SalesRecovery32d%%st0-s%%s',l.workflow_depth,l.slot+1)
         AND cb.models->NEW.slot IS NOT DISTINCT FROM to_jsonb(NEW.model)
         AND cb.scenario_ids->>NEW.slot=NEW.scenario_id
         AND p.status='failed' AND p.attempt=1 AND p.batch_id=l.parent_batch_id AND p.slot=l.parent_slot
         AND p.model=NEW.model AND p.network='finney' AND p.netuid=71
         AND pb.models->p.slot IS NOT DISTINCT FROM to_jsonb(p.model)
         AND pb.scenario_ids->>p.slot=p.scenario_id
         AND cr.route_map->>NEW.model=CASE NEW.model WHEN 'thinkingmachines/inkling-2-mini' THEN 'primeintellect/flex'
              WHEN 'mistralai/mistral-5-nano' THEN 'mistral/zdr' ELSE 'google-vertex/global' END
         AND pr.route_map->>NEW.model=cr.route_map->>NEW.model AND pg.route=cr.route_map->>NEW.model
         AND r.http_status=CASE NEW.model WHEN 'mistralai/mistral-5-nano' THEN 404 ELSE 429 END
         AND r.cost_microusd IS NULL AND c.request_hash=l.parent_request_hash
         %s
      ) THEN RAISE EXCEPTION 'Sales recovery tail job lacks its exact signed parent link'; END IF;
 END IF;
$guard$,nano,haiku,new_nano,new_mini,new_haiku,
   nano,haiku,new_nano,new_mini,new_haiku,
   nano,haiku,new_nano,new_mini,new_haiku,
   nano,haiku,new_nano,new_mini,new_haiku,signature_check);

 fn:='public.collection_evaluation_job_guard_v1()'::regprocedure;
 SELECT pg_get_functiondef(p.oid),to_jsonb(p)-'prosrc' INTO STRICT body,attrs
   FROM pg_proc p WHERE p.oid=fn AND p.proowner='lab_arena_owner'::regrole AND p.prosecdef;
 IF strpos(body,new_nano)>0 OR strpos(body,new_mini)>0 OR strpos(body,new_haiku)>0 THEN
   RAISE EXCEPTION '1109 recovery tail already partially installed in job guard';
 END IF;
 marker:='OR (CASE WHEN b.batch_id=';
 replacement:=format('OR (CASE WHEN b.batch_id=%L THEN total<>10 WHEN b.batch_id=%L THEN total<>4 WHEN b.batch_id=%L THEN total<>2 WHEN b.batch_id=',new_nano,new_mini,new_haiku);
 IF cardinality(string_to_array(body,marker))<>2 THEN RAISE EXCEPTION '1109 unexpected job roster census'; END IF;
 patched:=replace(body,marker,replacement);
 marker:=format('IF NEW.batch_id IN (%s) THEN',open_ids);
 replacement:=format('IF NEW.batch_id IN (%s) AND NEW.slot IN (0,1) THEN',open_ids);
 IF cardinality(string_to_array(patched,marker))<>2 THEN RAISE EXCEPTION '1109 unexpected opening guard'; END IF;
 patched:=replace(patched,marker,replacement);
 marker:=' RETURN NEW;'||E'\nEND $function$';
 IF cardinality(string_to_array(patched,marker))<>2 THEN RAISE EXCEPTION '1109 unexpected job-guard tail'; END IF;
 patched:=replace(patched,marker,tail_job_check||marker);
 IF strpos(patched,tail_job_check)=0 OR strpos(patched,new_nano)=0 OR strpos(patched,new_mini)=0
    OR strpos(patched,new_haiku)=0
    OR (SELECT to_jsonb(p)-'prosrc' FROM pg_proc p WHERE p.oid=fn) IS DISTINCT FROM attrs THEN
   RAISE EXCEPTION '1109 job-guard patch verification failed';
 END IF;
 EXECUTE patched;
END
$guard_patch$;

DO $consumer_patch$
DECLARE
 mini constant text := 'pool-940634e5196116921625d2618760ca0209d4a1434d198db0cc913e9849a54966';
 haiku constant text := 'pool-8a7189834851fcb6d409c6a1add1810aa91f4a0d2849ca5c0bf4f5aa1885b246';
 nano constant text := 'pool-49c8d0d6909eac686107271e2d6577beae7e071c4c27d342941d2ef027b79609';
 new_nano constant text := 'pool-54b5fed92d9ec393daee7ae240f66cb5fe754a8175c3b48d25ac706aa4cc4635';
 new_mini constant text := 'pool-72b41e597cb569bf5589677cfea6bac91cddbaf236aa48c974b44cbf7fd9d9b8';
 new_haiku constant text := 'pool-01a4b21f7e0807e03b1952b754e342af66b8f4c8527662e6c1e0fce5a4712b29';
 open_ids text;
 all_ids text;
 fn regprocedure;
 body text;
 patched text;
 attrs jsonb;
 marker text;
 replacement text;
 tail_consume_check text;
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
BEGIN
 open_ids:=format('%L,%L,%L',mini,haiku,nano);
 all_ids:=format('%L,%L,%L,%L,%L,%L',mini,haiku,nano,new_nano,new_mini,new_haiku);
tail_consume_check:=format($guard$
 IF EXISTS (SELECT FROM public.collection_jobs x WHERE x.job_id=p_job AND (
      (x.batch_id=%L AND x.slot BETWEEN 2 AND 5) OR (x.batch_id=%L AND x.slot=2)
      OR (x.batch_id=%L AND x.slot BETWEEN 0 AND 9) OR (x.batch_id=%L AND x.slot BETWEEN 0 AND 3)
      OR (x.batch_id=%L AND x.slot BETWEEN 0 AND 1))) THEN
   IF NOT EXISTS (
    SELECT FROM public.collection_jobs x
    JOIN public.collection_evaluation_recovery_links l ON l.batch_id=x.batch_id AND l.slot=x.slot
    JOIN public.collection_jobs p ON p.job_id=l.parent_job_id
    JOIN public.collection_batches pb ON pb.batch_id=l.parent_batch_id
    JOIN public.collection_batches cb ON cb.batch_id=l.batch_id
    JOIN public.collection_evaluation_rosters cr ON cr.batch_id=l.batch_id
    JOIN public.collection_evaluation_rosters pr ON pr.batch_id=l.parent_batch_id
    JOIN public.collection_governed_jobs pg ON pg.job_id=p.job_id
    JOIN public.collection_calls c ON c.job_id=p.job_id AND c.request_id='eval-0' AND c.provider='openrouter'
    JOIN public.collection_call_receipts r ON r.job_id=c.job_id AND r.request_id=c.request_id
    JOIN public.collection_vault_dispatches d ON d.job_id=c.job_id AND d.request_id=c.request_id
    WHERE x.job_id=p_job AND x.mode='live' AND x.status='running' AND x.attempt=1
      AND x.lease_token_hash=p_lease AND x.miner_hotkey=p_hotkey AND x.model=p_model
      AND x.lease_expires_at>clock_timestamp() AND l.parent_attempt=1 AND l.first_recovery_turn=0
      AND l.workflow_depth=CASE l.batch_id WHEN %L THEN 2 WHEN %L THEN 4 WHEN %L THEN 1 WHEN %L THEN 1 WHEN %L THEN 2 END
      AND l.per_turn_provider_caps_microusd=CASE l.batch_id
        WHEN %L THEN ARRAY[1583,2022]::bigint[] WHEN %L THEN ARRAY[24024,28201,32379,36557]::bigint[]
        WHEN %L THEN ARRAY[1583]::bigint[] WHEN %L THEN ARRAY[1489]::bigint[]
        WHEN %L THEN ARRAY[24024,28201]::bigint[] END
      AND x.model=CASE l.batch_id WHEN %L THEN 'mistralai/mistral-5-nano'
        WHEN %L THEN 'anthropic/claude-haiku-5.5' WHEN %L THEN 'mistralai/mistral-5-nano'
        WHEN %L THEN 'thinkingmachines/inkling-2-mini' WHEN %L THEN 'anthropic/claude-haiku-5.5' END
      AND x.budget_microusd=(SELECT sum(cap) FROM unnest(l.per_turn_provider_caps_microusd) AS caps(cap))
      AND x.scenario_id=format('SalesRecovery32d%%st0-s%%s',l.workflow_depth,l.slot+1)
      AND cb.models->x.slot IS NOT DISTINCT FROM to_jsonb(x.model)
      AND cb.scenario_ids->>x.slot=x.scenario_id
      AND p.status='failed' AND p.attempt=1 AND p.batch_id=l.parent_batch_id AND p.slot=l.parent_slot
      AND p.model=x.model AND p.network='finney' AND p.netuid=71
      AND pb.models->p.slot IS NOT DISTINCT FROM to_jsonb(p.model)
      AND pb.scenario_ids->>p.slot=p.scenario_id
      AND p_batch=l.parent_batch_id AND p_scenario=p.scenario_id
      AND p_hash IS NOT DISTINCT FROM CASE WHEN turn_number=0 THEN l.parent_request_hash ELSE p_hash END
      AND cr.route_map->>x.model=CASE x.model WHEN 'thinkingmachines/inkling-2-mini' THEN 'primeintellect/flex'
           WHEN 'mistralai/mistral-5-nano' THEN 'mistral/zdr' ELSE 'google-vertex/global' END
      AND pr.route_map->>x.model=cr.route_map->>x.model AND pg.route=cr.route_map->>x.model
      AND turn_number<l.workflow_depth
      AND r.http_status=CASE x.model WHEN 'mistralai/mistral-5-nano' THEN 404 ELSE 429 END
      AND r.cost_microusd IS NULL AND c.request_hash=l.parent_request_hash
      %s
   ) THEN RETURN NULL; END IF;
   SELECT x.* INTO j FROM public.collection_jobs x WHERE x.job_id=p_job;
   p_batch:=j.batch_id;
   p_scenario:=j.scenario_id;
 END IF;
$guard$,nano,haiku,new_nano,new_mini,new_haiku,
   nano,haiku,new_nano,new_mini,new_haiku,
   nano,haiku,new_nano,new_mini,new_haiku,
   nano,haiku,new_nano,new_mini,new_haiku,signature_check);

 fn:='public.collection_consume_evaluation_request_v1(uuid,text,text,text,text,text,text,text,bigint,uuid,text,text,text,text)'::regprocedure;
 SELECT pg_get_functiondef(p.oid),to_jsonb(p)-'prosrc' INTO STRICT body,attrs
   FROM pg_proc p WHERE p.oid=fn AND p.proowner='lab_arena_owner'::regrole AND p.prosecdef;
 IF strpos(body,new_nano)>0 OR strpos(body,new_mini)>0 OR strpos(body,new_haiku)>0 THEN
   RAISE EXCEPTION '1109 recovery tail already partially installed in consumer';
 END IF;
 marker:='turn_number:=substring(p_request from 6)::integer;';
 IF cardinality(string_to_array(body,marker))<>2 THEN RAISE EXCEPTION '1109 unexpected consumer parser'; END IF;
 patched:=body;
 marker:=format('IF p_batch IN (%s) THEN RETURN NULL; END IF;',open_ids);
 replacement:=format('IF p_batch IN (%s) THEN RETURN NULL; END IF;',all_ids);
 IF cardinality(string_to_array(patched,marker))<>2 THEN RAISE EXCEPTION '1109 unexpected opening direct guard'; END IF;
 patched:=replace(patched,marker,replacement);
 marker:=format('WHERE x.job_id=p_job AND x.batch_id IN (%s)',open_ids);
 replacement:=marker||' AND x.slot IN (0,1)';
 IF cardinality(string_to_array(patched,marker))<>2 THEN RAISE EXCEPTION '1109 unexpected opening child lookup'; END IF;
 patched:=replace(patched,marker,replacement);
 marker:='IF NOT EXISTS (SELECT FROM public.collection_evaluation_rosters WHERE batch_id=p_batch)';
 IF cardinality(string_to_array(patched,marker))<>2 THEN RAISE EXCEPTION '1109 unexpected consumer roster gate'; END IF;
 patched:=replace(patched,marker,tail_consume_check||E'\n'||marker);
 marker:='OR (CASE WHEN b.batch_id=';
 replacement:=format('OR (CASE WHEN b.batch_id=%L THEN total<>10 WHEN b.batch_id=%L THEN total<>4 WHEN b.batch_id=%L THEN total<>2 WHEN b.batch_id=',new_nano,new_mini,new_haiku);
 IF cardinality(string_to_array(patched,marker))<>2 THEN RAISE EXCEPTION '1109 unexpected consumer size census'; END IF;
 patched:=replace(patched,marker,replacement);
 marker:='IF turn_number >= (CASE WHEN b.batch_id=';
 replacement:=format('IF turn_number >= (CASE WHEN b.batch_id=%L THEN 1 WHEN b.batch_id=%L THEN 1 WHEN b.batch_id=%L THEN 2 WHEN b.batch_id=',new_nano,new_mini,new_haiku);
 IF cardinality(string_to_array(patched,marker))<>2 THEN RAISE EXCEPTION '1109 unexpected consumer depth census'; END IF;
 patched:=replace(patched,marker,replacement);
 IF strpos(patched,tail_consume_check)=0 OR strpos(patched,new_nano)=0 OR strpos(patched,new_mini)=0
    OR strpos(patched,new_haiku)=0
    OR (SELECT to_jsonb(p)-'prosrc' FROM pg_proc p WHERE p.oid=fn) IS DISTINCT FROM attrs THEN
   RAISE EXCEPTION '1109 consumer patch verification failed';
 END IF;
 EXECUTE patched;
END
$consumer_patch$;

DO $result_route_patch$
DECLARE
 mini constant text := 'pool-940634e5196116921625d2618760ca0209d4a1434d198db0cc913e9849a54966';
 haiku constant text := 'pool-8a7189834851fcb6d409c6a1add1810aa91f4a0d2849ca5c0bf4f5aa1885b246';
 nano constant text := 'pool-49c8d0d6909eac686107271e2d6577beae7e071c4c27d342941d2ef027b79609';
 new_nano constant text := 'pool-54b5fed92d9ec393daee7ae240f66cb5fe754a8175c3b48d25ac706aa4cc4635';
 new_mini constant text := 'pool-72b41e597cb569bf5589677cfea6bac91cddbaf236aa48c974b44cbf7fd9d9b8';
 new_haiku constant text := 'pool-01a4b21f7e0807e03b1952b754e342af66b8f4c8527662e6c1e0fce5a4712b29';
 open_ids text;
 all_ids text;
 fn regprocedure;
 body text;
 patched text;
 attrs jsonb;
 marker text;
 replacement text;
BEGIN
 open_ids:=format('%L,%L,%L',mini,haiku,nano);
 all_ids:=format('%L,%L,%L,%L,%L,%L',mini,haiku,nano,new_nano,new_mini,new_haiku);

 fn:='public.collection_dispatch_vault_reservation_v1(uuid,text,text,text,text,text,text,text,bigint,uuid)'::regprocedure;
 SELECT pg_get_functiondef(p.oid),to_jsonb(p)-'prosrc' INTO STRICT body,attrs
   FROM pg_proc p WHERE p.oid=fn AND p.proowner='lab_arena_owner'::regrole AND p.prosecdef;
 marker:=format('(p_model=%L AND p_route=%L AND j.batch_id NOT IN (',
   'thinkingmachines/inkling-2-mini','primeintellect/flex');
 IF cardinality(string_to_array(body,marker))<>2 OR strpos(body,new_mini)>0 THEN
   RAISE EXCEPTION '1109 unexpected Mini Flex dispatch predecessor';
 END IF;
 patched:=replace(body,marker,marker||quote_literal(new_mini)||',');
 IF cardinality(string_to_array(patched,new_mini))<>2
    OR (SELECT to_jsonb(p)-'prosrc' FROM pg_proc p WHERE p.oid=fn) IS DISTINCT FROM attrs THEN
   RAISE EXCEPTION '1109 Mini Flex dispatch patch verification failed';
 END IF;
 EXECUTE patched;

 fn:='public.collection_governed_claim_v1(uuid,text,text,text,text,jsonb,jsonb,jsonb,jsonb,text,text,bigint,jsonb)'::regprocedure;
 SELECT pg_get_functiondef(p.oid),to_jsonb(p)-'prosrc' INTO STRICT body,attrs
   FROM pg_proc p WHERE p.oid=fn AND p.proowner='lab_arena_owner'::regrole AND p.prosecdef;
 marker:=format('job.batch_id IN (%s) AND job.slot IN (0,1)',open_ids);
 replacement:=format('job.batch_id IN (%s)',all_ids);
 IF cardinality(string_to_array(body,marker))<>3 OR strpos(body,'sales_recovery_link')=0 THEN
   RAISE EXCEPTION '1109 unexpected claim-link predecessor';
 END IF;
 patched:=replace(body,marker,replacement);
 IF cardinality(string_to_array(patched,quote_literal(new_nano)))<>3
    OR cardinality(string_to_array(patched,quote_literal(new_mini)))<>3
    OR cardinality(string_to_array(patched,quote_literal(new_haiku)))<>3
    OR (SELECT to_jsonb(p)-'prosrc' FROM pg_proc p WHERE p.oid=fn) IS DISTINCT FROM attrs THEN
   RAISE EXCEPTION '1109 claim-link coverage differs';
 END IF;
 EXECUTE patched;
END
$result_route_patch$;

DO $postflight$
DECLARE
 new_nano constant text := 'pool-54b5fed92d9ec393daee7ae240f66cb5fe754a8175c3b48d25ac706aa4cc4635';
 new_mini constant text := 'pool-72b41e597cb569bf5589677cfea6bac91cddbaf236aa48c974b44cbf7fd9d9b8';
 new_haiku constant text := 'pool-01a4b21f7e0807e03b1952b754e342af66b8f4c8527662e6c1e0fce5a4712b29';
BEGIN
 IF (SELECT count(*) FROM pg_temp.sales_recovery32_tail_expected)<>21
    OR EXISTS (SELECT FROM pg_temp.sales_recovery32_tail_expected t
                JOIN public.collection_selected_slots s USING(batch_id,slot))
    OR EXISTS (SELECT FROM pg_temp.sales_recovery32_tail_expected t
                JOIN public.collection_jobs j USING(batch_id,slot))
    OR EXISTS (SELECT FROM arena_ops.approved_scopes
                WHERE purpose IN ('Sales 1000 recovery32 disabled group 1 tail',
                                  'Sales 1000 recovery32 disabled group 4 tail',
                                  'Sales 1000 recovery32 disabled group 5 tail',
                                  'Sales 1000 recovery32 disabled group 6 tail',
                                  'Sales 1000 recovery32 disabled group 9 tail') AND enabled)
    OR cardinality(string_to_array(pg_get_functiondef(
          'public.collection_governed_claim_v1(uuid,text,text,text,text,jsonb,jsonb,jsonb,jsonb,text,text,bigint,jsonb)'::regprocedure),
          quote_literal(new_nano)))<>3
    OR cardinality(string_to_array(pg_get_functiondef(
          'public.collection_governed_claim_v1(uuid,text,text,text,text,jsonb,jsonb,jsonb,jsonb,text,text,bigint,jsonb)'::regprocedure),
          quote_literal(new_mini)))<>3
    OR cardinality(string_to_array(pg_get_functiondef(
          'public.collection_governed_claim_v1(uuid,text,text,text,text,jsonb,jsonb,jsonb,jsonb,text,text,bigint,jsonb)'::regprocedure),
          quote_literal(new_haiku)))<>3 THEN
   RAISE EXCEPTION '1109 postflight found an enabled tail scope, selection, job, or incomplete link proof';
 END IF;
END
$postflight$;
COMMIT;
