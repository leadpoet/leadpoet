-- 1117: one replacement attempt for four verified zero-send
-- Sales 1000 recovery rows. No new selections, spend, scopes, or old-row edits.
BEGIN;
SET LOCAL search_path = pg_catalog;
SET LOCAL lock_timeout = '5s';
SET LOCAL statement_timeout = '60s';
SELECT pg_advisory_xact_lock(hashtextextended('lab-arena-claim-control', 0));
SELECT pg_advisory_xact_lock(hashtextextended('collection_claim:finney:71', 0));

CREATE FUNCTION arena_ops.sales_recovery32_replacement_amendment_sha256_v1()
RETURNS text LANGUAGE sql IMMUTABLE SET search_path TO 'pg_catalog'
AS $function$
  SELECT '38f692f2835baac9bc1bf822aa5158720f0c9ffde68ef0401d605ba2685a899b'::text
$function$;

-- Prove only the exact saved failed attempt. Zero calls also proves no native
-- request reservation; dispatches and orphan receipts are checked separately.
CREATE FUNCTION arena_ops.sales_recovery32_replacement_prior_proven_v1(
  p_batch text, p_slot bigint
) RETURNS boolean
LANGUAGE sql STABLE SECURITY DEFINER SET search_path TO 'pg_catalog'
AS $function$
WITH target(batch_id,slot,scenario_id,budget,first_turn,depth,caps) AS (VALUES
  ('pool-8300e75e24f9c71c7256bc10af6640dd1f159a554bdede594cdff6ecd26a5f54',0::bigint,'SalesRecovery32d2t1-s1',28201::bigint,1::smallint,2::smallint,ARRAY[28201]::bigint[]),
  ('pool-8300e75e24f9c71c7256bc10af6640dd1f159a554bdede594cdff6ecd26a5f54',1::bigint,'SalesRecovery32d2t1-s2',28201::bigint,1::smallint,2::smallint,ARRAY[28201]::bigint[]),
  ('pool-1d1de44dd079e6397bfc8904dd1bb338ff9fb4fe73692e0f0b4498e92ee6042b',0::bigint,'SalesRecovery32d4t1-s1',97137::bigint,1::smallint,4::smallint,ARRAY[28201,32379,36557]::bigint[]),
  ('pool-b68b33c35acf5ef4be1849ae9b34232b380c36e82e9ae3ebcae0cb6748d96210',0::bigint,'SalesRecovery32d4t3-s1',36557::bigint,3::smallint,4::smallint,ARRAY[36557]::bigint[])
)
SELECT EXISTS (
  SELECT FROM target t
  JOIN public.collection_jobs child ON (child.batch_id,child.slot)=(t.batch_id,t.slot)
  JOIN public.collection_evaluation_recovery_links l ON (l.batch_id,l.slot)=(child.batch_id,child.slot)
  JOIN public.collection_jobs parent ON parent.job_id=l.parent_job_id
  JOIN public.collection_batches cb ON cb.batch_id=child.batch_id
  JOIN public.collection_batches pb ON pb.batch_id=l.parent_batch_id
  JOIN public.collection_evaluation_rosters cr ON cr.batch_id=child.batch_id
  JOIN public.collection_evaluation_rosters pr ON pr.batch_id=l.parent_batch_id
  JOIN public.collection_governed_jobs pg ON pg.job_id=parent.job_id
  JOIN public.collection_calls pc ON pc.job_id=parent.job_id
       AND pc.request_id='eval-'||l.first_recovery_turn::text AND pc.provider='openrouter'
  JOIN public.collection_call_receipts prc ON (prc.job_id,prc.request_id)=(pc.job_id,pc.request_id)
  JOIN public.collection_vault_dispatches pd ON (pd.job_id,pd.request_id)=(pc.job_id,pc.request_id)
  WHERE (t.batch_id,t.slot)=(p_batch,p_slot)
    AND child.mode='live' AND child.attempt=1 AND child.status='failed'
    AND child.finished_at IS NOT NULL AND child.lease_expires_at<=statement_timestamp()
    AND child.artifact_sha256 IS NULL AND child.quality IS NOT NULL
    AND child.model='anthropic/claude-haiku-5.5' AND child.price_microusd=0
    AND child.budget_microusd=t.budget AND child.scenario_id=t.scenario_id
    AND child.network='finney' AND child.netuid=71 AND child.deepline_key_id IS NULL
    AND child.reward_rate_bps IS NOT DISTINCT FROM 13000
    AND child.harness_commit=cb.harness_commit
    AND l.parent_attempt=1 AND l.first_recovery_turn=t.first_turn
    AND l.workflow_depth=t.depth AND l.per_turn_provider_caps_microusd=t.caps
    AND l.parent_batch_id=parent.batch_id AND l.parent_slot=parent.slot
    AND parent.status='failed' AND parent.attempt=1 AND parent.model=child.model
    AND parent.network='finney' AND parent.netuid=71
    AND child.registration_id=parent.registration_id
    AND child.openrouter_key_id=parent.openrouter_key_id
    AND child.miner_hotkey=parent.miner_hotkey
    AND cb.models->(child.slot::integer) IS NOT DISTINCT FROM to_jsonb(child.model)
    AND cb.scenario_ids->>(child.slot::integer)=child.scenario_id
    AND pb.models->(parent.slot::integer) IS NOT DISTINCT FROM to_jsonb(parent.model)
    AND pb.scenario_ids->>(parent.slot::integer)=parent.scenario_id
    AND cr.route_map->>child.model='google-vertex/global'
    AND pr.route_map->>child.model=cr.route_map->>child.model
    AND pg.route=cr.route_map->>child.model
    AND pc.key_id=child.openrouter_key_id AND pc.request_hash=l.parent_request_hash
    AND prc.http_status=429 AND prc.cost_microusd IS NULL
    AND pd.boot IS NOT NULL AND pd.receipt IS NOT NULL
    AND pd.receipt->>'signature' ~ '^([0-9a-f]{140}|[0-9a-f]{142}|[0-9a-f]{144})$'
    AND pd.receipt->>'public_key' ~ '^(02|03)[0-9a-f]{64}$'
    AND pd.receipt#>>'{document,boot_id}'=pd.boot::text
    AND pd.receipt#>>'{document,standing_job}'=parent.job_id::text
    AND pd.receipt#>>'{document,standing_request}'=pc.request_id
    AND pd.receipt#>>'{document,provider}'='openrouter'
    AND pd.receipt#>>'{document,outcome}'='response'
    AND pd.receipt#>>'{document,response_status}'=prc.http_status::text
    AND pd.receipt#>>'{document,request_sha256}'=pc.request_hash
    AND pd.receipt#>>'{document,response_sha256}'=prc.response_hash
    AND pd.receipt#>>'{document,generation_id}'=prc.provider_id
    AND NOT EXISTS (SELECT FROM public.collection_calls c WHERE c.job_id=child.job_id)
    AND NOT EXISTS (SELECT FROM public.collection_vault_dispatches d WHERE d.job_id=child.job_id)
    AND NOT EXISTS (SELECT FROM public.collection_call_receipts r WHERE r.job_id=child.job_id)
)
$function$;

CREATE FUNCTION arena_ops.sales_recovery32_replacement_eligible_v1(
  p_batch text, p_slot bigint
) RETURNS boolean LANGUAGE sql STABLE SECURITY DEFINER SET search_path TO 'pg_catalog'
AS $function$
  SELECT arena_ops.sales_recovery32_replacement_prior_proven_v1(p_batch,p_slot)
     AND NOT EXISTS (SELECT FROM public.collection_jobs j
                     WHERE j.batch_id=p_batch AND j.slot=p_slot AND j.attempt>1)
$function$;

CREATE FUNCTION arena_ops.sales_recovery32_replacement_claimed_v1(
  p_batch text, p_slot bigint
) RETURNS boolean LANGUAGE sql STABLE SECURITY DEFINER SET search_path TO 'pg_catalog'
AS $function$
  SELECT arena_ops.sales_recovery32_replacement_prior_proven_v1(p_batch,p_slot)
     AND (SELECT count(*)=1 FROM public.collection_jobs j
          WHERE j.batch_id=p_batch AND j.slot=p_slot AND j.attempt=2
            AND j.mode='live' AND j.model='anthropic/claude-haiku-5.5'
            AND j.network='finney' AND j.netuid=71 AND j.deepline_key_id IS NULL
            AND j.reward_rate_bps IS NOT DISTINCT FROM 13000)
     AND NOT EXISTS (SELECT FROM public.collection_jobs j
                     WHERE j.batch_id=p_batch AND j.slot=p_slot AND j.attempt>2)
$function$;

CREATE FUNCTION arena_ops.sales_recovery32_replacement_proof_v1(
  p_batch text, p_slot bigint
) RETURNS jsonb LANGUAGE sql STABLE SECURITY DEFINER SET search_path TO 'pg_catalog'
AS $function$
  SELECT jsonb_build_object(
    'batch_id',j.batch_id,'slot',j.slot,'attempt',2,'scenario_id',j.scenario_id,
    'prior_job_id',j.job_id,'prior_attempt',j.attempt,'prior_status',j.status,
    'prior_finished_at',j.finished_at,'prior_artifact_sha256',j.artifact_sha256,
    'no_send_verified',true,'prior_call_count',0,'prior_dispatch_count',0,
    'prior_receipt_count',0,
    'amendment_sha256',arena_ops.sales_recovery32_replacement_amendment_sha256_v1())
  FROM public.collection_jobs j
  WHERE (j.batch_id,j.slot)=(p_batch,p_slot) AND j.attempt=1
    AND arena_ops.sales_recovery32_replacement_claimed_v1(p_batch,p_slot)
$function$;

ALTER FUNCTION arena_ops.sales_recovery32_replacement_amendment_sha256_v1() OWNER TO lab_arena_owner;
ALTER FUNCTION arena_ops.sales_recovery32_replacement_prior_proven_v1(text,bigint) OWNER TO lab_arena_owner;
ALTER FUNCTION arena_ops.sales_recovery32_replacement_eligible_v1(text,bigint) OWNER TO lab_arena_owner;
ALTER FUNCTION arena_ops.sales_recovery32_replacement_claimed_v1(text,bigint) OWNER TO lab_arena_owner;
ALTER FUNCTION arena_ops.sales_recovery32_replacement_proof_v1(text,bigint) OWNER TO lab_arena_owner;
REVOKE ALL ON FUNCTION arena_ops.sales_recovery32_replacement_amendment_sha256_v1() FROM PUBLIC;
REVOKE ALL ON FUNCTION arena_ops.sales_recovery32_replacement_prior_proven_v1(text,bigint) FROM PUBLIC;
REVOKE ALL ON FUNCTION arena_ops.sales_recovery32_replacement_eligible_v1(text,bigint) FROM PUBLIC;
REVOKE ALL ON FUNCTION arena_ops.sales_recovery32_replacement_claimed_v1(text,bigint) FROM PUBLIC;
REVOKE ALL ON FUNCTION arena_ops.sales_recovery32_replacement_proof_v1(text,bigint) FROM PUBLIC;
DO $preflight$
BEGIN
  IF (SELECT count(*) FROM (VALUES
       ('pool-8300e75e24f9c71c7256bc10af6640dd1f159a554bdede594cdff6ecd26a5f54',0::bigint),
       ('pool-8300e75e24f9c71c7256bc10af6640dd1f159a554bdede594cdff6ecd26a5f54',1::bigint),
       ('pool-1d1de44dd079e6397bfc8904dd1bb338ff9fb4fe73692e0f0b4498e92ee6042b',0::bigint),
       ('pool-b68b33c35acf5ef4be1849ae9b34232b380c36e82e9ae3ebcae0cb6748d96210',0::bigint)) t(batch_id,slot)
       WHERE arena_ops.sales_recovery32_replacement_eligible_v1(t.batch_id,t.slot))<>4
     OR (SELECT count(*) FROM public.collection_selected_slots s
         WHERE (s.batch_id,s.slot) IN (
          ('pool-8300e75e24f9c71c7256bc10af6640dd1f159a554bdede594cdff6ecd26a5f54',0),
          ('pool-8300e75e24f9c71c7256bc10af6640dd1f159a554bdede594cdff6ecd26a5f54',1),
          ('pool-1d1de44dd079e6397bfc8904dd1bb338ff9fb4fe73692e0f0b4498e92ee6042b',0),
          ('pool-b68b33c35acf5ef4be1849ae9b34232b380c36e82e9ae3ebcae0cb6748d96210',0)))<>4
     OR EXISTS (SELECT FROM public.collection_jobs j
                WHERE j.batch_id='pool-8300e75e24f9c71c7256bc10af6640dd1f159a554bdede594cdff6ecd26a5f54'
                  AND j.slot=2)
  THEN RAISE EXCEPTION '1117 exact four zero-send slots or fifth-slot hold differs'; END IF;
END
$preflight$;

-- Structural constraint admits only these four exact attempt-2 slots.
DO $synthetic$
DECLARE expression text; guard_name text;
BEGIN
  LOCK TABLE public.collection_jobs IN ACCESS EXCLUSIVE MODE;
  FOREACH guard_name IN ARRAY ARRAY['collection_jobs_check5','collection_synthetic_key_scope'] LOOP
    SELECT pg_get_expr(conbin,conrelid) INTO STRICT expression
      FROM pg_constraint WHERE conrelid='public.collection_jobs'::regclass
        AND conname=guard_name AND contype='c' AND convalidated;
    IF expression ~ 'SalesRecovery32d(2t1-s[12]|4t[13]-s1)'
    THEN RAISE EXCEPTION '1117 unexpected prior slot amendment on %',guard_name; END IF;
    EXECUTE format('ALTER TABLE public.collection_jobs DROP CONSTRAINT %I',guard_name);
    EXECUTE format($check$
      ALTER TABLE public.collection_jobs ADD CONSTRAINT %I CHECK ((%s)
        OR (mode='live' AND network='finney' AND netuid=71 AND attempt=2
          AND model='anthropic/claude-haiku-5.5' AND deepline_key_id IS NULL
          AND reward_rate_bps IS NOT DISTINCT FROM 13000
          AND (price_microusd=0 OR (status='accepted' AND price_microusd BETWEEN 1 AND (budget_microusd*13+9)/10))
          AND (batch_id,slot,scenario_id,budget_microusd) IN (
          ('pool-8300e75e24f9c71c7256bc10af6640dd1f159a554bdede594cdff6ecd26a5f54',0,'SalesRecovery32d2t1-s1',28201),
          ('pool-8300e75e24f9c71c7256bc10af6640dd1f159a554bdede594cdff6ecd26a5f54',1,'SalesRecovery32d2t1-s2',28201),
          ('pool-1d1de44dd079e6397bfc8904dd1bb338ff9fb4fe73692e0f0b4498e92ee6042b',0,'SalesRecovery32d4t1-s1',97137),
          ('pool-b68b33c35acf5ef4be1849ae9b34232b380c36e82e9ae3ebcae0cb6748d96210',0,'SalesRecovery32d4t3-s1',36557)
          )) IS TRUE) NOT VALID$check$,guard_name,expression);
    EXECUTE format('ALTER TABLE public.collection_jobs VALIDATE CONSTRAINT %I',guard_name);
  END LOOP;
END
$synthetic$;
DO $job_guard$
DECLARE fn regprocedure; body text; attrs jsonb; old text; patch text;
BEGIN
  SELECT oid::regprocedure,pg_get_functiondef(oid),to_jsonb(p)-'prosrc'
    INTO STRICT fn,body,attrs FROM pg_proc p
    WHERE proname='collection_evaluation_job_guard_v1' AND pronamespace='public'::regnamespace
      AND proowner='lab_arena_owner'::regrole AND prosecdef;
  old:=$attempt_prefix$OR ((NEW.attempt IS DISTINCT FROM 1 AND ($attempt_prefix$;
  patch:=$attempt_patch$OR ((NEW.attempt IS DISTINCT FROM 1 AND (NEW.attempt=2
      AND NEW.batch_id IN ('pool-8300e75e24f9c71c7256bc10af6640dd1f159a554bdede594cdff6ecd26a5f54','pool-1d1de44dd079e6397bfc8904dd1bb338ff9fb4fe73692e0f0b4498e92ee6042b','pool-b68b33c35acf5ef4be1849ae9b34232b380c36e82e9ae3ebcae0cb6748d96210')
      AND arena_ops.sales_recovery32_replacement_eligible_v1(NEW.batch_id,NEW.slot)) IS NOT TRUE AND ($attempt_patch$;
  IF cardinality(string_to_array(body,old))<>2 THEN RAISE EXCEPTION '1117 job attempt prefix differs or amendment already present'; END IF;
  body:=replace(body,old,patch);
  old:=$history$AND p.status='failed' AND p.attempt=l.parent_attempt AND p.attempt=1 AND NEW.attempt=1$history$;
  patch:=$history$AND p.status='failed' AND p.attempt=l.parent_attempt AND p.attempt=1
       AND (NEW.attempt=1 OR (NEW.attempt=2 AND arena_ops.sales_recovery32_replacement_eligible_v1(NEW.batch_id,NEW.slot)))$history$;
  IF strpos(body,patch)=0 THEN
    IF cardinality(string_to_array(body,old))<>2 THEN RAISE EXCEPTION '1117 recovery-link attempt predecessor differs'; END IF;
    body:=replace(body,old,patch);
  END IF;
  EXECUTE body;
  IF (SELECT to_jsonb(p)-'prosrc' FROM pg_proc p WHERE p.oid=fn) IS DISTINCT FROM attrs
  THEN RAISE EXCEPTION '1117 changed job-guard authority'; END IF;
END
$job_guard$;
DO $claim_filters$
DECLARE fn regprocedure; body text; attrs jsonb; old text; patch text;
  ids constant text := '''pool-8300e75e24f9c71c7256bc10af6640dd1f159a554bdede594cdff6ecd26a5f54'',''pool-1d1de44dd079e6397bfc8904dd1bb338ff9fb4fe73692e0f0b4498e92ee6042b'',''pool-b68b33c35acf5ef4be1849ae9b34232b380c36e82e9ae3ebcae0cb6748d96210''';
BEGIN
  SELECT oid::regprocedure,pg_get_functiondef(oid),to_jsonb(p)-'prosrc'
    INTO STRICT fn,body,attrs FROM pg_proc p
    WHERE proname='collection_governed_claim_v1' AND pronamespace='public'::regnamespace
      AND proowner='lab_arena_owner'::regrole AND prosecdef;
  old:=$claimed$AND CASE WHEN claimed.batch_id='pool-19bc4d2455ac432bc0ba0c2d267a68ce08c7410465cc1d47483b3db954d2e384' AND claimed.slot IN (6,21) AND claimed.attempt=1 AND claimed.status='failed' THEN NOT arena_ops.scorecard_undelivered_v1(claimed.slot) ELSE true END)$claimed$;
  patch:=format('%s AND CASE WHEN claimed.batch_id IN (%s) AND claimed.attempt=1 AND claimed.status=''failed'' THEN NOT arena_ops.sales_recovery32_replacement_eligible_v1(claimed.batch_id,claimed.slot) ELSE true END)',left(old,-1),ids);
  IF cardinality(string_to_array(body,old))<>2 THEN RAISE EXCEPTION '1117 claim candidate predecessor differs'; END IF;
  body:=replace(body,old,patch);
  old:=$taken$AND CASE WHEN taken.batch_id='pool-19bc4d2455ac432bc0ba0c2d267a68ce08c7410465cc1d47483b3db954d2e384' AND taken.slot IN (6,21) AND taken.attempt=1 AND taken.status='failed' THEN NOT arena_ops.scorecard_undelivered_v1(taken.slot) ELSE true END)$taken$;
  patch:=format('%s AND CASE WHEN taken.batch_id IN (%s) AND taken.attempt=1 AND taken.status=''failed'' THEN NOT arena_ops.sales_recovery32_replacement_eligible_v1(taken.batch_id,taken.slot) ELSE true END)',left(old,-1),ids);
  IF cardinality(string_to_array(body,old))<>2 THEN RAISE EXCEPTION '1117 claim selected predecessor differs'; END IF;
  body:=replace(body,old,patch);
  old:=$rank$AND CASE WHEN j.batch_id='pool-19bc4d2455ac432bc0ba0c2d267a68ce08c7410465cc1d47483b3db954d2e384' AND j.slot IN (6,21) AND j.attempt=1 AND j.status='failed' THEN NOT arena_ops.scorecard_undelivered_v1(j.slot) ELSE true END)$rank$;
  patch:=format('%s AND CASE WHEN j.batch_id IN (%s) AND j.attempt=1 AND j.status=''failed'' THEN NOT arena_ops.sales_recovery32_replacement_eligible_v1(j.batch_id,j.slot) ELSE true END)',left(old,length(old)-1),ids);
  IF cardinality(string_to_array(body,old))<>2 THEN RAISE EXCEPTION '1117 claim rank predecessor differs'; END IF;
  body:=replace(body,old,patch);
  old:=$enroll$IF p_expected_model IS NULL THEN RETURN jsonb_build_object('model',generator); END IF;$enroll$;
  patch:=format($enroll$IF p_batch IN (%s) AND arena_ops.sales_recovery32_replacement_eligible_v1(p_batch,n) THEN
    IF NOT EXISTS (SELECT FROM public.collection_jobs prior
       WHERE prior.batch_id=p_batch AND prior.slot=n AND prior.attempt=1 AND prior.status='failed'
         AND prior.model=generator AND prior.scenario_id=scenario AND prior.budget_microusd=spending
         AND prior.registration_id=enrollment.registration_id
         AND prior.openrouter_key_id=enrollment.openrouter_key_id AND prior.miner_hotkey=enrollment.miner_hotkey)
    THEN RETURN NULL; END IF;
    attempt_number:=2;
  END IF;
  IF p_expected_model IS NULL THEN RETURN jsonb_build_object('model',generator); END IF;$enroll$,ids);
  IF cardinality(string_to_array(body,old))<>2 THEN RAISE EXCEPTION '1117 claim enrollment predecessor differs'; END IF;
  body:=replace(body,old,patch);
  EXECUTE body;
  IF (SELECT to_jsonb(p)-'prosrc' FROM pg_proc p WHERE p.oid=fn) IS DISTINCT FROM attrs
  THEN RAISE EXCEPTION '1117 changed claim authority'; END IF;
END
$claim_filters$;
DO $claim_proof$
DECLARE fn regprocedure; body text; attrs jsonb; old text; patch text;
  ids constant text := '''pool-8300e75e24f9c71c7256bc10af6640dd1f159a554bdede594cdff6ecd26a5f54'',''pool-1d1de44dd079e6397bfc8904dd1bb338ff9fb4fe73692e0f0b4498e92ee6042b'',''pool-b68b33c35acf5ef4be1849ae9b34232b380c36e82e9ae3ebcae0cb6748d96210''';
BEGIN
  SELECT oid::regprocedure,pg_get_functiondef(oid),to_jsonb(p)-'prosrc'
    INTO STRICT fn,body,attrs FROM pg_proc p
    WHERE proname='collection_governed_claim_v1' AND pronamespace='public'::regnamespace
      AND proowner='lab_arena_owner'::regrole AND prosecdef;
  old:=format($link$WHEN job.batch_id IN (%s) AND job.attempt=1 THEN
           jsonb_build_object('sales_recovery_link',$link$,ids);
  patch:=format($link$WHEN job.batch_id IN (%s) AND (job.attempt=1 OR
              (job.attempt=2 AND arena_ops.sales_recovery32_replacement_claimed_v1(job.batch_id,job.slot))) THEN
           (CASE WHEN job.attempt=2 THEN jsonb_build_object('sales_recovery_replacement',
               arena_ops.sales_recovery32_replacement_proof_v1(job.batch_id,job.slot))
             ELSE '{}'::jsonb END) ||
           jsonb_build_object('sales_recovery_link',$link$,ids);
  IF cardinality(string_to_array(body,old))<>3 THEN RAISE EXCEPTION '1117 recovery-link result predecessor differs'; END IF;
  body:=replace(body,old,patch);
  EXECUTE body;
  IF (SELECT to_jsonb(p)-'prosrc' FROM pg_proc p WHERE p.oid=fn) IS DISTINCT FROM attrs
  THEN RAISE EXCEPTION '1117 changed claim authority'; END IF;
END
$claim_proof$;
DO $consume_do$
DECLARE fn regprocedure; body text; attrs jsonb; old text; patch text;
  ids constant text := '''pool-8300e75e24f9c71c7256bc10af6640dd1f159a554bdede594cdff6ecd26a5f54'',''pool-1d1de44dd079e6397bfc8904dd1bb338ff9fb4fe73692e0f0b4498e92ee6042b'',''pool-b68b33c35acf5ef4be1849ae9b34232b380c36e82e9ae3ebcae0cb6748d96210''';
BEGIN
  SELECT oid::regprocedure,pg_get_functiondef(oid),to_jsonb(p)-'prosrc'
    INTO STRICT fn,body,attrs FROM pg_proc p
    WHERE proname='collection_consume_evaluation_request_v1' AND pronamespace='public'::regnamespace
      AND proowner='lab_arena_owner'::regrole AND prosecdef;
  old:=$consume$AND x.attempt=1 AND x.status='running'$consume$;
  patch:=$consume$AND x.attempt IN (1,2) AND x.status='running'
        AND (x.attempt=1 OR arena_ops.sales_recovery32_replacement_claimed_v1(x.batch_id,x.slot))$consume$;
  IF cardinality(string_to_array(body,old))<>2 THEN RAISE EXCEPTION '1117 history consume predecessor differs'; END IF;
  body:=replace(body,old,patch);
  EXECUTE body;
  IF (SELECT to_jsonb(p)-'prosrc' FROM pg_proc p WHERE p.oid=fn) IS DISTINCT FROM attrs
  THEN RAISE EXCEPTION '1117 changed consume authority'; END IF;
END
$consume_do$;
DO $release_and_holds$
DECLARE fn regprocedure; body text; attrs jsonb; old text; patch text;
  ids constant text := '''pool-8300e75e24f9c71c7256bc10af6640dd1f159a554bdede594cdff6ecd26a5f54'',''pool-1d1de44dd079e6397bfc8904dd1bb338ff9fb4fe73692e0f0b4498e92ee6042b'',''pool-b68b33c35acf5ef4be1849ae9b34232b380c36e82e9ae3ebcae0cb6748d96210''';
BEGIN
  IF (SELECT count(*) FROM pg_proc WHERE pronamespace='public'::regnamespace
      AND proowner='lab_arena_owner'::regrole AND proname IN
        ('collection_evaluation_release_v1','collection_held_evaluation_draws_v1'))<>2
  THEN RAISE EXCEPTION '1117 missing release or draw guard'; END IF;
  FOR fn IN SELECT p.oid::regprocedure FROM pg_proc p
    WHERE p.pronamespace='public'::regnamespace AND p.proowner='lab_arena_owner'::regrole
      AND p.proname IN ('collection_evaluation_release_v1','collection_held_evaluation_draws_v1')
  LOOP
    SELECT pg_get_functiondef(p.oid),to_jsonb(p)-'prosrc' INTO STRICT body,attrs FROM pg_proc p WHERE p.oid=fn;
    IF strpos(body,'sales_recovery32_replacement_eligible_v1')>0 THEN
      RAISE EXCEPTION '1117 release/hold amendment already present';
    END IF;
    old:=$retry_case$AND CASE WHEN j.batch_id='pool-19bc4d2455ac432bc0ba0c2d267a68ce08c7410465cc1d47483b3db954d2e384' AND j.slot IN (6,21) AND j.attempt=1 AND j.status='failed' THEN NOT arena_ops.scorecard_undelivered_v1(j.slot) ELSE true END)$retry_case$;
    patch:=format('%s AND CASE WHEN j.batch_id IN (%s) AND j.attempt=1 AND j.status=''failed'' THEN NOT arena_ops.sales_recovery32_replacement_eligible_v1(j.batch_id,j.slot) ELSE true END)',left(old,length(old)-1),ids);
    IF cardinality(string_to_array(body,old))<>2 THEN RAISE EXCEPTION '1117 release/hold retry predecessor differs'; END IF;
    body:=replace(body,old,patch);
    IF fn='public.collection_evaluation_release_v1(text)'::regprocedure THEN
      old:=$loop$WHERE j.batch_id=p_batch AND j.mode='live' AND j.model=collection_evaluation_release_v1.model$loop$;
      patch:=old||' AND NOT CASE WHEN j.batch_id IN ('||ids||') AND j.attempt=1 AND j.status='||quote_literal('failed')||
             ' THEN arena_ops.sales_recovery32_replacement_prior_proven_v1(j.batch_id,j.slot) ELSE false END';
      IF cardinality(string_to_array(body,old))<>2 THEN RAISE EXCEPTION '1117 release loop predecessor differs'; END IF;
      body:=replace(body,old,patch);
    END IF;
    EXECUTE body;
    IF (SELECT to_jsonb(p)-'prosrc' FROM pg_proc p WHERE p.oid=fn) IS DISTINCT FROM attrs
    THEN RAISE EXCEPTION '1117 changed release/hold authority'; END IF;
  END LOOP;
END
$release_and_holds$;
DO $canary_do$
DECLARE fn regprocedure; body text; attrs jsonb; old text; patch text;
BEGIN
  SELECT oid::regprocedure,pg_get_functiondef(oid),to_jsonb(p)-'prosrc'
    INTO STRICT fn,body,attrs FROM pg_proc p
    WHERE proname='collection_evaluation_canary_complete_v1' AND pronamespace='public'::regnamespace
      AND proowner='lab_arena_owner'::regrole AND prosecdef;
  IF strpos(body,'sales_recovery32_replacement_claimed_v1')>0
  THEN RAISE EXCEPTION '1117 canary amendment already present'; END IF;
  old:=$canary$ELSE true END;$canary$;
  patch:=$canary$ELSE true END
     AND CASE WHEN p_batch IN ('pool-8300e75e24f9c71c7256bc10af6640dd1f159a554bdede594cdff6ecd26a5f54','pool-1d1de44dd079e6397bfc8904dd1bb338ff9fb4fe73692e0f0b4498e92ee6042b','pool-b68b33c35acf5ef4be1849ae9b34232b380c36e82e9ae3ebcae0cb6748d96210')
       AND (s.slot=0 OR (s.slot=1 AND p_batch='pool-8300e75e24f9c71c7256bc10af6640dd1f159a554bdede594cdff6ecd26a5f54'))
       THEN j.attempt=2 AND arena_ops.sales_recovery32_replacement_claimed_v1(p_batch,s.slot)
       ELSE true END;$canary$;
  IF cardinality(string_to_array(body,old))<>2 THEN RAISE EXCEPTION '1117 canary predecessor differs'; END IF;
  body:=replace(body,old,patch);
  EXECUTE body;
  IF (SELECT to_jsonb(p)-'prosrc' FROM pg_proc p WHERE p.oid=fn) IS DISTINCT FROM attrs
  THEN RAISE EXCEPTION '1117 changed canary authority'; END IF;
END
$canary_do$;
DO $hint$
DECLARE fn regprocedure; body text; attrs jsonb; old text; patch text;
  ids constant text := '''pool-8300e75e24f9c71c7256bc10af6640dd1f159a554bdede594cdff6ecd26a5f54'',''pool-1d1de44dd079e6397bfc8904dd1bb338ff9fb4fe73692e0f0b4498e92ee6042b'',''pool-b68b33c35acf5ef4be1849ae9b34232b380c36e82e9ae3ebcae0cb6748d96210''';
BEGIN
  SELECT oid::regprocedure,pg_get_functiondef(oid),to_jsonb(p)-'prosrc'
    INTO STRICT fn,body,attrs FROM pg_proc p
    WHERE proname='collection_hint_slots_v1' AND pronamespace='public'::regnamespace
      AND proowner='lab_arena_owner'::regrole AND prosecdef=false;
  IF strpos(body,'sales_recovery32_replacement_eligible_v1')>0
  THEN RAISE EXCEPTION '1117 hint amendment already present'; END IF;
  old:=$pending$AND arena_ops.mini_fragment_recovery_eligible_v1(s.batch_id,s.slot)
 ), candidates AS MATERIALIZED ($pending$;
  patch:=$pending$AND arena_ops.mini_fragment_recovery_eligible_v1(s.batch_id,s.slot)
   UNION ALL
   SELECT s.batch_id,s.slot FROM public.collection_selected_slots s
   WHERE (s.batch_id='pool-8300e75e24f9c71c7256bc10af6640dd1f159a554bdede594cdff6ecd26a5f54' AND s.slot IN (0,1)
       OR s.batch_id='pool-1d1de44dd079e6397bfc8904dd1bb338ff9fb4fe73692e0f0b4498e92ee6042b' AND s.slot=0
       OR s.batch_id='pool-b68b33c35acf5ef4be1849ae9b34232b380c36e82e9ae3ebcae0cb6748d96210' AND s.slot=0)
     AND arena_ops.sales_recovery32_replacement_eligible_v1(s.batch_id,s.slot)
 ), candidates AS MATERIALIZED ($pending$;
  IF cardinality(string_to_array(body,old))<>2 THEN RAISE EXCEPTION '1117 hint pending predecessor differs'; END IF;
  body:=replace(body,old,patch);
  old:=$final$AND CASE WHEN j.batch_id='pool-19bc4d2455ac432bc0ba0c2d267a68ce08c7410465cc1d47483b3db954d2e384'
       AND j.slot IN (6,21) AND j.attempt=1 AND j.status='failed'
       THEN NOT arena_ops.scorecard_undelivered_v1(j.slot) ELSE true END)$final$;
  patch:=format('%s AND CASE WHEN j.batch_id IN (%s) AND j.attempt=1 AND j.status=''failed''
       THEN NOT arena_ops.sales_recovery32_replacement_eligible_v1(j.batch_id,j.slot) ELSE true END)',left(old,length(old)-1),ids);
  IF cardinality(string_to_array(body,old))<>2 THEN RAISE EXCEPTION '1117 hint job predecessor differs'; END IF;
  body:=replace(body,old,patch);
  EXECUTE body;
  IF (SELECT to_jsonb(p)-'prosrc' FROM pg_proc p WHERE p.oid=fn) IS DISTINCT FROM attrs
  THEN RAISE EXCEPTION '1117 changed hint authority'; END IF;
END
$hint$;
DO $pool_pack$
DECLARE fn regprocedure; body text; attrs jsonb; old text; patch text;
  ids constant text := '''pool-8300e75e24f9c71c7256bc10af6640dd1f159a554bdede594cdff6ecd26a5f54'',''pool-1d1de44dd079e6397bfc8904dd1bb338ff9fb4fe73692e0f0b4498e92ee6042b'',''pool-b68b33c35acf5ef4be1849ae9b34232b380c36e82e9ae3ebcae0cb6748d96210''';
BEGIN
  SELECT oid::regprocedure,pg_get_functiondef(oid),to_jsonb(p)-'prosrc'
    INTO STRICT fn,body,attrs FROM pg_proc p
    WHERE proname='collection_pool_pack_state_v1' AND pronamespace='public'::regnamespace
      AND proowner='lab_arena_owner'::regrole AND prosecdef;
  IF strpos(body,'sales_recovery32_replacement_prior_proven_v1')>0
  THEN RAISE EXCEPTION '1117 pool-pack amendment already present'; END IF;
  old:=$pack$AND CASE WHEN collection_jobs.batch_id='pool-19bc4d2455ac432bc0ba0c2d267a68ce08c7410465cc1d47483b3db954d2e384' AND collection_jobs.slot IN (6,21) AND collection_jobs.attempt=1 AND collection_jobs.status='failed' THEN NOT arena_ops.scorecard_undelivered_v1(collection_jobs.slot) ELSE true END AND p_batch ~ '^pool-[a-f0-9]{64}$' AND mode='live'$pack$;
  patch:=format($pack$AND CASE WHEN collection_jobs.batch_id='pool-19bc4d2455ac432bc0ba0c2d267a68ce08c7410465cc1d47483b3db954d2e384' AND collection_jobs.slot IN (6,21) AND collection_jobs.attempt=1 AND collection_jobs.status='failed' THEN NOT arena_ops.scorecard_undelivered_v1(collection_jobs.slot) ELSE true END
       AND CASE WHEN collection_jobs.batch_id IN (%s) AND collection_jobs.attempt=1 AND collection_jobs.status='failed'
         THEN NOT arena_ops.sales_recovery32_replacement_prior_proven_v1(collection_jobs.batch_id,collection_jobs.slot) ELSE true END
       AND p_batch ~ '^pool-[a-f0-9]{64}$' AND mode='live'$pack$,ids);
  IF cardinality(string_to_array(body,old))<>2 THEN RAISE EXCEPTION '1117 pool-pack predecessor differs'; END IF;
  body:=replace(body,old,patch);
  EXECUTE body;
  IF (SELECT to_jsonb(p)-'prosrc' FROM pg_proc p WHERE p.oid=fn) IS DISTINCT FROM attrs
  THEN RAISE EXCEPTION '1117 changed pool-pack authority'; END IF;
END
$pool_pack$;
COMMIT;
