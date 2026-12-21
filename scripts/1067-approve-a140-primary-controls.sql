-- Sales 1000 #227: two qualified opening pairs. Kimi length stop remains held.
BEGIN;
SET LOCAL search_path=pg_catalog;
SET LOCAL lock_timeout='5s';
SET LOCAL statement_timeout='60s';
SELECT pg_advisory_xact_lock(hashtextextended('lab-arena-claim-control',0));
SELECT pg_advisory_xact_lock(hashtextextended('collection_claim:finney:71',0));

DO $release$
DECLARE
  batches constant text[] := ARRAY[
    'pool-9adf2d751b7628638b04242a06a09cc40a12ff1fe818bac5d1883611c4d8e729',
    'pool-5062137e34aa70e1e1b40ec9387c38991498e4edb91adde635472373c2734a59',
    'pool-ed1e8b07bd62f2de2f3079f740cdea76ab893624c53739fd46bc0076f60082c7',
    'pool-f7f7b893cf545a9c82d78f23aa4711377e78ee3e1b72885bdde5439c31a4b2b1',
    'pool-b3e7f9de0feeda57f7e6fdfd5a6e8144baef746e3e3f0105e845066d52c02d8e'];
  scopes text[]; signed_hashes text[];
  prior constant text[] := ARRAY[
    '158bdaa9098e47855123441f773a964653c921a5ea28aa8bb970ed41275f22e6',
    '80bc75474d706e38c195c73b0e9571a7c7bbe5a12389855b62a5bb26f438b72a',
    'b92309ebbaa2dddb8b201e379c357ae731b5625b9b5181713b4f489ca63ec79d']::text[];
  targets constant text[] := ARRAY[
    '4ccc75a353e93967655ed0391ecaf17b55eb411d8c0ee90d38b07d6b5b0e1ccb',
    'f599009d42dcf440bf5ba9dd2b5ff5a1aef9756adac5aaf4561c5fcf2932f858']::text[];
BEGIN
  SELECT array_agg(scope_sha256 ORDER BY scope_sha256 COLLATE "C")
    INTO scopes FROM arena_ops.approved_scopes
   WHERE purpose LIKE 'A140 #227 judge review %';
  IF cardinality(scopes) IS DISTINCT FROM 34
    OR encode(sha256(convert_to(array_to_string(scopes,''),'UTF8')),'hex')
       IS DISTINCT FROM '5b3562a77a00296b0d0c3a419c98ed2897dba94c136119ef9c961903c725613c'
    OR (SELECT count(*) FROM public.collection_selected_slots WHERE batch_id=ANY(batches))<>6
    OR (SELECT count(*) FROM public.collection_jobs WHERE batch_id=ANY(batches))<>6
    OR (SELECT count(*) FROM public.collection_calls JOIN public.collection_jobs USING(job_id) WHERE batch_id=ANY(batches))<>6
    OR (SELECT array_agg(scope_sha256 ORDER BY scope_sha256 COLLATE "C") FROM arena_ops.priority_audit
         WHERE scope_sha256=ANY(scopes) AND applied) IS DISTINCT FROM prior
    OR (SELECT count(*) FROM arena_ops.approved_scopes WHERE scope_sha256=ANY(prior) AND enabled)<>3
    OR EXISTS (SELECT FROM arena_ops.approved_scopes WHERE scope_sha256=ANY(scopes) AND enabled
               AND NOT scope_sha256=ANY(prior||targets))
  THEN RAISE EXCEPTION 'A140 opening scope drift'; END IF;

  SELECT array_agg(encode(sha256(convert_to(d.receipt::text,'UTF8')),'hex') ORDER BY j.scenario_id) INTO signed_hashes
 FROM public.collection_jobs j JOIN public.collection_vault_dispatches d USING(job_id)
 JOIN public.collection_call_receipts r USING(job_id,request_id)
 JOIN public.collection_calls c USING(job_id,request_id)
 WHERE j.batch_id=ANY(batches) AND j.slot IN (0,1) AND j.attempt=1 AND j.finished_at IS NOT NULL
 AND d.request_id='eval-0' AND r.http_status=200 AND r.cost_microusd>0 AND r.cost_microusd<=c.reserved_microusd
 AND public.collection_verified_generator_bill_v1(j.job_id)=jsonb_build_object('calls',1,'cost_microusd',r.cost_microusd)
 AND ((j.status='accepted' AND j.artifact_sha256 IS NOT NULL AND j.scenario_id<>'J03227-s2')
   OR (j.scenario_id='J03227-s2' AND j.status='failed' AND j.price_microusd=0 AND r.cost_microusd=10604));
  IF signed_hashes IS DISTINCT FROM ARRAY[
    '6ba9b4c5778c5564bae4a384ad352af08ad1bdac1ec2ecf3f622a6115d0340e3', '1920df422fb788c039ac743786b2e82a1df1eaa9994258e8107db038d18541c7', '800cafcd1781ae461a47299600f2bab5f6c1d2e1f01a872871bed1c31d944e8f', '420f08ba5714030c0b57266dbcf417dfd135fb0f2420ea6356d3483facf00792', '27f321da11659a86c1cf511acf71695f07c7200b489235ec7022efabe71b4bfa', '44bda4d9ce8e3e08dc5d4d6e48ec87e0cf867fc8c4149ea4b5d3440f382aba5a']::text[]
  THEN RAISE EXCEPTION 'A140 signed opening evidence differs'; END IF;
  UPDATE arena_ops.approved_scopes SET enabled=true
    WHERE NOT enabled AND slot_count=10 AND (
      (scope_sha256='4ccc75a353e93967655ed0391ecaf17b55eb411d8c0ee90d38b07d6b5b0e1ccb' AND max_spend_microusd=460000)
      OR (scope_sha256='f599009d42dcf440bf5ba9dd2b5ff5a1aef9756adac5aaf4561c5fcf2932f858' AND max_spend_microusd=42000));
  IF (SELECT count(*) FROM arena_ops.approved_scopes WHERE scope_sha256=ANY(targets)
      AND enabled AND slot_count=10)<>2
  THEN RAISE EXCEPTION 'A140 primary control scopes missing'; END IF;
END $release$;
COMMIT;
