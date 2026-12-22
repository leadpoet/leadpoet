-- Sales 1000 synthetic control remainders only after six signed replies.
BEGIN;
SET LOCAL search_path=pg_catalog;
SET LOCAL lock_timeout='5s';
SET LOCAL statement_timeout='60s';
SELECT pg_advisory_xact_lock(hashtextextended('lab-arena-claim-control',0));
SELECT pg_advisory_xact_lock(hashtextextended('collection_claim:finney:71',0));

DO $release$
DECLARE
  batches constant text[] := ARRAY['pool-506ab1c641889826bcde0ad312295e4aff9df8b3405f94e291664de088cc84e0','pool-4532ea10bbedf03e4c89caa6d0f26642cf9fb0c1c0bf08044599057ba9c92bb3','pool-ef93762a795c90ace8eb159e28261a1c9b6d86c0de8db12432516ccf5cffbefa'] ;
  scopes text[]; signed_hashes text[];
  prior constant text[] := ARRAY[
    '28e91373409ee05f2ed4cbeea51699d56fb5307407579c60f3843870618af50c',
    '75c2f1896da9f9aea0157d2e6d71ecec8b82a067e228e734bbc441de33a0c6b5',
    'd89bc30a8a4eed344f349eb9921d62ce1846db4e9503d80f92009f684426f7a6']::text[];
  targets constant text[] := ARRAY[
    '36839da0adedfd204bc66f83f1b5b020d49ad4a67ea2e1e86176ddc8d39d9501',
    'e7d0c76ebdce2d686c5e56fbb61419b7a51d3551491220013ce31ec7e42b3b4a',
    'ecc04f0328942133e769ec995e8c44b8ad3ec09874235affea29fc9930bf68d4']::text[];
BEGIN
  SELECT array_agg(scope_sha256 ORDER BY scope_sha256 COLLATE "C") INTO scopes FROM arena_ops.approved_scopes WHERE scope_sha256=ANY(ARRAY['d89bc30a8a4eed344f349eb9921d62ce1846db4e9503d80f92009f684426f7a6','e7d0c76ebdce2d686c5e56fbb61419b7a51d3551491220013ce31ec7e42b3b4a','75c2f1896da9f9aea0157d2e6d71ecec8b82a067e228e734bbc441de33a0c6b5','36839da0adedfd204bc66f83f1b5b020d49ad4a67ea2e1e86176ddc8d39d9501','28e91373409ee05f2ed4cbeea51699d56fb5307407579c60f3843870618af50c','ecc04f0328942133e769ec995e8c44b8ad3ec09874235affea29fc9930bf68d4']);
  IF cardinality(scopes) IS DISTINCT FROM 6
    OR encode(sha256(convert_to(array_to_string(scopes,''),'UTF8')),'hex')
       IS DISTINCT FROM '616c17847a01b1d9d52ba0acad5e1777a1d668e65154c828358484630dcab71d'
    OR (SELECT count(*) FROM public.collection_selected_slots WHERE batch_id=ANY(batches))<>6
    OR (SELECT count(*) FROM public.collection_jobs WHERE batch_id=ANY(batches))<>6
    OR (SELECT count(*) FROM public.collection_calls JOIN public.collection_jobs USING(job_id) WHERE batch_id=ANY(batches))<>6
    OR (SELECT array_agg(scope_sha256 ORDER BY scope_sha256 COLLATE "C") FROM arena_ops.priority_audit
         WHERE scope_sha256=ANY(scopes) AND applied) IS DISTINCT FROM prior
    OR (SELECT count(*) FROM arena_ops.approved_scopes WHERE scope_sha256=ANY(prior) AND enabled)<>3
    OR EXISTS (SELECT FROM arena_ops.approved_scopes WHERE scope_sha256=ANY(scopes) AND enabled
               AND NOT scope_sha256=ANY(prior||targets))
  THEN RAISE EXCEPTION 'Sales supplemental opening scope drift'; END IF;

  SELECT array_agg(encode(sha256(convert_to(d.receipt::text,'UTF8')),'hex') ORDER BY j.scenario_id) INTO signed_hashes
 FROM public.collection_jobs j JOIN public.collection_vault_dispatches d USING(job_id)
 JOIN public.collection_call_receipts r USING(job_id,request_id)
 JOIN public.collection_calls c USING(job_id,request_id)
 WHERE j.batch_id=ANY(batches) AND j.slot IN (0,1) AND j.attempt=1 AND j.finished_at IS NOT NULL
 AND d.request_id='eval-0' AND r.http_status=200 AND r.cost_microusd>0 AND r.cost_microusd<=c.reserved_microusd
 AND public.collection_verified_generator_bill_v1(j.job_id)=jsonb_build_object('calls',1,'cost_microusd',r.cost_microusd)
 AND j.status='accepted' AND j.artifact_sha256 IS NOT NULL;
  IF signed_hashes IS DISTINCT FROM ARRAY[
    '55df497035afc2215ea4558c33a8afea973e28ea763f3576674f61fb4a75d665', '8303b7e2536651ee5b3ffa3de3dd540fd596538e9118681b6609cbf180ce772f', 'c9fe334b6aacedd05529e763d0841d4aaecedaca2ced9c1e63499b71a755ca8b', 'dd0321ad909538f1e5b3198790936e72879644b2e054c033b03e7a102a16b91b', '20fec72ebede2e4ea3855d2ce6188c9d2fee33d85dc92b5b5b6f43bb7dffa142', '183193cfdffffd5f9b8e15ef32aa14fc0cb1c714305626c5c9ea9a712a494824']::text[]
  THEN RAISE EXCEPTION 'Sales supplemental signed opening evidence differs'; END IF;
  UPDATE arena_ops.approved_scopes SET enabled=true
    WHERE NOT enabled AND slot_count=10 AND (
      (scope_sha256='e7d0c76ebdce2d686c5e56fbb61419b7a51d3551491220013ce31ec7e42b3b4a' AND max_spend_microusd=460000)
      OR (scope_sha256='36839da0adedfd204bc66f83f1b5b020d49ad4a67ea2e1e86176ddc8d39d9501' AND max_spend_microusd=270000)
      OR (scope_sha256='ecc04f0328942133e769ec995e8c44b8ad3ec09874235affea29fc9930bf68d4' AND max_spend_microusd=270000));
  IF (SELECT count(*) FROM arena_ops.approved_scopes WHERE scope_sha256=ANY(targets)
      AND enabled AND slot_count=10)<>3
  THEN RAISE EXCEPTION 'Sales supplemental primary control scopes missing'; END IF;
END $release$;
COMMIT;
