-- Independent opening review SHA-256 05c67727240743c874c826de43b49323ab21e18c755fc43a69d8db264d915431
-- Sales 1000 synthetic control remainders only after six signed replies.
BEGIN;
SET LOCAL search_path=pg_catalog;
SET LOCAL lock_timeout='5s';
SET LOCAL statement_timeout='60s';
SELECT pg_advisory_xact_lock(hashtextextended('lab-arena-claim-control',0));
SELECT pg_advisory_xact_lock(hashtextextended('collection_claim:finney:71',0));

DO $release$
DECLARE
  batches constant text[] := ARRAY['pool-fca9bd69355bef32129ea55c38a2f583986b72a4b0015499afed2603b6913ff2','pool-8d95428553e62470a2371546ce927f9857c73ef7f6de01ffb0305858a8c482df','pool-016b75a7e5f676778dc7192e5566fc06556eb302fb7dd8e29978488eacce3805'] ;
  scopes text[]; signed_hashes text[];
  prior constant text[] := ARRAY[
    '5a01ebc7fecfea4de5740a8e24a3a5bf91921566375e5e9bc041740eb8eb4550',
    'f08106976f8cacf2e8db377b227b490d6cb664c1cb678f0263b11c57b6ba3fac',
    'fbe54ccc1070b4386658bde99d62bb30e79169b21ce5bf931922fd02f6aa19eb']::text[];
  targets constant text[] := ARRAY[
    '0759f5bfc2154ea1c089df6bbe79a7f2d5495360429896dad1e6208a2ac258dd',
    '225bfe0129b5d2b9b6c85c18e580d2bd1736c3aa8e78ff9d6b316688b8a1135f',
    '68a3b27b4917b8a4f6a35d615fec607ebaa12574925ce3d17580469500b8fa76']::text[];
BEGIN
  SELECT array_agg(scope_sha256 ORDER BY scope_sha256 COLLATE "C") INTO scopes FROM arena_ops.approved_scopes WHERE scope_sha256=ANY(ARRAY['5a01ebc7fecfea4de5740a8e24a3a5bf91921566375e5e9bc041740eb8eb4550','0759f5bfc2154ea1c089df6bbe79a7f2d5495360429896dad1e6208a2ac258dd','fbe54ccc1070b4386658bde99d62bb30e79169b21ce5bf931922fd02f6aa19eb','68a3b27b4917b8a4f6a35d615fec607ebaa12574925ce3d17580469500b8fa76','f08106976f8cacf2e8db377b227b490d6cb664c1cb678f0263b11c57b6ba3fac','225bfe0129b5d2b9b6c85c18e580d2bd1736c3aa8e78ff9d6b316688b8a1135f']);
  IF cardinality(scopes) IS DISTINCT FROM 6
    OR encode(sha256(convert_to(array_to_string(scopes,''),'UTF8')),'hex')
       IS DISTINCT FROM '51b13c8819b6b9f7fa7dea6d1448a2a7b8dc0c51f361584eaa23b2907183e82e'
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
    '0e8e186a309d161d02e1e960cac15ec8f3369884815e705b41c9f22ace786f05', 'edc956af5a73080826c72e3952847034d40a914bb5343394af199b2dc986af60', '023c448034339d864ee052a77813fa58630f2671528b967ebf1cb983d3129c10', 'e4dba0ed23b5de922738ffa02ae89caee52c33534c9957eb7875ec57353a23ff', 'd2bc1846aa87a09c376ffe9f4140bf81c4e53ae69a21b6f018ffc07e93904ee5', '6e5eda49c9fea94f630ad3901a6b916aac75900b0d80f6ccc6d6c0833107920e']::text[]
  THEN RAISE EXCEPTION 'Sales supplemental signed opening evidence differs'; END IF;
  UPDATE arena_ops.approved_scopes SET enabled=true
    WHERE NOT enabled AND slot_count=10 AND (
      (scope_sha256='0759f5bfc2154ea1c089df6bbe79a7f2d5495360429896dad1e6208a2ac258dd' AND max_spend_microusd=460000)
      OR (scope_sha256='68a3b27b4917b8a4f6a35d615fec607ebaa12574925ce3d17580469500b8fa76' AND max_spend_microusd=270000)
      OR (scope_sha256='225bfe0129b5d2b9b6c85c18e580d2bd1736c3aa8e78ff9d6b316688b8a1135f' AND max_spend_microusd=270000));
  IF (SELECT count(*) FROM arena_ops.approved_scopes WHERE scope_sha256=ANY(targets)
      AND enabled AND slot_count=10 AND (scope_sha256,max_spend_microusd) IN (VALUES
      ('0759f5bfc2154ea1c089df6bbe79a7f2d5495360429896dad1e6208a2ac258dd',460000),('68a3b27b4917b8a4f6a35d615fec607ebaa12574925ce3d17580469500b8fa76',270000),('225bfe0129b5d2b9b6c85c18e580d2bd1736c3aa8e78ff9d6b316688b8a1135f',270000)))<>3
  THEN RAISE EXCEPTION 'Sales supplemental primary control scopes missing'; END IF;
END $release$;
COMMIT;
