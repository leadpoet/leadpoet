-- Sales 1000 synthetic control remainders only after six signed replies.
BEGIN;
SET LOCAL search_path=pg_catalog;
SET LOCAL lock_timeout='5s';
SET LOCAL statement_timeout='60s';
SELECT pg_advisory_xact_lock(hashtextextended('lab-arena-claim-control',0));
SELECT pg_advisory_xact_lock(hashtextextended('collection_claim:finney:71',0));

DO $release$
DECLARE
  batches constant text[] := ARRAY['pool-cccc42427eeabac8dd64b00f98dc39bafec34081833be60294230b70454821d8','pool-eb0a3f5d7e891f9efb0179e88372c3183dc5cebc1c7abfba7aaa9f8c27e6118c','pool-92fb702767eb8cfb40bcdf3737b02a30a2a262ee41003262ce5a847b8c580d2a'] ;
  scopes text[]; signed_hashes text[];
  prior constant text[] := ARRAY[
    '4192e07f0d30c27b9f1ddb1881d3e23687665e1961ee5799c57a9587f669ec6c',
    'bb0e12d4ff03ab5d466531c457ebd01101bfc637dc55646faf8e674a08556387',
    'e7a12a2c323686342772fb8acc036c7f860f983bb5774bbe5a7d0eb74540ea5c']::text[];
  targets constant text[] := ARRAY[
    '7c2df225d7d5640f7651198d387af077846a5443c0c6d1fcae10c28da07d667d',
    '938cf4dfe142bffdeaf4b70de75f7f8e474515869a5df7b4c05682d7225b8f13',
    'd9b4a2ee43d7b5e74ee0fecc30f1e40a3426a312e92d98836f6a2dc2b7fe808a']::text[];
BEGIN
  SELECT array_agg(scope_sha256 ORDER BY scope_sha256 COLLATE "C") INTO scopes FROM arena_ops.approved_scopes WHERE scope_sha256=ANY(ARRAY['e7a12a2c323686342772fb8acc036c7f860f983bb5774bbe5a7d0eb74540ea5c','d9b4a2ee43d7b5e74ee0fecc30f1e40a3426a312e92d98836f6a2dc2b7fe808a','4192e07f0d30c27b9f1ddb1881d3e23687665e1961ee5799c57a9587f669ec6c','7c2df225d7d5640f7651198d387af077846a5443c0c6d1fcae10c28da07d667d','bb0e12d4ff03ab5d466531c457ebd01101bfc637dc55646faf8e674a08556387','938cf4dfe142bffdeaf4b70de75f7f8e474515869a5df7b4c05682d7225b8f13']);
  IF cardinality(scopes) IS DISTINCT FROM 6
    OR encode(sha256(convert_to(array_to_string(scopes,''),'UTF8')),'hex')
       IS DISTINCT FROM 'f760b82fd341a4d8812dc191a9e0c979b7fd03bc61a88066979289fa83801ee8'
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
    '9a2b4d4a7ba7884c545cd7bc63209743145066733b07fd1c2109d9d955176079', 'f84a361d70d9e0e3740e25ae0171cb1882f9d6801dafbf4e6ea84732652ee6a3', '45ede9b5f4f7931770508a306b2838b3ab041a89a3a7ebc5486440d8a0c4b32b', 'd161f756105d5cf512150367a9855652a1aa7c5af5433cfc4ad9970b4f2e3723', '5a8c5d4c7b064313081a242fdf7f772435a1bd641f06fc345cddf186f9391013', '4daf2aefb53917c49b8fb233e5ffe1ebff9783145ab7db1a3fcfb61d5d3afe71']::text[]
  THEN RAISE EXCEPTION 'Sales supplemental signed opening evidence differs'; END IF;
  UPDATE arena_ops.approved_scopes SET enabled=true
    WHERE NOT enabled AND slot_count=10 AND (
      (scope_sha256='d9b4a2ee43d7b5e74ee0fecc30f1e40a3426a312e92d98836f6a2dc2b7fe808a' AND max_spend_microusd=460000)
      OR (scope_sha256='7c2df225d7d5640f7651198d387af077846a5443c0c6d1fcae10c28da07d667d' AND max_spend_microusd=270000)
      OR (scope_sha256='938cf4dfe142bffdeaf4b70de75f7f8e474515869a5df7b4c05682d7225b8f13' AND max_spend_microusd=270000));
  IF (SELECT count(*) FROM arena_ops.approved_scopes WHERE scope_sha256=ANY(targets)
      AND enabled AND slot_count=10)<>3
  THEN RAISE EXCEPTION 'Sales supplemental primary control scopes missing'; END IF;
END $release$;
COMMIT;
