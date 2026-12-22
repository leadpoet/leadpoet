-- Sales 1000 synthetic control remainders only after two signed replies.
BEGIN;
SET LOCAL search_path=pg_catalog;
SET LOCAL lock_timeout='5s';
SET LOCAL statement_timeout='60s';
SELECT pg_advisory_xact_lock(hashtextextended('lab-arena-claim-control',0));
SELECT pg_advisory_xact_lock(hashtextextended('collection_claim:finney:71',0));

DO $release$
DECLARE
  batches constant text[] := ARRAY['pool-741efa1e53d7caa9c99db757251e8c14e95f36bf8208684376f31e2fd5bcceda'] ;
  retired constant text := 'pool-2233e260bcbc98b2ca6cdf1fa61da76133cfb72f2478c675596f51ba359c83a8';
  retired_scopes constant text[] := ARRAY['1757bf5005440d6357ad00999e75066552c356e509309039e0fa4496e0c71b4f','632543012b3bdb23b1ba2a0d98c563c3755f480417ee170e72c4936bf96c6e43'];
  scopes text[]; signed_hashes text[];
  prior constant text[] := ARRAY[
    'df3b412bbc66a942be782a91024633817497cbac7b7dc63a4bfa5701977f9661']::text[];
  targets constant text[] := ARRAY[
    'eb10fc95f448cc479d9bab783b66f079b5059a2ec63aee4d0824cbd2e133769b']::text[];
BEGIN
  SELECT array_agg(scope_sha256 ORDER BY scope_sha256 COLLATE "C") INTO scopes FROM arena_ops.approved_scopes WHERE scope_sha256=ANY(ARRAY['df3b412bbc66a942be782a91024633817497cbac7b7dc63a4bfa5701977f9661','eb10fc95f448cc479d9bab783b66f079b5059a2ec63aee4d0824cbd2e133769b']);
  IF (SELECT count(*) FROM arena_ops.approved_scopes WHERE scope_sha256=ANY(retired_scopes) AND NOT enabled)<>2
    OR EXISTS (SELECT FROM public.collection_selected_slots WHERE batch_id=retired)
    OR EXISTS (SELECT FROM public.collection_jobs WHERE batch_id=retired)
    OR EXISTS (SELECT FROM arena_ops.priority_audit WHERE scope_sha256=ANY(retired_scopes))
  THEN RAISE EXCEPTION 'superseded Kimi arm changed'; END IF;
  IF cardinality(scopes) IS DISTINCT FROM 2
    OR encode(sha256(convert_to(array_to_string(scopes,''),'UTF8')),'hex')
       IS DISTINCT FROM '1c926c9aa122eb0b6c4960fcc0e7bf1ca89af6bef6d9517479bbdbe2a6280b1a'
    OR (SELECT count(*) FROM public.collection_selected_slots WHERE batch_id=ANY(batches))<>2
    OR (SELECT count(*) FROM public.collection_jobs WHERE batch_id=ANY(batches))<>2
    OR (SELECT count(*) FROM public.collection_calls JOIN public.collection_jobs USING(job_id) WHERE batch_id=ANY(batches))<>2
    OR (SELECT array_agg(scope_sha256 ORDER BY scope_sha256 COLLATE "C") FROM arena_ops.priority_audit
         WHERE scope_sha256=ANY(scopes) AND applied) IS DISTINCT FROM prior
    OR (SELECT count(*) FROM arena_ops.approved_scopes WHERE scope_sha256=ANY(prior) AND enabled)<>1
    OR EXISTS (SELECT FROM arena_ops.approved_scopes WHERE scope_sha256=ANY(scopes) AND enabled
               AND NOT scope_sha256=ANY(prior||targets))
  THEN RAISE EXCEPTION 'A144 opening scope drift'; END IF;

  SELECT array_agg(encode(sha256(convert_to(d.receipt::text,'UTF8')),'hex') ORDER BY j.scenario_id) INTO signed_hashes
 FROM public.collection_jobs j JOIN public.collection_vault_dispatches d USING(job_id)
 JOIN public.collection_call_receipts r USING(job_id,request_id)
 JOIN public.collection_calls c USING(job_id,request_id)
 WHERE j.batch_id=ANY(batches) AND j.slot IN (0,1) AND j.attempt=1 AND j.finished_at IS NOT NULL
 AND d.request_id='eval-0' AND r.http_status=200 AND r.cost_microusd>0 AND r.cost_microusd<=c.reserved_microusd
 AND public.collection_verified_generator_bill_v1(j.job_id)=jsonb_build_object('calls',1,'cost_microusd',r.cost_microusd)
 AND j.status='accepted' AND j.artifact_sha256 IS NOT NULL;
  IF signed_hashes IS DISTINCT FROM ARRAY[
    'da0644a5da03767e413cd5c2cf99f3268e907eaf58d9698405e7a0621f8b2e29', '73f7f5953f46f8f2bbc9a3f40c2519f533a7bd25b989d203a0001655cdea9a78']::text[]
  THEN RAISE EXCEPTION 'A144 signed opening evidence differs'; END IF;
  UPDATE arena_ops.approved_scopes SET enabled=true
    WHERE NOT enabled AND slot_count=10 AND (
      (scope_sha256='eb10fc95f448cc479d9bab783b66f079b5059a2ec63aee4d0824cbd2e133769b' AND max_spend_microusd=570000));
  IF (SELECT count(*) FROM arena_ops.approved_scopes WHERE scope_sha256=ANY(targets)
      AND enabled AND slot_count=10)<>1
  THEN RAISE EXCEPTION 'A144 primary control scopes missing'; END IF;
END $release$;
COMMIT;
