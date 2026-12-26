-- Poet 907. Only the first two ledger probes. Keep the other 98 pilot and 500 main slots disabled.
-- Apply only after disabled 1238, independent review and verified live reader readiness.
-- Original source 550c40c6083b0065059005cc69735e53f9ecd516
-- Input pin 293b37913ae96ec1f8a0173df29b0d1eef3c20473cbe094f93b661c2f6dc0cd3
-- Native inventory ac705f26164cf8109a54a90480d8bbc4079736c9400d25e47643d00cdd084aba
-- Selection, live capacity checks and signed returns remain separate.
BEGIN;
SET LOCAL search_path=pg_catalog;
SET LOCAL lock_timeout='5s';
SET LOCAL statement_timeout='60s';
SELECT pg_advisory_xact_lock(hashtextextended('lab-arena-claim-control',0));
SELECT pg_advisory_xact_lock(hashtextextended('collection_refill:finney:71',0));
SELECT pg_advisory_xact_lock(hashtextextended('collection_claim:finney:71',0));

DO $opening$
DECLARE
  label constant text := 'Muse CL (glimmer-contract-read-2026-12-26) ';
  opening constant text := '16ff8750e560a5fe609ffe55aaf5401ad26dbff35e376cd5ebb64533a25912d4';
  model_id constant text := 'meta/muse-glimmer-1.5';
  names text[];
  scopes text[];
BEGIN
  PERFORM 1 FROM arena_ops.approved_scopes WHERE purpose LIKE label||'%'
    ORDER BY scope_sha256 FOR UPDATE;
  -- Reconstruct the two original ordered lists. No substitute receipt or extra scope.
  SELECT array_agg(a.scope_sha256 ORDER BY i, part.ord) INTO scopes
    FROM generate_series(0,29) AS block(i)
    CROSS JOIN (VALUES (1,'canary',2),(2,'held',18)) AS part(ord,kind,n)
    JOIN arena_ops.approved_scopes a
      ON a.purpose=label||'CL'||lpad(i::text,3,'0')||' '||part.kind
     AND a.slot_count=part.n AND a.max_spend_microusd=part.n*22500;
  IF (SELECT count(*) FROM arena_ops.approved_scopes WHERE purpose LIKE label||'%')<>60
     OR cardinality(scopes) IS DISTINCT FROM 60 OR scopes[1] IS DISTINCT FROM opening
     OR encode(sha256(convert_to(array_to_string(scopes,','),'UTF8')),'hex') IS DISTINCT FROM
        '3600260c7fbdec45f170d4310c9422b2c8a9b2966b00554f707d4f30bd66b292'
     OR EXISTS (SELECT FROM arena_ops.approved_scopes WHERE scope_sha256=ANY(scopes)
                AND enabled AND scope_sha256<>opening)
     OR EXISTS (SELECT FROM arena_ops.priority_audit WHERE scope_sha256=ANY(scopes))
  THEN RAISE EXCEPTION 'CL opening requires the original unused scopes'; END IF;

  WITH wanted AS (
    SELECT i, jsonb_agg('CL'||lpad(i::text,3,'0')||'-s'||j::text ORDER BY j) AS ids,
           jsonb_agg(model_id ORDER BY j) AS models
      FROM generate_series(0,29) block(i) CROSS JOIN generate_series(1,20) item(j) GROUP BY i
  )
  SELECT array_agg(b.batch_id ORDER BY w.i) INTO names
    FROM wanted w JOIN public.collection_batches b ON b.scenario_ids=w.ids
    JOIN public.collection_evaluation_rosters e ON e.batch_id=b.batch_id
   WHERE b.mode='live' AND b.harness_commit='550c40c6083b0065059005cc69735e53f9ecd516'
     AND b.experiment_terms_hash='sha256:1655fcba4ba721aa1559c073e1430853450b1771ebf2dea7c74c5a74c4768df1'
     AND b.models=w.models AND b.prices=jsonb_build_object(model_id,0)
     AND b.budgets=jsonb_build_object(model_id,22500)
     AND e.namespace='evaluation' AND e.purpose='evaluation_chat_v1'
     AND e.canary_slots=ARRAY[0,1] AND e.max_unique_requests=64
     AND e.slot_caps=b.budgets AND e.route_map=jsonb_build_object(model_id,'deepinfra/fp4');
  IF cardinality(names) IS DISTINCT FROM 30
     OR encode(sha256(convert_to(array_to_string(names,','),'UTF8')),'hex') IS DISTINCT FROM
        '1688a3091390153a3402d625680f9ef488c7f7a9376668ca36b2e2548dc19b0a'
     OR EXISTS (SELECT FROM public.collection_batches WHERE (scenario_ids->>0) ~ '^CL[0-9]{3}-s1$'
                AND batch_id<>ALL(names))
     OR NOT EXISTS (SELECT FROM public.collection_selected_slots)
     OR EXISTS (SELECT FROM public.collection_selected_slots WHERE batch_id=ANY(names))
     OR EXISTS (SELECT FROM public.collection_jobs WHERE batch_id=ANY(names))
     OR EXISTS (SELECT FROM public.collection_standing_route_slots
                 WHERE source_batch=ANY(names) OR successor_batch=ANY(names))
     OR NOT EXISTS (SELECT FROM pg_constraint WHERE conrelid='public.collection_jobs'::regclass
                    AND conname='collection_synthetic_key_scope' AND contype='c' AND convalidated)
  THEN RAISE EXCEPTION 'CL opening requires intact idle rosters'; END IF;

  UPDATE arena_ops.approved_scopes SET enabled=true WHERE scope_sha256=opening AND NOT enabled;
  IF (SELECT count(*) FROM arena_ops.approved_scopes WHERE scope_sha256=ANY(scopes) AND enabled)<>1
     OR NOT EXISTS (SELECT FROM arena_ops.approved_scopes WHERE scope_sha256=opening AND enabled
                   AND slot_count=2 AND max_spend_microusd=45000)
  THEN RAISE EXCEPTION 'CL opening did not isolate two slots'; END IF;
END $opening$;
COMMIT;
