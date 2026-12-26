-- Poet 876. Only the first two source probes, not the other 118 pilot or 1800 main slots.
-- Apply only after disabled 1208, independent review and verified live reader readiness.
-- Original source 5a2164134e5a2a064aa0f7285fa1505dfbf40ffb
-- Input pin 09d8c11c5e9686ec68a4ae0192234c6bdee6253228e0263339ef2e7039fd6b11
-- Native inventory 493cc4a62a229606dc82c4a5208a6c3186b714b7a5c4fbb2f6191b3565ae3f8f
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
  label constant text := 'Muse EO (glimmer-evidence-origins-2026-12-26) ';
  opening constant text := '01ae1b3343402f686b4a76849ebf456974619c5f6065908a938dd15e47f52e19';
  model_id constant text := 'meta/muse-glimmer-1.5';
  names text[];
  scopes text[];
BEGIN
  PERFORM 1 FROM arena_ops.approved_scopes WHERE purpose LIKE label||'%'
    ORDER BY scope_sha256 FOR UPDATE;
  -- Reconstruct the two original ordered lists. No substitute receipt or extra scope.
  SELECT array_agg(a.scope_sha256 ORDER BY i, part.ord) INTO scopes
    FROM generate_series(0,95) AS block(i)
    CROSS JOIN (VALUES (1,'canary',2),(2,'held',18)) AS part(ord,kind,n)
    JOIN arena_ops.approved_scopes a
      ON a.purpose=label||'EO'||lpad(i::text,3,'0')||' '||part.kind
     AND a.slot_count=part.n AND a.max_spend_microusd=part.n*22500;
  IF (SELECT count(*) FROM arena_ops.approved_scopes WHERE purpose LIKE label||'%')<>192
     OR cardinality(scopes) IS DISTINCT FROM 192 OR scopes[1] IS DISTINCT FROM opening
     OR encode(sha256(convert_to(array_to_string(scopes,','),'UTF8')),'hex') IS DISTINCT FROM
        '7117a1a5d983b00027226eb21e45c4fef4a668068332325fb15c00c52e95e4dd'
     OR EXISTS (SELECT FROM arena_ops.approved_scopes WHERE scope_sha256=ANY(scopes)
                AND enabled AND scope_sha256<>opening)
     OR EXISTS (SELECT FROM arena_ops.priority_audit WHERE scope_sha256=ANY(scopes))
  THEN RAISE EXCEPTION 'EO opening requires the original unused scopes'; END IF;

  WITH wanted AS (
    SELECT i, jsonb_agg('EO'||lpad(i::text,3,'0')||'-s'||j::text ORDER BY j) AS ids,
           jsonb_agg(model_id ORDER BY j) AS models
      FROM generate_series(0,95) block(i) CROSS JOIN generate_series(1,20) item(j) GROUP BY i
  )
  SELECT array_agg(b.batch_id ORDER BY w.i) INTO names
    FROM wanted w JOIN public.collection_batches b ON b.scenario_ids=w.ids
    JOIN public.collection_evaluation_rosters e ON e.batch_id=b.batch_id
   WHERE b.mode='live' AND b.harness_commit='5a2164134e5a2a064aa0f7285fa1505dfbf40ffb'
     AND b.experiment_terms_hash='sha256:1655fcba4ba721aa1559c073e1430853450b1771ebf2dea7c74c5a74c4768df1'
     AND b.models=w.models AND b.prices=jsonb_build_object(model_id,0)
     AND b.budgets=jsonb_build_object(model_id,22500)
     AND e.namespace='evaluation' AND e.purpose='evaluation_chat_v1'
     AND e.canary_slots=ARRAY[0,1] AND e.max_unique_requests=64
     AND e.slot_caps=b.budgets AND e.route_map=jsonb_build_object(model_id,'deepinfra/fp4');
  IF cardinality(names) IS DISTINCT FROM 96
     OR encode(sha256(convert_to(array_to_string(names,','),'UTF8')),'hex') IS DISTINCT FROM
        'd200a196bab393f43401a052f5b3b81aad3501511309dccc6764e8ec0d0c90ef'
     OR EXISTS (SELECT FROM public.collection_batches WHERE (scenario_ids->>0) ~ '^EO[0-9]{3}-s1$'
                AND batch_id<>ALL(names))
     OR NOT EXISTS (SELECT FROM public.collection_selected_slots)
     OR EXISTS (SELECT FROM public.collection_selected_slots WHERE batch_id=ANY(names))
     OR EXISTS (SELECT FROM public.collection_jobs WHERE batch_id=ANY(names))
     OR EXISTS (SELECT FROM public.collection_standing_route_slots
                 WHERE source_batch=ANY(names) OR successor_batch=ANY(names))
     OR NOT EXISTS (SELECT FROM pg_constraint WHERE conrelid='public.collection_jobs'::regclass
                    AND conname='collection_synthetic_key_scope' AND contype='c' AND convalidated)
  THEN RAISE EXCEPTION 'EO opening requires intact idle rosters'; END IF;

  UPDATE arena_ops.approved_scopes SET enabled=true WHERE scope_sha256=opening AND NOT enabled;
  IF (SELECT count(*) FROM arena_ops.approved_scopes WHERE scope_sha256=ANY(scopes) AND enabled)<>1
     OR NOT EXISTS (SELECT FROM arena_ops.approved_scopes WHERE scope_sha256=opening AND enabled
                   AND slot_count=2 AND max_spend_microusd=45000)
  THEN RAISE EXCEPTION 'EO opening did not isolate two slots'; END IF;
END $opening$;
COMMIT;
