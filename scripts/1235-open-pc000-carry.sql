-- Poet 908. After disabled PC installation and independent approval, allow only
-- PC000 slots 0 and 1 to be selected. No selection, claim or provider call here.
-- Review 26b3594f170fa47c4a64b256d96ae7ca56c11c4f6b82c07e5765ddf926f13f27
-- Input de70180e270ff8a53eeddb1e55d0bb9b01af0b5c83dd6c4fbb29aab55beb2544
BEGIN;
SET LOCAL search_path=pg_catalog;
SET LOCAL lock_timeout='5s';
SET LOCAL statement_timeout='60s';
SELECT pg_advisory_xact_lock(hashtextextended('lab-arena-claim-control',0));
SELECT pg_advisory_xact_lock(hashtextextended('collection_refill:finney:71',0));
SELECT pg_advisory_xact_lock(hashtextextended('collection_claim:finney:71',0));

DO $opening$
DECLARE
  study constant text := 'Muse PC (glimmer-priority-carry-2026-12-26) ';
  opening constant text := 'eec9319a8795de843d447712cff0a1961d77d1b5bd825dd5550dd7b36729f46f';
  model_id constant text := 'meta/muse-glimmer-1.5';
  batches text[];
  inventory text;
BEGIN
  PERFORM 1 FROM arena_ops.approved_scopes WHERE purpose LIKE study||'%'
    ORDER BY scope_sha256 FOR UPDATE;
  -- Commit the exact ordered prefix, batch, opening and remainder receipt
  -- identities from the private review. A changed sibling blocks this opening.
  WITH labels AS (
    SELECT 'PC'||lpad(i::text,3,'0') AS label FROM generate_series(0,101) AS seq(i)
  )
  SELECT array_agg(b.batch_id ORDER BY label COLLATE "C"),
         encode(sha256(convert_to(string_agg(label||'|'||b.batch_id||'|'||
           c.scope_sha256||'|'||h.scope_sha256, E'\n' ORDER BY label COLLATE "C"),'UTF8')), 'hex')
    INTO batches,inventory
    FROM labels
    JOIN arena_ops.approved_scopes c ON c.purpose=study||label||' canary'
    JOIN arena_ops.approved_scopes h ON h.purpose=study||label||' held'
    JOIN public.collection_batches b ON b.scenario_ids->>0=label||'-s1'
    JOIN public.collection_evaluation_rosters e USING(batch_id)
    WHERE c.slot_count=2 AND c.max_spend_microusd=45000
      AND h.slot_count=18 AND h.max_spend_microusd=405000 AND NOT h.enabled
      AND (NOT c.enabled OR c.scope_sha256=opening)
      AND b.mode='live' AND b.harness_commit='628a360a286bfcc41da999041b4388948843d555'
      AND b.experiment_terms_hash='sha256:1655fcba4ba721aa1559c073e1430853450b1771ebf2dea7c74c5a74c4768df1'
      AND b.prices=jsonb_build_object(model_id,0)
      AND b.budgets=jsonb_build_object(model_id,22500)
      AND b.scenario_ids=(SELECT jsonb_agg(label||'-s'||j::text ORDER BY j) FROM generate_series(1,20) j)
      AND b.models=to_jsonb(array_fill(model_id,ARRAY[20]))
      AND e.namespace='evaluation' AND e.purpose='evaluation_chat_v1'
      AND e.route_map=jsonb_build_object(model_id,'deepinfra/fp4')
      AND e.slot_caps=b.budgets AND e.canary_slots=ARRAY[0,1] AND e.max_unique_requests=64;

  IF cardinality(batches) IS DISTINCT FROM 102
     OR inventory IS DISTINCT FROM '45f019f1cffc10f254000a20c25264de3ccc00f2ed65d3034929991ec0ed1f66'
     OR (SELECT count(*) FROM arena_ops.approved_scopes WHERE purpose LIKE study||'%')<>204
     OR EXISTS (SELECT FROM public.collection_batches b WHERE b.batch_id<>ALL(batches)
         AND (b.scenario_ids->>0)=ANY(ARRAY(SELECT 'PC'||lpad(n::text,3,'0')||'-s1'
                                            FROM generate_series(0,101) n)))
     OR NOT EXISTS (SELECT FROM pg_constraint WHERE conrelid='public.collection_jobs'::regclass
                    AND conname='collection_synthetic_key_scope' AND contype='c' AND convalidated)
     OR NOT EXISTS (SELECT FROM public.collection_selected_slots)
     OR EXISTS (SELECT FROM public.collection_selected_slots WHERE batch_id=ANY(batches))
     OR EXISTS (SELECT FROM public.collection_jobs WHERE batch_id=ANY(batches))
     OR EXISTS (SELECT FROM public.collection_standing_route_slots
          WHERE source_batch=ANY(batches) OR successor_batch=ANY(batches))
     OR EXISTS (SELECT FROM arena_ops.priority_audit JOIN arena_ops.approved_scopes USING(scope_sha256)
          WHERE purpose LIKE study||'%')
  THEN RAISE EXCEPTION 'PC inventory changed or prior work exists'; END IF;

  UPDATE arena_ops.approved_scopes SET enabled=true
    WHERE scope_sha256=opening AND purpose=study||'PC000 canary' AND NOT enabled;
  IF NOT EXISTS (SELECT FROM arena_ops.approved_scopes WHERE scope_sha256=opening
         AND purpose=study||'PC000 canary' AND enabled AND slot_count=2 AND max_spend_microusd=45000)
     OR (SELECT count(*) FROM arena_ops.approved_scopes WHERE purpose LIKE study||'%' AND enabled)<>1
  THEN RAISE EXCEPTION 'PC000 must be the only enabled opening'; END IF;
END $opening$;
COMMIT;
