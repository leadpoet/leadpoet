-- #304 development intake. Only aggregate batch and window commitments.
-- No guard changes, selection, job creation, funding or activation.
-- Operator precondition: verify the offer is absent before and after apply.
-- Keep it unstaged until separate activation. Disabled scopes alone do not
-- prevent discovery of an offer when global selection is unrestricted.
BEGIN;
SET LOCAL search_path=pg_catalog;
SET LOCAL lock_timeout='5s';
SET LOCAL statement_timeout='30s';
SELECT pg_advisory_xact_lock(hashtextextended('lab-arena-claim-control',0));
SELECT pg_advisory_xact_lock(hashtextextended('collection_claim:finney:71',0));

DO $registration$
DECLARE
  batch constant text := 'pool-4ff3deabe428c51f3b694b9f7f26a6d4f8f02f3ed582a1d55baf8dc0432bb7b5';
  pins constant text[] := ARRAY[
    'cf2f46a726c96821c696a6f4933ddc3f355a1d88e48be204ceaf620cca83a8ba',
    '64a190f95992bd84f15f2ee09593b6ffaa390733859fb159449bc2614c82c6fc'];
  source_commit constant text := '502aa1c6b476134180a5a5c97ecf6bdbf0ed6293';
  terms constant text := 'sha256:1655fcba4ba721aa1559c073e1430853450b1771ebf2dea7c74c5a74c4768df1';
  model_id constant text := 'thinkingmachines/inkling-2-mini';
  routes constant jsonb := jsonb_build_object(model_id,'primeintellect/flex');
  caps constant jsonb := jsonb_build_object(model_id,5000);
  prices_map constant jsonb := jsonb_build_object(model_id,0);
  scenarios jsonb;
  models_list jsonb;
  label text;
  n integer;
BEGIN
  IF NOT EXISTS (SELECT FROM public.collection_selected_slots)
     OR strpos(pg_get_functiondef('public.collection_evaluation_job_guard_v1()'::regprocedure),batch)>0
     OR strpos(pg_get_functiondef('public.collection_evaluation_release_v1(text)'::regprocedure),batch)>0
  THEN RAISE EXCEPTION 'facility requires finite selection and no prior admission'; END IF;

  SELECT jsonb_agg('F01304-s'||i::text ORDER BY i), jsonb_agg(model_id ORDER BY i)
    INTO scenarios,models_list FROM generate_series(1,10) AS slots(i);

  INSERT INTO public.collection_evaluation_rosters
    (batch_id,namespace,purpose,route_map,slot_caps,canary_slots,max_unique_requests)
  VALUES (batch,'evaluation','evaluation_chat_v1',routes,caps,ARRAY[0,1],64)
  ON CONFLICT (batch_id) DO NOTHING;
  INSERT INTO public.collection_batches
    (batch_id,mode,harness_commit,scenario_ids,models,prices,budgets,experiment_terms_hash)
  VALUES (batch,'live',source_commit,scenarios,models_list,prices_map,caps,terms)
  ON CONFLICT (batch_id) DO NOTHING;
  IF NOT EXISTS (
    SELECT FROM public.collection_evaluation_rosters e JOIN public.collection_batches b USING(batch_id)
    WHERE b.batch_id=batch
      AND (e.namespace,e.purpose,e.route_map,e.slot_caps,e.canary_slots,e.max_unique_requests)
        = ('evaluation','evaluation_chat_v1',routes,caps,ARRAY[0,1],64)
      AND (b.mode,b.harness_commit,b.scenario_ids,b.models,b.prices,b.budgets,b.experiment_terms_hash)
        = ('live',source_commit,scenarios,models_list,prices_map,caps,terms)
  ) THEN RAISE EXCEPTION 'facility roster conflict'; END IF;

  FOR k IN 1..2 LOOP
    n := CASE WHEN k=1 THEN 2 ELSE 8 END;
    label := 'facility-source-f01304-window-'||k::text;
    INSERT INTO arena_ops.approved_scopes(scope_sha256,purpose,slot_count,max_spend_microusd,enabled)
    VALUES(pins[k],label,n,5000*n,false)
    ON CONFLICT (scope_sha256) DO NOTHING;
    IF NOT EXISTS (
      SELECT FROM arena_ops.approved_scopes a WHERE a.scope_sha256=pins[k] AND NOT a.enabled
       AND (a.purpose,a.slot_count,a.max_spend_microusd)=(label,n,5000*n)
    ) THEN RAISE EXCEPTION 'facility scope conflict'; END IF;
  END LOOP;

  IF EXISTS (SELECT FROM public.collection_selected_slots WHERE batch_id=batch)
     OR EXISTS (SELECT FROM public.collection_jobs WHERE batch_id=batch)
     OR EXISTS (SELECT FROM public.collection_standing_route_slots
                WHERE source_batch=batch OR successor_batch=batch)
     OR EXISTS (SELECT FROM arena_ops.priority_audit WHERE scope_sha256=ANY(pins))
     OR EXISTS (SELECT FROM arena_ops.approved_scopes
                 WHERE purpose LIKE 'facility-source-f01304-%' AND scope_sha256<>ALL(pins))
  THEN RAISE EXCEPTION 'reconcile facility inventory and prior activity'; END IF;
END $registration$;
COMMIT;
