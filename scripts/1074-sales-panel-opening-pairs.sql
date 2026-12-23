-- Sales 227 supplemental panel: open only the first synthetic pair for Terra and GLM 5.2.
-- The remaining ten slots per model stay held; no selection or dispatch occurs here.
BEGIN;
SET LOCAL search_path=pg_catalog;
SET LOCAL lock_timeout='5s';
SET LOCAL statement_timeout='60s';
SELECT pg_advisory_xact_lock(hashtextextended('lab-arena-claim-control',0));
SELECT pg_advisory_xact_lock(hashtextextended('collection_claim:finney:71',0));

DO $release$
DECLARE
  batches constant text[] := ARRAY[
    'pool-3861a8e2a2553720a114d3038f2cd73a0af304c692bddec0f338fbe26ea5a14d',
    'pool-fab068324a98e3e70d8e3e5584a7ac6089985f81e67de6a4f99929d1a0d1016f'];
  expected_scopes constant text[] := ARRAY[
    '00b82629308e76b031ea8bcdad9410b3209714290a18f9726f10c130c92f9fa3',
    '26e9f8b8273ba1f76af2702c3b0790404f4fed7e6ac09129db7862e34083a379',
    '4f2f7c988b47f6b5d29ce06a3d208637d4f24bef7b8aec90350877efba483312',
    'a0462866225826bb9bb337794a27f6a2d7d868735cbb6121f2627f9058334943'];
  targets constant text[] := ARRAY[
    '26e9f8b8273ba1f76af2702c3b0790404f4fed7e6ac09129db7862e34083a379',
    '4f2f7c988b47f6b5d29ce06a3d208637d4f24bef7b8aec90350877efba483312'];
  scopes text[];
BEGIN
  SELECT array_agg(scope_sha256 ORDER BY scope_sha256 COLLATE "C")
    INTO scopes FROM arena_ops.approved_scopes
   WHERE purpose LIKE 'Sales panel #227 writing %';
  IF scopes IS DISTINCT FROM expected_scopes
     OR (SELECT count(*) FROM public.collection_evaluation_rosters WHERE batch_id=ANY(batches))<>2
     OR EXISTS (SELECT FROM public.collection_selected_slots WHERE batch_id=ANY(batches))
     OR EXISTS (SELECT FROM public.collection_jobs WHERE batch_id=ANY(batches))
     OR EXISTS (SELECT FROM arena_ops.priority_audit WHERE scope_sha256=ANY(scopes) AND applied)
     OR EXISTS (SELECT FROM arena_ops.approved_scopes WHERE scope_sha256=ANY(scopes)
                AND enabled AND NOT scope_sha256=ANY(targets))
     OR (SELECT count(*) FROM arena_ops.approved_scopes WHERE scope_sha256=ANY(targets) AND enabled) NOT IN (0,2)
  THEN RAISE EXCEPTION 'Sales 227 supplemental panel sales screen scope drift or prior activity'; END IF;

  UPDATE arena_ops.approved_scopes SET enabled=true
   WHERE NOT enabled AND scope_sha256=ANY(targets) AND slot_count=2
     AND (scope_sha256,max_spend_microusd) IN (VALUES
       ('26e9f8b8273ba1f76af2702c3b0790404f4fed7e6ac09129db7862e34083a379',54000),
       ('4f2f7c988b47f6b5d29ce06a3d208637d4f24bef7b8aec90350877efba483312',54000));
  IF (SELECT count(*) FROM arena_ops.approved_scopes WHERE scope_sha256=ANY(targets)
      AND enabled AND slot_count=2 AND (scope_sha256,max_spend_microusd) IN (VALUES
       ('26e9f8b8273ba1f76af2702c3b0790404f4fed7e6ac09129db7862e34083a379',54000),
       ('4f2f7c988b47f6b5d29ce06a3d208637d4f24bef7b8aec90350877efba483312',54000)))<>2
     OR (SELECT count(*) FROM arena_ops.approved_scopes WHERE scope_sha256=ANY(scopes)
         AND NOT enabled)<>2
  THEN RAISE EXCEPTION 'Sales 227 supplemental panel must enable exactly the two opening pairs'; END IF;
END $release$;
COMMIT;
