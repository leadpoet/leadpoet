-- A144: open only the first synthetic pair for DeepSeek V4 Pro and Kimi.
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
    'pool-0649b0c262a340c68339ae3bfb59995c2682ddc36eca05d43dd522df7ad582e2',
    'pool-2233e260bcbc98b2ca6cdf1fa61da76133cfb72f2478c675596f51ba359c83a8'];
  expected_scopes constant text[] := ARRAY[
    '1757bf5005440d6357ad00999e75066552c356e509309039e0fa4496e0c71b4f',
    '2c89031cacd349c28c659701becd820cf077fd0d51add5eaa0799d883e4f25ec',
    '632543012b3bdb23b1ba2a0d98c563c3755f480417ee170e72c4936bf96c6e43',
    'b1a9b2d27ecf5a51c75e3fd79208c5f915d2e5f7859d8b78ef14b1f99c6adadd'];
  targets constant text[] := ARRAY[
    '1757bf5005440d6357ad00999e75066552c356e509309039e0fa4496e0c71b4f',
    'b1a9b2d27ecf5a51c75e3fd79208c5f915d2e5f7859d8b78ef14b1f99c6adadd'];
  scopes text[];
BEGIN
  SELECT array_agg(scope_sha256 ORDER BY scope_sha256 COLLATE "C")
    INTO scopes FROM arena_ops.approved_scopes
   WHERE purpose LIKE 'A144 #227 sales screen %';
  IF scopes IS DISTINCT FROM expected_scopes
     OR (SELECT count(*) FROM public.collection_evaluation_rosters WHERE batch_id=ANY(batches))<>2
     OR EXISTS (SELECT FROM public.collection_selected_slots WHERE batch_id=ANY(batches))
     OR EXISTS (SELECT FROM public.collection_jobs WHERE batch_id=ANY(batches))
     OR EXISTS (SELECT FROM arena_ops.priority_audit WHERE scope_sha256=ANY(scopes) AND applied)
     OR EXISTS (SELECT FROM arena_ops.approved_scopes WHERE scope_sha256=ANY(scopes)
                AND enabled AND NOT scope_sha256=ANY(targets))
     OR (SELECT count(*) FROM arena_ops.approved_scopes WHERE scope_sha256=ANY(targets) AND enabled) NOT IN (0,2)
  THEN RAISE EXCEPTION 'A144 sales screen scope drift or prior activity'; END IF;

  UPDATE arena_ops.approved_scopes SET enabled=true
   WHERE NOT enabled AND scope_sha256=ANY(targets) AND slot_count=2
     AND (scope_sha256,max_spend_microusd) IN (VALUES
       ('1757bf5005440d6357ad00999e75066552c356e509309039e0fa4496e0c71b4f',114000),
       ('b1a9b2d27ecf5a51c75e3fd79208c5f915d2e5f7859d8b78ef14b1f99c6adadd',44000));
  IF (SELECT count(*) FROM arena_ops.approved_scopes WHERE scope_sha256=ANY(targets)
      AND enabled AND slot_count=2 AND (scope_sha256,max_spend_microusd) IN (VALUES
       ('1757bf5005440d6357ad00999e75066552c356e509309039e0fa4496e0c71b4f',114000),
       ('b1a9b2d27ecf5a51c75e3fd79208c5f915d2e5f7859d8b78ef14b1f99c6adadd',44000)))<>2
     OR (SELECT count(*) FROM arena_ops.approved_scopes WHERE scope_sha256=ANY(scopes)
         AND NOT enabled)<>2
  THEN RAISE EXCEPTION 'A144 must enable exactly the two opening pairs'; END IF;
END $release$;
COMMIT;
