-- Sales 227 counted panel: open only the first synthetic pair for each of the three controls.
-- The remaining ten slots per model stay held; no selection or dispatch occurs here.
BEGIN;
SET LOCAL search_path=pg_catalog;
SET LOCAL lock_timeout='5s';
SET LOCAL statement_timeout='60s';
SELECT pg_advisory_xact_lock(hashtextextended('lab-arena-claim-control',0));
SELECT pg_advisory_xact_lock(hashtextextended('collection_claim:finney:71',0));

DO $release$
DECLARE
  batches constant text[] := ARRAY['pool-506ab1c641889826bcde0ad312295e4aff9df8b3405f94e291664de088cc84e0', 'pool-4532ea10bbedf03e4c89caa6d0f26642cf9fb0c1c0bf08044599057ba9c92bb3', 'pool-ef93762a795c90ace8eb159e28261a1c9b6d86c0de8db12432516ccf5cffbefa'];
  expected_scopes constant text[] := ARRAY['28e91373409ee05f2ed4cbeea51699d56fb5307407579c60f3843870618af50c', '36839da0adedfd204bc66f83f1b5b020d49ad4a67ea2e1e86176ddc8d39d9501', '75c2f1896da9f9aea0157d2e6d71ecec8b82a067e228e734bbc441de33a0c6b5', 'd89bc30a8a4eed344f349eb9921d62ce1846db4e9503d80f92009f684426f7a6', 'e7d0c76ebdce2d686c5e56fbb61419b7a51d3551491220013ce31ec7e42b3b4a', 'ecc04f0328942133e769ec995e8c44b8ad3ec09874235affea29fc9930bf68d4'];
  targets constant text[] := ARRAY['d89bc30a8a4eed344f349eb9921d62ce1846db4e9503d80f92009f684426f7a6', '75c2f1896da9f9aea0157d2e6d71ecec8b82a067e228e734bbc441de33a0c6b5', '28e91373409ee05f2ed4cbeea51699d56fb5307407579c60f3843870618af50c'];
  scopes text[];
BEGIN
  SELECT array_agg(scope_sha256 ORDER BY scope_sha256 COLLATE "C")
    INTO scopes FROM arena_ops.approved_scopes
   WHERE purpose LIKE 'Counted panel #227 writing %';
  IF scopes IS DISTINCT FROM expected_scopes
     OR (SELECT count(*) FROM public.collection_evaluation_rosters WHERE batch_id=ANY(batches))<>3
     OR EXISTS (SELECT FROM public.collection_selected_slots WHERE batch_id=ANY(batches))
     OR EXISTS (SELECT FROM public.collection_jobs WHERE batch_id=ANY(batches))
     OR EXISTS (SELECT FROM arena_ops.priority_audit WHERE scope_sha256=ANY(scopes) AND applied)
     OR EXISTS (SELECT FROM arena_ops.approved_scopes WHERE scope_sha256=ANY(scopes)
                AND enabled AND NOT scope_sha256=ANY(targets))
     OR (SELECT count(*) FROM arena_ops.approved_scopes WHERE scope_sha256=ANY(targets) AND enabled) NOT IN (0,3)
  THEN RAISE EXCEPTION 'Sales 227 counted panel scope drift or prior activity'; END IF;

  UPDATE arena_ops.approved_scopes SET enabled=true
   WHERE NOT enabled AND scope_sha256=ANY(targets) AND slot_count=2
     AND (scope_sha256,max_spend_microusd) IN (VALUES
       ('d89bc30a8a4eed344f349eb9921d62ce1846db4e9503d80f92009f684426f7a6',92000),
       ('75c2f1896da9f9aea0157d2e6d71ecec8b82a067e228e734bbc441de33a0c6b5',54000),
       ('28e91373409ee05f2ed4cbeea51699d56fb5307407579c60f3843870618af50c',54000));
  IF (SELECT count(*) FROM arena_ops.approved_scopes WHERE scope_sha256=ANY(targets)
      AND enabled AND slot_count=2 AND (scope_sha256,max_spend_microusd) IN (VALUES
       ('d89bc30a8a4eed344f349eb9921d62ce1846db4e9503d80f92009f684426f7a6',92000),
       ('75c2f1896da9f9aea0157d2e6d71ecec8b82a067e228e734bbc441de33a0c6b5',54000),
       ('28e91373409ee05f2ed4cbeea51699d56fb5307407579c60f3843870618af50c',54000)))<>3
     OR (SELECT count(*) FROM arena_ops.approved_scopes WHERE scope_sha256=ANY(scopes)
         AND NOT enabled)<>3
  THEN RAISE EXCEPTION 'Sales 227 counted panel must enable exactly the three opening pairs'; END IF;
END $release$;
COMMIT;
