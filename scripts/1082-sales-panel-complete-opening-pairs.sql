-- Sales 227 complete panel: open only the first synthetic pair for each of the three controls.
-- The remaining ten slots per model stay held; no selection or dispatch occurs here.
BEGIN;
SET LOCAL search_path=pg_catalog;
SET LOCAL lock_timeout='5s';
SET LOCAL statement_timeout='60s';
SELECT pg_advisory_xact_lock(hashtextextended('lab-arena-claim-control',0));
SELECT pg_advisory_xact_lock(hashtextextended('collection_claim:finney:71',0));

DO $release$
DECLARE
  batches constant text[] := ARRAY['pool-fca9bd69355bef32129ea55c38a2f583986b72a4b0015499afed2603b6913ff2', 'pool-8d95428553e62470a2371546ce927f9857c73ef7f6de01ffb0305858a8c482df', 'pool-016b75a7e5f676778dc7192e5566fc06556eb302fb7dd8e29978488eacce3805'];
  expected_scopes constant text[] := ARRAY['0759f5bfc2154ea1c089df6bbe79a7f2d5495360429896dad1e6208a2ac258dd', '225bfe0129b5d2b9b6c85c18e580d2bd1736c3aa8e78ff9d6b316688b8a1135f', '5a01ebc7fecfea4de5740a8e24a3a5bf91921566375e5e9bc041740eb8eb4550', '68a3b27b4917b8a4f6a35d615fec607ebaa12574925ce3d17580469500b8fa76', 'f08106976f8cacf2e8db377b227b490d6cb664c1cb678f0263b11c57b6ba3fac', 'fbe54ccc1070b4386658bde99d62bb30e79169b21ce5bf931922fd02f6aa19eb'];
  targets constant text[] := ARRAY['5a01ebc7fecfea4de5740a8e24a3a5bf91921566375e5e9bc041740eb8eb4550', 'fbe54ccc1070b4386658bde99d62bb30e79169b21ce5bf931922fd02f6aa19eb', 'f08106976f8cacf2e8db377b227b490d6cb664c1cb678f0263b11c57b6ba3fac'];
  scopes text[];
BEGIN
  SELECT array_agg(scope_sha256 ORDER BY scope_sha256 COLLATE "C")
    INTO scopes FROM arena_ops.approved_scopes
   WHERE purpose LIKE 'Complete panel #227 writing %';
  IF scopes IS DISTINCT FROM expected_scopes
     OR (SELECT count(*) FROM public.collection_evaluation_rosters WHERE batch_id=ANY(batches))<>3
     OR EXISTS (SELECT FROM public.collection_selected_slots WHERE batch_id=ANY(batches))
     OR EXISTS (SELECT FROM public.collection_jobs WHERE batch_id=ANY(batches))
     OR EXISTS (SELECT FROM arena_ops.priority_audit WHERE scope_sha256=ANY(scopes) AND applied)
     OR EXISTS (SELECT FROM arena_ops.approved_scopes WHERE scope_sha256=ANY(scopes)
                AND enabled AND NOT scope_sha256=ANY(targets))
     OR (SELECT count(*) FROM arena_ops.approved_scopes WHERE scope_sha256=ANY(targets) AND enabled) NOT IN (0,3)
  THEN RAISE EXCEPTION 'Sales 227 complete panel scope drift or prior activity'; END IF;

  UPDATE arena_ops.approved_scopes SET enabled=true
   WHERE NOT enabled AND scope_sha256=ANY(targets) AND slot_count=2
     AND (scope_sha256,max_spend_microusd) IN (VALUES
       ('5a01ebc7fecfea4de5740a8e24a3a5bf91921566375e5e9bc041740eb8eb4550',92000),
       ('fbe54ccc1070b4386658bde99d62bb30e79169b21ce5bf931922fd02f6aa19eb',54000),
       ('f08106976f8cacf2e8db377b227b490d6cb664c1cb678f0263b11c57b6ba3fac',54000));
  IF (SELECT count(*) FROM arena_ops.approved_scopes WHERE scope_sha256=ANY(targets)
      AND enabled AND slot_count=2 AND (scope_sha256,max_spend_microusd) IN (VALUES
       ('5a01ebc7fecfea4de5740a8e24a3a5bf91921566375e5e9bc041740eb8eb4550',92000),
       ('fbe54ccc1070b4386658bde99d62bb30e79169b21ce5bf931922fd02f6aa19eb',54000),
       ('f08106976f8cacf2e8db377b227b490d6cb664c1cb678f0263b11c57b6ba3fac',54000)))<>3
     OR (SELECT count(*) FROM arena_ops.approved_scopes WHERE scope_sha256=ANY(scopes)
         AND NOT enabled)<>3
  THEN RAISE EXCEPTION 'Sales 227 complete panel must enable exactly the three opening pairs'; END IF;
END $release$;
COMMIT;
