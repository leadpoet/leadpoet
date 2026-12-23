-- Sales 227 revised panel: open only the first synthetic pair for each of the three controls.
-- The remaining ten slots per model stay held; no selection or dispatch occurs here.
BEGIN;
SET LOCAL search_path=pg_catalog;
SET LOCAL lock_timeout='5s';
SET LOCAL statement_timeout='60s';
SELECT pg_advisory_xact_lock(hashtextextended('lab-arena-claim-control',0));
SELECT pg_advisory_xact_lock(hashtextextended('collection_claim:finney:71',0));

DO $release$
DECLARE
  batches constant text[] := ARRAY['pool-cccc42427eeabac8dd64b00f98dc39bafec34081833be60294230b70454821d8','pool-eb0a3f5d7e891f9efb0179e88372c3183dc5cebc1c7abfba7aaa9f8c27e6118c','pool-92fb702767eb8cfb40bcdf3737b02a30a2a262ee41003262ce5a847b8c580d2a'];
  expected_scopes constant text[] := ARRAY['4192e07f0d30c27b9f1ddb1881d3e23687665e1961ee5799c57a9587f669ec6c','7c2df225d7d5640f7651198d387af077846a5443c0c6d1fcae10c28da07d667d','938cf4dfe142bffdeaf4b70de75f7f8e474515869a5df7b4c05682d7225b8f13','bb0e12d4ff03ab5d466531c457ebd01101bfc637dc55646faf8e674a08556387','d9b4a2ee43d7b5e74ee0fecc30f1e40a3426a312e92d98836f6a2dc2b7fe808a','e7a12a2c323686342772fb8acc036c7f860f983bb5774bbe5a7d0eb74540ea5c'];
  targets constant text[] := ARRAY['e7a12a2c323686342772fb8acc036c7f860f983bb5774bbe5a7d0eb74540ea5c','4192e07f0d30c27b9f1ddb1881d3e23687665e1961ee5799c57a9587f669ec6c','bb0e12d4ff03ab5d466531c457ebd01101bfc637dc55646faf8e674a08556387'];
  scopes text[];
BEGIN
  SELECT array_agg(scope_sha256 ORDER BY scope_sha256 COLLATE "C")
    INTO scopes FROM arena_ops.approved_scopes
   WHERE purpose LIKE 'Revised panel #227 writing %';
  IF scopes IS DISTINCT FROM expected_scopes
     OR (SELECT count(*) FROM public.collection_evaluation_rosters WHERE batch_id=ANY(batches))<>3
     OR EXISTS (SELECT FROM public.collection_selected_slots WHERE batch_id=ANY(batches))
     OR EXISTS (SELECT FROM public.collection_jobs WHERE batch_id=ANY(batches))
     OR EXISTS (SELECT FROM arena_ops.priority_audit WHERE scope_sha256=ANY(scopes) AND applied)
     OR EXISTS (SELECT FROM arena_ops.approved_scopes WHERE scope_sha256=ANY(scopes)
                AND enabled AND NOT scope_sha256=ANY(targets))
     OR (SELECT count(*) FROM arena_ops.approved_scopes WHERE scope_sha256=ANY(targets) AND enabled) NOT IN (0,3)
  THEN RAISE EXCEPTION 'Sales 227 revised panel scope drift or prior activity'; END IF;

  UPDATE arena_ops.approved_scopes SET enabled=true
   WHERE NOT enabled AND scope_sha256=ANY(targets) AND slot_count=2
     AND (scope_sha256,max_spend_microusd) IN (VALUES
       ('e7a12a2c323686342772fb8acc036c7f860f983bb5774bbe5a7d0eb74540ea5c',92000),
       ('4192e07f0d30c27b9f1ddb1881d3e23687665e1961ee5799c57a9587f669ec6c',54000),
       ('bb0e12d4ff03ab5d466531c457ebd01101bfc637dc55646faf8e674a08556387',54000));
  IF (SELECT count(*) FROM arena_ops.approved_scopes WHERE scope_sha256=ANY(targets)
      AND enabled AND slot_count=2 AND (scope_sha256,max_spend_microusd) IN (VALUES
       ('e7a12a2c323686342772fb8acc036c7f860f983bb5774bbe5a7d0eb74540ea5c',92000),
       ('4192e07f0d30c27b9f1ddb1881d3e23687665e1961ee5799c57a9587f669ec6c',54000),
       ('bb0e12d4ff03ab5d466531c457ebd01101bfc637dc55646faf8e674a08556387',54000)))<>3
     OR (SELECT count(*) FROM arena_ops.approved_scopes WHERE scope_sha256=ANY(scopes)
         AND NOT enabled)<>3
  THEN RAISE EXCEPTION 'Sales 227 revised panel must enable exactly the three opening pairs'; END IF;
END $release$;
COMMIT;
