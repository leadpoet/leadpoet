-- Poet sales-1000-sol-2026-12-25. Open the rest of wave 1 after its five opening pairs.
-- 7 registered windows, 90 slots, at most $26.120468 of SN71 provider charges.
-- Requires both replies of every opening pair accepted and billed.
-- No selection, job, roster, route, cap or reward change.
BEGIN;
SET LOCAL search_path=pg_catalog;
SET LOCAL lock_timeout='5s';
SET LOCAL statement_timeout='60s';
SELECT pg_advisory_xact_lock(hashtextextended('lab-arena-claim-control',0));
SELECT pg_advisory_xact_lock(hashtextextended('collection_claim:finney:71',0));

DO $release$
DECLARE
  arm constant text := 'Sales 1000 Sol (sales-1000-sol-2026-12-25) wave ';
  wave_one constant text[] := ARRAY[
    'pool-11711cebaa3425fa147292cd6b693f750ba552900120ccc19655c8bda864ab32',
    'pool-13b2b6f602951b6b238fa09ed7dda65fc5d112eabcef2d28acaa2d045abf821c',
    'pool-79b88daf4e0226bfdc4cfa877aea0a244020b110f72c317aa3dd9a670c68b22e',
    'pool-95d8774407fbcd6e7f2f88645bd40776a64d9014cb7f5444b3a696e7dc5031b3',
    'pool-c692744229dac6f161b251086ea216897f738152b59f0c9654f8353a1649a744'];
  targets text[]; pinned text; changed integer;
BEGIN
  PERFORM 1 FROM arena_ops.approved_scopes WHERE starts_with(purpose,arm) ORDER BY scope_sha256 FOR UPDATE;
  SELECT array_agg(scope_sha256 ORDER BY scope_sha256 COLLATE "C"),
         encode(sha256(convert_to(string_agg(scope_sha256||':'||slot_count||':'||max_spend_microusd||';',
            '' ORDER BY scope_sha256 COLLATE "C"),'UTF8')),'hex')
    INTO targets,pinned FROM arena_ops.approved_scopes
   WHERE starts_with(purpose,arm) AND purpose LIKE '%) wave 1 depth %' AND purpose NOT LIKE '% part 1';
  IF pinned IS DISTINCT FROM '216c76fe58e593d870a4f025a7e3f71465a6bea8eca2971f39060cfa51f84385'
  THEN RAISE EXCEPTION 'Sales Sol wave 1 windows differ'; END IF;
  -- Rerunning after these windows open changes nothing.
  IF NOT EXISTS (SELECT FROM arena_ops.approved_scopes WHERE scope_sha256=ANY(targets) AND NOT enabled)
  THEN RETURN; END IF;
  -- Windows that must already be open, and no others.
  IF (SELECT count(*) FROM arena_ops.approved_scopes
       WHERE starts_with(purpose,arm) AND enabled AND NOT scope_sha256=ANY(targets))<>5
     OR EXISTS (SELECT FROM arena_ops.approved_scopes
       WHERE starts_with(purpose,arm) AND enabled AND NOT scope_sha256=ANY(targets) AND NOT (purpose LIKE '%) wave 1 depth % part 1'))
  THEN RAISE EXCEPTION 'Sales Sol wave 1 open windows differ'; END IF;
  IF EXISTS (SELECT FROM unnest(wave_one) AS t(bid)
              WHERE public.collection_evaluation_canary_complete_v1(bid) IS NOT TRUE)
  THEN RAISE EXCEPTION 'Sales Sol wave 1 needs every opening pair accepted and billed'; END IF;

  UPDATE arena_ops.approved_scopes SET enabled=true WHERE scope_sha256=ANY(targets) AND NOT enabled;
  GET DIAGNOSTICS changed=ROW_COUNT;
  IF changed<>7 THEN RAISE EXCEPTION 'Sales Sol wave 1 partial release'; END IF;
END $release$;
COMMIT;
