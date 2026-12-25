-- Poet sales-1000-luna-2026-12-25. Open the rest of wave 1 after its five opening pairs.
-- 7 registered windows, 90 slots, at most $1.306119 of SN71 provider charges.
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
  arm constant text := 'Sales 1000 Luna (sales-1000-luna-2026-12-25) wave ';
  wave_one constant text[] := ARRAY[
    'pool-368b2b1f37707820001dbece7f4265ecf36c5a7c3bf096c10455891934c55af2',
    'pool-5b5d1635e6fe06eaa8d73b2e83e7755345170582163a0b349c1c25123bf251e1',
    'pool-b787c427b27a8e6bb8362d73c52be67b56300836f860a44e3fa813660c9616d0',
    'pool-c2f3658f58dc1999bfd6f7dbd10031fc4056f70da97be020583034ea1b4d2a33',
    'pool-d74b0425378133ad2cdbf152e15b019243febc4d7066555bb5eff7aa627811c8'];
  targets text[]; pinned text; changed integer;
BEGIN
  PERFORM 1 FROM arena_ops.approved_scopes WHERE starts_with(purpose,arm) ORDER BY scope_sha256 FOR UPDATE;
  SELECT array_agg(scope_sha256 ORDER BY scope_sha256 COLLATE "C"),
         encode(sha256(convert_to(string_agg(scope_sha256||':'||slot_count||':'||max_spend_microusd||';',
            '' ORDER BY scope_sha256 COLLATE "C"),'UTF8')),'hex')
    INTO targets,pinned FROM arena_ops.approved_scopes
   WHERE starts_with(purpose,arm) AND purpose LIKE '%) wave 1 depth %' AND purpose NOT LIKE '% part 1';
  IF pinned IS DISTINCT FROM '4392447f30577abadc2570b72e3bc7dd36dbc80ea9d4611afb6b7e356e03e580'
  THEN RAISE EXCEPTION 'Sales Luna wave 1 windows differ'; END IF;
  -- Rerunning after these windows open changes nothing.
  IF NOT EXISTS (SELECT FROM arena_ops.approved_scopes WHERE scope_sha256=ANY(targets) AND NOT enabled)
  THEN RETURN; END IF;
  -- Windows that must already be open, and no others.
  IF (SELECT count(*) FROM arena_ops.approved_scopes
       WHERE starts_with(purpose,arm) AND enabled AND NOT scope_sha256=ANY(targets))<>5
     OR EXISTS (SELECT FROM arena_ops.approved_scopes
       WHERE starts_with(purpose,arm) AND enabled AND NOT scope_sha256=ANY(targets) AND NOT (purpose LIKE '%) wave 1 depth % part 1'))
  THEN RAISE EXCEPTION 'Sales Luna wave 1 open windows differ'; END IF;
  IF EXISTS (SELECT FROM unnest(wave_one) AS t(bid)
              WHERE public.collection_evaluation_canary_complete_v1(bid) IS NOT TRUE)
  THEN RAISE EXCEPTION 'Sales Luna wave 1 needs every opening pair accepted and billed'; END IF;

  UPDATE arena_ops.approved_scopes SET enabled=true WHERE scope_sha256=ANY(targets) AND NOT enabled;
  GET DIAGNOSTICS changed=ROW_COUNT;
  IF changed<>7 THEN RAISE EXCEPTION 'Sales Luna wave 1 partial release'; END IF;
END $release$;
COMMIT;
