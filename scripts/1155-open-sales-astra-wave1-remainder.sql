-- Poet sales-1000-astra-2026-12-25. Open the rest of wave 1 after its five opening pairs.
-- 7 registered windows, 90 slots, at most $65.192337 of SN71 provider charges.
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
  arm constant text := 'Sales 1000 Astra (sales-1000-astra-2026-12-25) wave ';
  wave_one constant text[] := ARRAY[
    'pool-2b3c9c4d64f1ce721bf119a3167b35653393688abab840f44ad87cd72f11aa1b',
    'pool-61d3495889b9ec06a73491a9fc1e6f3b11d945c597889a72727d2fbc847e8720',
    'pool-8a7939a0aab5a3149ed3de1287b4546d75f9d0571be7fb5c9b6c13c9c5593504',
    'pool-9449f9bfa8193efbeab0cf069cd9c6ed6d2863daedb96a7ac67b5e5773ebe141',
    'pool-edfbc978022cad4b79c4ec1e10d91bec7504cc1d2324a867a16073266a5c1f23'];
  targets text[]; pinned text; changed integer;
BEGIN
  PERFORM 1 FROM arena_ops.approved_scopes WHERE starts_with(purpose,arm) ORDER BY scope_sha256 FOR UPDATE;
  SELECT array_agg(scope_sha256 ORDER BY scope_sha256 COLLATE "C"),
         encode(sha256(convert_to(string_agg(scope_sha256||':'||slot_count||':'||max_spend_microusd||';',
            '' ORDER BY scope_sha256 COLLATE "C"),'UTF8')),'hex')
    INTO targets,pinned FROM arena_ops.approved_scopes
   WHERE starts_with(purpose,arm) AND purpose LIKE '%) wave 1 depth %' AND purpose NOT LIKE '% part 1';
  IF pinned IS DISTINCT FROM '86228c03750d17d7d7b37cf50e2910b612475bc99c96151b431db4d267e66d65'
  THEN RAISE EXCEPTION 'Sales Astra wave 1 windows differ'; END IF;
  -- Rerunning after these windows open changes nothing.
  IF NOT EXISTS (SELECT FROM arena_ops.approved_scopes WHERE scope_sha256=ANY(targets) AND NOT enabled)
  THEN RETURN; END IF;
  -- Windows that must already be open, and no others.
  IF (SELECT count(*) FROM arena_ops.approved_scopes
       WHERE starts_with(purpose,arm) AND enabled AND NOT scope_sha256=ANY(targets))<>5
     OR EXISTS (SELECT FROM arena_ops.approved_scopes
       WHERE starts_with(purpose,arm) AND enabled AND NOT scope_sha256=ANY(targets) AND NOT (purpose LIKE '%) wave 1 depth % part 1'))
  THEN RAISE EXCEPTION 'Sales Astra wave 1 open windows differ'; END IF;
  IF EXISTS (SELECT FROM unnest(wave_one) AS t(bid)
              WHERE public.collection_evaluation_canary_complete_v1(bid) IS NOT TRUE)
  THEN RAISE EXCEPTION 'Sales Astra wave 1 needs every opening pair accepted and billed'; END IF;

  UPDATE arena_ops.approved_scopes SET enabled=true WHERE scope_sha256=ANY(targets) AND NOT enabled;
  GET DIAGNOSTICS changed=ROW_COUNT;
  IF changed<>7 THEN RAISE EXCEPTION 'Sales Astra wave 1 partial release'; END IF;
END $release$;
COMMIT;
