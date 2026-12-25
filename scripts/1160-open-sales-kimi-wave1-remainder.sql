-- Poet sales-1000-kimi-2026-12-25. Open the rest of wave 1 after its five opening pairs.
-- 7 registered windows, 90 slots, at most $17.134777 of SN71 provider charges.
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
  arm constant text := 'Sales 1000 Kimi (sales-1000-kimi-2026-12-25) wave ';
  wave_one constant text[] := ARRAY[
    'pool-93036be8df552c3f0a8d6101183e749682572e0c320470dd959d5bcff115f42e',
    'pool-c834ada55f9f5d50139a419b48074287ae0428068d5d4df0ce811802fb659b7b',
    'pool-de4adec361b3f0df9010794292ba6ff24d3b89b42a8ba392740821b61ad2a742',
    'pool-f9d9fbbfa3af87ac5e41492bf6f7a7cb65b3b9300f05725946bc063fa36a24a2',
    'pool-fba771f6fb4a80343da13fc2b2cc5436ff8d7ceb2d742dd0def871f186d94e92'];
  targets text[]; pinned text; changed integer;
BEGIN
  PERFORM 1 FROM arena_ops.approved_scopes WHERE starts_with(purpose,arm) ORDER BY scope_sha256 FOR UPDATE;
  SELECT array_agg(scope_sha256 ORDER BY scope_sha256 COLLATE "C"),
         encode(sha256(convert_to(string_agg(scope_sha256||':'||slot_count||':'||max_spend_microusd||';',
            '' ORDER BY scope_sha256 COLLATE "C"),'UTF8')),'hex')
    INTO targets,pinned FROM arena_ops.approved_scopes
   WHERE starts_with(purpose,arm) AND purpose LIKE '%) wave 1 depth %' AND purpose NOT LIKE '% part 1';
  IF pinned IS DISTINCT FROM 'e7ea63947e9ef1eae7aa3ebe9b288fce3f5f9fe4d2d8bc4e463e4fa40a70bcf7'
  THEN RAISE EXCEPTION 'Sales Kimi wave 1 windows differ'; END IF;
  -- Rerunning after these windows open changes nothing.
  IF NOT EXISTS (SELECT FROM arena_ops.approved_scopes WHERE scope_sha256=ANY(targets) AND NOT enabled)
  THEN RETURN; END IF;
  -- Windows that must already be open, and no others.
  IF (SELECT count(*) FROM arena_ops.approved_scopes
       WHERE starts_with(purpose,arm) AND enabled AND NOT scope_sha256=ANY(targets))<>5
     OR EXISTS (SELECT FROM arena_ops.approved_scopes
       WHERE starts_with(purpose,arm) AND enabled AND NOT scope_sha256=ANY(targets) AND NOT (purpose LIKE '%) wave 1 depth % part 1'))
  THEN RAISE EXCEPTION 'Sales Kimi wave 1 open windows differ'; END IF;
  IF EXISTS (SELECT FROM unnest(wave_one) AS t(bid)
              WHERE public.collection_evaluation_canary_complete_v1(bid) IS NOT TRUE)
  THEN RAISE EXCEPTION 'Sales Kimi wave 1 needs every opening pair accepted and billed'; END IF;

  UPDATE arena_ops.approved_scopes SET enabled=true WHERE scope_sha256=ANY(targets) AND NOT enabled;
  GET DIAGNOSTICS changed=ROW_COUNT;
  IF changed<>7 THEN RAISE EXCEPTION 'Sales Kimi wave 1 partial release'; END IF;
END $release$;
COMMIT;
