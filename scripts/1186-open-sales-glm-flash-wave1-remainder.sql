-- Poet sales-1000-glm-flash-2026-12-25. Open the rest of wave 1 after its five opening pairs.
-- 7 registered windows, 90 slots, at most $0.718964 of SN71 provider charges.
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
  arm constant text := 'Sales 1000 GLM-Flash (sales-1000-glm-flash-2026-12-25) wave ';
  wave_one constant text[] := ARRAY[
    'pool-1896958899b9fc363a0c13666673d709c13622afc182f9242d5a98c0aa5329d2',
    'pool-57b28025e69c474e975470b5458d659fcd9c6221810fceb4f5704676bcfe81c5',
    'pool-b0596f340f79b38585f112e3d69ea23eab8f66365fdf9e60cc674ea2d7a2c8b7',
    'pool-bdc157821f736a1692f03d41d668a4fa6424a641d3d6f0696e18407b173616f8',
    'pool-c5f3cb0d880aecea9160ad14fb30aa413d2fbb954bf50883e4021d0ae6a106f1'];
  targets text[]; pinned text; changed integer;
BEGIN
  PERFORM 1 FROM arena_ops.approved_scopes WHERE starts_with(purpose,arm) ORDER BY scope_sha256 FOR UPDATE;
  SELECT array_agg(scope_sha256 ORDER BY scope_sha256 COLLATE "C"),
         encode(sha256(convert_to(string_agg(scope_sha256||':'||slot_count||':'||max_spend_microusd||';',
            '' ORDER BY scope_sha256 COLLATE "C"),'UTF8')),'hex')
    INTO targets,pinned FROM arena_ops.approved_scopes
   WHERE starts_with(purpose,arm) AND purpose LIKE '%) wave 1 depth %' AND purpose NOT LIKE '% part 1';
  IF pinned IS DISTINCT FROM '86cdf35b4e77ff6c1e2bbad411be854895aacd015e21e926f663d742b76c8ccd'
  THEN RAISE EXCEPTION 'Sales GLM-Flash wave 1 windows differ'; END IF;
  -- Rerunning after these windows open changes nothing.
  IF NOT EXISTS (SELECT FROM arena_ops.approved_scopes WHERE scope_sha256=ANY(targets) AND NOT enabled)
  THEN RETURN; END IF;
  -- Windows that must already be open, and no others.
  IF (SELECT count(*) FROM arena_ops.approved_scopes
       WHERE starts_with(purpose,arm) AND enabled AND NOT scope_sha256=ANY(targets))<>5
     OR EXISTS (SELECT FROM arena_ops.approved_scopes
       WHERE starts_with(purpose,arm) AND enabled AND NOT scope_sha256=ANY(targets) AND NOT (purpose LIKE '%) wave 1 depth % part 1'))
  THEN RAISE EXCEPTION 'Sales GLM-Flash wave 1 open windows differ'; END IF;
  IF EXISTS (SELECT FROM unnest(wave_one) AS t(bid)
              WHERE public.collection_evaluation_canary_complete_v1(bid) IS NOT TRUE)
  THEN RAISE EXCEPTION 'Sales GLM-Flash wave 1 needs every opening pair accepted and billed'; END IF;

  UPDATE arena_ops.approved_scopes SET enabled=true WHERE scope_sha256=ANY(targets) AND NOT enabled;
  GET DIAGNOSTICS changed=ROW_COUNT;
  IF changed<>7 THEN RAISE EXCEPTION 'Sales GLM-Flash wave 1 partial release'; END IF;
END $release$;
COMMIT;
