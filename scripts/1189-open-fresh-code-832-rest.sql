-- Poet sales-fresh-2026-12-25. Open the rest of wave 1 after both replies of every opening pair are accepted and billed.
-- templates f3ff004f8c5cbe0a150c36177363ba3afe28e9811d99453974de38ffa493d025
-- design    1d4e744d59136826bceb9cbf98ad5e0b5c4bcfea49e2422db1f36e150967a124
-- Opens 12 windows, 192 slots, at most $2.016256 of SN71 provider charges.
-- Written by scripts/prepare_sales_study.py from 1182 to 1184. It selects, claims and dispatches nothing.
BEGIN;
SET LOCAL search_path=pg_catalog;
SET LOCAL lock_timeout='5s';
SET LOCAL statement_timeout='60s';
SELECT pg_advisory_xact_lock(hashtextextended('lab-arena-claim-control',0));
SELECT pg_advisory_xact_lock(hashtextextended('collection_claim:finney:71',0));

DO $release$
DECLARE
  arm constant text := 'Fresh code 832 (sales-fresh-2026-12-25) wave ';
  wave_one constant text[] := ARRAY[
    'pool-5c6fdf73579cf58f6ce61ad7d9d8a6bad10b8abc0d3bf1a2ca3bfd5886dc772b',
    'pool-60dd03728e98d72268cd96d39a5ff9c1254489eb3ad4a3e967c9ec093c53e3a4',
    'pool-9e20223c8a304699398cf69241b478902af5f64e776f1f5370ce2fc7faedbe7f',
    'pool-d9b69df6f03e9720b06195508fbc645c392213519d2ee2453b46400fca2be941'];
  targets text[]; pinned text; changed integer;
BEGIN
  PERFORM 1 FROM arena_ops.approved_scopes WHERE starts_with(purpose,arm) ORDER BY scope_sha256 FOR UPDATE;
  SELECT array_agg(scope_sha256 ORDER BY scope_sha256 COLLATE "C"),
         encode(sha256(convert_to(string_agg(scope_sha256||':'||slot_count||':'||max_spend_microusd||';',
            '' ORDER BY scope_sha256 COLLATE "C"),'UTF8')),'hex')
    INTO targets,pinned FROM arena_ops.approved_scopes
   WHERE starts_with(purpose,arm) AND purpose LIKE '%) wave 1 depth %' AND purpose NOT LIKE '% part 1';
  IF pinned IS DISTINCT FROM '0f5770071aa412e1151cec108d4ba33d50c9ddec431e044a9ae8c74d5fb3981e'
  THEN RAISE EXCEPTION 'Fresh code 832 wave 1 windows differ'; END IF;
  -- Rerunning after these windows open changes nothing.
  IF NOT EXISTS (SELECT FROM arena_ops.approved_scopes WHERE scope_sha256=ANY(targets) AND NOT enabled)
  THEN RETURN; END IF;
  -- Windows that must already be open, and no others.
  IF (SELECT count(*) FROM arena_ops.approved_scopes
       WHERE starts_with(purpose,arm) AND enabled AND NOT scope_sha256=ANY(targets))<>4
     OR EXISTS (SELECT FROM arena_ops.approved_scopes
       WHERE starts_with(purpose,arm) AND enabled AND NOT scope_sha256=ANY(targets) AND NOT (purpose LIKE '%) wave 1 depth % part 1'))
  THEN RAISE EXCEPTION 'Fresh code 832 wave 1 open windows differ'; END IF;
  IF EXISTS (SELECT FROM unnest(wave_one) AS t(bid)
              WHERE public.collection_evaluation_canary_complete_v1(bid) IS NOT TRUE)
  THEN RAISE EXCEPTION 'Fresh code 832 wave 1 needs every opening pair accepted and billed'; END IF;

  UPDATE arena_ops.approved_scopes SET enabled=true WHERE scope_sha256=ANY(targets) AND NOT enabled;
  GET DIAGNOSTICS changed=ROW_COUNT;
  IF changed<>12 THEN RAISE EXCEPTION 'Fresh code 832 wave 1 partial release'; END IF;
END $release$;
COMMIT;
