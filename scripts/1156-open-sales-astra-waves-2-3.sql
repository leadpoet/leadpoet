-- Poet sales-1000-astra-2026-12-25. Open waves 2 and 3 after wave 1.
-- 59 registered windows, 900 slots, at most $710.765265 of SN71 provider charges.
-- Requires wave 1 finished and billed with fewer than 5 of 100 failed.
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
   WHERE starts_with(purpose,arm) AND NOT purpose LIKE '%) wave 1 depth %';
  IF pinned IS DISTINCT FROM 'b8c2fc5e7ec3512dcfadca94e2d913b72c44af89a2a0b1825e2185a016ae36eb'
  THEN RAISE EXCEPTION 'Sales Astra waves 2 and 3 windows differ'; END IF;
  -- Rerunning after these windows open changes nothing.
  IF NOT EXISTS (SELECT FROM arena_ops.approved_scopes WHERE scope_sha256=ANY(targets) AND NOT enabled)
  THEN RETURN; END IF;
  -- Windows that must already be open, and no others.
  IF (SELECT count(*) FROM arena_ops.approved_scopes
       WHERE starts_with(purpose,arm) AND enabled AND NOT scope_sha256=ANY(targets))<>12
     OR EXISTS (SELECT FROM arena_ops.approved_scopes
       WHERE starts_with(purpose,arm) AND enabled AND NOT scope_sha256=ANY(targets) AND NOT (purpose LIKE '%) wave 1 depth %'))
  THEN RAISE EXCEPTION 'Sales Astra waves 2 and 3 open windows differ'; END IF;
  -- One attempt each, all finished. A cut or failed reply counts as failed. Fewer than 5 of 100 may fail.
  IF (SELECT (count(*),count(DISTINCT (batch_id,slot)),bool_and(attempt=1 AND finished_at IS NOT NULL),
              bool_and(status IN ('accepted','failed')),count(*) FILTER (WHERE status='accepted')>95)
        FROM public.collection_jobs WHERE batch_id=ANY(wave_one))
       IS DISTINCT FROM (100::bigint,100::bigint,true,true,true)
     OR EXISTS (SELECT FROM public.collection_jobs WHERE batch_id=ANY(wave_one) AND status='accepted'
                 AND (artifact_sha256 IS NULL OR public.collection_verified_generator_bill_v1(job_id) IS NULL))
     OR EXISTS (SELECT FROM public.collection_unsettled_standing_calls
                 JOIN public.collection_jobs USING(job_id) WHERE batch_id=ANY(wave_one))
  THEN RAISE EXCEPTION 'Sales Astra waves 2 and 3 need wave 1 finished and billed'; END IF;

  UPDATE arena_ops.approved_scopes SET enabled=true WHERE scope_sha256=ANY(targets) AND NOT enabled;
  GET DIAGNOSTICS changed=ROW_COUNT;
  IF changed<>59 THEN RAISE EXCEPTION 'Sales Astra waves 2 and 3 partial release'; END IF;
END $release$;
COMMIT;
