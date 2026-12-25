-- Poet sales-1000-opus-2026-12-25. Open waves 2 and 3 after wave 1.
-- 59 registered windows, 900 slots, at most $355.383186 of SN71 provider charges.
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
  arm constant text := 'Sales 1000 Opus (sales-1000-opus-2026-12-25) wave ';
  wave_one constant text[] := ARRAY[
    'pool-1ed8442fc8fca6b09aba0b8ed09d6c9a50505ef1d44be6b21f72951f5888d79f',
    'pool-2535d32e31c7b137069d5d691bd59e4048f6c7febf221cbb349cdb458d9ac174',
    'pool-91ac45281ca2afa7298c643fd6dfd2b75bebdd607029516383336680e0d0c955',
    'pool-bacfb2a30c86fa2e83620d527581c83de15b48218634b97f4d0850602829d465',
    'pool-fee3e7a50799d1ee8de0fa695ab7b59857c0abdaa230940290a76d837f9b79b4'];
  targets text[]; pinned text; changed integer;
BEGIN
  PERFORM 1 FROM arena_ops.approved_scopes WHERE starts_with(purpose,arm) ORDER BY scope_sha256 FOR UPDATE;
  SELECT array_agg(scope_sha256 ORDER BY scope_sha256 COLLATE "C"),
         encode(sha256(convert_to(string_agg(scope_sha256||':'||slot_count||':'||max_spend_microusd||';',
            '' ORDER BY scope_sha256 COLLATE "C"),'UTF8')),'hex')
    INTO targets,pinned FROM arena_ops.approved_scopes
   WHERE starts_with(purpose,arm) AND NOT purpose LIKE '%) wave 1 depth %';
  IF pinned IS DISTINCT FROM '0cd2709ce4c3bb91e609b0a757798062c73756516991f580f88f7b359d624128'
  THEN RAISE EXCEPTION 'Sales Opus waves 2 and 3 windows differ'; END IF;
  -- Rerunning after these windows open changes nothing.
  IF NOT EXISTS (SELECT FROM arena_ops.approved_scopes WHERE scope_sha256=ANY(targets) AND NOT enabled)
  THEN RETURN; END IF;
  -- Windows that must already be open, and no others.
  IF (SELECT count(*) FROM arena_ops.approved_scopes
       WHERE starts_with(purpose,arm) AND enabled AND NOT scope_sha256=ANY(targets))<>12
     OR EXISTS (SELECT FROM arena_ops.approved_scopes
       WHERE starts_with(purpose,arm) AND enabled AND NOT scope_sha256=ANY(targets) AND NOT (purpose LIKE '%) wave 1 depth %'))
  THEN RAISE EXCEPTION 'Sales Opus waves 2 and 3 open windows differ'; END IF;
  -- One attempt each, all finished. A cut or failed reply counts as failed. Fewer than 5 of 100 may fail.
  IF (SELECT (count(*),count(DISTINCT (batch_id,slot)),bool_and(attempt=1 AND finished_at IS NOT NULL),
              bool_and(status IN ('accepted','failed')),count(*) FILTER (WHERE status='accepted')>95)
        FROM public.collection_jobs WHERE batch_id=ANY(wave_one))
       IS DISTINCT FROM (100::bigint,100::bigint,true,true,true)
     OR EXISTS (SELECT FROM public.collection_jobs WHERE batch_id=ANY(wave_one) AND status='accepted'
                 AND (artifact_sha256 IS NULL OR public.collection_verified_generator_bill_v1(job_id) IS NULL))
     OR EXISTS (SELECT FROM public.collection_unsettled_standing_calls
                 JOIN public.collection_jobs USING(job_id) WHERE batch_id=ANY(wave_one))
  THEN RAISE EXCEPTION 'Sales Opus waves 2 and 3 need wave 1 finished and billed'; END IF;

  UPDATE arena_ops.approved_scopes SET enabled=true WHERE scope_sha256=ANY(targets) AND NOT enabled;
  GET DIAGNOSTICS changed=ROW_COUNT;
  IF changed<>59 THEN RAISE EXCEPTION 'Sales Opus waves 2 and 3 partial release'; END IF;
END $release$;
COMMIT;
