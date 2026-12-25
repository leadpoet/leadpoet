-- Poet sales-1000-glm2-2026-12-25. Open waves 2 and 3 after wave 1.
-- 59 registered windows, 900 slots, at most $88.299184 of SN71 provider charges.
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
  arm constant text := 'Sales 1000 GLM2 (sales-1000-glm2-2026-12-25) wave ';
  wave_one constant text[] := ARRAY[
    'pool-2ae858d5724d4c0a8d84a137fec00d73b75930a7bec21b32af34344d675a2437',
    'pool-39d04749b4d94040fca8f1c488aa87a9a7546ae4d13c93fa57ec84c3973b54bf',
    'pool-ab6a6d7c6759b0b72e1796754e53b4eb4bf677c185cd475e794924ae03f7c7be',
    'pool-aec61e9bf8bcb3428e73c1c11f790007c967eb449e87323ae4e38333500f763c',
    'pool-ed979869d6981a2b38b8686d42f390e8e6aaf4837523906709ebfe3a588acca4'];
  targets text[]; pinned text; changed integer;
BEGIN
  PERFORM 1 FROM arena_ops.approved_scopes WHERE starts_with(purpose,arm) ORDER BY scope_sha256 FOR UPDATE;
  SELECT array_agg(scope_sha256 ORDER BY scope_sha256 COLLATE "C"),
         encode(sha256(convert_to(string_agg(scope_sha256||':'||slot_count||':'||max_spend_microusd||';',
            '' ORDER BY scope_sha256 COLLATE "C"),'UTF8')),'hex')
    INTO targets,pinned FROM arena_ops.approved_scopes
   WHERE starts_with(purpose,arm) AND NOT purpose LIKE '%) wave 1 depth %';
  IF pinned IS DISTINCT FROM '6036867aeb56d57fb8cae7e07eafaf9a997dc0a29243f712bbc7779d5d4ec973'
  THEN RAISE EXCEPTION 'Sales GLM2 waves 2 and 3 windows differ'; END IF;
  -- Rerunning after these windows open changes nothing.
  IF NOT EXISTS (SELECT FROM arena_ops.approved_scopes WHERE scope_sha256=ANY(targets) AND NOT enabled)
  THEN RETURN; END IF;
  -- Windows that must already be open, and no others.
  IF (SELECT count(*) FROM arena_ops.approved_scopes
       WHERE starts_with(purpose,arm) AND enabled AND NOT scope_sha256=ANY(targets))<>12
     OR EXISTS (SELECT FROM arena_ops.approved_scopes
       WHERE starts_with(purpose,arm) AND enabled AND NOT scope_sha256=ANY(targets) AND NOT (purpose LIKE '%) wave 1 depth %'))
  THEN RAISE EXCEPTION 'Sales GLM2 waves 2 and 3 open windows differ'; END IF;
  -- One attempt each, all finished. A cut or failed reply counts as failed. Fewer than 5 of 100 may fail.
  IF (SELECT (count(*),count(DISTINCT (batch_id,slot)),bool_and(attempt=1 AND finished_at IS NOT NULL),
              bool_and(status IN ('accepted','failed')),count(*) FILTER (WHERE status='accepted')>95)
        FROM public.collection_jobs WHERE batch_id=ANY(wave_one))
       IS DISTINCT FROM (100::bigint,100::bigint,true,true,true)
     OR EXISTS (SELECT FROM public.collection_jobs WHERE batch_id=ANY(wave_one) AND status='accepted'
                 AND (artifact_sha256 IS NULL OR public.collection_verified_generator_bill_v1(job_id) IS NULL))
     OR EXISTS (SELECT FROM public.collection_unsettled_standing_calls
                 JOIN public.collection_jobs USING(job_id) WHERE batch_id=ANY(wave_one))
  THEN RAISE EXCEPTION 'Sales GLM2 waves 2 and 3 need wave 1 finished and billed'; END IF;

  UPDATE arena_ops.approved_scopes SET enabled=true WHERE scope_sha256=ANY(targets) AND NOT enabled;
  GET DIAGNOSTICS changed=ROW_COUNT;
  IF changed<>59 THEN RAISE EXCEPTION 'Sales GLM2 waves 2 and 3 partial release'; END IF;
END $release$;
COMMIT;
