-- Poet sales-1000-mistral-2026-12-25. Open waves 2 and 3 after wave 1.
-- 59 registered windows, 900 slots, at most $6.206748 of SN71 provider charges.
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
  arm constant text := 'Sales 1000 Mistral (sales-1000-mistral-2026-12-25) wave ';
  wave_one constant text[] := ARRAY[
    'pool-4086357935a06e508f6afd9dab53833acc67c9d746dcd367161ee5b759276442',
    'pool-4330c009b8f0d1ca2d15a0f0725bdbfa820c3b150483fd59ef81ab3ab27f3644',
    'pool-5225aab8b1ea120d2277de1ef0f10b90b963964b10c07cd65f3d16b09eabbc19',
    'pool-aafcede1ee101e35b748e01b366192bcd4f6a4fc3e74fa10f023700c0b2cc0bd',
    'pool-c25f07ac72e0afe8bede1cd50af23c1fc6469e35b64410133d0a6fb84c269983'];
  targets text[]; pinned text; changed integer;
BEGIN
  PERFORM 1 FROM arena_ops.approved_scopes WHERE starts_with(purpose,arm) ORDER BY scope_sha256 FOR UPDATE;
  SELECT array_agg(scope_sha256 ORDER BY scope_sha256 COLLATE "C"),
         encode(sha256(convert_to(string_agg(scope_sha256||':'||slot_count||':'||max_spend_microusd||';',
            '' ORDER BY scope_sha256 COLLATE "C"),'UTF8')),'hex')
    INTO targets,pinned FROM arena_ops.approved_scopes
   WHERE starts_with(purpose,arm) AND NOT purpose LIKE '%) wave 1 depth %';
  IF pinned IS DISTINCT FROM '3aa548fd5e35bb290e00374a079343f8db8c92d8fa254acb13426ee08d64d2fe'
  THEN RAISE EXCEPTION 'Sales Mistral waves 2 and 3 windows differ'; END IF;
  -- Rerunning after these windows open changes nothing.
  IF NOT EXISTS (SELECT FROM arena_ops.approved_scopes WHERE scope_sha256=ANY(targets) AND NOT enabled)
  THEN RETURN; END IF;
  -- Windows that must already be open, and no others.
  IF (SELECT count(*) FROM arena_ops.approved_scopes
       WHERE starts_with(purpose,arm) AND enabled AND NOT scope_sha256=ANY(targets))<>12
     OR EXISTS (SELECT FROM arena_ops.approved_scopes
       WHERE starts_with(purpose,arm) AND enabled AND NOT scope_sha256=ANY(targets) AND NOT (purpose LIKE '%) wave 1 depth %'))
  THEN RAISE EXCEPTION 'Sales Mistral waves 2 and 3 open windows differ'; END IF;
  -- One attempt each, all finished. A cut or failed reply counts as failed. Fewer than 5 of 100 may fail.
  IF (SELECT (count(*),count(DISTINCT (batch_id,slot)),bool_and(attempt=1 AND finished_at IS NOT NULL),
              bool_and(status IN ('accepted','failed')),count(*) FILTER (WHERE status='accepted')>95)
        FROM public.collection_jobs WHERE batch_id=ANY(wave_one))
       IS DISTINCT FROM (100::bigint,100::bigint,true,true,true)
     OR EXISTS (SELECT FROM public.collection_jobs WHERE batch_id=ANY(wave_one) AND status='accepted'
                 AND (artifact_sha256 IS NULL OR public.collection_verified_generator_bill_v1(job_id) IS NULL))
     OR EXISTS (SELECT FROM public.collection_unsettled_standing_calls
                 JOIN public.collection_jobs USING(job_id) WHERE batch_id=ANY(wave_one))
  THEN RAISE EXCEPTION 'Sales Mistral waves 2 and 3 need wave 1 finished and billed'; END IF;

  UPDATE arena_ops.approved_scopes SET enabled=true WHERE scope_sha256=ANY(targets) AND NOT enabled;
  GET DIAGNOSTICS changed=ROW_COUNT;
  IF changed<>59 THEN RAISE EXCEPTION 'Sales Mistral waves 2 and 3 partial release'; END IF;
END $release$;
COMMIT;
