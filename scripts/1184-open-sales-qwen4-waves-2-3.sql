-- Poet sales-1000-qwen4-2026-12-25. Open waves 2 and 3 after wave 1.
-- 59 registered windows, 900 slots, at most $6.164665 of SN71 provider charges.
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
  arm constant text := 'Sales 1000 Qwen4 (sales-1000-qwen4-2026-12-25) wave ';
  wave_one constant text[] := ARRAY[
    'pool-554ed28390953968bd224751960b61f1149b9c6fe9ced2ea465c64d406577c0b',
    'pool-69416b6e1a9bccce7769e0447ea7f26f16b0ea678a932f2689beb933baccc5b7',
    'pool-714459b4810d9a82abce86d54fd575dc0dc0d6684ff1cac176a157bbbd6e0440',
    'pool-86ae11c5792e77cc6f71b1aa71735da2872c504cc038bdd8f8f208e64ac705a5',
    'pool-e9194b62f6642d70d71b01adc53d121d920b96c58271dd3fd0f43b3e8e97b86d'];
  targets text[]; pinned text; changed integer;
BEGIN
  PERFORM 1 FROM arena_ops.approved_scopes WHERE starts_with(purpose,arm) ORDER BY scope_sha256 FOR UPDATE;
  SELECT array_agg(scope_sha256 ORDER BY scope_sha256 COLLATE "C"),
         encode(sha256(convert_to(string_agg(scope_sha256||':'||slot_count||':'||max_spend_microusd||';',
            '' ORDER BY scope_sha256 COLLATE "C"),'UTF8')),'hex')
    INTO targets,pinned FROM arena_ops.approved_scopes
   WHERE starts_with(purpose,arm) AND NOT purpose LIKE '%) wave 1 depth %';
  IF pinned IS DISTINCT FROM 'ef0c9a82ef667e88362c874ca0972c953005d600e1e973716491285f3972cb2d'
  THEN RAISE EXCEPTION 'Sales Qwen4 waves 2 and 3 windows differ'; END IF;
  -- Rerunning after these windows open changes nothing.
  IF NOT EXISTS (SELECT FROM arena_ops.approved_scopes WHERE scope_sha256=ANY(targets) AND NOT enabled)
  THEN RETURN; END IF;
  -- Windows that must already be open, and no others.
  IF (SELECT count(*) FROM arena_ops.approved_scopes
       WHERE starts_with(purpose,arm) AND enabled AND NOT scope_sha256=ANY(targets))<>12
     OR EXISTS (SELECT FROM arena_ops.approved_scopes
       WHERE starts_with(purpose,arm) AND enabled AND NOT scope_sha256=ANY(targets) AND NOT (purpose LIKE '%) wave 1 depth %'))
  THEN RAISE EXCEPTION 'Sales Qwen4 waves 2 and 3 open windows differ'; END IF;
  -- One attempt each, all finished. A cut or failed reply counts as failed. Fewer than 5 of 100 may fail.
  -- The worker accepts a cut reply. The vault signs a transcript hash only when a reply ended normally.
  IF (SELECT (count(*),count(DISTINCT (batch_id,slot)),bool_and(attempt=1 AND finished_at IS NOT NULL),
              bool_and(status IN ('accepted','failed')),count(*) FILTER (WHERE status='accepted' AND NOT EXISTS (
                SELECT FROM public.collection_vault_dispatches d WHERE d.job_id=j.job_id
                   AND d.receipt#>>'{document,transcript_prefix_sha256}' IS NULL))>95)
        FROM public.collection_jobs j WHERE batch_id=ANY(wave_one))
       IS DISTINCT FROM (100::bigint,100::bigint,true,true,true)
     OR EXISTS (SELECT FROM public.collection_jobs WHERE batch_id=ANY(wave_one) AND status='accepted'
                 AND (artifact_sha256 IS NULL OR public.collection_verified_generator_bill_v1(job_id) IS NULL))
     OR EXISTS (SELECT FROM public.collection_unsettled_standing_calls
                 JOIN public.collection_jobs USING(job_id) WHERE batch_id=ANY(wave_one))
  THEN RAISE EXCEPTION 'Sales Qwen4 waves 2 and 3 need wave 1 finished and billed'; END IF;

  UPDATE arena_ops.approved_scopes SET enabled=true WHERE scope_sha256=ANY(targets) AND NOT enabled;
  GET DIAGNOSTICS changed=ROW_COUNT;
  IF changed<>59 THEN RAISE EXCEPTION 'Sales Qwen4 waves 2 and 3 partial release'; END IF;
END $release$;
COMMIT;
