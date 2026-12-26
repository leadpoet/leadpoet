-- Poet sales-fresh-2026-12-25. Open wave 2 after wave 1 is finished and billed with at most 2 of 200 workflows lost or cut.
-- templates 9e322ba8b89937e91b113e95298f2de0ef8ebf7de44e0e2a6afeb50ee1596a46
-- design    6d7372283f096910939ece870810474ea6acd52c8d9db4f0ea781c09d3d1a93f
-- Opens 88 windows, 1720 slots, at most $12.962780 of SN71 provider charges.
-- Written by scripts/prepare_sales_study.py from 1182 to 1184. It selects, claims and dispatches nothing.
BEGIN;
SET LOCAL search_path=pg_catalog;
SET LOCAL lock_timeout='5s';
SET LOCAL statement_timeout='60s';
SELECT pg_advisory_xact_lock(hashtextextended('lab-arena-claim-control',0));
SELECT pg_advisory_xact_lock(hashtextextended('collection_claim:finney:71',0));

DO $release$
DECLARE
  arm constant text := 'Fresh writing 832 (sales-fresh-2026-12-25) wave ';
  wave_one constant text[] := ARRAY[
    'pool-42b30e5c27a51d556c0baf4f9054c3b3882f76ee2a1a78e28aecfcc01d9aff5a',
    'pool-75197f05d0aca2323758512c20417e7e59b647d53222880eb44870aa93a549e3'];
  targets text[]; pinned text; changed integer;
BEGIN
  PERFORM 1 FROM arena_ops.approved_scopes WHERE starts_with(purpose,arm) ORDER BY scope_sha256 FOR UPDATE;
  SELECT array_agg(scope_sha256 ORDER BY scope_sha256 COLLATE "C"),
         encode(sha256(convert_to(string_agg(scope_sha256||':'||slot_count||':'||max_spend_microusd||';',
            '' ORDER BY scope_sha256 COLLATE "C"),'UTF8')),'hex')
    INTO targets,pinned FROM arena_ops.approved_scopes
   WHERE starts_with(purpose,arm) AND NOT purpose LIKE '%) wave 1 depth %';
  IF pinned IS DISTINCT FROM '7c245ef4088f9312318e17ab48260a22c9e1580ab0c0ff7175c0b3f36c475fe9'
  THEN RAISE EXCEPTION 'Fresh writing 832 wave 2 windows differ'; END IF;
  -- Rerunning after these windows open changes nothing.
  IF NOT EXISTS (SELECT FROM arena_ops.approved_scopes WHERE scope_sha256=ANY(targets) AND NOT enabled)
  THEN RETURN; END IF;
  -- Windows that must already be open, and no others.
  IF (SELECT count(*) FROM arena_ops.approved_scopes
       WHERE starts_with(purpose,arm) AND enabled AND NOT scope_sha256=ANY(targets))<>12
     OR EXISTS (SELECT FROM arena_ops.approved_scopes
       WHERE starts_with(purpose,arm) AND enabled AND NOT scope_sha256=ANY(targets) AND NOT (purpose LIKE '%) wave 1 depth %'))
  THEN RAISE EXCEPTION 'Fresh writing 832 wave 2 open windows differ'; END IF;
  -- One attempt each, all finished. A cut or failed reply counts as failed. At most 2 of 200 may fail.
  -- The worker accepts a cut reply. The vault signs a transcript hash only when a reply ended normally.
  IF (SELECT (count(*),count(DISTINCT (batch_id,slot)),bool_and(attempt=1 AND finished_at IS NOT NULL),
              bool_and(status IN ('accepted','failed')),count(*) FILTER (WHERE status='accepted' AND NOT EXISTS (
                SELECT FROM public.collection_vault_dispatches d WHERE d.job_id=j.job_id
                   AND d.receipt#>>'{document,transcript_prefix_sha256}' IS NULL))>=198)
        FROM public.collection_jobs j WHERE batch_id=ANY(wave_one))
       IS DISTINCT FROM (200::bigint,200::bigint,true,true,true)
     OR EXISTS (SELECT FROM public.collection_jobs WHERE batch_id=ANY(wave_one) AND status='accepted'
                 AND (artifact_sha256 IS NULL OR public.collection_verified_generator_bill_v1(job_id) IS NULL))
     OR EXISTS (SELECT FROM public.collection_unsettled_standing_calls
                 JOIN public.collection_jobs USING(job_id) WHERE batch_id=ANY(wave_one))
  THEN RAISE EXCEPTION 'Fresh writing 832 wave 2 need wave 1 finished and billed'; END IF;

  UPDATE arena_ops.approved_scopes SET enabled=true WHERE scope_sha256=ANY(targets) AND NOT enabled;
  GET DIAGNOSTICS changed=ROW_COUNT;
  IF changed<>88 THEN RAISE EXCEPTION 'Fresh writing 832 wave 2 partial release'; END IF;
END $release$;
COMMIT;
