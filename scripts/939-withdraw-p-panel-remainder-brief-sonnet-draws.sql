-- Withdraw the unissued Claude Sonnet 5.5 draws of V3-BRIEF-REVIEW-DEV from the P-panel component
-- gap read remainder (migration 922), so that panel's Sonnet arm runs again only under action
-- protocol v2 (migration 940). Under v1 a call reached the provider as {"arguments", "name"} with
-- the arguments first, and Sonnet on google-vertex, decoding that strict schema in order, chose the
-- tool by its first argument key. A rerun job of these units would repeat the defect.
--
-- In the remainder batch the 190 V3-BRIEF-REVIEW-DEV units hold slots 380 to 759: Sonnet on the
-- even slots, untuned Inkling-2-Mini on the odd ones. This deletes the selected draws of the even
-- slots 380 to 758 that have no job yet (about 154 on 2026-12-12), at any work rank. The batch is
-- frozen while an unpriced charge holds its release, so these draws read as held evaluation draws;
-- they are withdrawn all the same, which is the point. Issued, running and settled jobs, every Mini
-- slot, every heldout-P8, contact-P9 and contact-P10 slot, the roster, the batch and its approved
-- receipts are unchanged. Apply this before migration 938 releases the batch.
--
-- Do not apply the 922 remainder receipt (ffd5386d...) again afterwards: the queue operator would
-- select these draws again. The rerun's own receipts come from migration 940.
-- No money moves: a withdrawn draw never opened a job, so it holds no reservation.
BEGIN;
SET LOCAL search_path=pg_catalog;
SET LOCAL lock_timeout='5s';
SET LOCAL statement_timeout='60s';

DO $preflight$
BEGIN
  IF to_regclass('public.collection_selected_slots') IS NULL
     OR to_regclass('public.collection_jobs') IS NULL
     OR to_regclass('public.collection_batches') IS NULL THEN
    RAISE EXCEPTION 'collection queue tables are missing';
  END IF;
END
$preflight$;

-- The claim control and the queue operator's apply lock: no claim opens a job while this runs.
SELECT pg_advisory_xact_lock(hashtextextended('lab-arena-claim-control',0));
SELECT pg_advisory_xact_lock(hashtextextended('collection_claim:finney:71',0));

DO $withdraw_brief_sonnet$
DECLARE
  p_panel_remainder constant text:='pool-04db66531b1318264cea04c6e40f14500b43436efb488b12d224803a1511397b';
  sonnet constant text:='anthropic/claude-sonnet-5.5';
  removed integer;
  left_ready integer;
BEGIN
  -- The batch is the 922 remainder and its V3-BRIEF-REVIEW-DEV units hold exactly slots 380 to 759,
  -- Sonnet on the even ones.
  IF NOT EXISTS (
       SELECT FROM public.collection_batches b
        WHERE b.batch_id=p_panel_remainder AND b.mode='live' AND jsonb_array_length(b.models)=1520
          AND jsonb_array_length(b.scenario_ids)=1520
          AND NOT EXISTS (
            SELECT FROM jsonb_array_elements_text(b.scenario_ids) WITH ORDINALITY x(scenario,n)
             WHERE (x.scenario LIKE 'PBR-s%') <> (x.n-1 BETWEEN 380 AND 759)
                OR ((x.n-1)%2=0 AND b.models->>(x.n::integer-1) IS DISTINCT FROM sonnet)
                OR ((x.n-1)%2=1 AND b.models->>(x.n::integer-1) = sonnet)))
  THEN
    RAISE EXCEPTION 'p-panel remainder batch differs';
  END IF;

  WITH gone AS (
    DELETE FROM public.collection_selected_slots t
     WHERE t.batch_id=p_panel_remainder AND t.slot BETWEEN 380 AND 758 AND t.slot%2=0
       AND NOT EXISTS (SELECT FROM public.collection_jobs j
                        WHERE j.batch_id=t.batch_id AND j.slot=t.slot)
    RETURNING 1)
  SELECT count(*) INTO removed FROM gone;

  SELECT count(*) INTO left_ready
    FROM public.collection_selected_slots t
   WHERE t.batch_id=p_panel_remainder AND t.slot BETWEEN 380 AND 758 AND t.slot%2=0
     AND NOT EXISTS (SELECT FROM public.collection_jobs j
                      WHERE j.batch_id=t.batch_id AND j.slot=t.slot);
  -- 190 Sonnet slots in all; a second apply removes nothing and still finds none left.
  IF left_ready<>0 OR removed>190 THEN
    RAISE EXCEPTION 'p-panel remainder brief withdrawal differs: removed %, left %',removed,left_ready;
  END IF;
  RAISE NOTICE 'withdrew % unissued Sonnet V3-BRIEF-REVIEW-DEV draws from the p-panel remainder',removed;
END
$withdraw_brief_sonnet$;

COMMIT;
