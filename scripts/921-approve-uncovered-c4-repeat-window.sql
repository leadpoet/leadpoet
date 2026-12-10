-- One more correction window: the remaining eligible draws for unrecovered C4 decisions.
--
-- After 915 (first draws) and 919 (second draws of failed arms), 720 C4 decisions on
-- current-revision P7-P10 cases still have no recovered correction and no draw queued or
-- approved. Approve one owner opt-in auto-refill correction window with their 857
-- remaining non-Flash teacher draws (55.98 USD of original caps). Each draw is a
-- model's second draw on the decision, a frozen teacher not yet tried on it, or a retry
-- after infrastructure failures only; no model gets a third graded try. 587 of the
-- decisions are Inkling Mini student mistakes. DeepSeek Flash draws stay out while its
-- route is on provider hold, and Kimi is included because only 38 draws remain.
-- A read-only arena_ops.classify_registered_draws dry run at about 20:20Z classified every
-- draw 'add'. The private receipt stays in the collection gateway's research-receipts
-- directory; the owner registers it with arena_ops.register_auto_refill_reserve_v1 (875).
-- Signed caps, the epoch governor, 1.30x rewards, grading and payment are unchanged.
BEGIN;
SET LOCAL search_path = pg_catalog;
SET LOCAL lock_timeout = '5s';
SET LOCAL statement_timeout = '30s';

DO $preflight$
BEGIN
  IF to_regclass('arena_ops.approved_scopes') IS NULL
     OR to_regprocedure('public.collection_auto_refill_v1()') IS NULL
     OR to_regprocedure('arena_ops.register_auto_refill_reserve_v1(text)') IS NULL THEN
    RAISE EXCEPTION 'auto-refill prerequisites are missing';
  END IF;
END
$preflight$;

INSERT INTO arena_ops.approved_scopes
  (scope_sha256,purpose,slot_count,max_spend_microusd)
VALUES
  ('1c1758252e8978246a21d0facd8804a3fd7e1aefa56bf9e7a27cca15b51b03e2',
   'auto-refill: correction window, 857 remaining non-Flash teacher draws for 720 unrecovered C4 decisions not covered by 915 or 919, never a third try by one model (P7-P10)',
   857,55985000)
ON CONFLICT (scope_sha256) DO NOTHING;

DO $reserve_check$
BEGIN
  IF NOT EXISTS (SELECT FROM arena_ops.approved_scopes s
                  WHERE s.enabled AND s.purpose LIKE 'auto-refill: correction%'
                    AND s.scope_sha256='1c1758252e8978246a21d0facd8804a3fd7e1aefa56bf9e7a27cca15b51b03e2'
                    AND s.slot_count=857 AND s.max_spend_microusd=55985000) THEN
    RAISE EXCEPTION 'approved correction window differs';
  END IF;
END
$reserve_check$;
COMMIT;
