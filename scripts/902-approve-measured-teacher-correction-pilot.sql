-- Approve one small, budget-capped pilot of student-focused collection on P9/P10.
--
-- Since Dec 8 almost all paid work has been C1 teacher base draws. Every staged
-- Inkling mistake on P9/P10 brief and review has had one correction attempt, chosen
-- by the rescue rule (least-used teacher). Measured on released, graded exports, the
-- teacher matters per task. On Inkling P9 review mistakes that Qwen 3.8 failed,
-- DeepSeek V4.1 Flash recovered 50 of 102 decisions (49%), at about 0.003 USD per
-- passing run; Qwen passes 19% of its P9 review correction runs. Flash has unrun
-- slots in the same C4 packs, but the rescue rule never selects it.
--
-- Two exact receipts, each applied once with scripts/queue_priority.py (844) as
-- first-priority draws:
-- 1. C4 (339 draws, 13.675 USD of original caps): one more teacher continuation for
--    each still-unrecovered Inkling P9/P10 brief/review mistake, using an unrun slot
--    of the teacher with the best measured recovery for that task after a failed
--    first attempt:
--      P9 review: DeepSeek V4.1 Flash, 200 of the 466 mistakes, chosen by hash;
--      P9 brief: DeepSeek V4.1 Flash, all 91;
--      P10 brief/review: DeepSeek V4 Pro (28) or Kimi K3.1 Pro (20), whichever
--      has an unrun slot (Qwen 3.8 has none in these packs).
--    No Qwen draws on P8 brief/review: 4 of its 1,006 runs there passed.
-- 2. C3 (408 draws, 6.12 USD of original caps): the unissued hosted Inkling-2-Mini
--    draws on P9 brief and review that completed verified 2-draw canaries on Dec 7
--    and were never selected (52 cases, eight draws each). Each verified failure is a
--    new Inkling mistake that the existing C4 staging can offer for correction.
--
-- The draws are original slots of registered packs with their original models,
-- routes and signed caps. Admission, pricing, keys, the epoch governor, 1.30x
-- rewards, grading, exports and payment are unchanged. Remaining C1 work keeps its
-- order behind these 747 draws. The purposes do not start with 'auto-refill', so
-- collection_auto_refill_v1 never takes them. The private receipts stay with the
-- operator.
BEGIN;
SET LOCAL search_path = pg_catalog;
SET LOCAL lock_timeout = '5s';
SET LOCAL statement_timeout = '30s';

DO $pilot_preflight$
BEGIN
  IF to_regclass('arena_ops.approved_scopes') IS NULL
     OR to_regprocedure('arena_ops.prioritize_registered_draws(text,boolean)') IS NULL THEN
    RAISE EXCEPTION 'queue priority prerequisites are missing';
  END IF;
END
$pilot_preflight$;

INSERT INTO arena_ops.approved_scopes (scope_sha256,purpose,slot_count,max_spend_microusd) VALUES
  ('31af08398db7a39c4d555ab7923ef1490a978430b38d434a8a5d452ae1c25139',
   'c4 pilot dec 9: measured-teacher correction of unrecovered Inkling P9/P10 brief/review mistakes (Flash P9, DeepSeek V4 Pro or Kimi P10)',
   339,13675000),
  ('68590606fd404f392666cff4d5d668dc9cbaf2352d091b99b0e246cffc12aff5',
   'c3 pilot dec 9: unissued hosted Inkling-2-Mini draws on P9 brief/review after verified canaries (52 cases x 8)',
   408,6120000)
ON CONFLICT (scope_sha256) DO NOTHING;

DO $pilot_check$
BEGIN
  IF (SELECT count(*) FROM arena_ops.approved_scopes
      WHERE enabled AND purpose NOT LIKE 'auto-refill%'
        AND (scope_sha256,slot_count,max_spend_microusd) IN (
          ('31af08398db7a39c4d555ab7923ef1490a978430b38d434a8a5d452ae1c25139',339,13675000::bigint),
          ('68590606fd404f392666cff4d5d668dc9cbaf2352d091b99b0e246cffc12aff5',408,6120000::bigint))) <> 2 THEN
    RAISE EXCEPTION 'pilot window approval differs';
  END IF;
END
$pilot_check$;
COMMIT;
