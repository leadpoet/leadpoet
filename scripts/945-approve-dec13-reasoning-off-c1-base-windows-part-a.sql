-- Reasoning-off C1 base auto-refill windows, Dec 13 part A: 6,910 untouched registered
-- DeepSeek V4.1 Flash and Nemotron draws in existing P7-P10 cells, current revisions.
--
-- Owner approval: Gavin, for the SN71 Dec 13 C1 base refill of at most 800 USD of subnet
-- emissions (worst-case original caps) across part A (945) and part B (946).
-- 3 owner opt-in auto-refill windows, 172.75 USD of original caps (subnet emissions):
-- DeepSeek V4.1 Flash 4,966 and Nemotron 1,944 at the unchanged 0.025 USD per-draw cap.
-- #1864 runs them reasoning off with its reasoning-on control (sha256(batch:slot) mod 10
-- == 0): 6,202 off and 708 controls.
-- Draws: current-revision C1 base packs registered in production; no job, selected slot,
-- route transfer or pending registered window touches a draw; the teacher's standing
-- route; the original cap within the recommended cap; c1_base_reasoning_lane true.
-- Cells: at most eight draws per cell counting the 936, 942 and 943 windows (943 as
-- trimmed by 944). Each cell's off-mode pass rate since #1864 is estimated with two
-- pseudo-draws at its family and model rate. Cells with two or more graded off-mode draws
-- and no pass are left out (the 944 rule), and so are cells estimated below 20%, where the
-- cap per accepted draw exceeds Qwen's on fresh ordinals. Best-estimated cells first; two
-- draws per cell first, then up to four and eight. No Kimi, Mistral, Inkling or anthropic.
-- A read-only arena_ops.classify_registered_draws check at about 01:15Z Dec 13 classified
-- every draw 'add'. The private receipts are in the collection gateway's research-receipts
-- directory; the owner registers each with arena_ops.register_auto_refill_reserve_v1 (875).
-- Signed caps, prices, the epoch governor, 1.30x rewards, grading and payment are unchanged.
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

-- Rows are listed in run order; created_at follows it.
INSERT INTO arena_ops.approved_scopes
  (scope_sha256,purpose,slot_count,max_spend_microusd)
VALUES
  ('8a2cff9434b5e452c6e95595ad464eaa590653d4ba6f302117cee380ca8bea94',
   'auto-refill: C1 base Dec 13 window A, reasoning-off lane, DeepSeek Flash 1/2, 2,483 draws, existing cells, at most 8 per cell with 936, 942 and 943 (P7-P10, current revisions)',
   2483,62075000),
  ('c93b3f02dea9aacb2182d8c091e64c82b6c9eaaf3415cad0cc8d560e43e20fe4',
   'auto-refill: C1 base Dec 13 window A, reasoning-off lane, Nemotron 1/1, 1,944 draws, existing cells, at most 8 per cell with 936, 942 and 943 (P7-P10, current revisions)',
   1944,48600000),
  ('7a5dff18abd49b9cc88ecdd1082d6cf2f01735958c159e860f3e5de3f0a10ba5',
   'auto-refill: C1 base Dec 13 window A, reasoning-off lane, DeepSeek Flash 2/2, 2,483 draws, existing cells, at most 8 per cell with 936, 942 and 943 (P7-P10, current revisions)',
   2483,62075000)
ON CONFLICT (scope_sha256) DO NOTHING;

DO $reserve_check$
BEGIN
  IF (SELECT count(*) FROM arena_ops.approved_scopes s
       WHERE s.enabled AND s.purpose LIKE 'auto-refill: C1 base Dec 13 window A, reasoning-off lane, %'
         AND (s.scope_sha256,s.slot_count,s.max_spend_microusd) IN (VALUES
         ('8a2cff9434b5e452c6e95595ad464eaa590653d4ba6f302117cee380ca8bea94',2483,62075000::bigint),
         ('c93b3f02dea9aacb2182d8c091e64c82b6c9eaaf3415cad0cc8d560e43e20fe4',1944,48600000::bigint),
         ('7a5dff18abd49b9cc88ecdd1082d6cf2f01735958c159e860f3e5de3f0a10ba5',2483,62075000::bigint)))
     <> 3 THEN
    RAISE EXCEPTION 'approved 945 windows differ';
  END IF;
END
$reserve_check$;
COMMIT;
