-- Reasoning-off C1 base auto-refill windows, Dec 14 part A: 20,796 fresh-cell
-- Nemotron P8 and Qwen3.8-27B P8 draws, 693.90 USD of original caps (subnet emissions).
--
-- 9 owner opt-in auto-refill windows: Nemotron 12,096 (P8 ordinals 3912-5423) and Qwen
-- 8,700 (P8 ordinals 3912-4999). 18,710 off and 2,086 controls.
-- Expected settled cost about 61 USD of subnet emissions.
-- Owner approval: Gavin's standing approval, typed in the SUBNET desk chat on Dec 13: approve base
-- refills up to 500 USD a day of settled subnet emissions, only teacher pairs passing 20%+.
-- This refill (part A 951 + part B 952): 40,000 draws, 1,387.84 USD of original caps in all.
-- Expected settled cost at the 24-hour settled per-draw rates from collection_jobs.price_microusd
-- at 23:13Z Dec 13 (Nemotron 0.00212, Qwen 0.00410 USD): about 123 USD of subnet emissions, against
-- 250 USD for this refill and 500 USD for Dec 14 UTC (no other Dec 14 base refill so far).
-- Teacher x family rule: only pairs whose reasoning-off grade pass rate since #1861/#1864
-- (off-lane draws, graded = accepted or code_rejected), measured at 23:13Z Dec 13, is 20% or higher:
-- Nemotron P8 45.0%, Qwen P8 62.5%, Qwen P10 43.0%, Nemotron P7 20.1% (Qwen P9 36.5% ranks last
-- and is not needed for 40,000 draws). Ranked by settled cost per grade-passing draw, cheapest first,
-- in that order. Dropped: Nemotron P9 3.5% and P10 6.8% (under 20%); no Kimi; no Flash (0 jobs on
-- its cohere/fp8 route, so no Wilson bound); no DeepSeek V4 Pro (no settled draws in 24 hours);
-- no Mistral, Inkling or anthropic.
-- Draws: fresh C1 base cells only, eight per cell (repeats 8), in packs staged with
-- `prepare-v3 C1 --recommended-caps --repeats 8 --followups` (P7 ordinals 3094-3119 from the
-- Dec 13 afternoon staging, whose Nemotron slots there were never approved; P7 3120-4159,
-- P8 3912-5423 and P10 3912-4823 staged at about 23:20Z Dec 13).
-- Only the listed teacher's slots are approved; every other slot in these packs stays unfunded.
-- The teacher's standing route; the unchanged recommended per-draw cap (Nemotron 0.025 USD,
-- Qwen 0.045 USD); c1_base_reasoning_lane true. #1864 runs them reasoning off with its
-- reasoning-on control (sha256(batch:slot) mod 10 == 0).
-- The private receipts are in the collection gateway's research-receipts directory; the
-- owner registers each with arena_ops.register_auto_refill_reserve_v1 (875).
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
  ('d0ffb84d0d0fd48b3791009c4b0d04d6d6af94e979e6e78422458698e8adf200',
   'auto-refill: C1 base Dec 14 window A, reasoning-off lane, Nemotron 1/5, 2,419 draws, fresh cells, 8 per cell (Nemotron P8, Qwen P8)',
   2419,60475000),
  ('9deeb13e098cb0d4db4fd650891a891595d7652e2375d22f635e7a58d8537885',
   'auto-refill: C1 base Dec 14 window A, reasoning-off lane, Qwen3.8-27B 1/4, 2,175 draws, fresh cells, 8 per cell (Nemotron P8, Qwen P8)',
   2175,97875000),
  ('4dace6a8c0f5f2776e8d2078d95720028192ac9b750524c70fb3ed2630c26cda',
   'auto-refill: C1 base Dec 14 window A, reasoning-off lane, Nemotron 2/5, 2,419 draws, fresh cells, 8 per cell (Nemotron P8, Qwen P8)',
   2419,60475000),
  ('d3bae33ed3084ee28febfcc499c27f12c9e976dbf1699678bdab941c843dd685',
   'auto-refill: C1 base Dec 14 window A, reasoning-off lane, Qwen3.8-27B 2/4, 2,175 draws, fresh cells, 8 per cell (Nemotron P8, Qwen P8)',
   2175,97875000),
  ('18b5c42742d022adcc46301a65163f75c4f18f5eefbc6b54697c1579334ebedc',
   'auto-refill: C1 base Dec 14 window A, reasoning-off lane, Nemotron 3/5, 2,419 draws, fresh cells, 8 per cell (Nemotron P8, Qwen P8)',
   2419,60475000),
  ('1c3481b2728583f64e2aa30f1d2b05088af1464e1ab2acc1cd80fdec04cbeea7',
   'auto-refill: C1 base Dec 14 window A, reasoning-off lane, Qwen3.8-27B 3/4, 2,175 draws, fresh cells, 8 per cell (Nemotron P8, Qwen P8)',
   2175,97875000),
  ('37667d09b41eefbce5c86b7fee6b79e28f0fed2c10ce378aed9e2029d7d9c9f0',
   'auto-refill: C1 base Dec 14 window A, reasoning-off lane, Nemotron 4/5, 2,419 draws, fresh cells, 8 per cell (Nemotron P8, Qwen P8)',
   2419,60475000),
  ('a37d3b95c2faa74ff0ff4bafecbc844af50a719f7965e2f8313f492e2cad51c5',
   'auto-refill: C1 base Dec 14 window A, reasoning-off lane, Qwen3.8-27B 4/4, 2,175 draws, fresh cells, 8 per cell (Nemotron P8, Qwen P8)',
   2175,97875000),
  ('aad58610f1fed5398481de3113169882ea4a12bcf0e61a768d086a50c04e3c8f',
   'auto-refill: C1 base Dec 14 window A, reasoning-off lane, Nemotron 5/5, 2,420 draws, fresh cells, 8 per cell (Nemotron P8, Qwen P8)',
   2420,60500000)
ON CONFLICT (scope_sha256) DO NOTHING;

DO $reserve_check$
BEGIN
  IF (SELECT count(*) FROM arena_ops.approved_scopes s
       WHERE s.enabled AND s.purpose LIKE 'auto-refill: C1 base Dec 14 window A, reasoning-off lane, %'
         AND (s.scope_sha256,s.slot_count,s.max_spend_microusd) IN (VALUES
         ('d0ffb84d0d0fd48b3791009c4b0d04d6d6af94e979e6e78422458698e8adf200',2419,60475000::bigint),
         ('9deeb13e098cb0d4db4fd650891a891595d7652e2375d22f635e7a58d8537885',2175,97875000::bigint),
         ('4dace6a8c0f5f2776e8d2078d95720028192ac9b750524c70fb3ed2630c26cda',2419,60475000::bigint),
         ('d3bae33ed3084ee28febfcc499c27f12c9e976dbf1699678bdab941c843dd685',2175,97875000::bigint),
         ('18b5c42742d022adcc46301a65163f75c4f18f5eefbc6b54697c1579334ebedc',2419,60475000::bigint),
         ('1c3481b2728583f64e2aa30f1d2b05088af1464e1ab2acc1cd80fdec04cbeea7',2175,97875000::bigint),
         ('37667d09b41eefbce5c86b7fee6b79e28f0fed2c10ce378aed9e2029d7d9c9f0',2419,60475000::bigint),
         ('a37d3b95c2faa74ff0ff4bafecbc844af50a719f7965e2f8313f492e2cad51c5',2175,97875000::bigint),
         ('aad58610f1fed5398481de3113169882ea4a12bcf0e61a768d086a50c04e3c8f',2420,60500000::bigint)))
     <> 9 THEN
    RAISE EXCEPTION 'approved 951 windows differ';
  END IF;
END
$reserve_check$;
COMMIT;
