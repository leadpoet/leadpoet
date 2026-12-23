-- Reasoning-off C1 base auto-refill windows, Dec 20 part A: 40,000 fresh-cell
-- Qwen3.8-27B P9 draws, 1,800.00 USD of original caps (subnet emissions).
--
-- 16 owner opt-in auto-refill windows of 2,500 Qwen draws (P9 ordinals 53912-58911).
-- 35,995 off and 4,005 controls. Expected settled cost about 177 USD of subnet emissions.
-- Owner approval: Gavin approved on Dec 20, in the SUBNET desk chat, base refills up to 87% of live
-- epoch room and at most 650 USD a UTC day of SN71 emissions, only teacher pairs passing 20%+.
-- Migration 1035 enforces both limits when a job is claimed (collection_base_spend_v1).
-- This refill (part A 1037 + part B 1038): 80,000 draws, 3,600.00 USD of original caps in all.
-- Expected settled cost: about 353 USD of subnet emissions (about 177 per part), at the last six
-- hours' Qwen P9 rate from collection_jobs.price_microusd (0.004417 USD over 19,001 finished draws
-- to 05:51Z Dec 20). The 24-hour rate is 0.004193 USD (78,798 draws), about 335 USD; the rate
-- rose about 11% at 19:00Z Dec 19, so the higher one is budgeted.
-- Teacher x family rule: only pairs whose reasoning-off grade pass rate since #1861/#1864
-- (off-lane draws, graded = accepted or code_rejected), measured at 05:51Z Dec 20, is 20% or higher,
-- P9 and P10 only (no new P8 cells): Qwen P9 50.9% (51.5% in the last 24 hours), Qwen P10 41.6%.
-- Ranked by settled cost per grade-passing draw (Qwen P9 0.0087, Qwen P10 0.0107 USD, the latter
-- last measured Dec 12-15); Qwen P9 alone fills 80,000 draws.
-- Dropped: Nemotron P9 3.5% and P10 6.8% (under 20%); no Kimi; no Flash (no Flash base draw has
-- run since 15:11Z Dec 13, so no Wilson bound on its current route); no DeepSeek V4 Pro, Mistral,
-- Inkling or anthropic.
-- Draws: fresh C1 base cells only, eight per cell (repeats 8), in packs staged at 05:47Z
-- Dec 20 with `prepare-v3 C1 --recommended-caps --repeats 8 --followups` (P9 ordinals 53912-63911).
-- Only the Qwen slots are approved; every other slot in these packs stays unfunded.
-- The teacher's standing route; the unchanged recommended per-draw cap (Qwen 0.045 USD);
-- c1_base_reasoning_lane true. #1864 runs them reasoning off with its reasoning-on control
-- (sha256(batch:slot) mod 10 == 0).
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
  ('8848f09858a3a87fe1212bb85a4b7b83bf2f5e04af7aede9491d68225f569e06',
   'auto-refill: C1 base Dec 20 window A, reasoning-off lane, Qwen3.8-27B 1/16, 2,500 draws, fresh cells, 8 per cell (Qwen P9)',
   2500,112500000),
  ('d2d230f0bced058364270b502c28939d27980cbaa94bd64d61efc5e05b3a6a01',
   'auto-refill: C1 base Dec 20 window A, reasoning-off lane, Qwen3.8-27B 2/16, 2,500 draws, fresh cells, 8 per cell (Qwen P9)',
   2500,112500000),
  ('1bc594e3dc310136f110ebfb3a762ade2b2d126dc58a6c71f1fd272377dd1324',
   'auto-refill: C1 base Dec 20 window A, reasoning-off lane, Qwen3.8-27B 3/16, 2,500 draws, fresh cells, 8 per cell (Qwen P9)',
   2500,112500000),
  ('7159af3dcbdcd0a70e45f9cd6835c8d5cd89fd70349a8a721c299d1a8ea8c6fa',
   'auto-refill: C1 base Dec 20 window A, reasoning-off lane, Qwen3.8-27B 4/16, 2,500 draws, fresh cells, 8 per cell (Qwen P9)',
   2500,112500000),
  ('bbfe3ba7d3d8e2835057c75e397fcde826588ff363b8c9c42f19eb457dd622b0',
   'auto-refill: C1 base Dec 20 window A, reasoning-off lane, Qwen3.8-27B 5/16, 2,500 draws, fresh cells, 8 per cell (Qwen P9)',
   2500,112500000),
  ('310b153afbcc469cddfbd2a1e5111696f5acb6824e24e23df439f8a788bb9697',
   'auto-refill: C1 base Dec 20 window A, reasoning-off lane, Qwen3.8-27B 6/16, 2,500 draws, fresh cells, 8 per cell (Qwen P9)',
   2500,112500000),
  ('b939b5bec6bd5975218a237c3940cd0d68341d1f2ec7f42e365e007b8d8b0b30',
   'auto-refill: C1 base Dec 20 window A, reasoning-off lane, Qwen3.8-27B 7/16, 2,500 draws, fresh cells, 8 per cell (Qwen P9)',
   2500,112500000),
  ('df9fd71c5781ac044506cd4f0f41d34ed4beb07c0976e381904f28defe9fccc5',
   'auto-refill: C1 base Dec 20 window A, reasoning-off lane, Qwen3.8-27B 8/16, 2,500 draws, fresh cells, 8 per cell (Qwen P9)',
   2500,112500000),
  ('2468b7eb239799154f1115f57d3a41d4e8089708caea282ed878b0439bffb32b',
   'auto-refill: C1 base Dec 20 window A, reasoning-off lane, Qwen3.8-27B 9/16, 2,500 draws, fresh cells, 8 per cell (Qwen P9)',
   2500,112500000),
  ('60f327438ee49e595d7491597909db4abd5cc1f420bacf0ab84c58071cbdc133',
   'auto-refill: C1 base Dec 20 window A, reasoning-off lane, Qwen3.8-27B 10/16, 2,500 draws, fresh cells, 8 per cell (Qwen P9)',
   2500,112500000),
  ('75555450a53045c5c52400bcab25c78d5cc0de43036a8d336b07357ac5dede5a',
   'auto-refill: C1 base Dec 20 window A, reasoning-off lane, Qwen3.8-27B 11/16, 2,500 draws, fresh cells, 8 per cell (Qwen P9)',
   2500,112500000),
  ('d6976214adb41547fb8d58643db00989bcfd72e1f2595d8c4908d1cdade5cea5',
   'auto-refill: C1 base Dec 20 window A, reasoning-off lane, Qwen3.8-27B 12/16, 2,500 draws, fresh cells, 8 per cell (Qwen P9)',
   2500,112500000),
  ('dffcdecb1016430d6f5719619b30e65f39dcb221091a426af7f9171b5e095a08',
   'auto-refill: C1 base Dec 20 window A, reasoning-off lane, Qwen3.8-27B 13/16, 2,500 draws, fresh cells, 8 per cell (Qwen P9)',
   2500,112500000),
  ('01b726c0921b7ba58d05176ac47d340e47612ce5ee41af1b8e9ffa6a59236193',
   'auto-refill: C1 base Dec 20 window A, reasoning-off lane, Qwen3.8-27B 14/16, 2,500 draws, fresh cells, 8 per cell (Qwen P9)',
   2500,112500000),
  ('4284b4378857050191eca0c2979c38e3ac67c12fd3c1b56a918f022e62cc9f15',
   'auto-refill: C1 base Dec 20 window A, reasoning-off lane, Qwen3.8-27B 15/16, 2,500 draws, fresh cells, 8 per cell (Qwen P9)',
   2500,112500000),
  ('d331f0365aa863c1ce9a3173ce136b589e52469c29e5e3f7711733442002ae33',
   'auto-refill: C1 base Dec 20 window A, reasoning-off lane, Qwen3.8-27B 16/16, 2,500 draws, fresh cells, 8 per cell (Qwen P9)',
   2500,112500000)
ON CONFLICT (scope_sha256) DO NOTHING;

DO $reserve_check$
BEGIN
  IF (SELECT count(*) FROM arena_ops.approved_scopes s
       WHERE s.enabled AND s.purpose LIKE 'auto-refill: C1 base Dec 20 window A, reasoning-off lane, %'
         AND (s.scope_sha256,s.slot_count,s.max_spend_microusd) IN (VALUES
         ('8848f09858a3a87fe1212bb85a4b7b83bf2f5e04af7aede9491d68225f569e06',2500,112500000::bigint),
         ('d2d230f0bced058364270b502c28939d27980cbaa94bd64d61efc5e05b3a6a01',2500,112500000::bigint),
         ('1bc594e3dc310136f110ebfb3a762ade2b2d126dc58a6c71f1fd272377dd1324',2500,112500000::bigint),
         ('7159af3dcbdcd0a70e45f9cd6835c8d5cd89fd70349a8a721c299d1a8ea8c6fa',2500,112500000::bigint),
         ('bbfe3ba7d3d8e2835057c75e397fcde826588ff363b8c9c42f19eb457dd622b0',2500,112500000::bigint),
         ('310b153afbcc469cddfbd2a1e5111696f5acb6824e24e23df439f8a788bb9697',2500,112500000::bigint),
         ('b939b5bec6bd5975218a237c3940cd0d68341d1f2ec7f42e365e007b8d8b0b30',2500,112500000::bigint),
         ('df9fd71c5781ac044506cd4f0f41d34ed4beb07c0976e381904f28defe9fccc5',2500,112500000::bigint),
         ('2468b7eb239799154f1115f57d3a41d4e8089708caea282ed878b0439bffb32b',2500,112500000::bigint),
         ('60f327438ee49e595d7491597909db4abd5cc1f420bacf0ab84c58071cbdc133',2500,112500000::bigint),
         ('75555450a53045c5c52400bcab25c78d5cc0de43036a8d336b07357ac5dede5a',2500,112500000::bigint),
         ('d6976214adb41547fb8d58643db00989bcfd72e1f2595d8c4908d1cdade5cea5',2500,112500000::bigint),
         ('dffcdecb1016430d6f5719619b30e65f39dcb221091a426af7f9171b5e095a08',2500,112500000::bigint),
         ('01b726c0921b7ba58d05176ac47d340e47612ce5ee41af1b8e9ffa6a59236193',2500,112500000::bigint),
         ('4284b4378857050191eca0c2979c38e3ac67c12fd3c1b56a918f022e62cc9f15',2500,112500000::bigint),
         ('d331f0365aa863c1ce9a3173ce136b589e52469c29e5e3f7711733442002ae33',2500,112500000::bigint)))
     <> 16 THEN
    RAISE EXCEPTION 'approved 1037 windows differ';
  END IF;
END
$reserve_check$;
COMMIT;
