-- Reasoning-off C1 base auto-refill windows, Dec 20 part B: 40,000 fresh-cell
-- Qwen3.8-27B P9 draws, 1,800.00 USD of original caps (subnet emissions).
--
-- 16 owner opt-in auto-refill windows of 2,500 Qwen draws (P9 ordinals 58912-63911).
-- 35,971 off and 4,029 controls. Expected settled cost about 177 USD of subnet emissions.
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
  ('d16aaf13bbeff837875fda4a63421ace658a043843c6efc1f81cb0eed3a44cd0',
   'auto-refill: C1 base Dec 20 window B, reasoning-off lane, Qwen3.8-27B 1/16, 2,500 draws, fresh cells, 8 per cell (Qwen P9)',
   2500,112500000),
  ('01db70431bcd7519386f25d37bc165850e912bd1fb5743d4027e37d038926124',
   'auto-refill: C1 base Dec 20 window B, reasoning-off lane, Qwen3.8-27B 2/16, 2,500 draws, fresh cells, 8 per cell (Qwen P9)',
   2500,112500000),
  ('ec0b313dd4e24299e1fd5e423368181826f7de15b654af637496ee33bb644009',
   'auto-refill: C1 base Dec 20 window B, reasoning-off lane, Qwen3.8-27B 3/16, 2,500 draws, fresh cells, 8 per cell (Qwen P9)',
   2500,112500000),
  ('f23250873703d4705e01473a4e71ca821976bdebe7fa48a788515821fb49d3e8',
   'auto-refill: C1 base Dec 20 window B, reasoning-off lane, Qwen3.8-27B 4/16, 2,500 draws, fresh cells, 8 per cell (Qwen P9)',
   2500,112500000),
  ('5802a6a320c5bdf7fd0d408ddc155222a2440cc0847a9cc802b89bb6d73448ad',
   'auto-refill: C1 base Dec 20 window B, reasoning-off lane, Qwen3.8-27B 5/16, 2,500 draws, fresh cells, 8 per cell (Qwen P9)',
   2500,112500000),
  ('3ab3a6373ddb2bbefcdf28e3b3a9caa1d7d6918714c6419f876ecffc3c684bb2',
   'auto-refill: C1 base Dec 20 window B, reasoning-off lane, Qwen3.8-27B 6/16, 2,500 draws, fresh cells, 8 per cell (Qwen P9)',
   2500,112500000),
  ('7a9ddaa50b63346129a8bb29572f5116721fce1c0cb40afbea6c1bced37591f4',
   'auto-refill: C1 base Dec 20 window B, reasoning-off lane, Qwen3.8-27B 7/16, 2,500 draws, fresh cells, 8 per cell (Qwen P9)',
   2500,112500000),
  ('b14fe99e6fd21a902716e9e6ca5269910b2df0a2b81ae0c20f38fee4d0975aa3',
   'auto-refill: C1 base Dec 20 window B, reasoning-off lane, Qwen3.8-27B 8/16, 2,500 draws, fresh cells, 8 per cell (Qwen P9)',
   2500,112500000),
  ('6f8e07f3f9cfec2fb6575546b6cc969ad0f7965d996eb42b08946d219c069a02',
   'auto-refill: C1 base Dec 20 window B, reasoning-off lane, Qwen3.8-27B 9/16, 2,500 draws, fresh cells, 8 per cell (Qwen P9)',
   2500,112500000),
  ('d9dae1527c521c0d5a49a50865fd566f2f1af7954d855e2453b7184b0dad2a9e',
   'auto-refill: C1 base Dec 20 window B, reasoning-off lane, Qwen3.8-27B 10/16, 2,500 draws, fresh cells, 8 per cell (Qwen P9)',
   2500,112500000),
  ('04d4330b7c1699d1a67df3ac777edc570ea58b986eb4114d2ba26c9dcc70e62e',
   'auto-refill: C1 base Dec 20 window B, reasoning-off lane, Qwen3.8-27B 11/16, 2,500 draws, fresh cells, 8 per cell (Qwen P9)',
   2500,112500000),
  ('e9caa28b094801aad0f3c342af7516cc36790af9288e46ce4f6b3adff2c72af4',
   'auto-refill: C1 base Dec 20 window B, reasoning-off lane, Qwen3.8-27B 12/16, 2,500 draws, fresh cells, 8 per cell (Qwen P9)',
   2500,112500000),
  ('8bd8e6ad20d5c7742a77ad231707649c058d0f834ee27950c8aad18afcd09c6c',
   'auto-refill: C1 base Dec 20 window B, reasoning-off lane, Qwen3.8-27B 13/16, 2,500 draws, fresh cells, 8 per cell (Qwen P9)',
   2500,112500000),
  ('c1f6c72d8b9618f326a521768182c6d3f45f8c1c47c9074a756989a634581518',
   'auto-refill: C1 base Dec 20 window B, reasoning-off lane, Qwen3.8-27B 14/16, 2,500 draws, fresh cells, 8 per cell (Qwen P9)',
   2500,112500000),
  ('3f1e5a6e6c9ba6e22944a6ba3eaf4bf61491c0a1d770151df2d70a670a98da3c',
   'auto-refill: C1 base Dec 20 window B, reasoning-off lane, Qwen3.8-27B 15/16, 2,500 draws, fresh cells, 8 per cell (Qwen P9)',
   2500,112500000),
  ('fbf2d17ae99527519312c06b00784e85a5f1d5d372993a80b3be6011aed1c21a',
   'auto-refill: C1 base Dec 20 window B, reasoning-off lane, Qwen3.8-27B 16/16, 2,500 draws, fresh cells, 8 per cell (Qwen P9)',
   2500,112500000)
ON CONFLICT (scope_sha256) DO NOTHING;

DO $reserve_check$
BEGIN
  IF (SELECT count(*) FROM arena_ops.approved_scopes s
       WHERE s.enabled AND s.purpose LIKE 'auto-refill: C1 base Dec 20 window B, reasoning-off lane, %'
         AND (s.scope_sha256,s.slot_count,s.max_spend_microusd) IN (VALUES
         ('d16aaf13bbeff837875fda4a63421ace658a043843c6efc1f81cb0eed3a44cd0',2500,112500000::bigint),
         ('01db70431bcd7519386f25d37bc165850e912bd1fb5743d4027e37d038926124',2500,112500000::bigint),
         ('ec0b313dd4e24299e1fd5e423368181826f7de15b654af637496ee33bb644009',2500,112500000::bigint),
         ('f23250873703d4705e01473a4e71ca821976bdebe7fa48a788515821fb49d3e8',2500,112500000::bigint),
         ('5802a6a320c5bdf7fd0d408ddc155222a2440cc0847a9cc802b89bb6d73448ad',2500,112500000::bigint),
         ('3ab3a6373ddb2bbefcdf28e3b3a9caa1d7d6918714c6419f876ecffc3c684bb2',2500,112500000::bigint),
         ('7a9ddaa50b63346129a8bb29572f5116721fce1c0cb40afbea6c1bced37591f4',2500,112500000::bigint),
         ('b14fe99e6fd21a902716e9e6ca5269910b2df0a2b81ae0c20f38fee4d0975aa3',2500,112500000::bigint),
         ('6f8e07f3f9cfec2fb6575546b6cc969ad0f7965d996eb42b08946d219c069a02',2500,112500000::bigint),
         ('d9dae1527c521c0d5a49a50865fd566f2f1af7954d855e2453b7184b0dad2a9e',2500,112500000::bigint),
         ('04d4330b7c1699d1a67df3ac777edc570ea58b986eb4114d2ba26c9dcc70e62e',2500,112500000::bigint),
         ('e9caa28b094801aad0f3c342af7516cc36790af9288e46ce4f6b3adff2c72af4',2500,112500000::bigint),
         ('8bd8e6ad20d5c7742a77ad231707649c058d0f834ee27950c8aad18afcd09c6c',2500,112500000::bigint),
         ('c1f6c72d8b9618f326a521768182c6d3f45f8c1c47c9074a756989a634581518',2500,112500000::bigint),
         ('3f1e5a6e6c9ba6e22944a6ba3eaf4bf61491c0a1d770151df2d70a670a98da3c',2500,112500000::bigint),
         ('fbf2d17ae99527519312c06b00784e85a5f1d5d372993a80b3be6011aed1c21a',2500,112500000::bigint)))
     <> 16 THEN
    RAISE EXCEPTION 'approved 1038 windows differ';
  END IF;
END
$reserve_check$;
COMMIT;
