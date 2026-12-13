-- Reasoning-off C1 base auto-refill windows, Dec 13 afternoon part A: 21,454 fresh-cell
-- Nemotron P8 and Qwen3.8-27B P8/P9 draws, 723.51 USD of original caps (subnet emissions).
--
-- 9 owner opt-in auto-refill windows: Nemotron 12,096 (P8 ordinals 2400-3911) and Qwen
-- 9,358 (P8 ordinals 2942-3911, then P9 3000-3199). 19,334 off and 2,120 controls.
-- Expected settled cost about 60 USD of subnet emissions.
-- Owner approval: Gavin, for the SN71 Dec 13 afternoon C1 base refill of at most 2,000 USD
-- of subnet emissions (worst-case original caps) across part A (949) and part B (950):
-- 40,000 draws and 1,447.04 USD of original caps in all. Expected settled cost at the 24-hour
-- settled per-draw rates (Nemotron 0.0020, Qwen 0.0038 USD): about 120 USD in all.
-- Teacher x family rule (LAB COORDINATOR): only pairs whose reasoning-off grade pass rate
-- since #1861/#1864 (off-lane draws, graded = accepted or code_rejected) is 20% or higher:
-- Nemotron P8 47.3%, Qwen P8 63.1%, Qwen P9 50.6%, Qwen P10 42.6%, Nemotron P7 20.1%.
-- Ranked by settled cost per grade-passing draw, cheapest first, in that order. No Kimi,
-- no Flash (no graded draws on its cohere/fp8 route yet), no Mistral, Inkling or anthropic.
-- Draws: fresh C1 base cells only, eight per cell (repeats 8), in packs staged with
-- `prepare-v3 C1 --recommended-caps --repeats 8 --followups` (P8 ordinals 2400-2999 from the
-- Dec 13 part B staging, whose Nemotron slots and Qwen ordinals 2942-2999 were never approved;
-- P8, P9 and P10 ordinals 3000-3911 and P7 ordinals 2400-3119 staged at about 13:05Z Dec 13).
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
  ('a158e4d8f75bed65d131b794cc6622b0f3126e3b3bbaf028ec6d4db1fddce72d',
   'auto-refill: C1 base Dec 13 afternoon window A, reasoning-off lane, Nemotron 1/5, 2,419 draws, fresh cells, 8 per cell (Nemotron P8, Qwen P8 then P9)',
   2419,60475000),
  ('fc76e20d5af889f2caf6e4cb6acf1f9f0ec4b3f5d27adf5d2218aedc1a9a37f8',
   'auto-refill: C1 base Dec 13 afternoon window A, reasoning-off lane, Qwen3.8-27B 1/4, 2,339 draws, fresh cells, 8 per cell (Nemotron P8, Qwen P8 then P9)',
   2339,105255000),
  ('c531c1ff3baaa79b50fecaa09c1ae493ecc98220de37ca4b02711fab1042b443',
   'auto-refill: C1 base Dec 13 afternoon window A, reasoning-off lane, Nemotron 2/5, 2,419 draws, fresh cells, 8 per cell (Nemotron P8, Qwen P8 then P9)',
   2419,60475000),
  ('63b0c2dcf49a80b2e6f89f70d53b7640769fca73131c88efde450c60fc6bd793',
   'auto-refill: C1 base Dec 13 afternoon window A, reasoning-off lane, Qwen3.8-27B 2/4, 2,340 draws, fresh cells, 8 per cell (Nemotron P8, Qwen P8 then P9)',
   2340,105300000),
  ('f4e131d5b0667784bdf9d713f4d95d52425adcfa6f851d0c5c27cc02dfe31e5d',
   'auto-refill: C1 base Dec 13 afternoon window A, reasoning-off lane, Nemotron 3/5, 2,419 draws, fresh cells, 8 per cell (Nemotron P8, Qwen P8 then P9)',
   2419,60475000),
  ('f30df5bd0dd93d0eb8f3abb13e91ea066c5b62f5ad26cd4b0b0fdbd225045821',
   'auto-refill: C1 base Dec 13 afternoon window A, reasoning-off lane, Qwen3.8-27B 3/4, 2,339 draws, fresh cells, 8 per cell (Nemotron P8, Qwen P8 then P9)',
   2339,105255000),
  ('0b07bf3fee0ba2585a3da89c5413b4ea79bad13b6c0d2c55ce1de0e8cad821f5',
   'auto-refill: C1 base Dec 13 afternoon window A, reasoning-off lane, Nemotron 4/5, 2,419 draws, fresh cells, 8 per cell (Nemotron P8, Qwen P8 then P9)',
   2419,60475000),
  ('9b529fe9ade3045073082a4cc5675394cc1dc7eb227565dddd63547ac37bef65',
   'auto-refill: C1 base Dec 13 afternoon window A, reasoning-off lane, Qwen3.8-27B 4/4, 2,340 draws, fresh cells, 8 per cell (Nemotron P8, Qwen P8 then P9)',
   2340,105300000),
  ('772f4e145c3ef722b026d3b68751bb4c9edbd661dcb185e38595928270aaedd6',
   'auto-refill: C1 base Dec 13 afternoon window A, reasoning-off lane, Nemotron 5/5, 2,420 draws, fresh cells, 8 per cell (Nemotron P8, Qwen P8 then P9)',
   2420,60500000)
ON CONFLICT (scope_sha256) DO NOTHING;

DO $reserve_check$
BEGIN
  IF (SELECT count(*) FROM arena_ops.approved_scopes s
       WHERE s.enabled AND s.purpose LIKE 'auto-refill: C1 base Dec 13 afternoon window A, reasoning-off lane, %'
         AND (s.scope_sha256,s.slot_count,s.max_spend_microusd) IN (VALUES
         ('a158e4d8f75bed65d131b794cc6622b0f3126e3b3bbaf028ec6d4db1fddce72d',2419,60475000::bigint),
         ('fc76e20d5af889f2caf6e4cb6acf1f9f0ec4b3f5d27adf5d2218aedc1a9a37f8',2339,105255000::bigint),
         ('c531c1ff3baaa79b50fecaa09c1ae493ecc98220de37ca4b02711fab1042b443',2419,60475000::bigint),
         ('63b0c2dcf49a80b2e6f89f70d53b7640769fca73131c88efde450c60fc6bd793',2340,105300000::bigint),
         ('f4e131d5b0667784bdf9d713f4d95d52425adcfa6f851d0c5c27cc02dfe31e5d',2419,60475000::bigint),
         ('f30df5bd0dd93d0eb8f3abb13e91ea066c5b62f5ad26cd4b0b0fdbd225045821',2339,105255000::bigint),
         ('0b07bf3fee0ba2585a3da89c5413b4ea79bad13b6c0d2c55ce1de0e8cad821f5',2419,60475000::bigint),
         ('9b529fe9ade3045073082a4cc5675394cc1dc7eb227565dddd63547ac37bef65',2340,105300000::bigint),
         ('772f4e145c3ef722b026d3b68751bb4c9edbd661dcb185e38595928270aaedd6',2420,60500000::bigint)))
     <> 9 THEN
    RAISE EXCEPTION 'approved 949 windows differ';
  END IF;
END
$reserve_check$;
COMMIT;
