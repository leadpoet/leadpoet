-- Reasoning-off C1 base auto-refill windows, Dec 14 afternoon part A: 20,000 fresh-cell
-- Qwen3.8-27B P9 draws, 900.00 USD of original caps (subnet emissions).
--
-- 8 owner opt-in auto-refill windows of 2,500 Qwen draws (P9 ordinals 3912-6411).
-- 18,095 off and 1,905 controls. Expected settled cost about 79 USD of subnet emissions.
-- Owner approval: Gavin's standing approval, typed in the SUBNET desk chat on Dec 13: approve base
-- refills up to 500 USD a day of settled subnet emissions, only teacher pairs passing 20%+.
-- This refill (part A 961 + part B 962): 40,000 draws, 1,800.00 USD of original caps in all.
-- Expected settled cost at the 24-hour settled Qwen P9 per-draw rate from
-- collection_jobs.price_microusd at 14:28Z Dec 14 (0.00397 USD): about 159 USD of subnet emissions.
-- Dec 14 UTC already holds the 951+952 refill (about 123 USD expected), so Dec 14 totals about
-- 282 USD, under the 500 USD limit.
-- Teacher x family rule: only pairs whose reasoning-off grade pass rate since #1861/#1864
-- (off-lane draws, graded = accepted or code_rejected), measured at 14:23Z Dec 14, is 20% or higher,
-- P9 and P10 only (no new P8 cells): Qwen P9 50.1%, Qwen P10 41.8%. Ranked by settled cost per
-- grade-passing draw (Qwen P9 0.0079, Qwen P10 0.0108 USD); Qwen P9 alone fills 40,000 draws.
-- Dropped: Nemotron P9 3.5% and P10 6.8% (under 20%); no Kimi; no Flash (0 jobs on its cohere/fp8
-- route, so no Wilson bound); no DeepSeek V4 Pro, Mistral, Inkling or anthropic.
-- Draws: fresh C1 base cells only, eight per cell (repeats 8), in packs staged at about 14:26Z
-- Dec 14 with `prepare-v3 C1 --recommended-caps --repeats 8 --followups` (P9 ordinals 3912-8911).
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
  ('a1c30f8bd6b597bcfe5a80b353d7fe9558878461386ebcc9c6a911e7e3d3648c',
   'auto-refill: C1 base Dec 14 afternoon window A, reasoning-off lane, Qwen3.8-27B 1/8, 2,500 draws, fresh cells, 8 per cell (Qwen P9)',
   2500,112500000),
  ('484644f6fa57acc68ddb16dd714a4e61c056c1bfb99c21d5cb91e0b36c09e177',
   'auto-refill: C1 base Dec 14 afternoon window A, reasoning-off lane, Qwen3.8-27B 2/8, 2,500 draws, fresh cells, 8 per cell (Qwen P9)',
   2500,112500000),
  ('2ffa00a7749d9e686282287d711addfc0cf4f12f2db5dd544e3a112b46ea52ca',
   'auto-refill: C1 base Dec 14 afternoon window A, reasoning-off lane, Qwen3.8-27B 3/8, 2,500 draws, fresh cells, 8 per cell (Qwen P9)',
   2500,112500000),
  ('f83a7a61dd1f98759eca11688fc0b0a6a53d222077a7ccff139024b801596f7f',
   'auto-refill: C1 base Dec 14 afternoon window A, reasoning-off lane, Qwen3.8-27B 4/8, 2,500 draws, fresh cells, 8 per cell (Qwen P9)',
   2500,112500000),
  ('5ad6f17a0e53698d8257f507332315b8826624d4afd794165da52228179d5fdf',
   'auto-refill: C1 base Dec 14 afternoon window A, reasoning-off lane, Qwen3.8-27B 5/8, 2,500 draws, fresh cells, 8 per cell (Qwen P9)',
   2500,112500000),
  ('439170c88eda85247764efaad0f0a7de936e49f60f865ddc1778ea42c300b359',
   'auto-refill: C1 base Dec 14 afternoon window A, reasoning-off lane, Qwen3.8-27B 6/8, 2,500 draws, fresh cells, 8 per cell (Qwen P9)',
   2500,112500000),
  ('d216bbcfbac728098ca2f961c4eef744a44cc26b7a85a8aedb626f5a8c3acee4',
   'auto-refill: C1 base Dec 14 afternoon window A, reasoning-off lane, Qwen3.8-27B 7/8, 2,500 draws, fresh cells, 8 per cell (Qwen P9)',
   2500,112500000),
  ('92e885c36f9b3ba65f06c925fe146689772fe69c7679b9612d8dd9a0ef1be12d',
   'auto-refill: C1 base Dec 14 afternoon window A, reasoning-off lane, Qwen3.8-27B 8/8, 2,500 draws, fresh cells, 8 per cell (Qwen P9)',
   2500,112500000)
ON CONFLICT (scope_sha256) DO NOTHING;

DO $reserve_check$
BEGIN
  IF (SELECT count(*) FROM arena_ops.approved_scopes s
       WHERE s.enabled AND s.purpose LIKE 'auto-refill: C1 base Dec 14 afternoon window A, reasoning-off lane, %'
         AND (s.scope_sha256,s.slot_count,s.max_spend_microusd) IN (VALUES
         ('a1c30f8bd6b597bcfe5a80b353d7fe9558878461386ebcc9c6a911e7e3d3648c',2500,112500000::bigint),
         ('484644f6fa57acc68ddb16dd714a4e61c056c1bfb99c21d5cb91e0b36c09e177',2500,112500000::bigint),
         ('2ffa00a7749d9e686282287d711addfc0cf4f12f2db5dd544e3a112b46ea52ca',2500,112500000::bigint),
         ('f83a7a61dd1f98759eca11688fc0b0a6a53d222077a7ccff139024b801596f7f',2500,112500000::bigint),
         ('5ad6f17a0e53698d8257f507332315b8826624d4afd794165da52228179d5fdf',2500,112500000::bigint),
         ('439170c88eda85247764efaad0f0a7de936e49f60f865ddc1778ea42c300b359',2500,112500000::bigint),
         ('d216bbcfbac728098ca2f961c4eef744a44cc26b7a85a8aedb626f5a8c3acee4',2500,112500000::bigint),
         ('92e885c36f9b3ba65f06c925fe146689772fe69c7679b9612d8dd9a0ef1be12d',2500,112500000::bigint)))
     <> 8 THEN
    RAISE EXCEPTION 'approved 961 windows differ';
  END IF;
END
$reserve_check$;
COMMIT;
