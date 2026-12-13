-- Reasoning-off C1 base auto-refill windows, Dec 13 afternoon part B: 18,546 fresh-cell
-- Qwen3.8-27B P9/P10 and Nemotron P7 draws, 723.53 USD of original caps (subnet emissions).
--
-- 9 owner opt-in auto-refill windows: Qwen 12,994 (P9 ordinals 3199-3911, then P10
-- 3000-3911) and Nemotron 5,552 (P7 ordinals 2400-3093). 16,724 off and 1,822 controls.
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
  ('9f475d6f6ce1562cadd9747e333787838367bbeda03c3893bee0aee163ba78a2',
   'auto-refill: C1 base Dec 13 afternoon window B, reasoning-off lane, Qwen3.8-27B 1/6, 2,165 draws, fresh cells, 8 per cell (Qwen P9 then P10, Nemotron P7)',
   2165,97425000),
  ('a1d2fea943b926ea430f9dab5c8f9a9b3ec091b7333f47c38c02fb35bbaf8369',
   'auto-refill: C1 base Dec 13 afternoon window B, reasoning-off lane, Nemotron 1/3, 1,850 draws, fresh cells, 8 per cell (Qwen P9 then P10, Nemotron P7)',
   1850,46250000),
  ('60dc342ce9d9a68cc53f546d719b14ddd971b295f69d9c9e9bdcbaec242fd2bd',
   'auto-refill: C1 base Dec 13 afternoon window B, reasoning-off lane, Qwen3.8-27B 2/6, 2,166 draws, fresh cells, 8 per cell (Qwen P9 then P10, Nemotron P7)',
   2166,97470000),
  ('cd9d7152611c4f61b9f4f05a0fdf8e2b217bfcb653f11a74ee8a72575834cd61',
   'auto-refill: C1 base Dec 13 afternoon window B, reasoning-off lane, Nemotron 2/3, 1,851 draws, fresh cells, 8 per cell (Qwen P9 then P10, Nemotron P7)',
   1851,46275000),
  ('65837fa276a8c97f4b58f05adb40dec18b45cf0bcf06ad10e1000b48725f3fa3',
   'auto-refill: C1 base Dec 13 afternoon window B, reasoning-off lane, Qwen3.8-27B 3/6, 2,166 draws, fresh cells, 8 per cell (Qwen P9 then P10, Nemotron P7)',
   2166,97470000),
  ('8ae905026fac29480d7f2e0721e6232e768075ff57d50e29f07f251c028e52bd',
   'auto-refill: C1 base Dec 13 afternoon window B, reasoning-off lane, Nemotron 3/3, 1,851 draws, fresh cells, 8 per cell (Qwen P9 then P10, Nemotron P7)',
   1851,46275000),
  ('42afe632c243f1f8d0656e34e0b6ff5a49fc57890450d79a7af555fba5dbf822',
   'auto-refill: C1 base Dec 13 afternoon window B, reasoning-off lane, Qwen3.8-27B 4/6, 2,165 draws, fresh cells, 8 per cell (Qwen P9 then P10, Nemotron P7)',
   2165,97425000),
  ('d5956a94ed64e2c7a39541839d3ea133f63e34cc79f21b71c2d347e690546e99',
   'auto-refill: C1 base Dec 13 afternoon window B, reasoning-off lane, Qwen3.8-27B 5/6, 2,166 draws, fresh cells, 8 per cell (Qwen P9 then P10, Nemotron P7)',
   2166,97470000),
  ('142aa8ffd5f7f584a435012fba6f32eb208b4f5d482cd237ef447111e8af2bb1',
   'auto-refill: C1 base Dec 13 afternoon window B, reasoning-off lane, Qwen3.8-27B 6/6, 2,166 draws, fresh cells, 8 per cell (Qwen P9 then P10, Nemotron P7)',
   2166,97470000)
ON CONFLICT (scope_sha256) DO NOTHING;

DO $reserve_check$
BEGIN
  IF (SELECT count(*) FROM arena_ops.approved_scopes s
       WHERE s.enabled AND s.purpose LIKE 'auto-refill: C1 base Dec 13 afternoon window B, reasoning-off lane, %'
         AND (s.scope_sha256,s.slot_count,s.max_spend_microusd) IN (VALUES
         ('9f475d6f6ce1562cadd9747e333787838367bbeda03c3893bee0aee163ba78a2',2165,97425000::bigint),
         ('a1d2fea943b926ea430f9dab5c8f9a9b3ec091b7333f47c38c02fb35bbaf8369',1850,46250000::bigint),
         ('60dc342ce9d9a68cc53f546d719b14ddd971b295f69d9c9e9bdcbaec242fd2bd',2166,97470000::bigint),
         ('cd9d7152611c4f61b9f4f05a0fdf8e2b217bfcb653f11a74ee8a72575834cd61',1851,46275000::bigint),
         ('65837fa276a8c97f4b58f05adb40dec18b45cf0bcf06ad10e1000b48725f3fa3',2166,97470000::bigint),
         ('8ae905026fac29480d7f2e0721e6232e768075ff57d50e29f07f251c028e52bd',1851,46275000::bigint),
         ('42afe632c243f1f8d0656e34e0b6ff5a49fc57890450d79a7af555fba5dbf822',2165,97425000::bigint),
         ('d5956a94ed64e2c7a39541839d3ea133f63e34cc79f21b71c2d347e690546e99',2166,97470000::bigint),
         ('142aa8ffd5f7f584a435012fba6f32eb208b4f5d482cd237ef447111e8af2bb1',2166,97470000::bigint)))
     <> 9 THEN
    RAISE EXCEPTION 'approved 950 windows differ';
  END IF;
END
$reserve_check$;
COMMIT;
