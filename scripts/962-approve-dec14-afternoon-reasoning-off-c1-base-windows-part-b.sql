-- Reasoning-off C1 base auto-refill windows, Dec 14 afternoon part B: 20,000 fresh-cell
-- Qwen3.8-27B P9 draws, 900.00 USD of original caps (subnet emissions).
--
-- 8 owner opt-in auto-refill windows of 2,500 Qwen draws (P9 ordinals 6412-8911).
-- 18,006 off and 1,994 controls. Expected settled cost about 79 USD of subnet emissions.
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
  ('acff80b2ebe89a2855b39e309e1206c090c85c821c020e868993e1293d84a7f2',
   'auto-refill: C1 base Dec 14 afternoon window B, reasoning-off lane, Qwen3.8-27B 1/8, 2,500 draws, fresh cells, 8 per cell (Qwen P9)',
   2500,112500000),
  ('c1ec8a487a69f00d3afaf5a9b2e0785b7be1ba5dc590aa707980d93c369a47ae',
   'auto-refill: C1 base Dec 14 afternoon window B, reasoning-off lane, Qwen3.8-27B 2/8, 2,500 draws, fresh cells, 8 per cell (Qwen P9)',
   2500,112500000),
  ('b270533dc546b9adbf441ae09e5be5fed8d0c2becf3e306a1e69a74ce5275462',
   'auto-refill: C1 base Dec 14 afternoon window B, reasoning-off lane, Qwen3.8-27B 3/8, 2,500 draws, fresh cells, 8 per cell (Qwen P9)',
   2500,112500000),
  ('eb836000f937895fb7e2822d389df8994c82438259704016707e84c353b22f89',
   'auto-refill: C1 base Dec 14 afternoon window B, reasoning-off lane, Qwen3.8-27B 4/8, 2,500 draws, fresh cells, 8 per cell (Qwen P9)',
   2500,112500000),
  ('a87171068b946a2e61f1bf7beaf42c714ac103f2558cdf924d0ab5495e4fc56b',
   'auto-refill: C1 base Dec 14 afternoon window B, reasoning-off lane, Qwen3.8-27B 5/8, 2,500 draws, fresh cells, 8 per cell (Qwen P9)',
   2500,112500000),
  ('bc23c83872f8ea9f982bca3907173c0842b44e0721f591a9de590d692ad8e3bd',
   'auto-refill: C1 base Dec 14 afternoon window B, reasoning-off lane, Qwen3.8-27B 6/8, 2,500 draws, fresh cells, 8 per cell (Qwen P9)',
   2500,112500000),
  ('f18473188346218a58755ebe0a36772146f18b64cb5d1bb697a89bf6c0036f7c',
   'auto-refill: C1 base Dec 14 afternoon window B, reasoning-off lane, Qwen3.8-27B 7/8, 2,500 draws, fresh cells, 8 per cell (Qwen P9)',
   2500,112500000),
  ('ccbc0927bdcfc03ffdf0d2559401072f85f632afc7a559d861c6007c4848ce5d',
   'auto-refill: C1 base Dec 14 afternoon window B, reasoning-off lane, Qwen3.8-27B 8/8, 2,500 draws, fresh cells, 8 per cell (Qwen P9)',
   2500,112500000)
ON CONFLICT (scope_sha256) DO NOTHING;

DO $reserve_check$
BEGIN
  IF (SELECT count(*) FROM arena_ops.approved_scopes s
       WHERE s.enabled AND s.purpose LIKE 'auto-refill: C1 base Dec 14 afternoon window B, reasoning-off lane, %'
         AND (s.scope_sha256,s.slot_count,s.max_spend_microusd) IN (VALUES
         ('acff80b2ebe89a2855b39e309e1206c090c85c821c020e868993e1293d84a7f2',2500,112500000::bigint),
         ('c1ec8a487a69f00d3afaf5a9b2e0785b7be1ba5dc590aa707980d93c369a47ae',2500,112500000::bigint),
         ('b270533dc546b9adbf441ae09e5be5fed8d0c2becf3e306a1e69a74ce5275462',2500,112500000::bigint),
         ('eb836000f937895fb7e2822d389df8994c82438259704016707e84c353b22f89',2500,112500000::bigint),
         ('a87171068b946a2e61f1bf7beaf42c714ac103f2558cdf924d0ab5495e4fc56b',2500,112500000::bigint),
         ('bc23c83872f8ea9f982bca3907173c0842b44e0721f591a9de590d692ad8e3bd',2500,112500000::bigint),
         ('f18473188346218a58755ebe0a36772146f18b64cb5d1bb697a89bf6c0036f7c',2500,112500000::bigint),
         ('ccbc0927bdcfc03ffdf0d2559401072f85f632afc7a559d861c6007c4848ce5d',2500,112500000::bigint)))
     <> 8 THEN
    RAISE EXCEPTION 'approved 962 windows differ';
  END IF;
END
$reserve_check$;
COMMIT;
