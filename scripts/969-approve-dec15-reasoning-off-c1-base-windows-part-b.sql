-- Reasoning-off C1 base auto-refill windows, Dec 15 part B: 20,000 fresh-cell
-- Qwen3.8-27B P9 draws, 900.00 USD of original caps (subnet emissions).
--
-- 8 owner opt-in auto-refill windows of 2,500 Qwen draws (P9 ordinals 11412-13911).
-- 17,883 off and 2,117 controls. Expected settled cost about 79 USD of subnet emissions.
-- Owner approval: Gavin's standing approval, typed in the SUBNET desk chat on Dec 13: approve base
-- refills up to 500 USD a day of settled subnet emissions, only teacher pairs passing 20%+.
-- This refill (part A 968 + part B 969): 40,000 draws, 1,800.00 USD of original caps in all.
-- Expected settled cost at the 24-hour settled Qwen P9 per-draw rate from
-- collection_jobs.price_microusd at 23:17Z Dec 14 (0.00394 USD over 14,068 finished draws): about
-- 158 USD of subnet emissions. Dec 14 UTC already holds about 282 USD (951+952 about 123, 961+962
-- about 159): 282 + 158 = 440 USD if this lands on Dec 14, else 158 USD toward Dec 15. Either way
-- under the 500 USD limit.
-- Teacher x family rule: only pairs whose reasoning-off grade pass rate since #1861/#1864
-- (off-lane draws, graded = accepted or code_rejected), measured at 23:17Z Dec 14, is 20% or higher,
-- P9 and P10 only (no new P8 cells): Qwen P9 50.3%, Qwen P10 41.5%. Ranked by settled cost per
-- grade-passing draw (Qwen P9 0.0078, Qwen P10 0.0107 USD); Qwen P9 alone fills 40,000 draws.
-- Dropped: Nemotron P9 3.5% and P10 6.8% (under 20%); no Kimi; no Flash (0 graded draws on its
-- cohere/fp8 route, so no Wilson bound); no DeepSeek V4 Pro, Mistral, Inkling or anthropic.
-- Draws: fresh C1 base cells only, eight per cell (repeats 8), in packs staged at about 23:19Z
-- Dec 14 with `prepare-v3 C1 --recommended-caps --repeats 8 --followups` (P9 ordinals 8912-13911).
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
  ('51d499d3829e3ac10d3b7157f9aee95341c5a6e5fa651d8d206e8534f52de858',
   'auto-refill: C1 base Dec 15 window B, reasoning-off lane, Qwen3.8-27B 1/8, 2,500 draws, fresh cells, 8 per cell (Qwen P9)',
   2500,112500000),
  ('c248679500300d2a0a81803c809a875b0789635294a214970bb3e0b1434ff9df',
   'auto-refill: C1 base Dec 15 window B, reasoning-off lane, Qwen3.8-27B 2/8, 2,500 draws, fresh cells, 8 per cell (Qwen P9)',
   2500,112500000),
  ('722dd31243ee133c907d7158754d2cb0b487e92a8a8221bba17639af5ac590ac',
   'auto-refill: C1 base Dec 15 window B, reasoning-off lane, Qwen3.8-27B 3/8, 2,500 draws, fresh cells, 8 per cell (Qwen P9)',
   2500,112500000),
  ('a0392aed80ab982bd60df7bd00bfd1f80b2cf26d9834f63b1e3b7059dcedf8c4',
   'auto-refill: C1 base Dec 15 window B, reasoning-off lane, Qwen3.8-27B 4/8, 2,500 draws, fresh cells, 8 per cell (Qwen P9)',
   2500,112500000),
  ('6ecc93d5cc31b2a0c230c3292a887235b19a552405c453928d6a2726b2bb9809',
   'auto-refill: C1 base Dec 15 window B, reasoning-off lane, Qwen3.8-27B 5/8, 2,500 draws, fresh cells, 8 per cell (Qwen P9)',
   2500,112500000),
  ('10b643591db56c2ab2f83720ce05a290edd344057e652105040d82553df6df91',
   'auto-refill: C1 base Dec 15 window B, reasoning-off lane, Qwen3.8-27B 6/8, 2,500 draws, fresh cells, 8 per cell (Qwen P9)',
   2500,112500000),
  ('1bab946ff4cce3f9b60ab22c67535c17023622693194c97d411b33d0f914df9f',
   'auto-refill: C1 base Dec 15 window B, reasoning-off lane, Qwen3.8-27B 7/8, 2,500 draws, fresh cells, 8 per cell (Qwen P9)',
   2500,112500000),
  ('022c7b3ff77632bd6b901c038e4b3e89af1809625ecdb182baecdc06830c2249',
   'auto-refill: C1 base Dec 15 window B, reasoning-off lane, Qwen3.8-27B 8/8, 2,500 draws, fresh cells, 8 per cell (Qwen P9)',
   2500,112500000)
ON CONFLICT (scope_sha256) DO NOTHING;

DO $reserve_check$
BEGIN
  IF (SELECT count(*) FROM arena_ops.approved_scopes s
       WHERE s.enabled AND s.purpose LIKE 'auto-refill: C1 base Dec 15 window B, reasoning-off lane, %'
         AND (s.scope_sha256,s.slot_count,s.max_spend_microusd) IN (VALUES
         ('51d499d3829e3ac10d3b7157f9aee95341c5a6e5fa651d8d206e8534f52de858',2500,112500000::bigint),
         ('c248679500300d2a0a81803c809a875b0789635294a214970bb3e0b1434ff9df',2500,112500000::bigint),
         ('722dd31243ee133c907d7158754d2cb0b487e92a8a8221bba17639af5ac590ac',2500,112500000::bigint),
         ('a0392aed80ab982bd60df7bd00bfd1f80b2cf26d9834f63b1e3b7059dcedf8c4',2500,112500000::bigint),
         ('6ecc93d5cc31b2a0c230c3292a887235b19a552405c453928d6a2726b2bb9809',2500,112500000::bigint),
         ('10b643591db56c2ab2f83720ce05a290edd344057e652105040d82553df6df91',2500,112500000::bigint),
         ('1bab946ff4cce3f9b60ab22c67535c17023622693194c97d411b33d0f914df9f',2500,112500000::bigint),
         ('022c7b3ff77632bd6b901c038e4b3e89af1809625ecdb182baecdc06830c2249',2500,112500000::bigint)))
     <> 8 THEN
    RAISE EXCEPTION 'approved 969 windows differ';
  END IF;
END
$reserve_check$;
COMMIT;
