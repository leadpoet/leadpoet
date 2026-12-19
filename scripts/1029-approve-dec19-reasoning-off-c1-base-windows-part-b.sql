-- Reasoning-off C1 base auto-refill windows, Dec 19 part B: 40,000 fresh-cell
-- Qwen3.8-27B P9 draws, 1,800.00 USD of original caps (subnet emissions).
--
-- 16 owner opt-in auto-refill windows of 2,500 Qwen draws (P9 ordinals 48912-53911).
-- 35,940 off and 4,060 controls. Expected settled cost about 158 USD of subnet emissions.
-- Owner approval: Gavin's standing approval, typed in the SUBNET desk chat on Dec 13: approve base
-- refills up to 500 USD a day of settled subnet emissions, only teacher pairs passing 20%+.
-- This refill (part A 1028 + part B 1029): 80,000 draws, 3,600.00 USD of original caps in all.
-- Expected settled cost at the 24-hour settled Qwen P9 per-draw rate from
-- collection_jobs.price_microusd to 07:55Z Dec 19 (0.003955 USD over 64,316 finished draws):
-- about 316 USD of subnet emissions (about 158 per part). No base refill has been registered on
-- Dec 19 UTC (1014/1015 were approved at 05:43Z Dec 18), so Dec 19 holds about 316 USD, under the
-- 500 USD limit.
-- Teacher x family rule: only pairs whose reasoning-off grade pass rate since #1861/#1864
-- (off-lane draws, graded = accepted or code_rejected), measured at 07:56Z Dec 19, is 20% or higher,
-- P9 and P10 only (no new P8 cells): Qwen P9 50.8%, Qwen P10 41.6%. Ranked by settled cost per
-- grade-passing draw (Qwen P9 0.0078, Qwen P10 0.0107 USD); Qwen P9 alone fills 80,000 draws.
-- Dropped: Nemotron P9 3.5% and P10 6.8% (under 20%); no Kimi; no Flash (no Flash base draw has
-- run on its current route since 15:11Z Dec 13, so no Wilson bound there); no DeepSeek V4 Pro, Mistral,
-- Inkling or anthropic.
-- Draws: fresh C1 base cells only, eight per cell (repeats 8), in packs staged at about 07:58Z
-- Dec 19 with `prepare-v3 C1 --recommended-caps --repeats 8 --followups` (P9 ordinals 43912-53911).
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
  ('efdb93555e485c6f9a0e44e7257ca844dbdc3324d8ce41adb9b33c02a485bcc5',
   'auto-refill: C1 base Dec 19 window B, reasoning-off lane, Qwen3.8-27B 1/16, 2,500 draws, fresh cells, 8 per cell (Qwen P9)',
   2500,112500000),
  ('0f17d3f8af7b265f588ba59ed018b114df7373c77dc28452df1316102e685223',
   'auto-refill: C1 base Dec 19 window B, reasoning-off lane, Qwen3.8-27B 2/16, 2,500 draws, fresh cells, 8 per cell (Qwen P9)',
   2500,112500000),
  ('16eaf0733ee19b77011c1f910d491e5d7b2e8f94ceb311887c4b5f896f3236c9',
   'auto-refill: C1 base Dec 19 window B, reasoning-off lane, Qwen3.8-27B 3/16, 2,500 draws, fresh cells, 8 per cell (Qwen P9)',
   2500,112500000),
  ('eab242138fe8929dddcce71888428e59befb9ca246b147915582c91a6fa7bcfa',
   'auto-refill: C1 base Dec 19 window B, reasoning-off lane, Qwen3.8-27B 4/16, 2,500 draws, fresh cells, 8 per cell (Qwen P9)',
   2500,112500000),
  ('8b1a4f1ff8724d15b9aa75d678038108e7d0706022980405e4bbd6b84a89f12c',
   'auto-refill: C1 base Dec 19 window B, reasoning-off lane, Qwen3.8-27B 5/16, 2,500 draws, fresh cells, 8 per cell (Qwen P9)',
   2500,112500000),
  ('6fd2191c0a30a72c6b4340e9c9e48ba8ef3b1c6dd3741dc9c164a6a03c40e111',
   'auto-refill: C1 base Dec 19 window B, reasoning-off lane, Qwen3.8-27B 6/16, 2,500 draws, fresh cells, 8 per cell (Qwen P9)',
   2500,112500000),
  ('b724b41855924395c238efe9d1977ce43b4233e2515e3c10816c730af051b43d',
   'auto-refill: C1 base Dec 19 window B, reasoning-off lane, Qwen3.8-27B 7/16, 2,500 draws, fresh cells, 8 per cell (Qwen P9)',
   2500,112500000),
  ('78422cac6dc0d7b70c62e19fac9672d894d7670640a08d303b2233793ac6c3ab',
   'auto-refill: C1 base Dec 19 window B, reasoning-off lane, Qwen3.8-27B 8/16, 2,500 draws, fresh cells, 8 per cell (Qwen P9)',
   2500,112500000),
  ('907475b203c58c8328cbf34b316b0e9e3e4730f14e988c715dc33ccf02be6e93',
   'auto-refill: C1 base Dec 19 window B, reasoning-off lane, Qwen3.8-27B 9/16, 2,500 draws, fresh cells, 8 per cell (Qwen P9)',
   2500,112500000),
  ('2e23aec2102a82c0eae285590f2fb2d73d7fe6ed55ee686ebc23e316d845deba',
   'auto-refill: C1 base Dec 19 window B, reasoning-off lane, Qwen3.8-27B 10/16, 2,500 draws, fresh cells, 8 per cell (Qwen P9)',
   2500,112500000),
  ('a59c9f7758c4d1646e2d666e61c298e5b7e765a0da49d32efffca3f3e06cc7c7',
   'auto-refill: C1 base Dec 19 window B, reasoning-off lane, Qwen3.8-27B 11/16, 2,500 draws, fresh cells, 8 per cell (Qwen P9)',
   2500,112500000),
  ('bd266c72d77648013425bb52ef4dd59e203e91fb1fe2a8f231330447bf3de565',
   'auto-refill: C1 base Dec 19 window B, reasoning-off lane, Qwen3.8-27B 12/16, 2,500 draws, fresh cells, 8 per cell (Qwen P9)',
   2500,112500000),
  ('3e8d7cd7220990b3931d9946aedfb1f9f3702f75d80fa602c03284a0cc88bb34',
   'auto-refill: C1 base Dec 19 window B, reasoning-off lane, Qwen3.8-27B 13/16, 2,500 draws, fresh cells, 8 per cell (Qwen P9)',
   2500,112500000),
  ('844c7c48ada2c15c77ea5c6491bbd42fdf395e5c5ec8e2e87d65f37afea2a986',
   'auto-refill: C1 base Dec 19 window B, reasoning-off lane, Qwen3.8-27B 14/16, 2,500 draws, fresh cells, 8 per cell (Qwen P9)',
   2500,112500000),
  ('053519aa0e93c6ff14cd471eb4c9e9893b39706f87c030e0fd62998cd0e8a182',
   'auto-refill: C1 base Dec 19 window B, reasoning-off lane, Qwen3.8-27B 15/16, 2,500 draws, fresh cells, 8 per cell (Qwen P9)',
   2500,112500000),
  ('03db019cd329e9aada125a895312290e745a49e975cdd8e05a0dcf3198173661',
   'auto-refill: C1 base Dec 19 window B, reasoning-off lane, Qwen3.8-27B 16/16, 2,500 draws, fresh cells, 8 per cell (Qwen P9)',
   2500,112500000)
ON CONFLICT (scope_sha256) DO NOTHING;

DO $reserve_check$
BEGIN
  IF (SELECT count(*) FROM arena_ops.approved_scopes s
       WHERE s.enabled AND s.purpose LIKE 'auto-refill: C1 base Dec 19 window B, reasoning-off lane, %'
         AND (s.scope_sha256,s.slot_count,s.max_spend_microusd) IN (VALUES
         ('efdb93555e485c6f9a0e44e7257ca844dbdc3324d8ce41adb9b33c02a485bcc5',2500,112500000::bigint),
         ('0f17d3f8af7b265f588ba59ed018b114df7373c77dc28452df1316102e685223',2500,112500000::bigint),
         ('16eaf0733ee19b77011c1f910d491e5d7b2e8f94ceb311887c4b5f896f3236c9',2500,112500000::bigint),
         ('eab242138fe8929dddcce71888428e59befb9ca246b147915582c91a6fa7bcfa',2500,112500000::bigint),
         ('8b1a4f1ff8724d15b9aa75d678038108e7d0706022980405e4bbd6b84a89f12c',2500,112500000::bigint),
         ('6fd2191c0a30a72c6b4340e9c9e48ba8ef3b1c6dd3741dc9c164a6a03c40e111',2500,112500000::bigint),
         ('b724b41855924395c238efe9d1977ce43b4233e2515e3c10816c730af051b43d',2500,112500000::bigint),
         ('78422cac6dc0d7b70c62e19fac9672d894d7670640a08d303b2233793ac6c3ab',2500,112500000::bigint),
         ('907475b203c58c8328cbf34b316b0e9e3e4730f14e988c715dc33ccf02be6e93',2500,112500000::bigint),
         ('2e23aec2102a82c0eae285590f2fb2d73d7fe6ed55ee686ebc23e316d845deba',2500,112500000::bigint),
         ('a59c9f7758c4d1646e2d666e61c298e5b7e765a0da49d32efffca3f3e06cc7c7',2500,112500000::bigint),
         ('bd266c72d77648013425bb52ef4dd59e203e91fb1fe2a8f231330447bf3de565',2500,112500000::bigint),
         ('3e8d7cd7220990b3931d9946aedfb1f9f3702f75d80fa602c03284a0cc88bb34',2500,112500000::bigint),
         ('844c7c48ada2c15c77ea5c6491bbd42fdf395e5c5ec8e2e87d65f37afea2a986',2500,112500000::bigint),
         ('053519aa0e93c6ff14cd471eb4c9e9893b39706f87c030e0fd62998cd0e8a182',2500,112500000::bigint),
         ('03db019cd329e9aada125a895312290e745a49e975cdd8e05a0dcf3198173661',2500,112500000::bigint)))
     <> 16 THEN
    RAISE EXCEPTION 'approved 1029 windows differ';
  END IF;
END
$reserve_check$;
COMMIT;
