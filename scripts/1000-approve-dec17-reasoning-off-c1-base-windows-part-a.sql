-- Reasoning-off C1 base auto-refill windows, Dec 17 part A: 40,000 fresh-cell
-- Qwen3.8-27B P9 draws, 1,800.00 USD of original caps (subnet emissions).
--
-- 16 owner opt-in auto-refill windows of 2,500 Qwen draws (P9 ordinals 23912-28911).
-- 36,044 off and 3,956 controls. Expected settled cost about 158 USD of subnet emissions.
-- Owner approval: Gavin's standing approval, typed in the SUBNET desk chat on Dec 13: approve base
-- refills up to 500 USD a day of settled subnet emissions, only teacher pairs passing 20%+.
-- This refill (part A 1000 + part B 1001): 80,000 draws, 3,600.00 USD of original caps in all.
-- Expected settled cost at the 24-hour settled Qwen P9 per-draw rate from
-- collection_jobs.price_microusd to 11:46Z Dec 17 (0.003957 USD over 41,711 finished draws):
-- about 317 USD of subnet emissions (about 158 per part). No base refill has been registered on
-- Dec 17 UTC (988/989 were approved at 22:45Z Dec 16), so Dec 17 holds about 317 USD, under the
-- 500 USD limit.
-- Teacher x family rule: only pairs whose reasoning-off grade pass rate since #1861/#1864
-- (off-lane draws, graded = accepted or code_rejected), measured at 11:50Z Dec 17, is 20% or higher,
-- P9 and P10 only (no new P8 cells): Qwen P9 50.5%, Qwen P10 41.6%. Ranked by settled cost per
-- grade-passing draw (Qwen P9 0.0078, Qwen P10 0.0107 USD); Qwen P9 alone fills 80,000 draws.
-- Dropped: Nemotron P9 3.5% and P10 6.8% (under 20%); no Kimi; no Flash (no Flash base draw has
-- run on its cohere/fp8 successor route, so no Wilson bound there); no DeepSeek V4 Pro, Mistral,
-- Inkling or anthropic.
-- Draws: fresh C1 base cells only, eight per cell (repeats 8), in packs staged at about 11:55Z
-- Dec 17 with `prepare-v3 C1 --recommended-caps --repeats 8 --followups` (P9 ordinals 23912-33911).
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
  ('58085413aec220b4377c09112d53afb8b5ac86f584366a33fab1a76db6255215',
   'auto-refill: C1 base Dec 17 window A, reasoning-off lane, Qwen3.8-27B 1/16, 2,500 draws, fresh cells, 8 per cell (Qwen P9)',
   2500,112500000),
  ('5a3161d97e62a781cc5058e9e7424e4e73b908bdb23b77b2517a63a66560eb51',
   'auto-refill: C1 base Dec 17 window A, reasoning-off lane, Qwen3.8-27B 2/16, 2,500 draws, fresh cells, 8 per cell (Qwen P9)',
   2500,112500000),
  ('4f1d09aab67399a2a3af93d53d8057340fc8034e4d5891cba9a0715c22edfb06',
   'auto-refill: C1 base Dec 17 window A, reasoning-off lane, Qwen3.8-27B 3/16, 2,500 draws, fresh cells, 8 per cell (Qwen P9)',
   2500,112500000),
  ('2cd125f1a9cc60230edf7df14b14a71195c4de272ba0c3e439e86d3f9e09563e',
   'auto-refill: C1 base Dec 17 window A, reasoning-off lane, Qwen3.8-27B 4/16, 2,500 draws, fresh cells, 8 per cell (Qwen P9)',
   2500,112500000),
  ('7c38f829cb41483df7ed1b906ae13f2ea4e9f4d89f244221fdfda2c42e2a5bc2',
   'auto-refill: C1 base Dec 17 window A, reasoning-off lane, Qwen3.8-27B 5/16, 2,500 draws, fresh cells, 8 per cell (Qwen P9)',
   2500,112500000),
  ('061a32f5d2aa19f5bce61e39e1fffdf0d60bd4824ccf788f2580c981e098b804',
   'auto-refill: C1 base Dec 17 window A, reasoning-off lane, Qwen3.8-27B 6/16, 2,500 draws, fresh cells, 8 per cell (Qwen P9)',
   2500,112500000),
  ('dc89787f491059c8bd9a63259240b86bd98e39b9fcc0a77b9399d47b88512e2a',
   'auto-refill: C1 base Dec 17 window A, reasoning-off lane, Qwen3.8-27B 7/16, 2,500 draws, fresh cells, 8 per cell (Qwen P9)',
   2500,112500000),
  ('5a6399933e7b2f05205cb15dc746b50973245b8b60491a87d76cf60065b64ded',
   'auto-refill: C1 base Dec 17 window A, reasoning-off lane, Qwen3.8-27B 8/16, 2,500 draws, fresh cells, 8 per cell (Qwen P9)',
   2500,112500000),
  ('b9166f5692ae1f475161c43580a1f31912690abb6587a8a1142597717755da5f',
   'auto-refill: C1 base Dec 17 window A, reasoning-off lane, Qwen3.8-27B 9/16, 2,500 draws, fresh cells, 8 per cell (Qwen P9)',
   2500,112500000),
  ('b30bdb011df36d54adf4d174d5898e8165968fabf541c6df654b0b56931156a6',
   'auto-refill: C1 base Dec 17 window A, reasoning-off lane, Qwen3.8-27B 10/16, 2,500 draws, fresh cells, 8 per cell (Qwen P9)',
   2500,112500000),
  ('067def51fd6a4592ba522e17d505cb8000195b0582c0fb4043564630bd5ab7f1',
   'auto-refill: C1 base Dec 17 window A, reasoning-off lane, Qwen3.8-27B 11/16, 2,500 draws, fresh cells, 8 per cell (Qwen P9)',
   2500,112500000),
  ('9a8ee7c3bd0a23a540566920bbe004e84d251aab84e36b8b0637b6fe9f8ca9d4',
   'auto-refill: C1 base Dec 17 window A, reasoning-off lane, Qwen3.8-27B 12/16, 2,500 draws, fresh cells, 8 per cell (Qwen P9)',
   2500,112500000),
  ('8d0804ff5fc226cf96d4dfc7d53158675f3035adb9e27a9046d9a8083a7598b5',
   'auto-refill: C1 base Dec 17 window A, reasoning-off lane, Qwen3.8-27B 13/16, 2,500 draws, fresh cells, 8 per cell (Qwen P9)',
   2500,112500000),
  ('78fc4b5ab208cabf7cf302ad892bef90a97a5744c694869802e43d061dd224f1',
   'auto-refill: C1 base Dec 17 window A, reasoning-off lane, Qwen3.8-27B 14/16, 2,500 draws, fresh cells, 8 per cell (Qwen P9)',
   2500,112500000),
  ('44780a086aa4d019f4079a680e74756617521749c740298f674de3e652d3fe28',
   'auto-refill: C1 base Dec 17 window A, reasoning-off lane, Qwen3.8-27B 15/16, 2,500 draws, fresh cells, 8 per cell (Qwen P9)',
   2500,112500000),
  ('358e7d740310a2286632477155d6ad01a29c1388b02c81cbcb5cdfb16e2d08f9',
   'auto-refill: C1 base Dec 17 window A, reasoning-off lane, Qwen3.8-27B 16/16, 2,500 draws, fresh cells, 8 per cell (Qwen P9)',
   2500,112500000)
ON CONFLICT (scope_sha256) DO NOTHING;

DO $reserve_check$
BEGIN
  IF (SELECT count(*) FROM arena_ops.approved_scopes s
       WHERE s.enabled AND s.purpose LIKE 'auto-refill: C1 base Dec 17 window A, reasoning-off lane, %'
         AND (s.scope_sha256,s.slot_count,s.max_spend_microusd) IN (VALUES
         ('58085413aec220b4377c09112d53afb8b5ac86f584366a33fab1a76db6255215',2500,112500000::bigint),
         ('5a3161d97e62a781cc5058e9e7424e4e73b908bdb23b77b2517a63a66560eb51',2500,112500000::bigint),
         ('4f1d09aab67399a2a3af93d53d8057340fc8034e4d5891cba9a0715c22edfb06',2500,112500000::bigint),
         ('2cd125f1a9cc60230edf7df14b14a71195c4de272ba0c3e439e86d3f9e09563e',2500,112500000::bigint),
         ('7c38f829cb41483df7ed1b906ae13f2ea4e9f4d89f244221fdfda2c42e2a5bc2',2500,112500000::bigint),
         ('061a32f5d2aa19f5bce61e39e1fffdf0d60bd4824ccf788f2580c981e098b804',2500,112500000::bigint),
         ('dc89787f491059c8bd9a63259240b86bd98e39b9fcc0a77b9399d47b88512e2a',2500,112500000::bigint),
         ('5a6399933e7b2f05205cb15dc746b50973245b8b60491a87d76cf60065b64ded',2500,112500000::bigint),
         ('b9166f5692ae1f475161c43580a1f31912690abb6587a8a1142597717755da5f',2500,112500000::bigint),
         ('b30bdb011df36d54adf4d174d5898e8165968fabf541c6df654b0b56931156a6',2500,112500000::bigint),
         ('067def51fd6a4592ba522e17d505cb8000195b0582c0fb4043564630bd5ab7f1',2500,112500000::bigint),
         ('9a8ee7c3bd0a23a540566920bbe004e84d251aab84e36b8b0637b6fe9f8ca9d4',2500,112500000::bigint),
         ('8d0804ff5fc226cf96d4dfc7d53158675f3035adb9e27a9046d9a8083a7598b5',2500,112500000::bigint),
         ('78fc4b5ab208cabf7cf302ad892bef90a97a5744c694869802e43d061dd224f1',2500,112500000::bigint),
         ('44780a086aa4d019f4079a680e74756617521749c740298f674de3e652d3fe28',2500,112500000::bigint),
         ('358e7d740310a2286632477155d6ad01a29c1388b02c81cbcb5cdfb16e2d08f9',2500,112500000::bigint)))
     <> 16 THEN
    RAISE EXCEPTION 'approved 1000 windows differ';
  END IF;
END
$reserve_check$;
COMMIT;
