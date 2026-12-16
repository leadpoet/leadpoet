-- Reasoning-off C1 base auto-refill windows, Dec 16 part A: 40,000 fresh-cell
-- Qwen3.8-27B P9 draws, 1,800.00 USD of original caps (subnet emissions).
--
-- 16 owner opt-in auto-refill windows of 2,500 Qwen draws (P9 ordinals 13912-18911).
-- 35,901 off and 4,099 controls. Expected settled cost about 159 USD of subnet emissions.
-- Owner approval: Gavin's standing approval, typed in the SUBNET desk chat on Dec 13: approve base
-- refills up to 500 USD a day of settled subnet emissions, only teacher pairs passing 20%+.
-- This refill (part A 988 + part B 989): 80,000 draws, 3,600.00 USD of original caps in all.
-- Expected settled cost at the 24-hour settled Qwen P9 per-draw rate from
-- collection_jobs.price_microusd to the last base draw at 21:06Z Dec 15 (0.003969 USD over 77,868
-- finished draws): about 318 USD of subnet emissions (about 159 per part). No base refill has
-- landed on Dec 16 UTC (968/969 were applied at 23:30Z Dec 14), so Dec 16 (or Dec 17 if this
-- lands after midnight UTC) holds about 318 USD, under the 500 USD limit.
-- Teacher x family rule: only pairs whose reasoning-off grade pass rate since #1861/#1864
-- (off-lane draws, graded = accepted or code_rejected), measured at 22:30Z Dec 16, is 20% or higher,
-- P9 and P10 only (no new P8 cells): Qwen P9 50.1%, Qwen P10 41.6%. Ranked by settled cost per
-- grade-passing draw (Qwen P9 0.0079, Qwen P10 0.0106 USD); Qwen P9 alone fills 80,000 draws.
-- Dropped: Nemotron P9 3.5% and P10 6.8% (under 20%); no Kimi; no Flash (no Flash base draw has
-- run since 15:11Z Dec 13 on its current route, so no Wilson bound there); no DeepSeek V4 Pro,
-- Mistral, Inkling or anthropic.
-- Draws: fresh C1 base cells only, eight per cell (repeats 8), in packs staged at about 22:45Z
-- Dec 16 with `prepare-v3 C1 --recommended-caps --repeats 8 --followups` (P9 ordinals 13912-23911).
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
  ('8c7c662d18754ac575b10c6ebf9b3ddcb2114cb7febdfb60a032022a17d1c69f',
   'auto-refill: C1 base Dec 16 window A, reasoning-off lane, Qwen3.8-27B 1/16, 2,500 draws, fresh cells, 8 per cell (Qwen P9)',
   2500,112500000),
  ('7ac21983af76261332a834e004252ccbcda3992141a58af0dcc38cb9d95cf014',
   'auto-refill: C1 base Dec 16 window A, reasoning-off lane, Qwen3.8-27B 2/16, 2,500 draws, fresh cells, 8 per cell (Qwen P9)',
   2500,112500000),
  ('ca111da92c50e75d04bb90c8715d04db067f5f939b294acc9bb27e7c8dfeee01',
   'auto-refill: C1 base Dec 16 window A, reasoning-off lane, Qwen3.8-27B 3/16, 2,500 draws, fresh cells, 8 per cell (Qwen P9)',
   2500,112500000),
  ('8aba3bd9ee0301f7fe54bf6584670b178875d3f405ec33f9db641071efaa16fb',
   'auto-refill: C1 base Dec 16 window A, reasoning-off lane, Qwen3.8-27B 4/16, 2,500 draws, fresh cells, 8 per cell (Qwen P9)',
   2500,112500000),
  ('c57669ffb7f38674e5b001295fad32b302af59f9edff613424c60de091a67199',
   'auto-refill: C1 base Dec 16 window A, reasoning-off lane, Qwen3.8-27B 5/16, 2,500 draws, fresh cells, 8 per cell (Qwen P9)',
   2500,112500000),
  ('92c4eeb6c62e5f80dd48500c7ea1bce12ed30e0a4661cffc3d4ae4e8d1402ffc',
   'auto-refill: C1 base Dec 16 window A, reasoning-off lane, Qwen3.8-27B 6/16, 2,500 draws, fresh cells, 8 per cell (Qwen P9)',
   2500,112500000),
  ('6cbe931465bfbe284bc758316e08dae23f8813b40b040ac3ed86bb3ff4ca91fe',
   'auto-refill: C1 base Dec 16 window A, reasoning-off lane, Qwen3.8-27B 7/16, 2,500 draws, fresh cells, 8 per cell (Qwen P9)',
   2500,112500000),
  ('22a33c5bda01f5bcd20b42a8d7f29a0261c3e7f9bd74f30020e76a2ebf4b2bc5',
   'auto-refill: C1 base Dec 16 window A, reasoning-off lane, Qwen3.8-27B 8/16, 2,500 draws, fresh cells, 8 per cell (Qwen P9)',
   2500,112500000),
  ('ccf4ab8be737811ed98767aba22373a7e2d0b9aba82be41424868546a1999cac',
   'auto-refill: C1 base Dec 16 window A, reasoning-off lane, Qwen3.8-27B 9/16, 2,500 draws, fresh cells, 8 per cell (Qwen P9)',
   2500,112500000),
  ('fc86cadb78d3beba037a4b65e3d089ea775b715acfbe509c97c32ed40321d05f',
   'auto-refill: C1 base Dec 16 window A, reasoning-off lane, Qwen3.8-27B 10/16, 2,500 draws, fresh cells, 8 per cell (Qwen P9)',
   2500,112500000),
  ('4ec8564d2c46978eee1a3d3fba16cd992dcbe3722e744d64528149314f73004a',
   'auto-refill: C1 base Dec 16 window A, reasoning-off lane, Qwen3.8-27B 11/16, 2,500 draws, fresh cells, 8 per cell (Qwen P9)',
   2500,112500000),
  ('1d0727205ffd39fc4a21088026875d539c416cadbb792891a4813de5feb52502',
   'auto-refill: C1 base Dec 16 window A, reasoning-off lane, Qwen3.8-27B 12/16, 2,500 draws, fresh cells, 8 per cell (Qwen P9)',
   2500,112500000),
  ('de6f13d24e56927604966eda673688c7a7b7abb7be33a7b193f49032fd7d6ad4',
   'auto-refill: C1 base Dec 16 window A, reasoning-off lane, Qwen3.8-27B 13/16, 2,500 draws, fresh cells, 8 per cell (Qwen P9)',
   2500,112500000),
  ('9b9200a998f6db663ccf92a3227dafd4e26e5eab177b526fdbd5cb683a0d2bfe',
   'auto-refill: C1 base Dec 16 window A, reasoning-off lane, Qwen3.8-27B 14/16, 2,500 draws, fresh cells, 8 per cell (Qwen P9)',
   2500,112500000),
  ('f4464082eb4a5a903feb8b8102b960e5de03815509e799151226d659e52727c1',
   'auto-refill: C1 base Dec 16 window A, reasoning-off lane, Qwen3.8-27B 15/16, 2,500 draws, fresh cells, 8 per cell (Qwen P9)',
   2500,112500000),
  ('923941bdb4fec11383402825015df68a07ca85bcda037d31c81de324bdb4b8d2',
   'auto-refill: C1 base Dec 16 window A, reasoning-off lane, Qwen3.8-27B 16/16, 2,500 draws, fresh cells, 8 per cell (Qwen P9)',
   2500,112500000)
ON CONFLICT (scope_sha256) DO NOTHING;

DO $reserve_check$
BEGIN
  IF (SELECT count(*) FROM arena_ops.approved_scopes s
       WHERE s.enabled AND s.purpose LIKE 'auto-refill: C1 base Dec 16 window A, reasoning-off lane, %'
         AND (s.scope_sha256,s.slot_count,s.max_spend_microusd) IN (VALUES
         ('8c7c662d18754ac575b10c6ebf9b3ddcb2114cb7febdfb60a032022a17d1c69f',2500,112500000::bigint),
         ('7ac21983af76261332a834e004252ccbcda3992141a58af0dcc38cb9d95cf014',2500,112500000::bigint),
         ('ca111da92c50e75d04bb90c8715d04db067f5f939b294acc9bb27e7c8dfeee01',2500,112500000::bigint),
         ('8aba3bd9ee0301f7fe54bf6584670b178875d3f405ec33f9db641071efaa16fb',2500,112500000::bigint),
         ('c57669ffb7f38674e5b001295fad32b302af59f9edff613424c60de091a67199',2500,112500000::bigint),
         ('92c4eeb6c62e5f80dd48500c7ea1bce12ed30e0a4661cffc3d4ae4e8d1402ffc',2500,112500000::bigint),
         ('6cbe931465bfbe284bc758316e08dae23f8813b40b040ac3ed86bb3ff4ca91fe',2500,112500000::bigint),
         ('22a33c5bda01f5bcd20b42a8d7f29a0261c3e7f9bd74f30020e76a2ebf4b2bc5',2500,112500000::bigint),
         ('ccf4ab8be737811ed98767aba22373a7e2d0b9aba82be41424868546a1999cac',2500,112500000::bigint),
         ('fc86cadb78d3beba037a4b65e3d089ea775b715acfbe509c97c32ed40321d05f',2500,112500000::bigint),
         ('4ec8564d2c46978eee1a3d3fba16cd992dcbe3722e744d64528149314f73004a',2500,112500000::bigint),
         ('1d0727205ffd39fc4a21088026875d539c416cadbb792891a4813de5feb52502',2500,112500000::bigint),
         ('de6f13d24e56927604966eda673688c7a7b7abb7be33a7b193f49032fd7d6ad4',2500,112500000::bigint),
         ('9b9200a998f6db663ccf92a3227dafd4e26e5eab177b526fdbd5cb683a0d2bfe',2500,112500000::bigint),
         ('f4464082eb4a5a903feb8b8102b960e5de03815509e799151226d659e52727c1',2500,112500000::bigint),
         ('923941bdb4fec11383402825015df68a07ca85bcda037d31c81de324bdb4b8d2',2500,112500000::bigint)))
     <> 16 THEN
    RAISE EXCEPTION 'approved 988 windows differ';
  END IF;
END
$reserve_check$;
COMMIT;
