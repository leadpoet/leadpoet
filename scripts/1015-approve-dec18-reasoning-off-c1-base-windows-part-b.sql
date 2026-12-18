-- Reasoning-off C1 base auto-refill windows, Dec 18 part B: 40,000 fresh-cell
-- Qwen3.8-27B P9 draws, 1,800.00 USD of original caps (subnet emissions).
--
-- 16 owner opt-in auto-refill windows of 2,500 Qwen draws (P9 ordinals 38912-43911).
-- 35,954 off and 4,046 controls. Expected settled cost about 159 USD of subnet emissions.
-- Owner approval: Gavin's standing approval, typed in the SUBNET desk chat on Dec 13: approve base
-- refills up to 500 USD a day of settled subnet emissions, only teacher pairs passing 20%+.
-- This refill (part A 1014 + part B 1015): 80,000 draws, 3,600.00 USD of original caps in all.
-- Expected settled cost at the 24-hour settled Qwen P9 per-draw rate from
-- collection_jobs.price_microusd to 05:11Z Dec 18 (0.003968 USD over 72,091 finished draws):
-- about 317 USD of subnet emissions (about 159 per part). No base refill has been registered on
-- Dec 18 UTC (1000/1001 were approved at 12:13Z Dec 17), so Dec 18 holds about 317 USD, under the
-- 500 USD limit.
-- Teacher x family rule: only pairs whose reasoning-off grade pass rate since #1861/#1864
-- (off-lane draws, graded = accepted or code_rejected), measured at 05:13Z Dec 18, is 20% or higher,
-- P9 and P10 only (no new P8 cells): Qwen P9 50.6%, Qwen P10 41.6%. Ranked by settled cost per
-- grade-passing draw (Qwen P9 0.0078, Qwen P10 0.0107 USD); Qwen P9 alone fills 80,000 draws.
-- Dropped: Nemotron P9 3.5% and P10 6.8% (under 20%); no Kimi; no Flash (no Flash base draw has
-- run on its current route since 15:11Z Dec 13, so no Wilson bound there); no DeepSeek V4 Pro, Mistral,
-- Inkling or anthropic.
-- Draws: fresh C1 base cells only, eight per cell (repeats 8), in packs staged at about 05:17Z
-- Dec 18 with `prepare-v3 C1 --recommended-caps --repeats 8 --followups` (P9 ordinals 33912-43911).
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
  ('db6731b75e3017379b5c316f480908adb4db090e0b5dfc9ff7b334850c27c064',
   'auto-refill: C1 base Dec 18 window B, reasoning-off lane, Qwen3.8-27B 1/16, 2,500 draws, fresh cells, 8 per cell (Qwen P9)',
   2500,112500000),
  ('8ef581b0cb0a4bb9194d6daf66ae12e79937a3e097f255196851bf9b84962085',
   'auto-refill: C1 base Dec 18 window B, reasoning-off lane, Qwen3.8-27B 2/16, 2,500 draws, fresh cells, 8 per cell (Qwen P9)',
   2500,112500000),
  ('d741ddca43976c59b3750a1e5dbb0b93f6968dab2c150823a22ebe12ad1bc564',
   'auto-refill: C1 base Dec 18 window B, reasoning-off lane, Qwen3.8-27B 3/16, 2,500 draws, fresh cells, 8 per cell (Qwen P9)',
   2500,112500000),
  ('201841668bf035b4a1f60092be812a5877f61665a7893f7066ec13c3da8642b7',
   'auto-refill: C1 base Dec 18 window B, reasoning-off lane, Qwen3.8-27B 4/16, 2,500 draws, fresh cells, 8 per cell (Qwen P9)',
   2500,112500000),
  ('40d19e9e5efebaad4997e5e201763464a54488e45c6c59519cbaa67301609f4a',
   'auto-refill: C1 base Dec 18 window B, reasoning-off lane, Qwen3.8-27B 5/16, 2,500 draws, fresh cells, 8 per cell (Qwen P9)',
   2500,112500000),
  ('131b8deceaac8d61cdef9232199a73bf1d5a6e488f94563cb14156bbebf39303',
   'auto-refill: C1 base Dec 18 window B, reasoning-off lane, Qwen3.8-27B 6/16, 2,500 draws, fresh cells, 8 per cell (Qwen P9)',
   2500,112500000),
  ('1a7216079f8750b67fb8809b0dc5e3109ab44fc882142fa39a942683abd9f968',
   'auto-refill: C1 base Dec 18 window B, reasoning-off lane, Qwen3.8-27B 7/16, 2,500 draws, fresh cells, 8 per cell (Qwen P9)',
   2500,112500000),
  ('c970103c85f2292660524e1420662de3f7fdc33e407c9aa76bb3f45d15ecef45',
   'auto-refill: C1 base Dec 18 window B, reasoning-off lane, Qwen3.8-27B 8/16, 2,500 draws, fresh cells, 8 per cell (Qwen P9)',
   2500,112500000),
  ('4e72cb3b3153957981269f3085aa28cb5c8e18e9d739f0ddb1b92df04aca82cb',
   'auto-refill: C1 base Dec 18 window B, reasoning-off lane, Qwen3.8-27B 9/16, 2,500 draws, fresh cells, 8 per cell (Qwen P9)',
   2500,112500000),
  ('d7923558fe0869e3c252c8380aed59c6c8a4fb459ad5b7fe0893d3bc36d7ff3d',
   'auto-refill: C1 base Dec 18 window B, reasoning-off lane, Qwen3.8-27B 10/16, 2,500 draws, fresh cells, 8 per cell (Qwen P9)',
   2500,112500000),
  ('dde70b41304c9066a038d5621af3d86c46e159cc798f5a430bec8b8751a0d10f',
   'auto-refill: C1 base Dec 18 window B, reasoning-off lane, Qwen3.8-27B 11/16, 2,500 draws, fresh cells, 8 per cell (Qwen P9)',
   2500,112500000),
  ('34ba23565b3dcca361ed1df5507dd79046644789ba60bca96c27b6776dc97a13',
   'auto-refill: C1 base Dec 18 window B, reasoning-off lane, Qwen3.8-27B 12/16, 2,500 draws, fresh cells, 8 per cell (Qwen P9)',
   2500,112500000),
  ('19f1703981c992cf4a54f0dcaedd77df34d01051426568bc11bff6b016c63e52',
   'auto-refill: C1 base Dec 18 window B, reasoning-off lane, Qwen3.8-27B 13/16, 2,500 draws, fresh cells, 8 per cell (Qwen P9)',
   2500,112500000),
  ('6fce854ada5bac423065a1d4da139dbff62bda08004d96575aa8a03fc04636f2',
   'auto-refill: C1 base Dec 18 window B, reasoning-off lane, Qwen3.8-27B 14/16, 2,500 draws, fresh cells, 8 per cell (Qwen P9)',
   2500,112500000),
  ('f181aedbee12a147accca59125e45c757f076cef91c0feb22f0d63794e48927a',
   'auto-refill: C1 base Dec 18 window B, reasoning-off lane, Qwen3.8-27B 15/16, 2,500 draws, fresh cells, 8 per cell (Qwen P9)',
   2500,112500000),
  ('04825924eec8339b23a4eb08471c2469b0305e90d75c44e01971ee58d9deb512',
   'auto-refill: C1 base Dec 18 window B, reasoning-off lane, Qwen3.8-27B 16/16, 2,500 draws, fresh cells, 8 per cell (Qwen P9)',
   2500,112500000)
ON CONFLICT (scope_sha256) DO NOTHING;

DO $reserve_check$
BEGIN
  IF (SELECT count(*) FROM arena_ops.approved_scopes s
       WHERE s.enabled AND s.purpose LIKE 'auto-refill: C1 base Dec 18 window B, reasoning-off lane, %'
         AND (s.scope_sha256,s.slot_count,s.max_spend_microusd) IN (VALUES
         ('db6731b75e3017379b5c316f480908adb4db090e0b5dfc9ff7b334850c27c064',2500,112500000::bigint),
         ('8ef581b0cb0a4bb9194d6daf66ae12e79937a3e097f255196851bf9b84962085',2500,112500000::bigint),
         ('d741ddca43976c59b3750a1e5dbb0b93f6968dab2c150823a22ebe12ad1bc564',2500,112500000::bigint),
         ('201841668bf035b4a1f60092be812a5877f61665a7893f7066ec13c3da8642b7',2500,112500000::bigint),
         ('40d19e9e5efebaad4997e5e201763464a54488e45c6c59519cbaa67301609f4a',2500,112500000::bigint),
         ('131b8deceaac8d61cdef9232199a73bf1d5a6e488f94563cb14156bbebf39303',2500,112500000::bigint),
         ('1a7216079f8750b67fb8809b0dc5e3109ab44fc882142fa39a942683abd9f968',2500,112500000::bigint),
         ('c970103c85f2292660524e1420662de3f7fdc33e407c9aa76bb3f45d15ecef45',2500,112500000::bigint),
         ('4e72cb3b3153957981269f3085aa28cb5c8e18e9d739f0ddb1b92df04aca82cb',2500,112500000::bigint),
         ('d7923558fe0869e3c252c8380aed59c6c8a4fb459ad5b7fe0893d3bc36d7ff3d',2500,112500000::bigint),
         ('dde70b41304c9066a038d5621af3d86c46e159cc798f5a430bec8b8751a0d10f',2500,112500000::bigint),
         ('34ba23565b3dcca361ed1df5507dd79046644789ba60bca96c27b6776dc97a13',2500,112500000::bigint),
         ('19f1703981c992cf4a54f0dcaedd77df34d01051426568bc11bff6b016c63e52',2500,112500000::bigint),
         ('6fce854ada5bac423065a1d4da139dbff62bda08004d96575aa8a03fc04636f2',2500,112500000::bigint),
         ('f181aedbee12a147accca59125e45c757f076cef91c0feb22f0d63794e48927a',2500,112500000::bigint),
         ('04825924eec8339b23a4eb08471c2469b0305e90d75c44e01971ee58d9deb512',2500,112500000::bigint)))
     <> 16 THEN
    RAISE EXCEPTION 'approved 1015 windows differ';
  END IF;
END
$reserve_check$;
COMMIT;
