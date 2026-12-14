-- Reasoning-off C1 base auto-refill windows, Dec 15 part A: 20,000 fresh-cell
-- Qwen3.8-27B P9 draws, 900.00 USD of original caps (subnet emissions).
--
-- 8 owner opt-in auto-refill windows of 2,500 Qwen draws (P9 ordinals 8912-11411).
-- 17,917 off and 2,083 controls. Expected settled cost about 79 USD of subnet emissions.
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
  ('1a3d138cb242d7343594b1acc64bab98484dcf52bc4131d9505012457212c53e',
   'auto-refill: C1 base Dec 15 window A, reasoning-off lane, Qwen3.8-27B 1/8, 2,500 draws, fresh cells, 8 per cell (Qwen P9)',
   2500,112500000),
  ('135440a94d6f781a89d1c61a013caf3c6a19cf88997b6bdc57dfe7dbc4fdbad0',
   'auto-refill: C1 base Dec 15 window A, reasoning-off lane, Qwen3.8-27B 2/8, 2,500 draws, fresh cells, 8 per cell (Qwen P9)',
   2500,112500000),
  ('cf02e111d4b6feb331e9c7e29f291a738474015cc6272cb0856927f5e45bedf8',
   'auto-refill: C1 base Dec 15 window A, reasoning-off lane, Qwen3.8-27B 3/8, 2,500 draws, fresh cells, 8 per cell (Qwen P9)',
   2500,112500000),
  ('de418b6d7ea9403cec7473f6263241f33ed38347a53e9fe4c065d41b16690684',
   'auto-refill: C1 base Dec 15 window A, reasoning-off lane, Qwen3.8-27B 4/8, 2,500 draws, fresh cells, 8 per cell (Qwen P9)',
   2500,112500000),
  ('47f7ec6c91ab159090beb206c63b68bf2f729c244f96e43995f44a2d659d5521',
   'auto-refill: C1 base Dec 15 window A, reasoning-off lane, Qwen3.8-27B 5/8, 2,500 draws, fresh cells, 8 per cell (Qwen P9)',
   2500,112500000),
  ('a6a88cace92ac1c45d20ff48f2a5e60d74acac3aafc2818e51059ef2f099d60d',
   'auto-refill: C1 base Dec 15 window A, reasoning-off lane, Qwen3.8-27B 6/8, 2,500 draws, fresh cells, 8 per cell (Qwen P9)',
   2500,112500000),
  ('10c98cf98e3aff00f86a9065adf11eee3ccc22007033618e13de88153a776472',
   'auto-refill: C1 base Dec 15 window A, reasoning-off lane, Qwen3.8-27B 7/8, 2,500 draws, fresh cells, 8 per cell (Qwen P9)',
   2500,112500000),
  ('944954a0fcf4e287b2fcc76dde097cff6fa8084e552756a704538d68a019e41e',
   'auto-refill: C1 base Dec 15 window A, reasoning-off lane, Qwen3.8-27B 8/8, 2,500 draws, fresh cells, 8 per cell (Qwen P9)',
   2500,112500000)
ON CONFLICT (scope_sha256) DO NOTHING;

DO $reserve_check$
BEGIN
  IF (SELECT count(*) FROM arena_ops.approved_scopes s
       WHERE s.enabled AND s.purpose LIKE 'auto-refill: C1 base Dec 15 window A, reasoning-off lane, %'
         AND (s.scope_sha256,s.slot_count,s.max_spend_microusd) IN (VALUES
         ('1a3d138cb242d7343594b1acc64bab98484dcf52bc4131d9505012457212c53e',2500,112500000::bigint),
         ('135440a94d6f781a89d1c61a013caf3c6a19cf88997b6bdc57dfe7dbc4fdbad0',2500,112500000::bigint),
         ('cf02e111d4b6feb331e9c7e29f291a738474015cc6272cb0856927f5e45bedf8',2500,112500000::bigint),
         ('de418b6d7ea9403cec7473f6263241f33ed38347a53e9fe4c065d41b16690684',2500,112500000::bigint),
         ('47f7ec6c91ab159090beb206c63b68bf2f729c244f96e43995f44a2d659d5521',2500,112500000::bigint),
         ('a6a88cace92ac1c45d20ff48f2a5e60d74acac3aafc2818e51059ef2f099d60d',2500,112500000::bigint),
         ('10c98cf98e3aff00f86a9065adf11eee3ccc22007033618e13de88153a776472',2500,112500000::bigint),
         ('944954a0fcf4e287b2fcc76dde097cff6fa8084e552756a704538d68a019e41e',2500,112500000::bigint)))
     <> 8 THEN
    RAISE EXCEPTION 'approved 968 windows differ';
  END IF;
END
$reserve_check$;
COMMIT;
