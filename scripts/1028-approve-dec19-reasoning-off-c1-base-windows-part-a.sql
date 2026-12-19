-- Reasoning-off C1 base auto-refill windows, Dec 19 part A: 40,000 fresh-cell
-- Qwen3.8-27B P9 draws, 1,800.00 USD of original caps (subnet emissions).
--
-- 16 owner opt-in auto-refill windows of 2,500 Qwen draws (P9 ordinals 43912-48911).
-- 35,943 off and 4,057 controls. Expected settled cost about 158 USD of subnet emissions.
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
  ('ca32ca41414ccb8fb69219618c083efce461b11c0aeb7b87c6dde35bab5d6170',
   'auto-refill: C1 base Dec 19 window A, reasoning-off lane, Qwen3.8-27B 1/16, 2,500 draws, fresh cells, 8 per cell (Qwen P9)',
   2500,112500000),
  ('7fc36e0af65cdd3752d1d83e2dc991276b4e91fd7728641601fd99ef5a9a792e',
   'auto-refill: C1 base Dec 19 window A, reasoning-off lane, Qwen3.8-27B 2/16, 2,500 draws, fresh cells, 8 per cell (Qwen P9)',
   2500,112500000),
  ('10669ef73a182f389c6de5f481f65b989bc0b5140c4e3f8e210e87872bcb444f',
   'auto-refill: C1 base Dec 19 window A, reasoning-off lane, Qwen3.8-27B 3/16, 2,500 draws, fresh cells, 8 per cell (Qwen P9)',
   2500,112500000),
  ('a7e7c3d858ae3058e5e20530422c9af98f2ae1c7cb3ab66271cd2553b67a909f',
   'auto-refill: C1 base Dec 19 window A, reasoning-off lane, Qwen3.8-27B 4/16, 2,500 draws, fresh cells, 8 per cell (Qwen P9)',
   2500,112500000),
  ('770e5b411d888419a76120ee392c917088d05ce443f3e259d57424d9520b206d',
   'auto-refill: C1 base Dec 19 window A, reasoning-off lane, Qwen3.8-27B 5/16, 2,500 draws, fresh cells, 8 per cell (Qwen P9)',
   2500,112500000),
  ('201fd43cb621ec9192c72dee5f0440df2e598e0ef45213b3beabb5d442de9548',
   'auto-refill: C1 base Dec 19 window A, reasoning-off lane, Qwen3.8-27B 6/16, 2,500 draws, fresh cells, 8 per cell (Qwen P9)',
   2500,112500000),
  ('5d3f31106bb5f7a52accc8e5192b8bff40c303793cfbb6bd5307d0179b95684a',
   'auto-refill: C1 base Dec 19 window A, reasoning-off lane, Qwen3.8-27B 7/16, 2,500 draws, fresh cells, 8 per cell (Qwen P9)',
   2500,112500000),
  ('a2f0ebab3635200b0dc5bedbed58d661271addd3cd9f8753483ab57c29e157f4',
   'auto-refill: C1 base Dec 19 window A, reasoning-off lane, Qwen3.8-27B 8/16, 2,500 draws, fresh cells, 8 per cell (Qwen P9)',
   2500,112500000),
  ('de220c1ee8ffa043ea1ca1106168ff4e4f2801da13741de3395f2a2ca147360b',
   'auto-refill: C1 base Dec 19 window A, reasoning-off lane, Qwen3.8-27B 9/16, 2,500 draws, fresh cells, 8 per cell (Qwen P9)',
   2500,112500000),
  ('4bdef63cd530597f514cd25fbaadb43d8860f9036f77f6201e613985b2ef4985',
   'auto-refill: C1 base Dec 19 window A, reasoning-off lane, Qwen3.8-27B 10/16, 2,500 draws, fresh cells, 8 per cell (Qwen P9)',
   2500,112500000),
  ('4f7d5e2e829988fb59fd3e664a3c3388c81e42c4690d239dec8eaa4fc184365b',
   'auto-refill: C1 base Dec 19 window A, reasoning-off lane, Qwen3.8-27B 11/16, 2,500 draws, fresh cells, 8 per cell (Qwen P9)',
   2500,112500000),
  ('957052d125d1a9c9fe5f53cfb86b4508ebcd5438f7b8a8bafd26dfc8c12e56ec',
   'auto-refill: C1 base Dec 19 window A, reasoning-off lane, Qwen3.8-27B 12/16, 2,500 draws, fresh cells, 8 per cell (Qwen P9)',
   2500,112500000),
  ('6bbff5cdb54b4b53f7ac686c899f2d0bb4c326676821be9b76eec09bc3253724',
   'auto-refill: C1 base Dec 19 window A, reasoning-off lane, Qwen3.8-27B 13/16, 2,500 draws, fresh cells, 8 per cell (Qwen P9)',
   2500,112500000),
  ('1edd815b654693fc502bfe4baf58be4655948d4317c4ba79a7cbfb6fc4ebd857',
   'auto-refill: C1 base Dec 19 window A, reasoning-off lane, Qwen3.8-27B 14/16, 2,500 draws, fresh cells, 8 per cell (Qwen P9)',
   2500,112500000),
  ('e382565282c8ad907e6471f80a7a499325a2394d79104f60bae99944df0019fb',
   'auto-refill: C1 base Dec 19 window A, reasoning-off lane, Qwen3.8-27B 15/16, 2,500 draws, fresh cells, 8 per cell (Qwen P9)',
   2500,112500000),
  ('7828e4565dce6e0cf77f075f2980386e01e946697faacb9a8a78858ae82eae19',
   'auto-refill: C1 base Dec 19 window A, reasoning-off lane, Qwen3.8-27B 16/16, 2,500 draws, fresh cells, 8 per cell (Qwen P9)',
   2500,112500000)
ON CONFLICT (scope_sha256) DO NOTHING;

DO $reserve_check$
BEGIN
  IF (SELECT count(*) FROM arena_ops.approved_scopes s
       WHERE s.enabled AND s.purpose LIKE 'auto-refill: C1 base Dec 19 window A, reasoning-off lane, %'
         AND (s.scope_sha256,s.slot_count,s.max_spend_microusd) IN (VALUES
         ('ca32ca41414ccb8fb69219618c083efce461b11c0aeb7b87c6dde35bab5d6170',2500,112500000::bigint),
         ('7fc36e0af65cdd3752d1d83e2dc991276b4e91fd7728641601fd99ef5a9a792e',2500,112500000::bigint),
         ('10669ef73a182f389c6de5f481f65b989bc0b5140c4e3f8e210e87872bcb444f',2500,112500000::bigint),
         ('a7e7c3d858ae3058e5e20530422c9af98f2ae1c7cb3ab66271cd2553b67a909f',2500,112500000::bigint),
         ('770e5b411d888419a76120ee392c917088d05ce443f3e259d57424d9520b206d',2500,112500000::bigint),
         ('201fd43cb621ec9192c72dee5f0440df2e598e0ef45213b3beabb5d442de9548',2500,112500000::bigint),
         ('5d3f31106bb5f7a52accc8e5192b8bff40c303793cfbb6bd5307d0179b95684a',2500,112500000::bigint),
         ('a2f0ebab3635200b0dc5bedbed58d661271addd3cd9f8753483ab57c29e157f4',2500,112500000::bigint),
         ('de220c1ee8ffa043ea1ca1106168ff4e4f2801da13741de3395f2a2ca147360b',2500,112500000::bigint),
         ('4bdef63cd530597f514cd25fbaadb43d8860f9036f77f6201e613985b2ef4985',2500,112500000::bigint),
         ('4f7d5e2e829988fb59fd3e664a3c3388c81e42c4690d239dec8eaa4fc184365b',2500,112500000::bigint),
         ('957052d125d1a9c9fe5f53cfb86b4508ebcd5438f7b8a8bafd26dfc8c12e56ec',2500,112500000::bigint),
         ('6bbff5cdb54b4b53f7ac686c899f2d0bb4c326676821be9b76eec09bc3253724',2500,112500000::bigint),
         ('1edd815b654693fc502bfe4baf58be4655948d4317c4ba79a7cbfb6fc4ebd857',2500,112500000::bigint),
         ('e382565282c8ad907e6471f80a7a499325a2394d79104f60bae99944df0019fb',2500,112500000::bigint),
         ('7828e4565dce6e0cf77f075f2980386e01e946697faacb9a8a78858ae82eae19',2500,112500000::bigint)))
     <> 16 THEN
    RAISE EXCEPTION 'approved 1028 windows differ';
  END IF;
END
$reserve_check$;
COMMIT;
