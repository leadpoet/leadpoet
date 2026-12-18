-- Reasoning-off C1 base auto-refill windows, Dec 18 part A: 40,000 fresh-cell
-- Qwen3.8-27B P9 draws, 1,800.00 USD of original caps (subnet emissions).
--
-- 16 owner opt-in auto-refill windows of 2,500 Qwen draws (P9 ordinals 33912-38911).
-- 36,026 off and 3,974 controls. Expected settled cost about 159 USD of subnet emissions.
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
  ('9fd3d903dc62bc3a7f35f4532f8af2a86deaac475bdca71501ce1e142429b217',
   'auto-refill: C1 base Dec 18 window A, reasoning-off lane, Qwen3.8-27B 1/16, 2,500 draws, fresh cells, 8 per cell (Qwen P9)',
   2500,112500000),
  ('dda3c7c2f08d3c6bbfec5f15d3496adb52afdd7e114827152b514d25eea6314b',
   'auto-refill: C1 base Dec 18 window A, reasoning-off lane, Qwen3.8-27B 2/16, 2,500 draws, fresh cells, 8 per cell (Qwen P9)',
   2500,112500000),
  ('8ffda78bfb3159969aaf104fe42283e35b5e7c8046d499f4d2e78145d4b276a4',
   'auto-refill: C1 base Dec 18 window A, reasoning-off lane, Qwen3.8-27B 3/16, 2,500 draws, fresh cells, 8 per cell (Qwen P9)',
   2500,112500000),
  ('f92420beb64cc77da0d1e0acb0a950532761dbc68f8ceef0f1340eaccaccae2f',
   'auto-refill: C1 base Dec 18 window A, reasoning-off lane, Qwen3.8-27B 4/16, 2,500 draws, fresh cells, 8 per cell (Qwen P9)',
   2500,112500000),
  ('a082110fea344020f28e2e8fe19e0ee52dfae7d2b201f46999fbaeb6e543b6a5',
   'auto-refill: C1 base Dec 18 window A, reasoning-off lane, Qwen3.8-27B 5/16, 2,500 draws, fresh cells, 8 per cell (Qwen P9)',
   2500,112500000),
  ('6affd8c529e3d77c2d94d3fbb850216aff625a37a1f23e7d28300d653dcf6959',
   'auto-refill: C1 base Dec 18 window A, reasoning-off lane, Qwen3.8-27B 6/16, 2,500 draws, fresh cells, 8 per cell (Qwen P9)',
   2500,112500000),
  ('e8de6a050d859106a1bb63639179bf4b5011a5ae1c1f4b61432f1da1f340d988',
   'auto-refill: C1 base Dec 18 window A, reasoning-off lane, Qwen3.8-27B 7/16, 2,500 draws, fresh cells, 8 per cell (Qwen P9)',
   2500,112500000),
  ('f03077208532e23615a5a6837e101d57c04650fd50204b5560caa2eb9be4a1d7',
   'auto-refill: C1 base Dec 18 window A, reasoning-off lane, Qwen3.8-27B 8/16, 2,500 draws, fresh cells, 8 per cell (Qwen P9)',
   2500,112500000),
  ('76dac53128b0d5403d9251cb41a18548b096b536f99d6631dcc58ddeb5c4174e',
   'auto-refill: C1 base Dec 18 window A, reasoning-off lane, Qwen3.8-27B 9/16, 2,500 draws, fresh cells, 8 per cell (Qwen P9)',
   2500,112500000),
  ('ed3bb64a05fdfbccddb1e123eb991926f2d03a5ef97a5712838f75ce0b1bc30c',
   'auto-refill: C1 base Dec 18 window A, reasoning-off lane, Qwen3.8-27B 10/16, 2,500 draws, fresh cells, 8 per cell (Qwen P9)',
   2500,112500000),
  ('78b806dbe1452c7192d2085b22f58222ea8f2c4ba7958c27cd09d4ed279a2b33',
   'auto-refill: C1 base Dec 18 window A, reasoning-off lane, Qwen3.8-27B 11/16, 2,500 draws, fresh cells, 8 per cell (Qwen P9)',
   2500,112500000),
  ('03a7caba8bfaebf2ef185f3e361814eb97c72af50e4ff1673a343b6fc71c72cc',
   'auto-refill: C1 base Dec 18 window A, reasoning-off lane, Qwen3.8-27B 12/16, 2,500 draws, fresh cells, 8 per cell (Qwen P9)',
   2500,112500000),
  ('ac94dc48da1e7e713e91db1ff1c7f92b3058b7f62ba2390c4a296f43f3dc0ecd',
   'auto-refill: C1 base Dec 18 window A, reasoning-off lane, Qwen3.8-27B 13/16, 2,500 draws, fresh cells, 8 per cell (Qwen P9)',
   2500,112500000),
  ('aa1c7113e467b6614ce67269d03122b936ad550bdf62d52efeafac896b9b58cc',
   'auto-refill: C1 base Dec 18 window A, reasoning-off lane, Qwen3.8-27B 14/16, 2,500 draws, fresh cells, 8 per cell (Qwen P9)',
   2500,112500000),
  ('16ba3bd507b0f3e81a3874b97fa1dcad697919a242164a1befa8291ea2dd0f72',
   'auto-refill: C1 base Dec 18 window A, reasoning-off lane, Qwen3.8-27B 15/16, 2,500 draws, fresh cells, 8 per cell (Qwen P9)',
   2500,112500000),
  ('b5241030c1a391259ea9550644a2ebb881c23a8987d75f35156709c25c9d138e',
   'auto-refill: C1 base Dec 18 window A, reasoning-off lane, Qwen3.8-27B 16/16, 2,500 draws, fresh cells, 8 per cell (Qwen P9)',
   2500,112500000)
ON CONFLICT (scope_sha256) DO NOTHING;

DO $reserve_check$
BEGIN
  IF (SELECT count(*) FROM arena_ops.approved_scopes s
       WHERE s.enabled AND s.purpose LIKE 'auto-refill: C1 base Dec 18 window A, reasoning-off lane, %'
         AND (s.scope_sha256,s.slot_count,s.max_spend_microusd) IN (VALUES
         ('9fd3d903dc62bc3a7f35f4532f8af2a86deaac475bdca71501ce1e142429b217',2500,112500000::bigint),
         ('dda3c7c2f08d3c6bbfec5f15d3496adb52afdd7e114827152b514d25eea6314b',2500,112500000::bigint),
         ('8ffda78bfb3159969aaf104fe42283e35b5e7c8046d499f4d2e78145d4b276a4',2500,112500000::bigint),
         ('f92420beb64cc77da0d1e0acb0a950532761dbc68f8ceef0f1340eaccaccae2f',2500,112500000::bigint),
         ('a082110fea344020f28e2e8fe19e0ee52dfae7d2b201f46999fbaeb6e543b6a5',2500,112500000::bigint),
         ('6affd8c529e3d77c2d94d3fbb850216aff625a37a1f23e7d28300d653dcf6959',2500,112500000::bigint),
         ('e8de6a050d859106a1bb63639179bf4b5011a5ae1c1f4b61432f1da1f340d988',2500,112500000::bigint),
         ('f03077208532e23615a5a6837e101d57c04650fd50204b5560caa2eb9be4a1d7',2500,112500000::bigint),
         ('76dac53128b0d5403d9251cb41a18548b096b536f99d6631dcc58ddeb5c4174e',2500,112500000::bigint),
         ('ed3bb64a05fdfbccddb1e123eb991926f2d03a5ef97a5712838f75ce0b1bc30c',2500,112500000::bigint),
         ('78b806dbe1452c7192d2085b22f58222ea8f2c4ba7958c27cd09d4ed279a2b33',2500,112500000::bigint),
         ('03a7caba8bfaebf2ef185f3e361814eb97c72af50e4ff1673a343b6fc71c72cc',2500,112500000::bigint),
         ('ac94dc48da1e7e713e91db1ff1c7f92b3058b7f62ba2390c4a296f43f3dc0ecd',2500,112500000::bigint),
         ('aa1c7113e467b6614ce67269d03122b936ad550bdf62d52efeafac896b9b58cc',2500,112500000::bigint),
         ('16ba3bd507b0f3e81a3874b97fa1dcad697919a242164a1befa8291ea2dd0f72',2500,112500000::bigint),
         ('b5241030c1a391259ea9550644a2ebb881c23a8987d75f35156709c25c9d138e',2500,112500000::bigint)))
     <> 16 THEN
    RAISE EXCEPTION 'approved 1014 windows differ';
  END IF;
END
$reserve_check$;
COMMIT;
