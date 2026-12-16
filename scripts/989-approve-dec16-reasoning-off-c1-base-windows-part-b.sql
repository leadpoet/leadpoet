-- Reasoning-off C1 base auto-refill windows, Dec 16 part B: 40,000 fresh-cell
-- Qwen3.8-27B P9 draws, 1,800.00 USD of original caps (subnet emissions).
--
-- 16 owner opt-in auto-refill windows of 2,500 Qwen draws (P9 ordinals 18912-23911).
-- 36,004 off and 3,996 controls. Expected settled cost about 159 USD of subnet emissions.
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
  ('71152e633a97848f61f91ed03bc2bd441d69239e8015a2e5243a5539a9f0deb3',
   'auto-refill: C1 base Dec 16 window B, reasoning-off lane, Qwen3.8-27B 1/16, 2,500 draws, fresh cells, 8 per cell (Qwen P9)',
   2500,112500000),
  ('d33681f8a4f7414cb2b9bdcd0fd19501af11b36ce2c864889d35724115e215f9',
   'auto-refill: C1 base Dec 16 window B, reasoning-off lane, Qwen3.8-27B 2/16, 2,500 draws, fresh cells, 8 per cell (Qwen P9)',
   2500,112500000),
  ('e0556fcdd05e8a7535a1d765b66e5bb699301e386dab38824446c4486546b17d',
   'auto-refill: C1 base Dec 16 window B, reasoning-off lane, Qwen3.8-27B 3/16, 2,500 draws, fresh cells, 8 per cell (Qwen P9)',
   2500,112500000),
  ('017338207a9caefb741b983d643b669c932a85a9b8a43723a370d50c036baf3b',
   'auto-refill: C1 base Dec 16 window B, reasoning-off lane, Qwen3.8-27B 4/16, 2,500 draws, fresh cells, 8 per cell (Qwen P9)',
   2500,112500000),
  ('d535b8547224fc36ada76f35e503cce74e153d7fb3f6bc2aff8ce4489510bdb3',
   'auto-refill: C1 base Dec 16 window B, reasoning-off lane, Qwen3.8-27B 5/16, 2,500 draws, fresh cells, 8 per cell (Qwen P9)',
   2500,112500000),
  ('0de20c0346dda98cc043929e6c5a675ed17f15cf35ae54a02bdf3be7e7361a8b',
   'auto-refill: C1 base Dec 16 window B, reasoning-off lane, Qwen3.8-27B 6/16, 2,500 draws, fresh cells, 8 per cell (Qwen P9)',
   2500,112500000),
  ('388a5bc69e9c729036f6652453b78487cebc33b10772e78a0c47210b7146a484',
   'auto-refill: C1 base Dec 16 window B, reasoning-off lane, Qwen3.8-27B 7/16, 2,500 draws, fresh cells, 8 per cell (Qwen P9)',
   2500,112500000),
  ('1621a05f30330eb277ff62161e6605732201155ed76ac24388bd4052cbfc7afc',
   'auto-refill: C1 base Dec 16 window B, reasoning-off lane, Qwen3.8-27B 8/16, 2,500 draws, fresh cells, 8 per cell (Qwen P9)',
   2500,112500000),
  ('21b4123afadb5fe26670f286596d936c938284c007c99cd83d4e37f98dddd65d',
   'auto-refill: C1 base Dec 16 window B, reasoning-off lane, Qwen3.8-27B 9/16, 2,500 draws, fresh cells, 8 per cell (Qwen P9)',
   2500,112500000),
  ('94c6423d46fb7b431aac76fe624e3071b3ab4d2de7cbcfad9eef48bf614c3afa',
   'auto-refill: C1 base Dec 16 window B, reasoning-off lane, Qwen3.8-27B 10/16, 2,500 draws, fresh cells, 8 per cell (Qwen P9)',
   2500,112500000),
  ('b8a85cb87d1250203c185152c6d910990e202176e34adc252e4aac6fcf8eb449',
   'auto-refill: C1 base Dec 16 window B, reasoning-off lane, Qwen3.8-27B 11/16, 2,500 draws, fresh cells, 8 per cell (Qwen P9)',
   2500,112500000),
  ('cd16d79dd2f2f32096b92241024db6c2cc2c76fc2486a3ed2effc70d6b3241de',
   'auto-refill: C1 base Dec 16 window B, reasoning-off lane, Qwen3.8-27B 12/16, 2,500 draws, fresh cells, 8 per cell (Qwen P9)',
   2500,112500000),
  ('68364406ab7f53c4d04f88f828b5761bed2347a184ab0fa921391aa32ba6fab7',
   'auto-refill: C1 base Dec 16 window B, reasoning-off lane, Qwen3.8-27B 13/16, 2,500 draws, fresh cells, 8 per cell (Qwen P9)',
   2500,112500000),
  ('4f122d9725fc6ec98ddcfbfae7b7bdd6978b648eec3cdefb14a574e67dd481e8',
   'auto-refill: C1 base Dec 16 window B, reasoning-off lane, Qwen3.8-27B 14/16, 2,500 draws, fresh cells, 8 per cell (Qwen P9)',
   2500,112500000),
  ('3dcf0f00dce58661fc8a57fc0835d0c7d0277c428d5e8e88d1ab66ae8817cef5',
   'auto-refill: C1 base Dec 16 window B, reasoning-off lane, Qwen3.8-27B 15/16, 2,500 draws, fresh cells, 8 per cell (Qwen P9)',
   2500,112500000),
  ('5e545bf567696c0a617da69ff3279d89b9d8fa70d2c3faee799b8ed44ec0f8b1',
   'auto-refill: C1 base Dec 16 window B, reasoning-off lane, Qwen3.8-27B 16/16, 2,500 draws, fresh cells, 8 per cell (Qwen P9)',
   2500,112500000)
ON CONFLICT (scope_sha256) DO NOTHING;

DO $reserve_check$
BEGIN
  IF (SELECT count(*) FROM arena_ops.approved_scopes s
       WHERE s.enabled AND s.purpose LIKE 'auto-refill: C1 base Dec 16 window B, reasoning-off lane, %'
         AND (s.scope_sha256,s.slot_count,s.max_spend_microusd) IN (VALUES
         ('71152e633a97848f61f91ed03bc2bd441d69239e8015a2e5243a5539a9f0deb3',2500,112500000::bigint),
         ('d33681f8a4f7414cb2b9bdcd0fd19501af11b36ce2c864889d35724115e215f9',2500,112500000::bigint),
         ('e0556fcdd05e8a7535a1d765b66e5bb699301e386dab38824446c4486546b17d',2500,112500000::bigint),
         ('017338207a9caefb741b983d643b669c932a85a9b8a43723a370d50c036baf3b',2500,112500000::bigint),
         ('d535b8547224fc36ada76f35e503cce74e153d7fb3f6bc2aff8ce4489510bdb3',2500,112500000::bigint),
         ('0de20c0346dda98cc043929e6c5a675ed17f15cf35ae54a02bdf3be7e7361a8b',2500,112500000::bigint),
         ('388a5bc69e9c729036f6652453b78487cebc33b10772e78a0c47210b7146a484',2500,112500000::bigint),
         ('1621a05f30330eb277ff62161e6605732201155ed76ac24388bd4052cbfc7afc',2500,112500000::bigint),
         ('21b4123afadb5fe26670f286596d936c938284c007c99cd83d4e37f98dddd65d',2500,112500000::bigint),
         ('94c6423d46fb7b431aac76fe624e3071b3ab4d2de7cbcfad9eef48bf614c3afa',2500,112500000::bigint),
         ('b8a85cb87d1250203c185152c6d910990e202176e34adc252e4aac6fcf8eb449',2500,112500000::bigint),
         ('cd16d79dd2f2f32096b92241024db6c2cc2c76fc2486a3ed2effc70d6b3241de',2500,112500000::bigint),
         ('68364406ab7f53c4d04f88f828b5761bed2347a184ab0fa921391aa32ba6fab7',2500,112500000::bigint),
         ('4f122d9725fc6ec98ddcfbfae7b7bdd6978b648eec3cdefb14a574e67dd481e8',2500,112500000::bigint),
         ('3dcf0f00dce58661fc8a57fc0835d0c7d0277c428d5e8e88d1ab66ae8817cef5',2500,112500000::bigint),
         ('5e545bf567696c0a617da69ff3279d89b9d8fa70d2c3faee799b8ed44ec0f8b1',2500,112500000::bigint)))
     <> 16 THEN
    RAISE EXCEPTION 'approved 989 windows differ';
  END IF;
END
$reserve_check$;
COMMIT;
