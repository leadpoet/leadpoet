-- Reasoning-off C1 base auto-refill windows, Dec 14 part B: 19,204 fresh-cell
-- Qwen3.8-27B P8/P10 and Nemotron P7 draws, 693.94 USD of original caps (subnet emissions).
--
-- 9 owner opt-in auto-refill windows: Qwen 10,692 (P8 ordinals 4999-5423, then P10
-- 3912-4823) and Nemotron 8,512 (P7 ordinals 3094-4157). 17,239 off and 1,965 controls.
-- Expected settled cost about 62 USD of subnet emissions.
-- Owner approval: Gavin's standing approval, typed in the SUBNET desk chat on Dec 13: approve base
-- refills up to 500 USD a day of settled subnet emissions, only teacher pairs passing 20%+.
-- This refill (part A 951 + part B 952): 40,000 draws, 1,387.84 USD of original caps in all.
-- Expected settled cost at the 24-hour settled per-draw rates from collection_jobs.price_microusd
-- at 23:13Z Dec 13 (Nemotron 0.00212, Qwen 0.00410 USD): about 123 USD of subnet emissions, against
-- 250 USD for this refill and 500 USD for Dec 14 UTC (no other Dec 14 base refill so far).
-- Teacher x family rule: only pairs whose reasoning-off grade pass rate since #1861/#1864
-- (off-lane draws, graded = accepted or code_rejected), measured at 23:13Z Dec 13, is 20% or higher:
-- Nemotron P8 45.0%, Qwen P8 62.5%, Qwen P10 43.0%, Nemotron P7 20.1% (Qwen P9 36.5% ranks last
-- and is not needed for 40,000 draws). Ranked by settled cost per grade-passing draw, cheapest first,
-- in that order. Dropped: Nemotron P9 3.5% and P10 6.8% (under 20%); no Kimi; no Flash (0 jobs on
-- its cohere/fp8 route, so no Wilson bound); no DeepSeek V4 Pro (no settled draws in 24 hours);
-- no Mistral, Inkling or anthropic.
-- Draws: fresh C1 base cells only, eight per cell (repeats 8), in packs staged with
-- `prepare-v3 C1 --recommended-caps --repeats 8 --followups` (P7 ordinals 3094-3119 from the
-- Dec 13 afternoon staging, whose Nemotron slots there were never approved; P7 3120-4159,
-- P8 3912-5423 and P10 3912-4823 staged at about 23:20Z Dec 13).
-- Only the listed teacher's slots are approved; every other slot in these packs stays unfunded.
-- The teacher's standing route; the unchanged recommended per-draw cap (Nemotron 0.025 USD,
-- Qwen 0.045 USD); c1_base_reasoning_lane true. #1864 runs them reasoning off with its
-- reasoning-on control (sha256(batch:slot) mod 10 == 0).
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
  ('277a8e35b18edd4aec7e2f9a5133120616126f0af0638356e6be75696b6bb893',
   'auto-refill: C1 base Dec 14 window B, reasoning-off lane, Qwen3.8-27B 1/5, 2,138 draws, fresh cells, 8 per cell (Qwen P8 then P10, Nemotron P7)',
   2138,96210000),
  ('375a57b8487f7196514e6a8d35c11e7507495034deaf7b04b13dbfa8881ec713',
   'auto-refill: C1 base Dec 14 window B, reasoning-off lane, Nemotron 1/4, 2,128 draws, fresh cells, 8 per cell (Qwen P8 then P10, Nemotron P7)',
   2128,53200000),
  ('85728f16f69c2dae7c6d1833c6fc9e1fb1286e0b271368ef2b3f915753a7bb5c',
   'auto-refill: C1 base Dec 14 window B, reasoning-off lane, Qwen3.8-27B 2/5, 2,138 draws, fresh cells, 8 per cell (Qwen P8 then P10, Nemotron P7)',
   2138,96210000),
  ('521abab4fe62f06ac1257826a1b72a040f6be02a1a98304ad98c9afdac681c47',
   'auto-refill: C1 base Dec 14 window B, reasoning-off lane, Nemotron 2/4, 2,128 draws, fresh cells, 8 per cell (Qwen P8 then P10, Nemotron P7)',
   2128,53200000),
  ('f3fd2f6f3975daf6104df1d299ff81a07928d26528a7619418c1923d398a5736',
   'auto-refill: C1 base Dec 14 window B, reasoning-off lane, Qwen3.8-27B 3/5, 2,139 draws, fresh cells, 8 per cell (Qwen P8 then P10, Nemotron P7)',
   2139,96255000),
  ('5c445850c590fc953a842c2cb5f98ab726f683e7764c069835b108f30449ae16',
   'auto-refill: C1 base Dec 14 window B, reasoning-off lane, Nemotron 3/4, 2,128 draws, fresh cells, 8 per cell (Qwen P8 then P10, Nemotron P7)',
   2128,53200000),
  ('b692c7ef6cc18d8b14e28a47cfada7b2e7944e06ab53258a2d5f1217e48f2499',
   'auto-refill: C1 base Dec 14 window B, reasoning-off lane, Qwen3.8-27B 4/5, 2,138 draws, fresh cells, 8 per cell (Qwen P8 then P10, Nemotron P7)',
   2138,96210000),
  ('38ba27a2884dcf81f4e541db045e9c7b12eda4a2085f57ac1d541c0200ca17f0',
   'auto-refill: C1 base Dec 14 window B, reasoning-off lane, Nemotron 4/4, 2,128 draws, fresh cells, 8 per cell (Qwen P8 then P10, Nemotron P7)',
   2128,53200000),
  ('32db70ed19a16ebe4ab9906d43083319cb973cd6aec88263066c662acc71d497',
   'auto-refill: C1 base Dec 14 window B, reasoning-off lane, Qwen3.8-27B 5/5, 2,139 draws, fresh cells, 8 per cell (Qwen P8 then P10, Nemotron P7)',
   2139,96255000)
ON CONFLICT (scope_sha256) DO NOTHING;

DO $reserve_check$
BEGIN
  IF (SELECT count(*) FROM arena_ops.approved_scopes s
       WHERE s.enabled AND s.purpose LIKE 'auto-refill: C1 base Dec 14 window B, reasoning-off lane, %'
         AND (s.scope_sha256,s.slot_count,s.max_spend_microusd) IN (VALUES
         ('277a8e35b18edd4aec7e2f9a5133120616126f0af0638356e6be75696b6bb893',2138,96210000::bigint),
         ('375a57b8487f7196514e6a8d35c11e7507495034deaf7b04b13dbfa8881ec713',2128,53200000::bigint),
         ('85728f16f69c2dae7c6d1833c6fc9e1fb1286e0b271368ef2b3f915753a7bb5c',2138,96210000::bigint),
         ('521abab4fe62f06ac1257826a1b72a040f6be02a1a98304ad98c9afdac681c47',2128,53200000::bigint),
         ('f3fd2f6f3975daf6104df1d299ff81a07928d26528a7619418c1923d398a5736',2139,96255000::bigint),
         ('5c445850c590fc953a842c2cb5f98ab726f683e7764c069835b108f30449ae16',2128,53200000::bigint),
         ('b692c7ef6cc18d8b14e28a47cfada7b2e7944e06ab53258a2d5f1217e48f2499',2138,96210000::bigint),
         ('38ba27a2884dcf81f4e541db045e9c7b12eda4a2085f57ac1d541c0200ca17f0',2128,53200000::bigint),
         ('32db70ed19a16ebe4ab9906d43083319cb973cd6aec88263066c662acc71d497',2139,96255000::bigint)))
     <> 9 THEN
    RAISE EXCEPTION 'approved 952 windows differ';
  END IF;
END
$reserve_check$;
COMMIT;
