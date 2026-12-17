-- Reasoning-off C1 base auto-refill windows, Dec 17 part B: 40,000 fresh-cell
-- Qwen3.8-27B P9 draws, 1,800.00 USD of original caps (subnet emissions).
--
-- 16 owner opt-in auto-refill windows of 2,500 Qwen draws (P9 ordinals 28912-33911).
-- 36,003 off and 3,997 controls. Expected settled cost about 158 USD of subnet emissions.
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
  ('b33c283de81d0fd08a348d64b81f940a63a50a2a64d0f0e797d4368a67c23185',
   'auto-refill: C1 base Dec 17 window B, reasoning-off lane, Qwen3.8-27B 1/16, 2,500 draws, fresh cells, 8 per cell (Qwen P9)',
   2500,112500000),
  ('596b33ef82c01b086a6bb9b1daa136d96bfc5db9cee9997a30b3576efde81714',
   'auto-refill: C1 base Dec 17 window B, reasoning-off lane, Qwen3.8-27B 2/16, 2,500 draws, fresh cells, 8 per cell (Qwen P9)',
   2500,112500000),
  ('eb71c6d8299956d873486f6e44e1e52e120acb1c4d838a43fa8b065a994b0c52',
   'auto-refill: C1 base Dec 17 window B, reasoning-off lane, Qwen3.8-27B 3/16, 2,500 draws, fresh cells, 8 per cell (Qwen P9)',
   2500,112500000),
  ('d6879f18f03023852540ebbfa9f41de45a5685badfaea1650d0c1783f06252b9',
   'auto-refill: C1 base Dec 17 window B, reasoning-off lane, Qwen3.8-27B 4/16, 2,500 draws, fresh cells, 8 per cell (Qwen P9)',
   2500,112500000),
  ('96d5ab6116a20cd1c1a2ef14e9f4801ae789bc642dfdf9f5baca92ed7d245980',
   'auto-refill: C1 base Dec 17 window B, reasoning-off lane, Qwen3.8-27B 5/16, 2,500 draws, fresh cells, 8 per cell (Qwen P9)',
   2500,112500000),
  ('1a598313314c711e9fa77937405e0742e7a2709e6e8e42c3ec2a6a2d924d6512',
   'auto-refill: C1 base Dec 17 window B, reasoning-off lane, Qwen3.8-27B 6/16, 2,500 draws, fresh cells, 8 per cell (Qwen P9)',
   2500,112500000),
  ('1f57334091b8d22faf22741a5636932bdb1b161ec55c074792864b648d99346e',
   'auto-refill: C1 base Dec 17 window B, reasoning-off lane, Qwen3.8-27B 7/16, 2,500 draws, fresh cells, 8 per cell (Qwen P9)',
   2500,112500000),
  ('f8f71085a2d2ae41922e2f86e8790dc70d7d63bfa98723be2b10ed8dc49aa4cc',
   'auto-refill: C1 base Dec 17 window B, reasoning-off lane, Qwen3.8-27B 8/16, 2,500 draws, fresh cells, 8 per cell (Qwen P9)',
   2500,112500000),
  ('b7e5b666e52fcf4e4f59ab906507fbf53258ac1044d7096f8d9b0b5f918baacf',
   'auto-refill: C1 base Dec 17 window B, reasoning-off lane, Qwen3.8-27B 9/16, 2,500 draws, fresh cells, 8 per cell (Qwen P9)',
   2500,112500000),
  ('8320b06aba133149a0e3dd71e180d227aec4c8c65756f0865a79e317d795abb1',
   'auto-refill: C1 base Dec 17 window B, reasoning-off lane, Qwen3.8-27B 10/16, 2,500 draws, fresh cells, 8 per cell (Qwen P9)',
   2500,112500000),
  ('39cc5dfeb8f55d57ab21585317b3d3fe6994c1b81a71e55c170ba3e1bf305deb',
   'auto-refill: C1 base Dec 17 window B, reasoning-off lane, Qwen3.8-27B 11/16, 2,500 draws, fresh cells, 8 per cell (Qwen P9)',
   2500,112500000),
  ('c99c317a2ef6fb987f9cac7551a51a2146348f68ba685656a4369cbf523011a8',
   'auto-refill: C1 base Dec 17 window B, reasoning-off lane, Qwen3.8-27B 12/16, 2,500 draws, fresh cells, 8 per cell (Qwen P9)',
   2500,112500000),
  ('5b6ec6dcb06979529a33ec428d076bbd3bfc6b17661b71c1de5c43493bf189ab',
   'auto-refill: C1 base Dec 17 window B, reasoning-off lane, Qwen3.8-27B 13/16, 2,500 draws, fresh cells, 8 per cell (Qwen P9)',
   2500,112500000),
  ('898b89229efde46a19aa7884ecfbf87607089b3942638acf00018399ad188188',
   'auto-refill: C1 base Dec 17 window B, reasoning-off lane, Qwen3.8-27B 14/16, 2,500 draws, fresh cells, 8 per cell (Qwen P9)',
   2500,112500000),
  ('1b0129de758ed9eca0dd84441f7555e1f92e031c3706386cc90c4a4a5028d957',
   'auto-refill: C1 base Dec 17 window B, reasoning-off lane, Qwen3.8-27B 15/16, 2,500 draws, fresh cells, 8 per cell (Qwen P9)',
   2500,112500000),
  ('e46f79bcc5a9178edfc41ffbcf15b167da3783595e80225b9e2b75fd88b91ca1',
   'auto-refill: C1 base Dec 17 window B, reasoning-off lane, Qwen3.8-27B 16/16, 2,500 draws, fresh cells, 8 per cell (Qwen P9)',
   2500,112500000)
ON CONFLICT (scope_sha256) DO NOTHING;

DO $reserve_check$
BEGIN
  IF (SELECT count(*) FROM arena_ops.approved_scopes s
       WHERE s.enabled AND s.purpose LIKE 'auto-refill: C1 base Dec 17 window B, reasoning-off lane, %'
         AND (s.scope_sha256,s.slot_count,s.max_spend_microusd) IN (VALUES
         ('b33c283de81d0fd08a348d64b81f940a63a50a2a64d0f0e797d4368a67c23185',2500,112500000::bigint),
         ('596b33ef82c01b086a6bb9b1daa136d96bfc5db9cee9997a30b3576efde81714',2500,112500000::bigint),
         ('eb71c6d8299956d873486f6e44e1e52e120acb1c4d838a43fa8b065a994b0c52',2500,112500000::bigint),
         ('d6879f18f03023852540ebbfa9f41de45a5685badfaea1650d0c1783f06252b9',2500,112500000::bigint),
         ('96d5ab6116a20cd1c1a2ef14e9f4801ae789bc642dfdf9f5baca92ed7d245980',2500,112500000::bigint),
         ('1a598313314c711e9fa77937405e0742e7a2709e6e8e42c3ec2a6a2d924d6512',2500,112500000::bigint),
         ('1f57334091b8d22faf22741a5636932bdb1b161ec55c074792864b648d99346e',2500,112500000::bigint),
         ('f8f71085a2d2ae41922e2f86e8790dc70d7d63bfa98723be2b10ed8dc49aa4cc',2500,112500000::bigint),
         ('b7e5b666e52fcf4e4f59ab906507fbf53258ac1044d7096f8d9b0b5f918baacf',2500,112500000::bigint),
         ('8320b06aba133149a0e3dd71e180d227aec4c8c65756f0865a79e317d795abb1',2500,112500000::bigint),
         ('39cc5dfeb8f55d57ab21585317b3d3fe6994c1b81a71e55c170ba3e1bf305deb',2500,112500000::bigint),
         ('c99c317a2ef6fb987f9cac7551a51a2146348f68ba685656a4369cbf523011a8',2500,112500000::bigint),
         ('5b6ec6dcb06979529a33ec428d076bbd3bfc6b17661b71c1de5c43493bf189ab',2500,112500000::bigint),
         ('898b89229efde46a19aa7884ecfbf87607089b3942638acf00018399ad188188',2500,112500000::bigint),
         ('1b0129de758ed9eca0dd84441f7555e1f92e031c3706386cc90c4a4a5028d957',2500,112500000::bigint),
         ('e46f79bcc5a9178edfc41ffbcf15b167da3783595e80225b9e2b75fd88b91ca1',2500,112500000::bigint)))
     <> 16 THEN
    RAISE EXCEPTION 'approved 1001 windows differ';
  END IF;
END
$reserve_check$;
COMMIT;
