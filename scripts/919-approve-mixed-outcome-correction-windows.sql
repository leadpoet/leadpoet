-- Mixed-outcome and correction windows after the 915 and 917 supply.
--
-- Approve 11 owner opt-in auto-refill windows with 20,547 untouched, registered draws
-- (677.72 USD of original caps). Each draw was chosen from production outcomes on
-- Dec 10. A read-only arena_ops.classify_registered_draws dry run at about 18:30Z
-- classified every draw 'add'; Flash draws show 'provider_hold' during Flash cooldowns.
-- 1. 4 correction windows, 5,994 draws (239.16 USD): the second draw of a C4
--    teacher arm whose first draw failed. Cases where Inkling Mini passes some draws and
--    fails others go first, then decisions no arm has recovered, then decisions whose other
--    arm passed. Arms whose first draw passed get no repeat.
-- 2. 7 C1 base windows, 14,553 draws (438.56 USD): repeats 5-8 only for teacher cells
--    with both passes and failures in at least four graded draws, then two draws per
--    never-attempted Mistral, Nemotron or Flash cell, counting a job in any pack (C1 or C4)
--    as an attempt. Cells that pass every graded draw get no repeat.
-- Kimi K3.1 Pro is left out on cost. DeepSeek Flash draws sit in their own windows because
-- a route on provider hold makes a whole window wait; the 878 rule skips them and tries the
-- next window, and the owner registers them while Flash is available.
-- The private receipts stay with the operator (collection gateway research-receipts directory);
-- the owner registers each exact receipt with arena_ops.register_auto_refill_reserve_v1 (875).
-- The 878 rule runs correction windows first, then the others oldest first.
-- Signed caps, the epoch governor, 1.30x rewards, grading and payment are unchanged.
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
  ('339d7dc5663f519e69212522dcfaf77d05c1eb5691e1da0974d8112c972121f8',
   'auto-refill: correction window 1/4, 1,352 second draws of C4 teacher arms whose first draw failed, Inkling-mixed cases then unrecovered decisions (P7-P10, no Flash or Kimi)',
   1352,77935000),
  ('6fd173bfad8702cbe64fa758c7b5d11be5cdffb389572d28b65a481185b8baf3',
   'auto-refill: correction window 2/4, 1,351 second draws of C4 teacher arms whose first draw failed, unrecovered decisions then partner-passed ones (P7-P10, no Flash or Kimi)',
   1351,78945000),
  ('97928edfc83727a8772c0b3b148aac700c27f65ff042f5b42ee0cdcdd071c38a',
   'auto-refill: correction window 3/4, 1,646 DeepSeek Flash second draws of C4 teacher arms whose first draw failed (P7-P10), skipped while Flash is on provider hold',
   1646,41150000),
  ('b2b613c48073ea8fd4f6e028dbc13d969f64b27e165455d109791aa825800ee4',
   'auto-refill: correction window 4/4, 1,645 DeepSeek Flash second draws of C4 teacher arms whose first draw failed (P7-P10), skipped while Flash is on provider hold',
   1645,41125000),
  ('1298cd4d5c27ed59dd621fbfbde9ecb3bb8be01f66879ae294d63dd8a5ad79d0',
   'auto-refill: mixed C1 base window 1/7, 2,163 draws: repeats 5-8 of mixed-outcome teacher cells, then two per never-attempted Mistral or Nemotron cell (P7-P10)',
   2163,128815000),
  ('c41f5453062d774f82d1d01c9a447d8a4f0c7d5cec7395265ec0bc90518ec69b',
   'auto-refill: new-cell C1 base window 2/7, 2,163 draws, two per never-attempted Nemotron cell (P7-P10)',
   2163,54075000),
  ('b613e07288a6bf72cb38bccb5107a27b2af0ec342647a86fd6c8744aa5f0682b',
   'auto-refill: new-cell C1 base window 3/7, 2,163 draws, two per never-attempted Nemotron cell (P7-P10)',
   2163,54075000),
  ('ae39b6b43ef36e48b0652734e958bb58e7f158905c730f47b577d3d2691e09dd',
   'auto-refill: new-cell C1 base window 4/7, 2,163 draws, two per never-attempted Nemotron cell (P7-P10)',
   2163,54075000),
  ('a9be62df29d60be3c2a35d9439c094f5f11217f1829cbb536ad2823bdd574c69',
   'auto-refill: new-cell C1 base window 5/7, 2,159 draws, two per never-attempted Nemotron cell (P7-P10)',
   2159,53975000),
  ('271025187426bd993adc642442a1cc06595c26c47e945397f48c6c67cefb9dcc',
   'auto-refill: new-cell C1 base window 6/7, 1,871 draws, two per never-attempted DeepSeek Flash cell (P7-P10), skipped while Flash is on provider hold',
   1871,46775000),
  ('de0991a6d5c42345b181fa51e9e15cc17779322b51e6fbb7beed8c0ffd645409',
   'auto-refill: new-cell C1 base window 7/7, 1,871 draws, two per never-attempted DeepSeek Flash cell (P7-P10), skipped while Flash is on provider hold',
   1871,46775000)
ON CONFLICT (scope_sha256) DO NOTHING;

DO $reserve_check$
BEGIN
  IF (SELECT count(*) FROM arena_ops.approved_scopes s
       WHERE s.enabled AND s.purpose LIKE 'auto-refill:%'
         AND (s.scope_sha256,s.slot_count,s.max_spend_microusd) IN (VALUES
         ('339d7dc5663f519e69212522dcfaf77d05c1eb5691e1da0974d8112c972121f8',1352,77935000::bigint),
         ('6fd173bfad8702cbe64fa758c7b5d11be5cdffb389572d28b65a481185b8baf3',1351,78945000::bigint),
         ('97928edfc83727a8772c0b3b148aac700c27f65ff042f5b42ee0cdcdd071c38a',1646,41150000::bigint),
         ('b2b613c48073ea8fd4f6e028dbc13d969f64b27e165455d109791aa825800ee4',1645,41125000::bigint),
         ('1298cd4d5c27ed59dd621fbfbde9ecb3bb8be01f66879ae294d63dd8a5ad79d0',2163,128815000::bigint),
         ('c41f5453062d774f82d1d01c9a447d8a4f0c7d5cec7395265ec0bc90518ec69b',2163,54075000::bigint),
         ('b613e07288a6bf72cb38bccb5107a27b2af0ec342647a86fd6c8744aa5f0682b',2163,54075000::bigint),
         ('ae39b6b43ef36e48b0652734e958bb58e7f158905c730f47b577d3d2691e09dd',2163,54075000::bigint),
         ('a9be62df29d60be3c2a35d9439c094f5f11217f1829cbb536ad2823bdd574c69',2159,53975000::bigint),
         ('271025187426bd993adc642442a1cc06595c26c47e945397f48c6c67cefb9dcc',1871,46775000::bigint),
         ('de0991a6d5c42345b181fa51e9e15cc17779322b51e6fbb7beed8c0ffd645409',1871,46775000::bigint)))
     <> 11 THEN
    RAISE EXCEPTION 'approved 919 windows differ';
  END IF;
END
$reserve_check$;
COMMIT;
