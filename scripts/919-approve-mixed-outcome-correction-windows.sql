-- Mixed-outcome and correction windows after the 915 and 917 supply.
--
-- Approve 11 owner opt-in auto-refill windows with 22,174 untouched, registered draws
-- (750.36 USD of original caps). Each draw was chosen from production outcomes on
-- Dec 10 and classified 'add' (Flash: 'provider_hold' only) by a read-only
-- arena_ops.classify_registered_draws dry run.
-- 1. 4 correction windows, 5,739 draws (231.62 USD): the second draw of a C4
--    teacher arm whose first draw failed. Cases where Inkling Mini passes some draws and
--    fails others go first, then decisions no arm has recovered, then decisions whose other
--    arm passed. Arms whose first draw passed get no repeat.
-- 2. 7 C1 base windows, 16,435 draws (518.74 USD): repeats 5-8 only for teacher cells
--    with both passes and failures in at least four graded draws, then two draws per
--    never-attempted Mistral, Nemotron or Flash cell. Cells that pass every draw get nothing.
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
  ('959b5a1498be5329faca29923c03c9db8fcc27e4718969ba07abaa5b875e576f',
   'auto-refill: correction window 1/4, 1,330 second draws of C4 teacher arms whose first draw failed, Inkling-mixed cases then unrecovered decisions (P7-P10, no Flash or Kimi)',
   1330,76805000),
  ('1060f5201b3dc694e971e1b66572e0fcbc8b379ca4a8b005dcc7e9ce2eee5299',
   'auto-refill: correction window 2/4, 1,330 second draws of C4 teacher arms whose first draw failed, unrecovered decisions then partner-passed ones (P7-P10, no Flash or Kimi)',
   1330,77840000),
  ('590fcb2a9123b410abc81a0eaa9b1ea46a3ef5d7cc761856a2cf3b784ea21f38',
   'auto-refill: correction window 3/4, 1,540 DeepSeek Flash second draws of C4 teacher arms whose first draw failed (P7-P10), skipped while Flash is on provider hold',
   1540,38500000),
  ('8fb5899f78715cccd677f250cfd2db2f1cda62d9cf6807b5128980bc7c37790d',
   'auto-refill: correction window 4/4, 1,539 DeepSeek Flash second draws of C4 teacher arms whose first draw failed (P7-P10), skipped while Flash is on provider hold',
   1539,38475000),
  ('89b6d80bb1ace8ddbf2ee6c30a92d81a0a435622d8f158a6cdaae85ef45dcca4',
   'auto-refill: mixed C1 base window 1/7, 2,399 draws: repeats 5-8 of mixed-outcome teacher cells, then two per never-attempted Mistral cell (P7-P10)',
   2399,153755000),
  ('061e2685f9046904f5cf2cd81263d36c443cd3e4656ac45578b15fbb39b4f8b3',
   'auto-refill: new-cell C1 base window 2/7, 2,399 draws, two per never-attempted Mistral or Nemotron cell (P7-P10)',
   2399,74055000),
  ('2f1a95a59fdc617c4fb532af589a3c8109a3940367e1aa843cc6259b3dec3015',
   'auto-refill: new-cell C1 base window 3/7, 2,399 draws, two per never-attempted Nemotron cell (P7-P10)',
   2399,59975000),
  ('c0f241a57ad5d2a2314a17c9625e1e54aab433470a0fd47fece84b471429ace1',
   'auto-refill: new-cell C1 base window 4/7, 2,396 draws, two per never-attempted Nemotron cell (P7-P10)',
   2396,59900000),
  ('6eb540cca109c4def7d19087517e3177df8c2c77154b26cbe06751ba4c4b4ab3',
   'auto-refill: new-cell C1 base window 5/7, 2,281 draws, two per never-attempted DeepSeek Flash cell (P7-P10), skipped while Flash is on provider hold',
   2281,57025000),
  ('9fdbaeb8a65b2f6f3c35ffb92c2d21645c8af52f0cb4cbc7cc0838fb1d6cfc09',
   'auto-refill: new-cell C1 base window 6/7, 2,281 draws, two per never-attempted DeepSeek Flash cell (P7-P10), skipped while Flash is on provider hold',
   2281,57025000),
  ('7f56d0440bb7f6e817c112ed374c43ec21b6d14f1ccd1c1a9f737119d7180b09',
   'auto-refill: new-cell C1 base window 7/7, 2,280 draws, two per never-attempted DeepSeek Flash cell (P7-P10), skipped while Flash is on provider hold',
   2280,57000000)
ON CONFLICT (scope_sha256) DO NOTHING;

DO $reserve_check$
BEGIN
  IF (SELECT count(*) FROM arena_ops.approved_scopes s
       WHERE s.enabled AND s.purpose LIKE 'auto-refill:%'
         AND (s.scope_sha256,s.slot_count,s.max_spend_microusd) IN (VALUES
         ('959b5a1498be5329faca29923c03c9db8fcc27e4718969ba07abaa5b875e576f',1330,76805000::bigint),
         ('1060f5201b3dc694e971e1b66572e0fcbc8b379ca4a8b005dcc7e9ce2eee5299',1330,77840000::bigint),
         ('590fcb2a9123b410abc81a0eaa9b1ea46a3ef5d7cc761856a2cf3b784ea21f38',1540,38500000::bigint),
         ('8fb5899f78715cccd677f250cfd2db2f1cda62d9cf6807b5128980bc7c37790d',1539,38475000::bigint),
         ('89b6d80bb1ace8ddbf2ee6c30a92d81a0a435622d8f158a6cdaae85ef45dcca4',2399,153755000::bigint),
         ('061e2685f9046904f5cf2cd81263d36c443cd3e4656ac45578b15fbb39b4f8b3',2399,74055000::bigint),
         ('2f1a95a59fdc617c4fb532af589a3c8109a3940367e1aa843cc6259b3dec3015',2399,59975000::bigint),
         ('c0f241a57ad5d2a2314a17c9625e1e54aab433470a0fd47fece84b471429ace1',2396,59900000::bigint),
         ('6eb540cca109c4def7d19087517e3177df8c2c77154b26cbe06751ba4c4b4ab3',2281,57025000::bigint),
         ('9fdbaeb8a65b2f6f3c35ffb92c2d21645c8af52f0cb4cbc7cc0838fb1d6cfc09',2281,57025000::bigint),
         ('7f56d0440bb7f6e817c112ed374c43ec21b6d14f1ccd1c1a9f737119d7180b09',2280,57000000::bigint)))
     <> 11 THEN
    RAISE EXCEPTION 'approved 919 windows differ';
  END IF;
END
$reserve_check$;
COMMIT;
