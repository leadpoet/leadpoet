-- Approve the rest of the P-panel open-teacher ceiling read price check: slots 2 to 79 of each of
-- the three two-arm rosters migration 929 registered, the other 39 of its 40 units for all six
-- open teachers. 234 slots and 312,000,000 micro-USD of original caps (the ranked per-run caps),
-- 405.60 USD of reward targets at 1.30x. Gavin approved about 60 USD of SN71 subnet emissions for
-- the whole read on Dec 11, evaluation only. That approval covers expected spend: the caps are the
-- ranked per-run ceilings every SN71 evaluation scope carries, and a receipt must approve its exact
-- cap sum, so the worst case here is the 405.60 USD above, not 60 USD.
-- The canaries on PH8-s40000053 settled accepted on Dec 11 at 5,000 (Qwen3.8-27B), 7,308
-- (DeepSeek-V4-Pro), 27,581 (Kimi-K3.1-Pro), 7,248 (Mistral-Large-4) and 2,596
-- (Nemotron-3.5-Super-VL) micro-USD of provider cost, 64,655 micro-USD of rewards for the five;
-- DeepSeek-V4.1-Flash was still running after 20 requests and 3,756 micro-USD. On that unit the
-- gap read's Mini earned 1,174 micro-USD against its 40-unit mean of 1,663 (1.4x), and Sonnet
-- 1,476,093 against 663,436 (0.45x), so these 234 slots are expected to settle at 1 to 4 USD of
-- rewards (1 to 3 USD of provider cost). Only the caps are a guarantee. Flash's slots are safe to
-- approve before its canary settles: the evaluation job guard (888) keeps all 78 remainder slots
-- of the Nemotron+Flash roster closed until collection_evaluation_canary_complete_v1 passes for it.
-- Each receipt is what `python -m scripts.collection_p_panel plan --stage <pair>_price_check
-- --scope remainder --receipt <file>` writes. The 760-unit `<pair>_remainder` stages stay
-- unregistered: no roster, batch, job scope or approved receipt. Opening them takes a later
-- migration sized from this price check's settled costs. Rosters, routes, caps, the evaluation-only
-- training status, the 1.30x reward rate, grading and payment are unchanged. Requires migration 929.
BEGIN;
SET LOCAL search_path=pg_catalog;
SET LOCAL lock_timeout='5s';
SET LOCAL statement_timeout='30s';

DO $approve$
BEGIN
 IF to_regclass('arena_ops.approved_scopes') IS NULL THEN
  RAISE EXCEPTION 'arena_ops.approved_scopes is missing';
 END IF;

  IF (SELECT count(*) FROM arena_ops.approved_scopes
      WHERE enabled AND (scope_sha256,slot_count,max_spend_microusd) IN (
        ('48446c2b774591463a611f8f6c0fc855cf39e0747d1458057cd17a37973f8095',2,3000000::bigint),
        ('3228f4c8552bf59e8bd4205ba7d2cc4df9e41ed0d413ffba39b0738ba7a56360',2,4000000::bigint),
        ('6d99c14bb0a0a88687d2e4cc6c3a0dacb7f44a99b892dff8f1f8a6bd5a6db6a3',2,1000000::bigint)))
     <> 3 THEN
   RAISE EXCEPTION 'migration 929 open-teacher canary scopes are missing';
  END IF;

  INSERT INTO arena_ops.approved_scopes(scope_sha256,purpose,slot_count,max_spend_microusd) VALUES
   ('0dbf60d4bfe053be3aa10c6f89db6cd9762bcf9053d612f2e9d36f8c8d57d044',
    'SN71 P-panel open-teacher ceiling price check Qwen3.8-27B+DeepSeek-V4-Pro remainder (78 slots, 39 units)',78,117000000),
   ('999036ee4022f0cad6f950406e8efdbb18d7ddbc2b5f800665485e43ce071949',
    'SN71 P-panel open-teacher ceiling price check Kimi-K3.1-Pro+Mistral-Large-4 remainder (78 slots, 39 units)',78,156000000),
   ('8f6787466560fbb79ac9f28be03c5d5f0d11e41d48666b63ffcf02d0c3a505c9',
    'SN71 P-panel open-teacher ceiling price check Nemotron-3.5-Super-VL+DeepSeek-V4.1-Flash remainder (78 slots, 39 units)',78,39000000)
  ON CONFLICT (scope_sha256) DO NOTHING;

  IF (SELECT count(*) FROM arena_ops.approved_scopes
      WHERE enabled AND (scope_sha256,slot_count,max_spend_microusd) IN (
        ('0dbf60d4bfe053be3aa10c6f89db6cd9762bcf9053d612f2e9d36f8c8d57d044',78,117000000::bigint),
        ('999036ee4022f0cad6f950406e8efdbb18d7ddbc2b5f800665485e43ce071949',78,156000000::bigint),
        ('8f6787466560fbb79ac9f28be03c5d5f0d11e41d48666b63ffcf02d0c3a505c9',78,39000000::bigint)))
     <> 3 THEN
   RAISE EXCEPTION 'approved 931 evaluation scopes differ';
  END IF;
END $approve$;
COMMIT;
