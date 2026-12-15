-- Approve the rest of migration 963's eight single-model open-teacher rosters: DeepSeek-V4-Pro
-- reasoning-off (roster A, deepinfra/fp8) contact-P10 and contact-P9 slots 2-199 (198 slots each),
-- and DeepSeek-V4.1-Flash-1214 (cloudflare) slots 1-199 (199 slots each) of contact-P10, contact-P9
-- and heldout-P8 (action protocol v2), reasoning off (effort none) and provider default. Evaluation
-- only; outputs never enter a training store.
--
-- One receipt per roster, each what `python -m scripts.collection_p_panel plan --stage <stage>
-- --scope slots:<first>-<end>` writes. The canaries 963 approved (Pro slots 0-1, Flash slot 0) settled
-- clean with reasoning off verified. A Flash receipt starts at slot 1 because the canary gate checks
-- slots 0 and 1. Approving spends nothing: the SUBNET desk selects one receipt only when settled
-- charges, plus the projections of receipts selected and not yet settled, plus this receipt's
-- projection stay within the bound (Poet-26B docs/component-gap-read.md, open-teacher read): $40 of
-- settled charges for wave 1 (roster A, shared with the later Kimi roster) and $10 for Flash 1214.
-- Canary settled cost a run: Pro about $0.0048, Flash effort none $0.0005-0.0009, Flash provider
-- default $0.0013-0.0014, so the whole set projects near $3.3 of charges.
--
-- The slot caps are the rosters' own, 150,000 micro-USD per slot: 1,590 slots and 238,500,000
-- micro-USD of original caps. No roster, route, cap, grading, reward rate, weight, scoring, emission
-- or payment changes. Requires 963.
BEGIN;
SET LOCAL search_path=pg_catalog;
SET LOCAL lock_timeout='5s';
SET LOCAL statement_timeout='60s';

DO $approve$
BEGIN
 IF to_regclass('arena_ops.approved_scopes') IS NULL THEN
  RAISE EXCEPTION 'migration 964 requires the queue priority operator';
 END IF;
 IF (SELECT count(*) FROM public.collection_evaluation_rosters WHERE batch_id IN ('pool-0803305b905b50467545a533fd16a8888ecf1704c8222f36fd17a2d4ad5af04c','pool-286a0c0c2c50fbee13453a1e9fd704ba15b1c6446bef6776d8a157e31449e6e3','pool-f89710c941b7aa5523ffd82b3d1aacba1a37c36b397ba88dc356e844d8bfd984','pool-bfd9b2f568f7139d212cd1ece698d3fe3710037403e85a062162bb438665817d','pool-02abe1e56c7ad504e72231c199a5f3985f59c6e046d660d5493d5269a542b5d1','pool-8f887f6bc2387430a199412479199e39e05f3e649e55b6855cdb997591b03e23','pool-60822a4659eb71458041003014fab8b6358e8d86b14b973c1b5287971e23abc9','pool-dc4100cc5313f762ab3ee4708570200c298ef99416b5d69779b91714edc39e91')) <> 8
 THEN RAISE EXCEPTION 'migration 964 requires migration 963'; END IF;

 INSERT INTO arena_ops.approved_scopes(scope_sha256,purpose,slot_count,max_spend_microusd) VALUES
  ('b67dfb90d3fd1ea6a638dda7a961c34e803157155e35908c2ca473769caaa9dd',
   'SN71 P-panel DeepSeek-V4-Pro reasoning-off contact-P10 slots 2-199, evaluation only (198 slots, PC10-s40000002 to PC10-s40000199)',198,29700000),
  ('20d05702deafe44b22970f3b69d68679fbb0f7944e4780b3ba69b7df5befb2b8',
   'SN71 P-panel DeepSeek-V4-Pro reasoning-off contact-P9 slots 2-199, evaluation only (198 slots, PC9-s40000002 to PC9-s40000199)',198,29700000),
  ('a2dc4779e9a4a868a837698aa2fd259ee031cacf346f9c356544b88a6c8bb99e',
   'SN71 P-panel DeepSeek-V4.1-Flash-1214 reasoning-off (effort none) contact-P10 slots 1-199, evaluation only (199 slots, PC10-s40000001 to PC10-s40000199)',199,29850000),
  ('070c0a29113a43a4dfdf2abbe69a02725d7e0e2f7bd5c214266f764d97ffa2bc',
   'SN71 P-panel DeepSeek-V4.1-Flash-1214 reasoning-off (effort none) contact-P9 slots 1-199, evaluation only (199 slots, PC9-s40000001 to PC9-s40000199)',199,29850000),
  ('6558fcb4d7271cdefe329fe668f2554a22938c38cef398143c651390bb622037',
   'SN71 P-panel DeepSeek-V4.1-Flash-1214 reasoning-off (effort none) heldout-P8 (action protocol v2) slots 1-199, evaluation only (199 slots, PH8-s40000001 to PH8-s40000199)',199,29850000),
  ('9bef6abae102fbc70532006515e59122a32a043c68f05e8748de2be09d304483',
   'SN71 P-panel DeepSeek-V4.1-Flash-1214 provider-default contact-P10 slots 1-199, evaluation only (199 slots, PC10-s40000001 to PC10-s40000199)',199,29850000),
  ('14956ea95d855f129b0a26f582697ffa6e781d9c5d098572c955d501d141be18',
   'SN71 P-panel DeepSeek-V4.1-Flash-1214 provider-default contact-P9 slots 1-199, evaluation only (199 slots, PC9-s40000001 to PC9-s40000199)',199,29850000),
  ('05d9e5bc2d1a39a2b7042ebce776cf130fae936cf65966f6a827bdafe6d25171',
   'SN71 P-panel DeepSeek-V4.1-Flash-1214 provider-default heldout-P8 (action protocol v2) slots 1-199, evaluation only (199 slots, PH8-s40000001 to PH8-s40000199)',199,29850000)
 ON CONFLICT (scope_sha256) DO NOTHING;

 IF (SELECT count(*) FROM arena_ops.approved_scopes
     WHERE enabled AND (scope_sha256,slot_count,max_spend_microusd) IN (
       ('b67dfb90d3fd1ea6a638dda7a961c34e803157155e35908c2ca473769caaa9dd',198,29700000::bigint),
       ('20d05702deafe44b22970f3b69d68679fbb0f7944e4780b3ba69b7df5befb2b8',198,29700000::bigint),
       ('a2dc4779e9a4a868a837698aa2fd259ee031cacf346f9c356544b88a6c8bb99e',199,29850000::bigint),
       ('070c0a29113a43a4dfdf2abbe69a02725d7e0e2f7bd5c214266f764d97ffa2bc',199,29850000::bigint),
       ('6558fcb4d7271cdefe329fe668f2554a22938c38cef398143c651390bb622037',199,29850000::bigint),
       ('9bef6abae102fbc70532006515e59122a32a043c68f05e8748de2be09d304483',199,29850000::bigint),
       ('14956ea95d855f129b0a26f582697ffa6e781d9c5d098572c955d501d141be18',199,29850000::bigint),
       ('05d9e5bc2d1a39a2b7042ebce776cf130fae936cf65966f6a827bdafe6d25171',199,29850000::bigint)))
    <> 8 THEN
  RAISE EXCEPTION 'approved 964 evaluation scopes differ';
 END IF;
END $approve$;
COMMIT;
