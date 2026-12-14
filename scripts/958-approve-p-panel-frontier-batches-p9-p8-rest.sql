-- Approve the rest of the frontier arm's batches: contact-P9 and heldout-P8 batches 2 to 4 (slots
-- 52-199, PC9-s40000052 to PC9-s40000199 and PH8-s40000052 to PH8-s40000199), each for Claude Opus 5.5
-- (migration 953 rosters) and for GPT-6.2 Sol on the same units (migration 954 rosters). Evaluation
-- only; outputs never enter a training store. SAFETY RETENTION IS IN EFFECT on every Sol job, under
-- 954's named exception.
--
-- Poet-26B docs/component-gap-read.md, "Opus 5.5 and Sol arms" (amended by Poet PR 569): batches of
-- 50 units, the same units for both models, in the order contact-P10, contact-P9, heldout-P8. Each
-- receipt is one batch for one model, and approving it spends nothing: the SUBNET desk selects a
-- receipt only when settled frontier spend plus that batch's projection, and the projections of every
-- batch already selected and not yet settled, stays within $63.08 of settled provider charges ($82 of
-- SN71 subnet emissions at 1.30x). The whole arm projects above the bound (Opus about $0.077, $0.078
-- and $0.104 a run on contact-P10, contact-P9 and heldout-P8), so the last heldout-P8 receipts are
-- expected to stay unselected; an unselected receipt stays unissued, and the read reports the units
-- that ran.
--
-- The slot caps are the rosters' own, 500,000 micro-USD per Opus slot and 300,000 per Sol slot. Each
-- receipt is what `python -m scripts.collection_p_panel plan --stage <stage> --scope
-- slots:<first>-<end>` writes. No roster, route, cap, grading, reward rate, weight, scoring, emission
-- or payment changes. Requires 953 and 954.
BEGIN;
SET LOCAL search_path=pg_catalog;
SET LOCAL lock_timeout='5s';
SET LOCAL statement_timeout='60s';

DO $approve$
BEGIN
 IF to_regclass('arena_ops.approved_scopes') IS NULL THEN
  RAISE EXCEPTION 'migration 958 requires the queue priority operator';
 END IF;
 IF (SELECT count(*) FROM public.collection_evaluation_rosters WHERE batch_id IN ('pool-ccaa8ebf8a38a0b23f05eb02a6022f79de987bb033693da35bbd75ee5ddf8ca8','pool-e263ab42a8c936d5b581ebc73f67d91dcc6fcfbe2adac1ec0d0232b23624683a','pool-f00e2fa7009f4cad753c9c3bf0b885f7c0e5ee04e537ae59bbb92e81387ccab8','pool-f9dd28043f3c83148989514df24fc07d75fbe0d34fe7ac1de3782b454042f581')) <> 4
 THEN RAISE EXCEPTION 'migration 958 requires migrations 953 and 954'; END IF;

 INSERT INTO arena_ops.approved_scopes(scope_sha256,purpose,slot_count,max_spend_microusd) VALUES
  ('34c5352d606156c3d8afbd70e2b278bcb6f17d4ed5ecae55b6ac244016ff9310',
   'SN71 P-panel Opus-5.5 contact-P9 slots 52-101, evaluation only (50 slots, PC9-s40000052 to PC9-s40000101)',50,25000000),
  ('d1468ac11fc6adeef91ff667c4adcd3f0ed378556adf1c78c6b01fb392171167',
   'SN71 P-panel GPT-6.2-Sol contact-P9 slots 52-101, safety retention in effect, synthetic inputs, evaluation only (50 slots, PC9-s40000052 to PC9-s40000101)',50,15000000),
  ('2528a237c0d877b4becfd96048fd5d954ed37755069dcb21b89ed91a49b937c9',
   'SN71 P-panel Opus-5.5 contact-P9 slots 102-151, evaluation only (50 slots, PC9-s40000102 to PC9-s40000151)',50,25000000),
  ('ddf1d8976f90f5f0ee617c2dd076f366c36dbdd5cbe42299ae83a720114f25cd',
   'SN71 P-panel GPT-6.2-Sol contact-P9 slots 102-151, safety retention in effect, synthetic inputs, evaluation only (50 slots, PC9-s40000102 to PC9-s40000151)',50,15000000),
  ('fe7a07ef951783bcc0b096187e382310f568f2c15027f971cfd610d73bf3212b',
   'SN71 P-panel Opus-5.5 contact-P9 slots 152-199, evaluation only (48 slots, PC9-s40000152 to PC9-s40000199)',48,24000000),
  ('23dabb0978176d441976e429c688fc554034e5205928095b610dcba9309e0939',
   'SN71 P-panel GPT-6.2-Sol contact-P9 slots 152-199, safety retention in effect, synthetic inputs, evaluation only (48 slots, PC9-s40000152 to PC9-s40000199)',48,14400000),
  ('9cc3d7bf47680df7ab2d51205290c433d3e1425ce39227d4f625cdc797a9303b',
   'SN71 P-panel Opus-5.5 heldout-P8 (action protocol v2) slots 52-101, evaluation only (50 slots, PH8-s40000052 to PH8-s40000101)',50,25000000),
  ('7dd1d25689b55b10f6b799508ecaeb23f5e6b107c3dc37fd58b0e8fef9877ad5',
   'SN71 P-panel GPT-6.2-Sol heldout-P8 (action protocol v2) slots 52-101, safety retention in effect, synthetic inputs, evaluation only (50 slots, PH8-s40000052 to PH8-s40000101)',50,15000000),
  ('826ccf1abf777814369c20e28214bf1b5fc3b5f70b2f4c9dfb619d578ada5d52',
   'SN71 P-panel Opus-5.5 heldout-P8 (action protocol v2) slots 102-151, evaluation only (50 slots, PH8-s40000102 to PH8-s40000151)',50,25000000),
  ('06b93d5eba23ed3427bf63f6d6f85dc06c93bc80ac2b43900e187c9be539f4d5',
   'SN71 P-panel GPT-6.2-Sol heldout-P8 (action protocol v2) slots 102-151, safety retention in effect, synthetic inputs, evaluation only (50 slots, PH8-s40000102 to PH8-s40000151)',50,15000000),
  ('f0ebae5dee81048a9980da56940ced1d2a4e7010bab1c457df801bb67eb8995f',
   'SN71 P-panel Opus-5.5 heldout-P8 (action protocol v2) slots 152-199, evaluation only (48 slots, PH8-s40000152 to PH8-s40000199)',48,24000000),
  ('221abeb5bb09c0b7405892621759a2beccdbd5f934773988d9dd10bcc79c3671',
   'SN71 P-panel GPT-6.2-Sol heldout-P8 (action protocol v2) slots 152-199, safety retention in effect, synthetic inputs, evaluation only (48 slots, PH8-s40000152 to PH8-s40000199)',48,14400000)
 ON CONFLICT (scope_sha256) DO NOTHING;

 IF (SELECT count(*) FROM arena_ops.approved_scopes
     WHERE enabled AND (scope_sha256,slot_count,max_spend_microusd) IN (
       ('34c5352d606156c3d8afbd70e2b278bcb6f17d4ed5ecae55b6ac244016ff9310',50,25000000::bigint),
       ('d1468ac11fc6adeef91ff667c4adcd3f0ed378556adf1c78c6b01fb392171167',50,15000000::bigint),
       ('2528a237c0d877b4becfd96048fd5d954ed37755069dcb21b89ed91a49b937c9',50,25000000::bigint),
       ('ddf1d8976f90f5f0ee617c2dd076f366c36dbdd5cbe42299ae83a720114f25cd',50,15000000::bigint),
       ('fe7a07ef951783bcc0b096187e382310f568f2c15027f971cfd610d73bf3212b',48,24000000::bigint),
       ('23dabb0978176d441976e429c688fc554034e5205928095b610dcba9309e0939',48,14400000::bigint),
       ('9cc3d7bf47680df7ab2d51205290c433d3e1425ce39227d4f625cdc797a9303b',50,25000000::bigint),
       ('7dd1d25689b55b10f6b799508ecaeb23f5e6b107c3dc37fd58b0e8fef9877ad5',50,15000000::bigint),
       ('826ccf1abf777814369c20e28214bf1b5fc3b5f70b2f4c9dfb619d578ada5d52',50,25000000::bigint),
       ('06b93d5eba23ed3427bf63f6d6f85dc06c93bc80ac2b43900e187c9be539f4d5',50,15000000::bigint),
       ('f0ebae5dee81048a9980da56940ced1d2a4e7010bab1c457df801bb67eb8995f',48,24000000::bigint),
       ('221abeb5bb09c0b7405892621759a2beccdbd5f934773988d9dd10bcc79c3671',48,14400000::bigint)))
    <> 12 THEN
  RAISE EXCEPTION 'approved 958 evaluation scopes differ';
 END IF;
END $approve$;
COMMIT;
