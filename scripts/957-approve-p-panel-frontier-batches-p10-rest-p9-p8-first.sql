-- Approve the next frontier-arm batches: contact-P10 batches 2 to 4 (slots 52-199, PC10-s40000052 to
-- PC10-s40000199) and the first 50-unit batch of contact-P9 and of heldout-P8 (slots 2-51), each for
-- Claude Opus 5.5 (migration 953 rosters) and for GPT-6.2 Sol on the same units (migration 954 rosters).
-- Evaluation only; outputs never enter a training store. SAFETY RETENTION IS IN EFFECT on every Sol
-- job, under 954's named exception.
--
-- Poet-26B docs/component-gap-read.md, "Opus 5.5 and Sol arms" (amended by Poet PR 569): batches of
-- 50 units, the same units for both models, in the order contact-P10, contact-P9, heldout-P8. Each
-- receipt here is one batch for one model, and approving it spends nothing: the SUBNET desk selects a
-- receipt (arena_ops.prioritize_registered_draws) only when settled frontier spend plus that batch's
-- projection, and the projections of every batch already selected and not yet settled, stays within
-- $63.08 of settled provider charges ($82 of SN71 subnet emissions at 1.30x). The projection is the
-- model's mean settled cost per run on that panel so far, or Sonnet's Stage 1 mean on that panel times
-- the price ratio for a panel the model has not run. At approval the canaries had settled at a mean of
-- $0.0773 (Opus, contact-P10), $0.0780 (Opus, contact-P9), $0.1040 (Opus, heldout-P8) and $0.0140
-- (Sol, contact-P10, one run). The full 600-unit arm projects near the bound, so the last batches may
-- never be selected; an unselected receipt stays unissued.
--
-- The slot caps are the rosters' own, 500,000 micro-USD per Opus slot and 300,000 per Sol slot; the
-- caps only let a run finish. Each receipt is what `python -m scripts.collection_p_panel plan --stage
-- <stage> --scope slots:<first>-<end>` writes. No roster, route, cap, grading, reward rate, weight,
-- scoring, emission or payment changes. Requires 953 and 954.
BEGIN;
SET LOCAL search_path=pg_catalog;
SET LOCAL lock_timeout='5s';
SET LOCAL statement_timeout='60s';

DO $approve$
BEGIN
 IF to_regclass('arena_ops.approved_scopes') IS NULL THEN
  RAISE EXCEPTION 'migration 957 requires the queue priority operator';
 END IF;
 IF (SELECT count(*) FROM public.collection_evaluation_rosters WHERE batch_id IN ('pool-103d44ceb5164db9907715929798a3783192fc56c56188a345607fda3ca887c3','pool-adf8fdcbbc023017bf02ba7833da9dc72eb4534f0c93f34885b162600a541af0','pool-ccaa8ebf8a38a0b23f05eb02a6022f79de987bb033693da35bbd75ee5ddf8ca8','pool-e263ab42a8c936d5b581ebc73f67d91dcc6fcfbe2adac1ec0d0232b23624683a','pool-f00e2fa7009f4cad753c9c3bf0b885f7c0e5ee04e537ae59bbb92e81387ccab8','pool-f9dd28043f3c83148989514df24fc07d75fbe0d34fe7ac1de3782b454042f581')) <> 6
 THEN RAISE EXCEPTION 'migration 957 requires migrations 953 and 954'; END IF;

 INSERT INTO arena_ops.approved_scopes(scope_sha256,purpose,slot_count,max_spend_microusd) VALUES
  ('fb472437118c64c96adf6874d8fc361e257f439a0a755cf888fb5d6c96ffeed1',
   'SN71 P-panel Opus-5.5 contact-P10 slots 52-101, evaluation only (50 slots, PC10-s40000052 to PC10-s40000101)',50,25000000),
  ('ec3294e78dea337b51db4dd60cdf44f00d9d3aacd4fdeacb39f747911f7bb8de',
   'SN71 P-panel GPT-6.2-Sol contact-P10 slots 52-101, safety retention in effect, synthetic inputs, evaluation only (50 slots, PC10-s40000052 to PC10-s40000101)',50,15000000),
  ('1a2ca111023dfcbf43510f5cbc63b3da05e0f0fbb42f1ed7240e69a380044313',
   'SN71 P-panel Opus-5.5 contact-P10 slots 102-151, evaluation only (50 slots, PC10-s40000102 to PC10-s40000151)',50,25000000),
  ('a60e65d048850072a67c86917aa9e38152583c8807011c1376db091d136b123d',
   'SN71 P-panel GPT-6.2-Sol contact-P10 slots 102-151, safety retention in effect, synthetic inputs, evaluation only (50 slots, PC10-s40000102 to PC10-s40000151)',50,15000000),
  ('39b4863e0035413763917f35f322dacd5e9ee9b534f9450ea12fc6f1b7bae62d',
   'SN71 P-panel Opus-5.5 contact-P10 slots 152-199, evaluation only (48 slots, PC10-s40000152 to PC10-s40000199)',48,24000000),
  ('e9dd5f4a9cbeae4515cd721490df1c43643c84121dc8da60e1c7c6c3bc39f359',
   'SN71 P-panel GPT-6.2-Sol contact-P10 slots 152-199, safety retention in effect, synthetic inputs, evaluation only (48 slots, PC10-s40000152 to PC10-s40000199)',48,14400000),
  ('b47a99d532193cc14db52d7ee5632a3657c8f2d39976579baa63451031c72ca2',
   'SN71 P-panel Opus-5.5 contact-P9 slots 2-51, evaluation only (50 slots, PC9-s40000002 to PC9-s40000051)',50,25000000),
  ('84bacd662dfad83936556552bb1244ac6f8df6ed90cf3226639eb560008c8d57',
   'SN71 P-panel GPT-6.2-Sol contact-P9 slots 2-51, safety retention in effect, synthetic inputs, evaluation only (50 slots, PC9-s40000002 to PC9-s40000051)',50,15000000),
  ('4417bdc8c87701ea00157fd302abdbc9585ab88cc4d734ec48e7fc02a60fa893',
   'SN71 P-panel Opus-5.5 heldout-P8 (action protocol v2) slots 2-51, evaluation only (50 slots, PH8-s40000002 to PH8-s40000051)',50,25000000),
  ('d335ee3dd289d7801627eef73157f76e6ccac6b077458e5466204a591b614308',
   'SN71 P-panel GPT-6.2-Sol heldout-P8 (action protocol v2) slots 2-51, safety retention in effect, synthetic inputs, evaluation only (50 slots, PH8-s40000002 to PH8-s40000051)',50,15000000)
 ON CONFLICT (scope_sha256) DO NOTHING;

 IF (SELECT count(*) FROM arena_ops.approved_scopes
     WHERE enabled AND (scope_sha256,slot_count,max_spend_microusd) IN (
       ('fb472437118c64c96adf6874d8fc361e257f439a0a755cf888fb5d6c96ffeed1',50,25000000::bigint),
       ('ec3294e78dea337b51db4dd60cdf44f00d9d3aacd4fdeacb39f747911f7bb8de',50,15000000::bigint),
       ('1a2ca111023dfcbf43510f5cbc63b3da05e0f0fbb42f1ed7240e69a380044313',50,25000000::bigint),
       ('a60e65d048850072a67c86917aa9e38152583c8807011c1376db091d136b123d',50,15000000::bigint),
       ('39b4863e0035413763917f35f322dacd5e9ee9b534f9450ea12fc6f1b7bae62d',48,24000000::bigint),
       ('e9dd5f4a9cbeae4515cd721490df1c43643c84121dc8da60e1c7c6c3bc39f359',48,14400000::bigint),
       ('b47a99d532193cc14db52d7ee5632a3657c8f2d39976579baa63451031c72ca2',50,25000000::bigint),
       ('84bacd662dfad83936556552bb1244ac6f8df6ed90cf3226639eb560008c8d57',50,15000000::bigint),
       ('4417bdc8c87701ea00157fd302abdbc9585ab88cc4d734ec48e7fc02a60fa893',50,25000000::bigint),
       ('d335ee3dd289d7801627eef73157f76e6ccac6b077458e5466204a591b614308',50,15000000::bigint)))
    <> 10 THEN
  RAISE EXCEPTION 'approved 957 evaluation scopes differ';
 END IF;
END $approve$;
COMMIT;
