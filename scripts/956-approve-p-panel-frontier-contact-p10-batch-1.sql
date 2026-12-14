-- Approve the first contact-P10 batch of the frontier arm: 50 units for Claude Opus 5.5 and the
-- same 50 units for GPT-6.2 Sol, slots 2 to 51 of the opus_p10 roster (migration 953) and of the
-- sol_p10 roster (migration 954), PC10-s40000002 to PC10-s40000051. Evaluation only; outputs never
-- enter a training store. SAFETY RETENTION IS IN EFFECT on every Sol job, under 954's named exception.
--
-- Poet-26B docs/component-gap-read.md, "Opus 5.5 and Sol arms" (amended by Poet PR 569): after the
-- canaries, batches of 50 units, the same units for both models, in the order contact-P10,
-- contact-P9, heldout-P8. A batch registers only if settled spend plus its projected cost stays
-- within the frontier arm's bound of $63.08 of settled provider charges ($82 of SN71 subnet
-- emissions at 1.30x). Projection for this batch (contact-P10 not yet run past its canary): Sonnet's
-- Stage 1 mean of $0.031 a run times the price ratio, $0.062 for Opus and $0.031 for Sol: 50 x
-- ($0.062 + $0.031) = $4.65 of charges. The slot caps are the rosters' own, 500,000 micro-USD per
-- Opus slot and 300,000 per Sol slot: 25,000,000 + 15,000,000 = 40,000,000 micro-USD of original caps,
-- at most 52.00 USD of SN71 subnet emissions; the caps only let a run finish, the money bound is the
-- settled-spend check above, made by the SUBNET desk before this migration is applied.
--
-- Each receipt is what `python -m scripts.collection_p_panel plan --stage <opus_p10|sol_p10>
-- --scope slots:2-52 --receipt <file>` writes. No roster, route, cap, grading, reward rate, weight,
-- scoring, emission or payment changes. Requires 953 and 954.
BEGIN;
SET LOCAL search_path=pg_catalog;
SET LOCAL lock_timeout='5s';
SET LOCAL statement_timeout='60s';

DO $approve$
DECLARE
 pp_opus_p10 constant text:='pool-adf8fdcbbc023017bf02ba7833da9dc72eb4534f0c93f34885b162600a541af0';
 pp_sol_p10 constant text:='pool-103d44ceb5164db9907715929798a3783192fc56c56188a345607fda3ca887c3';
BEGIN
 IF to_regclass('arena_ops.approved_scopes') IS NULL THEN
  RAISE EXCEPTION 'migration 956 requires the queue priority operator';
 END IF;
 IF (SELECT count(*) FROM public.collection_evaluation_rosters WHERE batch_id IN (pp_opus_p10,pp_sol_p10)) <> 2
 THEN RAISE EXCEPTION 'migration 956 requires migrations 953 and 954'; END IF;

 INSERT INTO arena_ops.approved_scopes(scope_sha256,purpose,slot_count,max_spend_microusd) VALUES
  ('a114c2e1f7b34d0207d710545c9e90bfd4f8e5bae2d3f24729a6c0cc53a19580',
   'SN71 P-panel Opus-5.5 contact-P10 batch 1 (50 slots, PC10-s40000002 to PC10-s40000051), evaluation only',50,25000000),
  ('09d0e4b43bd74d396f079d460068c067a3bf1268dc54d5d0548bf71e43f0b47f',
   'SN71 P-panel GPT-6.2-Sol contact-P10 batch 1, safety retention in effect, synthetic inputs, evaluation only (50 slots, PC10-s40000002 to PC10-s40000051)',50,15000000)
 ON CONFLICT (scope_sha256) DO NOTHING;

 IF (SELECT count(*) FROM arena_ops.approved_scopes
     WHERE enabled AND (scope_sha256,slot_count,max_spend_microusd) IN (
       ('a114c2e1f7b34d0207d710545c9e90bfd4f8e5bae2d3f24729a6c0cc53a19580',50,25000000::bigint),
       ('09d0e4b43bd74d396f079d460068c067a3bf1268dc54d5d0548bf71e43f0b47f',50,15000000::bigint)))
    <> 2 THEN
  RAISE EXCEPTION 'approved 956 evaluation scopes differ';
 END IF;
END $approve$;
COMMIT;
