-- Approve the rest of migration 965's two Kimi K3.1 Pro rosters (wave-1 roster B, deepinfra/bf16,
-- reasoning off): contact-P10 and contact-P9 slots 2-199 (198 slots each). Evaluation only; outputs
-- never enter a training store.
--
-- One receipt per roster, each what `python -m scripts.collection_p_panel plan --stage <stage>
-- --scope slots:2-200` writes. The canaries 965 approved (slots 0-1 of each) settled clean on code
-- bee2ccf1: 2/2 each, reasoning off verified, reasoning_kept 0, no 429s; $0.0526 (P10) and $0.0378 (P9)
-- of charges for two runs each. Approving spends nothing: the SUBNET desk selects one receipt only when
-- settled charges, plus the projections of receipts selected and not yet settled, plus this receipt's
-- projection stay within the bound (Poet-26B docs/component-gap-read.md, open-teacher read): $40 of
-- settled charges for wave 1 (roster A DeepSeek-V4-Pro and this roster B). At $0.02-0.03 a run the 396
-- slots project near $10 of charges.
--
-- The slot caps are the rosters' own, 150,000 micro-USD per slot: 396 slots and 59,400,000 micro-USD
-- of original caps. No roster, route, cap, grading, reward rate, weight, scoring, emission or payment
-- changes. Requires 965.
BEGIN;
SET LOCAL search_path=pg_catalog;
SET LOCAL lock_timeout='5s';
SET LOCAL statement_timeout='60s';

DO $approve$
BEGIN
 IF to_regclass('arena_ops.approved_scopes') IS NULL THEN
  RAISE EXCEPTION 'migration 967 requires the queue priority operator';
 END IF;
 IF (SELECT count(*) FROM public.collection_evaluation_rosters WHERE batch_id IN ('pool-4548bf4218c8d487074e2be487fa80da749d34debcd00bb78328312f5f7304d2','pool-a92d79d6db9b285aead2f4e5ef362deefd756df0b1277f7939d30ee3b35536e8')) <> 2
 THEN RAISE EXCEPTION 'migration 967 requires migration 965'; END IF;

 INSERT INTO arena_ops.approved_scopes(scope_sha256,purpose,slot_count,max_spend_microusd) VALUES
  ('a0c283884aaa952d222789202ab79339272cd11f946413a704125dcc3d201915',
   'SN71 P-panel Kimi K3.1 Pro reasoning-off contact-P10 slots 2-199, evaluation only (198 slots, PC10-s40000002 to PC10-s40000199)',198,29700000),
  ('e111457d4587d9748b1a88a7a4fd551880e838cc6fa86915aa8ecb15709fdb5f',
   'SN71 P-panel Kimi K3.1 Pro reasoning-off contact-P9 slots 2-199, evaluation only (198 slots, PC9-s40000002 to PC9-s40000199)',198,29700000)
 ON CONFLICT (scope_sha256) DO NOTHING;

 IF (SELECT count(*) FROM arena_ops.approved_scopes
     WHERE enabled AND (scope_sha256,slot_count,max_spend_microusd) IN (
       ('a0c283884aaa952d222789202ab79339272cd11f946413a704125dcc3d201915',198,29700000::bigint),
       ('e111457d4587d9748b1a88a7a4fd551880e838cc6fa86915aa8ecb15709fdb5f',198,29700000::bigint)))
    <> 2 THEN
  RAISE EXCEPTION 'approved 967 evaluation scopes differ';
 END IF;
END $approve$;
COMMIT;
