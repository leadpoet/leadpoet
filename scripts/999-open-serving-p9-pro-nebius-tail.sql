-- Approve one 9-unit contact-P9 receipt (slots 60-68) for DeepSeek V4 Pro on nebius/fp8 (Poet card
-- open-serving-p9-screen-2026-12-16), on 995's serving_pro_nebius_p9 roster. The arm owner's adjudicator ruled slot 47's
-- hard_fail a failure, not a serious error, and resumed V4 Pro from slot 60 up to its $1.22 roster cap of provider charges.
-- V4 Pro stands at $1.042; at the observed $0.0173 per unit, nine units bring it to about $1.20. 997's 25-unit block
-- over slots 60-84 would pass the cap, and a receipt cannot claim part of its scope, so this approves the nine alone.
-- Evaluation only: no reply enters any training store, and reasoning-on outputs train nothing.
--
-- Admits one queue-priority scope digest: 9 slots and 1,350,000 micro-USD of slot caps. Approval spends nothing.
-- Changes no function, roster or constraint. Requires 995.
BEGIN;
SET LOCAL search_path=pg_catalog;
SET LOCAL lock_timeout='5s';
SET LOCAL statement_timeout='60s';

DO $approve$
BEGIN
 IF NOT EXISTS (SELECT FROM public.collection_evaluation_rosters WHERE batch_id='pool-2c2247942dea6239ed08eeb114374b20a11c8aa5474218c1b3a387819d1ecef9')
 THEN RAISE EXCEPTION 'migration 999 requires migration 995'; END IF;
 INSERT INTO arena_ops.approved_scopes(scope_sha256,purpose,slot_count,max_spend_microusd) VALUES
  ('88006aa0b7bd2a338c12ad25957db654d34cd1b14c53b2927311bf6fcaacd1bb',
   'SN71 P-panel open-serving screen DeepSeek-V4-Pro nebius/fp8 provider-default contact-P9 tail units 61-69 (9 slots, PC9-s40000060..PC9-s40000068)',9,1350000)
 ON CONFLICT (scope_sha256) DO NOTHING;
 IF (SELECT count(*) FROM arena_ops.approved_scopes
     WHERE enabled AND (scope_sha256,purpose,slot_count,max_spend_microusd) IN (
       ('88006aa0b7bd2a338c12ad25957db654d34cd1b14c53b2927311bf6fcaacd1bb','SN71 P-panel open-serving screen DeepSeek-V4-Pro nebius/fp8 provider-default contact-P9 tail units 61-69 (9 slots, PC9-s40000060..PC9-s40000068)',9,1350000::bigint)))
    <> 1 THEN
  RAISE EXCEPTION 'approved 999 evaluation scopes differ';
 END IF;
END $approve$;
COMMIT;
