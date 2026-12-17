-- Approve DeepSeek V4 Pro's 25-unit contact-P9 blocks on nebius/fp8 (Poet card open-serving-p9-screen-2026-12-16), on the
-- serving_pro_nebius_p9 roster that 995 registered. The arm owner read V4 Pro's ten-unit re-pilot on nebius/fp8 (10 accepted,
-- no serious error, no 429) and released its blocks from slot 10, within V4 Pro's $0.85 roster cap and the screen's $7.69 of
-- provider charges ($10 of subnet emissions). The SUBNET desk releases one block at a time and stops at the cap or the first
-- serious error. Evaluation only: no reply enters any training store, and reasoning-on outputs train nothing.
--
-- Admits eight queue-priority scope digests over slots 10-199: 190 slots and 28,500,000 micro-USD of slot caps.
-- Approval spends nothing. Changes no function, roster or constraint. Requires 995.
BEGIN;
SET LOCAL search_path=pg_catalog;
SET LOCAL lock_timeout='5s';
SET LOCAL statement_timeout='60s';

DO $approve$
BEGIN
 IF NOT EXISTS (SELECT FROM public.collection_evaluation_rosters WHERE batch_id='pool-2c2247942dea6239ed08eeb114374b20a11c8aa5474218c1b3a387819d1ecef9')
 THEN RAISE EXCEPTION 'migration 997 requires migration 995'; END IF;
 INSERT INTO arena_ops.approved_scopes(scope_sha256,purpose,slot_count,max_spend_microusd) VALUES
  ('dd60114cb49c09e2961bd228f664c43a9c4653ed54ef2c7341cbe1c8f6dfb28e',
   'SN71 P-panel open-serving screen DeepSeek-V4-Pro nebius/fp8 provider-default contact-P9 block units 11-35 (25 slots, PC9-s40000010..PC9-s40000034)',25,3750000),
  ('dc2d89e4c2bb53d31f0194dd36c3963f0c844c56fed1995bf52371e319a33b3f',
   'SN71 P-panel open-serving screen DeepSeek-V4-Pro nebius/fp8 provider-default contact-P9 block units 36-60 (25 slots, PC9-s40000035..PC9-s40000059)',25,3750000),
  ('65d316adfe4b0cfa69e42e2f8069c89924884068ac6287c91d34e2911643f796',
   'SN71 P-panel open-serving screen DeepSeek-V4-Pro nebius/fp8 provider-default contact-P9 block units 61-85 (25 slots, PC9-s40000060..PC9-s40000084)',25,3750000),
  ('00ad02150888277b7885d7556ead6e052423828208adaf7046ff7f2993b9b6ac',
   'SN71 P-panel open-serving screen DeepSeek-V4-Pro nebius/fp8 provider-default contact-P9 block units 86-110 (25 slots, PC9-s40000085..PC9-s40000109)',25,3750000),
  ('b8a5cf079ea954f61fe5291fd14c03aaae86135a643854471cefec977328f0f7',
   'SN71 P-panel open-serving screen DeepSeek-V4-Pro nebius/fp8 provider-default contact-P9 block units 111-135 (25 slots, PC9-s40000110..PC9-s40000134)',25,3750000),
  ('10e4a444811305ae71bf534d6c638e77e7a8b4ccc17ad586691c23a40c745d80',
   'SN71 P-panel open-serving screen DeepSeek-V4-Pro nebius/fp8 provider-default contact-P9 block units 136-160 (25 slots, PC9-s40000135..PC9-s40000159)',25,3750000),
  ('5968fa4b38fdb88fa31494fa065374b4de4029e9c65ea05ba80bc0badabd8e8b',
   'SN71 P-panel open-serving screen DeepSeek-V4-Pro nebius/fp8 provider-default contact-P9 block units 161-185 (25 slots, PC9-s40000160..PC9-s40000184)',25,3750000),
  ('1dd00d3aa8dc2277a925f113c55feb1a6c73455646a3136309a952625570a429',
   'SN71 P-panel open-serving screen DeepSeek-V4-Pro nebius/fp8 provider-default contact-P9 block units 186-200 (15 slots, PC9-s40000185..PC9-s40000199)',15,2250000)
 ON CONFLICT (scope_sha256) DO NOTHING;
 IF (SELECT count(*) FROM arena_ops.approved_scopes
     WHERE enabled AND (scope_sha256,purpose,slot_count,max_spend_microusd) IN (
       ('dd60114cb49c09e2961bd228f664c43a9c4653ed54ef2c7341cbe1c8f6dfb28e','SN71 P-panel open-serving screen DeepSeek-V4-Pro nebius/fp8 provider-default contact-P9 block units 11-35 (25 slots, PC9-s40000010..PC9-s40000034)',25,3750000::bigint),
       ('dc2d89e4c2bb53d31f0194dd36c3963f0c844c56fed1995bf52371e319a33b3f','SN71 P-panel open-serving screen DeepSeek-V4-Pro nebius/fp8 provider-default contact-P9 block units 36-60 (25 slots, PC9-s40000035..PC9-s40000059)',25,3750000::bigint),
       ('65d316adfe4b0cfa69e42e2f8069c89924884068ac6287c91d34e2911643f796','SN71 P-panel open-serving screen DeepSeek-V4-Pro nebius/fp8 provider-default contact-P9 block units 61-85 (25 slots, PC9-s40000060..PC9-s40000084)',25,3750000::bigint),
       ('00ad02150888277b7885d7556ead6e052423828208adaf7046ff7f2993b9b6ac','SN71 P-panel open-serving screen DeepSeek-V4-Pro nebius/fp8 provider-default contact-P9 block units 86-110 (25 slots, PC9-s40000085..PC9-s40000109)',25,3750000::bigint),
       ('b8a5cf079ea954f61fe5291fd14c03aaae86135a643854471cefec977328f0f7','SN71 P-panel open-serving screen DeepSeek-V4-Pro nebius/fp8 provider-default contact-P9 block units 111-135 (25 slots, PC9-s40000110..PC9-s40000134)',25,3750000::bigint),
       ('10e4a444811305ae71bf534d6c638e77e7a8b4ccc17ad586691c23a40c745d80','SN71 P-panel open-serving screen DeepSeek-V4-Pro nebius/fp8 provider-default contact-P9 block units 136-160 (25 slots, PC9-s40000135..PC9-s40000159)',25,3750000::bigint),
       ('5968fa4b38fdb88fa31494fa065374b4de4029e9c65ea05ba80bc0badabd8e8b','SN71 P-panel open-serving screen DeepSeek-V4-Pro nebius/fp8 provider-default contact-P9 block units 161-185 (25 slots, PC9-s40000160..PC9-s40000184)',25,3750000::bigint),
       ('1dd00d3aa8dc2277a925f113c55feb1a6c73455646a3136309a952625570a429','SN71 P-panel open-serving screen DeepSeek-V4-Pro nebius/fp8 provider-default contact-P9 block units 186-200 (15 slots, PC9-s40000185..PC9-s40000199)',15,2250000::bigint)))
    <> 8 THEN
  RAISE EXCEPTION 'approved 997 evaluation scopes differ';
 END IF;
END $approve$;
COMMIT;
