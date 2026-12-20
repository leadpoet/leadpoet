-- Poet-26B card 128, Muse Glimmer 1.5 task blocks: enable the 14 opening pairs.
-- Migration 1034 registered one block per task with every receipt disabled. This enables slots 0-1
-- of each block, 28 requests and at most 1,260,000 micro-USD of provider charges.
-- All 14 remainder receipts stay disabled until that task's blind grades are signed.
-- No slot selection, job creation, funding, roster, route, cap or reward change. Requires 1034.
BEGIN;
SET LOCAL search_path=pg_catalog;
SET LOCAL lock_timeout='5s';
SET LOCAL statement_timeout='60s';

DO $approve$
DECLARE
  -- Block prefix, then its slots 0-1 receipt.
  opening_pairs constant text[] := ARRAY[
    ['MA7327','046d7468d2ee9889e17e877f90a2d1faaf0059604c14fc59f08885df17b66756'],
    ['MC6327','2bb49ef1e6aea30860fca38826c5423a606e33f3d27c63d777198bc92521df46'],
    ['MC7327','5b0996cf29ea0e8958559341a4f5e4b8410cb7ebbd0b522d5a06cdab94bf8148'],
    ['MD6327','f6cc89691ec8077a105515794b1fc91e3990f7b4585c2a55e9ed39b008928c4d'],
    ['MK6327','15077fc41c35d19be2e392852d6a7add51921874cae4e95422110a60893b4641'],
    ['ML7327','633f82f1f2b6ccaf5183b0b22700a49de0d3aef9170093fd09b76c893ad82d86'],
    ['MO6327','019d97d93cfb2f7e2288e1c30a6fe32173e2487ad944851fa4814e8842d493de'],
    ['MP6327','8bfb68934f07d87762d97309b98a4a5be100b2c8fe2dcf9133842d2ddd3a2984'],
    ['MP7327','58deaf1ac88a6ba31d44df9cfe1fac93144458178edb7be76398a15efc6b6ab7'],
    ['MQ6327','4102d68bb6ec252180b6653d567105789c82ee4f09f4525f03830658ec25e11b'],
    ['MR6327','18da09eef4cc932624b8ff3456fff5a2798052e666a9a99b0a6ecd5e933312ee'],
    ['MR7327','7f7d10a31d5784a79a8c9aca13c5e1497964a9886f874c54c3caf21cd3edd49b'],
    ['MT6327','d0db821b9e1c11952914a10ac63e17def005cb4c320640fe2e3755d894f72d98'],
    ['MV6327','24d74623c8d6eafffec417d799f5c659922c9eefb9ae91ef1b4961533d013798']
  ];
  registered constant text := 'SN71 base-skill Muse Glimmer %';
  matched integer;
  enabled_blocks text[];
BEGIN
  IF to_regclass('arena_ops.approved_scopes') IS NULL THEN
    RAISE EXCEPTION 'migration 1036 requires the queue priority operator';
  END IF;
  -- Lock every Glimmer receipt, so the final check sees the state that commits.
  PERFORM 1 FROM arena_ops.approved_scopes WHERE purpose LIKE registered ORDER BY scope_sha256 FOR UPDATE;
  IF (SELECT count(*) FROM arena_ops.approved_scopes WHERE purpose LIKE registered) <> 30 THEN
    RAISE EXCEPTION 'migration 1036 requires migration 1034';
  END IF;

  UPDATE arena_ops.approved_scopes a SET enabled=true
    FROM generate_subscripts(opening_pairs,1) i
   WHERE NOT a.enabled
     AND (a.scope_sha256=opening_pairs[i][2] AND a.slot_count=2 AND a.max_spend_microusd=90000
          AND a.purpose LIKE 'SN71 base-skill Muse Glimmer '||opening_pairs[i][1]||' % canary, slots 0-1');

  SELECT count(*) INTO matched
    FROM arena_ops.approved_scopes a JOIN generate_subscripts(opening_pairs,1) i
      ON a.enabled
     AND (a.scope_sha256=opening_pairs[i][2] AND a.slot_count=2 AND a.max_spend_microusd=90000
          AND a.purpose LIKE 'SN71 base-skill Muse Glimmer '||opening_pairs[i][1]||' % canary, slots 0-1');
  IF matched <> 14 THEN RAISE EXCEPTION 'approved 1036 evaluation scopes differ'; END IF;

  -- M00327 is the finished opening audit, both receipts. Each task block has its opening pair only.
  SELECT array_agg(split_part(purpose,' ',5) ORDER BY purpose COLLATE "C") INTO enabled_blocks
    FROM arena_ops.approved_scopes WHERE enabled AND purpose LIKE registered;
  IF enabled_blocks IS DISTINCT FROM ARRAY[
      'M00327','M00327','MA7327','MC6327','MC7327','MD6327','MK6327','ML7327',
      'MO6327','MP6327','MP7327','MQ6327','MR6327','MR7327','MT6327','MV6327']
  THEN RAISE EXCEPTION 'unexpected enabled Muse Glimmer blocks'; END IF;
END $approve$;
COMMIT;
