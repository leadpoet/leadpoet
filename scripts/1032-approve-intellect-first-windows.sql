-- Poet-26B base-skill-workflow-intellect-4-2026-12-19, card 137: enable the first scored windows.
-- Migration 1027 registered these receipts disabled. The ten I00326 starters settled clean on the
-- pinned route. This enables the 0-1 and 2-9 receipts of eight ten-slot blocks, 80 requests and at
-- most 1,600,000 micro-USD of provider charges: I01-I02 routing, I05-I06 release approvals,
-- I07-I08 prospecting, I11-I12 resource allocation.
-- I03-I04 (quotes, stopped) and I09-I10, I13-I14 (later windows) stay disabled.
-- No slot selection, job creation, funding, roster, route, cap or reward change. Requires 1027.
BEGIN;
SET LOCAL search_path=pg_catalog;
SET LOCAL lock_timeout='5s';
SET LOCAL statement_timeout='60s';

DO $approve$
DECLARE
  -- Block prefix, then its slots 0-1 and slots 2-9 receipts.
  first_windows constant text[] := ARRAY[
    ['I01326','64d526ea8481b4d15b40a17e1babb69484c7fbd449017daa9009099ddd8784d6','7466a31220347369c1148da2c7e87d6bbeff804e2ff4841c59c5cfadf9230d61'],
    ['I02326','24c2d2a6f67b877a049b95064166662809f8c95aa7bfb9f6ecd74d8f639b50f7','558644f6cf279c2196637691d012d7396f6475e33d628757f32e817126205da3'],
    ['I05326','cc2ebd5d2a5dc033c055ed8b5e843de1cec7791c1a6c87a86ea11d6959f9b2a7','1fa55a6ef47e9027905bf8ea026d781631852cea2adca47fe326a3b78e5cbe2f'],
    ['I06326','60c8a4dc82a08196fc064692962d52d742847490a1e7918fd7bdf91d697acf4c','0de1485958a0c63e5c23516cbb9abe80d904d4bce4793afd5a222b1532c2fbfc'],
    ['I07326','1f75a23702511550a074526f8d17527edcb417e00f1a59c8332df4035a48c0ba','f1ba2cf31659f8036f1574969eeca697219f40bbe2d7d4fa92c2310545946463'],
    ['I08326','63436bd9226209b7dd8e43d88c6b4500390b35daeee4f4de545b90716155032b','de9e479d1e82ced518927bd7bb29bf61062dfde5381bdca4b25bc45ea3c8b046'],
    ['I11326','d4ca2dc1aa4b886e229b2664c9821907dfaaeba8d4dca9218ec233330a4a5b6f','a54a3e1354db0799c651c8b55a117881433222a7e9f3ccc03e9ef708b88e751d'],
    ['I12326','7c2c60c93c8b28c222a2c92c3c9367989a214f498ff347f6afba0ba6a0abffcc','e6879dac15de28bca2ac54e7399bc7bd433eb3f30c3dcc7a9b7281b0880bff37']
  ];
  registered constant text := 'SN71 base-skill INTELLECT-4 %';
  matched integer;
  enabled_blocks text[];
BEGIN
  IF to_regclass('arena_ops.approved_scopes') IS NULL THEN
    RAISE EXCEPTION 'migration 1032 requires the queue priority operator';
  END IF;
  -- Lock every INTELLECT-4 receipt, so the final check sees the state that commits.
  PERFORM 1 FROM arena_ops.approved_scopes WHERE purpose LIKE registered ORDER BY scope_sha256 FOR UPDATE;
  IF (SELECT count(*) FROM arena_ops.approved_scopes WHERE purpose LIKE registered) <> 30 THEN
    RAISE EXCEPTION 'migration 1032 requires migration 1027';
  END IF;

  UPDATE arena_ops.approved_scopes a SET enabled=true
    FROM generate_subscripts(first_windows,1) i
   WHERE NOT a.enabled
     AND ((a.scope_sha256=first_windows[i][2] AND a.slot_count=2 AND a.max_spend_microusd=40000
           AND a.purpose LIKE 'SN71 base-skill INTELLECT-4 '||first_windows[i][1]||' % canary, slots 0-1')
       OR (a.scope_sha256=first_windows[i][3] AND a.slot_count=8 AND a.max_spend_microusd=160000
           AND a.purpose LIKE 'SN71 base-skill INTELLECT-4 '||first_windows[i][1]||' % remainder, slots 2-9'));

  SELECT count(*) INTO matched
    FROM arena_ops.approved_scopes a JOIN generate_subscripts(first_windows,1) i
      ON a.enabled
     AND ((a.scope_sha256=first_windows[i][2] AND a.slot_count=2 AND a.max_spend_microusd=40000
           AND a.purpose LIKE 'SN71 base-skill INTELLECT-4 '||first_windows[i][1]||' % canary, slots 0-1')
       OR (a.scope_sha256=first_windows[i][3] AND a.slot_count=8 AND a.max_spend_microusd=160000
           AND a.purpose LIKE 'SN71 base-skill INTELLECT-4 '||first_windows[i][1]||' % remainder, slots 2-9'));
  IF matched <> 16 THEN RAISE EXCEPTION 'approved 1032 evaluation scopes differ'; END IF;

  SELECT array_agg(split_part(purpose,' ',4) ORDER BY purpose COLLATE "C") INTO enabled_blocks
    FROM arena_ops.approved_scopes WHERE enabled AND purpose LIKE registered;
  IF enabled_blocks IS DISTINCT FROM ARRAY[
      'I00326','I00326','I01326','I01326','I02326','I02326','I05326','I05326','I06326','I06326',
      'I07326','I07326','I08326','I08326','I11326','I11326','I12326','I12326']
  THEN RAISE EXCEPTION 'unexpected enabled INTELLECT-4 blocks'; END IF;
END $approve$;
COMMIT;
