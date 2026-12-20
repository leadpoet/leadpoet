-- Poet-26B base-skill-workflow-intellect-4-2026-12-19, card 137: enable the second scored windows.
-- Migration 1027 registered these receipts disabled. Prospecting and resource allocation finished
-- their first windows, 20 of 20 each, with every bill settled on the pinned route. This enables the
-- 0-1 and 2-9 receipts of four ten-slot blocks, 40 requests and at most 800,000 micro-USD of
-- provider charges: I09-I10 prospecting, I13-I14 resource allocation.
-- I03-I04 (quotes, stopped) stay disabled. Routing and release approvals have no later window.
-- No slot selection, job creation, funding, roster, route, cap or reward change. Requires 1032.
BEGIN;
SET LOCAL search_path=pg_catalog;
SET LOCAL lock_timeout='5s';
SET LOCAL statement_timeout='60s';

DO $approve$
DECLARE
  -- Block prefix, then its slots 0-1 and slots 2-9 receipts.
  second_windows constant text[] := ARRAY[
    ['I09326','9e968d95c99ef7b344b628202cf3b649afeac05827f7cfa1240ea59a30e475c4','18ea9a81ea527fc788e3abad4759ac1c33f61d278519f5365aef9f3239943dc5'],
    ['I10326','25b08f427029d71c53f5de9c6740db465549a35f6f9e401850561715007a2c9b','d2db7d1c1a8be8a383d7f4e3ec22511f2b7a3924b18cadd66d3238e80c6ce4d0'],
    ['I13326','549ede706fc5e1904944edebe669c5f8833925e3c6e11d090122722ce7fe4cd9','57ecdc96ac56246ac1cc60a2a0718d06a14713fa410313f60fd5ea10c4f94e59'],
    ['I14326','48518c41974048fa5cb6fc22a8882b1e1b8675be02d6de90b59ef3e0b573ddef','f612cf8f870231c3be4a832d0989d32103c4b19b2f77a6e96afb6bfe3163cbb0']
  ];
  registered constant text := 'SN71 base-skill INTELLECT-4 %';
  matched integer;
  enabled_blocks text[];
BEGIN
  IF to_regclass('arena_ops.approved_scopes') IS NULL THEN
    RAISE EXCEPTION 'migration 1033 requires the queue priority operator';
  END IF;
  -- Lock every INTELLECT-4 receipt, so the final check sees the state that commits.
  PERFORM 1 FROM arena_ops.approved_scopes WHERE purpose LIKE registered ORDER BY scope_sha256 FOR UPDATE;
  IF (SELECT count(*) FROM arena_ops.approved_scopes WHERE purpose LIKE registered) <> 30 THEN
    RAISE EXCEPTION 'migration 1033 requires migration 1027';
  END IF;

  UPDATE arena_ops.approved_scopes a SET enabled=true
    FROM generate_subscripts(second_windows,1) i
   WHERE NOT a.enabled
     AND ((a.scope_sha256=second_windows[i][2] AND a.slot_count=2 AND a.max_spend_microusd=40000
           AND a.purpose LIKE 'SN71 base-skill INTELLECT-4 '||second_windows[i][1]||' % canary, slots 0-1')
       OR (a.scope_sha256=second_windows[i][3] AND a.slot_count=8 AND a.max_spend_microusd=160000
           AND a.purpose LIKE 'SN71 base-skill INTELLECT-4 '||second_windows[i][1]||' % remainder, slots 2-9'));

  SELECT count(*) INTO matched
    FROM arena_ops.approved_scopes a JOIN generate_subscripts(second_windows,1) i
      ON a.enabled
     AND ((a.scope_sha256=second_windows[i][2] AND a.slot_count=2 AND a.max_spend_microusd=40000
           AND a.purpose LIKE 'SN71 base-skill INTELLECT-4 '||second_windows[i][1]||' % canary, slots 0-1')
       OR (a.scope_sha256=second_windows[i][3] AND a.slot_count=8 AND a.max_spend_microusd=160000
           AND a.purpose LIKE 'SN71 base-skill INTELLECT-4 '||second_windows[i][1]||' % remainder, slots 2-9'));
  IF matched <> 8 THEN RAISE EXCEPTION 'approved 1033 evaluation scopes differ'; END IF;

  SELECT array_agg(split_part(purpose,' ',4) ORDER BY purpose COLLATE "C") INTO enabled_blocks
    FROM arena_ops.approved_scopes WHERE enabled AND purpose LIKE registered;
  IF enabled_blocks IS DISTINCT FROM ARRAY[
      'I00326','I00326','I01326','I01326','I02326','I02326','I05326','I05326','I06326','I06326',
      'I07326','I07326','I08326','I08326','I09326','I09326','I10326','I10326','I11326','I11326',
      'I12326','I12326','I13326','I13326','I14326','I14326']
  THEN RAISE EXCEPTION 'unexpected enabled INTELLECT-4 blocks'; END IF;
END $approve$;
COMMIT;
