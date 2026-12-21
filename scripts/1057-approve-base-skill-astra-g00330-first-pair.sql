-- Poet-26B card 205: enable only G00330 slots 0-1.
-- The other seven Astra scopes stay disabled. No selection, job, funding,
-- roster, route, cap or reward change. Requires migration 1056.
BEGIN;
SET LOCAL search_path=pg_catalog;
SET LOCAL lock_timeout='5s';
SET LOCAL statement_timeout='60s';
SELECT pg_advisory_xact_lock(hashtextextended('lab-arena-claim-control',0));
SELECT pg_advisory_xact_lock(hashtextextended('collection_claim:finney:71',0));

DO $approve$
DECLARE
  -- Prefix, batch suffix, canary receipt, remainder receipt, total slots.
  astra constant text[][] := ARRAY[
    ['G00330','dcee2b0b','55b09e4675ffc9cd0556521b7619a06f8a75101d7b7909d71b08b5f162b9367e','8c2da5130e7cd8c17c3dca4e54a7f949d7900a7aa0bad0cbacc2bd0a6178f619','10'],
    ['G01330','f4fc4ac2','3c91b387a506ad17c69310aca9efe44298bb23300c51fab7b8f1e75afda2eb10','0d8f877cd6cebd177274224e3827ae15311e92d663f648374be11faf02d36fb3','18'],
    ['G02330','bc20ab81','a510e8b7f0230b1e9bcee74cc0d5de1e24ecb888e8944ce120dce705a15d1927','903976dfe81e8fee77bae07ec996019c521628587734b1eb5f26c44559aab8a6','20'],
    ['G03330','919b4a24','f6a17b85b36d0a189b87ebf0f19ff94286c4ee459f6a1f7d95e680d92509c6d3','24f7046230e8aa28eacfbcd9ba5e22d0af996db0fcd67875463f501de96884ee','20']
  ];
  registered constant text := 'SN71 base-skill GPT-6.3 Astra low %';
  first_receipt constant text := '55b09e4675ffc9cd0556521b7619a06f8a75101d7b7909d71b08b5f162b9367e';
  first_batch constant text := 'pool-dcee2b0be81c20beae92f54cf323ccd292e9f9a0d55bb79cee415bb062864f72';
  matched integer;
  i integer;
BEGIN
  IF to_regclass('arena_ops.approved_scopes') IS NULL OR to_regclass('arena_ops.priority_audit') IS NULL THEN
    RAISE EXCEPTION 'migration 1057 requires the queue priority operator';
  END IF;
  -- Lock all eight registered receipts and serialize against native selection.
  PERFORM 1 FROM arena_ops.approved_scopes WHERE purpose LIKE registered ORDER BY scope_sha256 FOR UPDATE;
  IF (SELECT count(*) FROM arena_ops.approved_scopes WHERE purpose LIKE registered) <> 8 THEN
    RAISE EXCEPTION 'migration 1057 requires the exact migration 1056 receipt set';
  END IF;

  -- Every 1056 receipt retains its exact purpose, size and spend ceiling.
  FOR i IN SELECT generate_subscripts(astra,1) LOOP
    IF NOT EXISTS (
      SELECT FROM arena_ops.approved_scopes a
       WHERE a.scope_sha256=astra[i][3]
         AND (a.purpose,a.slot_count,a.max_spend_microusd) =
             (format('SN71 base-skill GPT-6.3 Astra low %s %s canary, slots 0-1',astra[i][1],astra[i][2]),
              2,2880000)
    ) OR NOT EXISTS (
      SELECT FROM arena_ops.approved_scopes a
       WHERE a.scope_sha256=astra[i][4]
         AND (a.purpose,a.slot_count,a.max_spend_microusd) =
             (format('SN71 base-skill GPT-6.3 Astra low %s %s remainder, slots 2-%s',
                     astra[i][1],astra[i][2],astra[i][5]::integer-1),
              astra[i][5]::integer-2,(astra[i][5]::integer-2)*1440000)
    ) THEN
      RAISE EXCEPTION 'migration 1057 GPT-6.3 Astra receipt drift for %',astra[i][1];
    END IF;
  END LOOP;
  IF EXISTS (SELECT FROM arena_ops.approved_scopes a
              WHERE a.purpose LIKE registered AND a.enabled AND a.scope_sha256<>first_receipt) THEN
    RAISE EXCEPTION 'migration 1057 found another enabled GPT-6.3 Astra scope';
  END IF;

  -- Do not activate after any selection, job, preview or apply audit in these blocks.
  IF EXISTS (SELECT FROM public.collection_selected_slots
              WHERE batch_id IN ('pool-dcee2b0be81c20beae92f54cf323ccd292e9f9a0d55bb79cee415bb062864f72',
                                 'pool-f4fc4ac205cc198de03a367da15a808841aad42f948bb861f91f2ba08b18410f',
                                 'pool-bc20ab81f5e5eb8d7b7ee74443ff231811bacc98ea32bd2034ee53dfe497ac37',
                                 'pool-919b4a245773c7c22e2f6ab626cbd3a5afc6fa8ce125e3e7c2096d7a50b7fd7a'))
     OR EXISTS (SELECT FROM public.collection_jobs
              WHERE batch_id IN ('pool-dcee2b0be81c20beae92f54cf323ccd292e9f9a0d55bb79cee415bb062864f72',
                                 'pool-f4fc4ac205cc198de03a367da15a808841aad42f948bb861f91f2ba08b18410f',
                                 'pool-bc20ab81f5e5eb8d7b7ee74443ff231811bacc98ea32bd2034ee53dfe497ac37',
                                 'pool-919b4a245773c7c22e2f6ab626cbd3a5afc6fa8ce125e3e7c2096d7a50b7fd7a'))
     OR EXISTS (SELECT FROM arena_ops.priority_audit
              WHERE scope_sha256 IN (SELECT astra[s.idx][3] FROM generate_subscripts(astra,1) AS s(idx)
                                      UNION ALL
                                     SELECT astra[s.idx][4] FROM generate_subscripts(astra,1) AS s(idx))) THEN
    RAISE EXCEPTION 'migration 1057 GPT-6.3 Astra has prior activity';
  END IF;

  UPDATE arena_ops.approved_scopes
     SET enabled=true
   WHERE scope_sha256=first_receipt AND NOT enabled
     AND purpose='SN71 base-skill GPT-6.3 Astra low G00330 dcee2b0b canary, slots 0-1'
     AND slot_count=2 AND max_spend_microusd=2880000;

  SELECT count(*) INTO matched FROM arena_ops.approved_scopes
   WHERE enabled AND purpose LIKE registered;
  IF matched <> 1 OR NOT EXISTS (
    SELECT FROM arena_ops.approved_scopes
     WHERE enabled AND scope_sha256=first_receipt AND slot_count=2 AND max_spend_microusd=2880000
  ) THEN
    RAISE EXCEPTION 'migration 1057 did not enable exactly the G00330 opening pair';
  END IF;
END $approve$;
COMMIT;
