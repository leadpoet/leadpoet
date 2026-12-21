-- Poet-26B card 194, gated 68-case study: enable only N00329 slots 0-1.
-- The other seven Nano receipts stay disabled. No selection, job, funding,
-- roster, route, cap or reward change. Requires migration 1051.
BEGIN;
SET LOCAL search_path=pg_catalog;
SET LOCAL lock_timeout='5s';
SET LOCAL statement_timeout='60s';
SELECT pg_advisory_xact_lock(hashtextextended('lab-arena-claim-control',0));
SELECT pg_advisory_xact_lock(hashtextextended('collection_claim:finney:71',0));

DO $approve$
DECLARE
  -- Prefix, batch suffix, canary receipt, remainder receipt, total slots.
  nano5 constant text[][] := ARRAY[
    ['N00329','60e9cdf6','93ad201bd4f1eece44d531f83db4472965d1324be11fb65f339fbbafdf844014','cb77eb8fb29c1c3c5d3bb4caa19e9e672d4ec7bd058fff7ba2cbd2bbecb5febd','10'],
    ['N01329','63b547d2','af087b2eb23d9bcf2feeea2602b8a8882bdd8d2fc0270ad7148d11a577212cc1','e37c94d146787716aa951eba6d59017f13cd25f5d5727f37f7221a407afdee83','18'],
    ['N02329','966bacce','dc3c894725f1ffe654b222822a0792cfa994fd8f383e4c083e983f86fd876986','611e26e9498a64f7a39a22b4614283dd9b068c2a7520e41b1a03f0b22d3efba1','20'],
    ['N03329','0634e796','c1c5fbebab9d096c595267232c6b09ae720b2553e5b1984d50bc5b47801a4814','aeb0b6e5ff3502b8d33831c315e30fc34be1ff6faa6154da2ce38b5efff46533','20']
  ];
  registered constant text := 'SN71 base-skill Mistral 5 Nano %';
  first_receipt constant text := '93ad201bd4f1eece44d531f83db4472965d1324be11fb65f339fbbafdf844014';
  matched integer;
  i integer;
BEGIN
  IF to_regclass('arena_ops.approved_scopes') IS NULL OR to_regclass('arena_ops.priority_audit') IS NULL THEN
    RAISE EXCEPTION 'migration 1052 requires the queue priority operator';
  END IF;
  -- Lock all eight registered receipts and serialize against native selection.
  PERFORM 1 FROM arena_ops.approved_scopes WHERE purpose LIKE registered ORDER BY scope_sha256 FOR UPDATE;
  IF (SELECT count(*) FROM arena_ops.approved_scopes WHERE purpose LIKE registered) <> 8 THEN
    RAISE EXCEPTION 'migration 1052 requires the exact migration 1051 receipt set';
  END IF;

  -- Every 1051 scope must retain its exact receipt, purpose, size and ceiling.
  FOR i IN SELECT generate_subscripts(nano5,1) LOOP
    IF NOT EXISTS (
      SELECT FROM arena_ops.approved_scopes a
       WHERE a.scope_sha256=nano5[i][3]
         AND (a.purpose,a.slot_count,a.max_spend_microusd) =
             (format('SN71 base-skill Mistral 5 Nano %s %s canary, slots 0-1',nano5[i][1],nano5[i][2]),
              2,12000)
    ) OR NOT EXISTS (
      SELECT FROM arena_ops.approved_scopes a
       WHERE a.scope_sha256=nano5[i][4]
         AND (a.purpose,a.slot_count,a.max_spend_microusd) =
             (format('SN71 base-skill Mistral 5 Nano %s %s remainder, slots 2-%s',
                     nano5[i][1],nano5[i][2],nano5[i][5]::integer-1),
              nano5[i][5]::integer-2,(nano5[i][5]::integer-2)*6000)
    ) THEN
      RAISE EXCEPTION 'migration 1052 Mistral 5 Nano receipt drift for %',nano5[i][1];
    END IF;
  END LOOP;
  IF EXISTS (SELECT FROM arena_ops.approved_scopes a
              WHERE a.purpose LIKE registered AND a.enabled AND a.scope_sha256<>first_receipt) THEN
    RAISE EXCEPTION 'migration 1052 found another enabled Mistral 5 Nano scope';
  END IF;

  -- Do not activate after any selection, job, preview or apply audit in these blocks.
  IF EXISTS (SELECT FROM public.collection_selected_slots
              WHERE batch_id IN ('pool-60e9cdf641831488320db5dec3811d8a136ad73642a17a56bba5c3c920f678ec',
                                 'pool-63b547d2569d11bd1f55b39096a828eb379c39ee0c953bb2584695a79a17969a',
                                 'pool-966baccec0f2c77ce80de51e280b534b943b0be8811d10a698a7b483387683bc',
                                 'pool-0634e7964a7b8aecafa79a9c753f71125f64cd48381968099c44ef6f8f755223'))
     OR EXISTS (SELECT FROM public.collection_jobs
              WHERE batch_id IN ('pool-60e9cdf641831488320db5dec3811d8a136ad73642a17a56bba5c3c920f678ec',
                                 'pool-63b547d2569d11bd1f55b39096a828eb379c39ee0c953bb2584695a79a17969a',
                                 'pool-966baccec0f2c77ce80de51e280b534b943b0be8811d10a698a7b483387683bc',
                                 'pool-0634e7964a7b8aecafa79a9c753f71125f64cd48381968099c44ef6f8f755223'))
     OR EXISTS (SELECT FROM arena_ops.priority_audit
              WHERE scope_sha256 IN (SELECT nano5[s.idx][3] FROM generate_subscripts(nano5,1) AS s(idx)
                                      UNION ALL
                                     SELECT nano5[s.idx][4] FROM generate_subscripts(nano5,1) AS s(idx))) THEN
    RAISE EXCEPTION 'migration 1052 Mistral 5 Nano has prior activity';
  END IF;

  UPDATE arena_ops.approved_scopes
     SET enabled=true
   WHERE scope_sha256=first_receipt AND NOT enabled
     AND purpose='SN71 base-skill Mistral 5 Nano N00329 60e9cdf6 canary, slots 0-1'
     AND slot_count=2 AND max_spend_microusd=12000;

  SELECT count(*) INTO matched FROM arena_ops.approved_scopes
   WHERE enabled AND purpose LIKE registered;
  IF matched <> 1 OR NOT EXISTS (
    SELECT FROM arena_ops.approved_scopes
     WHERE enabled AND scope_sha256=first_receipt AND slot_count=2 AND max_spend_microusd=12000
  ) THEN
    RAISE EXCEPTION 'migration 1052 did not enable exactly the N00329 opening pair';
  END IF;
END $approve$;
COMMIT;
