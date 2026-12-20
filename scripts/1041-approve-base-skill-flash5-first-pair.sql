-- Poet-26B card 177, approved 68-case study: enable only F00328 slots 0-1.
-- The other seven Mistral 5 Flash receipts stay disabled. This grants no
-- selection, job, funding, roster, route, cap or reward change. Requires 1040.
BEGIN;
SET LOCAL search_path=pg_catalog;
SET LOCAL lock_timeout='5s';
SET LOCAL statement_timeout='60s';
SELECT pg_advisory_xact_lock(hashtextextended('lab-arena-claim-control',0));
SELECT pg_advisory_xact_lock(hashtextextended('collection_claim:finney:71',0));

DO $approve$
DECLARE
  -- Prefix, batch suffix, slots 0-1 receipt, remainder receipt, total slots.
  flash5 constant text[][] := ARRAY[
    ['F00328','300adb9c','da7ec4064e399a0b306e837e7bcbc27e3500f4258822e703dc0b240d83bc584a','ff3ef3e8b3810a1c645788c32d59539832d9b604437930673797239acab391f5','10'],
    ['F01328','823c19a6','5af4f51d6e055cca7a9a1aa8a3350fc77603cf2c95b55151a3e4c7ee49fcec95','ecaf6586fabb0cfe6757f09f2958405892835e62f490735a5640c4a8b07833cd','18'],
    ['F02328','428c599f','72385d22f58121c7da2cd0679047cb8471e09143a2fda253f44a082f4aafcf35','157a56faae82953fcf70482eb4f7bb4d1c9fcb5f48f18cdd03cc36f8f20f2030','20'],
    ['F03328','9d8ffe49','27052a26decc350f43a89ec00bd01163c5a5f2f142d4d8a056868d79a4ad18d2','56bb95b295d4d4aadd0422ab6d44dc603b296af3de62f867bde427f63713188c','20']
  ];
  registered constant text := 'SN71 base-skill Mistral 5 Flash %';
  first_receipt constant text := 'da7ec4064e399a0b306e837e7bcbc27e3500f4258822e703dc0b240d83bc584a';
  matched integer;
  i integer;
BEGIN
  IF to_regclass('arena_ops.approved_scopes') IS NULL OR to_regclass('arena_ops.priority_audit') IS NULL THEN
    RAISE EXCEPTION 'migration 1041 requires the queue priority operator';
  END IF;
  -- Lock all eight registered receipts and serialize against native selection.
  PERFORM 1 FROM arena_ops.approved_scopes WHERE purpose LIKE registered ORDER BY scope_sha256 FOR UPDATE;
  IF (SELECT count(*) FROM arena_ops.approved_scopes WHERE purpose LIKE registered) <> 8 THEN
    RAISE EXCEPTION 'migration 1041 requires the exact migration 1040 receipt set';
  END IF;

  -- Every 1040 scope must still have its exact receipt, purpose, size and ceiling.
  FOR i IN SELECT generate_subscripts(flash5,1) LOOP
    IF NOT EXISTS (
      SELECT FROM arena_ops.approved_scopes a
       WHERE a.scope_sha256=flash5[i][3]
         AND (a.purpose,a.slot_count,a.max_spend_microusd) =
             (format('SN71 base-skill Mistral 5 Flash %s %s canary, slots 0-1',flash5[i][1],flash5[i][2]),
              2,24000)
    ) OR NOT EXISTS (
      SELECT FROM arena_ops.approved_scopes a
       WHERE a.scope_sha256=flash5[i][4]
         AND (a.purpose,a.slot_count,a.max_spend_microusd) =
             (format('SN71 base-skill Mistral 5 Flash %s %s remainder, slots 2-%s',
                     flash5[i][1],flash5[i][2],flash5[i][5]::integer-1),
              flash5[i][5]::integer-2,(flash5[i][5]::integer-2)*12000)
    ) THEN
      RAISE EXCEPTION 'migration 1041 Mistral 5 Flash receipt drift for %',flash5[i][1];
    END IF;
  END LOOP;
  IF EXISTS (SELECT FROM arena_ops.approved_scopes a
              WHERE a.purpose LIKE registered AND a.enabled AND a.scope_sha256<>first_receipt) THEN
    RAISE EXCEPTION 'migration 1041 found another enabled Mistral 5 Flash scope';
  END IF;

  -- Do not activate after any selection, job, or preview/apply audit in these blocks.
  IF EXISTS (SELECT FROM public.collection_selected_slots
              WHERE batch_id IN ('pool-300adb9c520f1b6ba50a4f377939f2aac20e1e440418fc457adaf60387931bff',
                                 'pool-823c19a64caa4544de5d58283ed1f8285ea3ec3ef74306dc3c5249096046d749',
                                 'pool-428c599f754c9511bdeca9860ded99fcbac69c3f1b33189b5ab0b89085ea948e',
                                 'pool-9d8ffe49e4a176beb48521f9048831535c08ec5f4e64a5e4107aed12806e9ae3'))
     OR EXISTS (SELECT FROM public.collection_jobs
              WHERE batch_id IN ('pool-300adb9c520f1b6ba50a4f377939f2aac20e1e440418fc457adaf60387931bff',
                                 'pool-823c19a64caa4544de5d58283ed1f8285ea3ec3ef74306dc3c5249096046d749',
                                 'pool-428c599f754c9511bdeca9860ded99fcbac69c3f1b33189b5ab0b89085ea948e',
                                 'pool-9d8ffe49e4a176beb48521f9048831535c08ec5f4e64a5e4107aed12806e9ae3'))
     OR EXISTS (SELECT FROM arena_ops.priority_audit
              WHERE scope_sha256 IN (SELECT flash5[s.idx][3] FROM generate_subscripts(flash5,1) AS s(idx)
                                      UNION ALL
                                     SELECT flash5[s.idx][4] FROM generate_subscripts(flash5,1) AS s(idx))) THEN
    RAISE EXCEPTION 'migration 1041 Mistral 5 Flash has prior activity';
  END IF;

  UPDATE arena_ops.approved_scopes
     SET enabled=true
   WHERE scope_sha256=first_receipt AND NOT enabled
     AND purpose='SN71 base-skill Mistral 5 Flash F00328 300adb9c canary, slots 0-1'
     AND slot_count=2 AND max_spend_microusd=24000;

  SELECT count(*) INTO matched FROM arena_ops.approved_scopes
   WHERE enabled AND purpose LIKE registered;
  IF matched <> 1 OR NOT EXISTS (
    SELECT FROM arena_ops.approved_scopes
     WHERE enabled AND scope_sha256=first_receipt AND slot_count=2 AND max_spend_microusd=24000
  ) THEN
    RAISE EXCEPTION 'migration 1041 did not enable exactly the F00328 opening pair';
  END IF;
END $approve$;
COMMIT;
