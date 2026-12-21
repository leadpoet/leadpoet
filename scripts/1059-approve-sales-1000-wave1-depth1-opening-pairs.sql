-- Sales 1000 dev1, reviewed wave design c28a087e3d2dae90a6d3c592a4eb9529b7751d93bd7cb2e42611c97e38f37265.
-- Enable only the six matched wave-1 depth-1 opening pairs (12 slots total).
-- Migration 1058 registered the complete inventory disabled; this migration
-- neither selects slots nor claims or dispatches jobs.
BEGIN;
SET LOCAL search_path=pg_catalog;
SET LOCAL lock_timeout='5s';
SET LOCAL statement_timeout='60s';
SELECT pg_advisory_xact_lock(hashtextextended('lab-arena-claim-control',0));
SELECT pg_advisory_xact_lock(hashtextextended('collection_claim:finney:71',0));

DO $approve$
DECLARE
  registered constant text := 'Sales 1000 dev1 %';
  opening constant text[][] := ARRAY[
    ['pool-8c892773aa4cc966bffb29eb177ca6d0bde3efc1b6c57fb03304113f2c0bf30d',
     'thinkingmachines/inkling-2-mini','1186533872aa20f0352e888b5a1b2cf233bc277f77f4a1663bd154bb2833583f',
     'Sales 1000 dev1 wave 1 depth 1 thinkingmachines/inkling-2-mini 8c892773aa4c part 1','2978'],
    ['pool-c96a951302bd7ad75646c10c2f55997b18e65169b7c759032341d1f3635febc3',
     'meta/muse-glimmer-1.5','381d1a6e3fe2c2ea0124cb94cbde2da99b73f1d56ee40a8263ab2c5d279acf83',
     'Sales 1000 dev1 wave 1 depth 1 meta/muse-glimmer-1.5 c96a951302bd part 1','23816'],
    ['pool-3b60263b236ee1768a047bff2c33f9fe23f40fd537cab004ddc1d97c54fc1d12',
     'anthropic/claude-haiku-5.5','3bb4a098db12f580af01357e3d96dd46e42ae7c7f95ce37b35b40a8d472fc329',
     'Sales 1000 dev1 wave 1 depth 1 anthropic/claude-haiku-5.5 3b60263b236e part 1','48048'],
    ['pool-85fe22c87171a6232d4906bcae3d1d1f2c7e8d8e3cbecc2657c7af88d2091c2f',
     'anthropic/claude-sonnet-5.5','b14672b0093eda8230584494d25e31c0d17b71ae409accec75e387ca915aad2d',
     'Sales 1000 dev1 wave 1 depth 1 anthropic/claude-sonnet-5.5 85fe22c87171 part 1','192186'],
    ['pool-41f88e6ab6c7be7943430ec1a1117bd42fa41db666d4a9cc8f22d4c33a1708ec',
     'mistralai/mistral-5-nano','a655d9fbe975b4d0d9e8d2d89c4c4e46030bf0fc3ba5243f729e9d1a6d4dca5e',
     'Sales 1000 dev1 wave 1 depth 1 mistralai/mistral-5-nano 41f88e6ab6c7 part 1','3166'],
    ['pool-a4f9656e81754067913d42621527eb007563b61985c6af159db24ef914975c48',
     'deepseek/deepseek-v4.1-flash-1214','8d22030b1858bbed33915a7cfb314207fa86714ac8c70afaa7d6fe1f5ad10b7e',
     'Sales 1000 dev1 wave 1 depth 1 deepseek/deepseek-v4.1-flash-1214 a4f9656e8175 part 1','23816']
  ];
  batches text[] := ARRAY[]::text[];
  hashes text[] := ARRAY[]::text[];
  inventory_count integer;
  enabled_opening integer;
  inventory_digest text;
  i integer;
BEGIN
  IF to_regclass('arena_ops.approved_scopes') IS NULL
     OR to_regclass('arena_ops.priority_audit') IS NULL
     OR to_regclass('public.collection_selected_slots') IS NULL
     OR to_regclass('public.collection_jobs') IS NULL THEN
    RAISE EXCEPTION 'migration 1059 requires migration 1058 and the native priority operator';
  END IF;

  PERFORM 1 FROM arena_ops.approved_scopes
   WHERE purpose LIKE registered ORDER BY scope_sha256 FOR UPDATE;
  SELECT count(*) INTO inventory_count FROM arena_ops.approved_scopes WHERE purpose LIKE registered;
  IF inventory_count<>426 OR array_length(opening,1)<>6 THEN
    RAISE EXCEPTION 'migration 1059 requires the exact 426-scope migration 1058 inventory';
  END IF;
  SELECT encode(extensions.digest(
           jsonb_agg(jsonb_build_array(scope_sha256,purpose,slot_count,max_spend_microusd,false)
                     ORDER BY scope_sha256)::text,'sha256'),'hex')
    INTO inventory_digest
    FROM arena_ops.approved_scopes WHERE purpose LIKE registered;
  IF inventory_digest<>'ef44defda2582e5deb6baf4a2a4993a7b80663cbff0c6b3679c37090bcf127fe' THEN
    RAISE EXCEPTION 'migration 1059 disabled inventory digest differs';
  END IF;

  FOR i IN 1..array_length(opening,1) LOOP
    batches:=array_append(batches,opening[i][1]);
    hashes:=array_append(hashes,opening[i][3]);
    IF NOT EXISTS (
      SELECT FROM arena_ops.approved_scopes a
       WHERE a.scope_sha256=opening[i][3]
         AND (a.purpose,a.slot_count,a.max_spend_microusd)=
             (opening[i][4],2,opening[i][5]::bigint)
    ) THEN
      RAISE EXCEPTION 'migration 1059 opening receipt drift for %',opening[i][2];
    END IF;
  END LOOP;
  IF cardinality(ARRAY(SELECT DISTINCT v FROM unnest(hashes) v))<>6 THEN
    RAISE EXCEPTION 'migration 1059 opening receipts are not unique';
  END IF;

  SELECT count(*) INTO enabled_opening FROM arena_ops.approved_scopes
   WHERE scope_sha256=ANY(hashes) AND enabled;
  IF enabled_opening NOT IN (0,6)
     OR EXISTS (SELECT FROM arena_ops.approved_scopes
                WHERE purpose LIKE registered AND enabled AND scope_sha256<>ALL(hashes)) THEN
    RAISE EXCEPTION 'migration 1059 found an unexpected enabled Sales 1000 scope';
  END IF;
  IF EXISTS (SELECT FROM public.collection_selected_slots WHERE batch_id=ANY(batches))
     OR EXISTS (SELECT FROM public.collection_jobs WHERE batch_id=ANY(batches))
     OR EXISTS (SELECT FROM arena_ops.priority_audit WHERE scope_sha256=ANY(hashes)) THEN
    RAISE EXCEPTION 'migration 1059 opening pairs have prior activity';
  END IF;

  UPDATE arena_ops.approved_scopes SET enabled=true
   WHERE scope_sha256=ANY(hashes) AND NOT enabled;
  IF (SELECT count(*) FROM arena_ops.approved_scopes
       WHERE purpose LIKE registered AND enabled)<>6
     OR (SELECT count(*) FROM arena_ops.approved_scopes
          WHERE purpose LIKE registered AND NOT enabled)<>420
     OR (SELECT sum(slot_count) FROM arena_ops.approved_scopes
          WHERE purpose LIKE registered AND enabled)<>12
     OR (SELECT sum(max_spend_microusd) FROM arena_ops.approved_scopes
          WHERE purpose LIKE registered AND enabled)<>294010 THEN
    RAISE EXCEPTION 'migration 1059 did not enable exactly the six opening pairs';
  END IF;
END $approve$;
COMMIT;
