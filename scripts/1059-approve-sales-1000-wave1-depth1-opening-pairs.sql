-- Sales 1000 dev1, reviewed wave design c28a087e3d2dae90a6d3c592a4eb9529b7751d93bd7cb2e42611c97e38f37265.
-- Enable only the 30 matched wave-1 opening pairs across depths 1-5 (60 slots).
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
    ['pool-8c892773aa4cc966bffb29eb177ca6d0bde3efc1b6c57fb03304113f2c0bf30d','thinkingmachines/inkling-2-mini','1186533872aa20f0352e888b5a1b2cf233bc277f77f4a1663bd154bb2833583f','Sales 1000 dev1 wave 1 depth 1 thinkingmachines/inkling-2-mini 8c892773aa4c part 1','2978'],
    ['pool-c96a951302bd7ad75646c10c2f55997b18e65169b7c759032341d1f3635febc3','meta/muse-glimmer-1.5','381d1a6e3fe2c2ea0124cb94cbde2da99b73f1d56ee40a8263ab2c5d279acf83','Sales 1000 dev1 wave 1 depth 1 meta/muse-glimmer-1.5 c96a951302bd part 1','23816'],
    ['pool-3b60263b236ee1768a047bff2c33f9fe23f40fd537cab004ddc1d97c54fc1d12','anthropic/claude-haiku-5.5','3bb4a098db12f580af01357e3d96dd46e42ae7c7f95ce37b35b40a8d472fc329','Sales 1000 dev1 wave 1 depth 1 anthropic/claude-haiku-5.5 3b60263b236e part 1','48048'],
    ['pool-85fe22c87171a6232d4906bcae3d1d1f2c7e8d8e3cbecc2657c7af88d2091c2f','anthropic/claude-sonnet-5.5','b14672b0093eda8230584494d25e31c0d17b71ae409accec75e387ca915aad2d','Sales 1000 dev1 wave 1 depth 1 anthropic/claude-sonnet-5.5 85fe22c87171 part 1','192186'],
    ['pool-41f88e6ab6c7be7943430ec1a1117bd42fa41db666d4a9cc8f22d4c33a1708ec','mistralai/mistral-5-nano','a655d9fbe975b4d0d9e8d2d89c4c4e46030bf0fc3ba5243f729e9d1a6d4dca5e','Sales 1000 dev1 wave 1 depth 1 mistralai/mistral-5-nano 41f88e6ab6c7 part 1','3166'],
    ['pool-a4f9656e81754067913d42621527eb007563b61985c6af159db24ef914975c48','deepseek/deepseek-v4.1-flash-1214','8d22030b1858bbed33915a7cfb314207fa86714ac8c70afaa7d6fe1f5ad10b7e','Sales 1000 dev1 wave 1 depth 1 deepseek/deepseek-v4.1-flash-1214 a4f9656e8175 part 1','23816'],
    ['pool-6da354aa9a0a563d64446879ca2178d69a4b4ffbbc5e7a79b380774245929d5b','meta/muse-glimmer-1.5','b6f7a9e4a2a882d34fcf9a50628de5541dfb2bd535fb4900623b535a6b09c75c','Sales 1000 dev1 wave 1 depth 2 meta/muse-glimmer-1.5 6da354aa9a0a part 1','52644'],
    ['pool-fde361e62d7849d3dcff137d174c96fdedea09332ac0353db6870eb90f61c71c','anthropic/claude-haiku-5.5','5bb27e8aed2487a52cea186ac72874817b138e6e168f74e70531ce83cc623897','Sales 1000 dev1 wave 1 depth 2 anthropic/claude-haiku-5.5 fde361e62d78 part 1','104450'],
    ['pool-fcb62aa6020e0e65d301c5bb403b914c12bd6ed43cce820c42f327bb1f1a46c7','anthropic/claude-sonnet-5.5','c9fd7fbe38e2010e7290023842b19739462c3fa04961c60915705a2fdc2699de','Sales 1000 dev1 wave 1 depth 2 anthropic/claude-sonnet-5.5 fcb62aa6020e part 1','417794'],
    ['pool-ccf627a225de566a9bebdc9aafaf5ba0e851aa40b012731ef18a1323ce87054c','mistralai/mistral-5-nano','99fde2042a15960d57068c6854171c3d8a6b8ca9eef5b85150cc332ddf5a04b2','Sales 1000 dev1 wave 1 depth 2 mistralai/mistral-5-nano ccf627a225de part 1','7210'],
    ['pool-a8001c5bc04c3e3b685eafe688a7868d3ba1fe5096ccf5a122291644065dada5','deepseek/deepseek-v4.1-flash-1214','8f9e5c4c63681c52f463b14f573cd026a2dc9e15c4414cccc79ae0a306d75aff','Sales 1000 dev1 wave 1 depth 2 deepseek/deepseek-v4.1-flash-1214 a8001c5bc04c part 1','52644'],
    ['pool-a137debded0a8c964095742566f99a1fc1252a2a07a50f44281592f3cea43c92','thinkingmachines/inkling-2-mini','44bd91b6827fa4a1cf63dd759602c13abce65deb4880220d9cb4e0fe82494452','Sales 1000 dev1 wave 1 depth 2 thinkingmachines/inkling-2-mini a137debded0a part 1','6582'],
    ['pool-49a2d7257ad1072962b4324007715e76619eda491b7a7fd5c214bb40760893fa','anthropic/claude-haiku-5.5','884efd4b4b9ec1f5c24bc4e348d000773a2ce9ca446e4615f297932923e628ad','Sales 1000 dev1 wave 1 depth 3 anthropic/claude-haiku-5.5 49a2d7257ad1 part 1','169208'],
    ['pool-8c5fdb76ea82bd5d7567f85206f8d696aa716f76dfbbc891732752157108fd17','anthropic/claude-sonnet-5.5','6b40b5f4e2d2aa7c651db309df9bbc50d367ec999463493c6334f41ebc1d1e72','Sales 1000 dev1 wave 1 depth 3 anthropic/claude-sonnet-5.5 8c5fdb76ea82 part 1','676826'],
    ['pool-3d3b6427b6218c7751eb40cdc571389e7cb438e416c4118ec8e9326adb6d6285','mistralai/mistral-5-nano','5669dd4c97dee77161b9cfc47ad37d49417149428053e72c26a1184cbc0a96e5','Sales 1000 dev1 wave 1 depth 3 mistralai/mistral-5-nano 3d3b6427b621 part 1','12130'],
    ['pool-8dcb8fe2bcb472e370dbdce2c4e3625ecfcb9a1d28b9763ad02887b1e4a73748','deepseek/deepseek-v4.1-flash-1214','53e695e41f45cdf4a02fc7b51170a603947c1879d329bbca9b54da8781cad2d9','Sales 1000 dev1 wave 1 depth 3 deepseek/deepseek-v4.1-flash-1214 8dcb8fe2bcb4 part 1','86486'],
    ['pool-166df93f6af34d19273d0f9a60979a3a430783adbeca6c1921fd36743654576d','thinkingmachines/inkling-2-mini','d6a630044fcc555cda0041b9e61a89ede6bd50a2d8ed88d81827751b5f2b1b8d','Sales 1000 dev1 wave 1 depth 3 thinkingmachines/inkling-2-mini 166df93f6af3 part 1','10814'],
    ['pool-8d34972bb025fc1364ad49858640c1a58b9c9e17ee5634572e64e6decd88df50','meta/muse-glimmer-1.5','2259707ed9db145b26e5a0c6f90b7ad30b4c810283bba772784956be6331da39','Sales 1000 dev1 wave 1 depth 3 meta/muse-glimmer-1.5 8d34972bb025 part 1','86486'],
    ['pool-d64e470bad9491a804348186551589c03d2dbe06fc69836d324cef965be8d3d2','anthropic/claude-sonnet-5.5','f8e3e90874ec5b2d5c5467748b6974b6fb470a9ed35054711adfda3f6d47c706','Sales 1000 dev1 wave 1 depth 4 anthropic/claude-sonnet-5.5 d64e470bad94 part 1','969282'],
    ['pool-4c6691dcc8118711ac1efdae364e6d35d2d71979ccfa838b48f34ad1f26de7dc','mistralai/mistral-5-nano','342d08775df013e6f6514c6ce53a500ac2f025c5d585e9965675978a506253a2','Sales 1000 dev1 wave 1 depth 4 mistralai/mistral-5-nano 4c6691dcc811 part 1','17928'],
    ['pool-220540557db6c917e4871cdd9daf37bd05acf23ba55a8ef822814fd7348ac565','deepseek/deepseek-v4.1-flash-1214','139906c788d32d31ea4b398f5918d7d1704c680ac794b86131237799e1ab1dca','Sales 1000 dev1 wave 1 depth 4 deepseek/deepseek-v4.1-flash-1214 220540557db6 part 1','125342'],
    ['pool-bba657f75cc10c18d711138001358547d1e775055a32a9fc89ab51df97ec62fc','thinkingmachines/inkling-2-mini','9308583f99cdde2feba5353bc56868a2d266d7103358298c534e032b965e3497','Sales 1000 dev1 wave 1 depth 4 thinkingmachines/inkling-2-mini bba657f75cc1 part 1','15672'],
    ['pool-897b36a889aaa4820d8ad52d97d9e467b4971eb73c96cab6451174308992d9ff','meta/muse-glimmer-1.5','82718056017c5a8e300c93487acd62c8ed3e91680677f0f546fdd5c39e40b76f','Sales 1000 dev1 wave 1 depth 4 meta/muse-glimmer-1.5 897b36a889aa part 1','125342'],
    ['pool-36d7580c81cba1633fcc5206b65b74eaaa0167e698ab77e3865d9bc8633a0f11','anthropic/claude-haiku-5.5','eeddae2d29f3bd8c450ed255a1c919d9444421c961a6dfb67227f20ff6faed81','Sales 1000 dev1 wave 1 depth 4 anthropic/claude-haiku-5.5 36d7580c81cb part 1','242322'],
    ['pool-74abdc5f31c9f6beeeac91e73fc025b239fd8c82fd5388cc75ad1c0e67dbdeff','mistralai/mistral-5-nano','ade0b16b005cbd9193bb0a436a6f7d9cd13b9d7f41607db910e540c7ba80fa38','Sales 1000 dev1 wave 1 depth 5 mistralai/mistral-5-nano 74abdc5f31c9 part 1','24604'],
    ['pool-f3ebeaf064ba960f7a9c2981ccdf77b42233a957284e91701e110e2ce1fddc4e','deepseek/deepseek-v4.1-flash-1214','4f27e262cf396985a00375609b36b6025f4b0bc024a85584eda071323b15010b','Sales 1000 dev1 wave 1 depth 5 deepseek/deepseek-v4.1-flash-1214 f3ebeaf064ba part 1','169212'],
    ['pool-06af2a1072ca2c9b9b7325a24f5aefef058feb953cb7e1d2b5d7cb8031423fd8','thinkingmachines/inkling-2-mini','d7b5d8db3effbf25c88978be4d2ee3515ab514b98f3ff39ed4a13e0d4f8ec29b','Sales 1000 dev1 wave 1 depth 5 thinkingmachines/inkling-2-mini 06af2a1072ca part 1','21156'],
    ['pool-7f3e913f831fe76e65ed03e3c63465d9dc6af5bac751e8846359f59ff7e9fe8e','meta/muse-glimmer-1.5','9e27320c6de535527e690da18e7b2f92183b5777d55d54d2483c72f2cc101025','Sales 1000 dev1 wave 1 depth 5 meta/muse-glimmer-1.5 7f3e913f831f part 1','169212'],
    ['pool-87f5036ddd0ecb39d3ac3a58f5291c7e3203b844866359c865117bac9d2d57ab','anthropic/claude-haiku-5.5','05e60922332b2e0723ad8d08cff4f3457f0d4e99a7052c01b01bb792221524d3','Sales 1000 dev1 wave 1 depth 5 anthropic/claude-haiku-5.5 87f5036ddd0e part 1','323792'],
    ['pool-b8da9e7b9aab6312ec6ff769e5d59cb809cd4008a047eab2d0c1519103fe7f25','anthropic/claude-sonnet-5.5','03b5c31a2f4f102d3e5eaa416e7e8e5d2a92eb9a0b793f78b04c96f86eb2641e','Sales 1000 dev1 wave 1 depth 5 anthropic/claude-sonnet-5.5 b8da9e7b9aab part 1','1295160'],
  ];
  batches text[] := ARRAY[]::text[];
  hashes text[] := ARRAY[]::text[];
  all_batches text[];
  all_hashes text[];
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
  SELECT count(*),array_agg(scope_sha256 ORDER BY scope_sha256)
    INTO inventory_count,all_hashes
    FROM arena_ops.approved_scopes WHERE purpose LIKE registered;
  SELECT array_agg(batch_id ORDER BY batch_id) INTO all_batches
    FROM public.collection_batches WHERE scenario_ids->>0 LIKE 'Sales1000w%';
  IF inventory_count<>426 OR coalesce(cardinality(all_hashes),0)<>426
     OR coalesce(cardinality(all_batches),0)<>90 OR array_length(opening,1)<>30 THEN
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
    IF NOT opening[i][1]=ANY(all_batches) OR NOT EXISTS (
      SELECT FROM arena_ops.approved_scopes a
       WHERE a.scope_sha256=opening[i][3]
         AND (a.purpose,a.slot_count,a.max_spend_microusd)=
             (opening[i][4],2,opening[i][5]::bigint)
    ) THEN
      RAISE EXCEPTION 'migration 1059 opening receipt drift for %',opening[i][2];
    END IF;
  END LOOP;
  IF cardinality(ARRAY(SELECT DISTINCT v FROM unnest(hashes) v))<>30
     OR cardinality(ARRAY(SELECT DISTINCT v FROM unnest(batches) v))<>30 THEN
    RAISE EXCEPTION 'migration 1059 opening receipts are not unique';
  END IF;

  SELECT count(*) INTO enabled_opening FROM arena_ops.approved_scopes
   WHERE scope_sha256=ANY(hashes) AND enabled;
  IF enabled_opening NOT IN (0,30)
     OR EXISTS (SELECT FROM arena_ops.approved_scopes
                WHERE purpose LIKE registered AND enabled AND scope_sha256<>ALL(hashes)) THEN
    RAISE EXCEPTION 'migration 1059 found an unexpected enabled Sales 1000 scope';
  END IF;
  IF EXISTS (SELECT FROM public.collection_selected_slots WHERE batch_id=ANY(all_batches))
     OR EXISTS (SELECT FROM public.collection_jobs
                WHERE batch_id=ANY(all_batches) OR scenario_id ~* '^sales[-_]?1000')
     OR EXISTS (SELECT FROM arena_ops.priority_audit WHERE scope_sha256=ANY(all_hashes)) THEN
    RAISE EXCEPTION 'migration 1059 Sales 1000 cohort has prior activity';
  END IF;

  UPDATE arena_ops.approved_scopes SET enabled=true
   WHERE scope_sha256=ANY(hashes) AND NOT enabled;
  IF (SELECT count(*) FROM arena_ops.approved_scopes
       WHERE purpose LIKE registered AND enabled)<>30
     OR (SELECT count(*) FROM arena_ops.approved_scopes
          WHERE purpose LIKE registered AND NOT enabled)<>396
     OR (SELECT sum(slot_count) FROM arena_ops.approved_scopes
          WHERE purpose LIKE registered AND enabled)<>60
     OR (SELECT sum(max_spend_microusd) FROM arena_ops.approved_scopes
          WHERE purpose LIKE registered AND enabled)<>5476308 THEN
    RAISE EXCEPTION 'migration 1059 did not enable exactly the wave-1 canary pairs';
  END IF;
END $approve$;
COMMIT;
