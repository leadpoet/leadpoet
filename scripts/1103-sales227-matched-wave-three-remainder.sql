-- Sales 1000 #227 corrected wave 3 remainder. No selection or retries.
-- Prior unsuccessful exchanges remain in the original ledger, including late bills.
BEGIN;
SET LOCAL search_path=pg_catalog;
SET LOCAL lock_timeout='5s';
SET LOCAL statement_timeout='60s';
SELECT pg_advisory_xact_lock(hashtextextended('lab-arena-claim-control',0));
SELECT pg_advisory_xact_lock(hashtextextended('collection_claim:finney:71',0));
DO $release$
DECLARE
  prior constant text[] := ARRAY[
    'pool-06af2a1072ca2c9b9b7325a24f5aefef058feb953cb7e1d2b5d7cb8031423fd8',
    'pool-0d486567e3b4a28ae8430347cd8c2e8d05e3a4b77b1b9c2fdb0497fc2ffcec9c',
    'pool-0f48512b893964007b9302deae1aa2a707be6cca7798988541826189533789e6',
    'pool-166df93f6af34d19273d0f9a60979a3a430783adbeca6c1921fd36743654576d',
    'pool-1d8134c50d267b9fa34f3784fe15de204cfaa1afcab11499c45ffa36234bb4e9',
    'pool-218bae2056469216e87bfa2b5540529cb661a4db2f2a56edc26844a0915c864a',
    'pool-220540557db6c917e4871cdd9daf37bd05acf23ba55a8ef822814fd7348ac565',
    'pool-36d7580c81cba1633fcc5206b65b74eaaa0167e698ab77e3865d9bc8633a0f11',
    'pool-36e940011cb14e64dee84ed3b890f5a57ac474853dd3ad8090668ea92065c100',
    'pool-38f70eb8baa3619d0ae852b89bab67ae8cd7c0a03a80732b4dcb14222e9da2eb',
    'pool-3b60263b236ee1768a047bff2c33f9fe23f40fd537cab004ddc1d97c54fc1d12',
    'pool-3d3b6427b6218c7751eb40cdc571389e7cb438e416c4118ec8e9326adb6d6285',
    'pool-41f88e6ab6c7be7943430ec1a1117bd42fa41db666d4a9cc8f22d4c33a1708ec',
    'pool-42a31a474a341bdf387bde263cd30a458dce67e160d906b2cc2af19dc0044ffe',
    'pool-49a2d7257ad1072962b4324007715e76619eda491b7a7fd5c214bb40760893fa',
    'pool-4c6691dcc8118711ac1efdae364e6d35d2d71979ccfa838b48f34ad1f26de7dc',
    'pool-558428098f758f492873db334473aa23756423b94955949490b9b8b3616871ce',
    'pool-59eefdb0cd599d1e934b010f2882fd31db860e2a0b1d7a4fe77589f7d167d0a8',
    'pool-62525f345636d7136f0061742c158019deebe88adb413597df70c33417cf2ef1',
    'pool-6da354aa9a0a563d64446879ca2178d69a4b4ffbbc5e7a79b380774245929d5b',
    'pool-6f2e17ea5a6ce2fef2783f81a02cb6a31e6384614142c5d790766f1afe6d94f3',
    'pool-74abdc5f31c9f6beeeac91e73fc025b239fd8c82fd5388cc75ad1c0e67dbdeff',
    'pool-7ad8473c8ccce369cd1021174029d4bb7ff45bfd67fb760b1dfee12d8178b307',
    'pool-7f3e913f831fe76e65ed03e3c63465d9dc6af5bac751e8846359f59ff7e9fe8e',
    'pool-82f84f270df47ca35023dc951329d0aaf949764acd9f80bcb9ff75dd6ce74bc8',
    'pool-85fe22c87171a6232d4906bcae3d1d1f2c7e8d8e3cbecc2657c7af88d2091c2f',
    'pool-87f5036ddd0ecb39d3ac3a58f5291c7e3203b844866359c865117bac9d2d57ab',
    'pool-897b36a889aaa4820d8ad52d97d9e467b4971eb73c96cab6451174308992d9ff',
    'pool-8c5fdb76ea82bd5d7567f85206f8d696aa716f76dfbbc891732752157108fd17',
    'pool-8c892773aa4cc966bffb29eb177ca6d0bde3efc1b6c57fb03304113f2c0bf30d',
    'pool-8d34972bb025fc1364ad49858640c1a58b9c9e17ee5634572e64e6decd88df50',
    'pool-8dcb8fe2bcb472e370dbdce2c4e3625ecfcb9a1d28b9763ad02887b1e4a73748',
    'pool-a0502ae6e90459faf954cf303a61046c703ac7e9f4f67ee058a3685410f2c313',
    'pool-a137debded0a8c964095742566f99a1fc1252a2a07a50f44281592f3cea43c92',
    'pool-a28d5bf9f787f7cc58a901f5acb956215588a7367d33afe72dee409a9ea470d1',
    'pool-a4f9656e81754067913d42621527eb007563b61985c6af159db24ef914975c48',
    'pool-a6b5a13b524c621f928f07d7f2da65e635a07a128d482f87e271cd6b981a8c42',
    'pool-a8001c5bc04c3e3b685eafe688a7868d3ba1fe5096ccf5a122291644065dada5',
    'pool-b0c203c0e2c309ab9d298ed7917dd036620cb4649aa52a03346b65d8a2f13cf1',
    'pool-b8da9e7b9aab6312ec6ff769e5d59cb809cd4008a047eab2d0c1519103fe7f25',
    'pool-ba1cb60c433438035ea5611ff79ae82cb79aab729269bfd619a60ab052a0f531',
    'pool-bba657f75cc10c18d711138001358547d1e775055a32a9fc89ab51df97ec62fc',
    'pool-be07945c650d12dd9e477357374bcff173cc1ee36f7641c065e7eefe699ffb61',
    'pool-c1d493d7592b9cae28a330e2730f58ad798099256434effa3e401815815759b6',
    'pool-c96a951302bd7ad75646c10c2f55997b18e65169b7c759032341d1f3635febc3',
    'pool-c9deac3748c8e32e28094158bf313b9ccea0074f1e9e4061cf4d27b6af5ff0e4',
    'pool-ca858b6472657fe7384abb670e9528f854107d000c4395a2c8b6fcf63b0ff546',
    'pool-cafca740e7311ba25ba393595907dc793122ae462b09ca201f696d00ed182901',
    'pool-cc6029230c1085b039a4a38ecafdfe4dc306c80c00e54a5752e212796ce4cbd2',
    'pool-ccf627a225de566a9bebdc9aafaf5ba0e851aa40b012731ef18a1323ce87054c',
    'pool-d290101e465334dee41adf631b9b2635016e7074a50085f4d3e25ea16bc9df12',
    'pool-d64e470bad9491a804348186551589c03d2dbe06fc69836d324cef965be8d3d2',
    'pool-e91d2b78871773de378bb0cffa1ac37da96b3a9f3e7ae005d4cc74db61416220',
    'pool-f3ebeaf064ba960f7a9c2981ccdf77b42233a957284e91701e110e2ce1fddc4e',
    'pool-f5ad566b223cef9e03810b3bc447e3ae756941c77a29b1e604fb61f552e80ad4',
    'pool-f8a5d601dd32cae29994246c4bbd76ffcd383184d14c1cfb6d134cfd1140c289',
    'pool-f940095640f27c9a074545e7b05236da96d0a0decd338256cef79b3e2c78dd64',
    'pool-fcb62aa6020e0e65d301c5bb403b914c12bd6ed43cce820c42f327bb1f1a46c7',
    'pool-fd8d1f8fc5861a97f769e6c02792215e60da3c3cc45a0b59b8299bc776b8817d',
    'pool-fde361e62d7849d3dcff137d174c96fdedea09332ac0353db6870eb90f61c71c'];
  next_wave constant text[] := ARRAY[
    'pool-11f90896c40d8b968a5985620652a61f55c9b702ca54e6c77fba460c52a2d0b5',
    'pool-12313739c50547448aadd1a0d21ab22e3867e9796fb12d4c60cee204145c82c2',
    'pool-13dbd0018c18c18eb4e8c0077aba2e82012ae3d4f678817083f88e0cd261a165',
    'pool-26ea60babf759382f9cdc5773e849530810f4089db0e4a633e5b150b1bac0914',
    'pool-2e54f84f6749027a4dc7b00000aa00417a55c1f171aab468d8f4c59eec6ff5e0',
    'pool-30b54ab0d787d1a84fe8c193dc4e57af8fca2fa06227cda03cdd5967fdaf888d',
    'pool-3d2854b805874fa229db1561ef1359c61d771d9a2e1e69125cbdb318672c8207',
    'pool-4bfe0dd52943f2d7f2a9dc974b87440a05b1b7d5272bec363ecf53ccc7a65661',
    'pool-5690d54a29d13f8d72268396c3042319a8d5637584945f1364abddfb6a5f8478',
    'pool-61010b6635cad14a4c076c6a55f0565b5769771c771ddb26a79aa539fe42d67f',
    'pool-64608552a2ec2d92e7525cdf9fcedc003230168d54b55773a70032c15cdb94e2',
    'pool-662cfe71e6d05c63b88958284e64add7cfe8e9a08e535b2fd564767f4596a947',
    'pool-71a30ca58edb30cdeb4a63f3c0159ca838cfd0742668ff1a8f213c6f3e9545d4',
    'pool-74b473b70db89e021f065f8387b1f29410f10a319ca55a9c6a2fcebffbd2f9f2',
    'pool-74f4344e9242b2ca0f245d5513dc68354842045fccfe801acf45cb46c8ec157e',
    'pool-799e56727b37f162577a936dd9904818512ba3adc6badc2203f01a1005917b2b',
    'pool-9388414135e26f597842e8c55b35033eaaeb47cb38b4dfa31cec0174e86d5e2d',
    'pool-9b50aa04d71486aec0a1b5e1b98baa409054d1a7ffb186becb66b947c2d5b25b',
    'pool-ab0b5aa8d87422d12ef35b310d7c1a13650b47e5ab615d796e32360297b18181',
    'pool-b13a6d27ce82051725d916a43f5146904c9e722c73f45db75838f1e85b1cbf01',
    'pool-b2205ffbaf5ba0382ee2e6da92d42434c2a6be47d5da9551bbc0aab5c6c33bea',
    'pool-b82c96f040769bb4a320e4ce36402f0e7803ab477cc4a94e22861b18e63f119b',
    'pool-bf01a66041ba1e9f0cde33cdb78f05d3081b286e12f51301feab52b4136c54a3',
    'pool-c42bb26e6ecd534207a07d722674f43059e1b80ef4bf490e66b4a0b973de5d41',
    'pool-c84d1bc758fcd48c1546676ee75379fc9995946e33fddf8cf194f1a84f88e06a',
    'pool-d59993db97e9a72520e07e9f4e8058be0d1f699e78df6f02814d6d7bb5ed6cb6',
    'pool-d6fcb5d42578b9c19285a4453ddbff008859e519111acd47ff77119372c92f2d',
    'pool-d74452ec6609efca734e35a717d209f613de63fd785300e0b6f5daa0ee3cf961',
    'pool-dda327e030d45cf9e1bd7797b72847c93c20db1e74e4567284b63bd8887c1d94',
    'pool-ea0e2fdc4c37e6d1082f1c47406efe4aa646acf6a2ba919a7c8ff874313d885a'];
  targets text[];
  encoded text;
  changed integer;
BEGIN
  PERFORM 1 FROM arena_ops.approved_scopes WHERE purpose LIKE 'Sales 1000 dev1 %'
    ORDER BY scope_sha256 FOR UPDATE;
  SELECT array_agg(scope_sha256 ORDER BY scope_sha256 COLLATE "C"),
         encode(sha256(convert_to(string_agg(scope_sha256||':'||slot_count||':'||max_spend_microusd||';',
            '' ORDER BY scope_sha256 COLLATE "C"),'UTF8')),'hex')
    INTO targets, encoded FROM arena_ops.approved_scopes
   WHERE purpose LIKE 'Sales 1000 dev1 corrected source 710f23f26484a49f71d22547100812c91faeea7a wave 3 %'
     AND purpose NOT LIKE '% part 1';
  IF cardinality(targets) IS DISTINCT FROM 162
    OR encoded IS DISTINCT FROM '0c60ca29ec7cba1ee7677de137db9469499f2ae7b6c6f57fe4a149c6a72b1d0c'
    OR (SELECT count(*) FROM public.collection_evaluation_rosters WHERE batch_id=ANY(prior||next_wave))<>90
    OR EXISTS (SELECT FROM arena_ops.priority_audit WHERE scope_sha256=ANY(targets))
    OR (SELECT count(*) FROM arena_ops.approved_scopes WHERE purpose LIKE 'Sales 1000 dev1 % wave 3 %'
        AND enabled AND NOT scope_sha256=ANY(targets))<>30
  THEN RAISE EXCEPTION 'Sales 1000 wave 3 scope mismatch'; END IF;

  IF (SELECT count(*) FROM public.collection_selected_slots WHERE batch_id=ANY(prior))<>3000
    OR (SELECT count(*) FROM public.collection_jobs WHERE batch_id=ANY(prior))<>3000
    OR (SELECT count(*) FROM public.collection_jobs WHERE batch_id=ANY(prior) AND attempt=1
         AND status='failed' AND finished_at IS NOT NULL)<>32
    OR (SELECT count(*) FROM public.collection_jobs WHERE batch_id=ANY(prior) AND attempt=1
         AND status='accepted' AND artifact_sha256 IS NOT NULL AND finished_at IS NOT NULL)<>2968
    OR (SELECT count(*) FROM public.collection_selected_slots WHERE batch_id=ANY(next_wave))<>60
    OR (SELECT count(*) FROM public.collection_jobs WHERE batch_id=ANY(next_wave))<>60
    OR (SELECT count(*) FROM public.collection_jobs WHERE batch_id=ANY(next_wave)
         AND slot IN (0,1) AND attempt=1 AND status='accepted'
         AND artifact_sha256 IS NOT NULL AND finished_at IS NOT NULL)<>60
    OR EXISTS (SELECT FROM unnest(next_wave) AS t(bid) WHERE true
               AND public.collection_evaluation_canary_complete_v1(bid) IS NOT TRUE)
  THEN RAISE EXCEPTION 'Sales 1000 prior coverage or openings differ'; END IF;

  -- Bind the exact 39 original signed receipts including seven successes.
  SELECT encode(sha256(convert_to(string_agg(pin,'' ORDER BY pin COLLATE "C"),'UTF8')),'hex')
    INTO encoded FROM (
      SELECT encode(sha256(convert_to(d.receipt::text,'UTF8')),'hex') AS pin
      FROM public.collection_jobs j JOIN public.collection_vault_dispatches d USING(job_id)
      WHERE j.batch_id=ANY(prior) AND j.status='failed'
    ) frozen;
  IF encoded IS DISTINCT FROM 'e3de948583f080185441f358707d1e01ca50a925e9bcbe0a751075edc7b2257e'
    OR (SELECT count(*) FROM public.collection_jobs j JOIN public.collection_calls c USING(job_id)
        WHERE j.batch_id=ANY(prior) AND j.status='failed')<>39
    OR EXISTS (SELECT FROM public.collection_jobs j
        LEFT JOIN public.collection_calls c USING(job_id)
        LEFT JOIN public.collection_vault_dispatches d USING(job_id,request_id)
        LEFT JOIN public.collection_call_receipts r USING(job_id,request_id)
        WHERE j.batch_id=ANY(prior||next_wave)
        AND (d.receipt IS NULL OR r.http_status IS NULL
          OR d.receipt#>>'{document,request_sha256}' IS DISTINCT FROM c.request_hash
          OR d.receipt#>>'{document,response_sha256}' IS DISTINCT FROM r.response_hash
          OR d.receipt#>>'{document,standing_job}' IS DISTINCT FROM j.job_id::text
          OR d.receipt#>>'{document,standing_request}' IS DISTINCT FROM c.request_id
          OR d.receipt#>>'{document,response_status}' IS DISTINCT FROM r.http_status::text
          OR (j.status='accepted' AND r.http_status<>200)
          OR (r.http_status=200 AND (r.cost_microusd IS NULL OR r.cost_microusd<=0 OR r.cost_microusd>c.reserved_microusd))))
  THEN RAISE EXCEPTION 'Sales 1000 original signed evidence or new billing differs'; END IF;

  UPDATE arena_ops.approved_scopes SET enabled=true WHERE scope_sha256=ANY(targets) AND NOT enabled;
  GET DIAGNOSTICS changed=ROW_COUNT;
  IF changed NOT IN (0,162) THEN RAISE EXCEPTION 'Sales 1000 partial release'; END IF;
END $release$;
COMMIT;
