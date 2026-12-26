-- Muse CL (glimmer-contract-read-2026-12-26). Register 600 slots, 60 disabled scopes. No selection or opening.
BEGIN;
SET LOCAL search_path=pg_catalog;
SET LOCAL lock_timeout='5s';
SET LOCAL statement_timeout='60s';
SELECT pg_advisory_xact_lock(hashtextextended('lab-arena-claim-control',0));
SELECT pg_advisory_xact_lock(hashtextextended('collection_refill:finney:71',0));
SELECT pg_advisory_xact_lock(hashtextextended('collection_claim:finney:71',0));

CREATE TEMP TABLE eval_muse_acl ON COMMIT DROP AS
 SELECT nspacl,has_schema_privilege('lab_arena_owner','public','CREATE') AS had_create
 FROM pg_namespace WHERE nspname='public';
GRANT CREATE ON SCHEMA public TO lab_arena_owner;

CREATE TEMP TABLE eval_muse_windows (
  scope_sha256 text PRIMARY KEY CHECK(scope_sha256 ~ '^[0-9a-f]{64}$'),
  batch_id text NOT NULL, purpose text NOT NULL, slot_count integer NOT NULL,
  max_spend_microusd bigint NOT NULL, opening boolean NOT NULL,
  UNIQUE(batch_id,purpose)
) ON COMMIT PRESERVE ROWS;

DO $register$
DECLARE
  source_commit constant text := '550c40c6083b0065059005cc69735e53f9ecd516';
  terms constant text := 'sha256:1655fcba4ba721aa1559c073e1430853450b1771ebf2dea7c74c5a74c4768df1';
  model_id constant text := 'meta/muse-glimmer-1.5';
  route_id constant text := 'deepinfra/fp4';
  slot_cap constant bigint := 22500;
  caps jsonb; routes jsonb; zero_prices jsonb;
  -- Insert before 1121's final roster. Preserve all other approvals.
  last_pin constant text := quote_literal('pool-cb457c8d89772280eab9f0ba5cba098e49311a2e4903a986f429dfa55715161d');
  raw bytea; doc jsonb; r record; fn regprocedure; expected integer; registered integer;
  names text[] := '{}'; suffix text; scenarios jsonb; models_list jsonb;
  sizes text := ''; depths text := ''; predicates text := '';
  body text; attrs jsonb; patched text; anchor text; revised text;
  before_size constant text := ' WHEN b.batch_id='||last_pin||' THEN total<>20';
  before_depth constant text := ' WHEN b.batch_id='||last_pin||' THEN 1';
BEGIN
  raw := convert_to($pins${"batches":[{"batch":"pool-da86f16c2d6bbd7d21efe63dec8a02d71980c61b15dd3888c1c17b14acd2541e","canary":{"max_spend_microusd":45000,"scope_sha256":"16ff8750e560a5fe609ffe55aaf5401ad26dbff35e376cd5ebb64533a25912d4","slot_count":2,"start":0,"stop":2},"held":{"max_spend_microusd":405000,"scope_sha256":"4ba8a162ff933d694d1d63e93fde1fb086409111089f33219b336b6a4dcdbb5d","slot_count":18,"start":2,"stop":20},"model":"meta/muse-glimmer-1.5","prefix":"CL000","repeat":1,"route":"deepinfra/fp4","slots":20},{"batch":"pool-c16d95e33dd42a22c8049ac0b0d197f3e7672ee9ccdee6d33d3539f187a15b15","canary":{"max_spend_microusd":45000,"scope_sha256":"f30a073bf4c001c14f728da64121989b7983fe7edfc695984fe086a561a6a83d","slot_count":2,"start":0,"stop":2},"held":{"max_spend_microusd":405000,"scope_sha256":"45c38586e6d2650cbefb7bd1bba331c7cf98ae0e64eb5f0f070b8f0393b33aab","slot_count":18,"start":2,"stop":20},"model":"meta/muse-glimmer-1.5","prefix":"CL001","repeat":1,"route":"deepinfra/fp4","slots":20},{"batch":"pool-9266e5836a1ab041b02850877d3421ae35f78fb313cce43a71bc7705c9758b1d","canary":{"max_spend_microusd":45000,"scope_sha256":"0c0cbedab15fcd85df605f134fdaaa690dbb535f374ded54c2f8002d2d8c6a44","slot_count":2,"start":0,"stop":2},"held":{"max_spend_microusd":405000,"scope_sha256":"f259820270126faef5ddb726dfe093897af9d0fcf023cbe0923e09518be20f91","slot_count":18,"start":2,"stop":20},"model":"meta/muse-glimmer-1.5","prefix":"CL002","repeat":1,"route":"deepinfra/fp4","slots":20},{"batch":"pool-391cf2fd83f29a9d68139fdc8f8d1379b2756fc4636a1d3d0c8eac13b107ac58","canary":{"max_spend_microusd":45000,"scope_sha256":"796a386003edabd732d2dce1b1394c1008fe0e24e58be9cf18d922a76eeeea57","slot_count":2,"start":0,"stop":2},"held":{"max_spend_microusd":405000,"scope_sha256":"3954f0ac0f998cc55905552fb50fcf3caf4b3e8184daba9cad68850a7d5a2e75","slot_count":18,"start":2,"stop":20},"model":"meta/muse-glimmer-1.5","prefix":"CL003","repeat":1,"route":"deepinfra/fp4","slots":20},{"batch":"pool-de0b491479e187c6b6249f039a129e1e26b6c12299f677e3ac52a0052c25f42f","canary":{"max_spend_microusd":45000,"scope_sha256":"a7bf71aa0b507fd55ff3597e11e6c1587bfae92ed94640d9bd06536d903d414e","slot_count":2,"start":0,"stop":2},"held":{"max_spend_microusd":405000,"scope_sha256":"3ba1beb86cafcd6cf88d24dfe147377ad45927efe87b9b6712a41466514c4918","slot_count":18,"start":2,"stop":20},"model":"meta/muse-glimmer-1.5","prefix":"CL004","repeat":1,"route":"deepinfra/fp4","slots":20},{"batch":"pool-8e0b293a4ca47c4b7aa8ef2e06197b5836acbc2b803dc90c1209c837ea631f48","canary":{"max_spend_microusd":45000,"scope_sha256":"144c68a5cb51fe5a8b0242bc8b29f80b26abdf12b292c82e8c2ece48ede56713","slot_count":2,"start":0,"stop":2},"held":{"max_spend_microusd":405000,"scope_sha256":"9c853687f049163c14d1d723df54a8aa4436b2b525af25a69508cdece8f7030f","slot_count":18,"start":2,"stop":20},"model":"meta/muse-glimmer-1.5","prefix":"CL005","repeat":1,"route":"deepinfra/fp4","slots":20},{"batch":"pool-81272bc67edec834ce21e85deeff636eed1c05eac7c9572849c5c685c8ab2b50","canary":{"max_spend_microusd":45000,"scope_sha256":"b54f78c4616a9444af12e2ec5455f2c367957001c9e60a6bf5e1a5300488348f","slot_count":2,"start":0,"stop":2},"held":{"max_spend_microusd":405000,"scope_sha256":"f8f18059a459b557f3970bccea1a9da9f720fc9b0e830bdace9d416dfecac49b","slot_count":18,"start":2,"stop":20},"model":"meta/muse-glimmer-1.5","prefix":"CL006","repeat":1,"route":"deepinfra/fp4","slots":20},{"batch":"pool-2864001d68382759958020dc0bd79b16668ac17e73a46fc7037a44c724cdf190","canary":{"max_spend_microusd":45000,"scope_sha256":"9f8e3322ddb60432a92f2c59d6fb9e4752cbf3ac9e24f23a51f71f564a6e290e","slot_count":2,"start":0,"stop":2},"held":{"max_spend_microusd":405000,"scope_sha256":"f7cfe07ae8d1c7b838b242a65111aaf5712b95ae4bf2fae0e9cfe15a98d96ff0","slot_count":18,"start":2,"stop":20},"model":"meta/muse-glimmer-1.5","prefix":"CL007","repeat":1,"route":"deepinfra/fp4","slots":20},{"batch":"pool-9aa925dc7c4901c18e7f034e0bf214997eb14a4ca75dfb6cb01ee233c2903c52","canary":{"max_spend_microusd":45000,"scope_sha256":"d208fde4ed6a2edeb2ed9b371a9b9d15d386567844c40d72b257a60851bb3e1a","slot_count":2,"start":0,"stop":2},"held":{"max_spend_microusd":405000,"scope_sha256":"9d01e1aac32ee616e62107e4c7c408fc96f7c54a39007844dd017d59e893f25b","slot_count":18,"start":2,"stop":20},"model":"meta/muse-glimmer-1.5","prefix":"CL008","repeat":1,"route":"deepinfra/fp4","slots":20},{"batch":"pool-af1a988985feac2c99180bf58eb3661de74a710d3d38420b184e9d24c4517fe0","canary":{"max_spend_microusd":45000,"scope_sha256":"c79cc4b3fcfcc47bdbd45398f5d2f97f5667ea8f26cb51fd7a84ac9141b843d1","slot_count":2,"start":0,"stop":2},"held":{"max_spend_microusd":405000,"scope_sha256":"0c82ee3cc0a7b2060aed9f971f7f263ad1579e41faa16f077f3dd2b23cfe5e85","slot_count":18,"start":2,"stop":20},"model":"meta/muse-glimmer-1.5","prefix":"CL009","repeat":1,"route":"deepinfra/fp4","slots":20},{"batch":"pool-a9dc72444a8818cc0704ef65ee22a76e695a7401c9bbab5e4625b9f1c5411698","canary":{"max_spend_microusd":45000,"scope_sha256":"6302ea4e36c9ff3e21b0ef62dd914ac48f0540238aa4e36b9f199d776582c73d","slot_count":2,"start":0,"stop":2},"held":{"max_spend_microusd":405000,"scope_sha256":"8d94d9beb1c5a3901f80ea1cbf9ae2ceb3a770c9c0bb09d274ff278b5df6a976","slot_count":18,"start":2,"stop":20},"model":"meta/muse-glimmer-1.5","prefix":"CL010","repeat":1,"route":"deepinfra/fp4","slots":20},{"batch":"pool-62be195ed6a1530ad0c480ef408d1978b1ad72f84a70ed552e0ee1e85db9bb0c","canary":{"max_spend_microusd":45000,"scope_sha256":"9e9a32878eaf678aebed762dd1dc68f9ee61d8bc5d06fe539c54c75fc2dc83fc","slot_count":2,"start":0,"stop":2},"held":{"max_spend_microusd":405000,"scope_sha256":"84980697476a64c3ab513048b9c04793d951ff7b6335124978ca1b506db663c8","slot_count":18,"start":2,"stop":20},"model":"meta/muse-glimmer-1.5","prefix":"CL011","repeat":1,"route":"deepinfra/fp4","slots":20},{"batch":"pool-29432ab70310d64dbdd7188a5722bc0a21db021729d04116708430d3d42ee07e","canary":{"max_spend_microusd":45000,"scope_sha256":"b0cb9a5bc109d38bcaa4cc07774d5c16ac0379591cac64f48890f930476234a3","slot_count":2,"start":0,"stop":2},"held":{"max_spend_microusd":405000,"scope_sha256":"4de19f466087d3d3870b02dad84fbc3ff05879cc3ae8ebf3262fe1c1363fa62b","slot_count":18,"start":2,"stop":20},"model":"meta/muse-glimmer-1.5","prefix":"CL012","repeat":1,"route":"deepinfra/fp4","slots":20},{"batch":"pool-de064c699e790470c39328cbb0dcce49a155b1b95cb3b624ecd53ed49c3d5171","canary":{"max_spend_microusd":45000,"scope_sha256":"1f2add3c5017af0db4691ef237f2e498023785da74eb16794a8bad7bf528b798","slot_count":2,"start":0,"stop":2},"held":{"max_spend_microusd":405000,"scope_sha256":"040e9f8c95be54f20b70a121d4cf89fd438a2c5cca2810fcb788cbe9781a4ba0","slot_count":18,"start":2,"stop":20},"model":"meta/muse-glimmer-1.5","prefix":"CL013","repeat":1,"route":"deepinfra/fp4","slots":20},{"batch":"pool-0f2dbec702b53f8412cec73584efcaeadf0a1dadf2c28af2d90481568d850955","canary":{"max_spend_microusd":45000,"scope_sha256":"a24d84d27650bdaafc5a24f3a781e5102a38fdd90d00ecd2974df4388f755685","slot_count":2,"start":0,"stop":2},"held":{"max_spend_microusd":405000,"scope_sha256":"5955b9090807aafb4adb67bcb8cd6562165dc8ea49701ca79067c1a7eadff4ed","slot_count":18,"start":2,"stop":20},"model":"meta/muse-glimmer-1.5","prefix":"CL014","repeat":1,"route":"deepinfra/fp4","slots":20},{"batch":"pool-50aaa5af94971e0352537541a6f549f02c068799c69461821156cdb010970692","canary":{"max_spend_microusd":45000,"scope_sha256":"7bf12c05331c28729cd1007723ca8eeab81f22f08bb9c511454516c44a8dc6f8","slot_count":2,"start":0,"stop":2},"held":{"max_spend_microusd":405000,"scope_sha256":"4a791f87d79ab3576f848a8535ac915e08ae8d6f7162e5e3ba190c656492866c","slot_count":18,"start":2,"stop":20},"model":"meta/muse-glimmer-1.5","prefix":"CL015","repeat":1,"route":"deepinfra/fp4","slots":20},{"batch":"pool-908dc8d8161c82354271705e62fe23c72a787141f77e8735860d09fab9617c37","canary":{"max_spend_microusd":45000,"scope_sha256":"e91e33266f6dd3c306823f33c9ce90fb14ce41e8741f5a5d1dc2ada8241bef4f","slot_count":2,"start":0,"stop":2},"held":{"max_spend_microusd":405000,"scope_sha256":"8de01e5cff4551b4c8b61ef3da9e21f7723cb6ce732097061f6b1e2e5075af68","slot_count":18,"start":2,"stop":20},"model":"meta/muse-glimmer-1.5","prefix":"CL016","repeat":1,"route":"deepinfra/fp4","slots":20},{"batch":"pool-915d834f325572dd79be6dfad6fdf8714b001bfccae788f3d2eac4bfe328d676","canary":{"max_spend_microusd":45000,"scope_sha256":"e6df27901ea0b2b69e8cf46500beb61a4dff89dad3af860e8c992ebb9937f3fb","slot_count":2,"start":0,"stop":2},"held":{"max_spend_microusd":405000,"scope_sha256":"b6450ea24645868791288fd786f36fe0a05b0180d988fd6eb3deb0cf9a41b163","slot_count":18,"start":2,"stop":20},"model":"meta/muse-glimmer-1.5","prefix":"CL017","repeat":1,"route":"deepinfra/fp4","slots":20},{"batch":"pool-1bfebe933fb4a8fd2183415bf141b6eaf60eb02ef5e1674d32e6a9333ec13277","canary":{"max_spend_microusd":45000,"scope_sha256":"086e86f168e9f884130b9653f201ee8d9be5edad1af447c5270f09dc33a9f961","slot_count":2,"start":0,"stop":2},"held":{"max_spend_microusd":405000,"scope_sha256":"70d199ee65fb551d822b5621e53c7eba3d2b006e53387e6f39f0548a60280cc0","slot_count":18,"start":2,"stop":20},"model":"meta/muse-glimmer-1.5","prefix":"CL018","repeat":1,"route":"deepinfra/fp4","slots":20},{"batch":"pool-172dec0b7d74fbd23ee01bee2053411ee728e794b5328bc0e24b9924d369437c","canary":{"max_spend_microusd":45000,"scope_sha256":"035ac98fa2538c9f12bcaff56de6d7c4bb58e7702d48476ddb49dc1104119b78","slot_count":2,"start":0,"stop":2},"held":{"max_spend_microusd":405000,"scope_sha256":"28f8f7f7e59cae2b093886b4ab74d1c1676c00ced7b871ec443a0f29b479a7d9","slot_count":18,"start":2,"stop":20},"model":"meta/muse-glimmer-1.5","prefix":"CL019","repeat":1,"route":"deepinfra/fp4","slots":20},{"batch":"pool-4da7f557958c77aec2bc562ed903a095c24d452fbb09e58f885ecfda2a672cc2","canary":{"max_spend_microusd":45000,"scope_sha256":"0d4ceeb8a3deb041392df7a6ecd251f00a1033596f8840434131680044a22002","slot_count":2,"start":0,"stop":2},"held":{"max_spend_microusd":405000,"scope_sha256":"d7425fb335ee993c9744a873a45b4af692136477aa6337055f3699d60b41eed5","slot_count":18,"start":2,"stop":20},"model":"meta/muse-glimmer-1.5","prefix":"CL020","repeat":1,"route":"deepinfra/fp4","slots":20},{"batch":"pool-17d1eef2a94f0fb775aec368814327cca430ae60f2eadf26d4174ff07b37e553","canary":{"max_spend_microusd":45000,"scope_sha256":"4cb6f234c0c818309814b9ff14b912444be6e8080f97bbc46e982fee223fb746","slot_count":2,"start":0,"stop":2},"held":{"max_spend_microusd":405000,"scope_sha256":"718cd599fb0000ce53a812b9778939a49bcffe447befe3d7e0c03052b14aefcd","slot_count":18,"start":2,"stop":20},"model":"meta/muse-glimmer-1.5","prefix":"CL021","repeat":1,"route":"deepinfra/fp4","slots":20},{"batch":"pool-748590981c6bd7b63e4513832ce2337176f0779dda99d98cf32bc06257d9813d","canary":{"max_spend_microusd":45000,"scope_sha256":"b409611876afa8ff64973957e7cd11a0d8848af15b28de3fe4e12f8358f7fb88","slot_count":2,"start":0,"stop":2},"held":{"max_spend_microusd":405000,"scope_sha256":"ff11b405a8ec3e19802ca636bf0fee29aeed54043037cebe00f71f8a02e22329","slot_count":18,"start":2,"stop":20},"model":"meta/muse-glimmer-1.5","prefix":"CL022","repeat":1,"route":"deepinfra/fp4","slots":20},{"batch":"pool-79629be1402a1da60d2c95893333425d07ae43669e732713c46f34f08521893a","canary":{"max_spend_microusd":45000,"scope_sha256":"38d5505714475f010c11dafe02f7d613b03f3b6de04369d59133c6816b3bf457","slot_count":2,"start":0,"stop":2},"held":{"max_spend_microusd":405000,"scope_sha256":"ec41faa1c4c893d9793c1198594211e1cc89e853c238fde4358d77d79fb643be","slot_count":18,"start":2,"stop":20},"model":"meta/muse-glimmer-1.5","prefix":"CL023","repeat":1,"route":"deepinfra/fp4","slots":20},{"batch":"pool-77b9f9f51044c5713e49548408bb49066ad443d9a2f7239ae09a4c19694ff894","canary":{"max_spend_microusd":45000,"scope_sha256":"f5153fdb4851590d7727263b25c04b8fafe3200df5e5eaebbd5c286af22cf46e","slot_count":2,"start":0,"stop":2},"held":{"max_spend_microusd":405000,"scope_sha256":"0a9cf9bb2d1c57b459f9848bb4d0c346de34876963684b42ab364fcadf446636","slot_count":18,"start":2,"stop":20},"model":"meta/muse-glimmer-1.5","prefix":"CL024","repeat":1,"route":"deepinfra/fp4","slots":20},{"batch":"pool-8a6f9db784a6d74802aabdd26f1d48c3503898369aafac49ffb44e7b3c88df07","canary":{"max_spend_microusd":45000,"scope_sha256":"4443a0523da33e4eb9e3cce2faf68531303ecc029dc2ddf11bdc96b08072eea8","slot_count":2,"start":0,"stop":2},"held":{"max_spend_microusd":405000,"scope_sha256":"481d163db988c9ca6d7eaff2a8aba0776de3b6f66ed9e02cb483d7d0a126c3ed","slot_count":18,"start":2,"stop":20},"model":"meta/muse-glimmer-1.5","prefix":"CL025","repeat":1,"route":"deepinfra/fp4","slots":20},{"batch":"pool-b87bf3dcaed6dc0cde5bd20f750a1ef0ab346b8ab43629517470b164be150e2d","canary":{"max_spend_microusd":45000,"scope_sha256":"91a6413be4c70e94cd67874ea037f86cdf123d06e98d3652123e8a4dedea6722","slot_count":2,"start":0,"stop":2},"held":{"max_spend_microusd":405000,"scope_sha256":"40f26e6be15016e676851e92ae91a5c1498ad1fab23c7c9a315e02985f07f558","slot_count":18,"start":2,"stop":20},"model":"meta/muse-glimmer-1.5","prefix":"CL026","repeat":1,"route":"deepinfra/fp4","slots":20},{"batch":"pool-826aa8fe96db55f611c9763ea772c9f15ab30e9a0c4cd15a55c4eead42f11750","canary":{"max_spend_microusd":45000,"scope_sha256":"b1c60471c6ee0f4d450f936eea56ff02c41e44bee75468a3ee61dd13c44402d7","slot_count":2,"start":0,"stop":2},"held":{"max_spend_microusd":405000,"scope_sha256":"06674a89e797bcc49f9fbaeaaff5d81cff9f5adec643542bb1e078b5f6e084e7","slot_count":18,"start":2,"stop":20},"model":"meta/muse-glimmer-1.5","prefix":"CL027","repeat":1,"route":"deepinfra/fp4","slots":20},{"batch":"pool-1650e436dc3ab60f7f7969800a8137dbeb317e65056c34643886a3e169407fd5","canary":{"max_spend_microusd":45000,"scope_sha256":"57ee5aacb84f5dd524aeb875568e9f8754fbad437fb92589d13947cefdb59ebe","slot_count":2,"start":0,"stop":2},"held":{"max_spend_microusd":405000,"scope_sha256":"eb2c50fd998cfcbb60bffb57b0ae14b3a48bebd64527aa396950ca1553ca0a5b","slot_count":18,"start":2,"stop":20},"model":"meta/muse-glimmer-1.5","prefix":"CL028","repeat":1,"route":"deepinfra/fp4","slots":20},{"batch":"pool-c3a2bc9428974ac1b907be1789acd3216087fb4fb35a03c1aedc1cf4e6fa50aa","canary":{"max_spend_microusd":45000,"scope_sha256":"ff50902752dc9a1b271cac01f4336fe1a9b709f07bd5fdfebb751ab91da92804","slot_count":2,"start":0,"stop":2},"held":{"max_spend_microusd":405000,"scope_sha256":"3cdab6b3a62b51d41c33604cbe8ebe7c030c79aab15fbcbd0cda6bf50c9555b0","slot_count":18,"start":2,"stop":20},"model":"meta/muse-glimmer-1.5","prefix":"CL029","repeat":1,"route":"deepinfra/fp4","slots":20}],"card":"glimmer-contract-read-2026-12-26","manifest":"879ede3defec45e99ccbe916c3d2a3a749021f919a62df5f035893c7c8d6d1af","roster":"70b00f574ecf44339d1a33d5f8cb78091e7db7cb891f77665128dfd0fe8d544f","source":"550c40c6083b0065059005cc69735e53f9ecd516","status":"review_only","stem":"CL"}$pins$,'UTF8');
  IF encode(sha256(raw),'hex') IS DISTINCT FROM 'ac705f26164cf8109a54a90480d8bbc4079736c9400d25e47643d00cdd084aba'
  THEN RAISE EXCEPTION 'Muse registration digest mismatch'; END IF;
  doc := convert_from(raw,'UTF8')::jsonb;
  IF doc->>'card' IS DISTINCT FROM 'glimmer-contract-read-2026-12-26' OR doc->>'status' IS DISTINCT FROM 'review_only'
     OR doc->>'source' IS DISTINCT FROM source_commit OR doc->>'stem' IS DISTINCT FROM 'CL'
     OR jsonb_array_length(doc->'batches') IS DISTINCT FROM 30
  THEN RAISE EXCEPTION 'Muse registration differs'; END IF;
  IF NOT EXISTS (SELECT FROM public.collection_selected_slots)
     OR NOT EXISTS (SELECT FROM pg_proc p
       WHERE p.oid='arena_ops.prioritize_registered_draws(text,boolean)'::regprocedure
       AND encode(sha256(convert_to(p.prosrc,'UTF8')),'hex')='b6ed7e317025b210df07acc94c44ffdd52d2e2d29a00906c808a983ca48dd936')
  THEN RAISE EXCEPTION 'Muse CL requires existing selections and spare priority 1122'; END IF;

  -- Preserve the preceding windows regardless of which have since been released.
  IF (SELECT count(*) FROM arena_ops.approved_scopes
       WHERE purpose LIKE 'Precedence pair (precedence-pairs-2026-12-25) %')<>36
     OR (SELECT count(*) FROM arena_ops.approved_scopes
       WHERE purpose LIKE 'Partner binding (partner-binding-2026-12-25) %')<>50
     OR (SELECT count(*) FROM arena_ops.approved_scopes
       WHERE purpose LIKE 'Withheld facts (base-skill-withheld-facts-2026-12-19) %')<>2
     OR (SELECT count(*) FROM arena_ops.approved_scopes
       WHERE purpose LIKE 'Email 750 (email-regeneration-2026-12-24) %')<>40
     OR (SELECT count(*) FROM arena_ops.approved_scopes
       WHERE purpose LIKE 'factory: mini-sales-source-check-2026-12-24 %')<>2
     OR (SELECT count(*) FROM arena_ops.approved_scopes
       WHERE purpose LIKE 'factory: mini-sales-policy-split-2026-12-24 %')<>2
     OR (SELECT count(*) FROM arena_ops.approved_scopes
       WHERE purpose LIKE 'Promise proof (promise-proof-2026-12-24) %')<>78
     OR (SELECT count(*) FROM arena_ops.approved_scopes
       WHERE purpose LIKE 'factory: mini-factory-wording-2026-12-23 %')<>8
  THEN RAISE EXCEPTION 'Muse CL missing predecessor inventory'; END IF;

  FOR r IN
    SELECT v.*,line.i FROM jsonb_array_elements(doc->'batches') WITH ORDINALITY AS line(item,i)
    CROSS JOIN LATERAL jsonb_to_record(item) AS v(
      batch text,prefix text,model text,route text,repeat integer,slots integer,canary jsonb,held jsonb)
    ORDER BY line.i
  LOOP
    caps := jsonb_build_object(model_id,slot_cap);
    routes := jsonb_build_object(model_id,route_id);
    zero_prices := jsonb_build_object(model_id,0);
    IF r.batch IS NULL OR r.batch !~ '^pool-[0-9a-f]{64}$'
       OR (r.prefix,r.model,r.route,r.repeat) IS DISTINCT FROM (
           'CL'||lpad((r.i-1)::text,3,'0'),model_id,route_id,1)
       OR r.slots IS NULL OR r.slots NOT BETWEEN 2 AND 20
    THEN RAISE EXCEPTION 'Muse CL invalid block %',r.i; END IF;
    INSERT INTO pg_temp.eval_muse_windows
      SELECT w.x->>'scope_sha256',r.batch,format('Muse CL (glimmer-contract-read-2026-12-26) %s %s',r.prefix,w.part),
             w.n,slot_cap*w.n,false
      FROM (VALUES (r.canary,'canary',0,2),(r.held,'held',2,r.slots-2)) AS w(x,part,first_slot,n)
      WHERE w.n>0 AND w.x @> jsonb_build_object('start',w.first_slot,'stop',w.first_slot+w.n,
                                      'slot_count',w.n,'max_spend_microusd',slot_cap*w.n);
    names := array_append(names,r.batch);
    SELECT jsonb_agg(r.prefix||'-s'||i::text ORDER BY i),jsonb_agg(model_id ORDER BY i)
      INTO scenarios,models_list FROM generate_series(1,r.slots) AS slots(i);
    INSERT INTO public.collection_evaluation_rosters
      (batch_id,namespace,purpose,route_map,slot_caps,canary_slots,max_unique_requests)
    VALUES (r.batch,'evaluation','evaluation_chat_v1',routes,caps,ARRAY[0,1],64)
    ON CONFLICT (batch_id) DO NOTHING;
    INSERT INTO public.collection_batches
      (batch_id,mode,harness_commit,scenario_ids,models,prices,budgets,experiment_terms_hash)
    VALUES (r.batch,'live',source_commit,scenarios,models_list,zero_prices,caps,terms)
    ON CONFLICT (batch_id) DO NOTHING;
    IF NOT EXISTS (
      SELECT FROM public.collection_evaluation_rosters e JOIN public.collection_batches b USING(batch_id)
      WHERE b.batch_id=r.batch
        AND (e.namespace,e.purpose,e.route_map,e.slot_caps,e.canary_slots,e.max_unique_requests)
          = ('evaluation','evaluation_chat_v1',routes,caps,ARRAY[0,1],64)
        AND (b.mode,b.harness_commit,b.scenario_ids,b.models,b.prices,b.budgets,b.experiment_terms_hash)
          = ('live',source_commit,scenarios,models_list,zero_prices,caps,terms)
    ) THEN RAISE EXCEPTION 'Muse CL native roster differs for %',r.prefix; END IF;

    sizes := sizes || format(' WHEN b.batch_id=%L THEN total<>%s',r.batch,r.slots);
    depths := depths || format(' WHEN b.batch_id=%L THEN 1',r.batch);
    predicates := predicates || format($check$
      OR (batch_id=%L AND slot BETWEEN 0 AND %s AND model=%L AND mode='live' AND attempt=1
          AND scenario_id=%L||(slot+1)::text AND budget_microusd=%s
          AND deepline_key_id IS NULL AND reward_rate_bps IS NOT DISTINCT FROM 13000)$check$,
          r.batch,r.slots-1,model_id,r.prefix||'-s',slot_cap);
  END LOOP;

  IF cardinality(names)<>30 OR (SELECT count(DISTINCT v) FROM unnest(names) v)<>30
     OR (SELECT count(*) FROM pg_temp.eval_muse_windows)<>60
     OR (SELECT sum(slot_count) FROM pg_temp.eval_muse_windows)<>600
     OR (SELECT sum(max_spend_microusd) FROM pg_temp.eval_muse_windows)<>13500000
     OR (SELECT sum(slot_count*((max_spend_microusd/slot_count*13000+9999)/10000))
           FROM pg_temp.eval_muse_windows)<>17550000
     OR EXISTS (SELECT FROM public.collection_selected_slots WHERE batch_id=ANY(names))
     OR EXISTS (SELECT FROM public.collection_jobs WHERE batch_id=ANY(names))
     OR EXISTS (SELECT FROM public.collection_standing_route_slots
                 WHERE source_batch=ANY(names) OR successor_batch=ANY(names))
     OR EXISTS (SELECT FROM arena_ops.priority_audit JOIN pg_temp.eval_muse_windows USING(scope_sha256))
  THEN RAISE EXCEPTION 'Muse CL inventory or prior activity differs'; END IF;

  -- Refuse a second registration of the same scenario prefix under another manifest.
  IF EXISTS (SELECT FROM public.collection_batches b WHERE b.batch_id<>ALL(names)
              AND (b.scenario_ids->>0) =ANY(ARRAY(SELECT 'CL'||lpad(n::text,3,'0')||'-s1' FROM generate_series(0,29) n)))
  THEN RAISE EXCEPTION 'Muse CL conflicting scenario identity'; END IF;

  INSERT INTO arena_ops.approved_scopes(scope_sha256,purpose,slot_count,max_spend_microusd,enabled)
    SELECT scope_sha256,purpose,slot_count,max_spend_microusd,false FROM pg_temp.eval_muse_windows
    ON CONFLICT (scope_sha256) DO NOTHING;
  IF EXISTS (
    SELECT FROM pg_temp.eval_muse_windows w LEFT JOIN arena_ops.approved_scopes a USING(scope_sha256)
     WHERE (a.purpose,a.slot_count,a.max_spend_microusd)
           IS DISTINCT FROM (w.purpose,w.slot_count,w.max_spend_microusd)
        OR (a.enabled)
  ) OR (SELECT count(*) FROM arena_ops.approved_scopes WHERE purpose LIKE 'Muse CL (glimmer-contract-read-2026-12-26) %')<>60
    OR (SELECT count(*) FROM arena_ops.approved_scopes a JOIN pg_temp.eval_muse_windows w USING(scope_sha256)
         WHERE a.enabled)<>0
  THEN RAISE EXCEPTION 'Muse CL conflict'; END IF;

  SELECT string_agg(quote_literal(v),',' ORDER BY i) INTO suffix
    FROM unnest(names) WITH ORDINALITY AS t(v,i);
  FOR fn,expected IN SELECT * FROM (VALUES
    ('public.collection_governed_claim_v1(uuid,text,text,text,text,jsonb,jsonb,jsonb,jsonb,text,text,bigint,jsonb)'::regprocedure,1),
    ('public.collection_verified_generator_bill_v1(uuid)'::regprocedure,1),
    ('public.collection_reward_job_guard_v1()'::regprocedure,2),
    ('public.collection_evaluation_release_v1(text)'::regprocedure,2),
    ('public.collection_held_evaluation_draws_v1()'::regprocedure,1),
    ('public.collection_evaluation_job_guard_v1()'::regprocedure,1),
    ('public.collection_consume_evaluation_request_v1(uuid,text,text,text,text,text,text,text,bigint,uuid,text,text,text,text)'::regprocedure,2)
  ) AS target(target_fn,n) LOOP
    SELECT pg_get_functiondef(p.oid),to_jsonb(p)-'prosrc' INTO STRICT body,attrs
      FROM pg_proc p WHERE p.oid=fn AND p.proowner='lab_arena_owner'::regrole;

    -- Add only these roster literals. Preserve the existing guards and all
    -- procedure attributes, including the security definer and execute ACL.
    IF fn IN ('public.collection_evaluation_job_guard_v1()'::regprocedure,
      'public.collection_consume_evaluation_request_v1(uuid,text,text,text,text,text,text,text,bigint,uuid,text,text,text,text)'::regprocedure)
    THEN
      anchor := before_size;
      revised := sizes||before_size;
      patched := CASE WHEN strpos(body,revised)>0 THEN body ELSE replace(body,anchor,revised) END;
      IF cardinality(string_to_array(patched,revised))<>2
      THEN RAISE EXCEPTION 'Muse CL unexpected size guard'; END IF;
      IF expected=2 THEN
        anchor := before_depth||' ';
        revised := depths||anchor;
        IF strpos(patched,revised)=0 THEN patched := replace(patched,anchor,revised); END IF;
        IF cardinality(string_to_array(patched,revised))<>2
        THEN RAISE EXCEPTION 'Muse CL unexpected depth guard'; END IF;
      END IF;
    ELSE
      anchor := last_pin; revised := suffix||','||last_pin;
      IF cardinality(string_to_array(body,anchor))<>expected+1
      THEN RAISE EXCEPTION 'Muse CL admission predecessor differs in %',fn; END IF;
      IF strpos(body,revised)>0 THEN patched:=body;
      ELSE patched:=replace(body,anchor,revised); END IF;
      IF cardinality(string_to_array(patched,revised))<>expected+1
      THEN RAISE EXCEPTION 'Muse CL partial admission in %',fn; END IF;
    END IF;
    IF EXISTS (
      SELECT FROM unnest(names) WITH ORDINALITY t(v,i)
       WHERE cardinality(string_to_array(patched,v))<>1+expected
          OR (patched<>body AND strpos(body,v)>0)
    )
    THEN RAISE EXCEPTION 'Muse CL partial or duplicate roster in %',fn; END IF;
    IF patched<>body THEN EXECUTE patched; END IF;
    IF (SELECT to_jsonb(p)-'prosrc' FROM pg_proc p WHERE p.oid=fn) IS DISTINCT FROM attrs
       OR pg_get_functiondef(fn) IS DISTINCT FROM patched
    THEN RAISE EXCEPTION 'Muse CL evaluation function attributes changed in %',fn; END IF;
  END LOOP;

  IF EXISTS (SELECT FROM unnest(names) v WHERE strpos(pg_get_functiondef(
     'public.collection_consume_evaluation_request_v2(uuid,text,text,text,text,text,text,text,bigint,uuid,text,text,text)'::regprocedure),v)>0)
  THEN RAISE EXCEPTION 'Muse CL unexpected v2 admission'; END IF;

  SELECT pg_get_expr(conbin,conrelid) INTO STRICT body FROM pg_constraint
   WHERE conrelid='public.collection_jobs'::regclass
     AND conname='collection_synthetic_key_scope' AND contype='c';
  SELECT count(*) INTO registered FROM unnest(names) v WHERE strpos(body,v)>0;
  IF registered NOT IN (0,cardinality(names))
  THEN RAISE EXCEPTION 'partial Muse CL synthetic-key registration'; END IF;
  IF registered=0 THEN
    ALTER TABLE public.collection_jobs DROP CONSTRAINT collection_synthetic_key_scope;
    EXECUTE format('ALTER TABLE public.collection_jobs ADD CONSTRAINT collection_synthetic_key_scope CHECK ((%s)%s) NOT VALID',
                   body,predicates);
  END IF;
  SELECT pg_get_expr(conbin,conrelid) INTO STRICT body FROM pg_constraint
   WHERE conrelid='public.collection_jobs'::regclass
     AND conname='collection_synthetic_key_scope' AND contype='c';
  IF EXISTS (SELECT FROM unnest(names) v WHERE cardinality(string_to_array(body,v))<>2)
  THEN RAISE EXCEPTION 'Muse CL synthetic-key registration is partial or duplicated'; END IF;
END $register$;

DO $restore_acl$
DECLARE state record;
BEGIN
 SELECT * INTO STRICT state FROM eval_muse_acl;
 IF NOT state.had_create THEN REVOKE CREATE ON SCHEMA public FROM lab_arena_owner; END IF;
 IF (SELECT nspacl FROM pg_namespace WHERE nspname='public') IS DISTINCT FROM state.nspacl THEN
   RAISE EXCEPTION 'public schema privileges changed';
 END IF;
END $restore_acl$;
NOTIFY pgrst,'reload schema';
COMMIT;
-- Release the access-exclusive lock before scanning earlier jobs. A failed scan
-- leaves the new scopes disabled. Recheck both claim locks before opening.
BEGIN;
SET LOCAL lock_timeout='5s';
ALTER TABLE public.collection_jobs VALIDATE CONSTRAINT collection_synthetic_key_scope;
COMMIT;

BEGIN;
SET LOCAL search_path=pg_catalog;
SET LOCAL lock_timeout='5s';
SET LOCAL statement_timeout='60s';
SELECT pg_advisory_xact_lock(hashtextextended('lab-arena-claim-control',0));
SELECT pg_advisory_xact_lock(hashtextextended('collection_refill:finney:71',0));
SELECT pg_advisory_xact_lock(hashtextextended('collection_claim:finney:71',0));

DO $release$
DECLARE
  batches text[];
BEGIN
  SELECT array_agg(DISTINCT batch_id) INTO batches FROM pg_temp.eval_muse_windows;
  PERFORM 1 FROM arena_ops.approved_scopes a JOIN pg_temp.eval_muse_windows w USING(scope_sha256)
    ORDER BY a.scope_sha256 FOR UPDATE OF a;
  IF NOT EXISTS (SELECT FROM pg_constraint WHERE conrelid='public.collection_jobs'::regclass
                  AND conname='collection_synthetic_key_scope' AND contype='c' AND convalidated)
     OR NOT EXISTS (SELECT FROM public.collection_selected_slots)
     OR EXISTS (SELECT FROM public.collection_selected_slots WHERE batch_id=ANY(batches))
     OR EXISTS (SELECT FROM public.collection_jobs WHERE batch_id=ANY(batches))
     OR EXISTS (SELECT FROM public.collection_standing_route_slots
                 WHERE source_batch=ANY(batches) OR successor_batch=ANY(batches))
     OR EXISTS (SELECT FROM arena_ops.priority_audit JOIN pg_temp.eval_muse_windows USING(scope_sha256))
     OR (SELECT count(*) FROM public.collection_evaluation_rosters JOIN public.collection_batches USING(batch_id)
          WHERE batch_id=ANY(batches))<>30
     OR (SELECT count(*) FROM arena_ops.approved_scopes WHERE purpose LIKE 'Muse CL (glimmer-contract-read-2026-12-26) %')<>60
     OR (SELECT count(*) FROM arena_ops.approved_scopes a JOIN pg_temp.eval_muse_windows w USING(scope_sha256)
          WHERE a.enabled)<>0
     OR EXISTS (
       SELECT FROM pg_temp.eval_muse_windows w LEFT JOIN arena_ops.approved_scopes a USING(scope_sha256)
        WHERE (a.purpose,a.slot_count,a.max_spend_microusd)
              IS DISTINCT FROM (w.purpose,w.slot_count,w.max_spend_microusd)
           OR (a.enabled)
     )
  THEN RAISE EXCEPTION 'Muse CL opening drift or prior activity'; END IF;

END $release$;
DROP TABLE pg_temp.eval_muse_windows;
COMMIT;
