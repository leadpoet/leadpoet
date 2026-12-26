-- Muse BN (glimmer-missing-terms-2026-12-26). Register 1140 slots, 114 disabled scopes. No selection or opening.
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
  source_commit constant text := '48d576c2aa0f108cd4a50c19356a342625ca87d3';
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
  raw := convert_to($pins${"batches":[{"batch":"pool-7f466f1cb0e0ee715febb8aa56150e9a28dde9eff57543c619e215bbdb938c29","canary":{"max_spend_microusd":45000,"scope_sha256":"f1abe143637885d1c37ae0ba8f5cc1bf634932ff17417e59ffdccd27a4f78f97","slot_count":2,"start":0,"stop":2},"held":{"max_spend_microusd":405000,"scope_sha256":"915187febc8ec4822ba3a1d8e0c8403502da8ab6f45a6c552f196656b4e4fb99","slot_count":18,"start":2,"stop":20},"model":"meta/muse-glimmer-1.5","prefix":"BN000","repeat":1,"route":"deepinfra/fp4","slots":20},{"batch":"pool-e07360b3b1b0eb96626695c6d82416b84a42242e12f6dd162f6739f2fc212624","canary":{"max_spend_microusd":45000,"scope_sha256":"7b3fab1bec2e45a5b30f9f488601da841c64a87c0d4479479a4e73026bb9b8d2","slot_count":2,"start":0,"stop":2},"held":{"max_spend_microusd":405000,"scope_sha256":"e8ba391f87194c85209973f6682279c58db14e23aa2ac339748660c8d22c90a7","slot_count":18,"start":2,"stop":20},"model":"meta/muse-glimmer-1.5","prefix":"BN001","repeat":1,"route":"deepinfra/fp4","slots":20},{"batch":"pool-6c9844c9d73c009712a556c3e133c69afc76c322ff7a0bd599c6e5de0b5ce8f6","canary":{"max_spend_microusd":45000,"scope_sha256":"e6d5ee4ddd504d2facd00193aedd94be458dccdaa3d186eb4540bdd478a16509","slot_count":2,"start":0,"stop":2},"held":{"max_spend_microusd":405000,"scope_sha256":"98b0153b36cd1cedb27207e0d32fd544e8567f245c38da39af886aac107458e5","slot_count":18,"start":2,"stop":20},"model":"meta/muse-glimmer-1.5","prefix":"BN002","repeat":1,"route":"deepinfra/fp4","slots":20},{"batch":"pool-fee80bf9e430f503beca8ab6ca94871d1361e2ad03fa07f947e3b01f0633d289","canary":{"max_spend_microusd":45000,"scope_sha256":"fbd6fa72cd3e8705c8bff89461fd63b4ba9b839ff1ccc026be0647aa078025c4","slot_count":2,"start":0,"stop":2},"held":{"max_spend_microusd":405000,"scope_sha256":"3a424cbc4557bb2e7576b27bf5fee7ff335510e587edcc30c97051eb420662e5","slot_count":18,"start":2,"stop":20},"model":"meta/muse-glimmer-1.5","prefix":"BN003","repeat":1,"route":"deepinfra/fp4","slots":20},{"batch":"pool-cdb2ab2ed98e5818d85b35215374a025cd4a1ba99da706f06de95c9b7dcda870","canary":{"max_spend_microusd":45000,"scope_sha256":"d027e491c5a26b4abb0d3bd7f41edcf88e264687749c5fd80284ebd888547642","slot_count":2,"start":0,"stop":2},"held":{"max_spend_microusd":405000,"scope_sha256":"ad8c8847ea53cc1b26ccd917148935a233edae17be5ca02aeab0d77bfba4e1aa","slot_count":18,"start":2,"stop":20},"model":"meta/muse-glimmer-1.5","prefix":"BN004","repeat":1,"route":"deepinfra/fp4","slots":20},{"batch":"pool-0a150a15fdb4e35e28d2824d9e5f18eba91df1eb225f2d63a4419659209bc26a","canary":{"max_spend_microusd":45000,"scope_sha256":"a3a2396b9716d61ba73608868e4c3099fbe0f716e8e9287297d9ade11ee0411b","slot_count":2,"start":0,"stop":2},"held":{"max_spend_microusd":405000,"scope_sha256":"9102e3b47fb11ebc222416a775c7af56c866dac00f5dd3c31fa7bc7ace8d4beb","slot_count":18,"start":2,"stop":20},"model":"meta/muse-glimmer-1.5","prefix":"BN005","repeat":1,"route":"deepinfra/fp4","slots":20},{"batch":"pool-d60288282f9ba1a2a43a80819b1ec614bfc1e582dd77de794567ceb814b26545","canary":{"max_spend_microusd":45000,"scope_sha256":"f49b9b995e25c99e13dd35defa7c901d1d5660909c1c4c4a55176d88f3cfcb17","slot_count":2,"start":0,"stop":2},"held":{"max_spend_microusd":405000,"scope_sha256":"ebcdc07fa882b50ae714b1448eb5fd76ea34b22c39c4bd81077b8e60feae752d","slot_count":18,"start":2,"stop":20},"model":"meta/muse-glimmer-1.5","prefix":"BN006","repeat":1,"route":"deepinfra/fp4","slots":20},{"batch":"pool-c44eb7644ee5177e1357ccb972b982ae4b2910cbb762f53ebb70f52fda541e47","canary":{"max_spend_microusd":45000,"scope_sha256":"035f958f2a58a0f35adb3961fe991ea1cdab4d4459ce710aa82857025ea30121","slot_count":2,"start":0,"stop":2},"held":{"max_spend_microusd":405000,"scope_sha256":"da53be5939864497040d38bde37a839d5b36d1162332523351a4c9a67a3ea196","slot_count":18,"start":2,"stop":20},"model":"meta/muse-glimmer-1.5","prefix":"BN007","repeat":1,"route":"deepinfra/fp4","slots":20},{"batch":"pool-e34fd26226dad1dbfbe0f67b4b0b08f926ac3a52ce4cf2f0f817704f3f4590fc","canary":{"max_spend_microusd":45000,"scope_sha256":"5fe49aa9b9a50035e32ec5a75d98dcc7a43d634cca09f591b6a8884fd984fc31","slot_count":2,"start":0,"stop":2},"held":{"max_spend_microusd":405000,"scope_sha256":"741e1d2b22dc081dcc2aa1f822f12afdf25f1bd70d93a4a57f5e3c08d5b072f8","slot_count":18,"start":2,"stop":20},"model":"meta/muse-glimmer-1.5","prefix":"BN008","repeat":1,"route":"deepinfra/fp4","slots":20},{"batch":"pool-7313fb33fe20275b383886ad931d7024034bfd81286bac6b2d868b365cef4248","canary":{"max_spend_microusd":45000,"scope_sha256":"30c6f12e0c783e3444b1f032e7b75c2e99e5e33ff85c1f4d812ef08f8015923b","slot_count":2,"start":0,"stop":2},"held":{"max_spend_microusd":405000,"scope_sha256":"20166cb958b6411f542dea52841dc410aa4beec9f5400c9ea8c62539cc21fd40","slot_count":18,"start":2,"stop":20},"model":"meta/muse-glimmer-1.5","prefix":"BN009","repeat":1,"route":"deepinfra/fp4","slots":20},{"batch":"pool-dbd7ad64abfb1785dbe56d50307112d6e3984e0cbd1d0edac719c7d916a16d2b","canary":{"max_spend_microusd":45000,"scope_sha256":"9e1a5f6632d28473b0fb38a243d093d14736efc9aee3e3a44878d49973da9b8a","slot_count":2,"start":0,"stop":2},"held":{"max_spend_microusd":405000,"scope_sha256":"8edd22447300a140bd9454d4596595f65182659328ce78583bd994c0fd8e7710","slot_count":18,"start":2,"stop":20},"model":"meta/muse-glimmer-1.5","prefix":"BN010","repeat":1,"route":"deepinfra/fp4","slots":20},{"batch":"pool-36f1ddce0afa54c084633c6783a80262f0d1fe9344ab2329427a600fe89d3adb","canary":{"max_spend_microusd":45000,"scope_sha256":"3ef446c593ad5d76950664c702fb16d4ee2370d56efbb9d63544a57c609ffa78","slot_count":2,"start":0,"stop":2},"held":{"max_spend_microusd":405000,"scope_sha256":"0c3ab5e2d5fcd5d2b256e9ed9874eaa09a96894b6064efa10aa896cb96112890","slot_count":18,"start":2,"stop":20},"model":"meta/muse-glimmer-1.5","prefix":"BN011","repeat":1,"route":"deepinfra/fp4","slots":20},{"batch":"pool-9df78b69cd30422a63f30459fd5293247ab61da7dcd22ce199af50027a477fcc","canary":{"max_spend_microusd":45000,"scope_sha256":"c35b6d23baa541966a512a873391355066b0573ef230e03e4b961f0c321db53c","slot_count":2,"start":0,"stop":2},"held":{"max_spend_microusd":405000,"scope_sha256":"abb9fe47fbea1d3f486224d5aab43cc9bb7d0bee551fc3b8c5c5843eeb724960","slot_count":18,"start":2,"stop":20},"model":"meta/muse-glimmer-1.5","prefix":"BN012","repeat":1,"route":"deepinfra/fp4","slots":20},{"batch":"pool-6151d17eb99ef1a382e6c2ea9a7a52ebdb350dede49bde8f841cff49a1892025","canary":{"max_spend_microusd":45000,"scope_sha256":"b8edb5add1b403437c07d352b4d237f52df25b219216fdf8bf789ce98cbcdb69","slot_count":2,"start":0,"stop":2},"held":{"max_spend_microusd":405000,"scope_sha256":"687afde2ebef7527306b75b557c11d7b33125d3b5f12266278f11155909ffdb7","slot_count":18,"start":2,"stop":20},"model":"meta/muse-glimmer-1.5","prefix":"BN013","repeat":1,"route":"deepinfra/fp4","slots":20},{"batch":"pool-914d1b1a0be486ecadaccdaeba68d559b03d96549c27a6825d102b4aa665a5f1","canary":{"max_spend_microusd":45000,"scope_sha256":"20798dfc7cde75c79b723ac510ee3554a345e39b2e1ebdf1ddae67aa9268984d","slot_count":2,"start":0,"stop":2},"held":{"max_spend_microusd":405000,"scope_sha256":"6485bccc29233284d7c88bea847e8a395ae35d346237b481820c9ba1a541555a","slot_count":18,"start":2,"stop":20},"model":"meta/muse-glimmer-1.5","prefix":"BN014","repeat":1,"route":"deepinfra/fp4","slots":20},{"batch":"pool-5cbfcc905fa8fafbd9dd39bbada66e7626a85fb60b520d6e7cd0db2fa460a64f","canary":{"max_spend_microusd":45000,"scope_sha256":"c0ec592e3d953b738143b58385731bcdce5e9161a3f7a9d5317e3b1b00c1620c","slot_count":2,"start":0,"stop":2},"held":{"max_spend_microusd":405000,"scope_sha256":"325ac46ec3b71943b8ec80869571584d5f696b5fbada3592a28bd87e8895d3d5","slot_count":18,"start":2,"stop":20},"model":"meta/muse-glimmer-1.5","prefix":"BN015","repeat":1,"route":"deepinfra/fp4","slots":20},{"batch":"pool-e9f4d8b1db94be5c706f05b2a8f69fdc8b50e3e410f07be67d504749497cca5d","canary":{"max_spend_microusd":45000,"scope_sha256":"8fcea90926cf49b33c95d1f346567e32451678b4bd83aeddfb22759fdfdb5655","slot_count":2,"start":0,"stop":2},"held":{"max_spend_microusd":405000,"scope_sha256":"bae15e16182e4a286ac0da0284f870d3afbd1c6db2e88a6abdef2ed28a577466","slot_count":18,"start":2,"stop":20},"model":"meta/muse-glimmer-1.5","prefix":"BN016","repeat":1,"route":"deepinfra/fp4","slots":20},{"batch":"pool-5490dd0e4db7bb7a8eea29e770a1ddfe52a1965751ff7c16becd455cb44447ec","canary":{"max_spend_microusd":45000,"scope_sha256":"a2c579bb6d33c6742566d7d0455c2f592541947b1e66c9565f70dd4b2aca1adc","slot_count":2,"start":0,"stop":2},"held":{"max_spend_microusd":405000,"scope_sha256":"43ed883f5805e73484cfb5c1b145a2956815b75a4df26aee0768b6d6d2f134b0","slot_count":18,"start":2,"stop":20},"model":"meta/muse-glimmer-1.5","prefix":"BN017","repeat":1,"route":"deepinfra/fp4","slots":20},{"batch":"pool-f2e07f2d7cf63da413a9f399d293a412b9bce3478bace775393a6d73264b1952","canary":{"max_spend_microusd":45000,"scope_sha256":"cdda48a280cb2af40844474ecaff508312637e4c3bbfc8fd7745f39fc898625d","slot_count":2,"start":0,"stop":2},"held":{"max_spend_microusd":405000,"scope_sha256":"767756e44e714a83a7dd4b3359122593b99fe2b714dbb2626fe01d4660dffde1","slot_count":18,"start":2,"stop":20},"model":"meta/muse-glimmer-1.5","prefix":"BN018","repeat":1,"route":"deepinfra/fp4","slots":20},{"batch":"pool-22809dcced47276c13f905102ea524ae25c7804c0cf7439b7d1b88b5e7f67156","canary":{"max_spend_microusd":45000,"scope_sha256":"3a0a911a09c9027f69d400175f7de944a038f667bc7b5385943de2d73ba26ae8","slot_count":2,"start":0,"stop":2},"held":{"max_spend_microusd":405000,"scope_sha256":"23a510aabdb6220d8b77460ea1dcb47fe33cb3ef0ac077a8d499699ee31e0f94","slot_count":18,"start":2,"stop":20},"model":"meta/muse-glimmer-1.5","prefix":"BN019","repeat":1,"route":"deepinfra/fp4","slots":20},{"batch":"pool-051c488c409fe4960492160b7d4427e33028c160d214cec593229ece1edc6584","canary":{"max_spend_microusd":45000,"scope_sha256":"829b92bf5fdc8b61959c1c4b831b9973e06d1e99670b8f3fe7ca58750fb04f09","slot_count":2,"start":0,"stop":2},"held":{"max_spend_microusd":405000,"scope_sha256":"ddf791e532ad69eee0663956e20097e180066fdfb2319c1b3f55d53cb91c079f","slot_count":18,"start":2,"stop":20},"model":"meta/muse-glimmer-1.5","prefix":"BN020","repeat":1,"route":"deepinfra/fp4","slots":20},{"batch":"pool-910e466d9435350035c5ab834f7320f112d9484928f9d40e268432862a64f93f","canary":{"max_spend_microusd":45000,"scope_sha256":"9061f93d165ec08102fa4600719ee4350e814c6b2361ce3750d7d7a64d1c746e","slot_count":2,"start":0,"stop":2},"held":{"max_spend_microusd":405000,"scope_sha256":"9c4a1f56eca2906f1ce21b652e80006a6b874a5d2488b4219275be9c44896d5c","slot_count":18,"start":2,"stop":20},"model":"meta/muse-glimmer-1.5","prefix":"BN021","repeat":1,"route":"deepinfra/fp4","slots":20},{"batch":"pool-9964d68080e768daa9a6cbb65d85cb2550c070599e37b31b378b93c2e9413ec9","canary":{"max_spend_microusd":45000,"scope_sha256":"d315d34c546bcfd3f7660f53c101aacf57883ae38d2263115d15bd4c99b11fce","slot_count":2,"start":0,"stop":2},"held":{"max_spend_microusd":405000,"scope_sha256":"d51b8c58bd83d6218cf1d1154a1ac5b4168c18b9c78e43ea24e639740c08ee3b","slot_count":18,"start":2,"stop":20},"model":"meta/muse-glimmer-1.5","prefix":"BN022","repeat":1,"route":"deepinfra/fp4","slots":20},{"batch":"pool-4442d254cae154552a4c7a115c9020c328bcd8122937af0e78577e3e891ba4de","canary":{"max_spend_microusd":45000,"scope_sha256":"8e4e92967165a57e930585cd1f67c8255ae332d188cd4aa30d6b5879d57982a7","slot_count":2,"start":0,"stop":2},"held":{"max_spend_microusd":405000,"scope_sha256":"2f107588e5f045c200f0a0f1786d2016dddd9c077d0bc05e6c01550aa97df024","slot_count":18,"start":2,"stop":20},"model":"meta/muse-glimmer-1.5","prefix":"BN023","repeat":1,"route":"deepinfra/fp4","slots":20},{"batch":"pool-49906c20f421784f62e645869b5e4349e1ba2981f632f03520dc2fb6af2cdd9e","canary":{"max_spend_microusd":45000,"scope_sha256":"cf3c93ead6c689527ef5c114f792926caeb74c1a23466bfc9730734b3495d021","slot_count":2,"start":0,"stop":2},"held":{"max_spend_microusd":405000,"scope_sha256":"9a192656a974ddce72a8d539fedc20e989eac0d9dc82a3572371fb8b1f4dc98e","slot_count":18,"start":2,"stop":20},"model":"meta/muse-glimmer-1.5","prefix":"BN024","repeat":1,"route":"deepinfra/fp4","slots":20},{"batch":"pool-eb045998321298f69020965b9acd08d4e91500b47cd25159c7408dade3aa6e00","canary":{"max_spend_microusd":45000,"scope_sha256":"fe89a49ab54f17d8be3754d041c6a5d63ceafb250e632894857f66f6b6ac9968","slot_count":2,"start":0,"stop":2},"held":{"max_spend_microusd":405000,"scope_sha256":"e8bbc1bae2cd0bfff6971c50ed608dd1815d78f7c1f9b3f0c4350db7347d36fe","slot_count":18,"start":2,"stop":20},"model":"meta/muse-glimmer-1.5","prefix":"BN025","repeat":1,"route":"deepinfra/fp4","slots":20},{"batch":"pool-52588b272f8632781d1475a30291d6490659b6e8f6e8bf93c81d724d32db57e0","canary":{"max_spend_microusd":45000,"scope_sha256":"929a2651a6539b5a2019f008f3755f84209417817d796042ecdeeddbb4872136","slot_count":2,"start":0,"stop":2},"held":{"max_spend_microusd":405000,"scope_sha256":"15b850d081ee6910900453162f7b554e60612aaebe78b5589cf422b73452918d","slot_count":18,"start":2,"stop":20},"model":"meta/muse-glimmer-1.5","prefix":"BN026","repeat":1,"route":"deepinfra/fp4","slots":20},{"batch":"pool-71f7897b0f5e26c231f7df81623f014ae4e48ac8de4162e1e0484b8246692396","canary":{"max_spend_microusd":45000,"scope_sha256":"78ef1581523ea54536d5a7f374b50457d51e9fcdae67a8957232c14f91b478aa","slot_count":2,"start":0,"stop":2},"held":{"max_spend_microusd":405000,"scope_sha256":"c03b3605796ba6e9c626b8373e8852a835329c8d91b7dc083e78a469ef5bdc48","slot_count":18,"start":2,"stop":20},"model":"meta/muse-glimmer-1.5","prefix":"BN027","repeat":1,"route":"deepinfra/fp4","slots":20},{"batch":"pool-0742ed39a4d7eb89e57525a6deb612e6d7af90833a1a23bee6bf7747184dfaa7","canary":{"max_spend_microusd":45000,"scope_sha256":"f9a8b4e8183a8dc289e8b3243eebfc86c64315e1aeeb6500256c003b4940f717","slot_count":2,"start":0,"stop":2},"held":{"max_spend_microusd":405000,"scope_sha256":"e1fa8f726e524d4810e67adbf85bfe5b7aec8667ad588a61df89b57bab3e0d7b","slot_count":18,"start":2,"stop":20},"model":"meta/muse-glimmer-1.5","prefix":"BN028","repeat":1,"route":"deepinfra/fp4","slots":20},{"batch":"pool-f8c7047125ccc5e457e8d653cac425ac471ac3897ff7d6a700a48428ad76f356","canary":{"max_spend_microusd":45000,"scope_sha256":"bcb62b94f91b394e2a12e5e0c826509dc97044dc48af8381c92ac6391695c599","slot_count":2,"start":0,"stop":2},"held":{"max_spend_microusd":405000,"scope_sha256":"26ef524c6dd43e701f9792be97f841c3f46369f17669d9a4a9dd02459d55d36a","slot_count":18,"start":2,"stop":20},"model":"meta/muse-glimmer-1.5","prefix":"BN029","repeat":1,"route":"deepinfra/fp4","slots":20},{"batch":"pool-2b7c64adaaa4b3df1f953ba7493cdea6982831ad76a2f27075a35da04898641d","canary":{"max_spend_microusd":45000,"scope_sha256":"af9d6bbf744234417a28665e0d5fafcab74cae89738f1ada1b5091d6a8fa9647","slot_count":2,"start":0,"stop":2},"held":{"max_spend_microusd":405000,"scope_sha256":"260bd9d0d39c1f7fd97ccacce59e281b6558b708349a300b43639507e1514313","slot_count":18,"start":2,"stop":20},"model":"meta/muse-glimmer-1.5","prefix":"BN030","repeat":1,"route":"deepinfra/fp4","slots":20},{"batch":"pool-3dec917df69b5101b3091137e5289cbc4bc61b3cf1868bdd4a69d90af793d343","canary":{"max_spend_microusd":45000,"scope_sha256":"d84ac08db9fb301c728ee097eec88d36adfa9c0aaccfc777b9d14a9c746c7856","slot_count":2,"start":0,"stop":2},"held":{"max_spend_microusd":405000,"scope_sha256":"543f72d40d32e884ce7594b5707bb04b0fd3b6c932e503f271a31708943c1f99","slot_count":18,"start":2,"stop":20},"model":"meta/muse-glimmer-1.5","prefix":"BN031","repeat":1,"route":"deepinfra/fp4","slots":20},{"batch":"pool-d0dcfdcf2358f179e684f5a17c9eb716bf3350b65ec5c7ed1ec4077a31b34398","canary":{"max_spend_microusd":45000,"scope_sha256":"1dabf737af86eb1550aad41e4aa2faadd99ed0d57c47e081c0cfc2e82bd0547c","slot_count":2,"start":0,"stop":2},"held":{"max_spend_microusd":405000,"scope_sha256":"281cc41c3880b12ce4a7057f734f5fcb2cc367d2008c7b2d4fd7b9f60b9b6726","slot_count":18,"start":2,"stop":20},"model":"meta/muse-glimmer-1.5","prefix":"BN032","repeat":1,"route":"deepinfra/fp4","slots":20},{"batch":"pool-546563fb4e63a50800470c145c800214779dedfebe3e8999bf88b2edc2babe40","canary":{"max_spend_microusd":45000,"scope_sha256":"74c7ba13a7c9e6981606834ffddb4ee224fe6497334f05bfdefdb06de4db539b","slot_count":2,"start":0,"stop":2},"held":{"max_spend_microusd":405000,"scope_sha256":"584c2ff5e7e6dc06e021c573a2c8e82a4787cd34fc3c53799095cc6719b820fc","slot_count":18,"start":2,"stop":20},"model":"meta/muse-glimmer-1.5","prefix":"BN033","repeat":1,"route":"deepinfra/fp4","slots":20},{"batch":"pool-79e78854f5a55aec4fc49f8f97f824cf56714e1e2dccb63290a91f87b1af6be0","canary":{"max_spend_microusd":45000,"scope_sha256":"94e033654abf7a31342c511c13543615c25a9882734c8afc802ed185943c5048","slot_count":2,"start":0,"stop":2},"held":{"max_spend_microusd":405000,"scope_sha256":"46f4966247fb5840466fc8ff533e5d1b01e508328e489887ec7874b3b36c4f66","slot_count":18,"start":2,"stop":20},"model":"meta/muse-glimmer-1.5","prefix":"BN034","repeat":1,"route":"deepinfra/fp4","slots":20},{"batch":"pool-7e2e12795f2e2124d8294d2e27e3405b54d86eda31111b4ae21b5a3563a16bd7","canary":{"max_spend_microusd":45000,"scope_sha256":"b4311814f6d5743953197ab8c6e5004ccc2fc245b761c51e89fdcae99a0d9769","slot_count":2,"start":0,"stop":2},"held":{"max_spend_microusd":405000,"scope_sha256":"ae50ca39d121b3d172e52d180d9b43ebec8db185afe64ddef9a760bf81954ed8","slot_count":18,"start":2,"stop":20},"model":"meta/muse-glimmer-1.5","prefix":"BN035","repeat":1,"route":"deepinfra/fp4","slots":20},{"batch":"pool-c50ff48f505ff252b848e081997a3bf836f0ef8da2014d31c6bb195904f39d85","canary":{"max_spend_microusd":45000,"scope_sha256":"7c2e56ff96e9656a69a13ccac682f4c804002c37e8bd20cc7e0bcf4694824194","slot_count":2,"start":0,"stop":2},"held":{"max_spend_microusd":405000,"scope_sha256":"50d259914127df0a4957cf3be215a18739d2efd9732793f924a4bbff6f2ab858","slot_count":18,"start":2,"stop":20},"model":"meta/muse-glimmer-1.5","prefix":"BN036","repeat":1,"route":"deepinfra/fp4","slots":20},{"batch":"pool-02d6d6967d918568afac9de4be2987e5f08c846dc0ed38e76303492be5a324ac","canary":{"max_spend_microusd":45000,"scope_sha256":"763e101131dcc571d0cc72d6cf1249d7b0b0526a35eaa7e3c644eb2d6f30fddc","slot_count":2,"start":0,"stop":2},"held":{"max_spend_microusd":405000,"scope_sha256":"9a69d544a678cd87e49ebfaee3f86709211156bf220467bd817e91491cc290bc","slot_count":18,"start":2,"stop":20},"model":"meta/muse-glimmer-1.5","prefix":"BN037","repeat":1,"route":"deepinfra/fp4","slots":20},{"batch":"pool-ba5994536c00fbe4fad92733d4f12ec61d1dcd6c28bb09ae42fb6045b1cb742f","canary":{"max_spend_microusd":45000,"scope_sha256":"f0cd87865970fe36730b9533f9b8fc2f6c14d6b77a473484b1f018d9e08934b2","slot_count":2,"start":0,"stop":2},"held":{"max_spend_microusd":405000,"scope_sha256":"2a4e05cd0c393b9aaea76894e36d87dad35845c79b855086896e6477bfa1c97c","slot_count":18,"start":2,"stop":20},"model":"meta/muse-glimmer-1.5","prefix":"BN038","repeat":1,"route":"deepinfra/fp4","slots":20},{"batch":"pool-961aea3c3d85dc6caf3fc872c6e388a0c10e712c9aa96f56daf7ac0aeef69b5f","canary":{"max_spend_microusd":45000,"scope_sha256":"b7cc854f4df6867d4033235eb67c94af045779c54ffc40a9a24f06a72318c1f8","slot_count":2,"start":0,"stop":2},"held":{"max_spend_microusd":405000,"scope_sha256":"d706c94e6a2f68ebba5e13336217478b151b8df1f5a928010335097725ef4e9e","slot_count":18,"start":2,"stop":20},"model":"meta/muse-glimmer-1.5","prefix":"BN039","repeat":1,"route":"deepinfra/fp4","slots":20},{"batch":"pool-681bf1df9514aa7327d19ee388a1b5b849abf7e317253b701f974971384b4df4","canary":{"max_spend_microusd":45000,"scope_sha256":"c215ef0f20945979532fe8fde3f659a7dfe966aca595f60601a737d054f923ea","slot_count":2,"start":0,"stop":2},"held":{"max_spend_microusd":405000,"scope_sha256":"1dd9a095957ea44d34c5c14bd1f94757a6f9941c7f1199340197762db96444dd","slot_count":18,"start":2,"stop":20},"model":"meta/muse-glimmer-1.5","prefix":"BN040","repeat":1,"route":"deepinfra/fp4","slots":20},{"batch":"pool-7aa04a48b375a98362bdd8f0a810858f7ad6828d3c2eb3f37a01e0211b54a2e8","canary":{"max_spend_microusd":45000,"scope_sha256":"d1a3375922225602fbe3546ffd6c9bd965e26f7b371177272b14a6e7343419b9","slot_count":2,"start":0,"stop":2},"held":{"max_spend_microusd":405000,"scope_sha256":"b571337f88a524197f3c0e02ef49e8eef36b45bcbd72ab5b63be9b40e27983fd","slot_count":18,"start":2,"stop":20},"model":"meta/muse-glimmer-1.5","prefix":"BN041","repeat":1,"route":"deepinfra/fp4","slots":20},{"batch":"pool-c9f3eb4deb25c9e52a682ef52c1c3226263280f6c1e1dffb49c30f37a5c0a989","canary":{"max_spend_microusd":45000,"scope_sha256":"fa85cb2ca182578ca0be8e89e2158c46ec031a8a2f7fb2595c719f5e33a03685","slot_count":2,"start":0,"stop":2},"held":{"max_spend_microusd":405000,"scope_sha256":"ee91cd042a15e8d1e99cbf35e567fc80996c0474115fb63b7164c54710d8ee54","slot_count":18,"start":2,"stop":20},"model":"meta/muse-glimmer-1.5","prefix":"BN042","repeat":1,"route":"deepinfra/fp4","slots":20},{"batch":"pool-9b5f2b217ff810d91dabfe69026aa2bacd7030ec656990638bf81e277c0417cc","canary":{"max_spend_microusd":45000,"scope_sha256":"4346549c7bfd92fc6ac0c1857bbf27879231afc57015a5e1cfa1b51ffe3d70a4","slot_count":2,"start":0,"stop":2},"held":{"max_spend_microusd":405000,"scope_sha256":"07abe1f2ab4c1ce16919306736d0a72a796e70bf72edaa9a83aca539948c3ae8","slot_count":18,"start":2,"stop":20},"model":"meta/muse-glimmer-1.5","prefix":"BN043","repeat":1,"route":"deepinfra/fp4","slots":20},{"batch":"pool-cbc0940ae6513b7e758944ee1b5bd4f4ae960055e9598864eead8ef87c911845","canary":{"max_spend_microusd":45000,"scope_sha256":"04c82eaccbb30109d9d2f21f595f9ccd3ebab80a598e4dc754df7e7335606676","slot_count":2,"start":0,"stop":2},"held":{"max_spend_microusd":405000,"scope_sha256":"1d88618a208ad9b24332d580ac5ce410e568ac3db70f7e9052b9067422ce8a37","slot_count":18,"start":2,"stop":20},"model":"meta/muse-glimmer-1.5","prefix":"BN044","repeat":1,"route":"deepinfra/fp4","slots":20},{"batch":"pool-5e4016dc9f95fe8a02f1ee7af101979d67a6d48cabfa0603fe6c94fa84b6a661","canary":{"max_spend_microusd":45000,"scope_sha256":"6be5311ae67f74dd46029cea962d3efb3273b2a9a8e311ecaba8deb97c2b2f38","slot_count":2,"start":0,"stop":2},"held":{"max_spend_microusd":405000,"scope_sha256":"af8453128ea46e19c4c40ebe28988fba7f129393101eff67f41954c7081f3e02","slot_count":18,"start":2,"stop":20},"model":"meta/muse-glimmer-1.5","prefix":"BN045","repeat":1,"route":"deepinfra/fp4","slots":20},{"batch":"pool-a315ec959be2abd0c2e2da8473b1e19f465ffa73010db86fa3c7d7e0071f9d56","canary":{"max_spend_microusd":45000,"scope_sha256":"e192cd6ab3f9e97aa1c835e89581174f8721ca7573ca162382c4ca0478ee4774","slot_count":2,"start":0,"stop":2},"held":{"max_spend_microusd":405000,"scope_sha256":"47cdbece931abb71a20fe25a236213e2ed820165f1e188a3f8e178cb6c01abeb","slot_count":18,"start":2,"stop":20},"model":"meta/muse-glimmer-1.5","prefix":"BN046","repeat":1,"route":"deepinfra/fp4","slots":20},{"batch":"pool-4b55f4f173e9f4b2305fe4baecab9f0da677625a3e56e1e7ea9de2350903d577","canary":{"max_spend_microusd":45000,"scope_sha256":"219b2d859b1d4c80c8013285b09f2506331f17d2e3ecdb684833a45445cec7b5","slot_count":2,"start":0,"stop":2},"held":{"max_spend_microusd":405000,"scope_sha256":"43a163644fcbaa11e32a81d9505c6cbc438a106a7b311893ff2a10cd3f496937","slot_count":18,"start":2,"stop":20},"model":"meta/muse-glimmer-1.5","prefix":"BN047","repeat":1,"route":"deepinfra/fp4","slots":20},{"batch":"pool-ee1b5c5c950939393d0e9faf58c3d3f9b0826f3c32406103c3fabbd7fe94598e","canary":{"max_spend_microusd":45000,"scope_sha256":"5c5fac32be4b4dc1229d0c4af824bccfcba03d6f44585cd4d8a56f385001eaeb","slot_count":2,"start":0,"stop":2},"held":{"max_spend_microusd":405000,"scope_sha256":"7a26875652f01f8e3f4f5da09c8d9bf060e63ba13fa19adb40f9b0a6bdb611db","slot_count":18,"start":2,"stop":20},"model":"meta/muse-glimmer-1.5","prefix":"BN048","repeat":1,"route":"deepinfra/fp4","slots":20},{"batch":"pool-0ac08438a64059446f0a263151b4c97bf26021b757f5272aca9a6f1d0f53c601","canary":{"max_spend_microusd":45000,"scope_sha256":"ddce448e0f50a50fd4622509c2b242c901d22b8ff1c89b38c09f09b5a8f842c0","slot_count":2,"start":0,"stop":2},"held":{"max_spend_microusd":405000,"scope_sha256":"329687087e02b29fbc4e3578f14ee1d3cd501df1438e42ddfc66ae822d7e785d","slot_count":18,"start":2,"stop":20},"model":"meta/muse-glimmer-1.5","prefix":"BN049","repeat":1,"route":"deepinfra/fp4","slots":20},{"batch":"pool-6ce4645be0ffca84f6de2d8f30ce88e2601ba9d26467076f414037dfc562df43","canary":{"max_spend_microusd":45000,"scope_sha256":"1f75de1ac0eabda332b1bc0565bf181feb00ebb6b29e360d9fed43efd50e932f","slot_count":2,"start":0,"stop":2},"held":{"max_spend_microusd":405000,"scope_sha256":"543b620fef0f4962eecff81baee3137a1dba8677419ef2c44af8d00c8575865a","slot_count":18,"start":2,"stop":20},"model":"meta/muse-glimmer-1.5","prefix":"BN050","repeat":1,"route":"deepinfra/fp4","slots":20},{"batch":"pool-9f0df2d4c9c89bcd7bacec1de3cb2a2a952b1753761e1bf64b397a5b0b429359","canary":{"max_spend_microusd":45000,"scope_sha256":"7cd65828f6b7475c7cb04f519d1bea66a61c807131c40b358b82460cf43f0838","slot_count":2,"start":0,"stop":2},"held":{"max_spend_microusd":405000,"scope_sha256":"66bc34350d5e0abe3a44f8ee6012394aebac6d98747975a10c2786d7c5205c83","slot_count":18,"start":2,"stop":20},"model":"meta/muse-glimmer-1.5","prefix":"BN051","repeat":1,"route":"deepinfra/fp4","slots":20},{"batch":"pool-fdc787029c7371ee478babe6bd2608b22b9b69f323c182a684c7d9d09d6ce093","canary":{"max_spend_microusd":45000,"scope_sha256":"da8596e3b19919e17575de41336bbf5808b439dffae913020cf5965a5ef208c2","slot_count":2,"start":0,"stop":2},"held":{"max_spend_microusd":405000,"scope_sha256":"1a2b7931e55754165379386f883eac2a6d8d92ef7f4df503dc6fd45264997608","slot_count":18,"start":2,"stop":20},"model":"meta/muse-glimmer-1.5","prefix":"BN052","repeat":1,"route":"deepinfra/fp4","slots":20},{"batch":"pool-680c4cb9abdfd11718b92df768151e19d6ff5388ddc832abac83588432f9948f","canary":{"max_spend_microusd":45000,"scope_sha256":"7bb73d3091d8b1cf60c4dabf4c50dc5d1356ae773fc318a82dc886c16240217e","slot_count":2,"start":0,"stop":2},"held":{"max_spend_microusd":405000,"scope_sha256":"bb03c250d825912a1a8b0d7a90f3bc1064e169d09fbf759cc7f8f4d68bc4378a","slot_count":18,"start":2,"stop":20},"model":"meta/muse-glimmer-1.5","prefix":"BN053","repeat":1,"route":"deepinfra/fp4","slots":20},{"batch":"pool-e20ba57bd43fc313309568747420018f46534346ea1771f3f9285b597e7de87d","canary":{"max_spend_microusd":45000,"scope_sha256":"c9b7a4e95b439a4255fcd59ba9099e0f766cd35f59e85f9e15f0a53cea009e48","slot_count":2,"start":0,"stop":2},"held":{"max_spend_microusd":405000,"scope_sha256":"502f2023ae64c9d871c6955bf13d2bcb9f396672eff6529d531d4588ff1a4eb4","slot_count":18,"start":2,"stop":20},"model":"meta/muse-glimmer-1.5","prefix":"BN054","repeat":1,"route":"deepinfra/fp4","slots":20},{"batch":"pool-f9788c6cfef801b37dfda6f8267c19899aec5e8cce09e47b38bffbfbc736aeba","canary":{"max_spend_microusd":45000,"scope_sha256":"9ad137cc086286548236f01c64ce3da3a76d61b0de195534fb06e46cc856df27","slot_count":2,"start":0,"stop":2},"held":{"max_spend_microusd":405000,"scope_sha256":"c28f560315b83c1a05c1f147de42af04ab67ecd91ea3af852601587e6b86f16d","slot_count":18,"start":2,"stop":20},"model":"meta/muse-glimmer-1.5","prefix":"BN055","repeat":1,"route":"deepinfra/fp4","slots":20},{"batch":"pool-20b2923b57c252234508478085c004d324cb15664867048f514270df6dcd62dd","canary":{"max_spend_microusd":45000,"scope_sha256":"670163af8959d40f488c32b8a376509d85ca076c53c50abd2171e7916a6862a0","slot_count":2,"start":0,"stop":2},"held":{"max_spend_microusd":405000,"scope_sha256":"e83bb28a8858c3e6c0dc7f005ba261e6ca9b345348a88cb38199d96fe64b295a","slot_count":18,"start":2,"stop":20},"model":"meta/muse-glimmer-1.5","prefix":"BN056","repeat":1,"route":"deepinfra/fp4","slots":20}],"card":"glimmer-missing-terms-2026-12-26","manifest":"41df18afdb6d25179bb54d4b742ac3cff090d7869416d2137a8406678c9328df","roster":"20c95b751ba05680cc0a423f1933edf7028be0261905c2d67ac07bd231ff4435","source":"48d576c2aa0f108cd4a50c19356a342625ca87d3","status":"review_only","stem":"BN"}$pins$,'UTF8');
  IF encode(sha256(raw),'hex') IS DISTINCT FROM '8268a2f4d71c4ddc1799973ebea6f663c889ef578a296c4342c6784ad15680b9'
  THEN RAISE EXCEPTION 'Muse registration digest mismatch'; END IF;
  doc := convert_from(raw,'UTF8')::jsonb;
  IF doc->>'card' IS DISTINCT FROM 'glimmer-missing-terms-2026-12-26' OR doc->>'status' IS DISTINCT FROM 'review_only'
     OR doc->>'source' IS DISTINCT FROM source_commit OR doc->>'stem' IS DISTINCT FROM 'BN'
     OR jsonb_array_length(doc->'batches') IS DISTINCT FROM 57
  THEN RAISE EXCEPTION 'Muse registration differs'; END IF;
  IF NOT EXISTS (SELECT FROM public.collection_selected_slots)
     OR NOT EXISTS (SELECT FROM pg_proc p
       WHERE p.oid='arena_ops.prioritize_registered_draws(text,boolean)'::regprocedure
       AND encode(sha256(convert_to(p.prosrc,'UTF8')),'hex')='b6ed7e317025b210df07acc94c44ffdd52d2e2d29a00906c808a983ca48dd936')
  THEN RAISE EXCEPTION 'Muse BN requires existing selections and spare priority 1122'; END IF;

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
  THEN RAISE EXCEPTION 'Muse BN missing predecessor inventory'; END IF;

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
           'BN'||lpad((r.i-1)::text,3,'0'),model_id,route_id,1)
       OR r.slots IS NULL OR r.slots NOT BETWEEN 2 AND 20
    THEN RAISE EXCEPTION 'Muse BN invalid block %',r.i; END IF;
    INSERT INTO pg_temp.eval_muse_windows
      SELECT w.x->>'scope_sha256',r.batch,format('Muse BN (glimmer-missing-terms-2026-12-26) %s %s',r.prefix,w.part),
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
    ) THEN RAISE EXCEPTION 'Muse BN native roster differs for %',r.prefix; END IF;

    sizes := sizes || format(' WHEN b.batch_id=%L THEN total<>%s',r.batch,r.slots);
    depths := depths || format(' WHEN b.batch_id=%L THEN 1',r.batch);
    predicates := predicates || format($check$
      OR (batch_id=%L AND slot BETWEEN 0 AND %s AND model=%L AND mode='live' AND attempt=1
          AND scenario_id=%L||(slot+1)::text AND budget_microusd=%s
          AND deepline_key_id IS NULL AND reward_rate_bps IS NOT DISTINCT FROM 13000)$check$,
          r.batch,r.slots-1,model_id,r.prefix||'-s',slot_cap);
  END LOOP;

  IF cardinality(names)<>57 OR (SELECT count(DISTINCT v) FROM unnest(names) v)<>57
     OR (SELECT count(*) FROM pg_temp.eval_muse_windows)<>114
     OR (SELECT sum(slot_count) FROM pg_temp.eval_muse_windows)<>1140
     OR (SELECT sum(max_spend_microusd) FROM pg_temp.eval_muse_windows)<>25650000
     OR (SELECT sum(slot_count*((max_spend_microusd/slot_count*13000+9999)/10000))
           FROM pg_temp.eval_muse_windows)<>33345000
     OR EXISTS (SELECT FROM public.collection_selected_slots WHERE batch_id=ANY(names))
     OR EXISTS (SELECT FROM public.collection_jobs WHERE batch_id=ANY(names))
     OR EXISTS (SELECT FROM public.collection_standing_route_slots
                 WHERE source_batch=ANY(names) OR successor_batch=ANY(names))
     OR EXISTS (SELECT FROM arena_ops.priority_audit JOIN pg_temp.eval_muse_windows USING(scope_sha256))
  THEN RAISE EXCEPTION 'Muse BN inventory or prior activity differs'; END IF;

  -- Refuse a second registration of the same scenario prefix under another manifest.
  IF EXISTS (SELECT FROM public.collection_batches b WHERE b.batch_id<>ALL(names)
              AND (b.scenario_ids->>0) =ANY(ARRAY(SELECT 'BN'||lpad(n::text,3,'0')||'-s1' FROM generate_series(0,56) n)))
  THEN RAISE EXCEPTION 'Muse BN conflicting scenario identity'; END IF;

  INSERT INTO arena_ops.approved_scopes(scope_sha256,purpose,slot_count,max_spend_microusd,enabled)
    SELECT scope_sha256,purpose,slot_count,max_spend_microusd,false FROM pg_temp.eval_muse_windows
    ON CONFLICT (scope_sha256) DO NOTHING;
  IF EXISTS (
    SELECT FROM pg_temp.eval_muse_windows w LEFT JOIN arena_ops.approved_scopes a USING(scope_sha256)
     WHERE (a.purpose,a.slot_count,a.max_spend_microusd)
           IS DISTINCT FROM (w.purpose,w.slot_count,w.max_spend_microusd)
        OR (a.enabled)
  ) OR (SELECT count(*) FROM arena_ops.approved_scopes WHERE purpose LIKE 'Muse BN (glimmer-missing-terms-2026-12-26) %')<>114
    OR (SELECT count(*) FROM arena_ops.approved_scopes a JOIN pg_temp.eval_muse_windows w USING(scope_sha256)
         WHERE a.enabled)<>0
  THEN RAISE EXCEPTION 'Muse BN conflict'; END IF;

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
      THEN RAISE EXCEPTION 'Muse BN unexpected size guard'; END IF;
      IF expected=2 THEN
        anchor := before_depth||' ';
        revised := depths||anchor;
        IF strpos(patched,revised)=0 THEN patched := replace(patched,anchor,revised); END IF;
        IF cardinality(string_to_array(patched,revised))<>2
        THEN RAISE EXCEPTION 'Muse BN unexpected depth guard'; END IF;
      END IF;
    ELSE
      anchor := last_pin; revised := suffix||','||last_pin;
      IF cardinality(string_to_array(body,anchor))<>expected+1
      THEN RAISE EXCEPTION 'Muse BN admission predecessor differs in %',fn; END IF;
      IF strpos(body,revised)>0 THEN patched:=body;
      ELSE patched:=replace(body,anchor,revised); END IF;
      IF cardinality(string_to_array(patched,revised))<>expected+1
      THEN RAISE EXCEPTION 'Muse BN partial admission in %',fn; END IF;
    END IF;
    IF EXISTS (
      SELECT FROM unnest(names) WITH ORDINALITY t(v,i)
       WHERE cardinality(string_to_array(patched,v))<>1+expected
          OR (patched<>body AND strpos(body,v)>0)
    )
    THEN RAISE EXCEPTION 'Muse BN partial or duplicate roster in %',fn; END IF;
    IF patched<>body THEN EXECUTE patched; END IF;
    IF (SELECT to_jsonb(p)-'prosrc' FROM pg_proc p WHERE p.oid=fn) IS DISTINCT FROM attrs
       OR pg_get_functiondef(fn) IS DISTINCT FROM patched
    THEN RAISE EXCEPTION 'Muse BN evaluation function attributes changed in %',fn; END IF;
  END LOOP;

  IF EXISTS (SELECT FROM unnest(names) v WHERE strpos(pg_get_functiondef(
     'public.collection_consume_evaluation_request_v2(uuid,text,text,text,text,text,text,text,bigint,uuid,text,text,text)'::regprocedure),v)>0)
  THEN RAISE EXCEPTION 'Muse BN unexpected v2 admission'; END IF;

  SELECT pg_get_expr(conbin,conrelid) INTO STRICT body FROM pg_constraint
   WHERE conrelid='public.collection_jobs'::regclass
     AND conname='collection_synthetic_key_scope' AND contype='c';
  SELECT count(*) INTO registered FROM unnest(names) v WHERE strpos(body,v)>0;
  IF registered NOT IN (0,cardinality(names))
  THEN RAISE EXCEPTION 'partial Muse BN synthetic-key registration'; END IF;
  IF registered=0 THEN
    ALTER TABLE public.collection_jobs DROP CONSTRAINT collection_synthetic_key_scope;
    EXECUTE format('ALTER TABLE public.collection_jobs ADD CONSTRAINT collection_synthetic_key_scope CHECK ((%s)%s) NOT VALID',
                   body,predicates);
  END IF;
  SELECT pg_get_expr(conbin,conrelid) INTO STRICT body FROM pg_constraint
   WHERE conrelid='public.collection_jobs'::regclass
     AND conname='collection_synthetic_key_scope' AND contype='c';
  IF EXISTS (SELECT FROM unnest(names) v WHERE cardinality(string_to_array(body,v))<>2)
  THEN RAISE EXCEPTION 'Muse BN synthetic-key registration is partial or duplicated'; END IF;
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
          WHERE batch_id=ANY(batches))<>57
     OR (SELECT count(*) FROM arena_ops.approved_scopes WHERE purpose LIKE 'Muse BN (glimmer-missing-terms-2026-12-26) %')<>114
     OR (SELECT count(*) FROM arena_ops.approved_scopes a JOIN pg_temp.eval_muse_windows w USING(scope_sha256)
          WHERE a.enabled)<>0
     OR EXISTS (
       SELECT FROM pg_temp.eval_muse_windows w LEFT JOIN arena_ops.approved_scopes a USING(scope_sha256)
        WHERE (a.purpose,a.slot_count,a.max_spend_microusd)
              IS DISTINCT FROM (w.purpose,w.slot_count,w.max_spend_microusd)
           OR (a.enabled)
     )
  THEN RAISE EXCEPTION 'Muse BN opening drift or prior activity'; END IF;

END $release$;
DROP TABLE pg_temp.eval_muse_windows;
COMMIT;
