-- GLM 5.3 Flash's contact headroom read (Poet-26B card glm-contact-headroom) moves to inceptron/fp8. LAB COORDINATOR
-- ruled the switch on December 18 after the near-ai/fp8 P9 pilot lost 4 of 8 units to the provider's shared-pool 429s
-- (40% delivery failure over the 10 pilot units, against the card's 5%), though the fallback's written trigger was not
-- met (Poet-26B docs/decisions.md, December 18). Approvals only: no roster, function, job or row is created or deleted.
-- Evaluation only: no reply enters any training store, and reasoning-on outputs train nothing.
--
-- Disables (never deletes) every GLM approval that no longer runs: 1006's ten near-ai contact-P10 approvals, 1009's
-- eight unreleased near-ai retry P9 blocks and 1009's two 2-slot inceptron canaries.
-- Approves the inceptron read at 11,200 micro-USD a slot, released one slot at a time through the pilot so it runs at
-- concurrency 1 (the canary is one slot since this lane's SOLO_CANARY_SLOTS change). Fails closed unless 1006's P9 canary and the retry's
-- canary and pilot are the only GLM scopes ever released:
--   contact-P9   canary unit 1, pilot units 2-10 one slot each, seven 25-unit blocks and the last 15-unit block;
--   contact-P10  canary unit 1, units 2-25, then seven 25-unit blocks.
-- 27 scope digests, 400 slots, 4,480,000 micro-USD of caps. With the retry's issued canary and pilot (112,000) and
-- 1006's issued P9 canary (23,000), every approval of the card holds 4,615,000 micro-USD of provider charges,
-- 5.9995 USD of subnet emissions at 13,000 bps, within the card's 6.00 USD. Approval spends nothing.
-- Requires 1009 (the inceptron rosters).
BEGIN;
SET LOCAL search_path = pg_catalog;
SET LOCAL lock_timeout = '5s';
SET LOCAL statement_timeout = '30s';
SELECT pg_advisory_xact_lock(hashtextextended('lab-arena-claim-control',0));
SELECT pg_advisory_xact_lock(hashtextextended('collection_claim:finney:71',0));

DO $preflight$
BEGIN
  IF to_regclass('arena_ops.approved_scopes') IS NULL OR (SELECT count(*) FROM public.collection_evaluation_rosters
       WHERE batch_id IN ('pool-f88b23c8c239fee0f90f2bc6830454ef832e500264cf9672143a92d8ccd860fe','pool-fca39d3b813ea9f77a973980c597999e9481dad47c75c115198194d34355ffb6'))<>2
  THEN RAISE EXCEPTION 'migration 1013 requires migration 1009'; END IF;
  -- The card's cap counts these issued scopes: 1006's near-ai P9 canary and the retry's canary and pilot.
  IF (SELECT count(DISTINCT scope_sha256) FROM arena_ops.priority_audit WHERE applied AND scope_sha256 IN (
       '6c020751441b887dd9b2316323bb513b4e02ffadb048ccc4433df85b7e58450a','1117ca8a9c7a566f46c974ef0d39c261adf619fa634c0a6eacebe6a757285424','7d5e2d2e4545fa1581ae92e652f3f827148ae9900f9555b95a17fb4f49d02bc9'))<>3
  THEN RAISE EXCEPTION 'the GLM 5.3 Flash issued scopes differ'; END IF;
  -- No approval this migration disables, and none of 1006's other P9 approvals (1009 disabled them), was ever
  -- released, so none adds to the card's spend.
  IF EXISTS (SELECT FROM arena_ops.priority_audit WHERE applied AND scope_sha256 IN (
       'cc5d88570655c8e158fbeca6a658c5890d8d00113ca3446e03ff34b60a042e14','745427d97e294fe3f34ebb3dd0d5b8f23963e85231a111441017de868d16d442','56258203b2aa4b11370cd806220c96c77668a27e0e296b93c767b2446104ab0e','d61e632d57eb449fceeaab4256c9471d20821bafb0651ef8471ec87db3928d0c','dc2e2a86dd4bca398a4a6d5956cfe905d8a6bff7bed7f4644a202da33cfde207','c7d41eb7aa322858e2367e2cf184c5a95f105b04a551a5e02080e0dfad4eb21e','e91b7479e49711f0fa8b27da0e4d831e0cbec6ddd278b0ad0b980ddbd2d508c2','4ca7cf9fd1c8e87823272d2c35627b50d282fd134627e1ed11ee7bacf76613c8','6d49fd2acd622d32ef685e35d78569c877b526caa73cc94d00bd1b27ccb8944d','2c41eeed5ceff310f09f8d2ff4612ba82f875c9e04da222e49d931015b2b2980','e8732433660bf697f6a823d7aeb836f1d270fd7c715ea16928c3cf86356a530e','0b553e9a594d4e86f67187776a39997cfaf99b82b72f494fb01b5dac7590cb39','7bd1186606ca073fef1f2ae88622b59b4c762001da8da6d9bc2c3f743b051358','d8b4e260ac36dc4e52eabd9dd7ede38183704198cd6cb2f08283583c3723c77c','b219d028d16001ef2f636686c2a892da9c5eaf2715115afd6d80202db8b0eadc','61700c4270d5e9c1db137027ef1455cc2b2a171286f779365821817102991603','8f10db08b83c7464ceb338c669fdf922eb5a4980523a6a414f3238df9ab6e21e','5a19a3db525e5804111321822bebb164d463cd97c7c2443ab328fa6e5dd975f8','1f9f8384545b3396aba313cafdab14ab6fb2f0b969c11476ac5b34b50c6d0ded','aed14afa8f7247e29afab09226e4a6a7c69941f09cfb4363cdd2d7c5a7839601',
       'b0e0a5dbc60beeec74ac9f7e116b8d67f72d3d7e2d5f9c536811fee6580f7056','0c99d106cfce703e0d076e025f303de48fc1632bcab5f975ab7655b15008ea4b','1cbddb37d11561338e5ce587efa6f1e05763248d541d81ecec72e306f98c3492','ffa2f53a60d491f1a1d05884bd0f5020cf0f062b9aadbd60748a39b19fffd35a','15a097fb89db2686443641a77740cc53f0e931f3b3e91eeb3f7073ccca24538c','579bd17f266a7cf07dfbc2ea00d5673dd2ec23cdbec30c4d23b89873a45b0e9c','7f02b90bd5cc62cd277eed69aa0479cce6614325ae510fc52bb6d98ec828bbe2','b16ecffc3f3a6b2793d6b6b2ce98cd9ce535ebc5934ccd654dccc158520570ae','983f4aa816ad93001728d09eb4e64160de5828aef1fc1121ec8e6356f064a802'))
  THEN RAISE EXCEPTION 'a GLM 5.3 Flash approval to disable was already released'; END IF;
END
$preflight$;

UPDATE arena_ops.approved_scopes SET enabled=false
 WHERE enabled AND purpose LIKE 'SN71 P-panel GLM-5.3-Flash %' AND (scope_sha256,slot_count,max_spend_microusd) IN (VALUES
    ('cc5d88570655c8e158fbeca6a658c5890d8d00113ca3446e03ff34b60a042e14',2,23000::bigint),
    ('745427d97e294fe3f34ebb3dd0d5b8f23963e85231a111441017de868d16d442',8,92000::bigint),
    ('56258203b2aa4b11370cd806220c96c77668a27e0e296b93c767b2446104ab0e',25,287500::bigint),
    ('d61e632d57eb449fceeaab4256c9471d20821bafb0651ef8471ec87db3928d0c',25,287500::bigint),
    ('dc2e2a86dd4bca398a4a6d5956cfe905d8a6bff7bed7f4644a202da33cfde207',25,287500::bigint),
    ('c7d41eb7aa322858e2367e2cf184c5a95f105b04a551a5e02080e0dfad4eb21e',25,287500::bigint),
    ('e91b7479e49711f0fa8b27da0e4d831e0cbec6ddd278b0ad0b980ddbd2d508c2',25,287500::bigint),
    ('4ca7cf9fd1c8e87823272d2c35627b50d282fd134627e1ed11ee7bacf76613c8',25,287500::bigint),
    ('6d49fd2acd622d32ef685e35d78569c877b526caa73cc94d00bd1b27ccb8944d',25,287500::bigint),
    ('2c41eeed5ceff310f09f8d2ff4612ba82f875c9e04da222e49d931015b2b2980',15,172500::bigint),
    ('e8732433660bf697f6a823d7aeb836f1d270fd7c715ea16928c3cf86356a530e',25,280000::bigint),
    ('0b553e9a594d4e86f67187776a39997cfaf99b82b72f494fb01b5dac7590cb39',25,280000::bigint),
    ('7bd1186606ca073fef1f2ae88622b59b4c762001da8da6d9bc2c3f743b051358',25,280000::bigint),
    ('d8b4e260ac36dc4e52eabd9dd7ede38183704198cd6cb2f08283583c3723c77c',25,280000::bigint),
    ('b219d028d16001ef2f636686c2a892da9c5eaf2715115afd6d80202db8b0eadc',25,280000::bigint),
    ('61700c4270d5e9c1db137027ef1455cc2b2a171286f779365821817102991603',25,280000::bigint),
    ('8f10db08b83c7464ceb338c669fdf922eb5a4980523a6a414f3238df9ab6e21e',25,280000::bigint),
    ('5a19a3db525e5804111321822bebb164d463cd97c7c2443ab328fa6e5dd975f8',15,168000::bigint),
    ('1f9f8384545b3396aba313cafdab14ab6fb2f0b969c11476ac5b34b50c6d0ded',2,22400::bigint),
    ('aed14afa8f7247e29afab09226e4a6a7c69941f09cfb4363cdd2d7c5a7839601',2,22400::bigint));

INSERT INTO arena_ops.approved_scopes(scope_sha256,purpose,slot_count,max_spend_microusd) VALUES
  ('9d3339cc2b0b101b4270dd1b2f2dfffddd9a34c1ac545423e3075ae9f780ff64',
   'SN71 P-panel GLM-5.3-Flash inceptron/fp8 provider-default contact-P9 pilot canary unit 1 (1 slot, PC9-s40000000..PC9-s40000000)',1,11200),
  ('d1445549b2a30881e821c452ffe028466bdd84b094abcf059fb871960fb17cea',
   'SN71 P-panel GLM-5.3-Flash inceptron/fp8 provider-default contact-P9 pilot unit 2 (1 slot, PC9-s40000001..PC9-s40000001)',1,11200),
  ('f970061480aa00ab925083ff552618c37b32bd1bdf03c4909cbaf0facf7ad37d',
   'SN71 P-panel GLM-5.3-Flash inceptron/fp8 provider-default contact-P9 pilot unit 3 (1 slot, PC9-s40000002..PC9-s40000002)',1,11200),
  ('c621da43be50b85fb283750da22440d272bfa5fdf0e8c85f163bc354d8d18122',
   'SN71 P-panel GLM-5.3-Flash inceptron/fp8 provider-default contact-P9 pilot unit 4 (1 slot, PC9-s40000003..PC9-s40000003)',1,11200),
  ('5fb20a5884809e189bb334a6194c079e34efec7ff6bd7a3b630a7c08d2a8a916',
   'SN71 P-panel GLM-5.3-Flash inceptron/fp8 provider-default contact-P9 pilot unit 5 (1 slot, PC9-s40000004..PC9-s40000004)',1,11200),
  ('332d7aa40795eec16328b34ed2180cb2ee5af45b26754f07f94eaef827d90365',
   'SN71 P-panel GLM-5.3-Flash inceptron/fp8 provider-default contact-P9 pilot unit 6 (1 slot, PC9-s40000005..PC9-s40000005)',1,11200),
  ('d50704e91fbeae32d2d086c73701f8d0b2fb2989dbc846f31539cdd61c5fb931',
   'SN71 P-panel GLM-5.3-Flash inceptron/fp8 provider-default contact-P9 pilot unit 7 (1 slot, PC9-s40000006..PC9-s40000006)',1,11200),
  ('dc5c7af5bfa5ca6f2aadf00ba1af0a7d0ecaee03ed526fa6f3ef9834df71d216',
   'SN71 P-panel GLM-5.3-Flash inceptron/fp8 provider-default contact-P9 pilot unit 8 (1 slot, PC9-s40000007..PC9-s40000007)',1,11200),
  ('8842c1508cae42c9a2c1abc9e4e10ae1101778fe6e5efcde9ffa7c3d9c226da4',
   'SN71 P-panel GLM-5.3-Flash inceptron/fp8 provider-default contact-P9 pilot unit 9 (1 slot, PC9-s40000008..PC9-s40000008)',1,11200),
  ('21da1e0a453e2dc5ba84f111d4e43c5f88c13db196f42c50fc74cdeb36410cf2',
   'SN71 P-panel GLM-5.3-Flash inceptron/fp8 provider-default contact-P9 pilot unit 10 (1 slot, PC9-s40000009..PC9-s40000009)',1,11200),
  ('15a702006970fdeed01d01805858fe8071ebabd6ae10522839aeb0d137adbef4',
   'SN71 P-panel GLM-5.3-Flash inceptron/fp8 provider-default contact-P9 block units 11-35 (25 slots, PC9-s40000010..PC9-s40000034)',25,280000),
  ('3d06568c2dc8f6a03f3772a8c4f4df1210e7058dc389692bec6cd3219714186d',
   'SN71 P-panel GLM-5.3-Flash inceptron/fp8 provider-default contact-P9 block units 36-60 (25 slots, PC9-s40000035..PC9-s40000059)',25,280000),
  ('8b8de461adc5dbc0580b0c6916d9258ad0a00496f9a680c9a18f23844c1a3e20',
   'SN71 P-panel GLM-5.3-Flash inceptron/fp8 provider-default contact-P9 block units 61-85 (25 slots, PC9-s40000060..PC9-s40000084)',25,280000),
  ('3a86c97d18ad753be1948d3684a95a4ad925c3ff968df54dc8469d59eaa7d26c',
   'SN71 P-panel GLM-5.3-Flash inceptron/fp8 provider-default contact-P9 block units 86-110 (25 slots, PC9-s40000085..PC9-s40000109)',25,280000),
  ('37332817156c44d70cb2cf8cd17a103fa11f0b8f8e3813ddd45757e86d1e723d',
   'SN71 P-panel GLM-5.3-Flash inceptron/fp8 provider-default contact-P9 block units 111-135 (25 slots, PC9-s40000110..PC9-s40000134)',25,280000),
  ('71132e6a16cf18651e2c522b9d80d205e5be2c8a82ff353e080c241afd27a8d8',
   'SN71 P-panel GLM-5.3-Flash inceptron/fp8 provider-default contact-P9 block units 136-160 (25 slots, PC9-s40000135..PC9-s40000159)',25,280000),
  ('3e7638c2362711a482863b413880e117c2f6d55263774286a4b1daefbfd63b2e',
   'SN71 P-panel GLM-5.3-Flash inceptron/fp8 provider-default contact-P9 block units 161-185 (25 slots, PC9-s40000160..PC9-s40000184)',25,280000),
  ('c70a67d93f9550b9e26728d5cfbed7cd3958e740cf12c46f36b86e115717c8ab',
   'SN71 P-panel GLM-5.3-Flash inceptron/fp8 provider-default contact-P9 block units 186-200 (15 slots, PC9-s40000185..PC9-s40000199)',15,168000),
  ('012112c1c116c80c10865261d3b11e5d1219851293fe7132166c27aa9970ac89',
   'SN71 P-panel GLM-5.3-Flash inceptron/fp8 provider-default contact-P10 pilot canary unit 1 (1 slot, PC10-s40000000..PC10-s40000000)',1,11200),
  ('5753b12a5c92775215c5d3f2f062af980a176fa362490ff55cc1bc557f4f46ef',
   'SN71 P-panel GLM-5.3-Flash inceptron/fp8 provider-default contact-P10 block units 2-25 (24 slots, PC10-s40000001..PC10-s40000024)',24,268800),
  ('801a4b1fbacd97ff626c6d15dd8b10e220d7acde4f6c5f6392c15ddf5d1f341f',
   'SN71 P-panel GLM-5.3-Flash inceptron/fp8 provider-default contact-P10 block units 26-50 (25 slots, PC10-s40000025..PC10-s40000049)',25,280000),
  ('ecef12f34ea5bcc4437b5bd9a96f01467e1562a785ced9d6e5cc09d75791f4c7',
   'SN71 P-panel GLM-5.3-Flash inceptron/fp8 provider-default contact-P10 block units 51-75 (25 slots, PC10-s40000050..PC10-s40000074)',25,280000),
  ('eebd41a2e769c2ea387f09fe81b2339cbd9067ec7e274400c449add5d3aa2f0d',
   'SN71 P-panel GLM-5.3-Flash inceptron/fp8 provider-default contact-P10 block units 76-100 (25 slots, PC10-s40000075..PC10-s40000099)',25,280000),
  ('5b82ffd8346dbe2f58e77a8b86a1f2d6505b94a3d86b7083f283345bea29fb69',
   'SN71 P-panel GLM-5.3-Flash inceptron/fp8 provider-default contact-P10 block units 101-125 (25 slots, PC10-s40000100..PC10-s40000124)',25,280000),
  ('250eb8c396bfd4617c6562bf6413674332f74fd6c70d1718bfc49bc71357214f',
   'SN71 P-panel GLM-5.3-Flash inceptron/fp8 provider-default contact-P10 block units 126-150 (25 slots, PC10-s40000125..PC10-s40000149)',25,280000),
  ('5325f5983a52426f0cbeebd204c835ce0159e10cb7f571dcff04b18f601ffec3',
   'SN71 P-panel GLM-5.3-Flash inceptron/fp8 provider-default contact-P10 block units 151-175 (25 slots, PC10-s40000150..PC10-s40000174)',25,280000),
  ('7272405ad45f5356711399a9f9ea24e45841a9df0785cc67ad0a6bd129fd10d7',
   'SN71 P-panel GLM-5.3-Flash inceptron/fp8 provider-default contact-P10 block units 176-200 (25 slots, PC10-s40000175..PC10-s40000199)',25,280000)
ON CONFLICT (scope_sha256) DO NOTHING;

DO $check$
BEGIN
  IF (SELECT count(*) FROM arena_ops.approved_scopes WHERE NOT enabled AND purpose LIKE 'SN71 P-panel GLM-5.3-Flash %'
       AND (scope_sha256,slot_count,max_spend_microusd) IN (VALUES
    ('cc5d88570655c8e158fbeca6a658c5890d8d00113ca3446e03ff34b60a042e14',2,23000::bigint),
    ('745427d97e294fe3f34ebb3dd0d5b8f23963e85231a111441017de868d16d442',8,92000::bigint),
    ('56258203b2aa4b11370cd806220c96c77668a27e0e296b93c767b2446104ab0e',25,287500::bigint),
    ('d61e632d57eb449fceeaab4256c9471d20821bafb0651ef8471ec87db3928d0c',25,287500::bigint),
    ('dc2e2a86dd4bca398a4a6d5956cfe905d8a6bff7bed7f4644a202da33cfde207',25,287500::bigint),
    ('c7d41eb7aa322858e2367e2cf184c5a95f105b04a551a5e02080e0dfad4eb21e',25,287500::bigint),
    ('e91b7479e49711f0fa8b27da0e4d831e0cbec6ddd278b0ad0b980ddbd2d508c2',25,287500::bigint),
    ('4ca7cf9fd1c8e87823272d2c35627b50d282fd134627e1ed11ee7bacf76613c8',25,287500::bigint),
    ('6d49fd2acd622d32ef685e35d78569c877b526caa73cc94d00bd1b27ccb8944d',25,287500::bigint),
    ('2c41eeed5ceff310f09f8d2ff4612ba82f875c9e04da222e49d931015b2b2980',15,172500::bigint),
    ('e8732433660bf697f6a823d7aeb836f1d270fd7c715ea16928c3cf86356a530e',25,280000::bigint),
    ('0b553e9a594d4e86f67187776a39997cfaf99b82b72f494fb01b5dac7590cb39',25,280000::bigint),
    ('7bd1186606ca073fef1f2ae88622b59b4c762001da8da6d9bc2c3f743b051358',25,280000::bigint),
    ('d8b4e260ac36dc4e52eabd9dd7ede38183704198cd6cb2f08283583c3723c77c',25,280000::bigint),
    ('b219d028d16001ef2f636686c2a892da9c5eaf2715115afd6d80202db8b0eadc',25,280000::bigint),
    ('61700c4270d5e9c1db137027ef1455cc2b2a171286f779365821817102991603',25,280000::bigint),
    ('8f10db08b83c7464ceb338c669fdf922eb5a4980523a6a414f3238df9ab6e21e',25,280000::bigint),
    ('5a19a3db525e5804111321822bebb164d463cd97c7c2443ab328fa6e5dd975f8',15,168000::bigint),
    ('1f9f8384545b3396aba313cafdab14ab6fb2f0b969c11476ac5b34b50c6d0ded',2,22400::bigint),
    ('aed14afa8f7247e29afab09226e4a6a7c69941f09cfb4363cdd2d7c5a7839601',2,22400::bigint)))
     <> 20 THEN RAISE EXCEPTION 'GLM 5.3 Flash approvals to disable differ'; END IF;
  IF (SELECT count(*) FROM arena_ops.approved_scopes
       WHERE enabled AND (scope_sha256,purpose,slot_count,max_spend_microusd) IN (VALUES
       ('9d3339cc2b0b101b4270dd1b2f2dfffddd9a34c1ac545423e3075ae9f780ff64','SN71 P-panel GLM-5.3-Flash inceptron/fp8 provider-default contact-P9 pilot canary unit 1 (1 slot, PC9-s40000000..PC9-s40000000)',1,11200::bigint),
       ('d1445549b2a30881e821c452ffe028466bdd84b094abcf059fb871960fb17cea','SN71 P-panel GLM-5.3-Flash inceptron/fp8 provider-default contact-P9 pilot unit 2 (1 slot, PC9-s40000001..PC9-s40000001)',1,11200::bigint),
       ('f970061480aa00ab925083ff552618c37b32bd1bdf03c4909cbaf0facf7ad37d','SN71 P-panel GLM-5.3-Flash inceptron/fp8 provider-default contact-P9 pilot unit 3 (1 slot, PC9-s40000002..PC9-s40000002)',1,11200::bigint),
       ('c621da43be50b85fb283750da22440d272bfa5fdf0e8c85f163bc354d8d18122','SN71 P-panel GLM-5.3-Flash inceptron/fp8 provider-default contact-P9 pilot unit 4 (1 slot, PC9-s40000003..PC9-s40000003)',1,11200::bigint),
       ('5fb20a5884809e189bb334a6194c079e34efec7ff6bd7a3b630a7c08d2a8a916','SN71 P-panel GLM-5.3-Flash inceptron/fp8 provider-default contact-P9 pilot unit 5 (1 slot, PC9-s40000004..PC9-s40000004)',1,11200::bigint),
       ('332d7aa40795eec16328b34ed2180cb2ee5af45b26754f07f94eaef827d90365','SN71 P-panel GLM-5.3-Flash inceptron/fp8 provider-default contact-P9 pilot unit 6 (1 slot, PC9-s40000005..PC9-s40000005)',1,11200::bigint),
       ('d50704e91fbeae32d2d086c73701f8d0b2fb2989dbc846f31539cdd61c5fb931','SN71 P-panel GLM-5.3-Flash inceptron/fp8 provider-default contact-P9 pilot unit 7 (1 slot, PC9-s40000006..PC9-s40000006)',1,11200::bigint),
       ('dc5c7af5bfa5ca6f2aadf00ba1af0a7d0ecaee03ed526fa6f3ef9834df71d216','SN71 P-panel GLM-5.3-Flash inceptron/fp8 provider-default contact-P9 pilot unit 8 (1 slot, PC9-s40000007..PC9-s40000007)',1,11200::bigint),
       ('8842c1508cae42c9a2c1abc9e4e10ae1101778fe6e5efcde9ffa7c3d9c226da4','SN71 P-panel GLM-5.3-Flash inceptron/fp8 provider-default contact-P9 pilot unit 9 (1 slot, PC9-s40000008..PC9-s40000008)',1,11200::bigint),
       ('21da1e0a453e2dc5ba84f111d4e43c5f88c13db196f42c50fc74cdeb36410cf2','SN71 P-panel GLM-5.3-Flash inceptron/fp8 provider-default contact-P9 pilot unit 10 (1 slot, PC9-s40000009..PC9-s40000009)',1,11200::bigint),
       ('15a702006970fdeed01d01805858fe8071ebabd6ae10522839aeb0d137adbef4','SN71 P-panel GLM-5.3-Flash inceptron/fp8 provider-default contact-P9 block units 11-35 (25 slots, PC9-s40000010..PC9-s40000034)',25,280000::bigint),
       ('3d06568c2dc8f6a03f3772a8c4f4df1210e7058dc389692bec6cd3219714186d','SN71 P-panel GLM-5.3-Flash inceptron/fp8 provider-default contact-P9 block units 36-60 (25 slots, PC9-s40000035..PC9-s40000059)',25,280000::bigint),
       ('8b8de461adc5dbc0580b0c6916d9258ad0a00496f9a680c9a18f23844c1a3e20','SN71 P-panel GLM-5.3-Flash inceptron/fp8 provider-default contact-P9 block units 61-85 (25 slots, PC9-s40000060..PC9-s40000084)',25,280000::bigint),
       ('3a86c97d18ad753be1948d3684a95a4ad925c3ff968df54dc8469d59eaa7d26c','SN71 P-panel GLM-5.3-Flash inceptron/fp8 provider-default contact-P9 block units 86-110 (25 slots, PC9-s40000085..PC9-s40000109)',25,280000::bigint),
       ('37332817156c44d70cb2cf8cd17a103fa11f0b8f8e3813ddd45757e86d1e723d','SN71 P-panel GLM-5.3-Flash inceptron/fp8 provider-default contact-P9 block units 111-135 (25 slots, PC9-s40000110..PC9-s40000134)',25,280000::bigint),
       ('71132e6a16cf18651e2c522b9d80d205e5be2c8a82ff353e080c241afd27a8d8','SN71 P-panel GLM-5.3-Flash inceptron/fp8 provider-default contact-P9 block units 136-160 (25 slots, PC9-s40000135..PC9-s40000159)',25,280000::bigint),
       ('3e7638c2362711a482863b413880e117c2f6d55263774286a4b1daefbfd63b2e','SN71 P-panel GLM-5.3-Flash inceptron/fp8 provider-default contact-P9 block units 161-185 (25 slots, PC9-s40000160..PC9-s40000184)',25,280000::bigint),
       ('c70a67d93f9550b9e26728d5cfbed7cd3958e740cf12c46f36b86e115717c8ab','SN71 P-panel GLM-5.3-Flash inceptron/fp8 provider-default contact-P9 block units 186-200 (15 slots, PC9-s40000185..PC9-s40000199)',15,168000::bigint),
       ('012112c1c116c80c10865261d3b11e5d1219851293fe7132166c27aa9970ac89','SN71 P-panel GLM-5.3-Flash inceptron/fp8 provider-default contact-P10 pilot canary unit 1 (1 slot, PC10-s40000000..PC10-s40000000)',1,11200::bigint),
       ('5753b12a5c92775215c5d3f2f062af980a176fa362490ff55cc1bc557f4f46ef','SN71 P-panel GLM-5.3-Flash inceptron/fp8 provider-default contact-P10 block units 2-25 (24 slots, PC10-s40000001..PC10-s40000024)',24,268800::bigint),
       ('801a4b1fbacd97ff626c6d15dd8b10e220d7acde4f6c5f6392c15ddf5d1f341f','SN71 P-panel GLM-5.3-Flash inceptron/fp8 provider-default contact-P10 block units 26-50 (25 slots, PC10-s40000025..PC10-s40000049)',25,280000::bigint),
       ('ecef12f34ea5bcc4437b5bd9a96f01467e1562a785ced9d6e5cc09d75791f4c7','SN71 P-panel GLM-5.3-Flash inceptron/fp8 provider-default contact-P10 block units 51-75 (25 slots, PC10-s40000050..PC10-s40000074)',25,280000::bigint),
       ('eebd41a2e769c2ea387f09fe81b2339cbd9067ec7e274400c449add5d3aa2f0d','SN71 P-panel GLM-5.3-Flash inceptron/fp8 provider-default contact-P10 block units 76-100 (25 slots, PC10-s40000075..PC10-s40000099)',25,280000::bigint),
       ('5b82ffd8346dbe2f58e77a8b86a1f2d6505b94a3d86b7083f283345bea29fb69','SN71 P-panel GLM-5.3-Flash inceptron/fp8 provider-default contact-P10 block units 101-125 (25 slots, PC10-s40000100..PC10-s40000124)',25,280000::bigint),
       ('250eb8c396bfd4617c6562bf6413674332f74fd6c70d1718bfc49bc71357214f','SN71 P-panel GLM-5.3-Flash inceptron/fp8 provider-default contact-P10 block units 126-150 (25 slots, PC10-s40000125..PC10-s40000149)',25,280000::bigint),
       ('5325f5983a52426f0cbeebd204c835ce0159e10cb7f571dcff04b18f601ffec3','SN71 P-panel GLM-5.3-Flash inceptron/fp8 provider-default contact-P10 block units 151-175 (25 slots, PC10-s40000150..PC10-s40000174)',25,280000::bigint),
       ('7272405ad45f5356711399a9f9ea24e45841a9df0785cc67ad0a6bd129fd10d7','SN71 P-panel GLM-5.3-Flash inceptron/fp8 provider-default contact-P10 block units 176-200 (25 slots, PC10-s40000175..PC10-s40000199)',25,280000::bigint)))
     <> 27 THEN RAISE EXCEPTION 'approved 1013 evaluation scopes differ'; END IF;
  -- The card's enabled GLM 5.3 Flash scopes; with 1006's issued P9 canary (23,000) they make the card's whole approval.
  IF (SELECT sum(max_spend_microusd) FROM arena_ops.approved_scopes WHERE enabled AND purpose LIKE 'SN71 P-panel GLM-5.3-Flash %')
     <> 4592000 THEN RAISE EXCEPTION 'GLM 5.3 Flash approvals exceed the card cap'; END IF;
END
$check$;
COMMIT;
