-- Register the other five DeepSeek-V4.1-Flash-1214 P-panel rosters on parasail/fp8, the route the arm picked,
-- and approve their canaries and the rest of all six parasail/fp8 rosters. Evaluation only; outputs never
-- enter a training store. Poet commit 72ed44fa, Stage 1 unit IDs, 64 requests per job, 150,000 micro-USD per
-- job, one slot per unit, 200 units per roster, as in 970.
--
-- Card open-teacher-deepseek-1214-2026-12-14, amended by Poet-26B PRs 724 and 725: the arm takes the first
-- route in order whose canary is accepted with no 429 and passes the reasoning-off check, then runs all
-- six rosters fresh on 200 units on that route. parasail/fp8 (fp8) is first in the order, and its canary
-- (970, flash1214_pick_parasail_p10_off) was accepted with no 429, reasoning off verified and kept 0,
-- 0.00076 USD of charges (December 15). This migration registers:
--   * flash1214_pick_parasail_p9_off, _p8_off: reasoning off (effort none);
--   * flash1214_pick_parasail_p10, _p9, _p8: provider default, evaluation only.
-- No code change: the stages are in collection_p_panel_spec.PICK_STAGES since 970.
--
-- The money bound is unchanged: $10 of settled charges for Flash 1214 (one arm, every route).
--
-- Admits eleven queue-priority scope digests: the five new rosters' one-unit canaries (5 slots, 750,000
-- micro-USD of caps) and one receipt per parasail/fp8 roster for slots 1-199 (6 x 199 slots, 179,100,000
-- micro-USD of caps). Approval spends nothing; the SUBNET desk selects a batch receipt only after that
-- roster's canary passes, one receipt at a time, under the $10 bound. Requires 972 (Sol openai rosters), which chained onto 971.
BEGIN;
SET LOCAL search_path=pg_catalog;
SET LOCAL lock_timeout='5s';
SET LOCAL statement_timeout='60s';
SELECT pg_advisory_xact_lock(hashtextextended('lab-arena-claim-control',0));
SELECT pg_advisory_xact_lock(hashtextextended('collection_claim:finney:71',0));

DO $register$
DECLARE
 pp_opus_p10 constant text:='pool-adf8fdcbbc023017bf02ba7833da9dc72eb4534f0c93f34885b162600a541af0';
 pp_opus_p9 constant text:='pool-f9dd28043f3c83148989514df24fc07d75fbe0d34fe7ac1de3782b454042f581';
 pp_opus_p8 constant text:='pool-e263ab42a8c936d5b581ebc73f67d91dcc6fcfbe2adac1ec0d0232b23624683a';
 pp_pro_kimi_p9p10_off constant text:='pool-31e0dbb9839e216de5299f6282190fa93d97f735d53e5dd66ca2b40b861a03e8';
 pp_qwen_flash_p9p10_off constant text:='pool-63ecf2e71846f346e704d17c16f126e4cc6e35a655013b6a1be2a8379066d5e4';
 pp_mistral_nemotron_p9p10_off constant text:='pool-f987bbd42c4a391ba00f4bb2aebec70cbc948f55850abff81b93bb0fd201175d';
 pp_sol_p10 constant text:='pool-103d44ceb5164db9907715929798a3783192fc56c56188a345607fda3ca887c3';
 pp_sol_p9 constant text:='pool-f00e2fa7009f4cad753c9c3bf0b885f7c0e5ee04e537ae59bbb92e81387ccab8';
 pp_sol_p8 constant text:='pool-ccaa8ebf8a38a0b23f05eb02a6022f79de987bb033693da35bbd75ee5ddf8ca8';
 pp_pro_p10_off constant text:='pool-0803305b905b50467545a533fd16a8888ecf1704c8222f36fd17a2d4ad5af04c';
 pp_pro_p9_off constant text:='pool-286a0c0c2c50fbee13453a1e9fd704ba15b1c6446bef6776d8a157e31449e6e3';
 pp_flash1214_p10_off constant text:='pool-f89710c941b7aa5523ffd82b3d1aacba1a37c36b397ba88dc356e844d8bfd984';
 pp_flash1214_p9_off constant text:='pool-bfd9b2f568f7139d212cd1ece698d3fe3710037403e85a062162bb438665817d';
 pp_flash1214_p8_off constant text:='pool-02abe1e56c7ad504e72231c199a5f3985f59c6e046d660d5493d5269a542b5d1';
 pp_flash1214_p10 constant text:='pool-8f887f6bc2387430a199412479199e39e05f3e649e55b6855cdb997591b03e23';
 pp_flash1214_p9 constant text:='pool-60822a4659eb71458041003014fab8b6358e8d86b14b973c1b5287971e23abc9';
 pp_flash1214_p8 constant text:='pool-dc4100cc5313f762ab3ee4708570200c298ef99416b5d69779b91714edc39e91';
 pp_flash1214_parasail_p10_off constant text:='pool-abb9e95389a9204baad5a89ca83e3a220c3518a898d6ae15430ad7f842eee09a';
 pp_flash1214_parasail_p9_off constant text:='pool-daa04adcad98bc83ab79ede57b71fa77fe01db22fbbbac152f44bd26584487aa';
 pp_flash1214_parasail_p8_off constant text:='pool-f7cf3a33eb2951ce3c1cc7ff5997d9b88d34eb51595153d4c20007223740d6f5';
 pp_flash1214_parasail_p10 constant text:='pool-660559d719d7f6ab73e337dc951ab01f315d96cfbf84b37bfdc4cdbbd661df94';
 pp_flash1214_parasail_p9 constant text:='pool-3bb0450c9b895b7c2d8e14f073c82a5c67314417e5926d336d3a9d47ea53435e';
 pp_flash1214_parasail_p8 constant text:='pool-b4e992855f85d56d6c56cdcb5ef9375e59049c92e3b7da08e533cfded3eb136e';
 pp_kimi_p10_off constant text:='pool-4548bf4218c8d487074e2be487fa80da749d34debcd00bb78328312f5f7304d2';
 pp_kimi_p9_off constant text:='pool-a92d79d6db9b285aead2f4e5ef362deefd756df0b1277f7939d30ee3b35536e8';
 pp_flash1214_crusoe_p10_off constant text:='pool-a3ab46b71c4500fe7b60e3340340151b77c8a14421a242973f8760c07a92a2ba';
 pp_flash1214_crusoe_p9_off constant text:='pool-2ebcf9f4ee31b7326a5d38f181db49fd8e91effdf0bda0ed083f53de5ae7cbdd';
 pp_flash1214_crusoe_p8_off constant text:='pool-bd586382e54a677d39ec2d186b097b67ac5d00f7d44e96e9251d2876f42ea404';
 pp_flash1214_crusoe_p10 constant text:='pool-e78384c98b4dbd75eeee8fe50811aff22308b0669c83ed3033e62eb179eec605';
 pp_flash1214_crusoe_p9 constant text:='pool-038100f43542b526af4290e97f3c97d9b7dc1f8119602a2be2c11b1fbaa1a3d0';
 pp_flash1214_crusoe_p8 constant text:='pool-70f11540f14c6015ee0d416ff59f10f977d0e3080f2df94dedc41c6a0fa491ca';
 pp_flash1214_pick_parasail_p10_off constant text:='pool-45b08186dffdbee72b43fc0c5aa381518a126b0d208022710530a4bfaa8bcdc0';
 pp_flash1214_pick_cohere_p10_off constant text:='pool-297b02b7939606d239da4dedb0f4b4aad5e1b1ca654c8fbf27f5f95a354cb4af';
 pp_flash1214_pick_makora_p10_off constant text:='pool-e9dc55a841d60de6005736f329b2db9f3bfd4aaeb6c6782c6af8a82be9990cd8';
 pp_flash1214_pick_inferencenetus_p10_off constant text:='pool-3d52493c68e4a38524492bc9629fa102c520982d4d49724376d7f344406388d8';
 pp_flash1214_pick_featherless_p10_off constant text:='pool-6c8efc4cf2fb196f2bb5d70edc8920b05759791255788231583d26dfbb3a137d';
 pp_flash1214_pick_inferencenet_p10_off constant text:='pool-6821231bfe1cdc4d319b944fd883f1bc7d647adf60b902658915fd13da95ec05';
 pp_flash1214_pick_pareto_p10_off constant text:='pool-428b31d379359e3037454da03e244b85bbdd9ef2df3e0b07da679ee42241214b';
 pp_flash1214_pick_relaceprime_p10_off constant text:='pool-1a27a4eca2455db24187de3743eaa561153197518ed6b11637e3ab11c86a7dd4';
 pp_flash1214_pick_relacefp4_p10_off constant text:='pool-c3f6baf87cedc2ae991fb4659208982734e2e1c1614a4a00314c0a28e34865e4';
 pp_sol_openai_p10 constant text:='pool-34ade4f73a68da883146e45f12344aec339d06d005f079a79e8d5cc739cca1a4';
 pp_sol_openai_p9 constant text:='pool-fab0aa601bdcb816cec47606ce53d7f3b20507a83dfb2b8be589d93449fa560b';
 pp_sol_openai_p8 constant text:='pool-b3462b9490daa24c71cd8eb979fd6e7a0d3ab9253a4b6bbd10cac5d8714ce62e';
 pp_flash1214_pick_parasail_p9_off constant text:='pool-78179a7c7f608d6631e1bab22092ea4b4b81c262e090b6954c99a1ba7d5c0e39';
 pp_flash1214_pick_parasail_p8_off constant text:='pool-8deb6b2e5a641b01f2fa7b5c6f34a8916ee3cb3312797fa4e8adfddd42b770c6';
 pp_flash1214_pick_parasail_p10 constant text:='pool-dcb64b6c0543a2ffba3b7cdcdf52d5b2dbf972027aa390c805563719ef4e18bb';
 pp_flash1214_pick_parasail_p9 constant text:='pool-534d3744da40f4f98b290e359ee96aadcd931773c4f6124558148b8176d12c0a';
 pp_flash1214_pick_parasail_p8 constant text:='pool-fd7c1714db0a7f2fdc81ecbbaa4e0a78320b35205ad58234395d5fcd5543bceb';
 poet_commit constant text:='72ed44fa16d32900b12ee345972a1f7391830255';
 terms constant text:='sha256:1655fcba4ba721aa1559c073e1430853450b1771ebf2dea7c74c5a74c4768df1';
 flash_1214 constant text:='deepseek/deepseek-v4.1-flash-1214';
 -- One scenario per unit, in slot order: collection_p_panel_spec.plan("flash1214_pick_parasail_p9_off").
 u_flash1214_pick_parasail_p9_off constant jsonb:='["PC9-s40000000","PC9-s40000001","PC9-s40000002","PC9-s40000003","PC9-s40000004","PC9-s40000005","PC9-s40000006","PC9-s40000007",
  "PC9-s40000008","PC9-s40000009","PC9-s40000010","PC9-s40000011","PC9-s40000012","PC9-s40000013","PC9-s40000014","PC9-s40000015",
  "PC9-s40000016","PC9-s40000017","PC9-s40000018","PC9-s40000019","PC9-s40000020","PC9-s40000021","PC9-s40000022","PC9-s40000023",
  "PC9-s40000024","PC9-s40000025","PC9-s40000026","PC9-s40000027","PC9-s40000028","PC9-s40000029","PC9-s40000030","PC9-s40000031",
  "PC9-s40000032","PC9-s40000033","PC9-s40000034","PC9-s40000035","PC9-s40000036","PC9-s40000037","PC9-s40000038","PC9-s40000039",
  "PC9-s40000040","PC9-s40000041","PC9-s40000042","PC9-s40000043","PC9-s40000044","PC9-s40000045","PC9-s40000046","PC9-s40000047",
  "PC9-s40000048","PC9-s40000049","PC9-s40000050","PC9-s40000051","PC9-s40000052","PC9-s40000053","PC9-s40000054","PC9-s40000055",
  "PC9-s40000056","PC9-s40000057","PC9-s40000058","PC9-s40000059","PC9-s40000060","PC9-s40000061","PC9-s40000062","PC9-s40000063",
  "PC9-s40000064","PC9-s40000065","PC9-s40000066","PC9-s40000067","PC9-s40000068","PC9-s40000069","PC9-s40000070","PC9-s40000071",
  "PC9-s40000072","PC9-s40000073","PC9-s40000074","PC9-s40000075","PC9-s40000076","PC9-s40000077","PC9-s40000078","PC9-s40000079",
  "PC9-s40000080","PC9-s40000081","PC9-s40000082","PC9-s40000083","PC9-s40000084","PC9-s40000085","PC9-s40000086","PC9-s40000087",
  "PC9-s40000088","PC9-s40000089","PC9-s40000090","PC9-s40000091","PC9-s40000092","PC9-s40000093","PC9-s40000094","PC9-s40000095",
  "PC9-s40000096","PC9-s40000097","PC9-s40000098","PC9-s40000099","PC9-s40000100","PC9-s40000101","PC9-s40000102","PC9-s40000103",
  "PC9-s40000104","PC9-s40000105","PC9-s40000106","PC9-s40000107","PC9-s40000108","PC9-s40000109","PC9-s40000110","PC9-s40000111",
  "PC9-s40000112","PC9-s40000113","PC9-s40000114","PC9-s40000115","PC9-s40000116","PC9-s40000117","PC9-s40000118","PC9-s40000119",
  "PC9-s40000120","PC9-s40000121","PC9-s40000122","PC9-s40000123","PC9-s40000124","PC9-s40000125","PC9-s40000126","PC9-s40000127",
  "PC9-s40000128","PC9-s40000129","PC9-s40000130","PC9-s40000131","PC9-s40000132","PC9-s40000133","PC9-s40000134","PC9-s40000135",
  "PC9-s40000136","PC9-s40000137","PC9-s40000138","PC9-s40000139","PC9-s40000140","PC9-s40000141","PC9-s40000142","PC9-s40000143",
  "PC9-s40000144","PC9-s40000145","PC9-s40000146","PC9-s40000147","PC9-s40000148","PC9-s40000149","PC9-s40000150","PC9-s40000151",
  "PC9-s40000152","PC9-s40000153","PC9-s40000154","PC9-s40000155","PC9-s40000156","PC9-s40000157","PC9-s40000158","PC9-s40000159",
  "PC9-s40000160","PC9-s40000161","PC9-s40000162","PC9-s40000163","PC9-s40000164","PC9-s40000165","PC9-s40000166","PC9-s40000167",
  "PC9-s40000168","PC9-s40000169","PC9-s40000170","PC9-s40000171","PC9-s40000172","PC9-s40000173","PC9-s40000174","PC9-s40000175",
  "PC9-s40000176","PC9-s40000177","PC9-s40000178","PC9-s40000179","PC9-s40000180","PC9-s40000181","PC9-s40000182","PC9-s40000183",
  "PC9-s40000184","PC9-s40000185","PC9-s40000186","PC9-s40000187","PC9-s40000188","PC9-s40000189","PC9-s40000190","PC9-s40000191",
  "PC9-s40000192","PC9-s40000193","PC9-s40000194","PC9-s40000195","PC9-s40000196","PC9-s40000197","PC9-s40000198","PC9-s40000199"]'::jsonb;
 -- One scenario per unit, in slot order: collection_p_panel_spec.plan("flash1214_pick_parasail_p8_off").
 u_flash1214_pick_parasail_p8_off constant jsonb:='["PH8-s40000000","PH8-s40000001","PH8-s40000002","PH8-s40000003","PH8-s40000004","PH8-s40000005","PH8-s40000006","PH8-s40000007",
  "PH8-s40000008","PH8-s40000009","PH8-s40000010","PH8-s40000011","PH8-s40000012","PH8-s40000013","PH8-s40000014","PH8-s40000015",
  "PH8-s40000016","PH8-s40000017","PH8-s40000018","PH8-s40000019","PH8-s40000020","PH8-s40000021","PH8-s40000022","PH8-s40000023",
  "PH8-s40000024","PH8-s40000025","PH8-s40000026","PH8-s40000027","PH8-s40000028","PH8-s40000029","PH8-s40000030","PH8-s40000031",
  "PH8-s40000032","PH8-s40000033","PH8-s40000034","PH8-s40000035","PH8-s40000036","PH8-s40000037","PH8-s40000038","PH8-s40000039",
  "PH8-s40000040","PH8-s40000041","PH8-s40000042","PH8-s40000043","PH8-s40000044","PH8-s40000045","PH8-s40000046","PH8-s40000047",
  "PH8-s40000048","PH8-s40000049","PH8-s40000050","PH8-s40000051","PH8-s40000052","PH8-s40000053","PH8-s40000054","PH8-s40000055",
  "PH8-s40000056","PH8-s40000057","PH8-s40000058","PH8-s40000059","PH8-s40000060","PH8-s40000061","PH8-s40000062","PH8-s40000063",
  "PH8-s40000064","PH8-s40000065","PH8-s40000066","PH8-s40000067","PH8-s40000068","PH8-s40000069","PH8-s40000070","PH8-s40000071",
  "PH8-s40000072","PH8-s40000073","PH8-s40000074","PH8-s40000075","PH8-s40000076","PH8-s40000077","PH8-s40000078","PH8-s40000079",
  "PH8-s40000080","PH8-s40000081","PH8-s40000082","PH8-s40000083","PH8-s40000084","PH8-s40000085","PH8-s40000086","PH8-s40000087",
  "PH8-s40000088","PH8-s40000089","PH8-s40000090","PH8-s40000091","PH8-s40000092","PH8-s40000093","PH8-s40000094","PH8-s40000095",
  "PH8-s40000096","PH8-s40000097","PH8-s40000098","PH8-s40000099","PH8-s40000100","PH8-s40000101","PH8-s40000102","PH8-s40000103",
  "PH8-s40000104","PH8-s40000105","PH8-s40000106","PH8-s40000107","PH8-s40000108","PH8-s40000109","PH8-s40000110","PH8-s40000111",
  "PH8-s40000112","PH8-s40000113","PH8-s40000114","PH8-s40000115","PH8-s40000116","PH8-s40000117","PH8-s40000118","PH8-s40000119",
  "PH8-s40000120","PH8-s40000121","PH8-s40000122","PH8-s40000123","PH8-s40000124","PH8-s40000125","PH8-s40000126","PH8-s40000127",
  "PH8-s40000128","PH8-s40000129","PH8-s40000130","PH8-s40000131","PH8-s40000132","PH8-s40000133","PH8-s40000134","PH8-s40000135",
  "PH8-s40000136","PH8-s40000137","PH8-s40000138","PH8-s40000139","PH8-s40000140","PH8-s40000141","PH8-s40000142","PH8-s40000143",
  "PH8-s40000144","PH8-s40000145","PH8-s40000146","PH8-s40000147","PH8-s40000148","PH8-s40000149","PH8-s40000150","PH8-s40000151",
  "PH8-s40000152","PH8-s40000153","PH8-s40000154","PH8-s40000155","PH8-s40000156","PH8-s40000157","PH8-s40000158","PH8-s40000159",
  "PH8-s40000160","PH8-s40000161","PH8-s40000162","PH8-s40000163","PH8-s40000164","PH8-s40000165","PH8-s40000166","PH8-s40000167",
  "PH8-s40000168","PH8-s40000169","PH8-s40000170","PH8-s40000171","PH8-s40000172","PH8-s40000173","PH8-s40000174","PH8-s40000175",
  "PH8-s40000176","PH8-s40000177","PH8-s40000178","PH8-s40000179","PH8-s40000180","PH8-s40000181","PH8-s40000182","PH8-s40000183",
  "PH8-s40000184","PH8-s40000185","PH8-s40000186","PH8-s40000187","PH8-s40000188","PH8-s40000189","PH8-s40000190","PH8-s40000191",
  "PH8-s40000192","PH8-s40000193","PH8-s40000194","PH8-s40000195","PH8-s40000196","PH8-s40000197","PH8-s40000198","PH8-s40000199"]'::jsonb;
 -- One scenario per unit, in slot order: collection_p_panel_spec.plan("flash1214_pick_parasail_p10").
 u_flash1214_pick_parasail_p10 constant jsonb:='["PC10-s40000000","PC10-s40000001","PC10-s40000002","PC10-s40000003","PC10-s40000004","PC10-s40000005","PC10-s40000006","PC10-s40000007",
  "PC10-s40000008","PC10-s40000009","PC10-s40000010","PC10-s40000011","PC10-s40000012","PC10-s40000013","PC10-s40000014","PC10-s40000015",
  "PC10-s40000016","PC10-s40000017","PC10-s40000018","PC10-s40000019","PC10-s40000020","PC10-s40000021","PC10-s40000022","PC10-s40000023",
  "PC10-s40000024","PC10-s40000025","PC10-s40000026","PC10-s40000027","PC10-s40000028","PC10-s40000029","PC10-s40000030","PC10-s40000031",
  "PC10-s40000032","PC10-s40000033","PC10-s40000034","PC10-s40000035","PC10-s40000036","PC10-s40000037","PC10-s40000038","PC10-s40000039",
  "PC10-s40000040","PC10-s40000041","PC10-s40000042","PC10-s40000043","PC10-s40000044","PC10-s40000045","PC10-s40000046","PC10-s40000047",
  "PC10-s40000048","PC10-s40000049","PC10-s40000050","PC10-s40000051","PC10-s40000052","PC10-s40000053","PC10-s40000054","PC10-s40000055",
  "PC10-s40000056","PC10-s40000057","PC10-s40000058","PC10-s40000059","PC10-s40000060","PC10-s40000061","PC10-s40000062","PC10-s40000063",
  "PC10-s40000064","PC10-s40000065","PC10-s40000066","PC10-s40000067","PC10-s40000068","PC10-s40000069","PC10-s40000070","PC10-s40000071",
  "PC10-s40000072","PC10-s40000073","PC10-s40000074","PC10-s40000075","PC10-s40000076","PC10-s40000077","PC10-s40000078","PC10-s40000079",
  "PC10-s40000080","PC10-s40000081","PC10-s40000082","PC10-s40000083","PC10-s40000084","PC10-s40000085","PC10-s40000086","PC10-s40000087",
  "PC10-s40000088","PC10-s40000089","PC10-s40000090","PC10-s40000091","PC10-s40000092","PC10-s40000093","PC10-s40000094","PC10-s40000095",
  "PC10-s40000096","PC10-s40000097","PC10-s40000098","PC10-s40000099","PC10-s40000100","PC10-s40000101","PC10-s40000102","PC10-s40000103",
  "PC10-s40000104","PC10-s40000105","PC10-s40000106","PC10-s40000107","PC10-s40000108","PC10-s40000109","PC10-s40000110","PC10-s40000111",
  "PC10-s40000112","PC10-s40000113","PC10-s40000114","PC10-s40000115","PC10-s40000116","PC10-s40000117","PC10-s40000118","PC10-s40000119",
  "PC10-s40000120","PC10-s40000121","PC10-s40000122","PC10-s40000123","PC10-s40000124","PC10-s40000125","PC10-s40000126","PC10-s40000127",
  "PC10-s40000128","PC10-s40000129","PC10-s40000130","PC10-s40000131","PC10-s40000132","PC10-s40000133","PC10-s40000134","PC10-s40000135",
  "PC10-s40000136","PC10-s40000137","PC10-s40000138","PC10-s40000139","PC10-s40000140","PC10-s40000141","PC10-s40000142","PC10-s40000143",
  "PC10-s40000144","PC10-s40000145","PC10-s40000146","PC10-s40000147","PC10-s40000148","PC10-s40000149","PC10-s40000150","PC10-s40000151",
  "PC10-s40000152","PC10-s40000153","PC10-s40000154","PC10-s40000155","PC10-s40000156","PC10-s40000157","PC10-s40000158","PC10-s40000159",
  "PC10-s40000160","PC10-s40000161","PC10-s40000162","PC10-s40000163","PC10-s40000164","PC10-s40000165","PC10-s40000166","PC10-s40000167",
  "PC10-s40000168","PC10-s40000169","PC10-s40000170","PC10-s40000171","PC10-s40000172","PC10-s40000173","PC10-s40000174","PC10-s40000175",
  "PC10-s40000176","PC10-s40000177","PC10-s40000178","PC10-s40000179","PC10-s40000180","PC10-s40000181","PC10-s40000182","PC10-s40000183",
  "PC10-s40000184","PC10-s40000185","PC10-s40000186","PC10-s40000187","PC10-s40000188","PC10-s40000189","PC10-s40000190","PC10-s40000191",
  "PC10-s40000192","PC10-s40000193","PC10-s40000194","PC10-s40000195","PC10-s40000196","PC10-s40000197","PC10-s40000198","PC10-s40000199"]'::jsonb;
 -- One scenario per unit, in slot order: collection_p_panel_spec.plan("flash1214_pick_parasail_p9").
 u_flash1214_pick_parasail_p9 constant jsonb:='["PC9-s40000000","PC9-s40000001","PC9-s40000002","PC9-s40000003","PC9-s40000004","PC9-s40000005","PC9-s40000006","PC9-s40000007",
  "PC9-s40000008","PC9-s40000009","PC9-s40000010","PC9-s40000011","PC9-s40000012","PC9-s40000013","PC9-s40000014","PC9-s40000015",
  "PC9-s40000016","PC9-s40000017","PC9-s40000018","PC9-s40000019","PC9-s40000020","PC9-s40000021","PC9-s40000022","PC9-s40000023",
  "PC9-s40000024","PC9-s40000025","PC9-s40000026","PC9-s40000027","PC9-s40000028","PC9-s40000029","PC9-s40000030","PC9-s40000031",
  "PC9-s40000032","PC9-s40000033","PC9-s40000034","PC9-s40000035","PC9-s40000036","PC9-s40000037","PC9-s40000038","PC9-s40000039",
  "PC9-s40000040","PC9-s40000041","PC9-s40000042","PC9-s40000043","PC9-s40000044","PC9-s40000045","PC9-s40000046","PC9-s40000047",
  "PC9-s40000048","PC9-s40000049","PC9-s40000050","PC9-s40000051","PC9-s40000052","PC9-s40000053","PC9-s40000054","PC9-s40000055",
  "PC9-s40000056","PC9-s40000057","PC9-s40000058","PC9-s40000059","PC9-s40000060","PC9-s40000061","PC9-s40000062","PC9-s40000063",
  "PC9-s40000064","PC9-s40000065","PC9-s40000066","PC9-s40000067","PC9-s40000068","PC9-s40000069","PC9-s40000070","PC9-s40000071",
  "PC9-s40000072","PC9-s40000073","PC9-s40000074","PC9-s40000075","PC9-s40000076","PC9-s40000077","PC9-s40000078","PC9-s40000079",
  "PC9-s40000080","PC9-s40000081","PC9-s40000082","PC9-s40000083","PC9-s40000084","PC9-s40000085","PC9-s40000086","PC9-s40000087",
  "PC9-s40000088","PC9-s40000089","PC9-s40000090","PC9-s40000091","PC9-s40000092","PC9-s40000093","PC9-s40000094","PC9-s40000095",
  "PC9-s40000096","PC9-s40000097","PC9-s40000098","PC9-s40000099","PC9-s40000100","PC9-s40000101","PC9-s40000102","PC9-s40000103",
  "PC9-s40000104","PC9-s40000105","PC9-s40000106","PC9-s40000107","PC9-s40000108","PC9-s40000109","PC9-s40000110","PC9-s40000111",
  "PC9-s40000112","PC9-s40000113","PC9-s40000114","PC9-s40000115","PC9-s40000116","PC9-s40000117","PC9-s40000118","PC9-s40000119",
  "PC9-s40000120","PC9-s40000121","PC9-s40000122","PC9-s40000123","PC9-s40000124","PC9-s40000125","PC9-s40000126","PC9-s40000127",
  "PC9-s40000128","PC9-s40000129","PC9-s40000130","PC9-s40000131","PC9-s40000132","PC9-s40000133","PC9-s40000134","PC9-s40000135",
  "PC9-s40000136","PC9-s40000137","PC9-s40000138","PC9-s40000139","PC9-s40000140","PC9-s40000141","PC9-s40000142","PC9-s40000143",
  "PC9-s40000144","PC9-s40000145","PC9-s40000146","PC9-s40000147","PC9-s40000148","PC9-s40000149","PC9-s40000150","PC9-s40000151",
  "PC9-s40000152","PC9-s40000153","PC9-s40000154","PC9-s40000155","PC9-s40000156","PC9-s40000157","PC9-s40000158","PC9-s40000159",
  "PC9-s40000160","PC9-s40000161","PC9-s40000162","PC9-s40000163","PC9-s40000164","PC9-s40000165","PC9-s40000166","PC9-s40000167",
  "PC9-s40000168","PC9-s40000169","PC9-s40000170","PC9-s40000171","PC9-s40000172","PC9-s40000173","PC9-s40000174","PC9-s40000175",
  "PC9-s40000176","PC9-s40000177","PC9-s40000178","PC9-s40000179","PC9-s40000180","PC9-s40000181","PC9-s40000182","PC9-s40000183",
  "PC9-s40000184","PC9-s40000185","PC9-s40000186","PC9-s40000187","PC9-s40000188","PC9-s40000189","PC9-s40000190","PC9-s40000191",
  "PC9-s40000192","PC9-s40000193","PC9-s40000194","PC9-s40000195","PC9-s40000196","PC9-s40000197","PC9-s40000198","PC9-s40000199"]'::jsonb;
 -- One scenario per unit, in slot order: collection_p_panel_spec.plan("flash1214_pick_parasail_p8").
 u_flash1214_pick_parasail_p8 constant jsonb:='["PH8-s40000000","PH8-s40000001","PH8-s40000002","PH8-s40000003","PH8-s40000004","PH8-s40000005","PH8-s40000006","PH8-s40000007",
  "PH8-s40000008","PH8-s40000009","PH8-s40000010","PH8-s40000011","PH8-s40000012","PH8-s40000013","PH8-s40000014","PH8-s40000015",
  "PH8-s40000016","PH8-s40000017","PH8-s40000018","PH8-s40000019","PH8-s40000020","PH8-s40000021","PH8-s40000022","PH8-s40000023",
  "PH8-s40000024","PH8-s40000025","PH8-s40000026","PH8-s40000027","PH8-s40000028","PH8-s40000029","PH8-s40000030","PH8-s40000031",
  "PH8-s40000032","PH8-s40000033","PH8-s40000034","PH8-s40000035","PH8-s40000036","PH8-s40000037","PH8-s40000038","PH8-s40000039",
  "PH8-s40000040","PH8-s40000041","PH8-s40000042","PH8-s40000043","PH8-s40000044","PH8-s40000045","PH8-s40000046","PH8-s40000047",
  "PH8-s40000048","PH8-s40000049","PH8-s40000050","PH8-s40000051","PH8-s40000052","PH8-s40000053","PH8-s40000054","PH8-s40000055",
  "PH8-s40000056","PH8-s40000057","PH8-s40000058","PH8-s40000059","PH8-s40000060","PH8-s40000061","PH8-s40000062","PH8-s40000063",
  "PH8-s40000064","PH8-s40000065","PH8-s40000066","PH8-s40000067","PH8-s40000068","PH8-s40000069","PH8-s40000070","PH8-s40000071",
  "PH8-s40000072","PH8-s40000073","PH8-s40000074","PH8-s40000075","PH8-s40000076","PH8-s40000077","PH8-s40000078","PH8-s40000079",
  "PH8-s40000080","PH8-s40000081","PH8-s40000082","PH8-s40000083","PH8-s40000084","PH8-s40000085","PH8-s40000086","PH8-s40000087",
  "PH8-s40000088","PH8-s40000089","PH8-s40000090","PH8-s40000091","PH8-s40000092","PH8-s40000093","PH8-s40000094","PH8-s40000095",
  "PH8-s40000096","PH8-s40000097","PH8-s40000098","PH8-s40000099","PH8-s40000100","PH8-s40000101","PH8-s40000102","PH8-s40000103",
  "PH8-s40000104","PH8-s40000105","PH8-s40000106","PH8-s40000107","PH8-s40000108","PH8-s40000109","PH8-s40000110","PH8-s40000111",
  "PH8-s40000112","PH8-s40000113","PH8-s40000114","PH8-s40000115","PH8-s40000116","PH8-s40000117","PH8-s40000118","PH8-s40000119",
  "PH8-s40000120","PH8-s40000121","PH8-s40000122","PH8-s40000123","PH8-s40000124","PH8-s40000125","PH8-s40000126","PH8-s40000127",
  "PH8-s40000128","PH8-s40000129","PH8-s40000130","PH8-s40000131","PH8-s40000132","PH8-s40000133","PH8-s40000134","PH8-s40000135",
  "PH8-s40000136","PH8-s40000137","PH8-s40000138","PH8-s40000139","PH8-s40000140","PH8-s40000141","PH8-s40000142","PH8-s40000143",
  "PH8-s40000144","PH8-s40000145","PH8-s40000146","PH8-s40000147","PH8-s40000148","PH8-s40000149","PH8-s40000150","PH8-s40000151",
  "PH8-s40000152","PH8-s40000153","PH8-s40000154","PH8-s40000155","PH8-s40000156","PH8-s40000157","PH8-s40000158","PH8-s40000159",
  "PH8-s40000160","PH8-s40000161","PH8-s40000162","PH8-s40000163","PH8-s40000164","PH8-s40000165","PH8-s40000166","PH8-s40000167",
  "PH8-s40000168","PH8-s40000169","PH8-s40000170","PH8-s40000171","PH8-s40000172","PH8-s40000173","PH8-s40000174","PH8-s40000175",
  "PH8-s40000176","PH8-s40000177","PH8-s40000178","PH8-s40000179","PH8-s40000180","PH8-s40000181","PH8-s40000182","PH8-s40000183",
  "PH8-s40000184","PH8-s40000185","PH8-s40000186","PH8-s40000187","PH8-s40000188","PH8-s40000189","PH8-s40000190","PH8-s40000191",
  "PH8-s40000192","PH8-s40000193","PH8-s40000194","PH8-s40000195","PH8-s40000196","PH8-s40000197","PH8-s40000198","PH8-s40000199"]'::jsonb;
 r record; pp_scenarios jsonb; pp_models jsonb; pp_routes jsonb; pp_caps jsonb; pp_prices jsonb;
 -- 972 left this list closing each evaluation function's named-batch predicate; 973 appends its rosters.
 marker text:=quote_literal(pp_opus_p10)||','||quote_literal(pp_opus_p9)||','||quote_literal(pp_opus_p8)||','||quote_literal(pp_pro_kimi_p9p10_off)||','||quote_literal(pp_qwen_flash_p9p10_off)||','||quote_literal(pp_mistral_nemotron_p9p10_off)||','||quote_literal(pp_sol_p10)||','||quote_literal(pp_sol_p9)||','||quote_literal(pp_sol_p8)||','||quote_literal(pp_pro_p10_off)||','||quote_literal(pp_pro_p9_off)||','||quote_literal(pp_flash1214_p10_off)||','||quote_literal(pp_flash1214_p9_off)||','||quote_literal(pp_flash1214_p8_off)||','||quote_literal(pp_flash1214_p10)||','||quote_literal(pp_flash1214_p9)||','||quote_literal(pp_flash1214_p8)||','||quote_literal(pp_flash1214_parasail_p10_off)||','||quote_literal(pp_flash1214_parasail_p9_off)||','||quote_literal(pp_flash1214_parasail_p8_off)||','||quote_literal(pp_flash1214_parasail_p10)||','||quote_literal(pp_flash1214_parasail_p9)||','||quote_literal(pp_flash1214_parasail_p8)||','||quote_literal(pp_kimi_p10_off)||','||quote_literal(pp_kimi_p9_off)||','||quote_literal(pp_flash1214_crusoe_p10_off)||','||quote_literal(pp_flash1214_crusoe_p9_off)||','||quote_literal(pp_flash1214_crusoe_p8_off)||','||quote_literal(pp_flash1214_crusoe_p10)||','||quote_literal(pp_flash1214_crusoe_p9)||','||quote_literal(pp_flash1214_crusoe_p8)||','||quote_literal(pp_flash1214_pick_parasail_p10_off)||','||quote_literal(pp_flash1214_pick_cohere_p10_off)||','||quote_literal(pp_flash1214_pick_makora_p10_off)||','||quote_literal(pp_flash1214_pick_inferencenetus_p10_off)||','||quote_literal(pp_flash1214_pick_featherless_p10_off)||','||quote_literal(pp_flash1214_pick_inferencenet_p10_off)||','||quote_literal(pp_flash1214_pick_pareto_p10_off)||','||quote_literal(pp_flash1214_pick_relaceprime_p10_off)||','||quote_literal(pp_flash1214_pick_relacefp4_p10_off)||','||quote_literal(pp_sol_openai_p10)||','||quote_literal(pp_sol_openai_p9)||','||quote_literal(pp_sol_openai_p8)||')';
 extended text:=quote_literal(pp_opus_p10)||','||quote_literal(pp_opus_p9)||','||quote_literal(pp_opus_p8)||','||quote_literal(pp_pro_kimi_p9p10_off)||','||quote_literal(pp_qwen_flash_p9p10_off)||','||quote_literal(pp_mistral_nemotron_p9p10_off)||','||quote_literal(pp_sol_p10)||','||quote_literal(pp_sol_p9)||','||quote_literal(pp_sol_p8)||','||quote_literal(pp_pro_p10_off)||','||quote_literal(pp_pro_p9_off)||','||quote_literal(pp_flash1214_p10_off)||','||quote_literal(pp_flash1214_p9_off)||','||quote_literal(pp_flash1214_p8_off)||','||quote_literal(pp_flash1214_p10)||','||quote_literal(pp_flash1214_p9)||','||quote_literal(pp_flash1214_p8)||','||quote_literal(pp_flash1214_parasail_p10_off)||','||quote_literal(pp_flash1214_parasail_p9_off)||','||quote_literal(pp_flash1214_parasail_p8_off)||','||quote_literal(pp_flash1214_parasail_p10)||','||quote_literal(pp_flash1214_parasail_p9)||','||quote_literal(pp_flash1214_parasail_p8)||','||quote_literal(pp_kimi_p10_off)||','||quote_literal(pp_kimi_p9_off)||','||quote_literal(pp_flash1214_crusoe_p10_off)||','||quote_literal(pp_flash1214_crusoe_p9_off)||','||quote_literal(pp_flash1214_crusoe_p8_off)||','||quote_literal(pp_flash1214_crusoe_p10)||','||quote_literal(pp_flash1214_crusoe_p9)||','||quote_literal(pp_flash1214_crusoe_p8)||','||quote_literal(pp_flash1214_pick_parasail_p10_off)||','||quote_literal(pp_flash1214_pick_cohere_p10_off)||','||quote_literal(pp_flash1214_pick_makora_p10_off)||','||quote_literal(pp_flash1214_pick_inferencenetus_p10_off)||','||quote_literal(pp_flash1214_pick_featherless_p10_off)||','||quote_literal(pp_flash1214_pick_inferencenet_p10_off)||','||quote_literal(pp_flash1214_pick_pareto_p10_off)||','||quote_literal(pp_flash1214_pick_relaceprime_p10_off)||','||quote_literal(pp_flash1214_pick_relacefp4_p10_off)||','||quote_literal(pp_sol_openai_p10)||','||quote_literal(pp_sol_openai_p9)||','||quote_literal(pp_sol_openai_p8)||','||quote_literal(pp_flash1214_pick_parasail_p9_off)||','||quote_literal(pp_flash1214_pick_parasail_p8_off)||','||quote_literal(pp_flash1214_pick_parasail_p10)||','||quote_literal(pp_flash1214_pick_parasail_p9)||','||quote_literal(pp_flash1214_pick_parasail_p8)||')';
 consume_fn regprocedure:='public.collection_consume_evaluation_request_v1(uuid,text,text,text,text,text,text,text,bigint,uuid,text,text,text,text)'::regprocedure;
 v2_fn regprocedure:='public.collection_consume_evaluation_request_v2(uuid,text,text,text,text,text,text,text,bigint,uuid,text,text,text)'::regprocedure;
 multi_turn_972 text;
 multi_turn text;
 f regprocedure; body text; attrs jsonb; expected integer; scope text;
BEGIN
 IF NOT EXISTS (SELECT FROM public.collection_evaluation_rosters WHERE batch_id=pp_sol_openai_p8)
 THEN RAISE EXCEPTION 'migration 973 requires migration 972'; END IF;
 multi_turn_972:=format('CASE WHEN total IN (96,160,200,600) AND b.batch_id NOT IN (%L,%L,%L,%L,%L,%L,%L,%L,%L,%L,%L,%L,%L,%L,%L,%L,%L,%L,%L,%L,%L,%L,%L,%L,%L,%L,%L,%L,%L,%L,%L,%L,%L,%L,%L,%L,%L,%L,%L,%L) THEN 1',
                        pp_opus_p10,pp_opus_p9,pp_opus_p8,pp_sol_p10,pp_sol_p9,pp_sol_p8,pp_pro_p10_off,pp_pro_p9_off,pp_flash1214_p10_off,pp_flash1214_p9_off,pp_flash1214_p8_off,pp_flash1214_p10,pp_flash1214_p9,pp_flash1214_p8,pp_flash1214_parasail_p10_off,pp_flash1214_parasail_p9_off,pp_flash1214_parasail_p8_off,pp_flash1214_parasail_p10,pp_flash1214_parasail_p9,pp_flash1214_parasail_p8,pp_kimi_p10_off,pp_kimi_p9_off,pp_flash1214_crusoe_p10_off,pp_flash1214_crusoe_p9_off,pp_flash1214_crusoe_p8_off,pp_flash1214_crusoe_p10,pp_flash1214_crusoe_p9,pp_flash1214_crusoe_p8,pp_flash1214_pick_parasail_p10_off,pp_flash1214_pick_cohere_p10_off,pp_flash1214_pick_makora_p10_off,pp_flash1214_pick_inferencenetus_p10_off,pp_flash1214_pick_featherless_p10_off,pp_flash1214_pick_inferencenet_p10_off,pp_flash1214_pick_pareto_p10_off,pp_flash1214_pick_relaceprime_p10_off,pp_flash1214_pick_relacefp4_p10_off,pp_sol_openai_p10,pp_sol_openai_p9,pp_sol_openai_p8);
 multi_turn:=format('CASE WHEN total IN (96,160,200,600) AND b.batch_id NOT IN (%L,%L,%L,%L,%L,%L,%L,%L,%L,%L,%L,%L,%L,%L,%L,%L,%L,%L,%L,%L,%L,%L,%L,%L,%L,%L,%L,%L,%L,%L,%L,%L,%L,%L,%L,%L,%L,%L,%L,%L,%L,%L,%L,%L,%L) THEN 1',
                    pp_opus_p10,pp_opus_p9,pp_opus_p8,pp_sol_p10,pp_sol_p9,pp_sol_p8,pp_pro_p10_off,pp_pro_p9_off,pp_flash1214_p10_off,pp_flash1214_p9_off,pp_flash1214_p8_off,pp_flash1214_p10,pp_flash1214_p9,pp_flash1214_p8,pp_flash1214_parasail_p10_off,pp_flash1214_parasail_p9_off,pp_flash1214_parasail_p8_off,pp_flash1214_parasail_p10,pp_flash1214_parasail_p9,pp_flash1214_parasail_p8,pp_kimi_p10_off,pp_kimi_p9_off,pp_flash1214_crusoe_p10_off,pp_flash1214_crusoe_p9_off,pp_flash1214_crusoe_p8_off,pp_flash1214_crusoe_p10,pp_flash1214_crusoe_p9,pp_flash1214_crusoe_p8,pp_flash1214_pick_parasail_p10_off,pp_flash1214_pick_cohere_p10_off,pp_flash1214_pick_makora_p10_off,pp_flash1214_pick_inferencenetus_p10_off,pp_flash1214_pick_featherless_p10_off,pp_flash1214_pick_inferencenet_p10_off,pp_flash1214_pick_pareto_p10_off,pp_flash1214_pick_relaceprime_p10_off,pp_flash1214_pick_relacefp4_p10_off,pp_sol_openai_p10,pp_sol_openai_p9,pp_sol_openai_p8,pp_flash1214_pick_parasail_p9_off,pp_flash1214_pick_parasail_p8_off,pp_flash1214_pick_parasail_p10,pp_flash1214_pick_parasail_p9,pp_flash1214_pick_parasail_p8);

 -- One model per roster: one slot per unit, in the plan's unit order.
 FOR r IN SELECT * FROM (VALUES
  (pp_flash1214_pick_parasail_p9_off,u_flash1214_pick_parasail_p9_off,'^PC9-s[1-9][0-9]{0,7}$',flash_1214,'parasail/fp8'),
  (pp_flash1214_pick_parasail_p8_off,u_flash1214_pick_parasail_p8_off,'^PH8-s[1-9][0-9]{0,7}$',flash_1214,'parasail/fp8'),
  (pp_flash1214_pick_parasail_p10,u_flash1214_pick_parasail_p10,'^PC10-s[1-9][0-9]{0,7}$',flash_1214,'parasail/fp8'),
  (pp_flash1214_pick_parasail_p9,u_flash1214_pick_parasail_p9,'^PC9-s[1-9][0-9]{0,7}$',flash_1214,'parasail/fp8'),
  (pp_flash1214_pick_parasail_p8,u_flash1214_pick_parasail_p8,'^PH8-s[1-9][0-9]{0,7}$',flash_1214,'parasail/fp8')
 ) AS v(batch,units,pattern,model,route) LOOP
  IF jsonb_array_length(r.units)<>200
     OR (SELECT count(DISTINCT u) FROM jsonb_array_elements_text(r.units) u WHERE u ~ r.pattern)<>200
  THEN RAISE EXCEPTION 'p-panel units differ from the plan for %',r.batch; END IF;
  SELECT jsonb_agg(r.units->slot ORDER BY slot),jsonb_agg(r.model ORDER BY slot)
  INTO pp_scenarios,pp_models FROM generate_series(0,199) slots(slot);
  pp_routes:=jsonb_build_object(r.model,r.route);
  pp_caps:=jsonb_build_object(r.model,150000);
  pp_prices:=jsonb_build_object(r.model,0);

  INSERT INTO public.collection_evaluation_rosters(batch_id,namespace,purpose,route_map,slot_caps,canary_slots,max_unique_requests)
  VALUES(r.batch,'evaluation','evaluation_chat_v1',pp_routes,pp_caps,ARRAY[0,1],64) ON CONFLICT (batch_id) DO NOTHING;
  IF NOT EXISTS (SELECT FROM public.collection_evaluation_rosters e WHERE e.batch_id=r.batch
     AND (e.namespace,e.purpose,e.route_map,e.slot_caps,e.canary_slots,e.max_unique_requests)=
         ('evaluation','evaluation_chat_v1',pp_routes,pp_caps,ARRAY[0,1],64))
  THEN RAISE EXCEPTION 'p-panel evaluation roster conflict for %',r.batch; END IF;

  INSERT INTO public.collection_batches(batch_id,mode,harness_commit,scenario_ids,models,prices,budgets,experiment_terms_hash)
  VALUES(r.batch,'live',poet_commit,pp_scenarios,pp_models,pp_prices,pp_caps,terms) ON CONFLICT (batch_id) DO NOTHING;
  IF NOT EXISTS (SELECT FROM public.collection_batches b WHERE b.batch_id=r.batch
     AND (b.mode,b.harness_commit,b.scenario_ids,b.models,b.prices,b.budgets,b.experiment_terms_hash)=
         ('live',poet_commit,pp_scenarios,pp_models,pp_prices,pp_caps,terms))
  THEN RAISE EXCEPTION 'p-panel batch conflict for %',r.batch; END IF;
 END LOOP;

 FOR f,expected IN SELECT * FROM (VALUES
  ('public.collection_governed_claim_v1(uuid,text,text,text,text,jsonb,jsonb,jsonb,jsonb,text,text,bigint,jsonb)'::regprocedure,1),
  ('public.collection_verified_generator_bill_v1(uuid)'::regprocedure,1),
  ('public.collection_reward_job_guard_v1()'::regprocedure,2),
  ('public.collection_evaluation_release_v1(text)'::regprocedure,2),
  ('public.collection_held_evaluation_draws_v1()'::regprocedure,1)
 ) AS targets(fn,n) LOOP
  SELECT pg_get_functiondef(p.oid),to_jsonb(p)-'prosrc' INTO STRICT body,attrs
  FROM pg_proc p WHERE p.oid=f AND p.proowner='lab_arena_owner'::regrole;
  IF cardinality(string_to_array(body,extended))=expected+1 THEN CONTINUE; END IF;
  IF cardinality(string_to_array(body,marker))<>expected+1
     OR strpos(body,pp_flash1214_pick_parasail_p9_off)>0 OR strpos(body,pp_flash1214_pick_parasail_p8_off)>0 OR strpos(body,pp_flash1214_pick_parasail_p10)>0 OR strpos(body,pp_flash1214_pick_parasail_p9)>0 OR strpos(body,pp_flash1214_pick_parasail_p8)>0
   THEN RAISE EXCEPTION 'unexpected evaluation predicates in %',f; END IF;
  EXECUTE replace(body,marker,extended);
  IF (SELECT to_jsonb(p)-'prosrc' FROM pg_proc p WHERE p.oid=f) IS DISTINCT FROM attrs
   THEN RAISE EXCEPTION 'evaluation function privileges changed in %',f; END IF;
 END LOOP;

 -- These rosters hold 200 multi-turn slots, like 971's rosters.
 SELECT pg_get_functiondef(p.oid),to_jsonb(p)-'prosrc' INTO STRICT body,attrs
 FROM pg_proc p WHERE p.oid=consume_fn AND p.proowner='lab_arena_owner'::regrole;
 IF strpos(body,multi_turn)=0 THEN
  IF cardinality(string_to_array(body,multi_turn_972))<>2 THEN
   RAISE EXCEPTION 'unexpected evaluation turn limit in %',consume_fn;
  END IF;
  EXECUTE replace(body,multi_turn_972,multi_turn);
  IF (SELECT to_jsonb(p)-'prosrc' FROM pg_proc p WHERE p.oid=consume_fn) IS DISTINCT FROM attrs
   THEN RAISE EXCEPTION 'evaluation function privileges changed in %',consume_fn; END IF;
 END IF;

 SELECT pg_get_expr(conbin,conrelid) INTO STRICT body FROM pg_constraint
 WHERE conrelid='public.collection_jobs'::regclass AND conname='collection_synthetic_key_scope' AND contype='c';
 IF strpos(body,pp_flash1214_pick_parasail_p9_off)=0 THEN
  IF strpos(body,pp_sol_openai_p8)=0
     OR strpos(body,pp_flash1214_pick_parasail_p8_off)>0 OR strpos(body,pp_flash1214_pick_parasail_p10)>0 OR strpos(body,pp_flash1214_pick_parasail_p9)>0 OR strpos(body,pp_flash1214_pick_parasail_p8)>0
  THEN RAISE EXCEPTION 'unexpected synthetic key scope predecessor'; END IF;
  scope:=body;
  FOR r IN SELECT * FROM (VALUES
   (pp_flash1214_pick_parasail_p9_off,'^PC9-s[1-9][0-9]{0,7}$',flash_1214),
   (pp_flash1214_pick_parasail_p8_off,'^PH8-s[1-9][0-9]{0,7}$',flash_1214),
   (pp_flash1214_pick_parasail_p10,'^PC10-s[1-9][0-9]{0,7}$',flash_1214),
   (pp_flash1214_pick_parasail_p9,'^PC9-s[1-9][0-9]{0,7}$',flash_1214),
   (pp_flash1214_pick_parasail_p8,'^PH8-s[1-9][0-9]{0,7}$',flash_1214)
  ) AS v(batch,pattern,model) LOOP
   scope:=format($c$(%s)
    OR (batch_id=%L AND mode='live' AND slot BETWEEN 0 AND 199 AND scenario_id ~ %L
        AND model=%L AND budget_microusd=150000
        AND deepline_key_id IS NULL AND reward_rate_bps IS NOT DISTINCT FROM 13000)$c$,
    scope,r.batch,r.pattern,r.model);
  END LOOP;
  ALTER TABLE public.collection_jobs DROP CONSTRAINT collection_synthetic_key_scope;
  EXECUTE format('ALTER TABLE public.collection_jobs ADD CONSTRAINT collection_synthetic_key_scope CHECK (%s) NOT VALID',scope);
 END IF;

 -- No change to collection_consume_evaluation_request_v2: its job-row list must name none of these.
 SELECT pg_get_functiondef(v2_fn) INTO STRICT body;
  IF strpos(body,pp_flash1214_pick_parasail_p9_off)>0 OR strpos(body,pp_flash1214_pick_parasail_p8_off)>0 OR strpos(body,pp_flash1214_pick_parasail_p10)>0 OR strpos(body,pp_flash1214_pick_parasail_p9)>0 OR strpos(body,pp_flash1214_pick_parasail_p8)>0 THEN
  RAISE EXCEPTION 'the job-row path names a named-batch P-panel roster';
 END IF;

 IF to_regclass('arena_ops.approved_scopes') IS NOT NULL THEN
  INSERT INTO arena_ops.approved_scopes(scope_sha256,purpose,slot_count,max_spend_microusd) VALUES
   ('11dd8eb6745c664d06c080b4901ecb34c4064bc03ec4c7a2389f60d554d8996e',
    'SN71 P-panel DeepSeek-V4.1-Flash-1214 parasail/fp8 route-pick reasoning-off (effort none) contact-P9 canary (1 slot, PC9-s40000000)',1,150000),
   ('54cd21f278e02cb8cbb9c420af8463ffcdc279b1719bfe38a5ddee1e851766dc',
    'SN71 P-panel DeepSeek-V4.1-Flash-1214 parasail/fp8 route-pick reasoning-off (effort none) heldout-P8 (action protocol v2) canary (1 slot, PH8-s40000000)',1,150000),
   ('4e67fa91bcf1b3c5e955db2687a117c7999483f17af179906652148c2a4d0eda',
    'SN71 P-panel DeepSeek-V4.1-Flash-1214 parasail/fp8 route-pick provider-default contact-P10 canary (1 slot, PC10-s40000000)',1,150000),
   ('f1050e6b7858f6fdd5bfffaae014a52a831917585fd157e8e18614932da4bada',
    'SN71 P-panel DeepSeek-V4.1-Flash-1214 parasail/fp8 route-pick provider-default contact-P9 canary (1 slot, PC9-s40000000)',1,150000),
   ('3cd9f3e5f94f9db6946e92211d043a83f00dd3deda0545c3bbf9995294ba5e46',
    'SN71 P-panel DeepSeek-V4.1-Flash-1214 parasail/fp8 route-pick provider-default heldout-P8 (action protocol v2) canary (1 slot, PH8-s40000000)',1,150000),
   ('bca4c7c6d2a63d336120ce2ca98c980922929993d3a1b51a723d8258d8a53ed8',
    'SN71 P-panel DeepSeek-V4.1-Flash-1214 parasail/fp8 reasoning-off (effort none) contact-P10 batch (slots 1-199, 199 slots)',199,29850000),
   ('f54ea168d31b76f758ee8e22b5d69eb47d51893cb14ca1f0c1d58f1317724e35',
    'SN71 P-panel DeepSeek-V4.1-Flash-1214 parasail/fp8 reasoning-off (effort none) contact-P9 batch (slots 1-199, 199 slots)',199,29850000),
   ('61b2ebbdcb5c5a9f11e4888bb1461f2ca214a3f505006e9fb3663af742f8fb56',
    'SN71 P-panel DeepSeek-V4.1-Flash-1214 parasail/fp8 reasoning-off (effort none) heldout-P8 (action protocol v2) batch (slots 1-199, 199 slots)',199,29850000),
   ('d3714d06f1248ed14cbc50824c35e87489fbd0e47961099668f7335e6517beac',
    'SN71 P-panel DeepSeek-V4.1-Flash-1214 parasail/fp8 provider-default contact-P10 batch (slots 1-199, 199 slots)',199,29850000),
   ('4d85ab8591aa9c6a794e0b1887e9857fadfde76a7ac702157ef31c6ffd5012ce',
    'SN71 P-panel DeepSeek-V4.1-Flash-1214 parasail/fp8 provider-default contact-P9 batch (slots 1-199, 199 slots)',199,29850000),
   ('0949ea60a44f16764ec8792ed3c7d488831634dc32e14a4738164805898ce1cc',
    'SN71 P-panel DeepSeek-V4.1-Flash-1214 parasail/fp8 provider-default heldout-P8 (action protocol v2) batch (slots 1-199, 199 slots)',199,29850000)
  ON CONFLICT (scope_sha256) DO NOTHING;

  IF (SELECT count(*) FROM arena_ops.approved_scopes
      WHERE enabled AND (scope_sha256,slot_count,max_spend_microusd) IN (
        ('11dd8eb6745c664d06c080b4901ecb34c4064bc03ec4c7a2389f60d554d8996e',1,150000::bigint),
        ('54cd21f278e02cb8cbb9c420af8463ffcdc279b1719bfe38a5ddee1e851766dc',1,150000::bigint),
        ('4e67fa91bcf1b3c5e955db2687a117c7999483f17af179906652148c2a4d0eda',1,150000::bigint),
        ('f1050e6b7858f6fdd5bfffaae014a52a831917585fd157e8e18614932da4bada',1,150000::bigint),
        ('3cd9f3e5f94f9db6946e92211d043a83f00dd3deda0545c3bbf9995294ba5e46',1,150000::bigint),
        ('bca4c7c6d2a63d336120ce2ca98c980922929993d3a1b51a723d8258d8a53ed8',199,29850000::bigint),
        ('f54ea168d31b76f758ee8e22b5d69eb47d51893cb14ca1f0c1d58f1317724e35',199,29850000::bigint),
        ('61b2ebbdcb5c5a9f11e4888bb1461f2ca214a3f505006e9fb3663af742f8fb56',199,29850000::bigint),
        ('d3714d06f1248ed14cbc50824c35e87489fbd0e47961099668f7335e6517beac',199,29850000::bigint),
        ('4d85ab8591aa9c6a794e0b1887e9857fadfde76a7ac702157ef31c6ffd5012ce',199,29850000::bigint),
        ('0949ea60a44f16764ec8792ed3c7d488831634dc32e14a4738164805898ce1cc',199,29850000::bigint)))
     <> 11 THEN
   RAISE EXCEPTION 'approved 973 evaluation scopes differ';
  END IF;
 END IF;
END $register$;
NOTIFY pgrst,'reload schema';
COMMIT;
ALTER TABLE public.collection_jobs VALIDATE CONSTRAINT collection_synthetic_key_scope;
