-- Move GPT-6.2 Sol's P-panel arm from its stalled azure route to its openai route: register three Sol
-- rosters on "openai", approve one canary per panel, and disable every azure Sol approval. Evaluation only;
-- inputs are made-up cases; outputs never enter a training store (each manifest declares
-- use=evaluation_only, inputs=synthetic, training=quarantined). Poet commit 72ed44fa, Stage 1 unit IDs,
-- 64 requests per job, 300,000 micro-USD per job, one slot per unit, 200 units per roster, as in 954.
--
-- Gavin, December 15, in the SUBNET desk chat: "Yes, allow openai", answering "Extend the Sol exception from
-- the azure route to the openai route for sol_p10, sol_p9 and sol_p8?" (the December 14 exception: "Yes,
-- allow Sol"). Poet-26B decisions: Sol's P-panel runs may move off the stalled azure route to another Sol
-- endpoint. Scope: model openai/gpt-6.2-sol and the panels contact-P10, contact-P9 and heldout-P8 only, on
-- the azure and openai routes. Strict zero retention stays the default for every other roster, model and
-- route (lab_arena/collection_prices.py SAFETY_RETENTION_ROSTERS); this widens nothing else.
--   * sol_openai_p10: contact-P10, action protocol v1;
--   * sol_openai_p9: contact-P9, action protocol v1;
--   * sol_openai_p8: heldout-P8, action protocol v2.
-- SAFETY RETENTION IS IN EFFECT on every Sol job: OpenRouter's openai endpoint for Sol reports safety
-- retention, status 0, with structured output, at azure's price (2/10 USD per million tokens, December 15).
--
-- The azure rosters of 954 keep their batches, jobs and reports. Their selected draws that never opened a
-- job stay as rows; the runner no longer claims a retired roster and the gateway binds no request to it.
-- Each of their 15 approvals (954's canaries, 956-958's batches) is disabled here, so no queue operator can
-- select an azure Sol draw again. The canary gate fixes slots 0 and 1 of every roster, so each openai
-- canary runs again the two units its panel's azure canary ran; a later migration approves only the units
-- the azure rosters never ran. The money bound is unchanged: $63.08 of settled charges for the frontier arm
-- ($82 of SN71 subnet emissions).
--
-- Admits three canary queue-priority scope digests (2 slots, 600,000 micro-USD of caps each): 6 slots and
-- 1,800,000 micro-USD in all, at most 2.34 USD of SN71 subnet emissions at the 1.30x reward rate. Every
-- other slot stays unapproved until a later migration approves it. Requires 971.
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
 poet_commit constant text:='72ed44fa16d32900b12ee345972a1f7391830255';
 terms constant text:='sha256:1655fcba4ba721aa1559c073e1430853450b1771ebf2dea7c74c5a74c4768df1';
 sol constant text:='openai/gpt-6.2-sol';
 -- One scenario per unit, in slot order: collection_p_panel_spec.plan("sol_openai_p10"), the same as "sol_p10".
 u_sol_openai_p10 constant jsonb:='["PC10-s40000000","PC10-s40000001","PC10-s40000002","PC10-s40000003","PC10-s40000004","PC10-s40000005","PC10-s40000006","PC10-s40000007",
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
 -- One scenario per unit, in slot order: collection_p_panel_spec.plan("sol_openai_p9"), the same as "sol_p9".
 u_sol_openai_p9 constant jsonb:='["PC9-s40000000","PC9-s40000001","PC9-s40000002","PC9-s40000003","PC9-s40000004","PC9-s40000005","PC9-s40000006","PC9-s40000007",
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
 -- One scenario per unit, in slot order: collection_p_panel_spec.plan("sol_openai_p8"), the same as "sol_p8".
 u_sol_openai_p8 constant jsonb:='["PH8-s40000000","PH8-s40000001","PH8-s40000002","PH8-s40000003","PH8-s40000004","PH8-s40000005","PH8-s40000006","PH8-s40000007",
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
 r record; pp_scenarios jsonb; pp_models jsonb; pp_routes jsonb; pp_caps jsonb; pp_prices jsonb; disabled integer;
 -- 971 left this list closing each evaluation function's named-batch predicate; 972 appends the Sol openai rosters.
 marker text:=quote_literal(pp_opus_p10)||','||quote_literal(pp_opus_p9)||','||quote_literal(pp_opus_p8)||','||quote_literal(pp_pro_kimi_p9p10_off)||','||quote_literal(pp_qwen_flash_p9p10_off)||','||quote_literal(pp_mistral_nemotron_p9p10_off)||','||quote_literal(pp_sol_p10)||','||quote_literal(pp_sol_p9)||','||quote_literal(pp_sol_p8)||','||quote_literal(pp_pro_p10_off)||','||quote_literal(pp_pro_p9_off)||','||quote_literal(pp_flash1214_p10_off)||','||quote_literal(pp_flash1214_p9_off)||','||quote_literal(pp_flash1214_p8_off)||','||quote_literal(pp_flash1214_p10)||','||quote_literal(pp_flash1214_p9)||','||quote_literal(pp_flash1214_p8)||','||quote_literal(pp_flash1214_parasail_p10_off)||','||quote_literal(pp_flash1214_parasail_p9_off)||','||quote_literal(pp_flash1214_parasail_p8_off)||','||quote_literal(pp_flash1214_parasail_p10)||','||quote_literal(pp_flash1214_parasail_p9)||','||quote_literal(pp_flash1214_parasail_p8)||','||quote_literal(pp_kimi_p10_off)||','||quote_literal(pp_kimi_p9_off)||','||quote_literal(pp_flash1214_crusoe_p10_off)||','||quote_literal(pp_flash1214_crusoe_p9_off)||','||quote_literal(pp_flash1214_crusoe_p8_off)||','||quote_literal(pp_flash1214_crusoe_p10)||','||quote_literal(pp_flash1214_crusoe_p9)||','||quote_literal(pp_flash1214_crusoe_p8)||','||quote_literal(pp_flash1214_pick_parasail_p10_off)||','||quote_literal(pp_flash1214_pick_cohere_p10_off)||','||quote_literal(pp_flash1214_pick_makora_p10_off)||','||quote_literal(pp_flash1214_pick_inferencenetus_p10_off)||','||quote_literal(pp_flash1214_pick_featherless_p10_off)||','||quote_literal(pp_flash1214_pick_inferencenet_p10_off)||','||quote_literal(pp_flash1214_pick_pareto_p10_off)||','||quote_literal(pp_flash1214_pick_relaceprime_p10_off)||','||quote_literal(pp_flash1214_pick_relacefp4_p10_off)||')';
 extended text:=quote_literal(pp_opus_p10)||','||quote_literal(pp_opus_p9)||','||quote_literal(pp_opus_p8)||','||quote_literal(pp_pro_kimi_p9p10_off)||','||quote_literal(pp_qwen_flash_p9p10_off)||','||quote_literal(pp_mistral_nemotron_p9p10_off)||','||quote_literal(pp_sol_p10)||','||quote_literal(pp_sol_p9)||','||quote_literal(pp_sol_p8)||','||quote_literal(pp_pro_p10_off)||','||quote_literal(pp_pro_p9_off)||','||quote_literal(pp_flash1214_p10_off)||','||quote_literal(pp_flash1214_p9_off)||','||quote_literal(pp_flash1214_p8_off)||','||quote_literal(pp_flash1214_p10)||','||quote_literal(pp_flash1214_p9)||','||quote_literal(pp_flash1214_p8)||','||quote_literal(pp_flash1214_parasail_p10_off)||','||quote_literal(pp_flash1214_parasail_p9_off)||','||quote_literal(pp_flash1214_parasail_p8_off)||','||quote_literal(pp_flash1214_parasail_p10)||','||quote_literal(pp_flash1214_parasail_p9)||','||quote_literal(pp_flash1214_parasail_p8)||','||quote_literal(pp_kimi_p10_off)||','||quote_literal(pp_kimi_p9_off)||','||quote_literal(pp_flash1214_crusoe_p10_off)||','||quote_literal(pp_flash1214_crusoe_p9_off)||','||quote_literal(pp_flash1214_crusoe_p8_off)||','||quote_literal(pp_flash1214_crusoe_p10)||','||quote_literal(pp_flash1214_crusoe_p9)||','||quote_literal(pp_flash1214_crusoe_p8)||','||quote_literal(pp_flash1214_pick_parasail_p10_off)||','||quote_literal(pp_flash1214_pick_cohere_p10_off)||','||quote_literal(pp_flash1214_pick_makora_p10_off)||','||quote_literal(pp_flash1214_pick_inferencenetus_p10_off)||','||quote_literal(pp_flash1214_pick_featherless_p10_off)||','||quote_literal(pp_flash1214_pick_inferencenet_p10_off)||','||quote_literal(pp_flash1214_pick_pareto_p10_off)||','||quote_literal(pp_flash1214_pick_relaceprime_p10_off)||','||quote_literal(pp_flash1214_pick_relacefp4_p10_off)||','||quote_literal(pp_sol_openai_p10)||','||quote_literal(pp_sol_openai_p9)||','||quote_literal(pp_sol_openai_p8)||')';
 consume_fn regprocedure:='public.collection_consume_evaluation_request_v1(uuid,text,text,text,text,text,text,text,bigint,uuid,text,text,text,text)'::regprocedure;
 v2_fn regprocedure:='public.collection_consume_evaluation_request_v2(uuid,text,text,text,text,text,text,text,bigint,uuid,text,text,text)'::regprocedure;
 multi_turn_971 text;
 multi_turn text;
 f regprocedure; body text; attrs jsonb; expected integer; scope text;
BEGIN
 IF NOT EXISTS (SELECT FROM public.collection_evaluation_rosters WHERE batch_id=pp_flash1214_pick_relacefp4_p10_off)
 THEN RAISE EXCEPTION 'migration 972 requires migration 971'; END IF;
 multi_turn_971:=format('CASE WHEN total IN (96,160,200,600) AND b.batch_id NOT IN (%L,%L,%L,%L,%L,%L,%L,%L,%L,%L,%L,%L,%L,%L,%L,%L,%L,%L,%L,%L,%L,%L,%L,%L,%L,%L,%L,%L,%L,%L,%L,%L,%L,%L,%L,%L,%L) THEN 1',
                        pp_opus_p10,pp_opus_p9,pp_opus_p8,pp_sol_p10,pp_sol_p9,pp_sol_p8,pp_pro_p10_off,pp_pro_p9_off,pp_flash1214_p10_off,pp_flash1214_p9_off,pp_flash1214_p8_off,pp_flash1214_p10,pp_flash1214_p9,pp_flash1214_p8,pp_flash1214_parasail_p10_off,pp_flash1214_parasail_p9_off,pp_flash1214_parasail_p8_off,pp_flash1214_parasail_p10,pp_flash1214_parasail_p9,pp_flash1214_parasail_p8,pp_kimi_p10_off,pp_kimi_p9_off,pp_flash1214_crusoe_p10_off,pp_flash1214_crusoe_p9_off,pp_flash1214_crusoe_p8_off,pp_flash1214_crusoe_p10,pp_flash1214_crusoe_p9,pp_flash1214_crusoe_p8,pp_flash1214_pick_parasail_p10_off,pp_flash1214_pick_cohere_p10_off,pp_flash1214_pick_makora_p10_off,pp_flash1214_pick_inferencenetus_p10_off,pp_flash1214_pick_featherless_p10_off,pp_flash1214_pick_inferencenet_p10_off,pp_flash1214_pick_pareto_p10_off,pp_flash1214_pick_relaceprime_p10_off,pp_flash1214_pick_relacefp4_p10_off);
 multi_turn:=format('CASE WHEN total IN (96,160,200,600) AND b.batch_id NOT IN (%L,%L,%L,%L,%L,%L,%L,%L,%L,%L,%L,%L,%L,%L,%L,%L,%L,%L,%L,%L,%L,%L,%L,%L,%L,%L,%L,%L,%L,%L,%L,%L,%L,%L,%L,%L,%L,%L,%L,%L) THEN 1',
                    pp_opus_p10,pp_opus_p9,pp_opus_p8,pp_sol_p10,pp_sol_p9,pp_sol_p8,pp_pro_p10_off,pp_pro_p9_off,pp_flash1214_p10_off,pp_flash1214_p9_off,pp_flash1214_p8_off,pp_flash1214_p10,pp_flash1214_p9,pp_flash1214_p8,pp_flash1214_parasail_p10_off,pp_flash1214_parasail_p9_off,pp_flash1214_parasail_p8_off,pp_flash1214_parasail_p10,pp_flash1214_parasail_p9,pp_flash1214_parasail_p8,pp_kimi_p10_off,pp_kimi_p9_off,pp_flash1214_crusoe_p10_off,pp_flash1214_crusoe_p9_off,pp_flash1214_crusoe_p8_off,pp_flash1214_crusoe_p10,pp_flash1214_crusoe_p9,pp_flash1214_crusoe_p8,pp_flash1214_pick_parasail_p10_off,pp_flash1214_pick_cohere_p10_off,pp_flash1214_pick_makora_p10_off,pp_flash1214_pick_inferencenetus_p10_off,pp_flash1214_pick_featherless_p10_off,pp_flash1214_pick_inferencenet_p10_off,pp_flash1214_pick_pareto_p10_off,pp_flash1214_pick_relaceprime_p10_off,pp_flash1214_pick_relacefp4_p10_off,pp_sol_openai_p10,pp_sol_openai_p9,pp_sol_openai_p8);

 -- The same units as each panel's azure Sol roster, in the same order; only the route differs.
 FOR r IN SELECT * FROM (VALUES
  (pp_sol_openai_p10,u_sol_openai_p10,pp_sol_p10,'^PC10-s[1-9][0-9]{0,7}$'),
  (pp_sol_openai_p9,u_sol_openai_p9,pp_sol_p9,'^PC9-s[1-9][0-9]{0,7}$'),
  (pp_sol_openai_p8,u_sol_openai_p8,pp_sol_p8,'^PH8-s[1-9][0-9]{0,7}$')
 ) AS v(batch,units,azure_batch,pattern) LOOP
  IF jsonb_array_length(r.units)<>200
     OR (SELECT count(DISTINCT u) FROM jsonb_array_elements_text(r.units) u WHERE u ~ r.pattern)<>200
     OR (SELECT b.scenario_ids FROM public.collection_batches b WHERE b.batch_id=r.azure_batch) IS DISTINCT FROM r.units
  THEN RAISE EXCEPTION 'p-panel Sol units differ from the plan for %',r.batch; END IF;
  SELECT jsonb_agg(r.units->slot ORDER BY slot),jsonb_agg(sol ORDER BY slot)
  INTO pp_scenarios,pp_models FROM generate_series(0,199) slots(slot);
  pp_routes:=jsonb_build_object(sol,'openai');
  pp_caps:=jsonb_build_object(sol,300000);
  pp_prices:=jsonb_build_object(sol,0);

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
     OR strpos(body,pp_sol_openai_p10)>0 OR strpos(body,pp_sol_openai_p9)>0 OR strpos(body,pp_sol_openai_p8)>0
   THEN RAISE EXCEPTION 'unexpected evaluation predicates in %',f; END IF;
  EXECUTE replace(body,marker,extended);
  IF (SELECT to_jsonb(p)-'prosrc' FROM pg_proc p WHERE p.oid=f) IS DISTINCT FROM attrs
   THEN RAISE EXCEPTION 'evaluation function privileges changed in %',f; END IF;
 END LOOP;

 -- The Sol openai rosters hold 200 multi-turn slots, like 954's azure ones.
 SELECT pg_get_functiondef(p.oid),to_jsonb(p)-'prosrc' INTO STRICT body,attrs
 FROM pg_proc p WHERE p.oid=consume_fn AND p.proowner='lab_arena_owner'::regrole;
 IF strpos(body,multi_turn)=0 THEN
  IF cardinality(string_to_array(body,multi_turn_971))<>2 THEN
   RAISE EXCEPTION 'unexpected evaluation turn limit in %',consume_fn;
  END IF;
  EXECUTE replace(body,multi_turn_971,multi_turn);
  IF (SELECT to_jsonb(p)-'prosrc' FROM pg_proc p WHERE p.oid=consume_fn) IS DISTINCT FROM attrs
   THEN RAISE EXCEPTION 'evaluation function privileges changed in %',consume_fn; END IF;
 END IF;

 SELECT pg_get_expr(conbin,conrelid) INTO STRICT body FROM pg_constraint
 WHERE conrelid='public.collection_jobs'::regclass AND conname='collection_synthetic_key_scope' AND contype='c';
 IF strpos(body,pp_sol_openai_p10)=0 THEN
  IF strpos(body,pp_flash1214_pick_relacefp4_p10_off)=0
     OR strpos(body,pp_sol_openai_p9)>0 OR strpos(body,pp_sol_openai_p8)>0
  THEN RAISE EXCEPTION 'unexpected synthetic key scope predecessor'; END IF;
  scope:=body;
  FOR r IN SELECT * FROM (VALUES
   (pp_sol_openai_p10,'^PC10-s[1-9][0-9]{0,7}$'),
   (pp_sol_openai_p9,'^PC9-s[1-9][0-9]{0,7}$'),
   (pp_sol_openai_p8,'^PH8-s[1-9][0-9]{0,7}$')
  ) AS v(batch,pattern) LOOP
   scope:=format($c$(%s)
    OR (batch_id=%L AND mode='live' AND slot BETWEEN 0 AND 199 AND scenario_id ~ %L
        AND model=%L AND budget_microusd=300000
        AND deepline_key_id IS NULL AND reward_rate_bps IS NOT DISTINCT FROM 13000)$c$,
    scope,r.batch,r.pattern,sol);
  END LOOP;
  ALTER TABLE public.collection_jobs DROP CONSTRAINT collection_synthetic_key_scope;
  EXECUTE format('ALTER TABLE public.collection_jobs ADD CONSTRAINT collection_synthetic_key_scope CHECK (%s) NOT VALID',scope);
 END IF;

 -- No change to collection_consume_evaluation_request_v2: its job-row list must name none of these.
 SELECT pg_get_functiondef(v2_fn) INTO STRICT body;
 IF strpos(body,pp_sol_openai_p10)>0 OR strpos(body,pp_sol_openai_p9)>0 OR strpos(body,pp_sol_openai_p8)>0 THEN
  RAISE EXCEPTION 'the job-row path names a named-batch P-panel roster';
 END IF;

 IF to_regclass('arena_ops.approved_scopes') IS NOT NULL THEN
  INSERT INTO arena_ops.approved_scopes(scope_sha256,purpose,slot_count,max_spend_microusd) VALUES
   ('e0734316f1d838928336a118eeecb5a055a04277068b8b2a5c71c629cdb45d6a',
    'SN71 P-panel GPT-6.2-Sol openai route contact-P10 canary, safety retention in effect, synthetic inputs, evaluation only (2 slots, PC10-s40000000, PC10-s40000001)',2,600000),
   ('13c2a298a595f3869c978ef2457f95b8fc8331c91cdc98e719725262343788a4',
    'SN71 P-panel GPT-6.2-Sol openai route contact-P9 canary, safety retention in effect, synthetic inputs, evaluation only (2 slots, PC9-s40000000, PC9-s40000001)',2,600000),
   ('a563e378625cdcf3f2cb94825c96a16c2d650e3ca803c5a3100c44b0c68ad3dd',
    'SN71 P-panel GPT-6.2-Sol openai route heldout-P8 (action protocol v2) canary, safety retention in effect, synthetic inputs, evaluation only (2 slots, PH8-s40000000, PH8-s40000001)',2,600000)
  ON CONFLICT (scope_sha256) DO NOTHING;

  IF (SELECT count(*) FROM arena_ops.approved_scopes
      WHERE enabled AND (scope_sha256,slot_count,max_spend_microusd) IN (
        ('e0734316f1d838928336a118eeecb5a055a04277068b8b2a5c71c629cdb45d6a',2,600000::bigint),
        ('13c2a298a595f3869c978ef2457f95b8fc8331c91cdc98e719725262343788a4',2,600000::bigint),
        ('a563e378625cdcf3f2cb94825c96a16c2d650e3ca803c5a3100c44b0c68ad3dd',2,600000::bigint)))
     <> 3 THEN
   RAISE EXCEPTION 'approved 972 evaluation scopes differ';
  END IF;

  -- Disable (never delete) the 15 azure Sol approvals: 954's canaries and 956-958's batch receipts.
  UPDATE arena_ops.approved_scopes SET enabled=false
   WHERE enabled AND (scope_sha256,slot_count,max_spend_microusd) IN (
    ('4e2e33fb9d90fde65837424b59994ac1ff116f9065df50bf034625d671f9f4c5',2,600000::bigint), -- sol_p10 canary
    ('09d0e4b43bd74d396f079d460068c067a3bf1268dc54d5d0548bf71e43f0b47f',50,15000000::bigint), -- sol_p10 slots:2-52
    ('ec3294e78dea337b51db4dd60cdf44f00d9d3aacd4fdeacb39f747911f7bb8de',50,15000000::bigint), -- sol_p10 slots:52-102
    ('a60e65d048850072a67c86917aa9e38152583c8807011c1376db091d136b123d',50,15000000::bigint), -- sol_p10 slots:102-152
    ('e9dd5f4a9cbeae4515cd721490df1c43643c84121dc8da60e1c7c6c3bc39f359',48,14400000::bigint), -- sol_p10 slots:152-200
    ('80ffb0cbfa65af1839a7fdf8f0568b528182853fcc9e7053b056e6e107e94fe3',2,600000::bigint), -- sol_p9 canary
    ('84bacd662dfad83936556552bb1244ac6f8df6ed90cf3226639eb560008c8d57',50,15000000::bigint), -- sol_p9 slots:2-52
    ('d1468ac11fc6adeef91ff667c4adcd3f0ed378556adf1c78c6b01fb392171167',50,15000000::bigint), -- sol_p9 slots:52-102
    ('ddf1d8976f90f5f0ee617c2dd076f366c36dbdd5cbe42299ae83a720114f25cd',50,15000000::bigint), -- sol_p9 slots:102-152
    ('23dabb0978176d441976e429c688fc554034e5205928095b610dcba9309e0939',48,14400000::bigint), -- sol_p9 slots:152-200
    ('4435668c42a7cb606da9be4add37a719c010bd5450e3f81546d8657d5a8277cb',2,600000::bigint), -- sol_p8 canary
    ('d335ee3dd289d7801627eef73157f76e6ccac6b077458e5466204a591b614308',50,15000000::bigint), -- sol_p8 slots:2-52
    ('7dd1d25689b55b10f6b799508ecaeb23f5e6b107c3dc37fd58b0e8fef9877ad5',50,15000000::bigint), -- sol_p8 slots:52-102
    ('06b93d5eba23ed3427bf63f6d6f85dc06c93bc80ac2b43900e187c9be539f4d5',50,15000000::bigint), -- sol_p8 slots:102-152
    ('221abeb5bb09c0b7405892621759a2beccdbd5f934773988d9dd10bcc79c3671',48,14400000::bigint)) -- sol_p8 slots:152-200
     AND purpose LIKE 'SN71 P-panel GPT-6.2-Sol %';
  SELECT count(*) INTO disabled FROM arena_ops.approved_scopes
   WHERE NOT enabled AND purpose LIKE 'SN71 P-panel GPT-6.2-Sol %' AND scope_sha256 IN (
    '4e2e33fb9d90fde65837424b59994ac1ff116f9065df50bf034625d671f9f4c5',
    '09d0e4b43bd74d396f079d460068c067a3bf1268dc54d5d0548bf71e43f0b47f',
    'ec3294e78dea337b51db4dd60cdf44f00d9d3aacd4fdeacb39f747911f7bb8de',
    'a60e65d048850072a67c86917aa9e38152583c8807011c1376db091d136b123d',
    'e9dd5f4a9cbeae4515cd721490df1c43643c84121dc8da60e1c7c6c3bc39f359',
    '80ffb0cbfa65af1839a7fdf8f0568b528182853fcc9e7053b056e6e107e94fe3',
    '84bacd662dfad83936556552bb1244ac6f8df6ed90cf3226639eb560008c8d57',
    'd1468ac11fc6adeef91ff667c4adcd3f0ed378556adf1c78c6b01fb392171167',
    'ddf1d8976f90f5f0ee617c2dd076f366c36dbdd5cbe42299ae83a720114f25cd',
    '23dabb0978176d441976e429c688fc554034e5205928095b610dcba9309e0939',
    '4435668c42a7cb606da9be4add37a719c010bd5450e3f81546d8657d5a8277cb',
    'd335ee3dd289d7801627eef73157f76e6ccac6b077458e5466204a591b614308',
    '7dd1d25689b55b10f6b799508ecaeb23f5e6b107c3dc37fd58b0e8fef9877ad5',
    '06b93d5eba23ed3427bf63f6d6f85dc06c93bc80ac2b43900e187c9be539f4d5',
    '221abeb5bb09c0b7405892621759a2beccdbd5f934773988d9dd10bcc79c3671');
  -- Production holds all 15 (954 and 956-958); a database without 956-958 holds the three canaries.
  IF disabled NOT IN (3,15) OR EXISTS (SELECT FROM arena_ops.approved_scopes
      WHERE enabled AND purpose LIKE 'SN71 P-panel GPT-6.2-Sol %' AND purpose NOT LIKE 'SN71 P-panel GPT-6.2-Sol openai route %')
  THEN RAISE EXCEPTION 'azure Sol approvals differ: % disabled',disabled; END IF;
 END IF;
END $register$;
NOTIFY pgrst,'reload schema';
COMMIT;
ALTER TABLE public.collection_jobs VALIDATE CONSTRAINT collection_synthetic_key_scope;
