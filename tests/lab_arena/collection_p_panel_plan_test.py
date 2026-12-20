"""Frozen identity, slots, caps and staging of the P-panel gap read and the open-teacher ceiling read."""
from hashlib import sha256
import json
import os
import shutil
import subprocess

import pytest

from lab_arena import collection_p_panel_spec as spec
from lab_arena import collection_p_panel_worker as worker
from lab_arena import p_panel_campaign as campaign
from lab_arena import p_panel_cases as cases
from lab_arena import ranked_campaign
from lab_arena.ranked_campaign import MINI, SONNET
from scripts import collection_p_panel as panel_script
from scripts.collection_p_panel import cli, export_tree, preview

BATCHES = {
    "price_check": "pool-959c74246bae25664e7bd492daa512059339e1fed3fc6c563a5d3f70114fb721",
    "remainder": "pool-04db66531b1318264cea04c6e40f14500b43436efb488b12d224803a1511397b",
    "qwen_deepseek_price_check": "pool-229354a5556900de9046e521a90c3abf390e71faca4569189de6fdcb36a64e99",
    "kimi_mistral_price_check": "pool-907e0816645f1e0ce19ddcfad15ef4034c786d4041cf2f941d1147fa550b3578",
    "nemotron_flash_price_check": "pool-5f542f2c86f65184b0488c2f3c0981e71babfffa8c11f86530e7345f51b2eca6",
    "qwen_deepseek_remainder": "pool-44ff423cf2ed8e2feb4f38f38ace51007f41b363c2c283102e373caeda977036",
    "kimi_mistral_remainder": "pool-2aef08f42928b224ad1afdc0a8dac887a4245ffc3a2e77d06875c51e08770197",
    "nemotron_flash_remainder": "pool-d5279b853c3a8b202fbb17ea702630fa918f69c09e41904d373606be1703fad8",
    "rerun": "pool-482694d46c8644059ac316ebd0bb564489380791ff4ef0f6d01d5353c4b763e7",
    "pro_kimi_p9p10_off": "pool-31e0dbb9839e216de5299f6282190fa93d97f735d53e5dd66ca2b40b861a03e8",
    "qwen_flash_p9p10_off": "pool-63ecf2e71846f346e704d17c16f126e4cc6e35a655013b6a1be2a8379066d5e4",
    "mistral_nemotron_p9p10_off": "pool-f987bbd42c4a391ba00f4bb2aebec70cbc948f55850abff81b93bb0fd201175d",
    "opus_p10": "pool-adf8fdcbbc023017bf02ba7833da9dc72eb4534f0c93f34885b162600a541af0",
    "opus_p9": "pool-f9dd28043f3c83148989514df24fc07d75fbe0d34fe7ac1de3782b454042f581",
    "opus_p8": "pool-e263ab42a8c936d5b581ebc73f67d91dcc6fcfbe2adac1ec0d0232b23624683a",
    "sol_p10": "pool-103d44ceb5164db9907715929798a3783192fc56c56188a345607fda3ca887c3",
    "sol_p9": "pool-f00e2fa7009f4cad753c9c3bf0b885f7c0e5ee04e537ae59bbb92e81387ccab8",
    "sol_p8": "pool-ccaa8ebf8a38a0b23f05eb02a6022f79de987bb033693da35bbd75ee5ddf8ca8",
    "sol_openai_p10": "pool-34ade4f73a68da883146e45f12344aec339d06d005f079a79e8d5cc739cca1a4",
    "sol_openai_p9": "pool-fab0aa601bdcb816cec47606ce53d7f3b20507a83dfb2b8be589d93449fa560b",
    "sol_openai_p8": "pool-b3462b9490daa24c71cd8eb979fd6e7a0d3ab9253a4b6bbd10cac5d8714ce62e",
    "pro_p10_off": "pool-0803305b905b50467545a533fd16a8888ecf1704c8222f36fd17a2d4ad5af04c",
    "pro_p9_off": "pool-286a0c0c2c50fbee13453a1e9fd704ba15b1c6446bef6776d8a157e31449e6e3",
    "flash1214_p10_off": "pool-f89710c941b7aa5523ffd82b3d1aacba1a37c36b397ba88dc356e844d8bfd984",
    "flash1214_p9_off": "pool-bfd9b2f568f7139d212cd1ece698d3fe3710037403e85a062162bb438665817d",
    "flash1214_p8_off": "pool-02abe1e56c7ad504e72231c199a5f3985f59c6e046d660d5493d5269a542b5d1",
    "flash1214_p10": "pool-8f887f6bc2387430a199412479199e39e05f3e649e55b6855cdb997591b03e23",
    "flash1214_p9": "pool-60822a4659eb71458041003014fab8b6358e8d86b14b973c1b5287971e23abc9",
    "flash1214_p8": "pool-dc4100cc5313f762ab3ee4708570200c298ef99416b5d69779b91714edc39e91",
    "flash1214_parasail_p10_off": "pool-abb9e95389a9204baad5a89ca83e3a220c3518a898d6ae15430ad7f842eee09a",
    "flash1214_parasail_p9_off": "pool-daa04adcad98bc83ab79ede57b71fa77fe01db22fbbbac152f44bd26584487aa",
    "flash1214_parasail_p8_off": "pool-f7cf3a33eb2951ce3c1cc7ff5997d9b88d34eb51595153d4c20007223740d6f5",
    "flash1214_parasail_p10": "pool-660559d719d7f6ab73e337dc951ab01f315d96cfbf84b37bfdc4cdbbd661df94",
    "flash1214_parasail_p9": "pool-3bb0450c9b895b7c2d8e14f073c82a5c67314417e5926d336d3a9d47ea53435e",
    "flash1214_parasail_p8": "pool-b4e992855f85d56d6c56cdcb5ef9375e59049c92e3b7da08e533cfded3eb136e",
    "kimi_p10_off": "pool-4548bf4218c8d487074e2be487fa80da749d34debcd00bb78328312f5f7304d2",
    "kimi_p9_off": "pool-a92d79d6db9b285aead2f4e5ef362deefd756df0b1277f7939d30ee3b35536e8",
    "flash1214_crusoe_p10_off": "pool-a3ab46b71c4500fe7b60e3340340151b77c8a14421a242973f8760c07a92a2ba",
    "flash1214_crusoe_p9_off": "pool-2ebcf9f4ee31b7326a5d38f181db49fd8e91effdf0bda0ed083f53de5ae7cbdd",
    "flash1214_crusoe_p8_off": "pool-bd586382e54a677d39ec2d186b097b67ac5d00f7d44e96e9251d2876f42ea404",
    "flash1214_crusoe_p10": "pool-e78384c98b4dbd75eeee8fe50811aff22308b0669c83ed3033e62eb179eec605",
    "flash1214_crusoe_p9": "pool-038100f43542b526af4290e97f3c97d9b7dc1f8119602a2be2c11b1fbaa1a3d0",
    "flash1214_crusoe_p8": "pool-70f11540f14c6015ee0d416ff59f10f977d0e3080f2df94dedc41c6a0fa491ca",
    "flash1214_pick_parasail_p10_off": "pool-45b08186dffdbee72b43fc0c5aa381518a126b0d208022710530a4bfaa8bcdc0",
    "flash1214_pick_parasail_p9_off": "pool-78179a7c7f608d6631e1bab22092ea4b4b81c262e090b6954c99a1ba7d5c0e39",
    "flash1214_pick_parasail_p8_off": "pool-8deb6b2e5a641b01f2fa7b5c6f34a8916ee3cb3312797fa4e8adfddd42b770c6",
    "flash1214_pick_parasail_p10": "pool-dcb64b6c0543a2ffba3b7cdcdf52d5b2dbf972027aa390c805563719ef4e18bb",
    "flash1214_pick_parasail_p9": "pool-534d3744da40f4f98b290e359ee96aadcd931773c4f6124558148b8176d12c0a",
    "flash1214_pick_parasail_p8": "pool-fd7c1714db0a7f2fdc81ecbbaa4e0a78320b35205ad58234395d5fcd5543bceb",
    "flash1214_pick_cohere_p10_off": "pool-297b02b7939606d239da4dedb0f4b4aad5e1b1ca654c8fbf27f5f95a354cb4af",
    "flash1214_pick_cohere_p9_off": "pool-0efc1485e883ad6a60990deb916f39d20cba108be6e14b3cfb2088113436384b",
    "flash1214_pick_cohere_p8_off": "pool-c878b7a10ff443508b88df017bf2c90f319f27bdae8b18251b178b2370c0b7c6",
    "flash1214_pick_cohere_p10": "pool-35e903214be00c731ab3b97bc6d0c3b031126e717b0af9d3b1e6054827ca51e9",
    "flash1214_pick_cohere_p9": "pool-751879eb7a1d6943110b01ffa7b3dd179a574b7f6b1a3a437332fcfa42b197a0",
    "flash1214_pick_cohere_p8": "pool-edbbba1ac13c324fccb63662f953df67bbd988bd5a5708fb84ea13693c5df21f",
    "flash1214_pick_makora_p10_off": "pool-e9dc55a841d60de6005736f329b2db9f3bfd4aaeb6c6782c6af8a82be9990cd8",
    "flash1214_pick_makora_p9_off": "pool-5f891cfbf6d306f6870633877d07c3c8cd6252ca657ac38cfd9fd26d2d0c7df5",
    "flash1214_pick_makora_p8_off": "pool-6357c045a58ee92fb719ed6538a9b2db6231f387d5415bff0767eb1b396c1741",
    "flash1214_pick_makora_p10": "pool-b2d67aee18b6d318c9a1e72d7a8e70692e991ba3cc41416dd78a5187d9a49258",
    "flash1214_pick_makora_p9": "pool-e9d1003593757d4ac2c4080c4de3e4714e6877ad24ef0e1c01cef8fa465babf7",
    "flash1214_pick_makora_p8": "pool-fce6e6b90cc8e7b0076a228f20034b9c075cc9244eef7d67bd3686d11aea4bd5",
    "flash1214_pick_inferencenetus_p10_off": "pool-3d52493c68e4a38524492bc9629fa102c520982d4d49724376d7f344406388d8",
    "flash1214_pick_inferencenetus_p9_off": "pool-4327f7b874ec643edf3e667347354c5eb546305d8a7d829493a74fe2cca51f88",
    "flash1214_pick_inferencenetus_p8_off": "pool-d550b519d95120576e872a26dbbe61030bfba269242c8af1958db65b7f6b2c9c",
    "flash1214_pick_inferencenetus_p10": "pool-8746b0198c4e72fc97292bbd84d44f8dcb6989d70695e1ff8275119c26e5700f",
    "flash1214_pick_inferencenetus_p9": "pool-7d27f12d05511a395a853e2d92c41257fc5e4b1edf254b7add11a79188e8dcc5",
    "flash1214_pick_inferencenetus_p8": "pool-428b11262d636022cc9d20ee2f7a3b903a44ce769018de55faf78173c17a7dde",
    "flash1214_pick_featherless_p10_off": "pool-6c8efc4cf2fb196f2bb5d70edc8920b05759791255788231583d26dfbb3a137d",
    "flash1214_pick_featherless_p9_off": "pool-0a553cac8705a5e1cc6428332867a9103a8e43d5c32ec6cf74e4761e5b595b08",
    "flash1214_pick_featherless_p8_off": "pool-acf6ce9af899b27c04787e1353392120bb1cf8c3ad8b973d6205a26d03701ab5",
    "flash1214_pick_featherless_p10": "pool-26cb316ddcf245a499a4a7e82db60b6c4947737126d6ed771f3db9895e471fc0",
    "flash1214_pick_featherless_p9": "pool-e6ab9ba0990327b96dd2ead74b5f1e88d2475a60c03d81b3428feaa92dae2c6f",
    "flash1214_pick_featherless_p8": "pool-7020002e442e4d3e391e0482af0d7817b7e704815a49262f93b917f137248b89",
    "flash1214_pick_inferencenet_p10_off": "pool-6821231bfe1cdc4d319b944fd883f1bc7d647adf60b902658915fd13da95ec05",
    "flash1214_pick_inferencenet_p9_off": "pool-0b267df254cd454b0a95cf2f8a5aee971701afe53a13c46cac3320915e78df82",
    "flash1214_pick_inferencenet_p8_off": "pool-46f25a48aaf6e2a296aeaed4f822e056c0e8de6fb19cccf60507a90af39b577f",
    "flash1214_pick_inferencenet_p10": "pool-d56708cda0a98ab4a57a07b3efafd8f10b438aac162281b8f33a1ff581965326",
    "flash1214_pick_inferencenet_p9": "pool-3b007a5f14fae4026af256d4f1e2ff92eb5f986714d037220a919784998aa9e7",
    "flash1214_pick_inferencenet_p8": "pool-918e7522bd58135abe689057d53a9e8e479c1bd02104df6408440274a1e6f7e6",
    "flash1214_pick_pareto_p10_off": "pool-428b31d379359e3037454da03e244b85bbdd9ef2df3e0b07da679ee42241214b",
    "flash1214_pick_pareto_p9_off": "pool-59adf792e1d43846d6df5a666a98ae69c6b5709bb5e92858c68c3ac10201357a",
    "flash1214_pick_pareto_p8_off": "pool-cc0760a61f60c84b47d069b1152dc6d9959a17910dce7d0ef8c695cc03b62d3f",
    "flash1214_pick_pareto_p10": "pool-f9626a43d48ee1779d9cf77dbf651fed55409bb91165e338b47387138eefc180",
    "flash1214_pick_pareto_p9": "pool-450410a4595b9650c2931afd1670406bff64a0039384d5077a4e3d7e809f26b1",
    "flash1214_pick_pareto_p8": "pool-95dd3c46554ccb623b8133d6986a1d4363f019d414e4c24efd601146f0f268c8",
    "flash1214_pick_relaceprime_p10_off": "pool-1a27a4eca2455db24187de3743eaa561153197518ed6b11637e3ab11c86a7dd4",
    "flash1214_pick_relaceprime_p9_off": "pool-a268cec93c4edaf87017727851d2eb004f3fa7931f61cce0132de7f9edce9a24",
    "flash1214_pick_relaceprime_p8_off": "pool-86ee00ed0ab758d35b1b1ed3c5e727110a83523bb5419042e8492d97d9a8ee04",
    "flash1214_pick_relaceprime_p10": "pool-47713e50b02f28c7fe75aa3915f3dae21000157807f11f4792798db441a97f3d",
    "flash1214_pick_relaceprime_p9": "pool-35e9e1b5d33b3a2625b9a983b7f456fa9284f1a23d8ca93c1af95bcee35cc913",
    "flash1214_pick_relaceprime_p8": "pool-96ff481a1899b9fe1dffa20f92814935b90c6020b202529c3d68327389f1b6ca",
    "flash1214_pick_relacefp4_p10_off": "pool-c3f6baf87cedc2ae991fb4659208982734e2e1c1614a4a00314c0a28e34865e4",
    "flash1214_pick_relacefp4_p9_off": "pool-f84b8ec1862257ae7e6358514325bacfcf28293e68c3dd9711a5af6ff9acf0ba",
    "flash1214_pick_relacefp4_p8_off": "pool-c24df33a771ab15cf63cf65a2c0e0b67b2d0795c432879a5451ba022485573f6",
    "flash1214_pick_relacefp4_p10": "pool-3aa516ee5235f1b77dd52431858f6993cf2e49b7e0a020cc59a8458f6ec9797e",
    "flash1214_pick_relacefp4_p9": "pool-7e1b1682a4d80623caf914d6eb8e0c8d9d0d13b12ce2cc9f2cd7a2b740371b8a",
    "flash1214_pick_relacefp4_p8": "pool-644ad1f5e9a9085108d5b92fb533a2dad1677922c54f88899a538fc0ad91e670",
    "serving_kimi_p9": "pool-e4741475a1c80069be0ae0767dd835b458b4683feab1feadbecef3f1bcf75d90",
    "serving_glm_p9": "pool-498df1f749e0c57dd7205d1ca4e50de43e41d0f90338b794c2a3835d709b3bb7",
    "serving_pro_p9": "pool-6ef1ab8dc639fb9d9049125484f25141598989e4215042b69ce97920b47d15bc",
    "serving_minimax_p9": "pool-5018aba61b46cca181699b536bbb60b81eae91a30916cd078e553ed0df5a2683",
    "serving_pro_nebius_p9": "pool-2c2247942dea6239ed08eeb114374b20a11c8aa5474218c1b3a387819d1ecef9",
    "serving_pro_coreweave_p9": "pool-32fa7e819634db998ccf7087e00ca91650528d1bef1716b2e3db734002172149",
    "serving_pro_parasail_p9": "pool-ea17c6a17947ea7b620998a630a5b766fb4651c94a7592f052362ed23cdf6b51",
    "serving_pro_pearl_p9": "pool-9df5748d8e8f0d3353d190f3ad7d511866d0292e621c16b63ffc0800be154ab8",
    "serving_kimi_p10": "pool-819ba58a5b25924049ada54cc994e18460be685379d93f8d0d41a31c8df4f514",
    "serving_pro_nebius_p10": "pool-a0e389b7a76ca3d2d8b0b35ffa90f42a9ef68d0cfd7c5dfc4c955ccd1d71fea1",
    "serving_kimi_p10_r2": "pool-710344aa8255c6f10c8c89131fbb56ede0953cc6897469c74824ee434d0b9f7b",
    "serving_pro_nebius_p10_r2": "pool-6fe098647b2c994bf9aa91c44d91568be99d1cec7684b863c94dfe56c5e4b68a",
    "serving_glm53flash_p9": "pool-5878b8a90f01476cbfd4a0b44ef4dfcefbb7365728e9cc1e13b700bb71e34214",
    "serving_glm53flash_p10": "pool-88f21a6f2de4084745cd45aee65bb00676e3b2442dac1f9d9fa18ae2373ca9cd",
    "serving_glm53flash_p9_r2": "pool-42ccead1932d17872068aaa5b977ec52722c7280348267726c7709663a00eaff",
    "serving_glm53flash_inceptron_p9": "pool-f88b23c8c239fee0f90f2bc6830454ef832e500264cf9672143a92d8ccd860fe",
    "serving_glm53flash_inceptron_p10": "pool-fca39d3b813ea9f77a973980c597999e9481dad47c75c115198194d34355ffb6",
    "serving_pro_nebius_p10_r3": "pool-640999a045b1e6a7a4391f1fd713f191c11a02ec3d7b398ccab4f0067f2659fb",
    "serving_kimi_p10_r3": "pool-50259ee5e9ae161d7841d8da84777054eaf333a523e58373a567e7d016716bfc",
    "serving_pro_nebius_p8": "pool-370ea8e2e2aeef2c5590ad78aea8506ac359c5e33194b45786402c21b094b544",
    "serving_glm53flash_inceptron_p10_r2": "pool-b4cec8898a4fd1382ec08922d751a6721e70a690abde7000f3fd1d476fc5d822",
}
# The six open teachers, as three pairs: (model, route, revision, per-run cap in micro-USD).
TEACHERS = {
    "qwen_deepseek": (("qwen/qwen3.8-27b", "deepinfra/fp8", "qwen/qwen3.8-27b-20260814", 1_000_000),
                      ("deepseek/deepseek-v4-pro-0813", "deepinfra/fp8", "deepseek/deepseek-v4-pro-20260813",
                       2_000_000)),
    "kimi_mistral": (("moonshotai/kimi-k3.1-pro", "deepinfra/bf16", "moonshotai/kimi-k3.1-pro-20261023", 2_500_000),
                     ("mistralai/mistral-large-4-0", "mistral/zdr", "mistralai/mistral-large-4-0-20261006",
                      1_500_000)),
    "nemotron_flash": (("nvidia/nemotron-3.5-super-vl", "deepinfra/fp4", "nvidia/nemotron-3.5-super-vl-20261015",
                        500_000),
                       ("deepseek/deepseek-v4.1-flash-1017", "particle-ai/us/flex",
                        ranked_campaign.REVISIONS[ranked_campaign.DEEPSEEK_V41_FLASH], 500_000)),
}
POET_CHECKOUT = os.environ.get("P_PANEL_TEST_POET_CHECKOUT")


@pytest.mark.parametrize("stage", spec.ALL_STAGES)
def test_every_stage_offer_still_loads_under_its_frozen_id(stage):
    from lab_arena.collection_experiment import load_experiment
    manifest, batch, _ = spec.plan(stage)
    assert batch == spec.batch_id(stage) == BATCHES[stage]
    off = spec.stage_reasoning_off(stage)
    current = {model: (campaign.OFF_ROUTES if off else campaign.DEFAULT_ROUTES)[model]
               for model in spec.stage_models(stage)}
    routes = spec.stage_routes(stage)
    assert routes == {arm["model"]: arm["route"] for arm in manifest["arms"]}
    # A stage's frozen routes are the ones its requests name now, except where a later roster took over:
    # Flash 1214 left Cloudflare, parasail/fp8 and crusoe/fp8 (retired stages) and each Poet PR 724 stage names
    # its own candidate route; Sol's P-panel requests left azure for openai (December 15); Kimi's
    # reasoning-off requests left baseten/fp8.
    flash = ranked_campaign.DEEPSEEK_V41_FLASH_1214
    if stage in ("sol_p10", "sol_p9", "sol_p8"):
        assert stage in spec.RETIRED_STAGES
        assert routes == {ranked_campaign.SOL: "azure"} != current == {ranked_campaign.SOL: "openai"}
    elif stage in ("serving_kimi_p10", "serving_pro_nebius_p10"):
        # Retired only for the canary gate (December 18); its _r2 roster runs the same model on the same route.
        assert stage in spec.RETIRED_STAGES and routes == spec.stage_routes(stage + "_r2")
    elif stage in ("serving_pro_nebius_p10_r2", "serving_kimi_p10_r2"):
        # Retired after their routes' 429s held them at probe_failed_review (December 18); _r3 runs the same route.
        assert stage in spec.RETIRED_STAGES and routes == spec.stage_routes(stage[:-1] + "3")
    elif stage == "serving_glm53flash_inceptron_p10":
        # Retired once finished (December 18); its failed slots' one retry runs as _r2 on the same route.
        assert stage in spec.RETIRED_STAGES and routes == spec.stage_routes(stage + "_r2") != current
    elif stage == "serving_glm53flash_p9":
        # Superseded by serving_glm53flash_p9_r2 on the same route after its canary's 429 (December 18).
        assert stage in spec.RETIRED_STAGES and routes == current == {ranked_campaign.GLM_53_FLASH: "near-ai/fp8"}
    elif stage in spec.RETIRED_STAGES:
        assert routes == {flash: ("parasail/fp8" if "parasail" in stage
                                  else "crusoe/fp8" if "crusoe" in stage else "cloudflare")}
        assert routes[flash] not in campaign.live_routes(flash, off) or routes[flash] == "parasail/fp8"
    elif stage.startswith("flash1214_pick_"):
        assert routes == {flash: spec.PICK_ROUTES[stage.split("_")[2]]}
        assert routes[flash] in campaign.live_routes(flash, off)
    elif stage in spec.PRO_PICK_STAGES or stage in ("serving_pro_nebius_p10_r3", "serving_pro_nebius_p8"):
        assert routes == {ranked_campaign.DEEPSEEK_V4_PRO: (spec.PRO_PICK_TABLE | spec.SERVING_P10_TABLE
                                                            | spec.SERVING_P8_TABLE)[stage][1]} != current
        assert routes[ranked_campaign.DEEPSEEK_V4_PRO] in campaign.live_routes(ranked_campaign.DEEPSEEK_V4_PRO)
    elif stage in ("serving_glm53flash_inceptron_p9", "serving_glm53flash_inceptron_p10",
                   "serving_glm53flash_inceptron_p10_r2"):
        assert routes == {ranked_campaign.GLM_53_FLASH: "inceptron/fp8"} != current
        assert routes[ranked_campaign.GLM_53_FLASH] in campaign.live_routes(ranked_campaign.GLM_53_FLASH)
    elif stage == "pro_kimi_p9p10_off":
        assert routes == {**current, ranked_campaign.KIMI_K31_PRO: "baseten/fp8"} != current
    else:
        assert routes == current
    assert (routes == campaign.ROUTES) == (stage in spec.STAGES + spec.V2_STAGES)
    for raw in (manifest, json.loads(json.dumps(manifest))):
        loaded = load_experiment(raw, None)
        assert (loaded.batch_id, loaded.routes) == (batch, routes)
        assert len(loaded.slots) == len(manifest["cases"]) * len(manifest["arms"]) == len(spec.plan(stage)[2])
    assert worker.stage_batches() == {BATCHES[name]: name for name in spec.ALL_STAGES}
    assert len(set(BATCHES.values())) == len(BATCHES) == len(spec.ALL_STAGES) == 118
    assert spec.ALL_STAGES[:2] == spec.STAGES == ("price_check", "remainder")


@pytest.mark.parametrize("units_of,count,per_unit", [("price_check", 80, 40), ("remainder", 1520, 760)])
@pytest.mark.parametrize("pair,cap", [("qwen_deepseek", 3_000_000), ("kimi_mistral", 4_000_000),
                                      ("nemotron_flash", 1_000_000)])
def test_each_teacher_pair_runs_the_gap_read_units_once_per_model(units_of, count, per_unit, pair, cap):
    stage = f"{pair}_{units_of}"
    manifest, batch, slots = spec.plan(stage)
    gap, _, gap_slots = spec.plan(units_of)
    assert stage in spec.TEACHER_STAGES and batch == BATCHES[stage]
    # Same units in the same order, and the same settings, as the gap-read stage.
    assert spec.stage_units(stage) == spec.stage_units(units_of) and manifest["cases"] == gap["cases"]
    assert [row[2] for row in slots] == [row[2] for row in gap_slots] and len(slots) == count
    same = ("schema", "mode", "use", "terms_sha256", "payment_rule", "reward_rate_bps", "harness_commit",
            "cases_sha256", "engine_sha256", "settings")
    assert {key: manifest[key] for key in same} == {key: gap[key] for key in same}
    assert set(manifest) == set(gap) and manifest["use"] == "evaluation_only" and manifest["reward_rate_bps"] == 13000
    assert (manifest["experiment"], manifest["split"], manifest["stage"]) == (
        spec.TEACHER_EXPERIMENT, "open_teacher_ceiling_read", stage)
    assert spec.TEACHER_EXPERIMENT != spec.EXPERIMENT and gap["experiment"] == spec.EXPERIMENT
    # The reviewed ranked_campaign route, revision and cap of each model; nothing new.
    assert manifest["arms"] == [{"model": model, "revision": revision, "route": route, "repeats": 1,
                                 "budget_microusd": budget} for model, route, revision, budget in TEACHERS[pair]]
    for model, route, revision, budget in TEACHERS[pair]:
        assert (ranked_campaign.ALL_ROUTES[model], ranked_campaign.REVISIONS[model],
                ranked_campaign.CAPS_MICROUSD[model]) == (route, revision, budget)
    assert {arm["model"]: arm["route"] for arm in manifest["arms"]} in ranked_campaign.EVALUATION_ROUTE_SETS
    even, odd = (arm[0] for arm in TEACHERS[pair])
    assert [row[1] for row in slots] == list(range(count)) and {row[0] for row in slots} == {batch}
    # The price check's slots after its canary pair are capped at 0.15 USD each (owner approval of
    # 2026-12-11); every other slot keeps its model's ranked cap.
    capped = units_of == "price_check"
    assert all(row[3] == (even, odd)[row[1] % 2] and row[4] == 1
               and row[5] == (150_000 if capped and row[1] >= 2 else campaign.ROSTER_CAPS_MICROUSD[row[3]])
               for row in slots)
    total = cap + (count - 2) * 150_000 if capped else cap * per_unit
    assert sum(row[-1] for row in slots) == total and sum(row[-1] for row in slots[:2]) == cap


def test_the_six_teachers_cover_every_unit_once_and_leave_the_gap_read_alone():
    models = [arm[0] for pair in TEACHERS.values() for arm in pair]
    assert tuple(models) == campaign.ROSTER_MODELS[2:] and len(set(models)) == 6
    assert campaign.ROSTER_MODELS[:2] == campaign.MODELS == (SONNET, MINI)
    assert list(campaign.TEACHER_PAIRS) == list(TEACHERS)
    assert spec.TEACHER_STAGES == tuple(f"{pair}_{stage}" for stage in spec.STAGES for pair in TEACHERS)
    caps = {stage: sum(row[-1] for row in spec.plan(stage)[2]) for stage in spec.TEACHER_STAGES}
    price_check = [stage for stage in spec.TEACHER_STAGES if stage.endswith("_price_check")]
    assert sum(caps[stage] for stage in price_check) == 43_100_000 == 8_000_000 + 234 * 150_000
    assert sum(caps.values()) == 43_100_000 + 6_080_000_000 == 43_100_000 + 760 * 8_000_000
    assert sum(len(spec.plan(stage)[2]) for stage in price_check) == 240
    assert sum(len(spec.plan(stage)[2]) for stage in spec.TEACHER_STAGES) == 4800 == 800 * 6
    # The gap read keeps its arms, caps and totals.
    assert campaign.CAPS_MICROUSD == {SONNET: 3_890_000, MINI: 150_000}
    assert [sum(row[-1] for row in spec.plan(stage)[2]) for stage in spec.STAGES] == [161_600_000, 3_070_400_000]
    with pytest.raises(ValueError, match="unknown P-panel stage"):
        spec.plan("sonnet_mini_price_check")


@pytest.mark.parametrize("stage,count,cap", [("price_check", 80, 161_600_000), ("remainder", 1520, 3_070_400_000)])
def test_each_unit_runs_once_per_arm_within_the_stage_cap(stage, count, cap):
    manifest, batch, slots = spec.plan(stage)
    units = spec.stage_units(stage)
    assert (manifest["mode"], manifest["use"], manifest["harness_commit"]) == ("live", "evaluation_only",
                                                                               cases.HARNESS_COMMIT)
    assert [row[1] for row in slots] == list(range(count)) and {row[0] for row in slots} == {batch}
    assert sum(row[-1] for row in slots) == cap
    for index, unit in enumerate(units):
        sonnet, mini = slots[2 * index:2 * index + 2]
        assert sonnet[2] == mini[2] == cases.scenario_id(unit)
        assert (sonnet[3], mini[3], sonnet[5], mini[5]) == (SONNET, MINI, 3_890_000, 150_000)
    assert [case["unit"] for case in manifest["cases"]] == units


def test_stages_split_the_800_units_without_overlap():
    first, rest = spec.stage_units("price_check"), spec.stage_units("remainder")
    assert len(first) == 40 and not set(first) & set(rest)
    assert sorted(first + rest) == sorted(cases.units())
    assert [cases.parse_unit(unit)[0] for unit in first] == [panel for panel in cases.PANELS for _ in range(10)]


def test_plan_and_stage_units_return_isolated_copies_of_cached_rosters():
    first_manifest, first_batch, first_slots = spec.plan("price_check")
    first_units = spec.stage_units("price_check")
    first_manifest["cases"].clear()
    first_slots.clear()
    first_units.clear()

    second_manifest, second_batch, second_slots = spec.plan("price_check")
    second_units = spec.stage_units("price_check")
    assert second_batch == first_batch == BATCHES["price_check"]
    assert len(second_manifest["cases"]) == 40 and len(second_slots) == 80
    assert len(second_units) == 40


def test_teacher_stages_reuse_the_same_frozen_unit_order():
    gap = spec.stage_roster("price_check")
    teacher = spec.stage_roster("qwen_deepseek_price_check")
    assert gap.units is teacher.units
    assert gap.units == tuple(spec.stage_units("price_check"))
    assert gap.batch_id != teacher.batch_id


def test_load_and_report_use_the_frozen_roster_without_copying_a_public_plan(monkeypatch):
    raw = spec.plan("price_check")[0]

    def unexpected_plan(*args, **kwargs):
        raise AssertionError("already prepared the roster")

    monkeypatch.setattr(spec, "plan", unexpected_plan)
    loaded = spec.load(raw)
    raw["cases"][0]["unit"] = "caller-mutated"
    report = worker.report_jobs("root", [], {}, "price_check")
    assert len(report["rows"]) == 80 and report["rows"][0]["status"] == "not_run"
    assert report["rows"][0]["unit"] == loaded.raw["cases"][0]["unit"] != "caller-mutated"


def test_preview_uses_the_frozen_roster_without_materializing_the_manifest(monkeypatch):
    def unexpected_plan(*args, **kwargs):
        raise AssertionError("preview must use the prepared roster")

    monkeypatch.setattr(panel_script, "plan", unexpected_plan)
    receipt, summary = panel_script.preview("remainder", "canary")
    assert len(receipt["slots"]) == summary["selected_slots"] == 2
    assert summary["batch"] == BATCHES["remainder"]
    receipt["slots"][0][0] = "changed"
    assert preview("remainder", "canary")[0]["slots"][0][0] == BATCHES["remainder"]


@pytest.mark.parametrize("change", [
    lambda raw: raw["arms"][0].update(budget_microusd=7_770_000),
    lambda raw: raw.update(use="training"),
    lambda raw: raw["cases"].pop(),
    lambda raw: raw.update(stage="unknown"),
    lambda raw: raw["settings"].update(max_turns=65),
])
def test_a_changed_offer_is_refused(change):
    raw = spec.plan("price_check")[0]
    change(raw)
    with pytest.raises(ValueError):
        spec.load(raw)


def test_a_changed_case_manifest_is_refused(tmp_path, monkeypatch):
    changed = tmp_path / "p_panel_cases.json"
    changed.write_bytes(cases.CASES.read_bytes().replace(b"PH8-s40000000", b"PH8-s40000001", 1))
    monkeypatch.setattr(cases, "CASES", changed)
    cases.manifest.cache_clear()
    try:
        with pytest.raises(cases.PPanelError, match="pinned release"):
            cases.manifest()
    finally:
        monkeypatch.undo()
        cases.manifest.cache_clear()
    assert cases.manifest()["harness_commit"] == cases.HARNESS_COMMIT


def test_operator_preview_writes_native_receipt_once(tmp_path, capsys):
    canary, first = preview("price_check", "canary")
    remaining, later = preview("price_check", "remainder")
    everything, total = preview("price_check")
    assert canary["slots"] + remaining["slots"] == everything["slots"] == spec.plan("price_check")[2]
    assert (first["selected_slots"], later["selected_slots"], total["selected_slots"]) == (2, 78, 80)
    assert first["maximum_inference_microusd"] + later["maximum_inference_microusd"] == 161_600_000
    receipt_path = tmp_path / "private" / "canary.json"
    argv = ["plan", "--stage", "price_check", "--scope", "canary", "--receipt", str(receipt_path)]
    assert cli(argv) == 0
    output = json.loads(capsys.readouterr().out)
    raw = receipt_path.read_bytes()
    assert json.loads(raw) == canary and sha256(raw).hexdigest() == output["scope_sha256"] == first["scope_sha256"]
    with pytest.raises(ValueError, match="overwrite"):
        cli(argv)
    assert receipt_path.read_bytes() == raw


@pytest.mark.parametrize("pair,canary_cap,rest_cap", [
    ("qwen_deepseek", 3_000_000, 11_700_000), ("kimi_mistral", 4_000_000, 11_700_000),
    ("nemotron_flash", 1_000_000, 11_700_000)])
def test_operator_preview_names_each_teacher_receipt_after_its_own_experiment(pair, canary_cap, rest_cap):
    stage = f"{pair}_price_check"
    canary, first = preview(stage, "canary")
    remaining, later = preview(stage, "remainder")
    assert canary["slots"] + remaining["slots"] == spec.plan(stage)[2]
    assert (canary["scope"], remaining["scope"]) == (
        f"prospecting-open-teacher-ceiling-v1-{stage}-canary", f"prospecting-open-teacher-ceiling-v1-{stage}-remainder")
    assert (first["selected_slots"], later["selected_slots"]) == (2, 78)
    assert (first["maximum_inference_microusd"], later["maximum_inference_microusd"]) == (canary_cap, rest_cap)
    assert first["batch"] == later["batch"] == BATCHES[stage]
    # The gap-read receipts keep their names, so the digests migrations 910 and 922 admitted still match.
    assert preview("price_check", "canary")[0]["scope"] == "prospecting-component-gap-v1-price_check-canary"
    assert preview("price_check", "canary")[1]["scope_sha256"] == (
        "e854f9cfe545f5771b33282bed8bc152f7138b97a072152727c08e06c4b22e75")
    assert preview("remainder", "remainder")[1]["scope_sha256"] == (
        "ffd5386d91b1d7b7211584d34144f1fb3732d4a6c4a50fdf63fd35a7eb0d0497")


def test_operator_entry_point_routes_p_panel(capsys):
    from scripts.prepare_collection_experiment import main
    assert main(["p-panel", "plan", "--stage", "remainder"]) == 0
    assert json.loads(capsys.readouterr().out)["batch"] == BATCHES["remainder"]
    assert main(["p-panel", "plan", "--stage", "kimi_mistral_price_check", "--scope", "canary"]) == 0
    assert json.loads(capsys.readouterr().out)["batch"] == BATCHES["kimi_mistral_price_check"]


@pytest.mark.parametrize("stage", spec.ALL_STAGES)
def test_dataset_writer_refuses_p_panel_results_before_any_reads(tmp_path, stage):
    from lab_arena.collection_experiment_export import write_dataset
    with pytest.raises(ValueError, match="evaluation-only"):
        write_dataset(spec.load(spec.plan(stage)[0]), None, None, tmp_path, full_trajectories=True)


def _git(repo, *args):
    env = {**os.environ, "GIT_AUTHOR_NAME": "t", "GIT_AUTHOR_EMAIL": "t@example.invalid",
           "GIT_COMMITTER_NAME": "t", "GIT_COMMITTER_EMAIL": "t@example.invalid"}
    return subprocess.run(["git", "-C", str(repo), *args], check=True, capture_output=True, env=env).stdout


@pytest.mark.skipif(shutil.which("git") is None, reason="requires git")
def test_export_writes_exactly_the_pinned_blobs_and_refuses_any_difference(tmp_path, monkeypatch):
    repo = tmp_path / "poet"
    (repo / "harness" / "gtm-tasks").mkdir(parents=True)
    pinned = {"harness/gtm-tasks/world.py": b"VALUE = 1\n", "docs/charter.md": b"line one\nline two\n"}
    for rel, body in pinned.items():
        (repo / rel).parent.mkdir(parents=True, exist_ok=True)
        (repo / rel).write_bytes(body)
    (repo / "harness" / "gtm-tasks" / "unpinned.py").write_bytes(b"NOT = 'staged'\n")
    _git(repo, "init", "-q")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-m", "fixture")
    commit = _git(repo, "rev-parse", "HEAD").decode().strip()
    (repo / "docs" / "charter.md").write_bytes(b"edited after the commit\n")
    files = {rel: sha256(body).hexdigest() for rel, body in pinned.items()}
    monkeypatch.setattr(cases, "manifest", lambda protocol="v1": {"files": files})

    target = tmp_path / "tree"
    assert export_tree(repo, target, commit=commit) == target
    assert {p.relative_to(target).as_posix(): p.read_bytes() for p in target.rglob("*") if p.is_file()} == pinned
    (target / "harness" / "gtm-tasks" / "__pycache__").mkdir()
    (target / "harness" / "gtm-tasks" / "__pycache__" / "world.cpython-311.pyc").write_bytes(b"cached")
    with pytest.raises(ValueError, match="differs from the manifest"):
        worker.verify_tree(target)

    files["docs/charter.md"] = sha256(b"edited after the commit\n").hexdigest()
    with pytest.raises(ValueError, match="staged file hash differs: docs/charter.md"):
        export_tree(repo, tmp_path / "edited", commit=commit)
    files["docs/missing.md"] = files.pop("docs/charter.md")
    with pytest.raises(ValueError, match="lacks a pinned file: docs/missing.md"):
        export_tree(repo, tmp_path / "missing", commit=commit)
    with pytest.raises(ValueError, match="pinned commit"):
        export_tree(tmp_path / "not-a-checkout", tmp_path / "none", commit=commit)


def test_stage_refuses_an_unknown_batch_before_touching_the_directory(tmp_path):
    with pytest.raises(SystemExit):
        cli(["stage", "--batch", "pool-" + "0" * 64, "--directory", str(tmp_path / "offers")])
    assert not (tmp_path / "experiment-inputs").exists()


@pytest.mark.skipif(os.name != "posix" or not POET_CHECKOUT,
                    reason="set P_PANEL_TEST_POET_CHECKOUT to a Poet checkout holding the pinned commit")
def test_stage_installs_the_pinned_tree_and_schedules_the_pack(tmp_path):
    from scripts.run_locked_collection import _fundable_program
    offers = tmp_path / "paid" / "offers"
    offers.mkdir(parents=True)
    batch = BATCHES["price_check"]
    assert cli(["stage", "--batch", batch, "--directory", str(offers), "--poet-checkout", POET_CHECKOUT]) == 0
    assert cli(["stage", "--batch", batch, "--directory", str(offers)]) == 0
    assert json.loads((offers / (batch + ".json")).read_bytes()) == spec.plan("price_check")[0]
    assert worker.installed_root(tmp_path / "paid" / "experiment-inputs") == cases.harness_root(
        tmp_path / "paid" / "experiment-inputs")

    class Database:
        def rpc(self, name, args):
            assert name == "collection_pool_pack_state_v1" and args == {"p_batch": batch, "p_slots": 80}
            return "open"

    assert _fundable_program(offers, Database(), 2_000_000)


def _tiny_tree(tmp_path):
    root = tmp_path / "tree"
    files = {"harness/gtm-tasks/world.py": b"X = 1\n", "docs/charter.md": b"charter\n"}
    for rel, data in files.items():
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        (root / rel).write_bytes(data)
    return root, {rel: sha256(data).hexdigest() for rel, data in files.items()}


def test_the_engine_tree_check_refuses_links_and_unlisted_folders(tmp_path):
    from lab_arena import p_panel_engine as engine
    root, files = _tiny_tree(tmp_path)
    engine.verify_tree(str(root), files)
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "__init__.py").write_text("RAN = True\n")
    (root / "harness" / "gtm-tasks" / "run").symlink_to(outside, target_is_directory=True)
    with pytest.raises(engine.EngineError, match="link"):
        engine.verify_tree(str(root), files)
    (root / "harness" / "gtm-tasks" / "run").unlink()
    (root / "harness" / "gtm-tasks" / "run").mkdir()  # an empty folder can still be imported as a package
    with pytest.raises(engine.EngineError, match="differs from the manifest"):
        engine.verify_tree(str(root), files)


def test_the_engine_refuses_to_run_with_site_packages(tmp_path):
    import sys
    root, files = _tiny_tree(tmp_path)
    done = subprocess.run([sys.executable, "-I", "-B", str(cases.ENGINE), str(root)], capture_output=True,
                          text=True, input=json.dumps({"op": "openings", "units": [], "files": files}))
    assert done.returncode == 3 and "-I -S -B" in done.stdout
