from hashlib import sha256
import json
import os
from pathlib import Path

import pytest

from scripts.collection_ranked_prospecting import cli, plan, preview


def test_approved_priority_scopes_are_disjoint_and_cover_the_same_campaigns():
    manifest, batch, all_slots = plan()
    canary, first = preview("canary")
    remaining, later = preview("remainder")
    assert canary["slots"] + remaining["slots"] == all_slots
    assert {r[0] for r in all_slots} == {batch}
    assert [r[1] for r in all_slots] == list(range(72))
    assert (first["selected_slots"], later["selected_slots"]) == (2, 70)
    assert first["maximum_inference_microusd"] == 11_660_000
    assert later["maximum_inference_microusd"] == 408_100_000
    assert first["maximum_inference_microusd"] + later["maximum_inference_microusd"] == 419_760_000
    assert manifest["use"] == "evaluation_only" and manifest["split"] == "development"
    assert len({r["market"] for r in manifest["cases"]}) == 14
    for i in range(36):
        a, b = all_slots[2*i:2*i+2]
        assert a[2] == b[2] == f"RP-s{i+1}"
        assert [a[3], b[3]] == ["anthropic/claude-sonnet-5.5", "anthropic/claude-opus-5.5"]
        assert a[4] == b[4] == 1


@pytest.mark.parametrize(
    "kwargs, models, seconds",
    [
        ({"sonnet_kimi_recovery": True},
         ["moonshotai/kimi-k3.1-pro", "anthropic/claude-sonnet-5.5"], 2400),
        ({"small_nemotron_recovery": True},
         ["thinkingmachines/inkling-2-small", "nvidia/nemotron-3.5-super-vl"], 2400),
    ],
)
def test_ranked_recovery_rosters_are_versioned_and_round_trip(kwargs, models, seconds):
    from lab_arena import collection_ranked_spec as spec

    manifest, batch, slots = spec.plan(**kwargs)
    assert batch not in {spec.batch_id(), spec.batch_id(sol_sonnet=True), spec.batch_id(kimi_flash=True)}
    assert manifest["settings"]["seconds_per_campaign"] == seconds
    assert [arm["model"] for arm in manifest["arms"]] == models
    if kwargs.get("sonnet_kimi_recovery"):
        assert manifest["settings"]["cohort"] == "ranked_sonnet_kimi_recovery_v2"
        assert batch == "pool-c19195adda52fb71b1750193e0eead358c99bf2e0b730ff6aab415a9fec1d16e"
        assert spec.load(manifest).routes[models[0]] == "fireworks"
        old, original, _ = spec.plan(**kwargs, cohort="ranked_sonnet_kimi_recovery_v1")
        assert original == "pool-cb959e5e53354895fe17245e42483d9a609f3e0289da4c82eead5db3f38b707c"
        assert spec.load(old).routes[models[0]] == "deepinfra/bf16"
    else:
        assert manifest["settings"]["cohort"] == "small_nemotron_v4"
    assert len(slots) == 72
    assert spec.load(manifest).batch_id == batch


def test_operator_preview_writes_native_receipt_once(tmp_path, capsys):
    receipt_path = tmp_path / "private" / "canary.json"
    argv = ["plan", "--scope", "canary", "--receipt", str(receipt_path)]
    assert cli(argv) == 0
    output = json.loads(capsys.readouterr().out)
    raw = receipt_path.read_bytes()
    assert raw.endswith(b"\n")
    assert json.loads(raw) == preview("canary")[0]
    assert sha256(raw).hexdigest() == output["scope_sha256"]
    with pytest.raises(ValueError, match="overwrite"):
        cli(argv)
    assert receipt_path.read_bytes() == raw


def test_public_action_receipts_change_only_the_response_policy_and_batch():
    from lab_arena.collection_ranked_spec import PUBLIC_ACTION_POLICY, load
    original, first, slots = plan()
    revised, second, new_slots = plan(public_actions=True)
    assert first == "pool-cdee88411edaf34cfb9253409c5296d564935aeaf0d4bd493682514521a6c8aa"
    assert load(revised).batch_id == second != first
    assert [row[1:] for row in slots] == [row[1:] for row in new_slots]
    assert revised["settings"].pop("response_policy") == PUBLIC_ACTION_POLICY
    assert revised == original
    for scope in ("canary", "remainder"):
        old, earlier = preview(scope)
        new, later = preview(scope, public_actions=True)
        assert (old["scope"], earlier["scope_sha256"]) != (new["scope"], later["scope_sha256"])
        assert earlier["maximum_inference_microusd"] == later["maximum_inference_microusd"]


@pytest.mark.parametrize("public_actions", [False, True])
def test_dataset_writer_refuses_ranked_results_before_any_reads(tmp_path, public_actions):
    from lab_arena.collection_ranked_spec import load
    from lab_arena.collection_experiment_export import write_dataset
    with pytest.raises(ValueError, match="evaluation-only"):
        write_dataset(load(plan(public_actions=public_actions)[0]), None, None, tmp_path, full_trajectories=True)


@pytest.mark.skipif(os.name != "posix" or not os.getenv("LEADPOET_RANKED_HARNESS"),
                    reason="requires the pinned fixture checkout on a Linux worker")
@pytest.mark.parametrize("public_actions", [False, True])
def test_stage_verifies_all_cases_and_schedules_pack_through_the_existing_selector(tmp_path, public_actions):
    from lab_arena import ranked_cases
    from scripts.run_locked_collection import _fundable_program
    fixture = Path(os.environ["LEADPOET_RANKED_HARNESS"]).resolve()
    install = tmp_path / "experiment-inputs" / "ranked-prospecting"
    install.mkdir(parents=True)
    (install / ranked_cases.HARNESS_COMMIT).symlink_to(fixture.parents[1], target_is_directory=True)
    offers = tmp_path / "offers"
    manifest, batch, _ = plan(public_actions=public_actions)
    args = ["stage", "--batch", batch, "--directory", str(offers)]
    if public_actions:
        args.append("--public-actions")
    for _ in range(2):
        assert cli(args) == 0
    assert json.loads((offers / (batch + ".json")).read_bytes()) == manifest

    class Database:
        def rpc(self, name, args):
            assert name == "collection_pool_pack_state_v1" and args == {"p_batch": batch, "p_slots": 72}
            return "open"

    assert _fundable_program(offers, Database(), 7_770_000)


@pytest.mark.parametrize("kwargs,batch", [
    ({}, "pool-cdee88411edaf34cfb9253409c5296d564935aeaf0d4bd493682514521a6c8aa"),
    ({"public_actions": True}, "pool-278d246327e615b545d1c6c16f5999784e8d1f44db49e6227adaabfb33668afd"),
    # The December 5 bounded canary carries both the bounded prompt and the public response policy.
    ({"bounded_actions": True}, "pool-50a22ff5f7bd980be308923e983292e7966f47c076e73233894e2bc20ad6edf4"),
    ({"gate0": True, "cohort": "gate0_mini_sol_v1"}, "pool-09d8abb1e7b7b63d53acc95b7c56e10da53e1ab836547923ce038114fcf16611"),
    ({"gate0": True, "cohort": "gate0_mini_sol_v2"}, "pool-c248c10dfb5d95b2232f672659bf8009fe590a202bc3c36956e7e00ef289349d"),
    ({"gate0": True, "cohort": "gate0_mini_sol_v3"}, "pool-0bc9f3454afd94cfd87f0c9451588c574898ed5d46446e1d7cda6a1bcd688d48"),
    ({"gate0": True, "cohort": "gate0_mini_sol_v4"}, "pool-79ede39b650e8d3d7eab18a9fdadaaf788b14c35216ad916f644afda44724234"),
    ({"gate0": True}, "pool-85db70d1bfb3bc982993dd1b2d851f0e3f3d3aa61cfc5ae8102c62ad09d6dfe8"),
    ({"sol_sonnet": True}, "pool-0fe37a6f2608c07ed25a9c32ac9ba286ef9566d183cf5f78c9c15ae7b9f72c43"),
    ({"submit_checks": True, "cohort": "mini_submit_checks_v1"}, "pool-8885bb585508c15cb30333027e7022b7271baa064125f70a5c9e9b939b465f2f"),
    ({"submit_checks": True, "cohort": "mini_submit_checks_v2"}, "pool-a0599b154360bbcf83801e5e77724d8f91f4850a85cd1576b55e0ed1d3e57945"),
    ({"submit_checks": True}, "pool-0a56f3dab21db42cf5e9e5cee26980dd7d75daad8ab895d3dc8565201cb84ca3"),
    ({"open27b": True}, "pool-7372ef85eb63447f9eb9193557de089e45615dd7d56e4a71c4847b36f8a20333"),
    ({"qwen_sol": True}, "pool-945962594a38a22e6f8bb255d00cf42c62aaa1ac9d5ac011d973b638639f8d2d"),
    ({"mini_qwen": True, "cohort": "mini_qwen_v1"}, "pool-7531b48ce0e6e73e21aede6fcadbb7cc767ef90c2f1cb7ee9fcc51847e0883f5"),
    ({"mini_qwen": True, "cohort": "mini_qwen_v2"}, "pool-ea99822650e3a11c8d2b7ed44a0d2194cfba2f0ed9218cc5401141b62d1eb33e"),
    ({"mini_qwen": True, "cohort": "mini_qwen_v3"}, "pool-f24367a961d0d8bfd796cd3f9658bfdcffba0855432740cb210bb21b5535b7c8"),
    ({"mini_qwen": True, "cohort": "mini_qwen_v4"}, "pool-eecc3652f1b9e6b13dcae3d9621c7c5c98cd6ebd1588d52e7dba8eb8f2f2400c"),
    ({"mini_qwen": True}, "pool-9adfd9ff37eb61ce071251137d1c0459d8759b12589e1c047158c447c35f9e13"),
    ({"kimi_flash": True, "cohort": "kimi_flash_v1"}, "pool-3a70221c43c6f17afa3409fd67438262dd52dba628846e25ea517713f6f033ee"),
    ({"kimi_flash": True, "cohort": "kimi_flash_v2"}, "pool-2219de1e8ef1b6d279011be9a3ca41c3cba020079969443bab322f97f93c6748"),
    ({"kimi_flash": True}, "pool-ade865f1c0c30f5375f96c41224b114085a360d08485cd562f6f0258de3dcc04"),
    ({"small_nemotron": True, "cohort": "small_nemotron_v1"}, "pool-d236d347d9037313586578a6f3d121e2665befb4ab740775bbf8d56def1bb20a"),
    ({"small_nemotron": True, "cohort": "small_nemotron_v2"}, "pool-8756a21a912daebcff87061d1a5bf66b85c225e7157a990d9be9f6c76959246e"),
    ({"small_nemotron": True}, "pool-7d5a00261af76a0f2d5fc9d7e9ba6770a9c0d10e5d8ec8d3fc0e144504e98c26"),
    ({"mini_luna": True}, "pool-88a760d9767a3c4bdfa138934bb45a0686033b40476d3d3ef08ea9c362b8843c"),
    ({"qwen_submit_checks": True}, "pool-c9a95baecf6bafb4073e73ae5e41685f9d577ccc21c8d1b34f819abfeeeee411"),
])
def test_every_production_ranked_offer_still_loads_under_its_frozen_id(kwargs, batch):
    # The exporter and follow-up staging load every offer on the gateway. One offer that
    # no longer loads stops all publication, so each published ID must keep loading.
    from lab_arena import collection_ranked_spec as spec

    manifest, planned, _ = spec.plan(**kwargs)
    assert planned == batch
    assert spec.load(manifest).batch_id == batch
    assert spec.load(json.loads(json.dumps(manifest))).batch_id == batch
