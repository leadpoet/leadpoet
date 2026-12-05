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
