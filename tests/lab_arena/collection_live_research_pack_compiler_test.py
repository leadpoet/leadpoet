"""Verify the licensed pack compiler accepts only inputs its worker can consume."""
from pathlib import Path
import time

import pytest

from lab_arena.collection_research_capture import REQUIRED_APPROVALS
from scripts.prepare_live_research_packs import compile_live_research_packs
from tests.lab_arena.collection_judge_test import PROMPT


def options(tmp_path):
    case = "research-0001"
    digest = "sha256:" + "a" * 64
    ref = dict(run_id="run-1", example_hash=digest, split="train",
               scorer_image_digest=digest, scorer_policy_hash=digest)
    return dict(
        research_index={case: ref}, prompt=PROMPT,
        registration_id="11111111-2222-3333-4444-555555555555",
        miner_hotkey="5GrwvaEF5zXb26Fz9rcQpDWS57CtERHpNehXCPcNoHGKutQY",
        owner_coldkey="5FHneW46xGXgs5mUiveU4sbTyGBzmstUspZC92UhjJM694ty",
        models=("qwen/qwen3.8-27b",), approvals=dict.fromkeys(REQUIRED_APPROVALS, digest),
        license_specs={case: {"icp_sha256": digest, "hosts": ["example.org"]}},
        expires_at=int(time.time()) + 3600, output_dir=tmp_path / "compiled",
    )


@pytest.mark.parametrize("change", [{"split": "test"}, {"example_hash": "bad"}])
def test_validate_entire_bound_index_before_writing_even_with_case_limit(tmp_path, change):
    args = options(tmp_path)
    args["research_index"]["research-0002"] = {**args["research_index"]["research-0001"], **change}
    with pytest.raises(ValueError):
        compile_live_research_packs(**args, max_cases=1)
    assert not args["output_dir"].exists()


def test_partial_remote_configuration_does_not_report_runnable_work(tmp_path):
    args = options(tmp_path)
    with pytest.raises(ValueError, match="relay"):
        compile_live_research_packs(**args, validator_rootfs=Path("/validator/rootfs"))
    assert not args["output_dir"].exists()


def test_each_relay_can_only_run_cases_for_its_configured_rootfs(tmp_path):
    args = options(tmp_path)
    args["research_index"]["research-0002"] = {
        **args["research_index"]["research-0001"],
        "scorer_image_digest": "sha256:" + "b" * 64,
    }
    relay = dict.fromkeys(
        ("gateway_runner_repo", "validator_runner_repo", "gateway_index_path", "gateway_prompt_path", "gateway_champion_repo", "gateway_poet_repo",
         "validator_champion_checkout", "validator_rootfs", "validator_dependencies", "validator_work_dir"),
        Path("/private/operator-fixture"),
    )
    with pytest.raises(ValueError, match="multiple frozen scorer images"):
        compile_live_research_packs(**args, **relay)
    assert not args["output_dir"].exists()


def test_independent_case_pins_tools_and_license_but_selects_signed_provider_grants(tmp_path):
    import json
    from lab_arena.collection_research_capture import INDEPENDENT_PAYERS, ResearchGrant
    from lab_arena import contracts

    args = options(tmp_path)
    with pytest.raises(ValueError, match="cannot pin"):
        compile_live_research_packs(**args, independent_payers=True)
    args.update(registration_id=None, miner_hotkey=None, owner_coldkey=None)
    results = compile_live_research_packs(**args, independent_payers=True)
    assert results
    for result in results:
        doc = json.loads(Path(result["grant_file"]).read_bytes())
        grant = ResearchGrant(doc, contracts.document_hash(doc))
        assert grant.independent and doc["payer_selection"] == INDEPENDENT_PAYERS
        assert doc["hosts"] and doc["approvals"] == args["approvals"]
        assert all(doc[field] is None for field in ("registration_id", "miner_hotkey", "owner_coldkey"))
