"""Tests for the `pilot-wedge` SN71 schedule preset and hash-bound `live_gtm_research` pack compiler."""

from __future__ import annotations

from contextlib import contextmanager
import json
from pathlib import Path
import sys
import time
from types import SimpleNamespace

import pytest

from lab_arena import (
    collection_experiment as xp,
    collection_programs as v3,
    collection_research_capture as rc,
    collection_research_pool as rpool,
    contracts,
)
from scripts import (
    collection_program_schedule as schedule,
    freeze_sales_sandbox as freeze,
    prepare_collection_experiment as prepare_cli,
    prepare_live_research_packs as live_packs,
)
from scripts.collection_review import write_new
from tests.lab_arena.collection_judge_test import PROMPT


def _install_v3_and_v4_sources(monkeypatch):
    p9_base = v3.sandbox("P9")
    fake_split = {"schema": "collection.split.v1", "training": {}, "heldout": {}}
    split_hash = "sha256:" + freeze.digest(fake_split)
    patched_p9 = {**p9_base, "partition": split_hash}
    patched_p12 = {
        **p9_base,
        "family": "P12",
        "grader": "chain",
        "patterns": 36,
        "partition": split_hash,
    }
    catalog = {
        "P9": {"sha256:" + freeze.digest(patched_p9): patched_p9},
        "P12": {"sha256:" + freeze.digest(patched_p12): patched_p12},
    }
    monkeypatch.setattr(v3, "_builtins", lambda: catalog)

    from lab_arena import collection_v4

    fake_v4_mod = SimpleNamespace(
        tool_aliases=lambda fam, band: patched_p12["aliases"][v3.VARIANTS[band]]
    )
    monkeypatch.setitem(sys.modules, "gtm_chains_v4", fake_v4_mod)
    monkeypatch.setattr(collection_v4, "enable_chains", lambda builders, family: None)

    @contextmanager
    def fake_workflow_sources(champion, poet, *, corrections=False, builder_revision=None):
        producer = SimpleNamespace(
            source_revision=patched_p9["builder"],
            training_partition=lambda fam, seed=None: fake_split,
            sandbox_v3=SimpleNamespace(
                tool_aliases=lambda fam, band: patched_p9["aliases"][v3.VARIANTS[band]]
            ),
        )
        yield SimpleNamespace(source_revision="1" * 40), producer

    monkeypatch.setattr(schedule, "workflow_sources", fake_workflow_sources)


def test_pilot_wedge_skips_saturated_v3_base_while_covering_v4_chain_base(
    monkeypatch, tmp_path: Path
) -> None:
    _install_v3_and_v4_sources(monkeypatch)
    prompt_file = tmp_path / "prompt.json"
    write_new(prompt_file, PROMPT)
    offers_v3 = tmp_path / "offers_v3"
    inputs_v3 = tmp_path / "inputs_v3"

    rc_v3 = prepare_cli.main(
        [
            "prepare-v3",
            "pilot-wedge",
            "--family",
            "P9",
            "--ordinal-start",
            "400",
            "--ordinal-count",
            "25",
            "--prompt",
            str(prompt_file),
            "--directory",
            str(offers_v3),
            "--inputs",
            str(inputs_v3),
            "--champion-repo",
            str(tmp_path),
            "--poet-repo",
            str(tmp_path),
        ]
    )
    assert rc_v3 == 0
    v3_docs = [json.loads(p.read_text()) for p in sorted(offers_v3.glob("pool-*.json"))]
    assert len(v3_docs) == 8  # 1-case canary + 24-case body for each of C3 brief/review & C2 brief/review; zero base!
    v3_pairs = {(d["program"]["collection"], d["program"]["variant"]) for d in v3_docs}
    assert v3_pairs == {("C3", "brief"), ("C3", "review"), ("C2", "brief"), ("C2", "review")}
    for doc in v3_docs:
        v3.validate_program(doc)
        assert xp.load_experiment(doc, PROMPT)
        assert doc["program"]["variant"] in ("brief", "review")
        assert doc["followups"] == ["C4"]

    # Re-running against the same directory is idempotent (`skip_owned_cases=True`).
    rc_repeat = prepare_cli.main(
        [
            "prepare-v3",
            "pilot-wedge",
            "--family",
            "P9",
            "--ordinal-start",
            "400",
            "--ordinal-count",
            "25",
            "--prompt",
            str(prompt_file),
            "--directory",
            str(offers_v3),
            "--inputs",
            str(inputs_v3),
            "--champion-repo",
            str(tmp_path),
            "--poet-repo",
            str(tmp_path),
        ]
    )
    assert rc_repeat == 0

    # V4 `"chain"` family (`P12`) includes band-1 `base` for both `C3` and 8-repeat `C1`.
    offers_v4 = tmp_path / "offers_v4"
    inputs_v4 = tmp_path / "inputs_v4"
    rc_v4 = prepare_cli.main(
        [
            "prepare-v3",
            "pilot-wedge",
            "--family",
            "P12",
            "--ordinal-start",
            "400",
            "--ordinal-count",
            "25",
            "--prompt",
            str(prompt_file),
            "--directory",
            str(offers_v4),
            "--inputs",
            str(inputs_v4),
            "--champion-repo",
            str(tmp_path),
            "--poet-repo",
            str(tmp_path),
        ]
    )
    assert rc_v4 == 0
    v4_docs = [json.loads(p.read_text()) for p in sorted(offers_v4.glob("pool-*.json"))]
    assert len(v4_docs) == 12  # 1-case canary + 24-case body for C3 (base, brief, review) + C1 (base) + C2 (brief, review)
    for doc in v4_docs:
        v3.validate_program(doc)
        assert xp.load_experiment(doc, PROMPT)
    v4_collections = {(d["program"]["collection"], d["program"]["variant"]) for d in v4_docs}
    assert ("C1", "base") in v4_collections
    assert ("C3", "base") in v4_collections
    assert ("C2", "review") in v4_collections


def test_prepare_live_research_packs_binds_pack_grant_env_and_relay(
    monkeypatch, tmp_path: Path
) -> None:
    scenario_id = "research-0123456789abcdef0123"
    scorer_digest = "sha256:" + "a" * 64
    research_index = {
        scenario_id: {
            "run_id": "run_train_1",
            "split": "train",
            "example_hash": "sha256:" + "b" * 64,
            "scorer_image_digest": scorer_digest,
            "scorer_policy_hash": "sha256:" + "c" * 64,
        }
    }
    approvals = {k: "sha256:" + str(idx + 1) * 64 for idx, k in enumerate(sorted(rc.REQUIRED_APPROVALS))}
    license_specs = {
        scenario_id: {
            "icp_sha256": "sha256:" + "d" * 64,
            "hosts": ["acme.com", "careers.acme.com"],
            "deepline_requests": ["sha256:" + "e" * 64],
        }
    }

    idx_path = tmp_path / "research-index.json"
    prompt_path = tmp_path / "prompt.json"
    approvals_path = tmp_path / "approvals.json"
    lic_path = tmp_path / "licenses.json"
    base_env_path = tmp_path / "gateway.env"
    out_dir = tmp_path / "compiled"

    write_new(idx_path, research_index)
    write_new(prompt_path, PROMPT)
    write_new(approvals_path, approvals)
    write_new(lic_path, license_specs)
    base_env_path.write_text(
        "LAB_ARENA_CHAIN_ENDPOINT=wss://entrypoint-finney.opentensor.ai:443\n"
        "IGNORED_NON_ARENA_SECRET=must_not_copy\n"
    )
    base_env_path.chmod(0o600)

    reg_id = "11111111-2222-3333-4444-555555555555"
    miner_hk = "5GrwvaEF5zXb26Fz9rcQpDWS57CtERHpNehXCPcNoHGKutQY"
    owner_ck = "5FHneW46xGXgs5mUiveU4sbTyGBzmstUspZC92UhjJM694ty"
    future_exp = int(time.time()) + 7200

    rc_cli = prepare_cli.main(
        [
            "prepare-live-research",
            "--research-index",
            str(idx_path),
            "--prompt",
            str(prompt_path),
            "--registration-id",
            reg_id,
            "--miner-hotkey",
            miner_hk,
            "--owner-coldkey",
            owner_ck,
            "--approvals-file",
            str(approvals_path),
            "--license-spec",
            str(lic_path),
            "--expires-at",
            str(future_exp),
            "--model",
            "deepseek/deepseek-v4.1-flash-1017",
            "--model",
            "qwen/qwen3.8-27b",
            "--gateway-base-env-file",
            str(base_env_path),
            "--gateway-runner-repo", "/srv/sn71-gateway",
            "--validator-runner-repo", "/srv/sn71-validator",
            "--gateway-index-path",
            str(idx_path),
            "--gateway-prompt-path",
            str(prompt_path),
            "--gateway-champion-repo",
            "/srv/champion",
            "--gateway-poet-repo",
            "/srv/poet",
            "--validator-champion-checkout",
            "/srv/val/champion",
            "--validator-rootfs",
            "/srv/val/rootfs",
            "--validator-dependencies",
            "/srv/val/deps",
            "--validator-work-dir",
            "/srv/val/work",
            "--output-dir",
            str(out_dir),
        ]
    )
    assert rc_cli == 0

    pack_files = sorted((out_dir / "packs").glob("pool-*.json"))
    assert len(pack_files) == 2
    for pf in pack_files:
        raw_pack = json.loads(pf.read_text())
        spec = rpool.load_research_pack(raw_pack, PROMPT)
        assert spec.batch_id == pf.stem

        grant_file = out_dir / "grants" / f"{spec.batch_id}.grant.json"
        env_file = out_dir / "env" / f"{spec.batch_id}.env.json"
        relay_file = out_dir / "relay" / f"{spec.batch_id}.commands.json"

        env_doc = json.loads(env_file.read_text())
        assert "IGNORED_NON_ARENA_SECRET" not in env_doc
        assert set(env_doc) == {
            "LAB_ARENA_COLLECTION_MODE", "LAB_ARENA_COLLECTION_RESEARCH_GRANT_FILE",
            "LAB_ARENA_COLLECTION_RESEARCH_GRANT_SHA256",
        }

        # Verify `load_scoped_environment` + `ResearchGrant.deployed()` round-trip cleanly!
        monkeypatch.setenv("LAB_ARENA_COLLECTION_RESEARCH_GRANT_FILE", str(grant_file))
        monkeypatch.setenv(
            "LAB_ARENA_COLLECTION_RESEARCH_GRANT_SHA256",
            env_doc["LAB_ARENA_COLLECTION_RESEARCH_GRANT_SHA256"],
        )
        deployed_grant = rc.ResearchGrant.deployed()
        assert deployed_grant.document["batch_id"] == spec.batch_id
        assert contracts.document_hash(deployed_grant.document) == deployed_grant.sha256

        cmds = json.loads(relay_file.read_text())
        assert set(cmds) == {"gateway", "validator"}
        assert cmds["gateway"][:3] == ["env", "-C", "/srv/sn71-gateway"]
        assert cmds["validator"][:3] == ["env", "-C", "/srv/sn71-validator"]
        assert scorer_digest in cmds["validator"]
        assert cmds["gateway"][cmds["gateway"].index("--environment-file") + 1] == str(base_env_path)
        assert all(f"{k}={v}" in cmds["gateway"] for k, v in env_doc.items())

    # Reject non-train split entries in research_index
    bad_index = {scenario_id: {**research_index[scenario_id], "split": "test"}}
    with pytest.raises(ValueError, match="unbound research reference"):
        live_packs.compile_live_research_packs(
            research_index=bad_index,
            prompt=PROMPT,
            registration_id=reg_id,
            miner_hotkey=miner_hk,
            owner_coldkey=owner_ck,
            models=("deepseek/deepseek-v4.1-flash-1017",),
            approvals=approvals,
            license_specs=license_specs,
            expires_at=future_exp,
            output_dir=tmp_path / "bad_out",
        )
