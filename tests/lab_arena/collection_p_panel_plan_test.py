"""Frozen identity, slots, caps and staging of the P-panel component gap read."""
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
from lab_arena.ranked_campaign import MINI, SONNET
from scripts.collection_p_panel import cli, export_tree, preview

BATCHES = {
    "price_check": "pool-959c74246bae25664e7bd492daa512059339e1fed3fc6c563a5d3f70114fb721",
    "remainder": "pool-04db66531b1318264cea04c6e40f14500b43436efb488b12d224803a1511397b",
}
POET_CHECKOUT = os.environ.get("P_PANEL_TEST_POET_CHECKOUT")


@pytest.mark.parametrize("stage", spec.STAGES)
def test_every_stage_offer_still_loads_under_its_frozen_id(stage):
    from lab_arena.collection_experiment import load_experiment
    manifest, batch, _ = spec.plan(stage)
    assert batch == spec.batch_id(stage) == BATCHES[stage]
    for raw in (manifest, json.loads(json.dumps(manifest))):
        loaded = load_experiment(raw, None)
        assert (loaded.batch_id, loaded.routes) == (batch, campaign.ROUTES)
        assert len(loaded.slots) == len(manifest["cases"]) * 2
    assert worker.stage_batches() == {BATCHES[name]: name for name in spec.STAGES}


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


def test_operator_entry_point_routes_p_panel(capsys):
    from scripts.prepare_collection_experiment import main
    assert main(["p-panel", "plan", "--stage", "remainder"]) == 0
    assert json.loads(capsys.readouterr().out)["batch"] == BATCHES["remainder"]


@pytest.mark.parametrize("stage", spec.STAGES)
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
    monkeypatch.setattr(cases, "manifest", lambda: {"files": files})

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
