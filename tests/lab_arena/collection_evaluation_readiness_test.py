"""Serving release and lock regressions for the native base-skill launch."""
import io
import json
import sys
from unittest.mock import MagicMock

import pytest

from lab_arena.collection_base_skills import FRAGMENT_ROSTERS, Roster
from scripts import collection_evaluation_readiness as readiness


ROSTER = FRAGMENT_ROSTERS[0]
BASE = ROSTER.batch_id()


def test_actual_api_resolver_must_match_every_wire(monkeypatch):
    from pathlib import Path

    monkeypatch.setattr(readiness, "PYTHON", sys.executable)
    expected = [[BASE, ROSTER.scenario_for(i), ROSTER.MODEL, h, ROSTER.schema_for(i)]
                for i, h in enumerate(ROSTER.slot_hashes())]
    checkout = Path(__file__).resolve().parents[2]
    readiness._check_api(checkout, expected)
    for k in range(5):
        changed = [r[:] for r in expected]
        changed[-1][k] = "0" * 64
        with pytest.raises(ValueError, match="Active Arena API"):
            readiness._check_api(checkout, changed)


def test_probe_rejects_code_resolved_outside_the_release(tmp_path, monkeypatch):
    from scripts import collection_scorecard as operator

    monkeypatch.setattr(readiness, "PYTHON", sys.executable)
    monkeypatch.setattr(operator, "_COLLECTION", tmp_path)
    watcher = tmp_path / "watch-runner"
    watcher.mkdir()
    # Reproduce an editable installation supplying the right code from the
    # wrong directory, even under python -I.
    package = tmp_path / "other-release" / "lab_arena"
    package.mkdir(parents=True)
    (package / "__init__.py").touch()
    (package / "collection_experiment.py").write_text(
        "from types import SimpleNamespace\n"
        f"def load_experiment(*a): return SimpleNamespace(batch_id={BASE!r})\n")
    (package / "collection_base_skills.py").write_text("ROSTERS = []\n")
    (package / "collection_vault.py").write_text(
        "from types import SimpleNamespace\n"
        f"def _base_skill_request(*a): return SimpleNamespace(batch_id=lambda: {BASE!r}), ('s', 'schema')\n")
    (watcher / "lab_arena").symlink_to(package, target_is_directory=True)
    with pytest.raises(ValueError, match="Active Arena API"):
        readiness._check_api(watcher, [[BASE, "s", ROSTER.MODEL, ROSTER.hashes[0], "schema"]])
    with pytest.raises(ValueError, match="watch-runner"):
        operator._check_export_reader(tmp_path / "pilot/paid/offers", ROSTER.manifest(), BASE)


def test_running_api_that_predates_the_pack_blocks_stage(tmp_path, monkeypatch):
    from scripts import collection_scorecard as operator

    offers = tmp_path / "pilot/paid/offers"
    offers.mkdir(parents=True)
    for name in ("gateway-restart.lock", "watch-runtime-deployment.lock"):
        (tmp_path / name).touch()
    for module in (operator, readiness):
        monkeypatch.setattr(module, "_COLLECTION", tmp_path)
    monkeypatch.setattr(readiness, "CONFIG", tmp_path)
    monkeypatch.setattr(readiness, "_check_export_reader", lambda *args: None)
    monkeypatch.setattr(Roster, "installed", lambda *args: None)
    monkeypatch.setattr(readiness, "_live_release", lambda: (tmp_path, "a"*40))
    monkeypatch.setattr(readiness, "PYTHON", sys.executable)
    # This archive cannot import the roster, even if the launcher's PYTHONPATH can.
    with pytest.raises(ValueError, match="Active Arena API"):
        operator.cli(["stage", "--batch", BASE, "--directory", str(offers),
                      "--inputs", str(tmp_path)], roster=ROSTER)
    assert not (offers / (BASE + ".json")).exists()


def test_deployment_locks_are_held_across_operator_work(monkeypatch, tmp_path):
    import fcntl

    monkeypatch.setattr(readiness, "CONFIG", tmp_path)
    monkeypatch.setattr(readiness, "_COLLECTION", tmp_path)
    monkeypatch.setattr(readiness, "probe_local", lambda *a, **kw: {"ok": True})
    paths = [tmp_path / name for name in ("gateway-restart.lock", "watch-runtime-deployment.lock")]
    for path in paths:
        path.touch()
    with readiness.host_guard([BASE]) as proof:
        assert proof["ok"]
        for path in paths:
            with path.open("rb") as f, pytest.raises(BlockingIOError):
                fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
    for path in paths:
        with path.open("rb") as f:
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)


@pytest.mark.parametrize("busy", [0, 1])
def test_deployment_busy_does_not_block_or_keep_the_other_lock(tmp_path, monkeypatch, busy):
    import fcntl

    monkeypatch.setattr(readiness, "CONFIG", tmp_path)
    monkeypatch.setattr(readiness, "_COLLECTION", tmp_path)
    paths = [tmp_path / name for name in ("gateway-restart.lock", "watch-runtime-deployment.lock")]
    for path in paths:
        path.touch()
    # Fail immediately if a regression would block this test on our own exclusive lock.
    flock = fcntl.flock

    def nonblocking(handle, flags):
        assert flags & fcntl.LOCK_NB
        return flock(handle, flags)

    monkeypatch.setattr(fcntl, "flock", nonblocking)
    with paths[busy].open("rb") as owner:
        flock(owner, fcntl.LOCK_EX | fcntl.LOCK_NB)
        with pytest.raises(readiness.DeploymentInProgress), readiness.host_guard([BASE]):
            pytest.fail("probe ran during deployment")
        with paths[1 - busy].open("rb") as other:
            flock(other, fcntl.LOCK_EX | fcntl.LOCK_NB)


@pytest.mark.parametrize("mode", ["ready", "lost", "wrong", "wrong-digest", "busy"])
def test_ssh_guard_rechecks_and_closes_even_on_bad_evidence(monkeypatch, mode):
    start = MagicMock()
    process = start.return_value.__enter__.return_value
    monkeypatch.setattr(readiness.subprocess, "Popen", start)
    from lab_arena.ranked_campaign import digest

    expected = digest(readiness._wires([ROSTER]))
    proof = dict(batches=[BASE] if mode != "wrong" else [], release="a"*40,
                 wires_sha256="b"*64 if mode == "wrong-digest" else expected)
    if mode == "busy":
        proof = {"status": "deployment_in_progress"}
    process.stdout = io.StringIO(json.dumps(proof) + "\n" + ("pong\n" if mode == "ready" else ""))

    def launch():
        with readiness.ready_batches([BASE]) as check:
            assert check() == proof
            process.stdin.close.assert_not_called()

    if mode == "ready":
        launch()
    elif mode == "busy":
        with pytest.raises(readiness.DeploymentInProgress):
            launch()
    else:
        with pytest.raises(ValueError):
            launch()
    process.stdin.close.assert_called_once()
    argv = start.call_args.args[0]
    assert "BatchMode=yes" in argv and "-m scripts.collection_evaluation_readiness " + BASE in argv[-1]
    assert " -c " not in argv[-1]
