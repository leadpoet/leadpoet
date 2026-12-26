"""Serving release and lock regressions for the native base-skill launch."""
import io
import json
import sys
from unittest.mock import MagicMock

import pytest

from lab_arena import ranked_campaign
from lab_arena.collection_base_skills import APPROVAL_ROSTERS, FRAGMENT_ROSTERS, Roster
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
    monkeypatch.setattr(readiness, "_check_export_readers", lambda *args: None)
    monkeypatch.setattr(Roster, "installed", lambda r, _: [{"request": {"max_tokens": r.MAX_TOKENS}}] * r.COUNT)
    monkeypatch.setattr(readiness, "_live_release", lambda: (tmp_path, "a"*40))
    monkeypatch.setattr(readiness, "PYTHON", sys.executable)
    # This archive cannot import the roster, even if the launcher's PYTHONPATH can.
    with pytest.raises(ValueError, match="Active Arena API"):
        operator.cli(["stage", "--batch", BASE, "--directory", str(offers),
                      "--inputs", str(tmp_path)], roster=ROSTER)
    assert not (offers / (BASE + ".json")).exists()


@pytest.mark.parametrize("staged", [False, True])
@pytest.mark.parametrize("arm,wire_limit", [("A134", 2245), ("A256", 2144)])
def test_full_request_must_fit_before_staging_or_selection(monkeypatch, tmp_path, staged, arm, wire_limit):
    # Hand-calculated from the registered rates, output limit, and 16 tokens of overhead.
    # Mini rounds up to exactly 5,000 at 2,245 bytes. Sol costs 100,800 at 2,144 bytes.
    roster = next(r for r in APPROVAL_ROSTERS if r.arm == arm)
    batch = roster.batch_id()
    monkeypatch.setattr(readiness, "OFFERS", tmp_path)
    (tmp_path / (batch + ".json")).write_text(json.dumps(roster.manifest()))
    monkeypatch.setattr(readiness, "_check_export_readers", lambda *args: None)
    monkeypatch.setattr(readiness, "_live_release", lambda: (tmp_path, "a" * 40))
    monkeypatch.setattr(readiness, "_check_api", lambda *args: None)
    body = dict(model=roster.MODEL, max_tokens=roster.MAX_TOKENS, usage={"include": True},
                provider=ranked_campaign.provider_policy(roster.MODEL),
                messages=[{"role": "user", "content": "é"}])
    body["messages"][0]["content"] += "x" * (wire_limit - len(ranked_campaign.wire_bytes(body)))
    rows = [{"request": body}] * roster.COUNT
    monkeypatch.setattr(Roster, "installed", lambda *_: rows)
    proof = readiness.probe_local([batch], staged=staged)
    assert proof["batches"] == [batch] and proof["reservations_checked"] == roster.COUNT
    # A single additional byte in the last slot invalidates the batch. Do not disclose the body.
    longer = dict(body["messages"][0], content=body["messages"][0]["content"] + "x")
    rows[-1] = {"request": dict(body, messages=[longer])}
    with pytest.raises(ValueError, match="reservation exceeds") as exc:
        readiness.probe_local([batch], staged=staged)
    assert "é" not in str(exc.value)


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


@pytest.mark.parametrize("mode", ["ready", "lost", "wrong", "wrong-digest", "busy", "old", "partial"])
def test_ssh_guard_rechecks_and_closes_even_on_bad_evidence(monkeypatch, mode):
    start = MagicMock()
    process = start.return_value.__enter__.return_value
    monkeypatch.setattr(readiness.subprocess, "Popen", start)
    from lab_arena.ranked_campaign import digest

    expected = digest(readiness._wires([ROSTER]))
    proof = dict(batches=[BASE] if mode != "wrong" else [], release="a"*40,
                 wires_sha256="b"*64 if mode == "wrong-digest" else expected)
    if mode != "old":
        proof["reservations_checked"] = ROSTER.COUNT - (mode == "partial")
    if mode == "busy":
        proof = {"status": "deployment_in_progress"}
    process.stdout = io.StringIO(json.dumps(proof) + "\n" + ("" if mode == "lost" else "pong\n"))
    process.wait.return_value = 255  # Any output, including a bad proof, prevents a reconnect.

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
    assert start.call_count == 1
    argv = start.call_args.args[0]
    assert "BatchMode=yes" in argv and "-m scripts.collection_evaluation_readiness " + BASE in argv[-1]
    assert " -c " not in argv[-1]


@pytest.mark.parametrize("second", ["valid", "empty", "wrong"])
def test_reconnect_once_only_before_the_first_guard(monkeypatch, second):
    first, retry = MagicMock(), MagicMock()
    first.__enter__.return_value = first
    retry.__enter__.return_value = retry
    first.stdout = io.StringIO("")
    first.wait.return_value = retry.wait.return_value = 255
    proof = dict(batches=[BASE], release="a" * 40, reservations_checked=ROSTER.COUNT,
                 wires_sha256=ranked_campaign.digest(readiness._wires([ROSTER])))
    if second == "wrong":
        proof["reservations_checked"] -= 1
    retry.stdout = io.StringIO("" if second == "empty" else json.dumps(proof) + "\npong\npong\n")
    start = MagicMock(side_effect=[first, retry])
    monkeypatch.setattr(readiness.subprocess, "Popen", start)
    if second == "valid":
        with readiness.ready_batches([BASE]) as check:
            first.__exit__.assert_called_once()
            first.stdin.write.assert_not_called()
            assert check() == check() == proof
            assert retry.stdin.write.call_count == 2
    else:
        with pytest.raises(ValueError):
            with readiness.ready_batches([BASE]):
                pytest.fail("invalid replacement guard")
    assert start.call_count == 2 and start.call_args_list[0] == start.call_args_list[1]
    first.wait.assert_called_once_with(timeout=5)
    retry.__exit__.assert_called_once()


@pytest.mark.parametrize("line,code", [("", 0), ("", 1), ("", -9), ("", None), ("\n", 255),
                                       ("  ", 255), ("{", 255), ("timeout", 255), ("uncertain", 255)])
def test_ssh_requires_confirmed_transport_exit_and_zero_bytes(monkeypatch, line, code):
    start = MagicMock()
    process = start.return_value.__enter__.return_value
    process.stdout = io.StringIO("" if line == "uncertain" else line)
    process.wait.return_value = code
    if line == "timeout":
        # No completed readline by the deadline. Even a later exit 255 must fail closed.
        monkeypatch.setattr(readiness, "Thread", MagicMock())
    if line == "uncertain":
        process.wait.side_effect = readiness.subprocess.TimeoutExpired("ssh", 5)
    monkeypatch.setattr(readiness.subprocess, "Popen", start)
    with pytest.raises(ValueError):
        with readiness.ready_batches([BASE]):
            pytest.fail("no guard was proven")
    assert start.call_count == 1
    if line == "uncertain":
        process.kill.assert_called_once()


def test_recovery_readiness_requires_its_own_reviewed_family(monkeypatch):
    from scripts import queue_priority as operator
    from lab_arena.collection_sales_recovery_index import BATCHES as linked
    from lab_arena.collection_sales_index import BATCHES as original

    assert sum(linked.values()) == 27 and not set(linked).intersection(original)
    batches = sorted(linked)
    assert readiness._sales_commitments(batches) == [
        (b, i) for b in batches for i in range(linked[b])]
    with pytest.raises(ValueError, match="separately"):
        readiness._sales_commitments([batches[0], next(iter(original))])
    checked = []
    monkeypatch.setattr(operator, "_ready_batches", lambda ids: checked.extend(ids))
    def scope(batch, name):
        return [(json.dumps({"scope": name, "slots": [[batch, 0]]}), 1)]
    for name in ["sales468-opening", "renamed"]:
        operator._guard(scope(batches[0], name), True)
    assert checked == [batches[0], batches[0]]
    with pytest.raises(operator.QueuePriorityError, match="held"):
        operator._guard(scope(next(iter(original)), "sales468-opening"), True)

def test_one_isolated_reader_checks_all_manifests_in_order(monkeypatch):
    from pathlib import Path
    from scripts import collection_scorecard as operator

    root = Path(__file__).resolve().parents[2]
    monkeypatch.setattr(operator, "_COLLECTION", root.parent)
    offers = root.parent / "pilot/paid/offers"
    original = operator.subprocess.run
    calls = []

    def run(*args, **kwargs):
        assert kwargs["cwd"] == root.parent / "watch-runner"
        kwargs["cwd"] = root
        calls.append(kwargs["cwd"])
        return original(*args, **kwargs)

    monkeypatch.setattr(operator.subprocess, "run", run)
    manifests = [(r.manifest(), r.batch_id()) for r in FRAGMENT_ROSTERS[:3]]
    assert len(manifests) >= 2
    operator._check_export_readers(offers, manifests)
    assert calls == [root]
    operator._check_export_readers(offers, [manifests[0]] * 33)
    assert len(calls) == 3
    raw, last = manifests[-1]
    for bad in ((dict(raw, unapproved='private-input'), last),
                (raw, manifests[0][1]), (manifests[0][0], last)):
        with pytest.raises(ValueError, match="watch-runner") as exc:
            operator._check_export_readers(offers, manifests[:-1]+[bad])
        assert "private-input" not in str(exc.value)


def test_stage_only_exact_sibling_rosters_under_one_live_guard(tmp_path, monkeypatch, capsys):
    import fcntl
    from pathlib import Path
    from scripts import collection_scorecard as operator, prepare_collection_experiment as prepare

    offers = tmp_path / "pilot/paid/offers"
    inputs = tmp_path / "pilot/paid/experiment-inputs"
    rosters = FRAGMENT_ROSTERS[:2]
    batches = [r.batch_id() for r in rosters]
    for module in (operator, readiness):
        monkeypatch.setattr(module, "_COLLECTION", tmp_path)
    monkeypatch.setattr(readiness, "OFFERS", offers)
    monkeypatch.setattr(readiness, "INPUTS", inputs)
    monkeypatch.setattr(readiness, "CONFIG", tmp_path)
    monkeypatch.setattr(readiness, "PYTHON", sys.executable)
    locks = [tmp_path / name for name in ("gateway-restart.lock", "watch-runtime-deployment.lock")]
    for lock in locks:
        lock.touch()
    root = Path(__file__).resolve().parents[2]
    (tmp_path / "watch-runner").symlink_to(root, target_is_directory=True)
    probes = []
    def live_release():
        probes.append(root)
        return root, "a" * 40

    monkeypatch.setattr(readiness, "_live_release", live_release)
    monkeypatch.setattr(Roster, "installed", lambda r, _: [{"request": {"max_tokens": r.MAX_TOKENS}}] * r.COUNT)
    store = prepare.store_private_json

    def checked_store(path, raw):
        for lock in locks:
            with lock.open("rb") as f, pytest.raises(BlockingIOError):
                fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return store(path, raw)

    monkeypatch.setattr(prepare, "store_private_json", checked_store)
    command = ["stage-base-skills", "--directory", str(offers), "--inputs", str(inputs)]
    for roster in rosters:
        command.extend(["--batch", roster.ID, roster.batch_id()])
    for invalid in (command[:-1] + [batches[0]], command + command[-3:],
                    command + ["--directory", str(tmp_path)], command + ["--inputs", str(tmp_path)],
                    command[:-2] + ["base-skills-unknown", batches[1]]):
        with pytest.raises(ValueError):
            prepare.main(invalid)
    assert not probes
    with locks[1].open("rb") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        with pytest.raises(readiness.DeploymentInProgress):
            prepare.main(command)
    assert not list(offers.glob("*.json"))
    assert prepare.main(command) == 0
    assert probes == [root]
    result = json.loads(capsys.readouterr().out)
    assert result["batches"] == batches
    for r in rosters:
        path = offers / (r.batch_id() + ".json")
        assert json.loads(path.read_bytes()) == r.manifest() and path.stat().st_mode & 0o077 == 0
    assert prepare.main(command) == 0
    assert probes == [root, root]  # Existing files still need a fresh launch check.
    first, last = (offers / (batch + ".json") for batch in batches)
    first.unlink()
    last.write_bytes(json.dumps(rosters[0].manifest()).encode())
    with pytest.raises(ValueError, match="frozen roster"):
        prepare.main(command)
    assert not first.exists() and json.loads(last.read_bytes()) == rosters[0].manifest()
