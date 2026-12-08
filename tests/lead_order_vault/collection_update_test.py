"""The operator restarts only the timer it deliberately drained, after a verified new boot."""
import json
from types import SimpleNamespace

import pytest

from scripts import deploy_lead_order_vault as deploy


OLD = "1" * 64
NEW = "2" * 64
SAFE = "0x" + "a" * 40
APP = json.loads(deploy.DEFAULT_DEPLOYMENT_FILE.read_text())["app_id"]


def boot(name, build, owner=SAFE):
    return dict(compose_hash=OLD, next_compose_hashes=[NEW], live_boot_id=name, app_id=APP,
                live_compose_hash=build, app_owner=owner, verified_live=True)


def pin(path, *, staged=True, app_id=APP):
    """A gateway-host checkout's deployment.json, with or without the staged build."""
    pinned = dict(json.loads(deploy.DEFAULT_DEPLOYMENT_FILE.read_text()), app_id=app_id, compose_hash=OLD,
                  next_compose_hashes=[NEW] if staged else [])
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps(pinned))
    return path


def host(monkeypatch, *, active=True, probes=(), parent=("inactive",), shards=((),), clients=()):
    actions = []
    monkeypatch.setattr(deploy, "_vault_client_files", lambda: list(clients))
    parents, instances, observations = iter(parent), iter(shards), iter(probes)
    def states(unit):
        if unit == deploy._PILOT_TIMER:
            return ["active" if active else "inactive"]
        if unit == deploy._PILOT_SERVICE:
            return [next(parents)]
        assert unit == "leadpoet-collection-shard@*.service"
        return list(next(instances))
    def systemctl(command, *, check):
        nonlocal active
        assert command[:3] == ["sudo", "-n", "/usr/bin/systemctl"] and check
        assert command[4] == deploy._PILOT_TIMER
        actions.append(command[3])
        active = command[3] == "start"
    def verify(*, verify_live):
        assert verify_live
        result = next(observations)
        if isinstance(result, Exception):
            raise result
        return result
    fake_time = SimpleNamespace(now=0)
    def sleep(seconds):
        fake_time.now += seconds
    monkeypatch.setattr(deploy, "_unit_states", states)
    monkeypatch.setattr(deploy.subprocess, "run", systemctl)
    monkeypatch.setattr(deploy, "deployment_status", verify)
    monkeypatch.setattr(deploy, "time", SimpleNamespace(monotonic=lambda: fake_time.now, sleep=sleep))
    return actions


def test_drain_waits_for_shards_and_rechecks_new_boot_hash_and_owner(monkeypatch, capsys):
    actions = host(monkeypatch, parent=("activating", "inactive", "inactive"),
                   shards=(("activating",), ("deactivating",), ()),
                   probes=(boot("first", OLD), OSError(), boot("first", NEW), boot("old-again", OLD),
                           boot("wrong-owner", NEW, "0x" + "b"*40), boot("second", "0x" + NEW)))
    assert deploy.collection_update(NEW, SAFE)["live_boot_id"] == "second"
    assert actions == ["stop", "start"]
    assert "Collection drained" in capsys.readouterr().out


def test_inactive_timer_is_never_started(monkeypatch):
    actions = host(monkeypatch, active=False, probes=(boot("first", OLD),))
    with pytest.raises(deploy.DeploymentConfigError, match="existing operator pause"):
        deploy.collection_update(NEW, SAFE)
    assert actions == []


def test_failed_shard_prevents_cutover(monkeypatch, capsys):
    actions = host(monkeypatch, probes=(boot("first", OLD),), shards=(("failed",),))
    with pytest.raises(deploy.DeploymentConfigError, match="drain incomplete"):
        deploy.collection_update(NEW, SAFE)
    assert actions == ["stop"] and "Collection drained" not in capsys.readouterr().out


def test_failed_attestation_leaves_timer_stopped(monkeypatch):
    actions = host(monkeypatch, probes=(boot("first", OLD),) + (deploy.trust.TrustError("failed"),) * 120)
    with pytest.raises(deploy.DeploymentConfigError, match="timer remains stopped"):
        deploy.collection_update(NEW, SAFE)
    assert actions == ["stop"]


def test_unstaged_vault_client_blocks_cutover_before_drain(monkeypatch, tmp_path):
    ready = pin(tmp_path / "pilot" / "deployment.json")
    stale = pin(tmp_path / "watch" / "deployment.json", staged=False)
    other_app = pin(tmp_path / "gateway" / "deployment.json", app_id="f" * 40)
    actions = host(monkeypatch, probes=(boot("first", OLD),), clients=(ready, stale, other_app))
    with pytest.raises(deploy.DeploymentConfigError, match="every vault client") as refused:
        deploy.collection_update(NEW, SAFE)
    assert str(stale) in str(refused.value) and str(other_app) in str(refused.value)
    assert str(ready) not in str(refused.value)
    assert actions == []


def test_unreadable_vault_client_blocks_cutover(monkeypatch, tmp_path):
    actions = host(monkeypatch, probes=(boot("first", OLD),), clients=(tmp_path / "missing" / "deployment.json",))
    with pytest.raises(deploy.DeploymentConfigError, match="every vault client"):
        deploy.collection_update(NEW, SAFE)
    assert actions == []


def test_cutover_proceeds_when_every_vault_client_accepts_the_build(monkeypatch, tmp_path):
    clients = [pin(tmp_path / name / "deployment.json") for name in ("pilot", "watch", "gateway")]
    actions = host(monkeypatch, probes=(boot("first", OLD), boot("second", NEW)), clients=clients)
    assert deploy.collection_update(NEW, SAFE)["live_boot_id"] == "second"
    assert actions == ["stop", "start"]


def watch_runner(monkeypatch):
    watch = "/home/ec2-user/.local/share/leadpoet/collection/watch-runner"
    def show(command, **kwargs):
        assert command[:4] == ["/usr/bin/systemctl", "show", "--property=WorkingDirectory", "--value"]
        assert command[4:] == list(deploy._VAULT_CLIENT_UNITS)
        return SimpleNamespace(stdout=f"{watch}\n{watch}\n")
    monkeypatch.setattr(deploy.subprocess, "run", show)
    return watch


def test_vault_clients_are_this_checkout_the_gateway_its_live_slots_and_the_watch_runner(monkeypatch, tmp_path):
    watch = watch_runner(monkeypatch)
    monkeypatch.setattr(deploy, "_ARENA_RUNTIME", tmp_path)
    live = tmp_path / ("slot0-" + "a" * 40)
    retained = tmp_path / ("slot1-" + "b" * 40)
    for component, slot in (("api", live), ("driver", live), ("edge", retained)):
        (tmp_path / f"{component}-{slot.name[:5]}-process.json").write_text(json.dumps({"cwd": str(slot), "pid": 1}))
    files = deploy._vault_client_files()
    assert files == sorted({deploy.REPO_ROOT / "lead_order_vault" / "deployment.json",
                            deploy._GATEWAY_ROOT / "lead_order_vault" / "deployment.json",
                            live / "lead_order_vault" / "deployment.json",
                            retained / "lead_order_vault" / "deployment.json",
                            deploy.Path(watch) / "lead_order_vault" / "deployment.json"})


def test_unreadable_arena_process_record_blocks_cutover(monkeypatch, tmp_path):
    watch_runner(monkeypatch)
    monkeypatch.setattr(deploy, "_ARENA_RUNTIME", tmp_path)
    (tmp_path / "api-slot0-process.json").write_text("{}")
    with pytest.raises(deploy.DeploymentConfigError, match="unreadable Arena process record"):
        deploy._vault_client_files()
