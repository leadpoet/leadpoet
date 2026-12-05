"""The operator restarts only the timer it deliberately drained, after a verified new boot."""
from types import SimpleNamespace

import pytest

from scripts import deploy_lead_order_vault as deploy


OLD = "1" * 64
NEW = "2" * 64
SAFE = "0x" + "a" * 40


def boot(name, build, owner=SAFE):
    return dict(compose_hash=OLD, next_compose_hashes=[NEW], live_boot_id=name,
                live_compose_hash=build, app_owner=owner, verified_live=True)


def host(monkeypatch, *, active=True, probes=(), parent=("inactive",), shards=((),)):
    actions = []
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
