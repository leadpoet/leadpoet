"""The shared Postgres harness must survive a slow container removal on a busy runner."""
from __future__ import annotations

import subprocess

from tests import postgres_migration_harness as harness


def test_container_removal_waits_for_a_slow_docker_rm(monkeypatch):
    # Deploy Checks runs 49216033910 and 49218432262 (Dec 14) and 48725964531
    # (Dec 11) errored a passed test in teardown because `docker rm --force`
    # took longer than 20 s on the runner. A removal that takes 30 s must not
    # raise; the harness already allows 60 s to start the same container.
    calls = []

    def slow_docker(args, **kwargs):
        calls.append(args)
        if kwargs.get("timeout", 0) < 30:
            raise subprocess.TimeoutExpired(args, kwargs.get("timeout"))
        return subprocess.CompletedProcess(args, 0, "", "")

    monkeypatch.setattr(harness, "DOCKER", "/usr/bin/docker")
    monkeypatch.setattr(harness.subprocess, "run", slow_docker)

    harness._remove_container("migration-contract-test")

    assert calls == [["/usr/bin/docker", "rm", "--force", "migration-contract-test"]]
