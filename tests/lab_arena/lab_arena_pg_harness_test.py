from pathlib import Path
import subprocess

import pytest

from tests import postgres_migration_harness as docker_pg
from tests.lab_arena import lab_arena_pg_harness as pg


def test_unsynced_initdb_uses_a_fresh_directory_and_cleans_up_on_failure(monkeypatch, tmp_path):
    monkeypatch.setattr(pg, "_server_bindir", lambda: tmp_path)
    monkeypatch.setattr(pg, "_free_port", lambda: 5432)
    calls = []

    def fail_initdb(command, **kwargs):
        directory = Path(command[command.index("-D") + 1])
        assert directory.is_dir() and not any(directory.iterdir())
        assert kwargs["env"]["HOME"] == str(directory)
        calls.append((command, directory))
        raise subprocess.CalledProcessError(1, command)

    monkeypatch.setattr(pg.subprocess, "run", fail_initdb)
    with pytest.raises(subprocess.CalledProcessError):
        next(pg._local_database(()))
    (command, directory), = calls
    assert command[0] == str(tmp_path / "initdb")
    assert not directory.exists()
    assert "--no-sync" in command


@pytest.mark.parametrize("in_ci", [True, False])
@pytest.mark.parametrize("shared", [True, False])
def test_disposable_storage_and_failed_start_on_actions(monkeypatch, in_ci, shared):
    monkeypatch.setenv("GITHUB_ACTIONS", "true" if in_ci else "false")
    monkeypatch.delenv("CI_POSTGRES_TMPFS", raising=False)
    if shared:
        monkeypatch.setenv("CI_POSTGRES_TMPFS", "1")
    monkeypatch.setattr(docker_pg, "DOCKER", "docker")
    monkeypatch.setattr(docker_pg, "_free_port", lambda: 15432)
    monkeypatch.setattr(docker_pg.pytest, "importorskip", lambda name: object())
    commands = []

    def reject_start(command, **kwargs):
        commands.append(command)
        return subprocess.CompletedProcess(command, 1, stderr="mount failed")

    monkeypatch.setattr(docker_pg.subprocess, "run", reject_start)
    error = pytest.fail.Exception if in_ci else pytest.skip.Exception
    with pytest.raises(error, match="mount failed"):
        next(docker_pg._database_with_migrations((), image="postgres:17"))
    command, = commands
    assert command[-1] == "postgres:17"
    assert "127.0.0.1:15432:5432" in command
    if in_ci and shared:
        assert command[command.index("--tmpfs") + 1] == "/var/lib/postgresql/data:rw,size=2g"
    else:
        assert "--tmpfs" not in command
