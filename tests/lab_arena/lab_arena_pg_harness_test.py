from pathlib import Path
import subprocess

import pytest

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
