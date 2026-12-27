"""Exercise the Windows sender and Linux receiver without requiring WSL in CI."""

import io
from pathlib import Path
import subprocess
import sys
import tarfile

import pytest

from scripts import run_wsl_pytest as launcher


def test_dirty_checkout_fails_before_starting_wsl(monkeypatch):
    monkeypatch.setattr(launcher, "_git", lambda command, *args: b"abc" if command == "rev-parse" else b" M file")
    with pytest.raises(SystemExit) as error:
        launcher.main(["tests/test_one.py"])
    assert error.value.code == 2


@pytest.mark.parametrize("sender,receiver", [(0, 0), (0, 1), (128, 0)])
def test_pins_revision_forwards_arguments_and_keeps_both_statuses(monkeypatch, sender, receiver):
    monkeypatch.setattr(launcher, "_git", lambda command, *args: b"abc" if command == "rev-parse" else b"")

    class Archive:
        def __init__(self, command, *, cwd, stdout):
            assert command == ["git", "archive", "--format=tar", "abc"]
            assert cwd == launcher.ROOT and stdout == subprocess.PIPE
            self.stdout = io.BytesIO()

        def __enter__(self):
            return self

        def __exit__(self, *args):
            assert self.stdout.closed

        def wait(self):
            return sender

    def run(command, *, stdin):
        assert not stdin.closed
        assert command[:3] == ["wsl.exe", "--distribution", "Ubuntu"]
        assert command[-3:] == ["tests/test_one.py", "-k", "one or two"]
        return subprocess.CompletedProcess(command, receiver)

    monkeypatch.setattr(launcher.subprocess, "Popen", Archive)
    monkeypatch.setattr(launcher.subprocess, "run", run)
    assert launcher.main(["--distro", "Ubuntu", "tests/test_one.py", "-k", "one or two"]) == (receiver or sender)


@pytest.mark.skipif(sys.platform != "linux", reason="WSL receiver uses a private Linux temporary directory")
def test_receiver_runs_inside_snapshot_and_cleans_up_on_failure():
    data = io.BytesIO()
    code = b"import os,sys\nprint(os.getcwd(), flush=True)\nsys.exit(7)\n"
    with tarfile.open(fileobj=data, mode="w") as tar:
        entry = tarfile.TarInfo("pytest.py")
        entry.size = len(code)
        tar.addfile(entry, io.BytesIO(code))
    result = subprocess.run([sys.executable, "-c", launcher._RUN, "tests/test_one.py"],
                            input=data.getvalue(), stdout=subprocess.PIPE)
    assert result.returncode == 7
    directory = Path(result.stdout.decode().strip())
    assert directory.name.startswith("leadpoet-tests-")
    assert not directory.exists()
