"""The offline miner can identify the exact controller source package it runs."""

import hashlib
import json
import os
from pathlib import Path
import re
import shlex
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[1]
PACKAGE = ROOT / "tools" / "miner_training"


def source_command(tmp_path, *args):
    env = {"PATH": os.defpath, "HOME": str(tmp_path), "PYTHONDONTWRITEBYTECODE": "1"}
    return subprocess.run([sys.executable, "-S", *args], cwd=ROOT, env=env,
                          text=True, capture_output=True, check=True)


def test_status_identifies_the_controller_build_without_dependencies(tmp_path):
    from tools.miner_training import sponsor

    status = json.loads(source_command(tmp_path, "-m", "tools.miner_training.participant", "status").stdout)
    files = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in PACKAGE.glob("*.py")}
    expected = hashlib.sha256(json.dumps(files, sort_keys=True, separators=(",", ":"),
                                         allow_nan=False).encode()).hexdigest()
    assert status["build_sha256"] == sponsor.build_digest() == expected


def test_status_next_command_works_without_an_installed_cli(tmp_path):
    status = json.loads(source_command(tmp_path, "-m", "tools.miner_training.participant", "status").stdout)
    command = shlex.split(status["next"])
    assert command[0] == "python"
    result = json.loads(source_command(tmp_path, *command[1:]).stdout)
    assert result["total"] == {"pass": 24, "miss": 24, "unsafe": 0, "malformed": 0}


def test_installed_guide_links_do_not_depend_on_checkout_layout():
    guide = (PACKAGE / "README.md").read_text()
    links = re.findall(r"\]\(([^)]+)\)", guide)
    for link in links:
        if link.startswith(("https://", "http://", "#", "mailto:")):
            continue
        target = PACKAGE / link.split("#")[0]
        assert target.parent == PACKAGE and target.is_file()
