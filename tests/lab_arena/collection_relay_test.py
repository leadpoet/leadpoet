"""Exercise parallel research relays with real full-duplex subprocess pipes."""

import json
import subprocess
import sys

import pytest

from scripts import collection_relay


def commands(tmp_path, name, gateway, validator):
    path = tmp_path / f"{name}.json"
    path.write_text(json.dumps({"gateway": gateway, "validator": validator}))
    path.chmod(0o600)
    return str(path)


def test_parallel_relays_keep_pipes_private_and_finish_later_packs(tmp_path, monkeypatch):
    gateway = """
import pathlib, sys, time
root, identity = pathlib.Path(sys.argv[1]), sys.argv[2]
(root / ('start-' + identity)).touch()
if identity in ('a', 'b'):
    deadline = time.monotonic() + 8
    while not all((root / ('start-' + n)).exists() for n in ('a', 'b')):
        if time.monotonic() >= deadline: sys.exit(2)
        time.sleep(.02)
print(identity, flush=True)
assert input() == identity + '-private-response'
if identity == 'b': sys.exit(9)
(root / ('done-' + identity)).touch()
"""
    validator = "import sys; assert input() == sys.argv[1]; print(sys.argv[1] + '-private-response', flush=True)"
    def local_peer(host, command, stdin, stdout):
        assert host in {"leadpoet-validator-ssm", "leadpoet-gateway-ssm"}
        return subprocess.Popen(command, stdin=stdin, stdout=stdout, close_fds=True)

    monkeypatch.setattr(collection_relay, "run_peer", local_peer)
    args = ["--workers", "2"]
    for name in ["a", "b", "c"]:
        path = commands(tmp_path, name, [sys.executable, "-c", gateway, str(tmp_path), name],
                        [sys.executable, "-c", validator, name])
        args.extend(["--worker-commands", path])
    monkeypatch.setattr(sys, "argv", ["collection_relay", *args])
    with pytest.raises(RuntimeError, match="1 of 3"):
        collection_relay.main()
    assert {x.name for x in tmp_path.glob("done-*")} == {"done-a", "done-c"}


def test_all_private_commands_validated_before_starting(tmp_path, monkeypatch):
    launched = []
    monkeypatch.setattr(collection_relay, "relay", lambda *args: launched.append(args))
    good = commands(tmp_path, "good", ["gateway"], ["validator"])
    bad = commands(tmp_path, "bad", ["gateway2"], "")
    monkeypatch.setattr(sys, "argv", ["collection_relay", "--worker-commands", good, "--worker-commands", bad, "--workers", "2"])
    with pytest.raises(ValueError, match="worker command"):
        collection_relay.main()
    assert launched == []
    monkeypatch.setattr(sys, "argv", ["collection_relay", "--worker-commands", good])
    collection_relay.main()
    assert launched == [(["gateway"], ["validator"])]
