import os
from pathlib import Path
import shutil
import subprocess

import pytest


ROOT = Path(__file__).resolve().parents[1]


def _write_command(path: Path, body: str) -> None:
    path.write_text("#!/bin/bash\nset -euo pipefail\n" + body, encoding="utf-8")
    path.chmod(0o755)


def _observed_parent(tmp_path, instance_type, memory_mib, cpus=16):
    # Exercise the installed CLI. Replace only kernel/IMDS reads in child Python.
    (tmp_path / "sitecustomize.py").write_text(
        "import io, os, pathlib, urllib.request\n"
        "old_read = pathlib.Path.read_text\n"
        "old_sysconf = os.sysconf\n"
        f"os.sysconf = lambda k: {cpus} if k == 'SC_NPROCESSORS_CONF' else old_sysconf(k)\n"
        f"pathlib.Path.read_text = lambda p, *a, **kw: 'MemTotal: {memory_mib * 1024} kB\\n' "
        "if str(p) == '/proc/meminfo' else old_read(p, *a, **kw)\n"
        "def metadata(req, timeout):\n"
        "    if req.get_method() == 'PUT' and req.full_url.endswith('/latest/api/token'):\n"
        "        return io.BytesIO(b'fixture')\n"
        "    assert req.full_url.endswith('/latest/meta-data/instance-type')\n"
        "    assert req.get_header('X-aws-ec2-metadata-token') == 'fixture'\n"
        f"    return io.BytesIO({instance_type.encode()!r})\n"
        "urllib.request.urlopen = metadata\n",
        encoding="utf-8",
    )
    return {**os.environ, "PYTHONPATH": str(tmp_path)}


@pytest.mark.parametrize(("instance_type", "memory_mib"), [
    ("r7i.4xlarge", 125000), ("m7i.4xlarge", 62500)
])
def test_allocator_transitions_old_two_role_capacity_to_coordinator(tmp_path, instance_type, memory_mib):
    tee = tmp_path / "tee"
    tee.mkdir()
    shutil.copy2(ROOT / "gateway/tee/configure_allocator.sh", tee)
    shutil.copy2(ROOT / "gateway/tee/topology.py", tee)
    shutil.copy2(ROOT / "gateway/tee/topology.json", tee)
    commands = tmp_path / "commands"
    commands.mkdir()
    log = tmp_path / "sudo.log"
    allocator = tmp_path / "allocator.yaml"
    allocator.write_text("---\nmemory_mib: 65536\ncpu_count: 8\n", encoding="utf-8")
    _write_command(
        commands / "sudo",
        'printf "%s\\n" "$*" >> "$ALLOCATOR_TEST_LOG"\n'
        'case "$1" in\n'
        '  cmp) exec /usr/bin/cmp "${@:2}" ;;\n'
        '  install) destination="${@: -1}"; source="${@: -2:1}"; '
        'mkdir -p "$(dirname "$destination")"; cp "$source" "$destination" ;;\n'
        '  nitro-cli) exit 0 ;;\n'
        '  systemctl) exit 0 ;;\n'
        '  *) exit 91 ;;\n'
        'esac\n',
    )
    result = subprocess.run(
        ["bash", str(tee / "configure_allocator.sh")],
        check=False,
        capture_output=True,
        text=True,
        env={
            **_observed_parent(tmp_path, instance_type, memory_mib),
            "PATH": str(commands) + os.pathsep + os.environ["PATH"],
            "ALLOCATOR_TEST_LOG": str(log),
            "NITRO_ENCLAVES_ALLOCATOR_CONFIG": str(allocator),
        },
    )
    assert result.returncode == 0, result.stderr
    assert allocator.read_text(encoding="utf-8") == "---\nmemory_mib: 8192\ncpu_count: 2\n"
    calls = log.read_text(encoding="utf-8")
    assert calls.index("nitro-cli terminate-enclave --all") < calls.index(
        "systemctl restart nitro-enclaves-allocator.service"
    )


def test_allocator_rejects_noncanonical_roles_before_host_mutation(tmp_path: Path):
    tee = tmp_path / "tee"
    tee.mkdir()
    script = ROOT / "gateway/tee/configure_allocator.sh"
    shutil.copy2(script, tee)
    shutil.copy2(ROOT / "gateway/tee/topology.py", tee)
    topology = (ROOT / "gateway/tee/topology.json").read_text(encoding="utf-8")
    (tee / "topology.json").write_text(
        topology.replace(
            '"roles": {',
            '"roles": {"gateway_scoring": {"cid": 17, "memory_mib": 8192, '
            '"service_role": "gateway_scoring", "vcpus": 2},',
            1,
        ),
        encoding="utf-8",
    )
    commands = tmp_path / "commands"
    commands.mkdir()
    mutation = tmp_path / "host-mutated"
    _write_command(
        commands / "sudo",
        f"touch {mutation!s}\nexit 90\n",
    )
    result = subprocess.run(
        ["bash", str(tee / "configure_allocator.sh")],
        check=False,
        capture_output=True,
        text=True,
        env={
            **os.environ,
            "PATH": str(commands) + os.pathsep + os.environ["PATH"],
        },
    )
    assert result.returncode != 0
    assert not mutation.exists()
    assert 'set(roles or {}) != {"gateway_coordinator"}' in script.read_text(
        encoding="utf-8"
    )

@pytest.mark.parametrize("script", ["configure_allocator.sh", "start_enclave.sh"])
@pytest.mark.parametrize(("instance_type", "memory_mib", "cpus"), [
    ("m7i.4xlarge", 62499, 16), ("r7i.4xlarge", 64000, 16),
    ("m7i.4xlarge", 65536, 14), ("m7i.8xlarge", 131072, 32),
])
def test_full_shell_rejects_unapproved_geometry_before_mutation(tmp_path, script, instance_type, memory_mib, cpus):
    env = _observed_parent(tmp_path, instance_type, memory_mib, cpus)
    mutation = tmp_path / "mutated"
    _write_command(tmp_path / "sudo", f"touch {mutation}\nexit 90\n")
    env.update(PATH=str(tmp_path) + os.pathsep + env["PATH"], GATEWAY_TEE_TOPOLOGY_MODE="full")
    proc = subprocess.run(["bash", str(ROOT / "gateway/tee" / script)], env=env, capture_output=True, text=True)
    assert proc.returncode != 0
    assert "full deployment " in proc.stderr
    assert not mutation.exists()


@pytest.mark.parametrize(("instance_type", "memory_mib"), [
    ("m7i.4xlarge", 62500), ("r7i.4xlarge", 125000)
])
def test_launch_on_either_parent_requires_the_same_enclave_and_readiness(tmp_path, instance_type, memory_mib):
    import sys

    env = _observed_parent(tmp_path, instance_type, memory_mib)
    eif = tmp_path / "tee-enclave-gateway_coordinator.eif"
    eif.write_bytes(b"fixture EIF")
    release = tmp_path / "gateway-v2-release-manifest.json"
    release.write_text("{}", encoding="ascii")
    log = tmp_path / "launch.log"
    _write_command(tmp_path / "sleep", "exit 0\n")
    _write_command(tmp_path / "sudo", 'printf "%s\\n" "$*" >> "$LAUNCH_LOG"\n')
    # Stub only the external vsock interaction. The topology and IMDS checks
    # run normally. The verifier itself is tested with a measured role response.
    _write_command(tmp_path / "python3", (
        'case "$1" in */verify_topology.py) printf "%s\\n" "$*" >> "$LAUNCH_LOG"; exit 0;; esac\n'
        f'exec "{sys.executable}" "$@"\n'
    ))
    env.update(PATH=str(tmp_path) + os.pathsep + env["PATH"], LAUNCH_LOG=str(log),
               GATEWAY_TEE_EIF_ROOT=str(tmp_path), GATEWAY_TEE_TOPOLOGY_MODE="full")
    proc = subprocess.run(["bash", str(ROOT / "gateway/tee/start_enclave.sh")], env=env, capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr
    commands = log.read_text().splitlines()
    assert commands[0] == "nitro-cli terminate-enclave --all"
    assert commands[1] == f"nitro-cli run-enclave --cpu-count 2 --memory 8192 --eif-path {eif} --enclave-cid 16"
    assert commands[2].endswith(f"--prebootstrap-launch-readiness --release-manifest {release} gateway_coordinator")
    assert commands[3] == "nitro-cli describe-enclaves"
