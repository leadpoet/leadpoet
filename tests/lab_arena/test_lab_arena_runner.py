"""Runner: claims, local slots, socket bridge, and per-ICP run results."""

from __future__ import annotations

import base64
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import gzip
import io
import json
import os
import shutil
import socket
import stat
import subprocess
import sys
import tempfile
import tarfile
import threading
import time
from types import SimpleNamespace
from unittest.mock import Mock
from pathlib import Path
from typing import Any, Dict, List

import pytest
import httpx
from bittensor_wallet import Keypair

from lab_arena import broker as br
from lab_arena import contracts, intent_details_policy, operations, runner as rn, runtime, scoring, shim, source_bundle
from lab_arena.output import OutputInvalid, output_document_from_bytes

RUNNER = Keypair.create_from_uri("//Runner")
MINER = Keypair.create_from_uri("//Miner").ss58_address
ROUND = "arena-2026-09-02"
IMAGE = "sha256:" + "a" * 64
ARENA_REPOSITORY = "arena.example/lab-arena/models"
IMAGE_REFERENCE = ARENA_REPOSITORY + "@" + IMAGE


def _source_archive() -> bytes:
    raw = io.BytesIO()
    with gzip.GzipFile(fileobj=raw, mode="wb", mtime=0) as compressed:
        with tarfile.open(fileobj=compressed, mode="w") as archive:
            data = b"def run_icp(icp):\n    return []\n"
            info = tarfile.TarInfo("harness.py")
            info.size = len(data)
            archive.addfile(info, io.BytesIO(data))
    return raw.getvalue()


def _source_archive_with_requirements(requirement: str) -> bytes:
    raw = io.BytesIO()
    with gzip.GzipFile(fileobj=raw, mode="wb", mtime=0) as compressed:
        with tarfile.open(fileobj=compressed, mode="w") as archive:
            for name, data in (
                ("harness.py", b"def run_icp(icp):\n    return []\n"),
                ("requirements.txt", requirement.encode("utf-8")),
            ):
                info = tarfile.TarInfo(name)
                info.size = len(data)
                archive.addfile(info, io.BytesIO(data))
    return raw.getvalue()


SOURCE_BYTES = _source_archive()
SOURCE_REF = "arena/%s/sources/s1.tar.gz" % ROUND


def sign(message: str) -> str:
    return RUNNER.sign(message.encode("utf-8")).hex()


def verify(hotkey: str, signature: str, message: str) -> bool:
    raw = bytes.fromhex(signature[2:] if signature.startswith("0x") else signature)
    return bool(Keypair(ss58_address=hotkey).verify(message.encode("utf-8"), raw))


def valid_company(index: int) -> Dict[str, Any]:
    return {
        "company_name": "Co %d" % index,
        "company_website": "https://co%d.example.com" % index,
        "company_linkedin": "",
        "industry": "Software",
        "employee_count": "51-200",
        "company_stage": "Series A",
        "country": "United States",
        "state": "",
        "fit_summary": "The company matches the ICP.",
        "fit_evidence_urls": ["https://co%d.example.com/about" % index],
        "intent_signals": [{"description": "Raised a round", "url": "https://news.example.com/%d" % index, "date": "2026-08-01", "why_now": "The funding makes outreach timely.", "snippet": "Co raised money", "matched_icp_signal": 0}],
    }


def valid_v5_company(index: int) -> Dict[str, Any]:
    row = valid_company(index)
    row.pop("fit_summary")
    row.pop("fit_evidence_urls")
    signal = row["intent_signals"][0]
    signal.pop("why_now")
    signal.pop("snippet")
    row["intent_details"] = (
        "The company raised a new round and is expanding its platform team, "
        "which makes the requested infrastructure purchase timely."
    )
    row["contact"] = None
    return row


class FakeApi:
    """In-process stand-in for the service's runner endpoints."""

    def __init__(self, leases: List[Dict[str, Any]], *, broker_documents=None):
        self.leases = list(leases)
        self.claims: List[Dict[str, Any]] = []
        self.provider_frames: List[Dict[str, Any]] = []
        self.completions: List[Dict[str, Any]] = []
        self.source_requests: List[tuple[str, str]] = []
        self.source_payload = SOURCE_BYTES
        self.broker_documents = list(broker_documents or [])
        self.lock = threading.Lock()

    def claim(self, envelope):
        self.claims.append(envelope)
        assert envelope["scope"] == contracts.SCOPE_CLAIM and verify(envelope["hotkey"], envelope["signature"], contracts.signed_request_message(envelope))
        if not self.leases:
            return {"status": "no_pending"}
        lease = self.leases.pop(0)
        return lease

    def provider(self, run_id, lease_token, frame):
        self.provider_frames.append(dict(frame))
        if self.broker_documents:
            return self.broker_documents.pop(0)
        call = {"call_identity": contracts.document_hash(["call", frame["action_sequence"]]), "operation_id": frame["operation_id"], "reserved_microusd": 5000, "actual_microusd": 5000, "outcome": "settled", "status": 200, "request_hash": contracts.document_hash(frame["parameters"]), "response_hash": contracts.document_hash("resp")}
        body = json.dumps({"results": [{"url": "https://co1.example.com"}]}).encode()
        return {"status": 200, "headers": {"content-type": "application/json", "content-length": str(len(body))}, "body_b64": base64.b64encode(body).decode(), "call": call}

    def complete(self, envelope):
        self.completions.append(envelope)
        return {"status": "accepted"}

    def source(self, run_id, lease_token):
        self.source_requests.append((run_id, lease_token))
        return self.source_payload


class TrajectoryApi(FakeApi):
    def __init__(self, leases):
        super().__init__(leases)
        self.events = []

    def trajectory(self, run_id, lease_token, events):
        self.events.extend(events)
        return {"accepted": len(events)}


def temporary_hold_document(action_sequence=0):
    body = b'{"error":{"code":"provider_unavailable"}}'
    return {
        "status": 502,
        "headers": {
            "content-type": "application/json",
            "content-length": str(len(body)),
        },
        "body_b64": base64.b64encode(body).decode(),
        "call": {
            "operation_id": "deepline.execute",
            "action_sequence": action_sequence,
            "provider": "deepline",
            "funding_source": "host",
            "provider_status": None,
            "outcome": "not_dispatched",
            "reason": "provider_cost_uncertain",
            "idempotent": False,
            "error_code": "provider_unavailable",
        },
    }


def lease(run_id="r1", position=0):
    return {
        "status": "leased", "run_id": run_id, "assignment_id": "%s:s1:1:%d" % (ROUND, position), "submission_id": "s1", "miner_hotkey": MINER,
        "image_digest": IMAGE, "stage": 1, "icp_position": position, "attempt": 1,
        "claim_request_hash": "sha256:" + "c" * 64,
        "lease_generation": 1, "stage_generation": 1, "lease_expires_at": "2026-09-02T01:07:00+00:00",
        "lease_token": "tok-" + run_id, "icp": {"icp_id": "arena:x", "prompt": "p", "max_companies": 5},
        "image_reference": IMAGE_REFERENCE,
        "source_ref": SOURCE_REF,
        "source_size_bytes": len(SOURCE_BYTES),
        "round_id": ROUND, "evaluation_date": "2026-09-02",
    }


class BridgingRuntime:
    """A fake sandbox that behaves like a model: talks to the worker socket, writes output."""

    def __init__(self, *, output: Any = None, timed_out=False, exit_code=0, calls=1):
        self.output = output
        self.timed_out = timed_out
        self.exit_code = exit_code
        self.calls = calls
        self.specs: List[runtime.SandboxSpec] = []
        self.entrypoint_snapshots: List[Dict[str, Any]] = []
        self.input_documents: List[Dict[str, Any]] = []

    def run_icp(self, spec, **_):
        self.specs.append(spec)
        self.input_documents.append(
            json.loads((spec.input_dir / runtime.INPUT_FILE_NAME).read_text())
        )
        if spec.agent_entrypoint_path is not None:
            details = os.lstat(spec.agent_entrypoint_path)
            self.entrypoint_snapshots.append(
                {
                    "bytes": spec.agent_entrypoint_path.read_bytes(),
                    "gid": details.st_gid,
                    "mode": stat.S_IMODE(details.st_mode),
                    "path": spec.agent_entrypoint_path,
                    "regular": stat.S_ISREG(details.st_mode),
                    "uid": details.st_uid,
                }
            )
        os.environ[shim.WORKER_SOCKET_ENV] = str(spec.socket_path)
        try:
            for _ in range(self.calls):
                status, headers, body = shim.dispatch("deepline.execute", {"tool": "exa_search", "payload": {"query": "fintech"}}, 5000)
                assert status == 200 and json.loads(body)["results"]
        finally:
            os.environ.pop(shim.WORKER_SOCKET_ENV, None)
        if self.output is not None:
            spec.output_path.write_bytes(self.output if isinstance(self.output, bytes) else json.dumps(self.output).encode())
        return runtime.fake_result(exit_code=self.exit_code, timed_out=self.timed_out, output_bytes=runtime.read_output(spec), stdout=b"model log line\n", stderr=b"")


def fake_exporter(reference, digest, target):
    (target / "rootfs").mkdir()


class FakeExportImageCache(rn.ImageCache):
    """The empty fake exporter downloads and extracts no physical image."""

    def _reserve_export_space_locked(self):
        pass


def make_config(tmp_path, api, sandbox_runtime, *, parallel=1):
    cache = FakeExportImageCache(tmp_path / "images", fake_exporter)
    source_cache = rn.SourceCache(
        tmp_path / "sources", api.source, dependency_installer=lambda _requirements, _target: None
    )
    return rn.RunnerConfig(
        round_id=ROUND, identity=rn.RunnerIdentity(hotkey=RUNNER.ss58_address, sign=sign), api=api, sandbox_runtime=sandbox_runtime,
        image_cache=cache, source_cache=source_cache, work_dir=tmp_path / "work", max_parallel_runs=parallel,
        evaluation_date="2026-09-02", clock=lambda: datetime(2026, 9, 2, 1, 0, tzinfo=timezone.utc),
        claim_retry_seconds=(0.0, 0.0), completion_retry_seconds=(0.0, 0.0),
    )


def test_fake_image_fixture_does_not_require_physical_export_capacity(tmp_path, monkeypatch):
    monkeypatch.setattr(rn.shutil, "disk_usage", lambda _path: SimpleNamespace(free=0))

    config = make_config(tmp_path, FakeApi([]), BridgingRuntime(output={}))
    with config.image_cache.acquire(IMAGE) as rootfs:
        assert rootfs.is_dir()
        assert list(rootfs.iterdir()) == []


def test_accepted_run_bridges_provider_calls_and_returns_a_small_result(tmp_path):
    api = FakeApi([lease()])
    sandbox = BridgingRuntime(output={"companies": [valid_company(1), valid_company(2)]}, calls=2)
    (tmp_path / "work").mkdir()
    runner_ = rn.Runner(make_config(tmp_path, api, sandbox))
    assert runner_.run_once() == 1
    envelope = api.completions[0]
    assert envelope["scope"] == contracts.SCOPE_COMPLETE and verify(envelope["hotkey"], envelope["signature"], contracts.signed_request_message(envelope))
    validated = contracts.validate_run_result(envelope["body"]["result"])
    assert envelope["body"]["run_id"] == "r1" and validated["terminal_status"] == "accepted"
    assert validated["resource_summary"]["provider_call_count"] == 2
    frames = api.provider_frames
    assert [f["action_sequence"] for f in frames] == [0, 1] and all(set(f) == {"operation_id", "parameters", "timeout_ms", "action_sequence"} for f in frames)
    output = envelope["body"]["output"]
    assert len(output["companies"]) == 2
    spec = sandbox.specs[0]
    assert spec.rootfs_path == tmp_path / "images" / IMAGE.replace(":", "-") / "rootfs" and spec.wall_clock_seconds == contracts.ICP_WALL_CLOCK_SECONDS
    assert spec.entry_command == runtime.AGENT_ENTRY_COMMAND and spec.working_dir == runtime.AGENT_WORKING_DIR
    assert spec.source_dir is not None and (spec.source_dir / "harness.py").is_file()
    assert spec.dependency_dir is not None
    assert spec.agent_entrypoint_path != rn.AGENT_ENTRYPOINT_PATH
    assert sandbox.entrypoint_snapshots[0]["bytes"] == rn.AGENT_ENTRYPOINT_PATH.read_bytes()
    assert sandbox.entrypoint_snapshots[0]["mode"] == 0o444
    assert sandbox.entrypoint_snapshots[0]["regular"] is True
    assert not spec.agent_entrypoint_path.exists()
    assert not spec.input_dir.exists()  # run directory cleaned
    assert runner_.abandoned == 0


def test_runtime_source_metadata_follows_lease_through_start_and_completion(tmp_path):
    claimed = lease()
    claimed["gateway_source_commit"] = "b" * 40
    api = TrajectoryApi([claimed])
    (tmp_path / "work").mkdir()
    runner_ = rn.Runner(make_config(
        tmp_path, api, BridgingRuntime(output={"companies": [valid_company(1)]}, calls=0),
    ))

    assert runner_.run_once() == 1
    expected = {
        **rn.runtime_version.SOURCE_METADATA,
        "gateway_claim_source_commit": "b" * 40,
    }
    started = next(event for event in api.events if event["kind"] == "runtime.started")
    assert all(started["content"][key] == value for key, value in expected.items())
    result = contracts.validate_run_result(api.completions[0]["body"]["result"])
    assert all(result["resource_summary"][key] == value for key, value in expected.items())


@pytest.mark.parametrize("source_commit", ("unknown", "a" * 40))
def test_runtime_source_commit_mismatch_or_unknown_never_blocks_completion(
    tmp_path, monkeypatch, source_commit,
):
    monkeypatch.setattr(rn.runtime_version, "SOURCE_METADATA", {
        "validator_source_commit": source_commit,
        "validator_source_origin": "unknown",
        "validator_source_dirty": "unknown",
    })
    claimed = lease()
    claimed["gateway_source_commit"] = "b" * 40
    api = TrajectoryApi([claimed])
    (tmp_path / "work").mkdir()

    assert rn.Runner(make_config(
        tmp_path, api, BridgingRuntime(output={"companies": [valid_company(1)]}, calls=0),
    )).run_once() == 1
    result = contracts.validate_run_result(api.completions[0]["body"]["result"])
    assert result["terminal_status"] == "accepted"
    assert result["resource_summary"]["validator_source_commit"] == source_commit
    assert result["resource_summary"]["gateway_claim_source_commit"] == "b" * 40


def test_runtime_source_metadata_survives_early_setup_failure(tmp_path):
    claimed = lease()
    claimed["checkpoint_deadline_policy"] = "invalid"
    claimed["gateway_source_commit"] = "not-a-sha"
    api = TrajectoryApi([claimed])
    (tmp_path / "work").mkdir()
    config = make_config(tmp_path, api, BridgingRuntime(calls=0))

    with pytest.raises(rn.RunnerError, match="checkpoint deadline policy"):
        rn.AssignmentExecutor(config).execute(claimed, claimed["lease_token"], claimed["icp"])

    assert api.events[0]["kind"] == "runtime.started"
    assert api.events[-1]["kind"] == "runtime.error"
    started = api.events[0]["content"]
    assert started["gateway_claim_source_commit"] == "unknown"
    assert started["validator_source_commit"] == rn.runtime_version.SOURCE_METADATA["validator_source_commit"]


def test_runtime_release_marker_does_not_claim_clean(tmp_path):
    package = tmp_path / "lab_arena"
    package.mkdir()
    module = package / "runner.py"
    module.write_text("# installed runner\n")
    (tmp_path / ".release-commit").write_text("a" * 40 + "\n")

    assert rn.runtime_version.source_metadata(str(module)) == {
        "validator_source_commit": "a" * 40,
        "validator_source_origin": "release_marker",
        "validator_source_dirty": "unknown",
    }


def test_runtime_checkout_identity_comes_from_loaded_module_repo(tmp_path, monkeypatch):
    root = tmp_path / "checkout"
    package = root / "lab_arena"
    package.mkdir(parents=True)
    module = package / "runner.py"
    module.write_text("# committed runner\n")

    def git(*args):
        return subprocess.run(
            ["git", "-C", str(root), *args],
            check=True, capture_output=True, text=True,
        ).stdout.strip()

    git("init", "-q")
    git("-c", "user.name=Test", "-c", "user.email=test@example.invalid",
        "add", "lab_arena/runner.py")
    git("-c", "user.name=Test", "-c", "user.email=test@example.invalid",
        "commit", "-qm", "runner")
    commit = git("rev-parse", "HEAD")
    # Inherited Git routing must not redirect inspection to a different tree.
    monkeypatch.setenv("GIT_DIR", str(tmp_path / "nonexistent-git-dir"))
    monkeypatch.setenv("GIT_WORK_TREE", str(tmp_path / "elsewhere"))
    assert rn.runtime_version.source_metadata(str(module)) == {
        "validator_source_commit": commit,
        "validator_source_origin": "git_checkout",
        "validator_source_dirty": "clean",
    }
    module.write_text("# modified runner\n")
    assert rn.runtime_version.source_metadata(str(module))["validator_source_dirty"] == "dirty"


def test_checkout_moved_compares_the_loaded_commit_with_the_checkout_now(tmp_path, monkeypatch):
    root = tmp_path / "checkout"
    module = root / "lab_arena" / "runner.py"
    module.parent.mkdir(parents=True)
    module.write_text("# runner\n")

    def git(*args):
        return subprocess.run(
            ["git", "-C", str(root), "-c", "user.name=Test", "-c", "user.email=test@example.invalid", *args],
            check=True, capture_output=True, text=True,
        ).stdout.strip()

    git("init", "-q")
    git("add", "lab_arena/runner.py")
    git("commit", "-qm", "one")
    loaded = rn.runtime_version.source_metadata(str(module))
    moved = rn.runtime_version.checkout_moved
    # Edits without a new commit are not a release; a dirty tree keeps its HEAD.
    module.write_text("# edited\n")
    assert moved(str(module), loaded) is False
    git("commit", "-qam", "two")
    assert moved(str(module), loaded) is True
    # A release checks out a detached HEAD: moved while it points at "two", unmoved back at "one".
    git("checkout", "-q", "--detach", "HEAD")
    assert moved(str(module), loaded) is True
    git("checkout", "-q", "--detach", "HEAD~1")
    assert moved(str(module), loaded) is False
    # Release markers, verified archives and unreadable checkouts never count as moved.
    for origin in ("release_marker", "verified_archive_environment", "unknown"):
        assert moved(str(module), {**loaded, "validator_source_origin": origin, "validator_source_commit": "0" * 40}) is False
    assert moved(str(tmp_path / "elsewhere" / "lab_arena" / "runner.py"), loaded) is False
    monkeypatch.setattr(rn.runtime_version.subprocess, "run",
                        lambda *a, **k: (_ for _ in ()).throw(subprocess.TimeoutExpired("git", 2)))
    assert moved(str(module), {**loaded, "validator_source_commit": "0" * 40}) is False


def test_runtime_unrelated_cwd_and_invalid_marker_are_unknown(tmp_path, monkeypatch):
    package = tmp_path / "installed" / "lab_arena"
    package.mkdir(parents=True)
    module = package / "runner.py"
    module.write_text("# installed runner\n")
    monkeypatch.chdir(tmp_path)
    assert rn.runtime_version.source_metadata(str(module)) == {
        "validator_source_commit": "unknown",
        "validator_source_origin": "unknown",
        "validator_source_dirty": "unknown",
    }
    (package.parent / ".release-commit").write_text("not-a-commit\n")
    assert rn.runtime_version.source_metadata(str(module))["validator_source_commit"] == "unknown"
    assert rn.runtime_version.commit_or_unknown("a" * 39) == "unknown"


@pytest.mark.parametrize("failure", (FileNotFoundError, subprocess.TimeoutExpired))
def test_runtime_git_failure_is_unknown_without_raising(tmp_path, monkeypatch, failure):
    package = tmp_path / "lab_arena"
    package.mkdir()
    module = package / "runner.py"
    module.write_text("# installed runner\n")

    def fail_git(*args, **kwargs):
        if failure is subprocess.TimeoutExpired:
            raise subprocess.TimeoutExpired(cmd=args[0], timeout=2)
        raise failure("git missing")

    monkeypatch.setattr(rn.runtime_version.subprocess, "run", fail_git)
    assert rn.runtime_version.source_metadata(str(module)) == {
        "validator_source_commit": "unknown",
        "validator_source_origin": "unknown",
        "validator_source_dirty": "unknown",
    }


def test_runtime_git_status_timeout_keeps_resolved_commit(tmp_path, monkeypatch):
    package = tmp_path / "lab_arena"
    package.mkdir()
    module = package / "runner.py"
    module.write_text("# installed runner\n")
    calls = []

    def git(*args, **kwargs):
        command = args[0]
        calls.append(command)
        if command[-1] == "--show-toplevel":
            stdout = str(tmp_path) + "\n"
        elif command[-1] == "HEAD^{commit}":
            stdout = "c" * 40 + "\n"
        else:
            raise subprocess.TimeoutExpired(cmd=command, timeout=2)
        return subprocess.CompletedProcess(command, 0, stdout=stdout, stderr="")

    monkeypatch.setattr(rn.runtime_version.subprocess, "run", git)
    assert rn.runtime_version.source_metadata(str(module)) == {
        "validator_source_commit": "c" * 40,
        "validator_source_origin": "git_checkout",
        "validator_source_dirty": "unknown",
    }
    assert len(calls) == 3


def test_v6_lease_announces_and_accepts_only_company_intent_output(tmp_path):
    run_lease = lease()
    run_lease.update({
        "integrity_policy": "arena_integrity_v1",
        "intent_details_policy": intent_details_policy.POLICY,
    })
    api = FakeApi([run_lease])
    sandbox = BridgingRuntime(
        output={"companies": [valid_v5_company(1)]}, calls=0
    )
    (tmp_path / "work").mkdir()

    rn.Runner(make_config(tmp_path, api, sandbox)).run_once()

    document = sandbox.input_documents[0]
    assert document["output_schema_version"] == (
        intent_details_policy.COMPANY_ONLY_OUTPUT_SCHEMA
    )
    assert document["icp"]["intent_details_policy"] == (
        intent_details_policy.POLICY
    )
    completion = api.completions[0]["body"]
    assert completion["result"]["terminal_status"] == "accepted"
    assert completion["output"]["schema_version"] == (
        intent_details_policy.COMPANY_ONLY_OUTPUT_SCHEMA
    )
    assert completion["output"]["companies"][0]["intent_signals"][0] == {
        "matched_icp_signal": 0,
        "description": "Raised a round",
        "date": "2026-08-01",
        "url": "https://news.example.com/1",
    }


@pytest.mark.parametrize(
    ("integrity_policy", "expected_status"),
    [(None, "invalid_output"), ("arena_integrity_v1", "accepted")],
)
def test_missing_signal_date_is_scoped_to_integrity_rounds(
    tmp_path, integrity_policy, expected_status
):
    run_lease = lease()
    if integrity_policy:
        run_lease["integrity_policy"] = integrity_policy
    company = valid_company(1)
    company["intent_signals"][0]["date"] = None
    api = FakeApi([run_lease])
    sandbox = BridgingRuntime(output={"companies": [company]}, calls=0)
    (tmp_path / "work").mkdir()

    rn.Runner(make_config(tmp_path, api, sandbox)).run_once()

    completion = api.completions[0]["body"]
    assert completion["result"]["terminal_status"] == expected_status
    assert (completion["output"] is not None) is (
        expected_status == "accepted"
    )


def test_execute_stages_restrictive_trusted_entrypoint_without_mutating_source(tmp_path):
    deployed_parent = tmp_path / "deployed" / "lab_arena"
    deployed_parent.mkdir(parents=True)
    deployed_parent.chmod(0o700)
    deployed_entrypoint = deployed_parent / "agent_entrypoint.py"
    entrypoint_bytes = b"trusted_entrypoint = True\n"
    deployed_entrypoint.write_bytes(entrypoint_bytes)
    deployed_entrypoint.chmod(0o600)
    source_before = deployed_entrypoint.stat()
    parent_before = deployed_parent.stat()

    api = FakeApi([lease()])
    sandbox = BridgingRuntime(output={"companies": [valid_company(1)]}, calls=0)
    (tmp_path / "work").mkdir()
    config = make_config(tmp_path, api, sandbox)
    config.agent_entrypoint_path = deployed_entrypoint

    assert rn.Runner(config).run_once() == 1

    snapshot = sandbox.entrypoint_snapshots[0]
    assert snapshot["bytes"] == entrypoint_bytes
    assert snapshot["mode"] == 0o444
    assert snapshot["regular"] is True
    assert snapshot["uid"] == os.geteuid()
    assert snapshot["mode"] & stat.S_IROTH
    assert not snapshot["path"].exists()
    source_after = deployed_entrypoint.stat()
    parent_after = deployed_parent.stat()
    assert deployed_entrypoint.read_bytes() == entrypoint_bytes
    assert (
        source_after.st_dev,
        source_after.st_ino,
        source_after.st_uid,
        source_after.st_gid,
        stat.S_IMODE(source_after.st_mode),
        source_after.st_size,
        source_after.st_mtime_ns,
    ) == (
        source_before.st_dev,
        source_before.st_ino,
        source_before.st_uid,
        source_before.st_gid,
        stat.S_IMODE(source_before.st_mode),
        source_before.st_size,
        source_before.st_mtime_ns,
    )
    assert stat.S_IMODE(parent_after.st_mode) == stat.S_IMODE(parent_before.st_mode) == 0o700


@pytest.mark.parametrize("filename", ["lab_arena_checkpoint.py", "lab_arena_codex.py"])
def test_trusted_runtime_helpers_are_staged_read_only(tmp_path, filename):
    source = tmp_path / "trusted.py"
    source.write_bytes(b"trusted_helper = True\n")
    source.chmod(0o600)
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    staged = rn._stage_agent_entrypoint(source, run_dir, filename=filename)
    assert staged.name == filename
    assert staged.read_bytes() == source.read_bytes()
    assert stat.S_IMODE(staged.stat().st_mode) == 0o444
    assert stat.S_IMODE(source.stat().st_mode) == 0o600
    with pytest.raises(rn.RunnerError, match="filename is invalid"):
        rn._stage_agent_entrypoint(source, run_dir, filename="../untrusted.py")


def test_trusted_entrypoint_staging_rejects_symlink_source(tmp_path):
    source = tmp_path / "agent_entrypoint.py"
    source.write_text("trusted_entrypoint = True\n", encoding="utf-8")
    link = tmp_path / "entrypoint-link.py"
    link.symlink_to(source)
    run_dir = tmp_path / "run"
    run_dir.mkdir()

    with pytest.raises(rn.RunnerError, match="could not be staged safely"):
        rn._stage_agent_entrypoint(link, run_dir)

    assert not (run_dir / "agent-entrypoint.py").exists()


def test_trusted_entrypoint_staging_preserves_existing_destination(tmp_path):
    source = tmp_path / "agent_entrypoint.py"
    source.write_text("trusted_entrypoint = True\n", encoding="utf-8")
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    destination = run_dir / "agent-entrypoint.py"
    destination.write_bytes(b"pre-existing-data")

    with pytest.raises(rn.RunnerError, match="could not be staged safely"):
        rn._stage_agent_entrypoint(source, run_dir)

    assert destination.read_bytes() == b"pre-existing-data"


def test_trusted_entrypoint_staging_rejects_fifo_without_blocking(
    tmp_path, monkeypatch
):
    source = tmp_path / "agent-entrypoint.py"
    os.mkfifo(source)
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    real_open = os.open

    def require_nonblocking_source(path, flags, *args, **kwargs):
        if Path(path) == source:
            assert flags & os.O_NONBLOCK
        return real_open(path, flags, *args, **kwargs)

    monkeypatch.setattr(os, "open", require_nonblocking_source)
    with pytest.raises(rn.RunnerError, match="not a bounded regular file"):
        rn._stage_agent_entrypoint(source, run_dir)

    assert not (run_dir / "agent-entrypoint.py").exists()


@pytest.mark.parametrize("kind,expected", [
    ("timeout", "model_timeout"),
    ("invalid_json", "invalid_output"),
    ("unknown_field", "invalid_output"),
    ("no_output", "model_error"),
])
def test_model_failures_map_to_terminal_causes_with_no_output_hash(tmp_path, kind, expected):
    api = FakeApi([lease()])
    if kind == "timeout":
        sandbox = BridgingRuntime(output=None, timed_out=True, exit_code=None)
    elif kind == "invalid_json":
        sandbox = BridgingRuntime(output=b"{not json")
    elif kind == "unknown_field":
        sandbox = BridgingRuntime(output={"companies": [dict(valid_company(1), extra_field="x")]})
    else:
        sandbox = BridgingRuntime(output=None, exit_code=3)
    (tmp_path / "work").mkdir()
    rn.Runner(make_config(tmp_path, api, sandbox)).run_once()
    result = api.completions[0]["body"]["result"]
    assert result["terminal_status"] == expected
    assert api.completions[0]["body"]["output"] is None


@pytest.mark.parametrize("reason", ["sandbox_launch_failed", "sandbox_launcher_signaled"])
def test_runtime_host_error_abandons_the_lease_without_a_model_result(tmp_path, capsys, reason):
    class HostFailureRuntime:
        @staticmethod
        def run_icp(_spec, **_kwargs):
            raise runtime.RuntimeHostError(
                "untrusted subprocess detail: secret-token",
                reason=reason, runsc_path=Path("/usr/local/bin/runsc"),
            )

    api = FakeApi([lease()])
    (tmp_path / "work").mkdir()
    runner_ = rn.Runner(make_config(tmp_path, api, HostFailureRuntime()))

    assert runner_.run_once() == 1
    assert runner_.abandoned == 1
    assert api.completions == []
    assert runner_.completed[0]["error"] == "RuntimeHostError"
    diagnostic = capsys.readouterr().err
    assert "reason=" + reason in diagnostic
    assert "secret-token" not in diagnostic
    assert "secret-token" not in runner_.completed[0]["detail"]


def test_real_broker_openrouter_error_response_maps_to_provider_error_not_model_error(tmp_path):
    """Regression boundary only: this in-process test is not an end-to-end provider run."""

    store = Mock()
    store.reserve_call.side_effect = lambda **request: {
        "status": "reserved", "amount_microusd": request["amount_microusd"]
    }
    store.mark_dispatched.return_value = {"status": "dispatched", "idempotent": False}
    store.settle_call.return_value = {"status": "settled"}
    transport = Mock()
    transport.send.return_value = br.ProviderResponse(
        200,
        {"content-type": "application/json"},
        b'{"error":{"code":429,"message":"upstream temporarily rate-limited"}}',
    )
    price_table = br.validate_price_table({
        "schema_version": br.PRICE_TABLE_SCHEMA_VERSION,
        "fetched_at": "2026-09-02T00:00:00Z",
        "source": br.OPENROUTER_MODELS_URL,
        "models": {
            "openai/gpt-4o-mini": {
                "prompt": "0.00000015", "completion": "0.0000006", "request": "0",
                "image": "0", "web_search": "0", "internal_reasoning": "0",
            }
        },
    })
    provider_broker = br.Broker(
        store=store,
        key_for=lambda _provider: "sk-or-v1-" + "k" * 40,
        price_table=price_table,
        transport=transport,
        funding_source_for=lambda _context: "miner_key",
        credential_for=lambda _context, _provider: "sk-or-v1-" + "k" * 40,
    )
    broker_result = provider_broker.execute(
        br.RunContext(
            run_id="r1", assignment_id=lease()["assignment_id"], icp_position=0,
            lease_token_hash=contracts.document_hash("tok-r1"), miner_hotkey=MINER,
            submission_id="s1", stage=1, round_id=ROUND,
        ),
        operation_id="openrouter.chat",
        parameters={
            "model": "openai/gpt-4o-mini",
            "messages": [{"role": "user", "content": "find fintech companies"}],
            "max_tokens": 32,
        },
        action_sequence=0,
        timeout_ms=5000,
    )
    assert broker_result.status == 502
    assert broker_result.call["error_code"] == "provider_unavailable"
    assert broker_result.call["provider_status"] == 429
    assert broker_result.call["outcome"] == "settled"
    transport.send.assert_called_once()
    assert store.settle_call.call_args.kwargs["actual_microusd"] == 0
    store.mark_uncertain.assert_not_called()

    class ProviderFailureRuntime(BridgingRuntime):
        def run_icp(self, spec, **_):
            self.specs.append(spec)
            os.environ[shim.WORKER_SOCKET_ENV] = str(spec.socket_path)
            try:
                status, _headers, body = shim.dispatch(
                    "openrouter.chat",
                    {
                        "model": "openai/gpt-4o-mini",
                        "messages": [{"role": "user", "content": "find fintech companies"}],
                        "max_tokens": 32,
                    },
                    5000,
                )
            finally:
                os.environ.pop(shim.WORKER_SOCKET_ENV, None)
            assert status == 502 and json.loads(body) == {"error": {"code": "provider_unavailable"}}
            return runtime.fake_result(exit_code=1, output_bytes=None, stderr=b"model raised provider error")

    api = FakeApi([lease()], broker_documents=[broker_result.to_document()])
    (tmp_path / "work").mkdir()
    runner_ = rn.Runner(make_config(tmp_path, api, ProviderFailureRuntime()))
    assert runner_.run_once() == 1 and runner_.abandoned == 0
    result = contracts.validate_run_result(api.completions[0]["body"]["result"])
    assert result["terminal_status"] == "provider_error"
    assert result["resource_summary"]["provider_call_count"] == 1
    assert api.completions[0]["body"]["output"] is None


def test_gateway_provider_failure_records_host_infrastructure_summary(tmp_path):
    class UnavailableApi(FakeApi):
        def provider(self, run_id, lease_token, frame):
            raise rn.RunnerError("synthetic gateway 503", http_status=503)

    state = rn.RunState(lease=lease("r1"), lease_token="tok-r1")
    server = rn.WorkerSocketServer(tmp_path / "worker.sock", UnavailableApi([]), state)
    frame = shim.build_operation_frame(
        "deepline.execute",
        {"tool": "exa_search", "payload": {"query": "x"}},
        1000,
    )

    assert json.loads(server.handle_frame(frame)) == {
        "error": "worker_unavailable"
    }
    assert state.calls == [
        {
            "operation_id": "deepline.execute",
            "action_sequence": 0,
            "outcome": "unknown",
            "error_code": "broker_unavailable",
        }
    ]


@pytest.mark.parametrize(
    ("valid_output", "expected_terminal"),
    [(False, "provider_error"), (True, "accepted")],
)
def test_committed_dispatch_response_loss_maps_real_broker_run_to_provider_error(
    tmp_path, valid_output, expected_terminal
):
    from tests.lab_arena.test_lab_arena_broker import (
        CONTEXT,
        FakeLedgerStore,
        FakeTransport,
        make_broker,
    )

    class CommitThenLoseStore(FakeLedgerStore):
        def mark_dispatched(self, **kwargs):
            result = super().mark_dispatched(**kwargs)
            raise br.ArenaStoreUnavailable("synthetic committed response loss")

    provider_broker, store, transport = make_broker(
        store=CommitThenLoseStore(),
        transport=FakeTransport([(200, {"results": []})]),
    )

    class BrokerApi(FakeApi):
        def provider(self, run_id, lease_token, frame):
            try:
                return provider_broker.execute(
                    CONTEXT,
                    operation_id=frame["operation_id"],
                    parameters=frame["parameters"],
                    action_sequence=frame["action_sequence"],
                    timeout_ms=frame["timeout_ms"],
                ).to_document()
            except br.ArenaStoreUnavailable as exc:
                raise rn.RunnerError("synthetic gateway 503", http_status=503) from exc

    class NoOutputRuntime(BridgingRuntime):
        def run_icp(self, spec, **_):
            self.specs.append(spec)
            os.environ[shim.WORKER_SOCKET_ENV] = str(spec.socket_path)
            try:
                try:
                    status, _headers, body = shim.dispatch(
                        "deepline.execute",
                        {"tool": "exa_search", "payload": {"query": "x"}},
                        1000,
                    )
                except (shim.ShimTransportError, shim.ShimProviderError):
                    pass
                else:
                    assert status == 502
                    assert json.loads(body) == {
                        "error": {"code": "provider_unavailable"}
                    }
            finally:
                os.environ.pop(shim.WORKER_SOCKET_ENV, None)
            output = (
                json.dumps({"companies": [valid_company(1)]}).encode()
                if valid_output
                else None
            )
            return runtime.fake_result(
                exit_code=0 if valid_output else 1,
                output_bytes=output,
            )

    api = BrokerApi([lease()])
    (tmp_path / "work").mkdir()
    assert rn.Runner(make_config(tmp_path, api, NoOutputRuntime())).run_once() == 1

    result = contracts.validate_run_result(api.completions[0]["body"]["result"])
    assert result["terminal_status"] == expected_terminal
    assert result["resource_summary"]["provider_call_count"] == 1
    assert transport.sent == []
    # The host classification changes, but ambiguous accounting stays open for
    # the existing lease-expiry recovery. No handler claims dispatch ownership.
    assert next(iter(store.calls.values()))["kind"] == "dispatch"


def test_run_once_respects_max_claims_and_images_export_once(tmp_path, monkeypatch):
    monkeypatch.setattr(rn.shutil, "disk_usage", lambda _path: SimpleNamespace(free=0))
    leases = [lease("r%d" % i, i) for i in range(5)]
    api = FakeApi(leases)
    exports = []
    cache = FakeExportImageCache(tmp_path / "images", lambda reference, digest, target: exports.append(digest) or (target / "rootfs").mkdir())
    (tmp_path / "work").mkdir()
    config = make_config(tmp_path, api, BridgingRuntime(output={"companies": [valid_company(1)]}), parallel=3)
    config.image_cache = cache
    runner_ = rn.Runner(config)
    assert runner_.run_once(max_claims=3) == 3
    assert exports == [IMAGE]
    assert len(api.source_requests) == 1
    assert runner_.run_once() == 2 and len(api.completions) == 5
    assert runner_.run_once() == 0
    assert all(c["body"]["declared_parallelism"] == 3 for c in api.claims)
    assert all(
        c["body"]["checkpoint_deadline_policy"]
        == contracts.CHECKPOINT_DEADLINE_POLICY
        for c in api.claims
    )
    assert all(
        c["body"]["checkpoint_deadline_policies"]
        == list(contracts.CHECKPOINT_DEADLINE_POLICIES)
        for c in api.claims
    )
    assert all(
        c["body"]["output_schema_versions"]
        == sorted(rn.SUPPORTED_OUTPUT_SCHEMA_VERSIONS)
        for c in api.claims
    )
    assert all(
        c["body"]["evidence_judgment_policies"] == ["evidence_judgment_v2"]
        for c in api.claims
    )


def test_run_once_refills_a_slot_before_a_slow_lease_finishes(tmp_path):
    api = FakeApi([lease("slow", 0), lease("quick", 1), lease("queued", 2)])
    (tmp_path / "work").mkdir()
    runner_ = rn.Runner(
        make_config(tmp_path, api, BridgingRuntime(calls=0), parallel=2)
    )
    slow_release = threading.Event()
    quick_release = threading.Event()
    queued_started = threading.Event()
    slots_full = threading.Event()
    state_lock = threading.Lock()
    active = 0
    max_active = 0

    real_slots = runner_._slots

    class ObservableSlots:
        def acquire(self, *args, **kwargs):
            acquired = real_slots.acquire(*args, **kwargs)
            if not acquired:
                slots_full.set()
            return acquired

        def release(self):
            real_slots.release()

    runner_._slots = ObservableSlots()

    def run_lease(run_lease):
        nonlocal active, max_active
        with state_lock:
            active += 1
            max_active = max(max_active, active)
        try:
            if run_lease["run_id"] == "slow":
                assert slow_release.wait(timeout=3)
            elif run_lease["run_id"] == "quick":
                assert quick_release.wait(timeout=3)
            elif run_lease["run_id"] == "queued":
                queued_started.set()
        finally:
            with state_lock:
                active -= 1
            runner_._slots.release()

    runner_._run_lease = run_lease
    caller = ThreadPoolExecutor(max_workers=1)
    try:
        result = caller.submit(runner_.run_once, max_claims=3)
        assert slots_full.wait(timeout=2)
        quick_release.set()
        assert queued_started.wait(timeout=2)
        assert not result.done()
        slow_release.set()
        assert result.result(timeout=2) == 3
        assert max_active == 2
        assert [item["body"]["declared_parallelism"] for item in api.claims] == [2, 2, 2]
    finally:
        quick_release.set()
        slow_release.set()
        caller.shutdown(wait=True)
        runner_.close()


def test_run_once_claims_retry_created_after_an_idle_response(tmp_path):
    class RetryApi(FakeApi):
        def __init__(self):
            super().__init__([lease("slow", 0), lease("long", 1)])
            self.idle_seen = threading.Event()

        def claim(self, envelope):
            with self.lock:
                response = super().claim(envelope)
            if response.get("status") == "no_pending":
                self.idle_seen.set()
            return response

    api = RetryApi()
    (tmp_path / "work").mkdir()
    config = make_config(tmp_path, api, BridgingRuntime(calls=0), parallel=3)
    config.claim_poll_seconds = 0.1
    runner_ = rn.Runner(config)
    existing_release = threading.Event()
    retry_started = threading.Event()

    def run_lease(run_lease):
        try:
            if run_lease["run_id"] in ("slow", "long"):
                assert existing_release.wait(timeout=3)
            elif run_lease["run_id"] == "retry":
                retry_started.set()
        finally:
            runner_._slots.release()

    runner_._run_lease = run_lease
    caller = ThreadPoolExecutor(max_workers=1)
    try:
        result = caller.submit(runner_.run_once, max_claims=3)
        assert api.idle_seen.wait(timeout=2)
        time.sleep(0.05)
        assert len(api.claims) == 3  # two leases and one bounded idle check
        with api.lock:
            api.leases.append(lease("retry", 0))
        assert retry_started.wait(timeout=2)
        assert not existing_release.is_set()
        existing_release.set()
        assert result.result(timeout=2) == 3
        assert [item["run_id"] for item in api.leases] == []
    finally:
        existing_release.set()
        caller.shutdown(wait=True)
        runner_.close()


def test_run_once_checks_later_round_before_waiting_to_rescan(tmp_path):
    class RoundApi(FakeApi):
        def __init__(self):
            super().__init__([])
            self.available = {
                "old-round": [dict(lease("old", 0), round_id="old-round")],
                "new-round": [dict(lease("new", 1), round_id="new-round")],
            }

        def claim(self, envelope):
            self.claims.append(envelope)
            leases = self.available[envelope["round_id"]]
            return leases.pop(0) if leases else {"status": "no_pending"}

    api = RoundApi()
    (tmp_path / "work").mkdir()
    runner_ = rn.Runner(
        make_config(tmp_path, api, BridgingRuntime(calls=0), parallel=2)
    )
    runner_._round_ids = ["old-round", "new-round"]
    old_release = threading.Event()
    new_started = threading.Event()

    def run_lease(run_lease):
        try:
            if run_lease["run_id"] == "old":
                assert old_release.wait(timeout=3)
            else:
                new_started.set()
        finally:
            runner_._slots.release()

    runner_._run_lease = run_lease
    caller = ThreadPoolExecutor(max_workers=1)
    try:
        result = caller.submit(runner_.run_once, max_claims=2)
        assert new_started.wait(timeout=2)
        assert not result.done()
        old_release.set()
        assert result.result(timeout=2) == 2
        assert [claim["round_id"] for claim in api.claims] == [
            "old-round",
            "old-round",
            "new-round",
        ]
    finally:
        old_release.set()
        caller.shutdown(wait=True)
        runner_.close()


@pytest.mark.parametrize("older_eligible", [True, False])
def test_run_once_rechecks_older_round_at_next_free_slot(tmp_path, older_eligible):
    class RoundApi(FakeApi):
        def __init__(self):
            super().__init__([])
            self.retry_due = False
            self.old_taken = False
            self.new_count = 0

        def claim(self, envelope):
            self.claims.append(envelope)
            rid = envelope["round_id"]
            if rid == "old-round":
                if older_eligible and self.retry_due and not self.old_taken:
                    self.old_taken = True
                    return dict(lease("old-retry", 0), round_id=rid, kind="score")
                return {"status": "no_pending"}
            self.new_count += 1
            return dict(lease("new-" + str(self.new_count), 0), round_id=rid)

    api = RoundApi()
    (tmp_path / "work").mkdir()
    worker = rn.Runner(make_config(tmp_path, api, BridgingRuntime(calls=0), parallel=2))
    worker._round_ids = ["old-round", "new-round"]
    slow_started = threading.Event()
    quick_started = threading.Event()
    quick_release = threading.Event()
    slow_release = threading.Event()
    replacement_started = threading.Event()
    finished = []

    def run_lease(row):
        try:
            if row["run_id"] == "new-1":
                slow_started.set()
                assert slow_release.wait(timeout=3)
            elif row["run_id"] == "new-2":
                quick_started.set()
                assert quick_release.wait(timeout=3)
                api.retry_due = True
            else:
                replacement_started.set()
            finished.append(row["run_id"])
        finally:
            worker._slots.release()

    worker._run_lease = run_lease
    caller = ThreadPoolExecutor(max_workers=1)
    try:
        result = caller.submit(worker.run_once, max_claims=3)
        assert slow_started.wait(timeout=2)
        assert quick_started.wait(timeout=2)
        quick_release.set()
        assert replacement_started.wait(timeout=2)
        assert not slow_release.is_set() and not result.done()
        assert [row["round_id"] for row in api.claims] == (
            ["old-round", "new-round", "new-round", "old-round"]
            + ([] if older_eligible else ["new-round"])
        )
        slow_release.set()
        assert result.result(timeout=2) == 3
        expected = {"new-1", "new-2", "old-retry" if older_eligible else "new-3"}
        assert set(finished) == expected and len(finished) == 3
    finally:
        quick_release.set()
        slow_release.set()
        caller.shutdown(wait=True)
        worker.close()


@pytest.mark.parametrize("change", ["older", "newer", "ended", "error", "stop", "discovery-stop", "cap", "pinned", "early"])
def test_run_once_discovers_round_changes_before_refill(tmp_path, monkeypatch, change):
    old_round = "arena-2026-09-01"
    later_round = "arena-2026-09-03"
    replacement_started = threading.Event()
    initial_full = threading.Event()
    quick_release = threading.Event()
    slow_release = threading.Event()
    stop = threading.Event()
    now = [0.0]

    class RoundApi(FakeApi):
        def __init__(self):
            super().__init__([])
            self.polls = 0
            self.verified = []
            self.changed = False
            self.count = 0

        def current(self):
            self.polls += 1
            if self.changed and change == "error":
                raise rn.RunnerError("discovery unavailable", http_status=503)
            if self.changed and change == "discovery-stop":
                stop.set()
            ids = [ROUND]
            if self.changed:
                if change == "older":
                    ids = [old_round, ROUND]
                elif change == "newer":
                    ids = [ROUND, later_round]
                elif change == "ended":
                    ids = []
            return {"running_rounds": [
                {"round_id": rid, "status": "stage2_scoring"} for rid in ids
            ]}

        def round(self, round_id):
            self.verified.append(round_id)
            return {"round_id": round_id, "configuration": {"schedule": {}}}

        def claim(self, envelope):
            self.claims.append(envelope)
            rid = envelope["round_id"]
            if rid == ROUND:
                self.count += 1
                if self.count > 2 and change == "newer":
                    return {"status": "no_pending"}
                run_id = "new-" + str(self.count)
            else:
                run_id = "discovered"
            return dict(lease(run_id, 0), round_id=rid)

    api = RoundApi()
    (tmp_path / "work").mkdir()
    config = make_config(tmp_path, api, BridgingRuntime(calls=0), parallel=2)
    config.round_id = ROUND if change == "pinned" else None
    config.claim_poll_seconds = 0.01
    worker = rn.Runner(config)
    # Keep production's monotonic cadence without a real one-second sleep.
    monkeypatch.setattr(rn, "time", SimpleNamespace(monotonic=lambda: now[0]))
    real_slots = worker._slots

    class ObservableSlots:
        def acquire(self, *args, **kwargs):
            acquired = real_slots.acquire(*args, **kwargs)
            if not acquired:
                initial_full.set()
            return acquired

        def release(self):
            real_slots.release()

    worker._slots = ObservableSlots()
    finished = []
    replays = []
    worker._replay_pending_completions = lambda: replays.append(True)

    def run_lease(row):
        try:
            if row["run_id"] == "new-1":
                assert slow_release.wait(timeout=3)
            elif row["run_id"] == "new-2":
                # Both claims have reached their workers. Cap mode then drains.
                if change == "cap":
                    initial_full.set()
                assert quick_release.wait(timeout=3)
            else:
                replacement_started.set()
            finished.append(row["run_id"])
        finally:
            worker._slots.release()

    worker._run_lease = run_lease
    caller = ThreadPoolExecutor(max_workers=1)
    try:
        result = caller.submit(worker.run_once, max_claims=2 if change == "cap" else 3,
                               stop_event=stop)
        assert initial_full.wait(timeout=2)
        assert api.polls == (0 if change == "pinned" else 1)
        # Full slots do not poll current again, even when discovery is due.
        now[0] = 0.5 if change == "early" else 2.0
        time.sleep(0.03)
        assert api.polls == (0 if change == "pinned" else 1)
        api.changed = True
        if change == "stop":
            stop.set()
        quick_release.set()
        if change in {"older", "newer", "pinned", "early"}:
            assert replacement_started.wait(timeout=2)
            expected = old_round if change == "older" else later_round if change == "newer" else ROUND
            assert api.claims[-1]["round_id"] == expected
            if change in {"older", "newer"}:
                assert api.verified == [ROUND, expected]
        else:
            # Discovery failure or an ended round must drain accepted work.
            assert not replacement_started.wait(timeout=0.05)
            assert len(api.claims) == 2
        assert not slow_release.is_set() and not result.done()
        replay_count = len(replays)
        time.sleep(0.03)
        assert len(replays) > replay_count  # outbox delivery continues during drain
        slow_release.set()
        assert result.result(timeout=2) == (3 if change in {"older", "newer", "pinned", "early"} else 2)
        assert len(finished) == (3 if replacement_started.is_set() else 2)
        assert api.polls == (0 if change == "pinned" else 1 if change in {"stop", "cap", "early"} else 2)
        assert worker._slots.acquire(blocking=False)
        assert worker._slots.acquire(blocking=False)
        worker._slots.release()
        worker._slots.release()
    finally:
        quick_release.set()
        slow_release.set()
        caller.shutdown(wait=True)
        worker.close()


def test_run_once_unchanged_discovery_preserves_position_after_slow_empty_claim(tmp_path, monkeypatch):
    old_round = "arena-2026-09-01"
    now = [0.0]

    class RoundApi(FakeApi):
        def __init__(self):
            super().__init__([])
            self.polls = 0

        def current(self):
            self.polls += 1
            if self.polls > 5:
                # Bound a broken restart loop so the regression cannot hang.
                return {"running_rounds": []}
            return {"running_rounds": [
                {"round_id": rid, "status": "stage2_scoring"}
                for rid in [old_round, ROUND]
            ]}

        def round(self, round_id):
            return {"round_id": round_id, "configuration": {"schedule": {}}}

        def claim(self, envelope):
            self.claims.append(envelope)
            if envelope["round_id"] == old_round:
                now[0] += 2.0  # an empty RPC takes longer than discovery cadence
                return {"status": "no_pending"}
            return lease("later-work", 0)

    api = RoundApi()
    (tmp_path / "work").mkdir()
    config = make_config(tmp_path, api, BridgingRuntime(calls=0))
    config.round_id = None
    config.claim_poll_seconds = 0.01
    worker = rn.Runner(config)
    monkeypatch.setattr(rn, "time", SimpleNamespace(monotonic=lambda: now[0]))
    finished = []

    def run_lease(row):
        finished.append(row["run_id"])
        worker._slots.release()

    worker._run_lease = run_lease
    try:
        assert worker.run_once(max_claims=1) == 1
        assert [row["round_id"] for row in api.claims] == [old_round, ROUND]
        assert api.polls == 2
        assert finished == ["later-work"]
    finally:
        worker.close()


def test_run_once_releases_slot_on_unexpected_refill_discovery_error(tmp_path, monkeypatch):
    now = [0.0]

    class RoundApi(FakeApi):
        def __init__(self):
            super().__init__([lease("first", 0), lease("second", 1)])
            self.polls = 0

        def current(self):
            self.polls += 1
            if self.polls > 1:
                raise ValueError("unexpected discovery metadata failure")
            return {"running_rounds": [{"round_id": ROUND, "status": "stage2_scoring"}]}

        def round(self, round_id):
            return {"round_id": round_id, "configuration": {"schedule": {}}}

    api = RoundApi()
    (tmp_path / "work").mkdir()
    config = make_config(tmp_path, api, BridgingRuntime(calls=0))
    config.round_id = None
    config.claim_poll_seconds = 0.01
    worker = rn.Runner(config)
    monkeypatch.setattr(rn, "time", SimpleNamespace(monotonic=lambda: now[0]))

    def run_lease(row):
        now[0] = 2.0
        worker._slots.release()

    worker._run_lease = run_lease
    try:
        with pytest.raises(ValueError, match="unexpected discovery metadata failure"):
            worker.run_once(max_claims=2)
        assert len(api.claims) == 1
        assert worker._slots.acquire(blocking=False)
        worker._slots.release()
    finally:
        worker.close()


def test_run_once_stop_prevents_refill_after_idle(tmp_path):
    class RetryApi(FakeApi):
        def __init__(self):
            super().__init__([lease("slow", 0), lease("long", 1)])
            self.idle_seen = threading.Event()

        def claim(self, envelope):
            with self.lock:
                response = super().claim(envelope)
            if response.get("status") == "no_pending":
                self.idle_seen.set()
            return response

    api = RetryApi()
    (tmp_path / "work").mkdir()
    config = make_config(tmp_path, api, BridgingRuntime(calls=0), parallel=3)
    config.claim_poll_seconds = 0.1
    runner_ = rn.Runner(config)
    existing_release = threading.Event()
    retry_started = threading.Event()

    def run_lease(run_lease):
        try:
            if run_lease["run_id"] in ("slow", "long"):
                assert existing_release.wait(timeout=3)
            elif run_lease["run_id"] == "retry":
                retry_started.set()
        finally:
            runner_._slots.release()

    runner_._run_lease = run_lease
    stop = threading.Event()
    caller = ThreadPoolExecutor(max_workers=1)
    try:
        result = caller.submit(runner_.run_once, max_claims=3, stop_event=stop)
        assert api.idle_seen.wait(timeout=2)
        stop.set()
        with api.lock:
            api.leases.append(lease("retry", 0))
        existing_release.set()
        assert result.result(timeout=2) == 2
        assert not retry_started.is_set()
        assert [item["run_id"] for item in api.leases] == ["retry"]
    finally:
        stop.set()
        existing_release.set()
        caller.shutdown(wait=True)
        runner_.close()


def test_run_once_returns_when_its_only_slot_is_already_occupied(tmp_path):
    api = FakeApi([])
    (tmp_path / "work").mkdir()
    runner_ = rn.Runner(
        make_config(tmp_path, api, BridgingRuntime(calls=0), parallel=1)
    )
    assert runner_._slots.acquire(blocking=False)
    caller = ThreadPoolExecutor(max_workers=1)
    try:
        result = caller.submit(runner_.run_once)
        assert result.result(timeout=1) == 0
        assert api.claims == []
    finally:
        runner_._slots.release()
        caller.shutdown(wait=True)
        runner_.close()


@pytest.mark.parametrize("failure", ("http_500", "read_timeout"))
def test_committed_claim_response_failure_replays_same_envelope_and_runs_once(
    tmp_path, monkeypatch, failure
):
    class Response:
        def __init__(self, status_code, document=None):
            self.status_code = status_code
            self._document = document

        def json(self):
            return self._document

    class CommittedClaimClient:
        def __init__(self):
            self.contents = []
            self.allocations = 0

        def post(self, url, **kwargs):
            assert url == "http://localhost/arena/v1/runs/claim"
            self.contents.append(kwargs["content"])
            if len(self.contents) == 1:
                # The service committed this lease before its response was lost.
                self.allocations += 1
                if failure == "http_500":
                    return Response(500)
                raise httpx.ReadTimeout(
                    "response timed out",
                    request=httpx.Request("POST", url),
                )
            return Response(200, lease())

        def close(self):
            return None

    class ClaimRetryApi(FakeApi):
        def __init__(self, client):
            super().__init__([])
            self.claim_client = rn.HttpArenaApiClient(
                "http://localhost", client=client
            )

        def claim(self, envelope):
            self.claims.append(envelope)
            return self.claim_client.claim(envelope)

    client = CommittedClaimClient()
    api = ClaimRetryApi(client)
    sandbox = BridgingRuntime(
        output={"companies": [valid_company(1)]}, calls=0
    )
    config = make_config(tmp_path, api, sandbox)
    config.claim_retry_seconds = (2.0, 5.0)
    sleeps = []
    monkeypatch.setattr(rn.time, "sleep", sleeps.append)
    (tmp_path / "work").mkdir()

    runner_ = rn.Runner(config)
    assert runner_.run_once(max_claims=1) == 1

    assert sleeps == [2.0]
    assert client.allocations == 1
    assert len(client.contents) == 2
    assert client.contents[0] == client.contents[1]
    assert len(api.claims) == 2 and api.claims[0] is api.claims[1]
    assert len(sandbox.specs) == 1
    assert len(api.completions) == 1
    assert runner_.completed == [
        {"run_id": "r1", "result": {"status": "accepted"}}
    ]


@pytest.mark.parametrize(
    "response",
    (
        {"status": "no_pending"},
        {"status": "no_work"},
        {"status": "rejected", "detail": "round closed"},
    ),
)
def test_terminal_claim_response_is_not_retried_and_releases_slot(
    tmp_path, monkeypatch, response
):
    class ClaimDocumentApi(FakeApi):
        def claim(self, envelope):
            self.claims.append(envelope)
            return response

    api = ClaimDocumentApi([])
    sandbox = BridgingRuntime(output={"companies": [valid_company(1)]}, calls=0)
    config = make_config(tmp_path, api, sandbox, parallel=2)
    sleeps = []
    monkeypatch.setattr(rn.time, "sleep", sleeps.append)
    (tmp_path / "work").mkdir()
    runner_ = rn.Runner(config)

    assert runner_.run_once() == 0
    assert len(api.claims) == 1
    assert sleeps == []
    assert sandbox.specs == []
    assert runner_._slots.acquire(blocking=False)
    assert runner_._slots.acquire(blocking=False)
    runner_._slots.release()
    runner_._slots.release()


def test_claim_retry_exhaustion_fails_closed_and_releases_slot(
    tmp_path, monkeypatch
):
    class UnavailableClaimApi(FakeApi):
        def claim(self, envelope):
            self.claims.append(envelope)
            raise rn.RunnerError("Arena API failed: HTTP 500")

    api = UnavailableClaimApi([])
    sandbox = BridgingRuntime(output={"companies": [valid_company(1)]}, calls=0)
    config = make_config(tmp_path, api, sandbox, parallel=2)
    config.claim_retry_seconds = (2.0, 5.0)
    sleeps = []
    monkeypatch.setattr(rn.time, "sleep", sleeps.append)
    (tmp_path / "work").mkdir()
    runner_ = rn.Runner(config)

    assert runner_.run_once() == 0
    assert sleeps == [2.0, 5.0]
    assert len(api.claims) == 3
    assert all(item is api.claims[0] for item in api.claims)
    assert sandbox.specs == []
    assert api.completions == []
    assert runner_._slots.acquire(blocking=False)
    assert runner_._slots.acquire(blocking=False)
    runner_._slots.release()
    runner_._slots.release()


def test_image_cache_evicts_only_idle_images_and_cleans_rejected_exports(tmp_path):
    first = "sha256:" + "1" * 64
    second = "sha256:" + "2" * 64

    def exporter(_reference, digest, target):
        rootfs = target / "rootfs"
        rootfs.mkdir()
        (rootfs / "digest").write_text(digest, encoding="utf-8")

    cache = rn.ImageCache(tmp_path / "images", exporter, max_entries=1, max_bytes=1024 * 1024)
    with cache.acquire(first) as first_rootfs:
        assert first_rootfs.is_dir()
        with pytest.raises(rn.RunnerError, match="capacity is in use"):
            with cache.acquire(second):
                pass
        assert first_rootfs.is_dir()
        assert not (tmp_path / "images" / second.replace(":", "-")).exists()
    with cache.acquire(second) as second_rootfs:
        assert second_rootfs.is_dir()
        assert not (tmp_path / "images" / first.replace(":", "-")).exists()

    oversized = rn.ImageCache(tmp_path / "small", exporter, max_entries=1, max_bytes=1)
    with pytest.raises(rn.RunnerError, match="exceeds runner cache capacity"):
        oversized.rootfs_for(first)
    assert list((tmp_path / "small").iterdir()) == []


def test_image_cache_reclaims_idle_lru_before_disk_pressured_export(tmp_path, monkeypatch):
    monkeypatch.setattr(rn.shutil, "disk_usage", lambda _path: SimpleNamespace(free=10**15))
    digests = ["sha256:" + character * 64 for character in "123"]
    exports = []

    def exporter(_reference, digest, target):
        exports.append(digest)
        (target / "rootfs").mkdir()

    monkeypatch.setattr(rn.shutil, "disk_usage", lambda _path: SimpleNamespace(free=64 * 1024**3))
    cache = rn.ImageCache(tmp_path / "images", exporter)
    cache.rootfs_for(digests[0])
    cache.rootfs_for(digests[1])
    cache.rootfs_for(digests[0])  # The second image is now least recently used.
    second_target = tmp_path / "images" / digests[1].replace(":", "-")
    required = min(cache._max_bytes, rn.images.DEFAULT_MAX_ROOTFS_BYTES) + rn.images.DEFAULT_MAX_IMAGE_BYTES
    monkeypatch.setattr(
        rn.shutil,
        "disk_usage",
        lambda _path: SimpleNamespace(free=required - 1 if second_target.exists() else required),
    )

    cache.rootfs_for(digests[2])

    assert exports == digests
    assert not second_target.exists()
    assert cache.rootfs_for(digests[0]).is_dir()
    assert exports == digests


def test_image_cache_disk_pressure_preserves_active_images_and_fails_before_export(tmp_path, monkeypatch):
    monkeypatch.setattr(rn.shutil, "disk_usage", lambda _path: SimpleNamespace(free=10**15))
    first = "sha256:" + "1" * 64
    second = "sha256:" + "2" * 64
    third = "sha256:" + "3" * 64
    exports = []

    def exporter(_reference, digest, target):
        exports.append(digest)
        (target / "rootfs").mkdir()

    monkeypatch.setattr(rn.shutil, "disk_usage", lambda _path: SimpleNamespace(free=64 * 1024**3))
    cache = rn.ImageCache(tmp_path / "images", exporter)
    with cache.acquire(first) as active_rootfs:
        cache.rootfs_for(second)
        monkeypatch.setattr(rn.shutil, "disk_usage", lambda _path: SimpleNamespace(free=0))
        assert cache.rootfs_for(first) == active_rootfs
        with pytest.raises(rn.RunnerError, match="insufficient disk space"):
            cache.rootfs_for(third)
        assert active_rootfs.is_dir()
        assert second not in cache._ready
        assert third not in cache._ready
        assert exports == [first, second]


def test_image_cache_export_error_is_not_retried_and_partial_target_is_removed(tmp_path, monkeypatch):
    digest = "sha256:" + "4" * 64
    exports = []

    def exporter(_reference, _digest, target):
        exports.append(_digest)
        (target / "rootfs").mkdir()
        raise ValueError("bad image layer")

    monkeypatch.setattr(rn.shutil, "disk_usage", lambda _path: SimpleNamespace(free=10**15))
    cache = rn.ImageCache(tmp_path / "images", exporter)
    with pytest.raises(ValueError, match="bad image layer"):
        cache.rootfs_for(digest)
    assert exports == [digest]
    assert list((tmp_path / "images").iterdir()) == []


def test_source_cache_extracts_once_and_installs_optional_binary_dependencies(tmp_path):
    payload = _source_archive_with_requirements("pydantic-ai==1.0.0\n")
    submission_id = "sub-first"
    fetches = []
    installs = []

    def fetch(run_id, lease_token):
        fetches.append((run_id, lease_token))
        return payload

    def install(requirements, target):
        installs.append(requirements.read_text(encoding="utf-8"))
        (target / "installed.py").write_text("VALUE = 1\n", encoding="utf-8")

    cache = rn.SourceCache(tmp_path / "sources", fetch, dependency_installer=install)
    arguments = ("run-1", "a" * 64, SOURCE_REF, submission_id, len(payload))
    with cache.acquire(*arguments) as (source, dependencies):
        assert (source / "harness.py").is_file()
        assert (dependencies / "installed.py").is_file()
    cache = rn.SourceCache(tmp_path / "sources", fetch, dependency_installer=install)
    with cache.acquire("run-2", "b" * 64, SOURCE_REF, submission_id, len(payload)):
        pass
    second_submission_id = "sub-second"
    with cache.acquire("run-3", "c" * 64, SOURCE_REF, second_submission_id, len(payload)):
        pass
    assert fetches == [("run-1", "a" * 64), ("run-3", "c" * 64)]
    assert installs == ["pydantic-ai==1.0.0\n"] * 2
    assert (tmp_path / "sources" / ("submission-" + submission_id)).is_dir()
    assert (tmp_path / "sources" / ("submission-" + second_submission_id)).is_dir()


def test_source_cache_prepares_different_bundles_in_parallel(tmp_path):
    payloads = {
        "run-1": _source_archive_with_requirements("package-one==1.0.0\n"),
        "run-2": _source_archive_with_requirements("package-two==1.0.0\n"),
    }
    barrier = threading.Barrier(2)

    def fetch(run_id, _lease_token):
        return payloads[run_id]

    def install(_requirements, target):
        barrier.wait(timeout=2)
        (target / "installed.py").write_text("VALUE = 1\n", encoding="utf-8")

    cache = rn.SourceCache(
        tmp_path / "sources", fetch, dependency_installer=install
    )

    def prepare(run_id):
        payload = payloads[run_id]
        with cache.acquire(
            run_id, "a" * 64, SOURCE_REF, "submission-" + run_id, len(payload)
        ) as paths:
            assert (paths[0] / "harness.py").is_file()

    with ThreadPoolExecutor(max_workers=2) as pool:
        futures = [pool.submit(prepare, run_id) for run_id in sorted(payloads)]
        for future in futures:
            future.result(timeout=3)


def test_binary_requirement_install_rejects_urls_options_and_source_builds(
    tmp_path, monkeypatch
):
    requirements = tmp_path / "requirements.txt"
    target = tmp_path / "deps"
    target.mkdir()
    for unsafe in ("-r other.txt\n", "agent @ https://example.test/a.whl\n", "../agent\n"):
        requirements.write_text(unsafe, encoding="utf-8")
        with pytest.raises(rn.RunnerError, match="package names and version constraints"):
            rn.install_binary_requirements(requirements, target)

    calls = []
    requirements.write_text("pydantic-ai==1.0.0\n", encoding="utf-8")
    monkeypatch.setattr(
        rn.subprocess,
        "run",
        lambda command, **kwargs: calls.append((command, kwargs))
        or type("Result", (), {"returncode": 0})(),
    )
    rn.install_binary_requirements(requirements, target)
    mount_command, mount_kwargs = calls[0]
    command, kwargs = next(call for call in calls if "pip" in call[0])
    assert mount_command[:3] == ["mount", "-t", "tmpfs"]
    assert "size=%d" % rn.MAX_DEPENDENCY_WORKSPACE_BYTES in mount_command[4]
    assert rn.MAX_DEPENDENCY_WORKSPACE_BYTES == 1024 * 1024 * 1024
    assert rn.MAX_DEPENDENCY_BYTES == 512 * 1024 * 1024
    assert rn.MAX_DEPENDENCY_FILES == 20_000
    assert mount_kwargs["timeout"] == rn.DEPENDENCY_MOUNT_TIMEOUT_SECONDS
    assert "--only-binary=:all:" in command
    assert "--no-deps" not in command and "--no-compile" in command
    assert kwargs["timeout"] == rn.DEPENDENCY_INSTALL_TIMEOUT_SECONDS
    assert Path(kwargs["env"]["HOME"]).parent.name.startswith("lab-arena-deps-")
    assert Path(kwargs["env"]["TMPDIR"]).parent == Path(kwargs["env"]["HOME"]).parent
    assert calls[-1][0][0] == "umount"


def test_binary_requirement_install_retries_timeout_with_a_clean_target(
    tmp_path, monkeypatch
):
    requirements = tmp_path / "requirements.txt"
    requirements.write_text("pydantic-ai==1.0.0\n", encoding="utf-8")
    target = tmp_path / "deps"
    target.mkdir()
    pip_calls = 0

    def run(command, **kwargs):
        nonlocal pip_calls
        if "pip" not in command:
            return type("Result", (), {"returncode": 0})()
        pip_calls += 1
        assert Path(kwargs["stderr"].name).parent == Path(kwargs["env"]["TMPDIR"])
        install_target = Path(command[command.index("--target") + 1])
        if pip_calls == 1:
            (install_target / "partial.py").write_text("partial\n", encoding="utf-8")
            raise subprocess.TimeoutExpired(command, kwargs["timeout"])
        assert not (install_target / "partial.py").exists()
        (install_target / "installed.py").write_text("complete\n", encoding="utf-8")
        return type("Result", (), {"returncode": 0})()

    monkeypatch.setattr(rn.subprocess, "run", run)

    rn.install_binary_requirements(requirements, target)

    assert pip_calls == 2
    assert (target / "installed.py").read_text(encoding="utf-8") == "complete\n"
    assert not (target / "partial.py").exists()


@pytest.mark.parametrize(
    ("failure_factory", "failure_kind"),
    (
        (
            lambda command, timeout: subprocess.TimeoutExpired(command, timeout),
            "timeout",
        ),
        (
            lambda _command, _timeout: OSError("private detail"),
            "installer_error",
        ),
    ),
)
def test_binary_requirement_install_classifies_persistent_transient_failure(
    tmp_path, monkeypatch, failure_factory, failure_kind, capsys
):
    requirements = tmp_path / "requirements.txt"
    requirements.write_text("pydantic-ai==1.0.0\n", encoding="utf-8")
    target = tmp_path / "deps"
    target.mkdir()
    pip_calls = 0

    def run(command, **kwargs):
        nonlocal pip_calls
        if "pip" not in command:
            return type("Result", (), {"returncode": 0})()
        pip_calls += 1
        raise failure_factory(command, kwargs["timeout"])

    monkeypatch.setattr(rn.subprocess, "run", run)

    with pytest.raises(rn.DependencyInstallInfrastructureError) as raised:
        rn.install_binary_requirements(requirements, target)

    assert pip_calls == 2
    assert raised.value.failure_kind == failure_kind
    assert not any(target.iterdir())
    assert capsys.readouterr().err == ""


PIP_NETWORK_FAILURES = (
    b"NewConnectionError('connection failed')\n",
    b'ERROR: Could not install packages due to an OSError: ("Connection broken: '
    b"ConnectionResetError(104, 'Connection reset by peer')\", "
    b"ConnectionResetError(104, 'Connection reset by peer'))\n",
)


@pytest.mark.parametrize("network_stderr", PIP_NETWORK_FAILURES)
def test_binary_requirement_install_retries_known_pip_network_failure(
    tmp_path, monkeypatch, network_stderr
):
    requirements = tmp_path / "requirements.txt"
    requirements.write_text("pydantic-ai==1.0.0\n", encoding="utf-8")
    target = tmp_path / "deps"
    target.mkdir()
    pip_calls = 0

    def run(command, **kwargs):
        nonlocal pip_calls
        if "pip" not in command:
            return type("Result", (), {"returncode": 0})()
        pip_calls += 1
        install_target = Path(command[command.index("--target") + 1])
        if pip_calls == 1:
            kwargs["stderr"].write(network_stderr)
            (install_target / "partial.py").write_text("partial\n", encoding="utf-8")
            return type("Result", (), {"returncode": 1})()
        assert not (install_target / "partial.py").exists()
        (install_target / "installed.py").write_text("complete\n", encoding="utf-8")
        return type("Result", (), {"returncode": 0})()

    monkeypatch.setattr(rn.subprocess, "run", run)

    rn.install_binary_requirements(requirements, target)

    assert pip_calls == 2
    assert (target / "installed.py").is_file()
    assert not (target / "partial.py").exists()


@pytest.mark.parametrize("network_stderr", PIP_NETWORK_FAILURES)
def test_binary_requirement_install_exhausts_known_pip_network_failure_safely(
    tmp_path, monkeypatch, capsys, network_stderr
):
    requirements = tmp_path / "requirements.txt"
    requirements.write_text("pydantic-ai==1.0.0\n", encoding="utf-8")
    target = tmp_path / "deps"
    target.mkdir()
    pip_calls = 0

    def run(command, **kwargs):
        nonlocal pip_calls
        if "pip" not in command:
            return type("Result", (), {"returncode": 0})()
        pip_calls += 1
        kwargs["stderr"].write(
            b"secret=do-not-log " + network_stderr
        )
        return type("Result", (), {"returncode": 1})()

    monkeypatch.setattr(rn.subprocess, "run", run)

    with pytest.raises(rn.DependencyInstallInfrastructureError) as raised:
        rn.install_binary_requirements(requirements, target)

    assert pip_calls == 2
    assert raised.value.failure_kind == "network_error"
    assert not any(target.iterdir())
    assert capsys.readouterr().err == ""


@pytest.mark.parametrize("source_stderr", (
    b"No matching distribution found\n",
    b"No matching distribution found for ConnectionResetError\n",
))
def test_binary_requirement_install_does_not_retry_unknown_pip_failure(
    tmp_path, monkeypatch, source_stderr
):
    requirements = tmp_path / "requirements.txt"
    requirements.write_text("missing-package==1.0.0\n", encoding="utf-8")
    target = tmp_path / "deps"
    target.mkdir()
    pip_calls = 0

    def run(command, **_kwargs):
        nonlocal pip_calls
        if "pip" in command:
            pip_calls += 1
            _kwargs["stderr"].write(source_stderr)
            return type("Result", (), {"returncode": 1})()
        return type("Result", (), {"returncode": 0})()

    monkeypatch.setattr(rn.subprocess, "run", run)

    with pytest.raises(rn.AgentDependencyError) as raised:
        rn.install_binary_requirements(requirements, target)

    assert pip_calls == 1
    assert not any(target.iterdir())
    assert raised.value.diagnostic_detail == source_stderr.decode().strip()


def test_binary_requirement_install_classifies_missing_host_pip_as_infrastructure(
    tmp_path, monkeypatch
):
    requirements = tmp_path / "requirements.txt"
    requirements.write_text("pydantic-ai==1.0.0\n", encoding="utf-8")
    target = tmp_path / "deps"
    target.mkdir()
    pip_calls = 0

    def run(command, **kwargs):
        nonlocal pip_calls
        if "pip" in command:
            pip_calls += 1
            kwargs["stderr"].write(
                b"/usr/bin/python3: No module named pip\n"
            )
            return type("Result", (), {"returncode": 1})()
        return type("Result", (), {"returncode": 0})()

    monkeypatch.setattr(rn.subprocess, "run", run)

    with pytest.raises(rn.DependencyInstallInfrastructureError) as raised:
        rn.install_binary_requirements(requirements, target)

    assert pip_calls == 1
    assert raised.value.failure_kind == "installer_error"
    assert raised.value.diagnostic_detail.endswith("No module named pip")
    assert not any(target.iterdir())


@pytest.mark.parametrize("stderr_error", (None, OSError, ValueError, RuntimeError))
def test_submitted_dependency_failure_is_a_model_error_not_an_abandoned_lease(
    tmp_path, capsys, monkeypatch, stderr_error,
):
    payload = _source_archive_with_requirements("missing-package==1.0.0\n")
    run_lease = lease()
    run_lease.update(source_size_bytes=len(payload))
    api = FakeApi([run_lease])
    api.source_payload = payload

    def reject_dependency(_requirements, _target):
        raise rn.AgentDependencyError(
            "binary dependency installation failed",
            detail="No matching distribution for missing-package==1.0.0 token=test-secret",
        )

    sandbox = BridgingRuntime(output={"companies": [valid_company(1)]})
    (tmp_path / "work").mkdir()
    config = make_config(tmp_path, api, sandbox)
    config.source_cache = rn.SourceCache(
        tmp_path / "failing-sources",
        api.source,
        dependency_installer=reject_dependency,
    )
    runner_ = rn.Runner(config)
    if stderr_error is not None:
        failed_stderr = Mock()
        failed_stderr.write.side_effect = stderr_error("diagnostic sink failed")
        monkeypatch.setattr(rn.sys, "stderr", failed_stderr)

    assert runner_.run_once() == 1
    assert runner_.abandoned == 0
    assert sandbox.specs == []
    result = contracts.validate_run_result(api.completions[0]["body"]["result"])
    assert result["terminal_status"] == "model_error"
    assert "failure_diagnostic" not in result
    assert all(result["resource_summary"][key] == 0 for key in (
        "wall_seconds", "cpu_seconds", "max_rss_bytes", "stdout_bytes",
        "stderr_bytes", "provider_call_count",
    ))
    assert api.completions[0]["body"]["output"] is None
    assert "test-secret" not in json.dumps(api.completions)
    if stderr_error is None:
        log = capsys.readouterr().err
        assert "run_id=r1 stage=dependency_install failure_kind=source_error" in log
        assert "No matching distribution for missing-package==1.0.0" in log
        assert "token=[redacted]" in log
        assert "test-secret" not in log


@pytest.mark.parametrize("stderr_fails", (False, True))
def test_persistent_dependency_infrastructure_failure_is_provider_error(
    tmp_path, capsys, monkeypatch, stderr_fails
):
    payload = _source_archive_with_requirements("pydantic-ai==1.0.0\n")
    run_lease = lease()
    run_lease.update(source_size_bytes=len(payload))
    api = FakeApi([run_lease])
    api.source_payload = payload

    def fail_dependency(_requirements, _target):
        raise rn.DependencyInstallInfrastructureError("network_error")

    sandbox = BridgingRuntime(output={"companies": [valid_company(1)]})
    (tmp_path / "work").mkdir()
    config = make_config(tmp_path, api, sandbox)
    config.source_cache = rn.SourceCache(
        tmp_path / "failing-sources",
        api.source,
        dependency_installer=fail_dependency,
    )
    runner_ = rn.Runner(config)
    if stderr_fails:
        failed_stderr = Mock()
        failed_stderr.write.side_effect = OSError("diagnostic sink failed")
        monkeypatch.setattr(rn.sys, "stderr", failed_stderr)

    assert runner_.run_once() == 1
    assert runner_.abandoned == 0
    assert sandbox.specs == []
    result = contracts.validate_run_result(api.completions[0]["body"]["result"])
    assert result["terminal_status"] == "provider_error"
    assert result["failure_diagnostic"] == {
        "stage": "provider_call",
        "error_class": "provider_unavailable",
        "reason": "provider_error",
    }
    assert api.completions[0]["body"]["output"] is None
    if not stderr_fails:
        assert capsys.readouterr().err == (
            "Lab Arena dependency installation failure: "
            "run_id=r1 stage=dependency_install "
            "failure_kind=network_error detail=network_error\n"
        )


@pytest.mark.parametrize("network", (False, True))
def test_dependency_error_detail_survives_cleanup_without_secret_output(
    tmp_path, monkeypatch, capsys, network
):
    requirements = tmp_path / "requirements.txt"
    requirements.write_text("missing-package==1.0.0\n", encoding="utf-8")
    target = tmp_path / "deps"
    target.mkdir()
    stderr_paths = []

    def run(command, **kwargs):
        if "pip" in command:
            stderr_paths.append(Path(kwargs["stderr"].name))
            kwargs["stderr"].write(
                b"resolver progress\n" * 1000
                + (b"NewConnectionError('connection failed') " if network else b"ERROR: ")
                + b"missing-package==1.0.0 Bearer secret-bearer "
                + b"https://user:pass@private.test/pip?token=query-secret "
                + b"api_key=plain-secret sk-proj-secret\n"
            )
            return type("Result", (), {"returncode": 1})()
        return type("Result", (), {"returncode": 0})()

    monkeypatch.setattr(rn.subprocess, "run", run)
    expected = rn.DependencyInstallInfrastructureError if network else rn.AgentDependencyError
    with pytest.raises(expected) as raised:
        rn.install_binary_requirements(requirements, target)
    assert len(stderr_paths) == (2 if network else 1)
    assert all(not p.exists() for p in stderr_paths)
    detail = raised.value.diagnostic_detail
    assert "missing-package==1.0.0" in detail
    assert len(detail) <= rn.MAX_JUDGE_DIAGNOSTIC_CHARS
    assert "\n" not in detail
    for secret in ("secret-bearer", "user:pass", "query-secret", "plain-secret", "sk-proj-secret"):
        assert secret not in detail
    rn._log_dependency_failure("r1", raised.value)
    assert detail in capsys.readouterr().err


def test_pip_detail_discards_partial_secret_line_and_handles_missing_stderr(tmp_path):
    stderr = tmp_path / "pip-stderr.log"
    assert rn._pip_failure_detail(stderr) == ""
    stderr.write_bytes(
        b"token=" + b"s" * rn._DEPENDENCY_INSTALL_STDERR_TAIL_BYTES
        + b"\nERROR: No matching distribution for missing-package==1.0.0\n"
    )
    assert rn._pip_failure_detail(stderr) == (
        "ERROR: No matching distribution for missing-package==1.0.0"
    )


def test_http_source_download_uses_the_existing_lease_header_and_a_byte_cap():
    token = "a" * 64

    def handler(request):
        assert request.headers["x-lab-arena-lease"] == token
        return httpx.Response(200, content=SOURCE_BYTES)

    client = httpx.Client(transport=httpx.MockTransport(handler))
    api = rn.HttpArenaApiClient("http://localhost", client=client)
    assert api.source("run-1", token) == SOURCE_BYTES

    oversized = httpx.Client(
        transport=httpx.MockTransport(
            lambda _request: httpx.Response(
                200,
                headers={
                    "content-length": str(source_bundle.MAX_SOURCE_ARCHIVE_BYTES + 1)
                },
                content=b"x",
            )
        )
    )
    api = rn.HttpArenaApiClient("http://localhost", client=oversized)
    with pytest.raises(rn.RunnerError, match="exceeds the archive limit"):
        api.source("run-1", token)


def test_http_source_download_retries_remote_protocol_error_with_same_lease(monkeypatch):
    requests = []
    sleeps = []
    monkeypatch.setattr(rn.time, "sleep", sleeps.append)

    def handler(request):
        requests.append(request)
        if len(requests) == 1:
            raise httpx.RemoteProtocolError("peer disconnected", request=request)
        return httpx.Response(200, content=SOURCE_BYTES)

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        api = rn.HttpArenaApiClient("http://localhost", client=client)
        assert api.source("run-1", "lease-token") == SOURCE_BYTES
    assert len(requests) == 2
    assert all(request.method == "GET" for request in requests)
    assert all(request.url.path == "/arena/v1/runs/run-1/source" for request in requests)
    assert all(request.headers["x-lab-arena-lease"] == "lease-token" for request in requests)
    assert sleeps == [0.5]


def test_http_source_download_discards_partial_stream_before_retry(monkeypatch):
    attempts = []
    closed = []
    sleeps = []
    monkeypatch.setattr(rn.time, "sleep", sleeps.append)
    monkeypatch.setattr(source_bundle, "MAX_SOURCE_ARCHIVE_BYTES", len(SOURCE_BYTES))

    class DisconnectedStream(httpx.SyncByteStream):
        def __iter__(self):
            yield SOURCE_BYTES[:20]
            raise httpx.RemoteProtocolError("incomplete chunked read")

        def close(self):
            closed.append(True)

    def handler(request):
        attempts.append(request)
        if len(attempts) == 1:
            return httpx.Response(200, stream=DisconnectedStream())
        assert closed == [True]
        return httpx.Response(200, content=SOURCE_BYTES)

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        api = rn.HttpArenaApiClient("http://localhost", client=client)
        assert api.source("run-1", "lease-token") == SOURCE_BYTES
    assert len(attempts) == 2
    assert closed == [True]
    assert sleeps == [0.5]


@pytest.mark.parametrize("failure", (httpx.RemoteProtocolError, httpx.ConnectError, httpx.ReadTimeout))
def test_http_source_download_transport_retry_is_finite(monkeypatch, failure):
    attempts = []
    sleeps = []
    monkeypatch.setattr(rn.time, "sleep", sleeps.append)

    def handler(request):
        attempts.append(request)
        raise failure("transport failed", request=request)

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        api = rn.HttpArenaApiClient("http://localhost", client=client)
        with pytest.raises(rn.RunnerError, match="Arena API transport failure: " + failure.__name__) as raised:
            api.source("run-1", "lease-token")
    assert isinstance(raised.value.__cause__, failure)
    assert len(attempts) == 3
    assert sleeps == [0.5, 1.0]


@pytest.mark.parametrize("status", (401, 403, 404, 409, 500))
def test_http_source_download_does_not_retry_status_errors(monkeypatch, status):
    attempts = []
    sleeps = []
    monkeypatch.setattr(rn.time, "sleep", sleeps.append)

    def handler(request):
        attempts.append(request)
        return httpx.Response(status)

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        api = rn.HttpArenaApiClient("http://localhost", client=client)
        with pytest.raises(rn.RunnerError, match="run source is unavailable: HTTP %d" % status):
            api.source("run-1", "lease-token")
    assert len(attempts) == 1
    assert sleeps == []


@pytest.mark.parametrize(
    "declared, message",
    (("not-a-length", "length is invalid"), ("5", "exceeds the archive limit"), (None, "exceeds the archive limit")),
)
def test_http_source_download_does_not_retry_length_or_size_errors(monkeypatch, declared, message):
    attempts = []
    sleeps = []
    monkeypatch.setattr(rn.time, "sleep", sleeps.append)
    monkeypatch.setattr(source_bundle, "MAX_SOURCE_ARCHIVE_BYTES", 4)

    class OversizedStream(httpx.SyncByteStream):
        def __iter__(self):
            yield b"abc"
            yield b"de"

    def handler(request):
        attempts.append(request)
        return httpx.Response(
            200, headers={"content-length": declared} if declared else {},
            stream=OversizedStream(),
        )

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        api = rn.HttpArenaApiClient("http://localhost", client=client)
        with pytest.raises(rn.RunnerError, match=message):
            api.source("run-1", "lease-token")
    assert len(attempts) == 1
    assert sleeps == []


@pytest.mark.parametrize(
    "failure", (httpx.DecodingError, httpx.LocalProtocolError, httpx.UnsupportedProtocol),
)
def test_http_source_download_does_not_retry_other_httpx_errors(monkeypatch, failure):
    attempts = []
    sleeps = []
    monkeypatch.setattr(rn.time, "sleep", sleeps.append)

    def handler(request):
        attempts.append(request)
        raise failure("invalid response or local request")

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        api = rn.HttpArenaApiClient("http://localhost", client=client)
        with pytest.raises(rn.RunnerError, match="Arena API transport failure: " + failure.__name__):
            api.source("run-1", "lease-token")
    assert len(attempts) == 1
    assert sleeps == []


@pytest.mark.parametrize(
    "payload, expected_size, message",
    ((SOURCE_BYTES, len(SOURCE_BYTES) + 1, "size does not match its lease"),
     (b"invalid archive", len(b"invalid archive"), "archive is invalid")),
)
def test_http_source_download_does_not_retry_source_integrity_errors(
    tmp_path, monkeypatch, payload, expected_size, message,
):
    attempts = []
    sleeps = []
    monkeypatch.setattr(rn.time, "sleep", sleeps.append)

    def handler(request):
        attempts.append(request)
        return httpx.Response(200, content=payload)

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        api = rn.HttpArenaApiClient("http://localhost", client=client)
        cache = rn.SourceCache(tmp_path / "sources", api.source)
        with pytest.raises(rn.RunnerError, match=message):
            with cache.acquire("run-1", "lease-token", SOURCE_REF, "s1", expected_size):
                pytest.fail("invalid source reached execution")
    assert len(attempts) == 1
    assert sleeps == []
    assert not (tmp_path / "sources" / "submission-s1").exists()


def test_runner_source_download_retry_reaches_provider_work_and_completion(tmp_path, monkeypatch):
    events = []
    sleeps = []

    def handler(request):
        assert request.headers["x-lab-arena-lease"] == "tok-r1"
        events.append("source")
        if len(events) == 1:
            raise httpx.RemoteProtocolError("peer disconnected", request=request)
        return httpx.Response(200, content=SOURCE_BYTES)

    class TransitionRuntime(BridgingRuntime):
        def run_icp(self, spec, **kwargs):
            assert events == ["source", "source"]
            assert (spec.source_dir / "harness.py").read_bytes() == b"def run_icp(icp):\n    return []\n"
            events.append("execute")
            return super().run_icp(spec, **kwargs)

    api = FakeApi([lease()])
    sandbox = TransitionRuntime(output={"companies": [valid_company(1)]})
    (tmp_path / "work").mkdir()
    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        source = rn.HttpArenaApiClient("http://localhost", client=client).source

        def download(*args, **kwargs):
            # Observe source backoff only. The socket drain must still wait.
            with monkeypatch.context() as patch:
                patch.setattr(rn.time, "sleep", sleeps.append)
                return source(*args, **kwargs)

        monkeypatch.setattr(api, "source", download)
        runner_ = rn.Runner(make_config(tmp_path, api, sandbox))
        assert runner_.run_once() == 1
    assert events == ["source", "source", "execute"]
    assert sleeps == [0.5]
    assert runner_.abandoned == 0
    assert len(api.provider_frames) == 1
    assert len(api.completions) == 1
    envelope = api.completions[0]
    assert envelope["scope"] == contracts.SCOPE_COMPLETE
    assert verify(envelope["hotkey"], envelope["signature"], contracts.signed_request_message(envelope))
    result = contracts.validate_run_result(envelope["body"]["result"])
    assert result["terminal_status"] == "accepted"
    assert result["resource_summary"]["provider_call_count"] == 1


def test_frame_validation_rejects_identity_fields_and_unknown_operations(tmp_path):
    api = FakeApi([])
    state = rn.RunState(lease=lease(), lease_token="tok")
    server = rn.WorkerSocketServer(tmp_path / "worker.sock", api, state)
    good = shim.build_operation_frame("deepline.execute", {"tool": "exa_search", "payload": {"query": "x"}}, 1000)
    response = json.loads(server.handle_frame(good))
    assert response["status"] == 200 and state.action_sequence == 1
    for hostile in (
        json.dumps({"schema_version": shim.OPERATION_FRAME_SCHEMA_VERSION, "operation_id": "deepline.execute", "parameters": {"tool": "exa_search", "payload": {"query": "x"}}, "timeout_ms": 1000, "lease_token": "steal"}),
        json.dumps({"schema_version": shim.OPERATION_FRAME_SCHEMA_VERSION, "operation_id": "deepline.play", "parameters": {}, "timeout_ms": 1000}),
        json.dumps({"schema_version": shim.OPERATION_FRAME_SCHEMA_VERSION, "operation_id": "deepline.execute", "parameters": {"tool": "exa_search", "payload": {"query": "x"}, "headers": {"x-api-key": "k"}}, "timeout_ms": 1000}),
        b"not json",
    ):
        error = json.loads(server.handle_frame(hostile.encode() if isinstance(hostile, str) else hostile))
        assert set(error) == {"error"}
    assert state.action_sequence == 1 and len(api.provider_frames) == 1


def test_http_and_output_boundary():
    with pytest.raises(rn.RunnerError):
        rn.HttpArenaApiClient("http://arena.example.com")
    with pytest.raises(rn.RunnerError):
        rn.HttpArenaApiClient("http://localhost.evil.example")
    document = output_document_from_bytes(json.dumps([valid_company(1)]).encode())
    assert document["schema_version"] == contracts.OUTPUT_DOCUMENT_SCHEMA_VERSION and len(document["companies"]) == 1


def test_output_date_requirement_is_optional_and_explicit():
    company = valid_company(1)
    company["intent_signals"][0]["date"] = None
    payload = json.dumps([company]).encode()

    assert output_document_from_bytes(payload)["companies"][0][
        "intent_signals"
    ][0]["date"] is None
    with pytest.raises(OutputInvalid, match="intent signal date is required"):
        output_document_from_bytes(payload, require_intent_dates=True)


def test_provider_http_timeout_covers_the_requested_provider_window():
    class Response:
        status_code = 200

        @staticmethod
        def json():
            return {"status": "ok"}

    class RecordingClient:
        def __init__(self):
            self.timeouts = []

        def post(self, _url, **kwargs):
            self.timeouts.append(kwargs["timeout"])
            return Response()

        def close(self):
            return None

    client = RecordingClient()
    api = rn.HttpArenaApiClient("http://localhost", client=client)
    api.provider(
        "run-1",
        "a" * 64,
        {
            "operation_id": "openrouter.chat",
            "parameters": {},
            "timeout_ms": 120_000,
            "action_sequence": 0,
        },
    )
    assert client.timeouts[-1].read == (
        operations.BUDGET_ADMISSION_MAX_SECONDS
        + operations.OPERATIONS["openrouter.chat"].timeout_seconds
        + operations.PROVIDER_BILLING_RECONCILIATION_SECONDS
        + rn.PROVIDER_API_TIMEOUT_GRACE_SECONDS
    )
    api.provider(
        "run-1",
        "a" * 64,
        {
            "operation_id": "openrouter.responses",
            "parameters": {},
            "timeout_ms": 300_000,
            "action_sequence": 1,
        },
    )
    assert client.timeouts[-1].read == (
        operations.BUDGET_ADMISSION_MAX_SECONDS
        + 300
        + operations.PROVIDER_BILLING_RECONCILIATION_SECONDS
        + rn.PROVIDER_API_TIMEOUT_GRACE_SECONDS
    )
    api.provider(
        "run-1", "a" * 64,
        {"operation_id": "openrouter.responses", "parameters": {},
         "timeout_ms": 600_000, "action_sequence": 2},
    )
    assert client.timeouts[-1].read == rn.MAX_PROVIDER_API_TIMEOUT_SECONDS
    api.provider(
        "run-1",
        "a" * 64,
        {
            "operation_id": "deepline.execute",
            "parameters": {},
            "timeout_ms": 240_000,
            "action_sequence": 1,
        },
    )
    assert client.timeouts[-1].read == (
        operations.BUDGET_ADMISSION_MAX_SECONDS
        + operations.OPERATIONS["deepline.execute"].timeout_seconds
        + operations.PROVIDER_BILLING_RECONCILIATION_SECONDS
        + rn.PROVIDER_API_TIMEOUT_GRACE_SECONDS
    )
    api.provider(
        "run-1",
        "a" * 64,
        {
            "operation_id": "exa.contents",
            "parameters": {},
            "timeout_ms": 60_000,
            "action_sequence": 2,
        },
    )
    assert client.timeouts[-1].read == (
        operations.BUDGET_ADMISSION_MAX_SECONDS
        + operations.OPERATIONS["exa.contents"].timeout_seconds
        + operations.PROVIDER_BILLING_RECONCILIATION_SECONDS
        + rn.PROVIDER_API_TIMEOUT_GRACE_SECONDS
    )
    api.provider(
        "run-1",
        "a" * 64,
        {
            "operation_id": "scrapingdog.scrape",
            "parameters": {},
            "timeout_ms": 60_000,
            "action_sequence": 3,
        },
    )
    assert client.timeouts[-1].read == (
        operations.BUDGET_ADMISSION_MAX_SECONDS
        + operations.OPERATIONS["scrapingdog.scrape"].timeout_seconds
        + operations.PROVIDER_BILLING_RECONCILIATION_SECONDS
        + rn.PROVIDER_API_TIMEOUT_GRACE_SECONDS
    )
    api.provider(
        "run-1",
        "a" * 64,
        {
            "operation_id": [],
            "parameters": {},
            "timeout_ms": 999_999_999,
            "action_sequence": 4,
        },
    )
    assert client.timeouts[-1].read == rn.API_TIMEOUT_SECONDS
    api.claim({"request_id": "claim-1"})
    assert client.timeouts[-1].read == rn.API_TIMEOUT_SECONDS


def test_worker_resumes_temporary_hold_with_same_action_identity(monkeypatch, tmp_path):
    success_api = FakeApi([])
    success = success_api.provider(
        "r1",
        "token",
        {
            "operation_id": "deepline.execute",
            "parameters": {"tool": "exa_search", "payload": {"query": "x"}},
            "timeout_ms": 30_000,
            "action_sequence": 0,
        },
    )
    api = FakeApi([], broker_documents=[
        temporary_hold_document(), temporary_hold_document(), success,
    ])
    worker = rn.WorkerSocketServer(
        tmp_path / "worker.sock",
        api,
        rn.RunState(lease=lease(), lease_token="token"),
    )
    monkeypatch.setattr(rn, "TEMPORARY_HOLD_RETRY_SECONDS", 0.0)

    error, document = worker._dispatch_once(
        "deepline.execute",
        {"tool": "exa_search", "payload": {"query": "x"}},
        30_000,
    )

    assert error is None and document == success
    assert [frame["action_sequence"] for frame in api.provider_frames] == [0, 0, 0]
    assert len({contracts.document_hash(frame) for frame in api.provider_frames}) == 1
    assert worker._state.action_sequence == 1
    assert worker._state.calls == [success["call"]]


def test_worker_cancellation_stops_temporary_hold_before_another_api_call(
    monkeypatch, tmp_path
):
    cancelled = [False]

    class HoldThenCancelApi(FakeApi):
        def provider(self, run_id, lease_token, frame):
            document = super().provider(run_id, lease_token, frame)
            cancelled[0] = True
            return document

    api = HoldThenCancelApi(
        [], broker_documents=[temporary_hold_document()]
    )
    worker = rn.WorkerSocketServer(
        tmp_path / "worker.sock",
        api,
        rn.RunState(lease=lease(), lease_token="token"),
    )
    monkeypatch.setattr(rn, "TEMPORARY_HOLD_RETRY_SECONDS", 0.0)

    assert worker._dispatch_once(
        "deepline.execute",
        {"tool": "exa_search", "payload": {"query": "x"}},
        30_000,
        cancel_requested=lambda: cancelled[0],
    ) == ("worker_unavailable", None)
    assert len(api.provider_frames) == 1
    assert len(worker._state.calls) == 1 and worker._state.refusals == 0
    assert worker._state.calls[0]["reason"] == "provider_cost_uncertain"
    assert worker._state.calls[0]["outcome"] == "not_dispatched"


def test_worker_socket_disconnect_cancels_temporary_hold_retry(monkeypatch, tmp_path):
    first_call = threading.Event()
    second_call = threading.Event()

    class HoldingApi(FakeApi):
        def provider(self, run_id, lease_token, frame):
            if self.provider_frames:
                second_call.set()
            document = super().provider(run_id, lease_token, frame)
            first_call.set()
            return document

    api = HoldingApi([], broker_documents=[
        temporary_hold_document(), temporary_hold_document(),
    ])
    socket_dir = Path(tempfile.mkdtemp(prefix="la", dir="/tmp"))
    socket_path = socket_dir / "worker.sock"
    worker = rn.WorkerSocketServer(
        socket_path,
        api,
        rn.RunState(lease=lease(), lease_token="token"),
    )
    monkeypatch.setattr(rn, "TEMPORARY_HOLD_RETRY_SECONDS", 0.01)
    worker.start()
    try:
        frame = shim.build_operation_frame(
            "deepline.execute",
            {"tool": "exa_search", "payload": {"query": "x"}},
            30_000,
        )
        connection = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        connection.connect(str(socket_path))
        connection.sendall(len(frame).to_bytes(4, "big") + frame)
        assert first_call.wait(1)
        connection.close()
        assert not second_call.wait(0.2)
        assert len(api.provider_frames) == 1
        assert len(worker._state.calls) == 1 and worker._state.refusals == 0
        assert worker._state.calls[0]["reason"] == "provider_cost_uncertain"
    finally:
        worker.stop()
        shutil.rmtree(socket_dir)


def test_worker_socket_refuses_extra_provider_frames_at_its_fixed_provider_bound(tmp_path):
    socket_dir = Path(tempfile.mkdtemp(prefix="la", dir="/tmp"))
    server = rn.WorkerSocketServer(
        socket_dir / "worker.sock",
        FakeApi([]),
        rn.RunState(lease=lease(), lease_token="tok"),
        max_connections=1,
        read_timeout_seconds=1,
    )
    server.start()
    first = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    second = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    try:
        first.connect(str(socket_dir / "worker.sock"))
        first.sendall(b"\x00")  # one incomplete frame holds the only handler
        time.sleep(0.05)
        second.settimeout(1)
        second.connect(str(socket_dir / "worker.sock"))
        second.sendall(b"\x00\x00\x00\x02")  # overflow cannot read an ordinary provider body
        assert second.recv(1) == b""
    finally:
        first.close()
        second.close()
        server.stop()
        shutil.rmtree(socket_dir, ignore_errors=True)


def test_invalid_submission_id_and_runtime_image_mismatches_are_refused(tmp_path):
    wrong_source = lease("r1")
    wrong_source["submission_id"] = "../unsafe"
    mismatched = lease("r2")
    mismatched["image_reference"] = ARENA_REPOSITORY + "@sha256:" + "b" * 64
    wrong_judge = scoring_lease("r3")
    wrong_judge["image_reference"] = "arena.example/lab-arena/other@sha256:" + "b" * 64
    api = FakeApi([wrong_source, mismatched, wrong_judge])
    (tmp_path / "work").mkdir()
    config = make_config(tmp_path, api, BridgingRuntime(output={"companies": [valid_company(1)]}), parallel=3)
    runner_ = rn.Runner(config)
    runner_.run_once()
    assert runner_.abandoned == 3 and len(api.completions) == 0
    assert all(c["error"] == "RunnerError" for c in runner_.completed if "error" in c)


class FollowApi(FakeApi):
    """A fake Arena whose current round can change between polls."""

    def __init__(self, leases, *, rounds):
        super().__init__(leases)
        self.rounds = rounds  # round id -> configuration
        self.current_round = None
        self.current_status = "stage1"
        self.polls = 0

    def current(self):
        self.polls += 1
        return {"round": {"round_id": self.current_round, "status": self.current_status} if self.current_round else None}

    def round(self, round_id):
        return {"round_id": round_id, "configuration": self.rounds[round_id]}


def test_a_runner_without_a_pinned_round_follows_each_current_round_without_code_identity_gates(tmp_path):
    configuration = {"schedule": {}}
    api = FollowApi([lease("r1")], rounds={ROUND: configuration, "arena-2026-09-03": configuration, "arena-2026-09-04": configuration})
    (tmp_path / "work").mkdir()
    config = make_config(tmp_path, api, BridgingRuntime(output={"companies": [valid_company(1)]}))
    config.round_id = None
    runner_ = rn.Runner(config)
    # No round yet: nothing to claim, nothing signed.
    assert runner_.run_once() == 0 and runner_.round_id is None and api.claims == []
    api.current_round = ROUND
    assert runner_.run_once() == 1 and runner_.round_id == ROUND
    assert api.claims[-1]["round_id"] == ROUND and api.completions[0]["round_id"] == ROUND and api.completions[0]["body"]["run_id"] == "r1"
    api.current_round = "arena-2026-09-03"
    assert runner_.run_once() == 0 and runner_.round_id == "arena-2026-09-03"
    api.current_round = "arena-2026-09-04"
    api.leases.append(dict(lease("r2"), round_id="arena-2026-09-04", assignment_id="arena-2026-09-04:s1:1:0"))
    assert runner_.run_once() == 1 and runner_.round_id == "arena-2026-09-04"
    assert api.claims[-1]["round_id"] == "arena-2026-09-04" and api.completions[-1]["round_id"] == "arena-2026-09-04"


@pytest.mark.parametrize("status", rn.WORKING_STATUSES)
def test_an_unpinned_runner_follows_every_execution_and_scoring_window(tmp_path, status):
    api = FollowApi([], rounds={ROUND: {"schedule": {}}})
    api.current_round = ROUND
    api.current_status = status
    (tmp_path / "work").mkdir()
    config = make_config(tmp_path, api, BridgingRuntime(output={"companies": [valid_company(1)]}))
    config.round_id = None

    runner_ = rn.Runner(config)
    assert runner_.run_once() == 0
    assert runner_.round_ids == [ROUND]


@pytest.mark.parametrize("status", [
    "stage1_judged", "stage1_scored", "stage2_closed", "stage2_judged", "scored",
])
def test_runner_keeps_prior_round_judging_visible_during_next_day(tmp_path, status):
    api = FollowApi([], rounds={ROUND: {"schedule": {}}})
    api.current = lambda: {"running_rounds": [
        {"round_id": ROUND, "status": status},
        {"round_id": "arena-2026-09-03", "status": "open"},
        {"round_id": "arena-2026-09-01", "status": "published"},
        {"round_id": "arena-2026-08-31", "status": "cancelled"},
    ]}
    (tmp_path / "work").mkdir()
    config = make_config(tmp_path, api, BridgingRuntime(output={"companies": []}))
    config.round_id = None
    runner_ = rn.Runner(config)
    try:
        assert runner_.run_once() == 0
        assert runner_.round_ids == [ROUND]
        assert [claim["round_id"] for claim in api.claims] == [ROUND]
        assert api.completions == []
    finally:
        runner_.close()


def test_a_model_speaks_plain_http_over_the_worker_socket(tmp_path):
    """The runtime-neutral contract: the provider's own request, sent to the socket without a credential."""

    import http.client
    import socket as socket_module

    api = FakeApi([])
    state = rn.RunState(lease=lease("r1"), lease_token="tok-r1")
    socket_dir = Path(tempfile.mkdtemp(prefix="la", dir="/tmp"))
    server = rn.WorkerSocketServer(socket_dir / runtime.SANDBOX_SOCKET_NAME, api, state)
    server.start()

    def request(method, host, path, body=None, headers=None):
        connection = http.client.HTTPConnection(host)
        connection.sock = socket_module.socket(socket_module.AF_UNIX, socket_module.SOCK_STREAM)
        connection.sock.connect(str(socket_dir / runtime.SANDBOX_SOCKET_NAME))
        try:
            connection.request(method, path, body=body, headers=headers or {})
            response = connection.getresponse()
            return response.status, dict(response.getheaders()), response.read()
        finally:
            connection.close()

    try:
        status, headers, body = request("GET", "api.scrapingdog.com", "/scrape?url=https%3A%2F%2Fexample.com%2F")
        assert status == 200 and json.loads(body)["results"] and headers["Connection"] == "close"
        assert api.provider_frames[-1]["operation_id"] == "scrapingdog.scrape" and state.calls
        assert api.provider_frames[-1]["timeout_ms"] == (
            operations.OPERATIONS["scrapingdog.scrape"].timeout_seconds * 1000
        )
        # A credential header is refused, an unknown host has no operation, and the frame path still works.
        status, _headers, body = request("GET", "api.scrapingdog.com", "/scrape?url=https%3A%2F%2Fexample.com%2F", headers={"Authorization": "Bearer leaked"})
        assert status == 400 and json.loads(body)["error"]["code"] == "forbidden_header"
        status, _headers, body = request("GET", "evil.example", "/anything")
        assert status == 400 and json.loads(body)["error"]["code"] == "no_matching_operation"
        os.environ[shim.WORKER_SOCKET_ENV] = str(socket_dir / runtime.SANDBOX_SOCKET_NAME)
        try:
            frame_status, _frame_headers, frame_body = shim.dispatch("deepline.execute", {"tool": "exa_search", "payload": {"query": "fintech"}}, 5000)
        finally:
            os.environ.pop(shim.WORKER_SOCKET_ENV, None)
        assert frame_status == 200 and json.loads(frame_body)["results"]
        assert api.provider_frames[-1]["timeout_ms"] == 5000
        assert len(state.calls) == 2  # only the two matched requests reached the Arena
    finally:
        server.stop()
        shutil.rmtree(socket_dir, ignore_errors=True)


@pytest.mark.parametrize("transport_kind", ["frame", "http"])
@pytest.mark.parametrize("native_billing", [False, True])
@pytest.mark.parametrize("provider_seconds", [20.0, 90.0])
def test_queued_deepline_billing_settles_through_worker_and_api(
    monkeypatch, transport_kind, native_billing, provider_seconds,
):
    """Exercise both real socket protocols through the API client and broker."""
    import http.client
    from types import SimpleNamespace
    from tests.lab_arena.test_lab_arena_broker import (
        CONTEXT, FakeLedgerStore, FakeTransport, deepline_history,
        deepline_history_entry, make_broker,
    )

    elapsed = [0.0]
    monkeypatch.setattr(br, "time", SimpleNamespace(
        time=lambda: elapsed[0],
        monotonic=lambda: elapsed[0],
        sleep=lambda seconds: elapsed.__setitem__(0, elapsed[0] + seconds),
    ))
    job_id = "iad1::queued-socket-roundtrip"

    class TimedProvider(FakeTransport):
        def send(self, **kwargs):
            response = super().send(**kwargs)
            if kwargs["method"] == "POST":
                if kwargs["timeout_seconds"] < provider_seconds:
                    elapsed[0] += kwargs["timeout_seconds"]
                    raise br.ProviderTransportError("ReadTimeout")
                elapsed[0] += provider_seconds
            return response

    provider = TimedProvider([
        (200, {"job_id": job_id, "status": "completed", "result": {"data": []},
               "billing": {"credits_charged": 0.1} if native_billing else None}),
        *[(200, deepline_history())] * 3,
        (200, deepline_history(deepline_history_entry(job_id, "exa_search", 0.1))),
    ])
    broker, store, _ = make_broker(
        store=FakeLedgerStore(openrouter_capacity=50_000_000, budget_busy_responses=65),
        transport=provider,
    )
    api_timeouts = []

    def gateway(request):
        frame = json.loads(request.content)
        api_timeouts.append(request.extensions["timeout"]["read"])
        result = broker.execute(
            CONTEXT, operation_id=frame["operation_id"], parameters=frame["parameters"],
            action_sequence=frame["action_sequence"], timeout_ms=frame["timeout_ms"],
        )
        return httpx.Response(200, json=result.to_document())

    client = httpx.Client(transport=httpx.MockTransport(gateway))
    api = rn.HttpArenaApiClient("https://arena.example", client=client)
    state = rn.RunState(lease=lease("r1"), lease_token="tok-r1")
    socket_dir = Path(tempfile.mkdtemp(prefix="la", dir="/tmp"))
    socket_path = socket_dir / runtime.SANDBOX_SOCKET_NAME
    server = rn.WorkerSocketServer(socket_path, api, state)
    server.start()
    try:
        if transport_kind == "frame":
            monkeypatch.setenv(shim.WORKER_SOCKET_ENV, str(socket_path))
            status, _headers, body = shim.dispatch(
                "deepline.execute", {"tool": "exa_search", "payload": {"query": "x"}}, 240_000,
            )
        else:
            connection = http.client.HTTPConnection("code.deepline.com")
            connection.sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            connection.sock.connect(str(socket_path))
            try:
                connection.request(
                    "POST", "/api/v2/integrations/exa_search/execute",
                    body=json.dumps({"payload": {"query": "x"}}),
                    headers={"Content-Type": "application/json"},
                )
                response = connection.getresponse()
                status, body = response.status, response.read()
            finally:
                connection.close()
        assert status == 200 and json.loads(body)["job_id"] == job_id
        assert api_timeouts == [
            operations.BUDGET_ADMISSION_MAX_SECONDS
            + operations.OPERATIONS["deepline.execute"].timeout_seconds
            + operations.PROVIDER_BILLING_RECONCILIATION_SECONDS
            + rn.PROVIDER_API_TIMEOUT_GRACE_SECONDS
        ]
        assert elapsed[0] == pytest.approx(provider_seconds + (13.0 if native_billing else 19.0))
        assert provider.sent[0]["timeout"] == pytest.approx(240.0)
        assert sum(item["method"] == "POST" for item in provider.sent) == 1
        assert sum(item["method"] == "GET" for item in provider.sent) == (0 if native_billing else 4)
        assert len(store.calls) == 1
        assert next(iter(store.calls.values()))["kind"] == "settlement"
        assert next(iter(store.calls.values()))["actual"] == 10_000
        assert store.openrouter_capacity == 49_990_000
        assert state.calls[0]["outcome"] == "settled"
    finally:
        server.stop()
        client.close()
        shutil.rmtree(socket_dir)


@pytest.mark.parametrize("transport_kind", ["frame", "http"])
def test_large_html_passes_the_real_broker_and_worker_with_the_text_cap(monkeypatch, transport_kind):
    """A 3.2 MiB page is capped before framing, for both model and judge clients."""
    import http.client
    from tests.lab_arena.test_lab_arena_broker import CONTEXT, FakeTransport, make_broker

    raw = b"<html>" + b"a" * int(3.2 * 1024 * 1024) + b"</html>"
    broker, store, _transport = make_broker(transport=FakeTransport([(200, raw)]))

    class BrokerApi:
        def provider(self, run_id, lease_token, frame):
            assert run_id == CONTEXT.run_id
            return broker.execute(
                CONTEXT, operation_id=frame["operation_id"],
                parameters=frame["parameters"], action_sequence=frame["action_sequence"],
                timeout_ms=frame["timeout_ms"],
            ).to_document()

    state = rn.RunState(lease=lease("r1"), lease_token="tok-r1")
    socket_dir = Path(tempfile.mkdtemp(prefix="la", dir="/tmp"))
    socket_path = socket_dir / runtime.SANDBOX_SOCKET_NAME
    server = rn.WorkerSocketServer(socket_path, BrokerApi(), state)
    server.start()
    try:
        if transport_kind == "frame":
            monkeypatch.setenv(shim.WORKER_SOCKET_ENV, str(socket_path))
            status, headers, body = shim.dispatch(
                "scrapingdog.scrape", {"url": "https://example.com/"}, 5000,
            )
        else:
            connection = http.client.HTTPConnection("api.scrapingdog.com")
            connection.sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            connection.sock.connect(str(socket_path))
            try:
                connection.request("GET", "/scrape?url=https%3A%2F%2Fexample.com%2F")
                response = connection.getresponse()
                status, headers, body = response.status, dict(response.getheaders()), response.read()
            finally:
                connection.close()
        assert status == 200
        assert body == raw[:2 * 1024 * 1024]
        normalized_headers = {k.lower(): v for k, v in headers.items()}
        assert int(normalized_headers["content-length"]) == len(body)
        assert store.log == ["reserve", "dispatch", "settle"]
        assert len(state.calls) == 1 and state.calls[0]["outcome"] == "settled"
        # The broker removes private call metadata from the model response.
        frame = contracts.canonical_json({
            "status": status, "headers": {k: v for k, v in headers.items() if k.lower() in ("content-type", "content-length")},
            "body_b64": base64.b64encode(body).decode("ascii"),
        })
        assert len(frame) < shim.MAX_RESPONSE_FRAME_BYTES
    finally:
        server.stop()
        shutil.rmtree(socket_dir)


def test_agent_entrypoint_loads_the_trusted_shim_for_a_standard_http_client(tmp_path):
    """The OCI Python path installs the broker shim before a miner harness imports urllib."""

    api = FakeApi([])
    state = rn.RunState(lease=lease("r1"), lease_token="tok-r1")
    socket_dir = Path(tempfile.mkdtemp(prefix="la", dir="/tmp"))
    server = rn.WorkerSocketServer(
        socket_dir / runtime.SANDBOX_SOCKET_NAME,
        api,
        state,
    )
    source = tmp_path / "source"
    source.mkdir()
    (source / "harness.py").write_text(
        "import json\n"
        "import urllib.request\n"
        "def run_icp(icp):\n"
        "    url = 'https://api.scrapingdog.com/scrape?url=https%3A%2F%2Fexample.com%2F'\n"
        "    with urllib.request.urlopen(url, timeout=5) as response:\n"
        "        result = json.load(response)\n"
        "    return [{'company_name': result['results'][0]['url']}]\n",
        encoding="utf-8",
    )
    input_path = tmp_path / "icp.json"
    input_path.write_text(
        json.dumps({"icp": {"icp_id": "arena:test", "prompt": "find leads"}}),
        encoding="utf-8",
    )
    output_path = tmp_path / "companies.json"
    trusted_model = tmp_path / "model"
    trusted_model.mkdir()
    (trusted_model / "sitecustomize.py").write_text(
        shim.SITECUSTOMIZE_SOURCE,
        encoding="utf-8",
    )
    (trusted_model / "lab_arena").symlink_to(
        Path(rn.__file__).resolve().parent,
        target_is_directory=True,
    )
    script = (
        "import sys\n"
        "from pathlib import Path\n"
        "from lab_arena.agent_entrypoint import run\n"
        "run(source_dir=Path(sys.argv[1]), input_path=Path(sys.argv[2]), "
        "output_path=Path(sys.argv[3]))\n"
    )
    environment = {
        "HOME": str(tmp_path),
        "LANG": "C.UTF-8",
        "LC_ALL": "C.UTF-8",
        "PATH": runtime.PROCESS_ENV["PATH"],
        "PYTHONPATH": str(trusted_model),
        shim.WORKER_SOCKET_ENV: str(socket_dir / runtime.SANDBOX_SOCKET_NAME),
    }
    server.start()
    try:
        completed = subprocess.run(
            [
                sys.executable,
                "-c",
                script,
                str(source),
                str(input_path),
                str(output_path),
            ],
            cwd=source,
            env=environment,
            stdin=subprocess.DEVNULL,
            capture_output=True,
            timeout=15,
            check=False,
        )
        assert completed.returncode == 0, completed.stderr.decode("utf-8", "replace")
        assert json.loads(output_path.read_text(encoding="utf-8")) == {
            "companies": [{"company_name": "https://co1.example.com"}]
        }
        assert api.provider_frames[-1]["operation_id"] == "scrapingdog.scrape"
    finally:
        server.stop()
        shutil.rmtree(socket_dir, ignore_errors=True)


# ---------------------------------------------------------------------------
# Scoring assignments: the validator runs the pinned judge image on one output
# ---------------------------------------------------------------------------

SCORER_IMAGE = "sha256:" + "5" * 64
SCORER_IMAGE_REFERENCE = "arena.example/lab-arena/judge@" + SCORER_IMAGE
def scoring_lease(run_id="r9", position=3):
    from lab_arena import scoring

    base = lease(run_id, position)
    base.update({
        "assignment_id": "%s:s1:1:%d:score" % (ROUND, position), "kind": "score",
        "scored_run_id": "r1", "image_digest": SCORER_IMAGE, "image_reference": SCORER_IMAGE_REFERENCE,
        "scored_output": {"companies": [valid_company(1), valid_company(2)]}, "scorer_policy": scoring.build_scorer_policy(),
    })
    return base


@pytest.mark.parametrize("frozen_wall_seconds", [900, 1200])
def test_scoring_lease_runs_the_judge_image_in_trusted_mode(tmp_path, frozen_wall_seconds):
    from lab_arena import scoring

    breakdowns = [{"final_score": 71.0, "failure_reason": ""}, {"final_score": 44.5, "failure_reason": ""}]
    output = scoring.build_scoring_output("r1", breakdowns)
    frozen_lease = dict(scoring_lease(), scoring_wall_clock_seconds=frozen_wall_seconds)
    api = TrajectoryApi([frozen_lease])
    sandbox = BridgingRuntime(output=output, calls=1)
    (tmp_path / "work").mkdir()
    runner_ = rn.Runner(make_config(tmp_path, api, sandbox))
    assert runner_.run_once() == 1 and runner_.abandoned == 0
    envelope = api.completions[0]
    validated = contracts.validate_run_result(envelope["body"]["result"])
    assert validated["terminal_status"] == "accepted"
    assert next(event for event in api.events if event["kind"] == "runtime.started")["content"]["scorer_image_reference"] == SCORER_IMAGE_REFERENCE
    assert envelope["body"]["output"] == output
    spec = sandbox.specs[0]
    assert spec.wall_clock_seconds == frozen_wall_seconds
    assert spec.entry_command == runtime.SCORER_ENTRY_COMMAND and spec.working_dir == runtime.SCORER_WORKING_DIR
    assert spec.extra_environment[shim.TRUSTED_SCORER_ENV] == "1"
    assert spec.rootfs_path == tmp_path / "images" / SCORER_IMAGE.replace(":", "-") / "rootfs"
    # The judge sandbox read a scoring input, not an ICP input.
    assert sandbox.specs[0].input_dir.name == "input"


@pytest.mark.parametrize("output, timed_out, expected, diagnostic_class", [
    ({"schema_version": "leadpoet.lab_arena.scoring_output.v1", "scored_run_id": "r1", "failure": "judge_error"}, False, "judge_error", "judge_error"),
    (None, True, "judge_timeout", "judge_timeout"),
    (b"not json", False, "judge_error", "scoring_output_invalid"),
    ({"companies": [valid_company(1)]}, False, "judge_error", "scoring_output_invalid"),
])
def test_judge_failures_map_to_judge_causes_with_no_output(
    tmp_path, output, timed_out, expected, diagnostic_class
):
    api = FakeApi([scoring_lease()])
    sandbox = BridgingRuntime(output=output, timed_out=timed_out, calls=0)
    (tmp_path / "work").mkdir()
    runner_ = rn.Runner(make_config(tmp_path, api, sandbox))
    assert runner_.run_once() == 1 and runner_.abandoned == 0
    validated = contracts.validate_run_result(api.completions[0]["body"]["result"])
    assert validated["terminal_status"] == expected
    assert validated["failure_diagnostic"]["error_class"] == diagnostic_class
    assert api.completions[0]["body"].get("output") in (None, {})


def test_judge_failure_logs_only_bounded_sanitized_detail(tmp_path, capsys):
    from lab_arena import scoring

    detail = (
        "Bearer bearer-secret https://provider.example/path?api_key=query-secret&mode=raw "
        "api_key=plain-secret OPENAI_API_KEY=env-secret sk-proj-secret-value "
        '{"api_key":"opaque-deepline-value","OPENAI_API_KEY":"opaque-env-value",'
        '"password":"opaque-password","private_key":"opaque-private-key"}'
    )
    output = scoring.build_scoring_failure(
        "r1",
        "judge_error",
        detail,
        reason="source_blocked",
    )
    api = FakeApi([scoring_lease(run_id="r9")])
    sandbox = BridgingRuntime(output=output, calls=0)
    (tmp_path / "work").mkdir()
    runner_ = rn.Runner(make_config(tmp_path, api, sandbox))

    assert runner_.run_once() == 1

    captured = capsys.readouterr()
    assert "Lab Arena judge failure:" in captured.err
    assert "run_id=r9" in captured.err
    assert "stage=scorer" in captured.err
    assert "error_class=judge_error" in captured.err
    assert "https://[redacted]/path?[redacted]" in captured.err
    assert "Bearer [redacted]" in captured.err
    assert "api_key=[redacted]" in captured.err
    assert '"api_key":[redacted]' in captured.err
    assert '"OPENAI_API_KEY":[redacted]' in captured.err
    assert '"password":[redacted]' in captured.err
    assert '"private_key":[redacted]' in captured.err
    assert "bearer-secret" not in captured.err
    assert "query-secret" not in captured.err
    assert "plain-secret" not in captured.err
    assert "env-secret" not in captured.err
    assert "secret-value" not in captured.err
    assert "opaque-deepline-value" not in captured.err
    assert "opaque-env-value" not in captured.err
    assert "opaque-password" not in captured.err
    assert "opaque-private-key" not in captured.err
    assert "\x00" not in rn._safe_judge_diagnostic_text("before\x00after")
    assert len(rn._safe_judge_diagnostic_text("x" * 301)) == 300
    assert api.completions[0]["body"].get("output") in (None, {})
    assert set(api.completions[0]["body"]["result"]) == {
        "schema_version",
        "resource_summary",
        "started_at",
        "finished_at",
        "terminal_status",
        "failure_diagnostic",
    }
    assert api.completions[0]["body"]["result"]["failure_diagnostic"] == {
        "stage": "scorer",
        "error_class": "judge_error",
        "reason": "source_blocked",
    }


@pytest.mark.parametrize(
    ("detail", "safe_fragment", "secrets"),
    [
        (
            'provider={"api_key":"opaque-deepline-value",'
            '"OPENAI_API_KEY":"opaque-env-value"}',
            '"api_key":[redacted]',
            ("opaque-deepline-value", "opaque-env-value"),
        ),
        (
            "password=opaque-password private_key=opaque-private-key",
            "password=[redacted]",
            ("opaque-password", "opaque-private-key"),
        ),
        (
            "https://web-user:web-password@provider.example/path",
            "https://[redacted]/path",
            ("web-user", "web-password"),
        ),
        (
            "postgresql://db-user:db-password@db.example/database",
            "postgresql://[redacted]/database",
            ("db-user", "db-password"),
        ),
        (
            "https://partial-user:partial-password",
            "https://[redacted]",
            ("partial-user", "partial-password"),
        ),
    ],
)
def test_judge_diagnostic_logger_redacts_credential_forms(
    capsys, detail, safe_fragment, secrets
):
    rn._log_judge_failure(
        "credential-test",
        stage="scorer",
        error_class="judge_error",
        detail=detail,
    )

    diagnostic = capsys.readouterr().err
    assert safe_fragment in diagnostic
    assert all(secret not in diagnostic for secret in secrets)


def test_judge_diagnostic_logger_rejects_unstructured_labels(capsys):
    rn._log_judge_failure(
        "label-test",
        stage="provider-stage-secret",
        error_class="api-key-class-secret",
    )

    diagnostic = capsys.readouterr().err
    assert "stage=unknown error_class=unknown" in diagnostic
    assert "provider-stage-secret" not in diagnostic
    assert "api-key-class-secret" not in diagnostic


@pytest.mark.parametrize(
    ("result", "stage", "error_class"),
    [
        (
            runtime.fake_result(
                output_bytes=None,
                output_error="unbounded output api_key=never-log-this",
            ),
            "sandbox_output",
            "sandbox_output_error",
        ),
        (
            runtime.fake_result(output_bytes=b"not-json"),
            "scoring_output",
            "scoring_output_invalid",
        ),
    ],
)
def test_judge_prevalidation_failure_logs_safe_class_without_output(
    tmp_path, capsys, result, stage, error_class
):
    api = FakeApi([scoring_lease(run_id="prevalidation")])
    sandbox = runtime.FakeRuntime([result])
    (tmp_path / "work").mkdir()
    runner_ = rn.Runner(make_config(tmp_path, api, sandbox))

    assert runner_.run_once() == 1

    captured = capsys.readouterr()
    assert f"stage={stage}" in captured.err
    assert f"error_class={error_class}" in captured.err
    assert "never-log-this" not in captured.err
    assert api.completions[0]["body"].get("output") in (None, {})
    assert api.completions[0]["body"]["result"]["failure_diagnostic"] == {
        "stage": stage,
        "error_class": error_class,
    }


def test_accepted_judge_output_does_not_log_payload(tmp_path, capsys):
    from lab_arena import scoring

    output = scoring.build_scoring_output(
        "r1",
        [{"final_score": 71.0, "failure_reason": "Bearer accepted-secret"}],
    )
    api = FakeApi([scoring_lease(run_id="accepted")])
    sandbox = BridgingRuntime(output=output, calls=0)
    (tmp_path / "work").mkdir()
    runner_ = rn.Runner(make_config(tmp_path, api, sandbox))

    assert runner_.run_once() == 1

    captured = capsys.readouterr()
    assert "Lab Arena judge failure:" not in captured.err
    assert "accepted-secret" not in captured.err
    assert api.completions[0]["body"]["output"] == output


class RefusingApi(FakeApi):
    """The broker refuses a scoring call under its external quota."""

    def __init__(self, leases, *, code="budget_refused"):
        super().__init__(leases)
        self.code = code

    def provider(self, run_id, lease_token, frame):
        self.provider_frames.append(dict(frame))
        call = {"call_identity": contracts.document_hash(["call", frame["action_sequence"]]), "operation_id": frame["operation_id"], "reserved_microusd": 0, "actual_microusd": 0, "outcome": "refused", "error_code": self.code}
        body = b'{"error":{"code":"%s"}}' % self.code.encode()
        return {"status": 402, "headers": {"content-type": "application/json", "content-length": str(len(body))}, "body_b64": base64.b64encode(body).decode(), "call": call}


def test_valid_fallback_output_survives_a_refused_provider_call(tmp_path):
    """A miner can handle an unavailable provider and return a valid result."""

    class FallbackRuntime(BridgingRuntime):
        def run_icp(self, spec, **_):
            self.specs.append(spec)
            os.environ[shim.WORKER_SOCKET_ENV] = str(spec.socket_path)
            try:
                status, _headers, _body = shim.dispatch(
                    "deepline.execute",
                    {"tool": "exa_search", "payload": {"query": "fintech"}},
                    5000,
                )
            finally:
                os.environ.pop(shim.WORKER_SOCKET_ENV, None)
            assert status == 402
            spec.output_path.write_bytes(json.dumps(self.output).encode())
            return runtime.fake_result(exit_code=0, output_bytes=runtime.read_output(spec))

    api = RefusingApi([lease()])
    sandbox = FallbackRuntime(output={"companies": [valid_company(1)]})
    (tmp_path / "work").mkdir()
    runner_ = rn.Runner(make_config(tmp_path, api, sandbox))

    assert runner_.run_once() == 1
    completion = api.completions[0]["body"]
    assert contracts.validate_run_result(completion["result"])["terminal_status"] == "accepted"
    assert [item["company_name"] for item in completion["output"]["companies"]] == ["Co 1"]


@pytest.mark.parametrize(
    ("ordered_errors", "per_icp_policy", "valid_output", "expected"),
    [
        (("money_cap",), True, False, "budget_exhausted"),
        (("provider_unavailable", "money_cap"), True, False, "budget_exhausted"),
        (("provider_unavailable", "per_icp_quota"), True, False, "budget_exhausted"),
        (("provider_unavailable", "stage_quota"), True, False, "budget_exhausted"),
        (("money_cap", "provider_unavailable"), True, False, "provider_error"),
        (("per_icp_quota", "provider_unavailable"), True, False, "provider_error"),
        (("provider_unavailable", "money_cap"), False, False, "provider_error"),
        (("provider_unavailable", "per_icp_quota"), False, False, "provider_error"),
        (("provider_unavailable", "money_cap"), True, True, "accepted"),
        (("provider_unavailable", "per_icp_quota"), True, True, "accepted"),
    ],
)
def test_per_icp_authoritative_budget_stop_only_replaces_earlier_provider_failure(
    tmp_path, ordered_errors, per_icp_policy, valid_output, expected
):
    documents = []
    for sequence, error in enumerate(ordered_errors):
        budget_stop = error in {"money_cap", "per_icp_quota", "stage_quota"}
        status = 402 if budget_stop else 502
        body = b'{"error":{"code":"budget_refused"}}' if budget_stop else b'{"error":{"code":"provider_unavailable"}}'
        call = {
            "call_identity": contracts.document_hash(["mixed-call", sequence]),
            "operation_id": "deepline.execute",
            "action_sequence": sequence,
            "reserved_microusd": 0,
            "actual_microusd": 0,
            "outcome": "refused" if budget_stop else "settled",
            "error_code": "budget_refused" if budget_stop else error,
            "provider_status": None if budget_stop else 503,
        }
        if budget_stop:
            call["reason"] = error
        documents.append({
            "status": status,
            "headers": {"content-type": "application/json", "content-length": str(len(body))},
            "body_b64": base64.b64encode(body).decode(),
            "call": call,
        })

    class MixedFailureRuntime(BridgingRuntime):
        def run_icp(self, spec, **_):
            self.specs.append(spec)
            os.environ[shim.WORKER_SOCKET_ENV] = str(spec.socket_path)
            try:
                for _error in ordered_errors:
                    shim.dispatch(
                        "deepline.execute",
                        {"tool": "exa_search", "payload": {"query": "fintech"}},
                        5000,
                    )
            finally:
                os.environ.pop(shim.WORKER_SOCKET_ENV, None)
            output = None
            if valid_output:
                output = json.dumps({"companies": [valid_company(1)]}).encode()
            return runtime.fake_result(
                exit_code=0 if valid_output else 1,
                output_bytes=output,
            )

    leased = lease()
    if per_icp_policy:
        leased["sourcing_cost_eligibility_policy"] = (
            contracts.PER_ICP_SUCCESSFUL_CALLS_COST_POLICY
        )
    api = FakeApi([leased], broker_documents=documents)
    (tmp_path / "work").mkdir()

    assert rn.Runner(make_config(tmp_path, api, MixedFailureRuntime())).run_once() == 1
    completion = api.completions[0]["body"]
    assert completion["result"]["terminal_status"] == expected
    assert (completion.get("output") is not None) is valid_output


class RefusedJudgeRuntime(BridgingRuntime):
    """The real judge folds a refused provider call into its own failure document."""

    def run_icp(self, spec, **_):
        self.specs.append(spec)
        os.environ[shim.WORKER_SOCKET_ENV] = str(spec.socket_path)
        try:
            status, _headers, _body = shim.dispatch("openrouter.chat", {"model": "openai/gpt-4o-mini", "messages": [{"role": "user", "content": "judge"}]}, 5000)
        finally:
            os.environ.pop(shim.WORKER_SOCKET_ENV, None)
        assert status == 402
        spec.output_path.write_bytes(json.dumps(self.output).encode())
        return runtime.fake_result(exit_code=0, output_bytes=runtime.read_output(spec))


@pytest.mark.parametrize("code", ["budget_refused", "budget_exhausted", "call_refused", "provider_unavailable"])
def test_a_refused_scoring_call_is_an_infrastructure_judge_error(tmp_path, code):

    from lab_arena import scoring

    failure = scoring.build_scoring_failure("r1", "judge_error", detail="provider error")
    api = RefusingApi([scoring_lease()], code=code)
    (tmp_path / "work").mkdir()
    runner_ = rn.Runner(make_config(tmp_path, api, RefusedJudgeRuntime(output=failure)))
    assert runner_.run_once() == 1 and runner_.abandoned == 0
    validated = contracts.validate_run_result(api.completions[0]["body"]["result"])
    assert validated["terminal_status"] == "judge_error"
    assert api.provider_frames[0]["operation_id"] == "openrouter.chat"
    if code == "provider_unavailable":
        assert validated["failure_diagnostic"] == {
            "stage": "scorer",
            "error_class": "judge_error",
        }


@pytest.mark.parametrize("reason", sorted(scoring.FAILURE_REASON_CODES))
def test_previous_provider_failure_does_not_replace_scorer_reason(tmp_path, reason):
    failure = scoring.build_scoring_failure(
        "r1", "judge_error", reason=reason,
        detail="current judge response is malformed",
    )
    api = RefusingApi([scoring_lease()], code="provider_unavailable")
    (tmp_path / "work").mkdir()
    runner_ = rn.Runner(make_config(tmp_path, api, RefusedJudgeRuntime(output=failure)))
    assert runner_.run_once() == 1
    result = contracts.validate_run_result(api.completions[0]["body"]["result"])
    assert result["terminal_status"] == "judge_error"
    assert result["failure_diagnostic"] == {
        "stage": "scorer", "error_class": "judge_error", "reason": reason,
    }


@pytest.mark.parametrize("scoring_run", [False, True])
def test_miner_key_failure_does_not_become_an_infrastructure_failure(
    tmp_path, scoring_run
):
    from lab_arena import scoring

    class MinerKeyApi(RefusingApi):
        def provider(self, run_id, lease_token, frame):
            document = super().provider(run_id, lease_token, frame)
            document["call"].update(funding_source="miner_key", provider_status=401)
            return document

    failure = scoring.build_scoring_failure("r1", "judge_error", detail="provider error")
    api = MinerKeyApi([scoring_lease() if scoring_run else lease()], code="miner_credentials_unavailable")
    (tmp_path / "work").mkdir()
    runner_ = rn.Runner(make_config(tmp_path, api, RefusedJudgeRuntime(output=failure)))
    assert runner_.run_once() == 1 and runner_.abandoned == 0
    result = contracts.validate_run_result(api.completions[0]["body"]["result"])
    assert result["terminal_status"] == "credential_error"
    assert api.completions[0]["body"].get("output") in (None, {})


def test_proven_miner_key_failure_dominates_an_earlier_provider_outage(tmp_path):
    from tests.lab_arena.test_lab_arena_broker import (
        CHAT,
        CONTEXT,
        FakeTransport,
        HOST_KEYS,
        deepline_history,
        make_broker,
    )

    broker_kwargs = {
        "funding_source_for": lambda _context: "miner_key",
        "credential_for": lambda _context, provider: HOST_KEYS[provider],
    }
    outage_broker, _, _ = make_broker(
        transport=FakeTransport([(503, {"error": {"code": "unavailable"}})]),
        **broker_kwargs,
    )
    outage = outage_broker.execute(
        CONTEXT,
        operation_id="openrouter.chat",
        parameters=CHAT,
        action_sequence=0,
        timeout_ms=5000,
    )
    credential_broker, _, _ = make_broker(
        transport=FakeTransport(
            [
                (402, {"request_id": "iad1::bad-key", "error": {"code": "auth"}}),
                (200, deepline_history()),
            ]
        ),
        **broker_kwargs,
    )
    credential = credential_broker.execute(
        CONTEXT,
        operation_id="deepline.execute",
        parameters={"tool": "exa_search", "payload": {"query": "fintech"}},
        action_sequence=0,
        timeout_ms=5000,
    )
    assert outage.call["error_code"] == "provider_unavailable"
    assert credential.call["error_code"] == "miner_credentials_unavailable"

    class MixedFailureRuntime(BridgingRuntime):
        def run_icp(self, spec, **_):
            self.specs.append(spec)
            os.environ[shim.WORKER_SOCKET_ENV] = str(spec.socket_path)
            try:
                first_status, _, _ = shim.dispatch(
                    "openrouter.chat",
                    {
                        "model": "openai/gpt-4o-mini",
                        "messages": [{"role": "user", "content": "find companies"}],
                    },
                    5000,
                )
                second_status, _, _ = shim.dispatch(
                    "deepline.execute",
                    {"tool": "exa_search", "payload": {"query": "fintech"}},
                    5000,
                )
            finally:
                os.environ.pop(shim.WORKER_SOCKET_ENV, None)
            assert (first_status, second_status) == (502, 402)
            return runtime.fake_result(exit_code=1, output_bytes=None)

    api = FakeApi(
        [lease()],
        broker_documents=[outage.to_document(), credential.to_document()],
    )
    (tmp_path / "work").mkdir()
    runner_ = rn.Runner(make_config(tmp_path, api, MixedFailureRuntime()))

    assert runner_.run_once() == 1 and runner_.abandoned == 0
    result = contracts.validate_run_result(api.completions[0]["body"]["result"])
    assert result["terminal_status"] == "credential_error"
    assert api.completions[0]["body"].get("output") in (None, {})


@pytest.mark.parametrize("code", ["budget_refused", "budget_exhausted"])
def test_miner_scoring_funding_failure_is_challenger_specific(tmp_path, code):
    from lab_arena import scoring

    class MinerKeyApi(RefusingApi):
        def provider(self, run_id, lease_token, frame):
            document = super().provider(run_id, lease_token, frame)
            document["call"].update(funding_source="miner_key")
            return document

    failure = scoring.build_scoring_failure("r1", "judge_error", detail="provider error")
    api = MinerKeyApi([scoring_lease()], code=code)
    (tmp_path / "work").mkdir()
    runner_ = rn.Runner(make_config(tmp_path, api, RefusedJudgeRuntime(output=failure)))
    assert runner_.run_once() == 1 and runner_.abandoned == 0
    result = contracts.validate_run_result(api.completions[0]["body"]["result"])
    assert result["terminal_status"] == "credential_error"
    assert api.completions[0]["body"].get("output") in (None, {})


def test_miner_scoring_funding_refusal_does_not_replace_valid_output(tmp_path):
    from lab_arena import scoring

    class MinerKeyApi(RefusingApi):
        def provider(self, run_id, lease_token, frame):
            document = super().provider(run_id, lease_token, frame)
            document["call"].update(funding_source="miner_key")
            return document

    output = scoring.build_scoring_output(
        "r1",
        [
            {"final_score": 71.0, "failure_reason": ""},
            {"final_score": 44.5, "failure_reason": ""},
        ],
    )
    api = MinerKeyApi([scoring_lease()], code="budget_refused")
    (tmp_path / "work").mkdir()
    runner_ = rn.Runner(make_config(tmp_path, api, RefusedJudgeRuntime(output=output)))
    assert runner_.run_once() == 1 and runner_.abandoned == 0
    completion = api.completions[0]["body"]
    assert contracts.validate_run_result(completion["result"])["terminal_status"] == "accepted"
    assert completion["output"] == output


class FlakyCompletionApi(FakeApi):
    """The completion call fails a given number of times before the Arena accepts it."""

    def __init__(self, leases, *, failures):
        super().__init__(leases)
        self.failures = failures
        self.attempts = 0

    def complete(self, envelope):
        self.attempts += 1
        if self.attempts <= self.failures:
            raise rn.RunnerError("Arena API failed: HTTP 503")
        return super().complete(envelope)


class CompletionDocumentApi(FakeApi):
    """Return fixed completion documents and retain only envelope identities."""

    def __init__(self, leases, responses):
        super().__init__(leases)
        self.responses = list(responses)
        self.completion_attempts = []

    def complete(self, envelope):
        self.completion_attempts.append(envelope)
        if not self.responses:
            raise AssertionError("unexpected completion attempt")
        return self.responses.pop(0)


def completion_envelope(*, output, timestamp):
    body = {
        "run_id": "r-complete",
        "lease_token": "lease-token",
        "result": {
            "schema_version": contracts.RUN_RESULT_SCHEMA_VERSION,
            "resource_summary": {
                "wall_seconds": 1.0,
                "cpu_seconds": 1.0,
                "max_rss_bytes": 1024,
                "stdout_bytes": 0,
                "stderr_bytes": 0,
                "provider_call_count": 1,
            },
            "started_at": "2026-09-02T01:00:00Z",
            "finished_at": "2026-09-02T01:00:01Z",
            "terminal_status": "accepted",
        },
        "output": output,
    }
    return contracts.build_signed_request(
        scope=contracts.SCOPE_COMPLETE,
        round_id=ROUND,
        hotkey=RUNNER.ss58_address,
        body=body,
        timestamp=timestamp,
        request_id="a" * 32,
        sign_message=sign,
    )


@pytest.mark.parametrize("failures, expect_abandoned", [(1, 0), (2, 0), (3, 1)])
def test_a_transient_completion_failure_is_retried_before_the_run_is_abandoned(tmp_path, failures, expect_abandoned):
    """Two retries cover a lost response or a transient Arena failure; a third failure fails closed."""

    api = FlakyCompletionApi([lease()], failures=failures)
    (tmp_path / "work").mkdir()
    runner_ = rn.Runner(make_config(tmp_path, api, BridgingRuntime(output={"companies": [valid_company(1)]}, calls=1)))
    assert runner_.run_once() == 1
    assert runner_.abandoned == expect_abandoned
    assert api.attempts == min(failures + 1, 3)
    assert len(api.completions) == (0 if expect_abandoned else 1)
    if expect_abandoned:
        assert runner_.completed[0]["error"] == "RunnerError"


def completion_recovery_clock(monkeypatch, config):
    elapsed = [0.0]
    start = config.clock().timestamp()
    config.clock = lambda: datetime.fromtimestamp(start + elapsed[0], tz=timezone.utc)
    monkeypatch.setattr(rn.time, "monotonic", lambda: elapsed[0])

    def advance(delay):
        elapsed[0] += delay

    monkeypatch.setattr(rn.time, "sleep", advance)
    return elapsed, advance


def test_completion_survives_database_outage_without_repeating_paid_work(tmp_path, monkeypatch):
    class OutageApi(FakeApi):
        def complete(self, envelope):
            self.completions.append(envelope)
            if elapsed[0] < 90:
                raise rn.RunnerError("Arena API failed: HTTP 503", http_status=503)
            return {"status": "accepted"}

    api = OutageApi([lease()])
    sandbox = BridgingRuntime(output={"companies": [valid_company(1)]}, calls=1)
    (tmp_path / "work").mkdir()
    config = make_config(tmp_path, api, sandbox)
    config.completion_retry_seconds = rn.COMPLETION_RECOVERY_RETRY_SECONDS
    elapsed, _ = completion_recovery_clock(monkeypatch, config)
    runner_ = rn.Runner(config)

    assert runner_.run_once() == 1
    assert runner_.abandoned == 0
    assert elapsed[0] == 112
    assert len(sandbox.specs) == len(api.provider_frames) == 1
    assert len(api.completions) > 3
    assert all(item is api.completions[0] for item in api.completions)
    assert runner_.completed == [{"run_id": "r1", "result": {"status": "accepted"}}]


def test_completion_lost_commit_response_replays_same_signed_request(tmp_path, monkeypatch):
    class LostReplyApi(FakeApi):
        commits = 0

        def complete(self, envelope):
            self.completions.append(envelope)
            if self.commits == 0:
                self.commits += 1
                raise rn.RunnerError("Arena API transport failure: ReadError")
            assert envelope["request_id"] == self.completions[0]["request_id"]
            assert envelope["body"] == self.completions[0]["body"]
            return {"status": "accepted", "idempotent": True}

    api = LostReplyApi([])
    config = make_config(tmp_path, api, BridgingRuntime(calls=0))
    config.completion_retry_seconds = rn.COMPLETION_RECOVERY_RETRY_SECONDS
    completion_recovery_clock(monkeypatch, config)
    original = completion_envelope(output={"companies": [valid_company(1)]}, timestamp=int(config.clock().timestamp()))
    assert rn.Runner(config)._complete_with_retries(original) == {"status": "accepted", "idempotent": True}
    assert api.commits == 1
    assert api.completions == [original, original]


@pytest.mark.parametrize("http_status", (408, 429, 500, 503))
def test_http_completion_availability_statuses_are_retryable(tmp_path, monkeypatch, http_status):
    requests = []

    def respond(request):
        requests.append(json.loads(request.content))
        return httpx.Response(http_status if len(requests) == 1 else 200,
                              json={"status": "rejected"} if len(requests) == 1 else {"status": "accepted"})

    api = rn.HttpArenaApiClient("https://arena.example", client=httpx.Client(transport=httpx.MockTransport(respond)))
    config = make_config(tmp_path, api, BridgingRuntime(calls=0))
    completion_recovery_clock(monkeypatch, config)
    original = completion_envelope(output={"companies": [valid_company(1)]}, timestamp=int(config.clock().timestamp()))
    assert rn.Runner(config)._complete_with_retries(original) == {"status": "accepted"}
    assert requests == [original, original]


@pytest.mark.parametrize("http_status,document", ((401, {"detail": "lease_invalid"}), (409, {"detail": "lease_expired"}), (403, {"status": "accounting_open"}), (200, {"status": "stale"})))
def test_http_completion_denial_or_expiry_stops_without_retry(tmp_path, monkeypatch, http_status, document):
    requests = []

    def respond(request):
        requests.append(request)
        return httpx.Response(http_status, json=document)

    api = rn.HttpArenaApiClient("https://arena.example", client=httpx.Client(transport=httpx.MockTransport(respond)))
    config = make_config(tmp_path, api, BridgingRuntime(calls=0))
    monkeypatch.setattr(rn.time, "sleep", lambda _: pytest.fail("permanent denial retried"))
    original = completion_envelope(output={"companies": [valid_company(1)]}, timestamp=int(config.clock().timestamp()))
    result = rn.Runner(config)._complete_with_retries(original)
    assert result["status"] == ("stale" if http_status == 200 else "rejected")
    assert len(requests) == 1


@pytest.mark.parametrize("failure", (ValueError("bad completion"), rn.RunnerError("bad completion", http_status=400)))
def test_completion_does_not_retry_programming_or_permanent_failures(tmp_path, monkeypatch, failure):
    api = FakeApi([])
    api.complete = Mock(side_effect=failure)
    config = make_config(tmp_path, api, BridgingRuntime(calls=0))
    monkeypatch.setattr(rn.time, "sleep", lambda _: pytest.fail("permanent failure retried"))
    original = completion_envelope(output=None, timestamp=int(config.clock().timestamp()))
    with pytest.raises(type(failure)):
        rn.Runner(config)._complete_with_retries(original)
    assert api.complete.call_count == 1


def test_mixed_completion_failures_share_one_elapsed_deadline(tmp_path, monkeypatch):
    class MixedApi(FakeApi):
        def complete(self, envelope):
            self.completions.append(envelope)
            advance(rn.API_TIMEOUT_SECONDS)
            if len(self.completions) % 2:
                raise rn.RunnerError("Arena API failed: HTTP 503", http_status=503)
            return {"status": "accounting_open", "open_calls": 1}

    api = MixedApi([])
    config = make_config(tmp_path, api, BridgingRuntime(calls=0))
    config.completion_retry_seconds = rn.COMPLETION_RECOVERY_RETRY_SECONDS
    elapsed, advance = completion_recovery_clock(monkeypatch, config)
    original = completion_envelope(output={"companies": [valid_company(1)]}, timestamp=int(config.clock().timestamp()))
    with pytest.raises(rn.RunnerError, match="recovery deadline exceeded"):
        rn.Runner(config)._complete_with_retries(original)
    assert elapsed[0] <= rn.COMPLETION_RECOVERY_SECONDS < contracts.LEASE_TTL_SECONDS
    assert elapsed[0] + 60 + rn.API_TIMEOUT_SECONDS > rn.COMPLETION_RECOVERY_SECONDS
    assert all(item["body"] == original["body"] and item["request_id"] == original["request_id"] for item in api.completions)
    assert len({item["timestamp"] for item in api.completions}) > 1


def test_default_completion_availability_retry_budget_is_finite(tmp_path, monkeypatch):
    api = FlakyCompletionApi([], failures=100)
    config = make_config(tmp_path, api, BridgingRuntime(calls=0))
    config.completion_retry_seconds = rn.COMPLETION_RECOVERY_RETRY_SECONDS
    assert rn.RunnerConfig.__dataclass_fields__["completion_retry_seconds"].default == config.completion_retry_seconds
    elapsed, _ = completion_recovery_clock(monkeypatch, config)
    original = completion_envelope(output=None, timestamp=int(config.clock().timestamp()))
    with pytest.raises(rn.RunnerError, match="HTTP 503"):
        rn.Runner(config)._complete_with_retries(original)
    assert api.attempts == len(rn.COMPLETION_RECOVERY_RETRY_SECONDS) + 1
    assert elapsed[0] == sum(rn.COMPLETION_RECOVERY_RETRY_SECONDS)


def test_accounting_open_retries_the_original_completion_until_accepted(
    tmp_path, capsys
):
    api = CompletionDocumentApi(
        [lease()],
        [
            {"status": "accounting_open", "open_calls": 1},
            {"status": "accepted"},
        ],
    )
    (tmp_path / "work").mkdir()
    config = make_config(
        tmp_path,
        api,
        BridgingRuntime(output={"companies": [valid_company(1)]}, calls=0),
    )
    assert sum(config.accounting_open_retry_seconds) >= rn.MAX_PROVIDER_API_TIMEOUT_SECONDS
    assert sum(config.accounting_open_retry_seconds) == 672.0
    assert (
        sum(config.accounting_open_retry_seconds)
        + (len(config.accounting_open_retry_seconds) + 1) * rn.API_TIMEOUT_SECONDS
        < contracts.LEASE_TTL_SECONDS
    )
    config.accounting_open_retry_seconds = (0.0,)
    runner_ = rn.Runner(config)

    assert runner_.run_once() == 1
    assert runner_.abandoned == 0
    assert runner_.completed == [
        {"run_id": "r1", "result": {"status": "accepted"}}
    ]
    assert len(api.completion_attempts) == 2
    assert api.completion_attempts[0] is api.completion_attempts[1]
    captured = capsys.readouterr()
    assert captured.out.splitlines() == [
        "Lab Arena completion status: accounting_open",
        "Lab Arena completion status: accepted",
    ]
    assert captured.err == ""


@pytest.mark.parametrize(
    "output",
    [
        {"companies": [valid_company(1)]},
        {
            "schema_version": "leadpoet.lab_arena.scoring_output.v1",
            "scored_run_id": "r1",
            "breakdowns": [{"final_score": 71.0, "failure_reason": ""}],
        },
    ],
    ids=("execution", "score"),
)
def test_finished_nonempty_output_survives_the_full_provider_api_deadline(
    tmp_path, monkeypatch, output
):
    now = [int(datetime(2026, 9, 2, 1, 0, tzinfo=timezone.utc).timestamp())]
    start = now[0]

    class LateSettlementApi(FakeApi):
        def complete(self, envelope):
            self.completions.append(envelope)
            if now[0] - start < rn.MAX_PROVIDER_API_TIMEOUT_SECONDS:
                return {"status": "accounting_open", "open_calls": 1}
            return {"status": "accepted"}

    api = LateSettlementApi([])
    config = make_config(tmp_path, api, BridgingRuntime(calls=0))
    config.clock = lambda: datetime.fromtimestamp(now[0], tz=timezone.utc)
    sleeps = []

    def advance(delay):
        sleeps.append(delay)
        now[0] += int(delay)

    monkeypatch.setattr(rn.time, "sleep", advance)
    runner_ = rn.Runner(config)
    original = completion_envelope(output=output, timestamp=start)

    assert runner_._complete_with_retries(original) == {"status": "accepted"}
    assert sum(sleeps) == 672.0
    assert len(api.completions) == 16
    assert all(item["request_id"] == original["request_id"] for item in api.completions)
    assert all(item["body"] == original["body"] for item in api.completions)
    assert all(item["body"]["output"] for item in api.completions)
    assert [item["timestamp"] for item in api.completions] == (
        [start] * 9 + [start + 292] * 5 + [start + 592] * 2
    )
    assert all(
        verify(item["hotkey"], item["signature"], contracts.signed_request_message(item))
        for item in api.completions
    )


@pytest.mark.parametrize("clock_offset", (-271, 271))
def test_completion_refreshes_a_future_or_past_signature_before_the_attempt(
    tmp_path, clock_offset
):
    signed_at = int(datetime(2026, 9, 2, 1, 0, tzinfo=timezone.utc).timestamp())
    api = CompletionDocumentApi([], [{"status": "accepted"}])
    config = make_config(tmp_path, api, BridgingRuntime(calls=0))
    config.clock = lambda: datetime.fromtimestamp(
        signed_at + clock_offset, tz=timezone.utc
    )
    runner_ = rn.Runner(config)
    original = completion_envelope(
        output={"companies": [valid_company(1)]}, timestamp=signed_at
    )

    assert runner_._complete_with_retries(original) == {"status": "accepted"}
    assert len(api.completion_attempts) == 1
    refreshed = api.completion_attempts[0]
    assert refreshed["timestamp"] == signed_at + clock_offset
    assert refreshed["request_id"] == original["request_id"]
    assert refreshed["body"] == original["body"]
    assert refreshed["signature"] != original["signature"]


def test_accounting_open_default_retry_budget_is_fixed(tmp_path, monkeypatch):
    api = CompletionDocumentApi(
        [], [{"status": "accounting_open", "open_calls": 1}] * 16
    )
    config = make_config(tmp_path, api, BridgingRuntime(calls=0))
    now = [int(config.clock().timestamp())]
    config.clock = lambda: datetime.fromtimestamp(now[0], tz=timezone.utc)
    sleeps = []

    def advance(delay):
        sleeps.append(delay)
        now[0] += int(delay)

    monkeypatch.setattr(rn.time, "sleep", advance)
    runner_ = rn.Runner(config)

    with pytest.raises(rn.RunnerError, match="remained accounting_open"):
        runner_._complete_with_retries(
            completion_envelope(
                output={"companies": [valid_company(1)]}, timestamp=now[0]
            )
        )
    assert sleeps == list(config.accounting_open_retry_seconds)
    assert sum(sleeps) == 672.0
    assert len(api.completion_attempts) == 16


@pytest.mark.parametrize("status", ("accepted", "failed", "stale", "rejected"))
def test_terminal_completion_status_is_not_retried(tmp_path, monkeypatch, status):
    api = CompletionDocumentApi([], [{"status": status}])
    config = make_config(tmp_path, api, BridgingRuntime(calls=0))
    monkeypatch.setattr(
        rn.time,
        "sleep",
        lambda _delay: pytest.fail("terminal completion response was retried"),
    )
    runner_ = rn.Runner(config)

    assert runner_._complete_with_retries(
        completion_envelope(
            output={"companies": [valid_company(1)]},
            timestamp=int(config.clock().timestamp()),
        )
    ) == {"status": status}
    assert len(api.completion_attempts) == 1


def test_accounting_open_retry_exhaustion_abandons_without_logging_the_envelope(
    tmp_path, capsys
):
    api = CompletionDocumentApi(
        [lease()],
        [{"status": "accounting_open", "open_calls": 1}] * 3,
    )
    (tmp_path / "work").mkdir()
    config = make_config(
        tmp_path,
        api,
        BridgingRuntime(output={"companies": [valid_company(1)]}, calls=0),
    )
    config.accounting_open_retry_seconds = (0.0, 0.0)
    runner_ = rn.Runner(config)

    assert runner_.run_once() == 1
    assert runner_.abandoned == 1
    assert len(api.completion_attempts) == 3
    assert all(
        envelope is api.completion_attempts[0]
        for envelope in api.completion_attempts
    )
    captured = capsys.readouterr()
    assert captured.out.splitlines() == [
        "Lab Arena completion status: accounting_open",
    ] * 3
    assert captured.err == "Lab Arena run abandoned: RunnerError\n"
    assert "tok-r1" not in captured.out + captured.err
    assert "signature" not in captured.out + captured.err


def test_completion_rejection_is_logged_but_not_retried(tmp_path, capsys):
    api = CompletionDocumentApi(
        [lease()],
        [{"status": "rejected", "detail": "must-not-log"}],
    )
    (tmp_path / "work").mkdir()
    config = make_config(
        tmp_path,
        api,
        BridgingRuntime(output={"companies": [valid_company(1)]}, calls=0),
    )
    config.accounting_open_retry_seconds = (0.0, 0.0)
    runner_ = rn.Runner(config)

    assert runner_.run_once() == 1
    assert runner_.abandoned == 0
    assert len(api.completion_attempts) == 1
    captured = capsys.readouterr()
    assert captured.out == "Lab Arena completion status: rejected\n"
    assert captured.err == ""
    assert "must-not-log" not in captured.out



class RefusingEveryFrameApi(RefusingApi):
    """Every frame is refused by the Arena: the quota is gone."""

    def __init__(self, leases):
        super().__init__(leases, code="budget_exhausted")


class LoopingRuntime(BridgingRuntime):
    """A model that keeps calling after its quota is exhausted."""

    def __init__(self, frames):
        super().__init__(output={"companies": [valid_company(1)]}, calls=0)
        self.frames = frames
        self.statuses = []

    def run_icp(self, spec, **_):
        self.specs.append(spec)
        os.environ[shim.WORKER_SOCKET_ENV] = str(spec.socket_path)
        try:
            for _ in range(self.frames):
                try:
                    status, _headers, _body = shim.dispatch("deepline.execute", {"tool": "exa_search", "payload": {"query": "fintech"}}, 5000)
                    self.statuses.append(status)
                except shim.ShimError as exc:
                    self.statuses.append(str(exc))
        finally:
            os.environ.pop(shim.WORKER_SOCKET_ENV, None)
        spec.output_path.write_bytes(json.dumps(self.output).encode())
        return runtime.fake_result(exit_code=0, output_bytes=runtime.read_output(spec))


def test_after_repeated_refusals_the_worker_answers_frames_locally(tmp_path):
    """A model looping on a refused quota costs the Arena at most MAX_REFUSED_FRAMES round trips."""

    api = RefusingEveryFrameApi([lease()])
    runtime_ = LoopingRuntime(frames=rn.MAX_REFUSED_FRAMES + 40)
    (tmp_path / "work").mkdir()
    runner_ = rn.Runner(make_config(tmp_path, api, runtime_))
    assert runner_.run_once() == 1 and runner_.abandoned == 0
    assert len(api.provider_frames) == rn.MAX_REFUSED_FRAMES
    assert len(runtime_.statuses) == rn.MAX_REFUSED_FRAMES + 40
    assert all(status == 402 for status in runtime_.statuses[:rn.MAX_REFUSED_FRAMES])
    assert all("budget_exhausted" in str(status) for status in runtime_.statuses[rn.MAX_REFUSED_FRAMES:])
    assert api.completions[0]["body"]["result"]["resource_summary"]["provider_call_count"] == rn.MAX_REFUSED_FRAMES


def test_empty_image_cache_fails_runner_startup_before_api_or_claim(tmp_path, monkeypatch):
    from lab_arena import wiring, proxy_workers
    root = tmp_path / "runner"
    root.mkdir()
    api_calls = []
    exports = []
    monkeypatch.setattr(
        wiring, "prepare_validator_scoring",
        lambda *_args, **_kwargs: SimpleNamespace(
            parallelism=1, verified_proxies=SimpleNamespace(webshare_worker_count=0, excluded_workers=()),
        ),
    )
    monkeypatch.setattr(proxy_workers, "ProxyWorkerPool", lambda _value: object())
    monkeypatch.setattr(wiring.runtime, "RunscRuntime", lambda _config: object())
    monkeypatch.setattr(wiring, "registry_client_from_environment", lambda: object())
    monkeypatch.setattr(rn, "registry_image_exporter", lambda _client: lambda *_args: exports.append(True))
    monkeypatch.setattr(rn, "HttpArenaApiClient", lambda *_args: api_calls.append(True))
    monkeypatch.setattr(rn.shutil, "disk_usage", lambda _path: SimpleNamespace(free=0))
    keypair = SimpleNamespace(ss58_address=RUNNER.ss58_address, sign=lambda _message: b"signature")
    args = SimpleNamespace(round_id=None, work_dir=str(root), runsc_path="/usr/local/bin/runsc")
    with pytest.raises(rn.RunnerError, match="insufficient disk space for image export"):
        wiring.build_runner_from_environment(args, keypair=keypair)
    assert api_calls == []
    assert exports == []
    # Failed startup releases its shared cache lease for normal maintenance.
    from lab_arena.cache_retention import workspace_cache_lock
    with workspace_cache_lock(root, exclusive=True):
        pass


def test_empty_image_cache_accepts_existing_export_space_requirement(tmp_path, monkeypatch):
    exports = []
    required = min(rn.DEFAULT_IMAGE_CACHE_MAX_BYTES, rn.images.DEFAULT_MAX_ROOTFS_BYTES) + rn.images.DEFAULT_MAX_IMAGE_BYTES
    monkeypatch.setattr(rn.shutil, "disk_usage", lambda _path: SimpleNamespace(free=required))
    cache = rn.ImageCache(tmp_path / "images", lambda *_args: exports.append(True))
    assert cache._ready == {}
    assert exports == []


def test_warm_image_cache_needs_no_cold_export_reserve(tmp_path, monkeypatch):
    digest = "sha256:" + "a" * 64
    root = tmp_path / "images"
    entry = root / digest.replace(":", "-")
    (entry / "rootfs").mkdir(parents=True)
    (entry / ".exported").write_text(digest)
    exports = []
    monkeypatch.setattr(rn.shutil, "disk_usage", lambda _path: SimpleNamespace(free=0))
    cache = rn.ImageCache(root, lambda *_args: exports.append(True))
    assert cache.rootfs_for(digest) == entry / "rootfs"
    assert exports == []
    assert entry.exists()


@pytest.mark.parametrize("tree_kind", ("small", "at_limit", "oversize", "too_many", "symlink"))
def test_installer_workspace_preserves_final_admission_and_cleanup(
    tmp_path, monkeypatch, tree_kind,
):
    """Extra pip workspace never grants extra installed-tree bytes or types."""
    requirements = tmp_path / "requirements.txt"
    requirements.write_text("fixture-package==1.0.0\n", encoding="utf-8")
    target = tmp_path / "deps"
    target.mkdir()
    # Scale only final admission so the real guard and copy run without large I/O.
    monkeypatch.setattr(rn, "MAX_DEPENDENCY_BYTES", 8192)
    monkeypatch.setattr(rn, "MAX_DEPENDENCY_FILES", 3)
    stages = []
    calls = []

    def run(command, **kwargs):
        calls.append(command)
        if command[0] == "mount":
            assert command[4] == "size=1073741824,mode=0700,nosuid,nodev,noexec"
            stages.append(Path(command[-1]))
        elif command[0] == "umount":
            # A real unmount discards the read-only installed tmpfs tree.
            # The unprivileged fixture retains its files until normal cleanup.
            for directory, _, _ in os.walk(command[-1]):
                os.chmod(directory, 0o700)
        elif "pip" in command:
            install_target = Path(command[command.index("--target") + 1])
            # pip may retain archives outside its final target until it exits.
            (Path(kwargs["env"]["TMPDIR"]) / "wheel.whl").write_bytes(b"x" * 16384)
            if tree_kind == "symlink":
                (install_target / "unsafe").symlink_to(requirements)
            elif tree_kind == "too_many":
                for index in range(4):
                    (install_target / str(index)).write_bytes(b"x")
            else:
                size = {"small": 16, "at_limit": 8192, "oversize": 8193}[tree_kind]
                (install_target / "installed.py").write_bytes(b"x" * size)
        return type("Result", (), {"returncode": 0})()

    monkeypatch.setattr(rn.subprocess, "run", run)
    if tree_kind in ("small", "at_limit"):
        rn.install_binary_requirements(requirements, target)
        assert (target / "installed.py").stat().st_size == (16 if tree_kind == "small" else 8192)
        assert (target / "installed.py").stat().st_mode & 0o222 == 0
    else:
        expected = "unsafe type" if tree_kind == "symlink" else "cache limit"
        with pytest.raises(rn.AgentDependencyError, match=expected):
            rn.install_binary_requirements(requirements, target)
        assert not any(target.iterdir())
    assert len(stages) == 1 and not stages[0].exists()
    assert calls[-1] == ["umount", str(stages[0])]


@pytest.mark.parametrize("directory_bytes", (0, 4096, 1024 * 1024))
def test_dependency_payload_boundary_is_independent_of_directory_metadata(
    tmp_path, monkeypatch, directory_bytes,
):
    target = tmp_path / "deps"
    target.mkdir()
    directory = target / "package"
    directory.mkdir()
    payload = directory / "module.py"
    payload.write_bytes(b"x" * 32)
    original_lstat = Path.lstat

    def filesystem_metadata(path, *args, **kwargs):
        details = original_lstat(path, *args, **kwargs)
        if path == directory:
            fields = list(details)
            fields[6] = directory_bytes
            return os.stat_result(fields)
        return details

    monkeypatch.setattr(Path, "lstat", filesystem_metadata)
    monkeypatch.setattr(rn, "MAX_DEPENDENCY_BYTES", 32)
    monkeypatch.setattr(rn, "MAX_DEPENDENCY_FILES", 2)
    rn._lock_down_dependency_tree(target)
    assert payload.stat().st_mode & 0o222 == 0
    assert directory.stat().st_mode & 0o222 == 0
    assert target.stat().st_mode & 0o222 == 0


@pytest.mark.parametrize("threshold", ("regular_bytes", "entries"))
def test_dependency_limit_reports_bounded_counters_without_paths(
    tmp_path, monkeypatch, threshold,
):
    target = tmp_path / "deps"
    directory = target / "package"
    directory.mkdir(parents=True)
    (directory / "module.py").write_bytes(b"x" * 32)
    monkeypatch.setattr(rn, "MAX_DEPENDENCY_BYTES", 31 if threshold == "regular_bytes" else 32)
    monkeypatch.setattr(rn, "MAX_DEPENDENCY_FILES", 1 if threshold == "entries" else 2)
    with pytest.raises(rn.AgentDependencyError, match="cache limit") as caught:
        rn._lock_down_dependency_tree(target, site="source_cache")
    detail = caught.value.diagnostic_detail
    counters = dict(item.split("=", 1) for item in detail.split()[1:])
    assert counters == {
        "site": "source_cache", "threshold": threshold, "entries_seen": "2",
        "regular_bytes": "32", "directory_bytes": str(directory.stat().st_size),
        "max_entries": str(rn.MAX_DEPENDENCY_FILES),
        "max_regular_bytes": str(rn.MAX_DEPENDENCY_BYTES),
    }
    assert len(detail) <= rn.MAX_JUDGE_DIAGNOSTIC_CHARS
    assert str(tmp_path) not in detail


@pytest.mark.parametrize("failure", ("payload", "cache_footprint", "at_payload_limit"))
def test_source_cache_retains_final_payload_and_cache_footprint_limits(
    tmp_path, monkeypatch, failure,
):
    payload = _source_archive_with_requirements("fixture-package==1.0.0\n")
    monkeypatch.setattr(rn, "MAX_DEPENDENCY_BYTES", 32)

    def install(_requirements, target):
        package = target / "package"
        package.mkdir()
        (package / "module.py").write_bytes(b"x" * (33 if failure == "payload" else 32))

    cache_root = tmp_path / "sources"
    cache = rn.SourceCache(
        cache_root, lambda *_args: payload, dependency_installer=install,
        max_bytes=1 if failure == "cache_footprint" else rn.DEFAULT_SOURCE_CACHE_MAX_BYTES,
    )
    remove_cache_path = rn._remove_cache_path

    def remove_as_production_root(path):
        # Production runs as root. This unprivileged fixture must unlock its
        # own extracted read-only directories before the same cleanup call.
        for directory, _, _ in os.walk(path):
            os.chmod(directory, 0o700)
        remove_cache_path(path)

    monkeypatch.setattr(rn, "_remove_cache_path", remove_as_production_root)
    if failure == "at_payload_limit":
        with cache.acquire("run-1", "a" * 64, SOURCE_REF, "sub-fixture", len(payload)) as (_, dependencies):
            installed = dependencies / "package" / "module.py"
            assert installed.stat().st_size == rn.MAX_DEPENDENCY_BYTES
            assert installed.stat().st_mode & 0o222 == 0
            assert installed.parent.stat().st_mode & 0o222 == 0
        return
    error = rn.AgentDependencyError if failure == "payload" else rn.RunnerError
    with pytest.raises(error) as caught:
        with cache.acquire("run-1", "a" * 64, SOURCE_REF, "sub-fixture", len(payload)):
            pytest.fail("oversized dependency or cache footprint reached execution")
    if failure == "payload":
        assert "site=source_cache threshold=regular_bytes" in caught.value.diagnostic_detail
    else:
        assert "source exceeds runner cache capacity" in str(caught.value)
    assert list(cache_root.iterdir()) == []
    assert rn.DEFAULT_SOURCE_CACHE_MAX_BYTES == 2 * 1024 * 1024 * 1024


def test_installer_unmount_failure_does_not_remove_the_mounted_tree(tmp_path, monkeypatch):
    requirements = tmp_path / "requirements.txt"
    requirements.write_text("fixture-package==1.0.0\n", encoding="utf-8")
    target = tmp_path / "deps"
    target.mkdir()
    stages = []
    unmounts = []

    def run(command, **_kwargs):
        if command[0] == "mount":
            stages.append(Path(command[-1]))
        elif command[0] == "umount":
            unmounts.append(command)
            return SimpleNamespace(returncode=1)
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(rn.subprocess, "run", run)
    try:
        with pytest.raises(rn.RunnerError, match="filesystem cleanup failed"):
            rn.install_binary_requirements(requirements, target)
        assert unmounts == [["umount", str(stages[0])], ["umount", "-l", str(stages[0])]]
        assert stages[0].is_dir()
    finally:
        # The fixture made no real mount. Remove only its own retained scratch.
        for stage in stages:
            for directory, _, _ in os.walk(stage):
                os.chmod(directory, 0o700)
            shutil.rmtree(stage)
