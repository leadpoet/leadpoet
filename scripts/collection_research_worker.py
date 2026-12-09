"""Run one centrally pinned research assignment on the trusted Linux validator.

stdin/stdout are a private authenticated operator channel. Never print payloads
or environment values on errors. The OCI command and every mount are host-set.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import threading
import time
import uuid

from lab_arena import contracts, operations, output, runner, runtime, scoring, signal_judgments, source_bundle
from lab_arena.collection_intake import MODELS
from lab_arena.cache_retention import workspace_cache_lock
from lab_arena.collection_research import PipeAPI, encode, receive, send
from lab_arena.collection_workflow import CHAMPION_REV, PUBLIC_COMPANY_AGENT_REV
from lead_order_vault.standing_credit import plain_html_request
from lab_arena.collection_research_capture import (
    ResearchObservations,
    ResearchWebEgress,
)


def research_lease(identity, job, public_profile):
    """The local run lease. A public-company job's approved sources are plain-HTML
    Firecrawl scrapes in the vendor's basic mode, which the generic Deepline check
    treats as a proxy setting. run_assignment has already checked those sources.
    The runner admits exactly these request hashes, and the gateway checks each
    request again against the signed grant and tariff."""
    lease = {
        "run_id": identity,
        "kind": "execute",
        "deepline_catalog": job["deepline_catalog"],
        "reasoning_capture_policy": "full_generated_thinking_v1",
    }
    if public_profile:
        lease["public_company_requests"] = sorted(
            {contracts.document_hash(request) for request in job["public_company_requests"]}
        )
    return lease


def validated_completion(result, company_count):
    """A zero exit can accompany a failed native supervisor or partial checkpoint."""
    if result.stderr_truncated:
        return False
    summaries = []
    for line in result.stderr.splitlines():
        if not line.startswith(b"{"):
            continue
        try:
            doc = json.loads(line)
        except ValueError:
            continue
        if not isinstance(doc, dict):
            continue
        if "tyche_arena_error" in doc or "tyche_arena_supervisor_exit" in doc:
            return False
        if "tyche_arena_exit" in doc:
            summaries.append(doc["tyche_arena_exit"])
    if len(summaries) != 1 or not isinstance(summaries[0], dict):
        return False
    report = summaries[0]
    return (
        report.get("final_review_status") == "validated"
        and type(report.get("published_count")) is int
        and report["published_count"] == company_count
        and report.get("held_published_count") == 0
        and report.get("unconfirmed_published_count") == 0
    )


def trusted_rootfs(config, digest):
    """The exported rootfs of the frozen scorer image this case was graded with."""
    rootfs = config.rootfs.resolve(strict=True)
    if (
        config.image_digest != digest
        or not re.fullmatch(r"sha256:[a-f0-9]{64}", config.image_digest)
        or (rootfs.parent / ".exported").read_text().strip() != config.image_digest
        or rootfs.name != "rootfs"
        or not rootfs.is_dir()
    ):
        raise ValueError("trusted scorer image unavailable")
    return rootfs


def run_assignment(config, job, api, sandbox):
    public_profile = job.get("harness_commit") == PUBLIC_COMPANY_AGENT_REV
    if (
        set(job) - ({"public_company_requests"} if public_profile else set())
        != {
            "type",
            "job_id",
            "scenario_id",
            "model",
            "harness_commit",
            "evaluation_date",
            "allowed_hosts",
            "expires_at",
            "icp",
            "deepline_catalog",
            "scorer_image_digest",
        }
        or job["type"] != "research_start"
        or job["harness_commit"] not in (CHAMPION_REV, PUBLIC_COMPANY_AGENT_REV)
        or job["model"] not in MODELS
    ):
        raise ValueError("unexpected research assignment")
    if public_profile:
        requests = job.get("public_company_requests")
        if (job["allowed_hosts"] != [] or not isinstance(requests, list)
                or not 1 <= len(requests) <= 16
                or not all(isinstance(r, dict) and set(r) == {"tool", "payload"}
                           and r["tool"] == "firecrawl_scrape" and plain_html_request(r["payload"])
                           for r in requests)
                or len({r["payload"]["url"] for r in requests}) != len(requests)):
            raise ValueError("unexpected public research sources")
    identity = str(uuid.UUID(job["job_id"]))
    rootfs = trusted_rootfs(config, job["scorer_image_digest"])
    work = config.work_dir.resolve(strict=True)
    # The canonical execution host preinstalls the champion's pinned wheels.
    # Never install code supplied by the remote request or share writable mounts.
    deps = config.dependencies.resolve(strict=True)
    if not deps.is_dir() or deps.stat().st_mode & 0o222:
        raise ValueError("readonly dependencies required")
    contents = subprocess.check_output(
        [
            "git",
            "-C",
            str(config.champion_checkout),
            "archive",
            "--format=tar.gz",
            job["harness_commit"],
        ]
    )
    code_root = Path(runner.__file__).parent
    with tempfile.TemporaryDirectory(prefix="research-", dir=work) as td:
        root = Path(td)
        source = root / "source"
        source.mkdir()
        source_bundle.extract_source_archive(contents, source)
        if (
            not runner.SourceCache._compatible_dependencies(deps.parent)
            or (deps.parent / "source" / "requirements.txt").read_bytes()
            != (source / "requirements.txt").read_bytes()
        ):
            raise ValueError(
                "dependency cache ABI or requirements differ from pinned champion"
            )
        inp, out, sockets = (root / name for name in ["input", "output", "sockets"])
        for d in (inp, out, sockets):
            d.mkdir(mode=0o700)
        icp = dict(
            job["icp"]
        )  # exact retained private agent-visible input; no evaluator fields supplied
        schema = job["icp"].get("output_schema_version")
        if schema != "leadpoet.lab_arena.output.v6":
            raise ValueError("research requires company-only output")
        icp["output_schema_version"] = schema
        document = {
            "schema_version": "leadpoet.lab_arena.icp_input.v1",
            "icp": icp,
            "model": job["model"],
            "evaluation_date": job["evaluation_date"],
            "output_schema_version": schema,
            "company_limit": int(icp.get("max_companies", 5)),
            "deepline_catalog": job["deepline_catalog"],
            "provider_operations": [
                "openrouter.responses",
                "openrouter.chat",
                "deepline.execute",
                *sorted(operations.CATALOG_OPERATIONS),
            ],
        }
        if public_profile:
            document["public_company_requests"] = requests
        if not 1 <= document["company_limit"] <= 5:
            raise ValueError("invalid company limit")
        (inp / runtime.INPUT_FILE_NAME).write_bytes(encode(document))
        mounts = {
            name: runner._stage_agent_entrypoint(
                code_root / filename, root, filename=target
            )
            for name, (filename, target) in {
                "agent_entrypoint_path": ("agent_entrypoint.py", "agent-entrypoint.py"),
                "checkpoint_module_path": (
                    "lab_arena_checkpoint.py",
                    "lab_arena_checkpoint.py",
                ),
                "codex_module_path": ("lab_arena_codex.py", "lab_arena_codex.py"),
                "web_bridge_path": ("web_egress_bridge.py", "web-egress-bridge.py"),
                "automatic_capture_path": (
                    "automatic_capture.py",
                    "automatic_capture.py",
                ),
            }.items()
        }
        path = sockets / runtime.SANDBOX_SOCKET_NAME
        state = runner.RunState(
            lease=research_lease(identity, job, public_profile),
            lease_token="local",
            worker_observations=ResearchObservations(api.observation),
        )
        spec = runtime.SandboxSpec(
            sandbox_id="collection-" + identity,
            rootfs_path=rootfs,
            input_dir=inp,
            output_dir=out,
            socket_path=path,
            entry_command=runtime.AGENT_ENTRY_COMMAND + ("--locked-research",),
            working_dir=runtime.AGENT_WORKING_DIR,
            evaluation_date=job["evaluation_date"],
            random_seed=int(hashlib.sha256(identity.encode()).hexdigest()[:8], 16),
            source_dir=source,
            dependency_dir=deps,
            wall_clock_seconds=config.seconds,
            **mounts,
        )
        server = runner.WorkerSocketServer(path, api, state)
        with ResearchWebEgress(
            sockets / runtime.SANDBOX_WEB_SOCKET_NAME,
            proxy_url=config.web_proxy,
            allowed_hosts=job["allowed_hosts"],
            expires_at=job["expires_at"],
        ) as egress:
            server.start()
            try:
                result = sandbox.run_icp(spec)
            finally:
                server.stop()
        for raw in result.automatic_capture_handoff:
            if not server._allow_training_frame(len(raw)) or not json.loads(
                server._handle_training_control(raw, replayed=True) or b"{}"
            ).get("recorded"):
                state.worker_observations.failures.add("capture_incomplete")
        capture = {
            "recorder_complete": (result.automatic_capture_summary or {}).get(
                "complete"
            )
            is True
            and not result.automatic_capture_handoff_invalid
            and not state.worker_observations.failures,
            "direct_connections": egress.licensed_connection_count,
        }
        if (
            result.timed_out
            or result.exit_code != 0
            or result.output_error
            or not result.output_bytes
            or result.checkpoint_output_invalid
        ):
            raise ValueError("no complete research result")
        parsed = output.output_document_from_bytes(
            result.output_bytes,
            require_intent_dates=True,
            expected_schema_version=schema,
        )
        return {
            "type": "research_result",
            "http_capture": capture,
            "execution_completed": validated_completion(
                result, len(parsed["companies"])
            ),
            "job_id": identity,
            "companies": parsed["companies"],
        }


GRADE_SECONDS = 1800
GRADE_LEASE_FIELDS = {"run_id", "assignment_id", "kind", "scored_run_id", "scored_output",
                      "scorer_policy", "icp", "evaluation_date", "image_digest", "image_reference"}


class GradeAPI:
    """Credential-free scorer API: provider frames go to the gateway's platform broker."""

    def __init__(self, reader, writer, run_id):
        self.reader, self.writer, self.run_id = reader, writer, run_id
        self.lock = threading.Lock()
        # Set once the relay is gone; the sandbox is then stopped promptly.
        self.broken = threading.Event()

    def provider(self, run_id, lease_token, frame):
        with self.lock:
            if self.broken.is_set():
                raise runner.RunnerError("research grade relay closed")
            try:
                send(self.writer, {"type": "grade_provider", "frame": frame})
                answer = receive(self.reader)
            except (OSError, ValueError):
                self.broken.set()  # EOF, broken pipe or a damaged frame.
                raise runner.RunnerError("research grade relay closed") from None
        if set(answer) != {"type", "document"} or answer["type"] != "grade_provider_result":
            self.broken.set()
            raise runner.RunnerError("research grader refused request")
        return answer["document"]

    def clock(self):
        """Sandbox clock that jumps past any deadline once the relay is gone."""
        return time.monotonic() + (10.0 ** 9 if self.broken.is_set() else 0.0)

    def quota_usage(self, run_id, lease_token, *, include_sourcing_cost=False):
        raise runner.RunnerError("research grades have no sourcing quota")

    def signal_judgment(self, run_id, lease_token, request):
        """A fresh grade neither reuses nor publishes Arena signal judgments.

        Every claim is a local miss, so the scorer judges each signal natively.
        """
        operation = request.get("operation")
        if operation == "candidates":
            return {"candidates": []}
        if operation == "complete":
            return {"status": "released" if request.get("judgment") is None else "stored",
                    "reference": request.get("reference")}
        if operation != "claim":
            raise runner.RunnerError("unsupported research signal operation")
        key = contracts.document_hash(["research-grade", self.run_id, request.get("company_index"),
                                       request.get("signal_index"), request.get("checkpoint_kind")])
        return {"status": "miss", "reference": {
            "schema_version": signal_judgments.REFERENCE_VERSION, "cache_key": key,
            "signal_input_hash": key, "authority_slot": 0,
        }}


def run_grade(config, start, api, sandbox):
    """Run the frozen scorer on one gateway grade lease, with no network but the socket."""
    lease = start.get("lease") if set(start) == {"type", "lease"} else None
    if (
        start.get("type") != "grade_start"
        or not isinstance(lease, dict)
        or not GRADE_LEASE_FIELDS <= set(lease)
        or lease["kind"] != "score"
        or not all(isinstance(lease[k], str) and lease[k].startswith("research-grade")
                   for k in ("run_id", "assignment_id", "scored_run_id"))
    ):
        raise ValueError("unexpected research grade")
    rootfs = trusted_rootfs(config, lease["image_digest"])
    signed = lease.get("scoring_wall_clock_seconds", contracts.SCORING_WALL_CLOCK_SECONDS)
    if type(signed) is not int or signed < 30:
        raise ValueError("invalid research grade time limit")
    wall = min(signed, GRADE_SECONDS)
    work = config.work_dir.resolve(strict=True)
    with tempfile.TemporaryDirectory(prefix="grade-", dir=work) as td:
        root = Path(td)
        inp, out, sockets = (root / name for name in ["input", "output", "sockets"])
        for d in (inp, out, sockets):
            d.mkdir(mode=0o700)
        document, environment = runner.scoring_sandbox_input(
            lease, lease["icp"], str(lease["evaluation_date"]))
        (inp / runtime.INPUT_FILE_NAME).write_bytes(encode(document))
        path = sockets / runtime.SANDBOX_SOCKET_NAME
        state = runner.RunState(lease=dict(lease), lease_token="local")
        spec = runtime.SandboxSpec(
            sandbox_id="grade-" + contracts.document_hash(lease["run_id"])[7:39],
            rootfs_path=rootfs,
            input_dir=inp,
            output_dir=out,
            socket_path=path,
            entry_command=runtime.SCORER_ENTRY_COMMAND,
            working_dir=runtime.SCORER_WORKING_DIR,
            evaluation_date=str(lease["evaluation_date"]),
            random_seed=int(contracts.document_hash(lease["assignment_id"])[7:15], 16) % (2 ** 32),
            wall_clock_seconds=wall,
            extra_environment=environment,
        )
        server = runner.WorkerSocketServer(path, api, state)
        server.start()
        try:
            result = sandbox.run_icp(spec, clock=api.clock)
        finally:
            server.stop()
    if api.broken.is_set():
        return {"type": "grade_error", "code": "relay_closed"}
    if result.timed_out:
        return {"type": "grade_error", "code": "judge_timeout"}
    if result.output_error or result.output_bytes is None:
        return {"type": "grade_error", "code": "judge_error"}
    try:
        output_document = scoring.scoring_output_from_bytes(result.output_bytes)
    except scoring.ScoringError:
        return {"type": "grade_error", "code": "scoring_output_invalid"}
    return {"type": "grade_result", "document": output_document}


def _grade(args, start, reader, wire, sandbox):
    try:
        return run_grade(args, start, GradeAPI(reader, wire, (start.get("lease") or {}).get("run_id")), sandbox)
    except Exception as exc:
        return {"type": "grade_error", "code": type(exc).__name__}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--champion-checkout", type=Path, required=True)
    parser.add_argument("--rootfs", type=Path, required=True)
    parser.add_argument("--image-digest", required=True)
    parser.add_argument("--dependencies", type=Path, required=True)
    parser.add_argument("--work-dir", type=Path, required=True)
    parser.add_argument("--runsc", type=Path, default=Path("/usr/local/bin/runsc"))
    # The research agent is an Arena champion that Arena runs under the signed
    # checkpoint deadline. It keeps an exit margin and a final review from its
    # wall clock, and the result counts only when that review validates. The
    # five-minute ICP limit leaves no research time, so use the checkpoint limit.
    parser.add_argument("--seconds", type=int, default=contracts.CHECKPOINT_WALL_CLOCK_SECONDS)
    args = parser.parse_args(argv)
    if not 60 <= args.seconds <= contracts.CHECKPOINT_WALL_CLOCK_SECONDS:
        parser.error("invalid time limit")
    args.web_proxy = os.environ.get("LEADPOET_COLLECTION_WEB_PROXY") or None
    # Reserve stdout exclusively for the private protocol even if a legacy
    # component writes a progress line. Do not log traces from this process.
    wire = sys.stdout.buffer
    sys.stdout = sys.stderr
    try:
        job = receive(sys.stdin.buffer)
        if job == {"type": "idle"}:
            return 0
        sandbox_work = args.work_dir.resolve(strict=True) / "sandboxes"
        sandbox_work.mkdir(mode=0o700, exist_ok=True)
        sandbox = runtime.RunscRuntime(
            runtime.RuntimeConfig(runsc_path=args.runsc, work_dir=sandbox_work)
        )
        cache_root = args.rootfs.resolve(strict=True).parents[2]
        with workspace_cache_lock(cache_root, exclusive=False, create=False):
            if job.get("type") == "grade_start":
                # Grade-only operator check: no research assignment runs.
                start = job
            else:
                result = run_assignment(args, job, PipeAPI(sys.stdin.buffer, wire), sandbox)
                send(wire, result)
                # The gateway may now ask for a fresh native grade of the result.
                start = receive(sys.stdin.buffer, allow_eof=True)
            graded = None
            # Answer each grade attempt (Arena-style retries) until the gateway closes.
            while start is not None:
                graded = _grade(args, start, sys.stdin.buffer, wire, sandbox)
                send(wire, graded)
                start = receive(sys.stdin.buffer, allow_eof=True)
        return 0 if graded is None or graded["type"] == "grade_result" else 1
    except Exception as exc:
        send(wire, {"type": "research_error", "code": type(exc).__name__})
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
