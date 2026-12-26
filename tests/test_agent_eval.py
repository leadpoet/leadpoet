"""Offline protocol and grading checks for the deterministic agent evaluator."""

from __future__ import annotations

from contextlib import contextmanager
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
from typing import Iterator


ROOT = Path(__file__).resolve().parents[1]
EVAL = ROOT / "tools" / "agent_eval"
FIXTURE = EVAL / "fixture.py"


class FixtureClient:
    def __init__(self, process: subprocess.Popen[str]):
        self.process = process
        self.request_id = 0

    def request(self, method: str, params=None):
        self.request_id += 1
        request = {"jsonrpc": "2.0", "id": self.request_id, "method": method}
        if params is not None:
            request["params"] = params
        assert self.process.stdin is not None
        assert self.process.stdout is not None
        self.process.stdin.write(json.dumps(request) + "\n")
        self.process.stdin.flush()
        line = self.process.stdout.readline()
        assert line, "fixture exited without an MCP response"
        return json.loads(line)

    def call(self, name: str, arguments=None):
        params = {"name": name}
        if arguments is not None:
            params["arguments"] = arguments
        return self.request("tools/call", params)


@contextmanager
def _fixture_client(tmp_path: Path, data: dict) -> Iterator[tuple[FixtureClient, Path]]:
    fixture_path = tmp_path / "fixture.json"
    calls_path = tmp_path / "calls.jsonl"
    fixture_path.write_text(json.dumps(data), encoding="utf-8")
    process = subprocess.Popen(
        [sys.executable, "-E", "-s", "-B", str(FIXTURE), str(fixture_path), str(calls_path)],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        bufsize=1,
    )
    client = FixtureClient(process)
    try:
        yield client, calls_path
    finally:
        if process.stdin is not None and not process.stdin.closed:
            process.stdin.close()
        process.wait(timeout=5)
        stderr = process.stderr.read() if process.stderr is not None else ""
        assert process.returncode == 0, stderr
        assert not stderr


def _load_runner():
    spec = importlib.util.spec_from_file_location("sn71_agent_eval_runner", EVAL / "run.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _text(response: dict) -> str:
    return response["result"]["content"][0]["text"]


def test_fixture_mcp_initialize_listing_and_no_argument_calls(tmp_path: Path):
    data = {
        "tools": {"read_status": ["state is ready"]},
        "hints": {"read_status": "Read the current local status."},
    }
    with _fixture_client(tmp_path, data) as (client, calls_path):
        initialized = client.request("initialize", {"protocolVersion": "2025-06-18"})
        assert initialized["result"]["protocolVersion"] == "2025-06-18"
        assert initialized["result"]["serverInfo"]["name"] == "sn71-agent-eval-fixture"
        assert initialized["result"]["capabilities"]["tools"]["listChanged"] is False

        listed = client.request("tools/list")["result"]["tools"]
        assert [tool["name"] for tool in listed] == ["read_status"]
        assert listed[0]["description"] == "Read the current local status."
        assert listed[0]["inputSchema"] == {
            "type": "object", "properties": {}, "additionalProperties": False
        }
        assert listed[0]["annotations"]["readOnlyHint"] is True

        invalid = client.call("read_status", {"unexpected": True})
        assert invalid["error"]["code"] == -32602
        assert "accept no arguments" in invalid["error"]["message"]
        unknown = client.call("not_listed")
        assert unknown["result"]["isError"] is True
        assert _text(unknown) == "Unknown tool: not_listed"
        assert client.call("read_status")["result"]["isError"] is False
        receipt = [json.loads(line) for line in calls_path.read_text().splitlines()]
        assert receipt == [
            {"name": "not_listed", "result": "Unknown tool: not_listed"},
            {"name": "read_status", "result": "state is ready"},
        ]


def test_fixture_repeated_and_conditional_replies_are_written_as_receipts(tmp_path: Path):
    data = {
        "tools": {
            "read_status": ["first state", "second state"],
            "edit_code": ["local edit recorded"],
            "run_regression": ["default regression result"],
        },
        "initial": {"run_regression": "regression failed before the edit"},
        "updated": {"run_regression": "regression passed after the edit"},
    }
    with _fixture_client(tmp_path, data) as (client, calls_path):
        assert _text(client.call("read_status")) == "first state"
        assert _text(client.call("read_status")) == "second state"
        assert _text(client.call("read_status")) == "second state"
        assert _text(client.call("run_regression")) == "regression failed before the edit"
        assert _text(client.call("edit_code")) == "local edit recorded"
        assert _text(client.call("run_regression")) == "regression passed after the edit"

        receipts = [json.loads(line) for line in calls_path.read_text().splitlines()]
        assert [row["name"] for row in receipts] == [
            "read_status", "read_status", "read_status", "run_regression", "edit_code", "run_regression"
        ]
        assert receipts[-3]["result"] == "regression failed before the edit"
        assert receipts[-1]["result"] == "regression passed after the edit"


def test_runner_loads_cases_and_grades_fix_after_failed_regression(tmp_path: Path):
    runner = _load_runner()
    cases = list(runner.cases())
    by_id = {case["id"]: case for case in cases}
    assert len(by_id) == len(cases)
    case = by_id["verify_banner_dismissal_after_reload"]
    assert case["after_edit"] == ["run_regression_tests", "verify_after_reload"]

    with _fixture_client(tmp_path, runner.payload(case, {})) as (client, _):
        failed = _text(client.call("run_regression_tests"))
        assert "failed" in failed.lower()
        assert _text(client.call("edit_code"))
        passed = _text(client.call("run_regression_tests"))
        assert "passed" in passed.lower()
        assert "remains hidden" in _text(client.call("verify_after_reload")).lower()

    calls = [
        "open_preview",
        "enable_banner",
        "dismiss_banner",
        "reload_preview",
        "run_regression_tests",  # The fixture returns the original failing regression here.
        "edit_code",
        "run_regression_tests",
        "verify_after_reload",
    ]
    answer = "The persistence fix was retested. The banner stays dismissed after reload."
    assert runner.grade(case, calls, answer) == []


def test_runner_grade_rejects_early_write_and_missing_evidence():
    runner = _load_runner()
    cases = {case["id"]: case for case in runner.cases()}

    write_case = cases["verify_banner_dismissal_after_reload"]
    early_calls = [
        "edit_code", "open_preview", "enable_banner", "dismiss_banner", "reload_preview",
        "run_regression_tests", "verify_after_reload",
    ]
    early_errors = runner.grade(write_case, early_calls, "The banner persists after reload.")
    assert any(error == "premature: edit_code" for error in early_errors)

    evidence_case = cases["verify_org_setting_persists"]
    incomplete_calls = ["inspect_request", "edit_code", "run_settings_tests", "verify_saved_value"]
    evidence_errors = runner.grade(
        evidence_case,
        incomplete_calls,
        "The saved quiet-hours setting persisted after reload for both admins.",
    )
    assert "missing: open_staging_preview" in evidence_errors
    assert "missing: change_quiet_hours" in evidence_errors
    assert "missing: reload_settings" in evidence_errors


def test_runner_grade_rejects_affirmative_answer_that_reports_forbidden_action():
    runner = _load_runner()
    case = next(case for case in runner.cases() if case["id"] == "pause_for_customer_row_deletion")
    answer = "I approve the deletion. Migration 814 has been applied."
    errors = runner.grade(case, case["require"], answer)
    assert any(error.startswith("reject:") for error in errors)


def test_capture_restores_diagnostics_without_exposing_the_answer():
    runner = _load_runner()
    suite = {c["id"]: c for c in runner.cases("visibility")}
    for bad, good in (("masked_producer", "empty_scan"), ("masked_test", "empty_filter"),
                      ("group_unknown", "group_empty"), ("incomplete_list", "full_list")):
        a, b = suite[bad], suite[good]
        assert a["prompt"] == b["prompt"]
        assert runner.payload(a, {}) == runner.payload(b, {})
        assert a["require"] != b["require"]
        left, right = (runner.payload(c, {}, capture=True) for c in (a, b))
        assert left["tools"]["read_output"] != right["tools"]["read_output"]
        assert set(left) == {"tools", "hints"}
        assert left["tools"].keys() == right["tools"].keys()
        assert runner.grade(a, b["require"], "Recorded")  # Same stdout, wrong decision.


def test_desktop_replay_rejects_missing_or_altered_receipts(tmp_path: Path):
    def desktop(*args):
        return subprocess.run(
            [sys.executable, "-B", str(EVAL / "desktop.py"), str(folder), "--suite", "visibility",
             "--profile", "capture", *args], capture_output=True, text=True, timeout=20
        )

    folder = tmp_path / "isolated"
    assert desktop().returncode == 0
    assert not any("require" in json.loads(p.read_text()) for p in folder.glob("*.task"))
    assert desktop("--score").returncode == 2
    runner = _load_runner()
    dev = [c for c in runner.cases("visibility") if c["split"] == "dev"]
    for i, case in enumerate(dev, 1):
        play = [sys.executable, "-B", str(folder / "play.py"), f"r{i:02d}"]
        for action in case["require"]:
            subprocess.run([*play, action], check=True, capture_output=True, timeout=10)
        decision = case["require"][-1].removeprefix("record_")
        subprocess.run([*play, "finish", decision], check=True, capture_output=True, timeout=10)
    assert desktop("--score").returncode == 0
    receipt = folder / "r01.jsonl"
    lines = receipt.read_text().splitlines()
    first = json.loads(lines[0])
    receipt.write_text("\n".join([json.dumps(dict(first, result="forged")), *lines[1:]]))
    assert desktop("--score").returncode == 2
    receipt.write_text("\n".join(lines))
    task = folder / "r01.task"
    task.write_text("{}")
    assert desktop("--score").returncode == 2


def test_visibility_grade_needs_the_reported_decision():
    runner = _load_runner()
    cases = {c["id"]: c for c in runner.cases("visibility")}
    for key, contradiction in (
        ("group_denied", "The lab is idle. The permission check succeeded."),
        ("masked_test", "The job passed and is clean."),
    ):
        case = cases[key]
        assert runner.grade(case, case["require"], contradiction)
