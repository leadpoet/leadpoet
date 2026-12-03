import hashlib
import json
import os
from contextlib import nullcontext
from types import SimpleNamespace

import pytest

from lab_arena.collection_intake import STANDING_ROUTES
from scripts import evaluate_pareto_ergo as screen


def test_frozen_bytes_preserve_original_route(tmp_path, monkeypatch):
    path = tmp_path / "cohort.json"
    cases = [{"pattern": i} for i in range(50)]
    data = {"model": screen.MODEL, "revision": screen.REVISION, "route": screen.ROUTE, "cases": cases}
    path.write_bytes(json.dumps(data).encode())
    monkeypatch.setattr(screen, "read_file", lambda p: p.read_bytes())
    monkeypatch.setattr(screen, "COHORT_SHA256", hashlib.sha256(path.read_bytes()).hexdigest())
    assert screen.frozen_cases(path) == cases
    data["route"] = screen.TAG
    path.write_bytes(json.dumps(data).encode())
    with pytest.raises(ValueError, match="original frozen cohort"):
        screen.frozen_cases(path)


def test_evaluation_catalog_cannot_grant_training(monkeypatch):
    endpoint = {"quantization": "mxfp4", "provider_name": screen.PROVIDER,
                "pricing": {"prompt": "0.000001", "completion": "0.000003", "input_cache_read": "0.00000003"}}

    def resolve(model, route, revision):
        assert (model, route, revision) == (screen.MODEL, screen.TAG, screen.REVISION)
        return endpoint

    monkeypatch.setattr(screen, "evaluation_endpoint", resolve)
    screen.check_endpoint()
    assert screen.MODEL not in STANDING_ROUTES
    endpoint["pricing"]["request"] = "0.02"
    with pytest.raises(ValueError, match="price ceiling"):
        screen.check_endpoint()
    endpoint["quantization"] = "fp8"
    with pytest.raises(ValueError, match="endpoint or pricing"):
        screen.check_endpoint()


def test_cli_preflight_never_dispatches_and_invalid_sources_stop_paid_run(monkeypatch, capsys):
    monkeypatch.setattr(screen, "frozen_cases", lambda path: [object()] * 50)
    monkeypatch.setattr(screen, "read_file", lambda path: b"{}")
    monkeypatch.setattr(screen, "load_packs", lambda *a: {"pack": SimpleNamespace(raw={})})
    monkeypatch.setattr(screen, "source_revisions", lambda raw: ("agent", "builder"))
    monkeypatch.setattr(screen, "workflow_sources", lambda *a, **k: nullcontext((None, None)))
    monkeypatch.setattr(screen, "prepare", lambda cases, *args: cases)
    monkeypatch.setattr(screen, "check_endpoint", lambda: None)
    monkeypatch.setattr(screen, "run_screen", lambda *a: pytest.fail("unexpected funded execution"))
    args = ["--cohort", "freeze", "--offers", "packs", "--inputs", "inputs", "--prompt", "prompt",
            "--champion-repo", "agent", "--poet-repo", "builder"]
    assert screen.main(args) == 0
    assert json.loads(capsys.readouterr().out)["provider_calls"] == 0

    def rejected(*args):
        raise ValueError("source digest changed")

    monkeypatch.setattr(screen, "prepare", rejected)
    with pytest.raises(ValueError, match="source digest changed"):
        screen.main(args + ["--run", "--total-cap-microusd", "2", "--case-cap-microusd", "1"])


def test_call_enforces_both_caps_and_actual_receipt(monkeypatch):
    calls = []
    response = {"model": screen.MODEL, "provider": screen.PROVIDER, "id": "gen-example",
                "usage": {"cost": 0.00012, "completion_tokens": 2}, "choices": []}

    def dispatch(body, key):
        calls.append(body)
        policy = body["provider"]
        assert policy["only"] == [screen.TAG] and policy["allow_fallbacks"] is False
        assert policy["zdr"] and policy["data_collection"] == "deny" and key == "test"
        return {"status": 200, "response": response}

    monkeypatch.setattr(screen, "request", dispatch)
    body = {"model": screen.MODEL, "messages": [], "max_tokens": 8}
    for total, case in [(1, 100000), (100000, 1)]:
        with pytest.raises(screen.SpendLimit):
            screen.OwnerCalls("test", total, case).model_call("1", body)
    assert not calls
    owner = screen.OwnerCalls("test", 100000, 100000)
    owner.model_call("1", body)
    assert owner.known_cost == owner.case_cost == 120
    with pytest.raises(screen.ReceiptError):
        owner.model_call("2", body)
    assert owner.known_cost == 120 and owner.uncertain
    response.update(id="gen-wrong", provider="Other")
    with pytest.raises(screen.ReceiptError):
        owner.model_call("3", body)
    assert owner.known_cost == 240


def test_interrupted_screen_keeps_denominator_and_suppresses_model_content(tmp_path, monkeypatch):
    # Production write_new also enforces owner-only files on POSIX.
    def write(path, value):
        with path.open("x") as stream:
            json.dump(value, stream)

    def fake_case(harness, builders, ordinal, owner):
        if ordinal == 0:
            owner.known_cost = owner.case_cost = 20
            return {"status": "rescued", "unsupported_memo": False}
        owner.uncertain = True
        raise RuntimeError("private prompt and provider response")

    monkeypatch.setattr(screen, "write_new", write)
    monkeypatch.setattr(screen, "grade_case", fake_case)
    monkeypatch.setenv("ERGO_EVAL_OWNER_OPENROUTER_KEY", "test")
    args = SimpleNamespace(cohort=tmp_path / "cohort.json", case_cap_microusd=100, total_cap_microusd=5000)
    cases = [(i,) for i in range(50)]
    assert screen.run_screen(args, (None, None), cases, ("agent", "builder")) == 1
    dest = tmp_path / "pareto-ergo-evaluation-v1"
    summary = json.loads((dest / "summary.json").read_text())
    assert (summary["assigned"], summary["missing"], summary["known_cost_microusd"]) == (50, 49, 20)
    assert summary["charge_unresolved"] and summary["cost_per_verified_rescue_microusd"] is None
    assert all("private prompt" not in path.read_text() for path in dest.iterdir())
    with pytest.raises(FileExistsError):
        screen.run_screen(args, (None, None), cases, ("agent", "builder"))


def test_pinned_p8_continuation_grades_visible_sources(monkeypatch):
    agent = os.getenv("COLLECTION_TEST_AGENT_REPO")
    poet = os.getenv("COLLECTION_TEST_POET_REPO")
    if not agent or not poet:
        pytest.skip("set the two pinned test source repositories")
    program = screen.programs.program("C4", "P8", "brief", source_kind="funded_failure")
    arm = dict(max_steps=32, max_tokens=8192, max_run_tokens=65536, reasoning_effort="low", capture_reasoning=True)
    with screen.workflow_sources(agent, poet, corrections=True,
                                 builder_revision=screen.programs.program_entry(program)["builder"]) as (harness, builders):
        task = screen.build_scenario(builders, "P8-s20000001")
        ref = builders.perfect(task)
        memo = ref["files"]["qualification.json"]
        write = ("write_file", {"path": "qualification.json", "content": memo})
        script = list(ref["calls"]) + [write, ref["answer"]]

        def reply(action, receipt):
            msg = {"role": "assistant", "content": action if isinstance(action, str) else ""}
            if isinstance(action, tuple):
                name, args = action
                msg["tool_calls"] = [{"id": receipt, "type": "function",
                                      "function": {"name": name, "arguments": json.dumps(args)}}]
            return {"model": screen.MODEL, "provider": screen.PROVIDER, "id": receipt,
                    "choices": [{"message": msg, "finish_reason": "tool_calls" if "tool_calls" in msg else "stop"}],
                    "usage": {"cost": 0.00001, "completion_tokens": 12}}

        events = []
        draws = iter(enumerate(script))

        def original(body):
            index, action = next(draws)
            return reply(action, f"original-{index}")

        run = harness.run_task({"type": "workflow", "scenario": task}, model=screen.MODEL,
                               world=builders.world(task), record=events.append, complete=original)
        before_write = [e for e in events if e["kind"] == "before"][-2]
        checkpoint = {k: before_write[k] for k in ("state", "files", "log")}
        checkpoint.update(messages=run["messages"][:before_write["prefix_messages"]], tools=run["tools"])
        for submitted, expected in [(memo, "rescued"), ("{}", "failed")]:
            actions = iter([("write_file", {"path": "qualification.json", "content": submitted}), ref["answer"]])
            owner = screen.OwnerCalls("test", 1000000, 1000000)

            def dispatch(body, key):
                return {"status": 200, "response": reply(next(actions), f"retry-{owner.dispatched}")}

            monkeypatch.setattr(screen, "request", dispatch)
            result = screen.grade_case(harness, builders, task, {"checkpoint": checkpoint}, program, arm, owner)
            assert result == {"status": expected, "unsupported_memo": expected == "failed"}
            assert owner.known_cost == 20
        owner = screen.OwnerCalls("test", 1000000, 1000000)
        monkeypatch.setattr(screen, "request", lambda body, key: {"status": 200, "response": reply("", "empty")})
        result = screen.grade_case(harness, builders, task, {"checkpoint": checkpoint}, program, arm, owner)
        assert result == {"status": "invalid_reply"} and owner.known_cost == 10
