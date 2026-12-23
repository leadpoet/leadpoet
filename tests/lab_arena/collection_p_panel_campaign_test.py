"""The P-panel loop, its replay and the gateway's next-request digest, on a stub engine and the pinned one."""
from contextlib import nullcontext
import json
import os
from pathlib import Path
from types import SimpleNamespace

import pytest

from lab_arena import p_panel_campaign as campaign
from lab_arena import p_panel_cases as cases
from lab_arena import ranked_campaign
from lab_arena.ranked_campaign import MINI, REVISIONS, SONNET, digest

UNIT = "contact-P9:40000000"
OPENING = [{"role": "system", "content": "Use the tools, then answer."}, {"role": "user", "content": "Find the owner."}]
FORMAT = {"type": "json_schema", "json_schema": {"name": "actions", "strict": True, "schema": {"type": "object"}}}
LOOKUP = json.dumps({"calls": [{"name": "lookup", "arguments": {"q": "owner"}}], "answer": None})
HARNESS = os.environ.get("P_PANEL_TEST_HARNESS")
requires_harness = pytest.mark.skipif(not HARNESS or not Path(HARNESS).is_dir(),
                                      reason="set P_PANEL_TEST_HARNESS to a staged P-panel Poet tree")


def answer(text):
    return json.dumps({"calls": [], "answer": text})


def stub_engine(monkeypatch):
    """A small native world: each call returns a result, an empty call list ends and grades the answer."""
    registered = {"unit": UNIT, "scenario_id": cases.scenario_id(UNIT), "task_sha256": "a" * 64,
                  "initial_messages_sha256": digest(OPENING), "action_schema_sha256": digest(FORMAT)}

    def advance(root, unit, contents, *, end=None, protocol="v1"):
        assert root == "root" and unit == UNIT and protocol == "v1"
        messages, finish, final, used = [dict(m) for m in OPENING], None, "", 0
        for index, content in enumerate(contents):
            try:
                calls = json.loads(content)["calls"]
            except (TypeError, ValueError, KeyError):
                finish = "invalid_actions"
                break
            if not calls:
                finish, final = "answered", json.loads(content)["answer"]
                break
            used += len(calls)
            if index == cases.MAX_TURNS - 1:
                finish = "step_limit"
                break
            messages += [{"role": "assistant", "content": content},
                         {"role": "user", "content": json.dumps({"tool_results": [index], "turns_remaining": 63 - index})}]
        finish = finish or end
        identity = {key: registered[key] for key in ("unit", "task_sha256", "initial_messages_sha256",
                                                     "action_schema_sha256")}
        if finish is None:
            return {**identity, "state": "open", "messages": messages, "response_format": FORMAT,
                    "tool_call_counts": {"lookup": used}}
        passed = final == "Dana Reyes"
        return {**identity, "state": "terminal", "finish": finish, "turns": len(contents),
                "tool_call_counts": {"lookup": used}, "passed": passed, "score": 1.0 if passed else 0.25,
                "hard_fail": False, "verdict": {"reason": "private grader text"}}

    stub = SimpleNamespace(advance=advance, replay_session=lambda *_: nullcontext(advance),
                           case=lambda unit, protocol="v1": registered, pins=cases.pins,
                           scenario_id=cases.scenario_id,
                           MAX_TURNS=cases.MAX_TURNS, harness_commit=cases.harness_commit,
                           CASES_SHA256=cases.CASES_SHA256, ENGINE_SHA256=cases.ENGINE_SHA256)
    monkeypatch.setattr(campaign, "cases", stub)
    return stub


def scripted(model, script, *, finish_reason="stop", served=None):
    sent = []

    def call(body):
        index = len(sent)
        reply = {"id": f"gen-{index}", "model": served or REVISIONS[model],
                 "usage": {"prompt_tokens": 100 + index, "completion_tokens": 10,
                           "completion_tokens_details": {"reasoning_tokens": 3}},
                 "choices": [{"finish_reason": finish_reason if index == len(script) - 1 else "stop",
                              "message": {"role": "assistant", "content": script[index],
                                          "reasoning": "private provider reasoning"}}]}
        sent.append((body, reply))
        return reply

    return call, sent


def exchanges(sent):
    return [{"id": f"eval-{i}", "request_sha256": digest(body), "generation_id": reply["id"],
             "response": json.dumps(reply)} for i, (body, reply) in enumerate(sent)]


def same(left, right):
    return set(left) == set(right) and all(left[k] == right[k] for k in left if k != "seconds")


def test_every_roster_model_keeps_the_reviewed_ranked_policy_and_no_other_model_runs(monkeypatch):
    stub_engine(monkeypatch)
    assert campaign.ROSTER_MODELS == (
        SONNET, MINI, ranked_campaign.QWEN27B, ranked_campaign.DEEPSEEK_V4_PRO, ranked_campaign.KIMI_K31_PRO,
        ranked_campaign.MISTRAL_LARGE_4, ranked_campaign.NEMOTRON_SUPER, ranked_campaign.DEEPSEEK_V41_FLASH)
    for model in campaign.ROSTER_MODELS:
        policy = campaign.provider_policy(model)
        assert policy == ranked_campaign.provider_policy(model)
        assert policy["only"] == [campaign.ROSTER_ROUTES[model]] == [ranked_campaign.ALL_ROUTES[model]]
        assert campaign.ROSTER_CAPS_MICROUSD[model] == ranked_campaign.CAPS_MICROUSD[model]
    assert {model: campaign.ROSTER_ROUTES[model] for model in campaign.MODELS} == campaign.ROUTES
    assert {model: campaign.ROSTER_CAPS_MICROUSD[model] for model in campaign.MODELS} == campaign.CAPS_MICROUSD
    # Opus and Sol run only as the frontier arms, on their own named stages.
    assert campaign.FRONTIER_MODELS == (ranked_campaign.OPUS,) and campaign.SOL_MODELS == (ranked_campaign.SOL,)
    assert campaign.DEFAULT_MODELS == (campaign.ROSTER_MODELS + campaign.FRONTIER_MODELS + campaign.SOL_MODELS
                                       + campaign.FLASH_1214_MODELS + campaign.SERVING_MODELS)
    # The open-serving screen's new models (and GLM 5.3 Flash's headroom read) run on their own named stages only,
    # on strict zero-retention routes.
    assert campaign.SERVING_MODELS == (ranked_campaign.GLM_54, ranked_campaign.MINIMAX_M3, ranked_campaign.GLM_53_FLASH)
    for model, tag in ((ranked_campaign.GLM_54, "primeintellect"), (ranked_campaign.MINIMAX_M3, "parasail/fast"),
                       (ranked_campaign.GLM_53_FLASH, "near-ai/fp8")):
        policy = campaign.provider_policy(model)
        assert model not in ranked_campaign.ALL_ROUTES and policy == ranked_campaign.provider_policy(model)
        assert (policy["only"], policy["zdr"], policy["data_collection"], policy["allow_fallbacks"]) == (
            [tag], True, "deny", False)
        with pytest.raises(campaign.PPanelCampaignError):
            campaign.provider_policy(model, True)
    # Flash 1214 names parasail/fp8 by default (the first of Poet PR 724's four routes; each stage names its
    # own), with the same zero-retention, no-fallback policy
    # as every arm.
    flash = campaign.provider_policy(ranked_campaign.DEEPSEEK_V41_FLASH_1214)
    assert flash == campaign.provider_policy(ranked_campaign.DEEPSEEK_V41_FLASH_1214, True)
    assert (flash["only"], flash["zdr"], flash["data_collection"], flash["allow_fallbacks"]) == (
        ["parasail/fp8"], True, "deny", False)
    assert ranked_campaign.DEEPSEEK_V41_FLASH_1214 not in ranked_campaign.ALL_ROUTES
    # Sol's P-panel requests name openai (December 15); everything else in its ranked policy is unchanged.
    assert campaign.provider_policy(ranked_campaign.SOL) == {
        **ranked_campaign.provider_policy(ranked_campaign.SOL), "only": ["openai"]}
    assert campaign.provider_policy(ranked_campaign.SOL)["zdr"] is True
    for outside in (ranked_campaign.SOL, ranked_campaign.OPUS, ranked_campaign.LUNA):
        assert outside not in campaign.ROSTER_MODELS
    for outside in (ranked_campaign.LUNA,):
        with pytest.raises(campaign.PPanelCampaignError, match="outside the P-panel roster"):
            campaign.provider_policy(outside)
        with pytest.raises(campaign.PPanelCampaignError):
            campaign.run_case("root", UNIT, outside, lambda body: pytest.fail("no call for a model outside the roster"))


@pytest.mark.parametrize("model", campaign.ROSTER_MODELS)
def test_run_case_grades_and_replay_rebuilds_every_request(monkeypatch, model):
    stub_engine(monkeypatch)
    call, sent = scripted(model, [LOOKUP, LOOKUP, answer("Dana Reyes")])
    grade = campaign.run_case("root", UNIT, model, call)
    assert (grade["finish"], grade["passed"], grade["score"], grade["turns"]) == ("answered", True, 1.0, 3)
    assert grade["counts"] == {"requests": 3, "input_tokens": 303, "output_tokens": 30, "reasoning_tokens": 9}
    assert (grade["evaluation_only"], grade["training_export"], grade["scenario_id"]) == (True, False, "PC9-s40000000")
    assert "private provider reasoning" not in json.dumps(grade)
    for body, _ in sent:
        assert body["max_tokens"] == campaign.MAX_OUTPUT_TOKENS == 8192
        assert body["provider"] == campaign.provider_policy(model) and body["model"] == model
        assert body["provider"]["only"] == [campaign.ROSTER_ROUTES[model]] and body["provider"]["zdr"] is True
        assert "temperature" not in body and "reasoning" not in body
    # Only the visible content re-enters the transcript.
    assert sent[2][0]["messages"][2:] == [
        {"role": "assistant", "content": LOOKUP},
        {"role": "user", "content": json.dumps({"tool_results": [0], "turns_remaining": 63})},
        {"role": "assistant", "content": LOOKUP},
        {"role": "user", "content": json.dumps({"tool_results": [1], "turns_remaining": 62})}]
    assert grade["wire_sha256"] == [digest(body) for body, _ in sent]
    assert same(campaign.replay("root", UNIT, model, exchanges(sent)), grade)
    history = [reply["choices"][0]["message"]["content"] for _, reply in sent]
    for index in range(3):
        assert campaign.wire_hash("root", UNIT, model, history[:index]) == grade["wire_sha256"][index]
    with pytest.raises(ValueError, match="p_panel_evaluation_already_terminal"):
        campaign.wire_hash("root", UNIT, model, history)


@pytest.mark.parametrize("script,finish_reason,finish", [
    ([LOOKUP, "not json"], "stop", "invalid_actions"),
    ([LOOKUP, LOOKUP], "length", "output_limit"),
    ([LOOKUP] * cases.MAX_TURNS, "stop", "step_limit"),
    ([LOOKUP, answer("someone else")], "stop", "answered"),
])
def test_model_caused_ends_are_graded_and_replayed(monkeypatch, script, finish_reason, finish):
    stub_engine(monkeypatch)
    call, sent = scripted(SONNET, script, finish_reason=finish_reason)
    grade = campaign.run_case("root", UNIT, SONNET, call)
    assert (grade["finish"], grade["passed"], grade["counts"]["requests"]) == (finish, False, len(script))
    assert same(campaign.replay("root", UNIT, SONNET, exchanges(sent)), grade)


def test_time_limit_is_graded_and_replay_stops_where_the_original_stopped(monkeypatch):
    stub_engine(monkeypatch)
    ticks = iter([0, 10, 20, campaign.SECONDS_PER_UNIT, campaign.SECONDS_PER_UNIT + 1])
    call, sent = scripted(MINI, [LOOKUP, LOOKUP, LOOKUP])
    grade = campaign.run_case("root", UNIT, MINI, call, clock=lambda: next(ticks))
    assert (grade["finish"], grade["counts"]["requests"]) == ("time_limit", 2)
    assert same(campaign.replay("root", UNIT, MINI, exchanges(sent), recorded_finish="time_limit"), grade)
    with pytest.raises(campaign.PPanelCampaignError, match="more exchanges"):
        campaign.replay("root", UNIT, MINI, exchanges(sent))


def test_replay_checks_runner_even_when_the_manifest_is_cached(tmp_path, monkeypatch):
    cases.manifest()
    changed = tmp_path / "changed.py"
    changed.write_bytes(cases.REPLAY_RUNNER.read_bytes() + b"\n")
    monkeypatch.setattr(cases, "REPLAY_RUNNER", changed)
    with pytest.raises(cases.PPanelError, match="runner differs"):
        with cases.replay_session(tmp_path):
            pytest.fail("modified replay code was accepted")


@pytest.mark.parametrize("protocol,name", [("v1", "ENGINE"), ("v2", "ENGINE"), ("v2", "ENGINE_V2")])
def test_replay_rechecks_engine_after_manifest_cache_hit(tmp_path, monkeypatch, protocol, name):
    cases.manifest(protocol)
    changed = tmp_path / "changed.py"
    changed.write_bytes(b"raise AssertionError")
    monkeypatch.setattr(cases, name, changed)
    with pytest.raises(cases.PPanelError, match="engine differs"):
        with cases.replay_session(tmp_path, protocol):
            pytest.fail("modified engine was accepted")


def test_replay_timeout_covers_incomplete_output_and_reaps_child(tmp_path, monkeypatch):
    stalled = tmp_path / "stalled.py"
    stalled.write_text("import time\nprint('{', end='', flush=True)\ntime.sleep(10)\n")
    monkeypatch.setattr(cases, "REPLAY_RUNNER", stalled)
    monkeypatch.setattr(cases, "REPLAY_RUNNER_SHA256", cases._sha256(stalled.read_bytes()))
    monkeypatch.setattr(cases, "ENGINE_TIMEOUT_SECONDS", 0.2)
    start = cases.subprocess.Popen
    children = []

    def record(*args, **kwargs):
        child = start(*args, **kwargs)
        children.append(child)
        return child

    monkeypatch.setattr(cases.subprocess, "Popen", record)
    with pytest.raises(cases.PPanelError, match="engine_timeout"):
        with cases.replay_session(tmp_path) as step:
            step(tmp_path, UNIT, [])
    child, = children
    assert child.returncode is not None and child.stdin.closed and child.stdout.closed


def test_replay_rejects_an_engine_that_fails_after_returning_a_result(tmp_path, monkeypatch):
    runner = tmp_path / "failed.py"
    registered = cases.case(UNIT)
    answer = {k: registered[k] for k in ("unit", "task_sha256", "initial_messages_sha256", "action_schema_sha256")}
    runner.write_text(f"import sys\nsys.stdin.readline()\nprint({json.dumps(answer)!r}, flush=True)\nsys.exit(1)\n")
    monkeypatch.setattr(cases, "REPLAY_RUNNER", runner)
    monkeypatch.setattr(cases, "REPLAY_RUNNER_SHA256", cases._sha256(runner.read_bytes()))
    with pytest.raises(cases.PPanelError, match="engine_failed"):
        with cases.replay_session(tmp_path) as step:
            assert step(tmp_path, UNIT, []) == answer


@requires_harness
@pytest.mark.parametrize("protocol", ["v1", "v2"])
def test_replay_rechecks_the_pinned_tree_after_loading_it(tmp_path, protocol):
    import shutil

    root = shutil.copytree(HARNESS, tmp_path / "tree")
    with pytest.raises(cases.PPanelError, match="differs from the manifest"):
        with cases.replay_session(root, protocol) as step:
            assert step(root, UNIT, [], protocol=protocol)["state"] == "open"
            (root / "unexpected").touch()
            step(root, UNIT, [answer("finished")], protocol=protocol)


@pytest.mark.parametrize("change", [
    lambda xs: xs[1].update(request_sha256="0" * 64),
    lambda xs: xs[1].update(generation_id=xs[0]["generation_id"]),
    lambda xs: xs[1].update(id="eval-2"),
    lambda xs: xs.append(dict(xs[-1], id="eval-3", generation_id="gen-extra")),
    lambda xs: xs.pop(),
])
def test_replay_refuses_changed_missing_or_extra_exchanges(monkeypatch, change):
    stub_engine(monkeypatch)
    call, sent = scripted(SONNET, [LOOKUP, LOOKUP, answer("Dana Reyes")])
    campaign.run_case("root", UNIT, SONNET, call)
    stored = exchanges(sent)
    change(stored)
    with pytest.raises(campaign.PPanelCampaignError):
        campaign.replay("root", UNIT, SONNET, stored)


def test_fallback_model_missing_usage_and_unknown_arm_are_operational_failures(monkeypatch):
    stub_engine(monkeypatch)
    with pytest.raises(campaign.PPanelCampaignError, match="fallback"):
        campaign.run_case("root", UNIT, SONNET, scripted(SONNET, [LOOKUP], served="anthropic/claude-opus-5.5")[0])
    with pytest.raises(campaign.PPanelCampaignError, match="usage"):
        campaign.run_case("root", UNIT, MINI, lambda body: {"model": MINI, "choices": [{}]})
    with pytest.raises(campaign.PPanelCampaignError, match="unsupported"):
        campaign.run_case("root", UNIT, "openai/gpt-6-luna", scripted(SONNET, [LOOKUP])[0])


def test_an_opening_that_differs_from_the_registered_unit_is_refused(monkeypatch):
    stub = stub_engine(monkeypatch)
    original = stub.advance
    stub.advance = lambda *args, **kwargs: dict(original(*args, **kwargs), response_format={"type": "text"})
    with pytest.raises(campaign.PPanelCampaignError, match="registered unit"):
        campaign.run_case("root", UNIT, SONNET, scripted(SONNET, [LOOKUP])[0])


def _first_tool_call(body):
    tool = body["response_format"]["json_schema"]["schema"]["properties"]["calls"]["items"]["anyOf"][0]
    arguments = dict.fromkeys(tool["properties"]["arguments"]["properties"])
    return json.dumps({"calls": [{"name": tool["properties"]["name"]["enum"][0], "arguments": arguments}],
                       "answer": None})


@requires_harness
@pytest.mark.parametrize("unit,model", [
    ("heldout-P8:40000003", SONNET), ("V3-BRIEF-REVIEW-DEV:7", MINI),
    ("contact-P9:40000011", SONNET), ("contact-P10:40000098", MINI),
])
def test_pinned_engine_runs_replays_and_authorizes_only_the_next_request(unit, model):
    root = Path(HARNESS)
    sent = []

    def provider(body):
        content = _first_tool_call(body) if len(sent) < 2 else answer("Done. Nothing further to report.")
        reply = {"id": f"gen-{len(sent)}", "model": REVISIONS[model],
                 "usage": {"prompt_tokens": 1000, "completion_tokens": 50},
                 "choices": [{"finish_reason": "stop", "message": {"role": "assistant", "content": content}}]}
        sent.append((body, reply))
        return reply

    grade = campaign.run_case(root, unit, model, provider)
    registered = cases.case(unit)
    assert digest(sent[0][0]["messages"][:2]) == registered["initial_messages_sha256"]
    assert digest(sent[0][0]["response_format"]) == registered["action_schema_sha256"]
    assert (grade["finish"], grade["turns"], grade["counts"]["requests"]) == ("answered", 3, 3)
    assert isinstance(grade["passed"], bool) and grade["provenance"]["task_sha256"] == registered["task_sha256"]
    assert same(campaign.replay(root, unit, model, exchanges(sent)), grade)
    history = [reply["choices"][0]["message"]["content"] for _, reply in sent]
    for index in range(len(history)):
        assert campaign.wire_hash(root, unit, model, history[:index]) == grade["wire_sha256"][index]
    with pytest.raises(ValueError, match="p_panel_evaluation_already_terminal"):
        campaign.wire_hash(root, unit, model, history)


@requires_harness
def test_pinned_engine_grades_an_invalid_reply_without_a_second_request():
    sent = []

    def provider(body):
        sent.append(body)
        return {"id": "gen-0", "model": SONNET, "usage": {"prompt_tokens": 1, "completion_tokens": 1},
                "choices": [{"finish_reason": "stop", "message": {"content": "I will look that up."}}]}

    grade = campaign.run_case(Path(HARNESS), "contact-P9:40000000", SONNET, provider)
    assert (grade["finish"], grade["passed"], len(sent)) == ("invalid_actions", False, 1)
