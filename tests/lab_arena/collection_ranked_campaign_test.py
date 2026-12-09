import json
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

import pytest

from lab_arena import collection_ranked_campaign as adapter
from lab_arena import ranked_cases, ranked_campaign


HARNESS = os.environ.get("LEADPOET_RANKED_HARNESS")
REAL_HARNESS = Path(HARNESS).expanduser() if HARNESS else None
REAL_HARNESS_OK = bool(REAL_HARNESS and REAL_HARNESS.is_dir())
requires_real_harness = pytest.mark.skipif(
    not REAL_HARNESS_OK,
    reason="set LEADPOET_RANKED_HARNESS to run the pinned native fixture regression",
)


@dataclass
class _World:
    credits: int = 10
    submitted: list | None = None


class _Desk:
    def __init__(self, task):
        self.world = _World()

    def list_directory(self):
        return None


class _Run:
    ProtocolError = ValueError
    _assert_public = staticmethod(lambda result: None)
    TOOLS = [{"type": "function", "function": {"name": "submit", "parameters": {}}}]

    @staticmethod
    def _message(reply):
        choices = reply.get("choices")
        if not isinstance(choices, list) or not choices:
            raise ValueError("choices")
        message = choices[0].get("message")
        if not isinstance(message, dict):
            raise ValueError("message")
        return message

    @staticmethod
    def dispatch(world, name, args):
        if name == "directory":
            return {"status": "ok", "records": []}
        if name == "submit":
            world.submitted = args.get("slots", [])
            return {"status": "ok", "received": len(world.submitted)}
        return {"status": "error", "error": "unknown public tool"}

    @staticmethod
    def tool_counts(world):
        return {"directory": 1, "submit": int(world.submitted is not None)}


class _Score:
    @staticmethod
    def grade(task, world):
        return {"accepted": len(world.submitted or []), "violations": [], "diagnosis": {}}


class _Contract:
    MODELS = ("sonnet", "opus")
    REVISIONS = {"sonnet": "sonnet-r", "opus": "opus-r"}
    MAX_TURNS = 4
    MAX_OUTPUT_TOKENS = 64
    SECONDS_PER_EPISODE = 5

    @staticmethod
    def provider_policy(model):
        return {"only": [model], "allow_fallbacks": False}

    @classmethod
    def build_request(cls, case, model, messages, response_format):
        return {
            "model": model,
            "messages": messages,
            "response_format": response_format,
            "max_tokens": cls.MAX_OUTPUT_TOKENS,
            "provider": cls.provider_policy(model),
            "usage": {"include": True},
        }


def _stub_case(monkeypatch):
    monkeypatch.setattr(adapter, "_contract", lambda: _Contract)
    harness = adapter.NativeHarness(_Run, SimpleNamespace(Desk=_Desk), _Score, SimpleNamespace(), Path("."))
    identity = ranked_cases.RankedCase(1, "Testmarket", 1, 10, "a" * 64, "b" * 64)
    return adapter.FrozenCase(
        harness, identity, {"budget": 10}, {"market": "Testmarket"}, {"candidate_domains": []},
        [{"role": "system", "content": "system"}, {"role": "user", "content": "user"}],
        _Run.TOOLS, {"type": "json_schema"},
    )


@requires_real_harness
def test_loads_real_pinned_case_and_rejects_unregistered_case():
    before_path = list(sys.path)
    module_names = ("cf_run", "cf_policies", "cf_score", "cf_world", "rs_world", "products", "chain_world", "common")
    before_modules = {name: sys.modules.get(name) for name in module_names}
    native = adapter.load_harness(REAL_HARNESS)
    assert sys.path == before_path
    assert all(sys.modules.get(name) is before_modules[name] for name in module_names)
    case = adapter.load_case(native, "Pledgeleaf", 41301)
    assert case.case.ordinal == 1
    assert len(case.shortlist["candidate_domains"]) == 32
    assert case.case.public_brief_sha256 == "9c9cf1f6ccd594cc81a0d339a82fa5191eea66943694426f730dd08c51f4e3e2"
    with pytest.raises(adapter.RankedCampaignError, match="outside"):
        adapter.load_case(native, "Pledgeleaf", 1)


def test_two_turn_replay_wire_is_immutable_and_no_top_level_tools(monkeypatch):
    case = _stub_case(monkeypatch)
    seen = []

    def provider(request):
        seen.append(request)
        call = {"name": "directory", "arguments": {}} if len(seen) == 1 else {
            "name": "submit", "arguments": {"slots": []}}
        return {
            "model": request["model"],
            "usage": {"prompt_tokens": 7, "completion_tokens": 3},
            "choices": [{"finish_reason": "stop", "message": {
                "role": "assistant", "content": json.dumps({"calls": [call]})}}],
        }

    result = adapter.run_case(case, "sonnet", provider)
    assert result["finish"] == "submitted"
    assert result["counts"]["requests"] == 2
    assert len(result["wire_sha256"]) == 2
    assert 0 <= result["seconds"] < _Contract.SECONDS_PER_EPISODE
    assert all("tools" not in request and request["usage"] == {"include": True} for request in seen)
    with pytest.raises(TypeError, match="immutable"):
        seen[0]["messages"] = []


def test_partial_finish_is_classified_without_provider_text(monkeypatch):
    case = _stub_case(monkeypatch)

    def provider(request):
        return {
            "model": request["model"],
            "usage": {"prompt_tokens": 1, "completion_tokens": 64},
            "choices": [{"finish_reason": "length", "message": {"content": "{}"}}],
        }

    result = adapter.run_case(case, "sonnet", provider)
    assert result["finish"] == "output_limit"
    assert result["error"] == ""
    assert result["counts"]["requests"] == 1


def test_provider_operational_error_is_categorical(monkeypatch):
    case = _stub_case(monkeypatch)

    def provider(request):
        raise RuntimeError("provider secret must not enter a receipt")

    result = adapter.run_case(case, "sonnet", provider)
    assert result["finish"] == "serving_error"
    assert result["error"] == "provider_runtime_error"
    assert "secret" not in json.dumps(result)


@requires_real_harness
def test_real_native_world_and_scorer_with_no_network_callback():
    native = adapter.load_harness(REAL_HARNESS)
    case = adapter.load_case(native, "Pledgeleaf", 41301)
    turns = []

    def provider(request):
        turns.append(request)
        call = {"name": "directory", "arguments": {"page": 0}} if len(turns) == 1 else {
            "name": "submit", "arguments": {"slots": []}}
        return {
            "model": request["model"],
            "usage": {"prompt_tokens": 7, "completion_tokens": 3},
            "choices": [{"finish_reason": "stop", "message": {"role": "assistant", "content": json.dumps({
                "calls": [call]})}}],
        }

    result = adapter.run_case(case, ranked_campaign.SONNET, provider)
    assert result["finish"] == "submitted"
    assert result["accepted"] == 0
    assert result["counts"]["requests"] == 2
    assert result["evaluation_only"] is True and result["training_export"] is False
    assert result["input_sha256"] == case.case.public_brief_sha256
    assert result["initial_sha256"] == case.case.ranked_initial_messages_sha256


def test_provider_model_substitution_fails_closed(monkeypatch):
    case = _stub_case(monkeypatch)

    def wrong_model(request):
        return {"model": "opus", "usage": {"prompt_tokens": 1, "completion_tokens": 1},
                "choices": [{"finish_reason": "stop", "message": {"content": "{}"}}]}

    with pytest.raises(adapter.RankedCampaignError, match="different model"):
        adapter.run_case(case, "sonnet", wrong_model)


@pytest.mark.parametrize("model", ["sonnet", "opus"])
def test_public_action_campaign_ignores_private_fields_and_counts_all_usage(monkeypatch, model):
    case = _stub_case(monkeypatch)
    requests = []
    marker = "private fixture reasoning"

    def provider(request):
        assert marker not in json.dumps(request)
        requests.append(request)
        call = {"name": "directory", "arguments": {}} if len(requests) == 1 else {
            "name": "submit", "arguments": {"slots": ["qualified"]}}
        return {"model": model, "usage": {"prompt_tokens": 8, "completion_tokens": 9,
                "completion_tokens_details": {"reasoning_tokens": 5}},
                "choices": [{"finish_reason": "stop", "message": {
                    "content": json.dumps({"calls": [call]}), "reasoning": marker,
                    "reasoning_content": marker, "reasoning_details": [{"text": marker}]}}]}

    with pytest.raises(adapter.RankedCampaignError, match="reasoning"):
        adapter.run_case(case, model, provider)
    requests.clear()
    grade = adapter.run_case(case, model, provider, public_actions=True)
    assert (grade["finish"], grade["accepted"], grade["counts"]["output_tokens"]) == ("submitted", 1, 18)
    assert len(requests) == 2 and marker not in json.dumps(grade)
    assert "reasoning" not in requests[1]["messages"][2]

    def private_only(request):
        reply = provider(request)
        message = reply["choices"][0]["message"]
        message["reasoning"] = message.pop("content")
        return reply

    assert adapter.run_case(case, model, private_only, public_actions=True)["finish"] == "invalid_actions"


@pytest.mark.parametrize(
    "model",
    [
        ranked_campaign.MINI,
        ranked_campaign.QWEN27B,
        ranked_campaign.KIMI_K31_PRO,
        ranked_campaign.DEEPSEEK_V41_FLASH,
        ranked_campaign.INKLING_SMALL,
        ranked_campaign.NEMOTRON_SUPER,
    ],
)
def test_extended_contract_run_case_supports_all_open_weight_ranked_models(monkeypatch, model):
    from lab_arena import collection_ranked_worker as worker

    case = _stub_case(monkeypatch)
    stub_identity = ranked_cases.RankedCase(
        1, "Testmarket", 1, 10, "a" * 64, ranked_campaign.digest(case.messages)
    )
    case.case = stub_identity
    monkeypatch.setattr(ranked_cases, "cases", lambda bounded=False: (stub_identity,))
    monkeypatch.setattr(ranked_cases, "ACTION_SCHEMA_SHA256", ranked_campaign.digest(case.response_format))
    seen = []

    def provider(request):
        seen.append(request)
        call = {"name": "directory", "arguments": {}} if len(seen) == 1 else {
            "name": "submit", "arguments": {"slots": ["qualified"]}}
        return {
            "model": model,
            "usage": {"prompt_tokens": 5, "completion_tokens": 4},
            "choices": [{"finish_reason": "stop", "message": {
                "role": "assistant", "content": json.dumps({"calls": [call]})}}],
        }

    contract = worker._episode_contract(ranked_campaign.EXTENDED_SECONDS_PER_EPISODE)
    grade = adapter.run_case(
        case,
        model,
        provider,
        public_actions=True,
        contract=contract,
    )
    assert (grade["finish"], grade["accepted"], grade["counts"]["requests"]) == ("submitted", 1, 2)
    assert all(req["max_tokens"] == ranked_campaign.MINI_RANKED_MAX_OUTPUT_TOKENS for req in seen)

