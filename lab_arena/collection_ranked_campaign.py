"""Concrete, offline adapter for the frozen ranked campaign runner.

The fixture world and scorer are loaded from the pinned overnight harness.
Only ``provider_call`` is injected; this module opens no network connection,
reads no credentials, publishes no offer and exports no training data.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import importlib
import json
from pathlib import Path
import sys
import time
from typing import Any, Callable, Mapping

from lab_arena import ranked_cases


class RankedCampaignError(ValueError):
    """The pinned source, request or operational result is unsafe."""


COMPONENT_SHA256 = {
    "cf_run.py": "c433010b011e86ac84d709302a028ddba38908cab9184e23a10e0bd10ff294e8",
    "cf_policies.py": "63cc557d3fe44130fd43ff1a2a9ac0abc8a73f4fe657c0161b5fec24631ef695",
    "cf_score.py": "8e371c8e5d3a0d1a149c59a6cb7b6395201c08657c18da55d6bef88dd04c2933",
    "cf_world.py": "1947a31ef81e7a8b93b8715f40f0a23b317178a093dd3b9a74310a0793839f57",
    "rs_world.py": "a3cd74155f1d0f2f3730656fa9450d79b8a46fa725eb006b98a643b697531ef2",
}
SUPPORT_COMPONENT_SHA256 = {
    "products.py": "96b4dd6a9d1ddc5ae473015e9d6e435fec0e85580d00f4c416ada93b35437364",
    "chain_world.py": "0f67286fe61155b6a8973f88cf0623df874732068bd7aefb3c322bb0aa620447",
    "common.py": "b348cb1496e25efd046fb8a8ed5de5c097830c354474f793b874267044e7f4f3",
}
CHECKOUT_SUPPORT_COMPONENT_SHA256 = {
    "products.py": "a245c585183c88920c91d2bdb0c2f0713639374770f77b7be50894c34e034866",
    "chain_world.py": "3f919010fb31d78afdcd97ccb14118d08f8ad3c6c790362364b211d7211c8744",
    "common.py": "06f3c291f10856180d20f0827b974971db60e14178c552b0f5f6c086501ba88c",
}
ORIGINAL_PROMPT = (
    "You are a sales research agent. Use the public tools to find, verify and submit as many qualified leads as you can, "
    "up to the buyer's requested 20. Submit with the submit tool before your turn, time or credit budget runs out. "
    "At each step return a JSON object with a calls array. Each item must have name and arguments using the supplied tool schemas. "
    "Independent calls can be batched. The directory and any shortlist are provisional. Verify each lead against the buyer's rules."
)


def _contract():
    try:
        from lab_arena import ranked_campaign
    except ImportError as exc:
        raise RankedCampaignError("the canonical ranked campaign contract is missing") from exc
    return ranked_campaign


def _packed(value: Any) -> bytes:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()


def _digest(value: Any) -> str:
    return hashlib.sha256(_packed(value)).hexdigest()


class _FrozenDict(dict):
    """JSON-serializable immutable mapping passed across the provider seam."""

    def _frozen(self, *args, **kwargs):
        raise TypeError("ranked provider request is immutable")

    __setitem__ = __delitem__ = clear = pop = popitem = setdefault = update = _frozen

    def __ior__(self, other):
        self._frozen(other)


class _FrozenList(list):
    """JSON-serializable immutable sequence with normal list comparisons."""

    def _frozen(self, *args, **kwargs):
        raise TypeError("ranked provider request is immutable")

    __setitem__ = __delitem__ = clear = extend = insert = pop = remove = reverse = sort = _frozen
    __iadd__ = __imul__ = _frozen


def _freeze(value: Any) -> Any:
    if isinstance(value, dict):
        return _FrozenDict({key: _freeze(child) for key, child in value.items()})
    if isinstance(value, list):
        return _FrozenList(_freeze(child) for child in value)
    if isinstance(value, tuple):
        return tuple(_freeze(child) for child in value)
    return value


def _error_code(exc: BaseException) -> str:
    """Keep operational receipts categorical; provider text never enters them."""

    if isinstance(exc, TimeoutError):
        return "provider_timeout"
    if isinstance(exc, OSError):
        return "provider_transport_error"
    if isinstance(exc, RuntimeError):
        return "provider_runtime_error"
    return "provider_protocol_error"


def _response_format(tools: list[dict[str, Any]]) -> dict[str, Any]:
    choices = [
        {"type": "object", "properties": {"name": {"const": tool["function"]["name"]},
                                               "arguments": tool["function"]["parameters"]},
         "required": ["name", "arguments"], "additionalProperties": False}
        for tool in tools
    ]
    return {"type": "json_schema", "json_schema": {"name": "actions", "strict": True,
        "schema": {"type": "object", "properties": {"calls": {"type": "array", "minItems": 1,
        "maxItems": 24, "items": {"anyOf": choices}}}, "required": ["calls"],
        "additionalProperties": False}}}


def _strict_parameters(params: dict[str, Any]) -> dict[str, Any]:
    required = set(params.get("required") or ())
    props = {}
    for key, spec in params.get("properties", {}).items():
        cleaned = {k: v for k, v in spec.items() if k not in ("minimum", "maximum", "minItems", "maxItems")}
        if "items" in cleaned and isinstance(cleaned["items"], dict):
            item_spec = cleaned["items"]
            if item_spec.get("type") == "object" or "properties" in item_spec:
                cleaned["items"] = _strict_parameters(item_spec)
            else:
                cleaned["items"] = {k: v for k, v in item_spec.items() if k not in ("minimum", "maximum", "minItems", "maxItems")}
        if cleaned.get("type") == "object" or "properties" in cleaned:
            cleaned = _strict_parameters(cleaned)
        if key not in required and key != "page":
            t = cleaned.get("type")
            if isinstance(t, str):
                cleaned = {**cleaned, "type": [t, "null"]}
        props[key] = cleaned
    return {
        "type": "object",
        "properties": props,
        "required": list(props.keys()),
        "additionalProperties": False,
    }


def _strict_response_format(tools: list[dict[str, Any]]) -> dict[str, Any]:
    choices = [
        {
            "type": "object",
            "properties": {
                "name": {"type": "string", "enum": [tool["function"]["name"]]},
                "arguments": _strict_parameters(tool["function"]["parameters"]),
            },
            "required": ["name", "arguments"],
            "additionalProperties": False,
        }
        for tool in tools
    ]
    return {
        "type": "json_schema",
        "json_schema": {
            "name": "actions",
            "strict": True,
            "schema": {
                "type": "object",
                "properties": {"calls": {"type": "array", "items": {"anyOf": choices}}},
                "required": ["calls"],
                "additionalProperties": False,
            },
        },
    }


@dataclass(frozen=True)
class NativeHarness:
    """Modules from the exact campaign-fixtures commit; no copied scorer."""

    run: Any
    policy: Any
    score: Any
    world: Any
    root: Path


@dataclass
class FrozenCase:
    """A live private world plus the exact public input used by the model."""

    harness: NativeHarness
    case: ranked_cases.RankedCase
    task: dict[str, Any]
    brief: dict[str, Any]
    shortlist: dict[str, Any]
    messages: list[dict[str, Any]]
    tools: list[dict[str, Any]]
    response_format: dict[str, Any]


def load_harness(root: str | Path) -> NativeHarness:
    """Load and hash-check the archived native source before importing it."""

    root = Path(root).resolve()
    research = root.parent / "research-success"
    files = {"cf_run.py": root / "cf_run.py", "cf_policies.py": root / "cf_policies.py",
             "cf_score.py": root / "cf_score.py", "cf_world.py": root / "cf_world.py",
             "rs_world.py": research / "rs_world.py"}
    for name, path in files.items():
        if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != COMPONENT_SHA256[name]:
            raise RankedCampaignError(f"unpinned native fixture component: {name}")
    expected_modules = {
        "cf_run": files["cf_run.py"], "cf_policies": files["cf_policies.py"],
        "cf_score": files["cf_score.py"], "cf_world": files["cf_world.py"],
        "rs_world": files["rs_world.py"],
    }
    checkout_support_root = (root.parent / "gtm-tasks").resolve()
    fallback_support_root = (Path.home() / ".leadpoet-private" / "gtm-tasks").resolve()
    support_root = checkout_support_root if checkout_support_root.is_dir() else fallback_support_root
    support_hashes = (CHECKOUT_SUPPORT_COMPONENT_SHA256 if support_root == checkout_support_root
                      else SUPPORT_COMPONENT_SHA256)
    support_modules = {name[:-3]: support_root / name for name in support_hashes}
    if any(not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != support_hashes[path.name]
           for path in support_modules.values()):
        raise RankedCampaignError("unpinned native research support")
    expected_modules.update(support_modules)
    for name, path in expected_modules.items():
        loaded = sys.modules.get(name)
        if loaded is not None and Path(getattr(loaded, "__file__", "")).resolve() != path:
            raise RankedCampaignError(f"preloaded native module escaped the pinned fixture: {name}")
    original_path = list(sys.path)
    saved_modules = {name: sys.modules.get(name) for name in expected_modules}
    for name in saved_modules:
        sys.modules.pop(name, None)
    try:
        for path in (str(support_root), str(research), str(root)):
            if path not in sys.path:
                sys.path.insert(0, path)
        importlib.invalidate_caches()
        run = importlib.import_module("cf_run")
        policy = importlib.import_module("cf_policies")
        score = importlib.import_module("cf_score")
        world = importlib.import_module("cf_world")
        loaded_support_root = Path(getattr(sys.modules["rs_world"], "GTM", "")).resolve()
        if loaded_support_root != support_root:
            raise RankedCampaignError("native research support escaped the pinned fixture")
        for name, path in expected_modules.items():
            loaded = sys.modules.get(name)
            if loaded is not None and Path(getattr(loaded, "__file__", "")).resolve() != path:
                raise RankedCampaignError(f"native module import escaped the pinned fixture: {name}")
        return NativeHarness(run, policy, score, world, root)
    except RankedCampaignError:
        raise
    except Exception as exc:
        raise RankedCampaignError("pinned native fixture could not be imported") from exc
    finally:
        sys.path[:] = original_path
        for name, previous in saved_modules.items():
            if previous is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = previous


def load_case(
    harness: NativeHarness,
    market: str,
    seed: int,
    *,
    bounded_actions: bool = False,
    strict_schema: bool = False,
) -> FrozenCase:
    """Build one exact ranked development case and verify both frozen hashes."""

    found = {(case.market, case.seed): case for case in ranked_cases.cases(bounded_actions)}.get((market, seed))
    if found is None:
        raise RankedCampaignError("case is outside the frozen 36-case manifest")
    task = harness.run.build_task(market, seed, "mid")
    brief = harness.run.public_brief(task)
    desk = harness.policy.Desk(task)
    desk.list_directory()
    order = sorted(desk.order, key=lambda key: -desk.match(key))
    shortlist = {"candidate_domains": order[:32], "credits_remaining": desk.world.credits}
    if len(shortlist["candidate_domains"]) != 32 or len(set(shortlist["candidate_domains"])) != 32:
        raise RankedCampaignError("native ranked shortlist is not the verified 32-domain window")
    if harness.run.public_payload_hash(brief) != found.public_brief_sha256:
        raise RankedCampaignError("native public brief/tools hash changed")
    prompt = ORIGINAL_PROMPT
    if bounded_actions:
        prompt = prompt.replace("Independent calls can be batched.", "Independent calls can be batched. "
                                "Send at most 24 tool calls per turn. Split larger batches across turns.")
    messages = [{"role": "system", "content": prompt + " Tool schemas: " +
                 json.dumps(harness.run.TOOLS, ensure_ascii=False, sort_keys=True, separators=(",", ":"))},
                {"role": "user", "content": json.dumps({"brief": brief, "directory_preview": shortlist},
                 ensure_ascii=False, sort_keys=True, separators=(",", ":"))}]
    if _digest(messages) != found.ranked_initial_messages_sha256:
        raise RankedCampaignError("native first prompt hash changed")
    response_format = _strict_response_format(harness.run.TOOLS) if strict_schema else _response_format(harness.run.TOOLS)
    expected_schema = ranked_cases.STRICT_ACTION_SCHEMA_SHA256 if strict_schema else ranked_cases.ACTION_SCHEMA_SHA256
    if _digest(response_format) != expected_schema:
        raise RankedCampaignError("native action schema hash changed")
    return FrozenCase(harness, found, task, brief, shortlist, messages, harness.run.TOOLS, response_format)


def run_case(case: FrozenCase, model: str, provider_call: Callable[[Mapping[str, Any]], Mapping[str, Any]],
             *, public_actions: bool = False, checks: str | None = None,
             contract: Any = None, provider_routes: Mapping[str, str] | None = None) -> dict[str, Any]:
    """Execute the original tool loop against an injected, provider-neutral callback.

    ``checks`` puts the reviewed submit checks in front of the campaign: "block" sends a list that breaks
    a rule back to the model, "shadow" only counts. None is the original loop, byte for byte.
    """

    contract = _contract() if contract is None else contract
    allowed_models = (
        *contract.MODELS,
        *getattr(contract, "GATE0_MODELS", ()),
        *getattr(contract, "RANKED_SOL_SONNET_MODELS", ()),
        *getattr(contract, "RANKED_OPEN27B_MODELS", ()),
        *getattr(contract, "RANKED_MINI_QWEN_MODELS", ()),
        *getattr(contract, "RANKED_KIMI_FLASH_MODELS", ()),
        *getattr(contract, "RANKED_SMALL_NEMOTRON_MODELS", ()),
        *getattr(contract, "RANKED_MINI_LUNA_MODELS", ()),
    )
    if model not in allowed_models or not callable(provider_call):
        raise RankedCampaignError("unsupported frontier model or provider callback")
    return _run_case(case, model, provider_call, contract, public_actions, checks, provider_routes)


def _run_case(case, model, provider_call, contract, public_actions, checks=None, provider_routes=None):
    desk = case.harness.policy.Desk(case.task)
    desk.list_directory()
    gate = None
    if checks is not None:
        from lab_arena import ranked_checks
        if checks not in ranked_checks.MODES:
            raise RankedCampaignError("unknown ranked checks mode")
        gate = ranked_checks.SubmitChecks(case.harness, case.brief, checks)
    messages = json.loads(json.dumps(case.messages, ensure_ascii=False))
    counts = {"requests": 0, "input_tokens": 0, "output_tokens": 0, "tool_errors": 0}
    tool_counts: dict[str, int] = {}
    wire_sha256: list[str] = []
    finish, error = "step_limit", ""
    started = time.monotonic()
    stop = started + contract.SECONDS_PER_EPISODE
    for step in range(contract.MAX_TURNS):
        if time.monotonic() >= stop:
            finish = "time_limit"
            break
        request = contract.build_request(case, model, messages, case.response_format)
        frozen_route = provider_routes.get(model) if provider_routes else None
        if frozen_route is not None:
            request = {**request, "provider": contract.provider_policy(model, frozen_route)}
        wire_sha256.append(_digest(request))
        frozen_request = _freeze(request)
        try:
            reply = provider_call(frozen_request)
        except (RuntimeError, OSError, TimeoutError) as exc:
            finish, error = "serving_error", _error_code(exc)
            break
        if time.monotonic() >= stop:
            finish, error = "time_limit", ""
            break
        if not isinstance(reply, Mapping) or reply.get("model") not in (model, contract.REVISIONS[model]):
            raise RankedCampaignError("provider returned a different model or fallback")
        try:
            message = case.harness.run._message(dict(reply))
        except Exception as exc:
            if not isinstance(exc, case.harness.run.ProtocolError):
                raise
            finish, error = "protocol_error", _error_code(exc)
            break
        usage = reply.get("usage")
        if not isinstance(usage, Mapping) or type(usage.get("prompt_tokens")) is not int or type(usage.get("completion_tokens")) is not int:
            finish, error = "protocol_error", "provider_usage_missing"
            break
        details = usage.get("completion_tokens_details")
        if not public_actions and (message.get("reasoning_content") or message.get("reasoning")
                or (isinstance(details, Mapping) and details.get("reasoning_tokens", 0))):
            raise RankedCampaignError("provider returned an unrequested reasoning field")
        # completion_tokens already includes the reasoning subset. Only content
        # is executed and returned to the model on the following turn.
        counts["requests"] += 1
        counts["input_tokens"] += usage["prompt_tokens"]
        counts["output_tokens"] += usage["completion_tokens"]
        if reply.get("choices", [{}])[0].get("finish_reason") != "stop":
            finish = "output_limit"
            break
        try:
            calls = json.loads(message.get("content"))["calls"]
            if not isinstance(calls, list) or not 1 <= len(calls) <= 24:
                raise ValueError
        except (KeyError, TypeError, ValueError, json.JSONDecodeError) as exc:
            finish, error = "invalid_actions", "invalid_action_payload"
            break
        results = []
        for call in calls:
            if not isinstance(call, Mapping) or not isinstance(call.get("name"), str) or not isinstance(call.get("arguments"), dict):
                finish, error = "invalid_actions", "invalid public action"
                break
            name = call["name"]
            tool_counts[name] = tool_counts.get(name, 0) + 1
            if gate is None:
                result = case.harness.run.dispatch(desk.world, name, call["arguments"])
            else:
                result = gate.call(lambda arguments, name=name: case.harness.run.dispatch(desk.world, name, arguments),
                                   name, call["arguments"], step)
            counts["tool_errors"] += int(result.get("status") == "error")
            case.harness.run._assert_public(result)
            results.append({"name": name, "result": result})
            if name == "submit" and result.get("status") != "error":
                finish = "submitted"
                break
        if finish in {"submitted", "invalid_actions"}:
            break
        messages.extend([{"role": "assistant", "content": message.get("content")},
                         {"role": "user", "content": json.dumps({"tool_results": results,
                          "turns_remaining": contract.MAX_TURNS - 1 - step}, ensure_ascii=False,
                          sort_keys=True, separators=(",", ":"))}])
    if gate is not None:
        gate.close(lambda arguments: case.harness.run.dispatch(desk.world, "submit", arguments))
    grade = case.harness.score.grade(case.task, desk.world)
    if not isinstance(grade, Mapping):
        raise RankedCampaignError("native scorer returned no grade")
    provider_route = provider_routes.get(model) if provider_routes else None
    provider = (contract.provider_policy(model, provider_route)
                if provider_route is not None else contract.provider_policy(model))
    return {"schema": "collection.ranked-campaign-result.v1", "market": case.case.market,
            "seed": case.case.seed, "model": model, "finish": finish, "error": error,
            "accepted": grade["accepted"], "submitted": len(desk.world.submitted or []),
            "violations": grade["violations"], "diagnosis": grade["diagnosis"],
            "credits": case.task["budget"] - desk.world.credits, "budget": case.task["budget"],
            "tools": case.harness.run.tool_counts(desk.world), "tool_call_counts": tool_counts,
            "counts": counts, "seconds": round(time.monotonic() - started, 6),
            "wire_sha256": wire_sha256,
            "input_sha256": case.case.public_brief_sha256,
            "initial_sha256": case.case.ranked_initial_messages_sha256,
            "model_revision": contract.REVISIONS[model], "evaluation_only": True,
            "training_export": False, "provider": provider,
            "settings": {"max_turns": contract.MAX_TURNS,
                         "seconds_per_episode": contract.SECONDS_PER_EPISODE,
                         "max_output_tokens_per_request": (
                             contract.ranked_max_output_tokens(model)
                             if hasattr(contract, "ranked_max_output_tokens")
                             else contract.MAX_OUTPUT_TOKENS
                         )},
            "provenance": {"manifest_sha256": ranked_cases.MANIFEST_SHA256,
                           "runner_sha256": ranked_cases.RUNNER_SHA256,
                           "harness_commit": ranked_cases.HARNESS_COMMIT,
                           "action_schema_sha256": _digest(case.response_format)},
            **({"checks": gate.report()} if gate is not None else {})}


__all__ = ["COMPONENT_SHA256", "FrozenCase", "NativeHarness", "RankedCampaignError", "load_case", "load_harness", "run_case"]
