"""Replay one P-panel unit under action protocol v2: each call is an object keyed by its tool's name.

Protocol v1 (``p_panel_engine.py``) writes a call as ``{"name": tool, "arguments": {...}}``. The
request reaches the provider as canonical JSON with sorted keys, so each call's schema lists
"arguments" before "name", and a provider that decodes strictly in schema order must commit to the
arguments before it names the tool. The first argument key then picks the tool: on heldout-P8 a
file write that starts with "path" fits only read_file, so Sonnet 5.5 read files where it meant to
write them. v2 keys each call by the tool's name, so the first key decoded is the tool.

Run like v1, as a separate isolated process (``python -I -S -B p_panel_engine_v2.py ROOT``). It
loads v1 from its sibling file and reuses v1's tree check, loader, parameter schema and helpers;
only the protocol text, the action schema and the call parsing are its own. The loop, the tool
results message and the grading are v1's. Standard library only.
"""

from __future__ import annotations

import json
import os
import sys
import types


def _load_v1():
    """v1 from the source bytes beside this file, never from cached bytecode."""
    path = os.path.join(os.path.dirname(os.path.realpath(__file__)), "p_panel_engine.py")
    with open(path, "rb") as handle:
        source = handle.read()
    module = types.ModuleType("p_panel_engine")
    module.__file__ = path
    exec(compile(source, path, "exec"), module.__dict__)  # noqa: S102 - the pinned sibling engine
    return module


v1 = _load_v1()
EngineError = v1.EngineError
PANELS, MAX_TURNS, MAX_CALLS = v1.PANELS, v1.MAX_TURNS, v1.MAX_CALLS
PROTOCOL = (
    "Reply with exactly one JSON object that matches the response schema. To use tools, list one or "
    "more calls in \"calls\" and set \"answer\" to null. Each call is an object with exactly one key, "
    "the tool's name, whose value is that tool's arguments: {{\"<tool name>\": {{<its arguments>}}}}. "
    "The results come back in the next user message, in order. When you are finished, reply with an "
    "empty \"calls\" list and your final reply in \"answer\"; that ends the case. Unused optional "
    "arguments are null. At most {calls} calls per reply and {turns} replies in all.\n\nTools:\n{tools}"
)


def response_format(tools: list) -> dict:
    """One branch per tool whose only key is the tool's name, so the first key decoded names the tool."""
    choices = []
    for tool in tools:
        name = tool["function"]["name"]
        choices.append({"type": "object",
                        "properties": {name: v1.strict_parameters(tool["function"]["parameters"])},
                        "required": [name], "additionalProperties": False})
    return {"type": "json_schema", "json_schema": {"name": "actions", "strict": True, "schema": {
        "type": "object",
        "properties": {"answer": {"type": ["string", "null"]},
                       "calls": {"type": "array", "items": {"anyOf": choices}}},
        "required": ["answer", "calls"], "additionalProperties": False}}}


def initial_messages(gates, candidate, task, tools, unit: str) -> list:
    """v1's opening with the v2 protocol text: the native task, the tool list and the case reference."""
    native = gates.coach_messages(candidate, task)
    if [m["role"] for m in native] != ["system", "user"]:
        raise EngineError("unexpected native opening")
    listed = json.dumps([t["function"] for t in tools], ensure_ascii=False, sort_keys=True, indent=1)
    system = native[0]["content"] + "\n\n" + PROTOCOL.format(calls=MAX_CALLS, turns=MAX_TURNS, tools=listed)
    user = native[1]["content"] + "\n\nCase reference: " + v1.case_reference(unit)
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


def _call(call):
    """A v2 call's tool name and arguments, or None when it is not an object with one string key."""
    if not isinstance(call, dict) or len(call) != 1:
        return None
    (name, arguments), = call.items()
    return (name, arguments) if isinstance(name, str) else None


def advance(evaluate_v3, gates, unit: str, contents: list, *, end: str | None = None) -> dict:
    """v1's loop and grade; only the opening, the action schema and the call shape differ."""
    panel, _, seed = unit.rpartition(":")
    if panel not in PANELS or not seed.isdigit():
        raise EngineError("not a P-panel unit")
    candidate = evaluate_v3.PANELS[panel]
    if int(seed) not in candidate.SEEDS:
        raise EngineError("seed outside the panel")
    if not isinstance(contents, list) or len(contents) > MAX_TURNS or any(not isinstance(c, str) for c in contents):
        raise EngineError("invalid assistant history")
    task = candidate.build(int(seed))
    world = candidate.World(task)
    tools = world.schemas()
    by_name = {t["function"]["name"]: t for t in tools}
    messages = initial_messages(gates, candidate, task, tools, unit)
    fmt = response_format(tools)
    opening = {"unit": unit, "task_sha256": v1._digest(task),
               "initial_messages_sha256": v1._digest(messages), "action_schema_sha256": v1._digest(fmt)}
    counts: dict = {}
    finish, answer = None, ""
    for index, content in enumerate(contents):
        if finish is not None:
            raise EngineError("history continues after a terminal reply")
        try:
            action = json.loads(content)
            calls = action["calls"]
            if (not isinstance(action, dict) or set(action) != {"calls", "answer"} or not isinstance(calls, list)
                    or len(calls) > MAX_CALLS or (action["answer"] is not None and not isinstance(action["answer"], str))):
                raise ValueError
        except (TypeError, ValueError, KeyError):
            finish = "invalid_actions"
            break
        if not calls:
            finish, answer = "answered", action["answer"] or ""
            break
        results = []
        for call in calls:
            parsed = _call(call)
            if parsed is None:
                finish = "invalid_actions"
                break
            name, arguments = parsed
            counts[name] = counts.get(name, 0) + 1
            args = v1._arguments(by_name[name], arguments) if name in by_name else arguments
            results.append({"name": name, "output": v1._output(world.call(name, args))})
        if finish is not None:
            break
        if index == MAX_TURNS - 1:
            finish = "step_limit"
            break
        messages.extend([{"role": "assistant", "content": content},
                         {"role": "user", "content": json.dumps(
                             {"tool_results": results, "turns_remaining": MAX_TURNS - 1 - index},
                             ensure_ascii=False, sort_keys=True, separators=(",", ":"))}])
    if finish is None and end is not None:
        finish = end
    if finish is None:
        return {**opening, "state": "open", "messages": messages, "response_format": fmt,
                "tool_call_counts": counts}
    verdict = candidate.grade(task, world, answer)
    return {**opening, "state": "terminal", "finish": finish, "turns": len(contents),
            "tool_call_counts": counts, "score": verdict.get("score"), "hard_fail": verdict.get("hard_fail"),
            "passed": bool(gates.success(verdict)), "verdict": json.loads(json.dumps(verdict, default=str))}


def main() -> int:
    if len(sys.argv) != 2:
        print(json.dumps({"error": "usage"}))
        return 2
    root = os.path.realpath(sys.argv[1])
    try:
        if not (sys.flags.isolated and sys.flags.no_site and sys.flags.dont_write_bytecode):
            raise EngineError("run the engine as python -I -S -B")
        request = json.loads(sys.stdin.read())
        v1.verify_tree(root, request["files"])
        evaluate_v3, gates = v1._load(root)
        if request["op"] == "advance":
            answer = advance(evaluate_v3, gates, request["unit"], request["contents"], end=request.get("end"))
        elif request["op"] == "openings":
            answer = {"openings": [advance(evaluate_v3, gates, u, []) for u in request["units"]]}
        else:
            raise EngineError("unknown op")
    except EngineError as exc:
        print(json.dumps({"error": str(exc)}))
        return 3
    sys.stdout.write(json.dumps(answer, ensure_ascii=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
