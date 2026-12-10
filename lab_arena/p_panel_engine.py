"""Replay one P-panel unit of Poet's sandbox harness as an evaluation-only JSON-action loop.

Run as a separate, isolated process (``python -I -S -B p_panel_engine.py ROOT``) so the pinned
Poet modules never share ``sys.modules`` with the gateway or worker, and only the standard
library and the staged tree are importable. It reads one JSON request
on stdin and writes one JSON answer on stdout. Standard library only.

``ROOT`` is a staged Poet tree: ``harness/gtm-tasks/*.py``, ``node/data_capture.py`` and the
two charters under ``docs/``. Every file is checked against the SHA-256 manifest named in the
request before anything is imported, and the tree may hold no other file.

The loop is ``advance``: given the assistant contents so far, rebuild the native world from the
unit's seed, execute each reply's calls through the native tools, and return either the next
messages to send or the terminal grade. The worker and the gateway both call it, so the request
the gateway authorizes is the request the worker built.
"""

from __future__ import annotations

import hashlib
import json
import os
import stat
import sys
import sysconfig

PANELS = ("heldout-P8", "V3-BRIEF-REVIEW-DEV", "contact-P9", "contact-P10")
MAX_TURNS = 64
MAX_CALLS = 24
PROTOCOL = (
    "Reply with exactly one JSON object that matches the response schema. To use tools, list one or "
    "more calls in \"calls\"; each call names one tool and gives its arguments, and \"answer\" is null. "
    "The results come back in the next user message, in order. When you are finished, reply with an "
    "empty \"calls\" list and your final reply in \"answer\"; that ends the case. Unused optional "
    "arguments are null. At most {calls} calls per reply and {turns} replies in all.\n\nTools:\n{tools}"
)


class EngineError(Exception):
    pass


def _canonical(value) -> bytes:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"),
                      allow_nan=False).encode("utf-8")


def _digest(value) -> str:
    return hashlib.sha256(_canonical(value)).hexdigest()


def verify_tree(root: str, files: dict) -> None:
    """Every staged file must match the manifest, and nothing else may be importable.

    A `__pycache__` folder counts as an extra file: `python -B` stops writing bytecode but still
    loads cached bytecode, which would run code the manifest does not pin. Links, special files
    and folders that cannot be listed are refused, and the folders must be exactly the parents of
    the manifest files, so no unlisted package can shadow a pinned module.
    """
    def unlisted(error):
        raise EngineError("staged tree cannot be listed")

    found, folders = set(), set()
    for base, dirs, names in os.walk(root, onerror=unlisted):
        where = os.path.relpath(base, root).replace(os.sep, "/")
        if where != ".":
            folders.add(where)
        for name in dirs + names:
            mode = os.lstat(os.path.join(base, name)).st_mode
            if not (stat.S_ISDIR(mode) if name in dirs else stat.S_ISREG(mode)):
                raise EngineError("staged tree holds a link or special file")
        for name in names:
            found.add(os.path.relpath(os.path.join(base, name), root).replace(os.sep, "/"))
    parents = {rel.rsplit("/", depth)[0] for rel in files for depth in range(1, rel.count("/") + 1)}
    if found != set(files) or folders != parents:
        raise EngineError("staged tree differs from the manifest")
    for rel, expected in files.items():
        with open(os.path.join(root, rel), "rb") as handle:
            if hashlib.sha256(handle.read()).hexdigest() != expected:
                raise EngineError("staged file hash differs: " + rel)


def _standard(path: str) -> bool:
    """A file of the interpreter's standard library (never site-packages)."""
    real = os.path.realpath(path)
    parts = real.split(os.sep)
    if "site-packages" in parts or "dist-packages" in parts:
        return False
    bases = {os.path.realpath(sysconfig.get_path(name)) for name in ("stdlib", "platstdlib")}
    return any(real == base or real.startswith(base + os.sep) for base in bases)


def _load(root: str):
    sys.path[:] = [os.path.join(root, "harness", "gtm-tasks")] + [p for p in sys.path if p and _standard(p)]
    sys.dont_write_bytecode = True
    import evaluate_v3  # noqa: E402  (pinned tree, checked above)
    import sandbox_qualification as gates  # noqa: E402
    # Every loaded module comes from the staged tree or the standard library.
    tree, me = os.path.realpath(root) + os.sep, os.path.realpath(__file__)
    for name, module in list(sys.modules.items()):
        origin = getattr(module, "__file__", None)
        if (origin and name != "__main__" and os.path.realpath(origin) != me
                and not os.path.realpath(origin).startswith(tree) and not _standard(origin)):
            raise EngineError("module loaded from outside the tree: " + name)
    # A pinned module name must resolve to its pinned file, never to a same-named module elsewhere.
    for folder in ("harness/gtm-tasks", "node"):
        for entry in os.listdir(os.path.join(root, folder)):
            module = sys.modules.get(entry[:-3]) if entry.endswith(".py") else None
            pinned = os.path.realpath(os.path.join(root, folder, entry))
            if module is not None and os.path.realpath(getattr(module, "__file__", "") or "") != pinned:
                raise EngineError("pinned module resolved outside the tree: " + entry)
    return evaluate_v3, gates


def strict_parameters(params: dict) -> dict:
    """Structured-output form of a tool's parameters: every key required, optional ones nullable."""
    required = set(params.get("required") or ())
    props = {}
    for key, spec in (params.get("properties") or {}).items():
        cleaned = dict(spec)
        if isinstance(cleaned.get("items"), dict):
            item = cleaned["items"]
            cleaned["items"] = strict_parameters(item) if (item.get("type") == "object" or "properties" in item) else dict(item)
        if cleaned.get("type") == "object" or "properties" in cleaned:
            cleaned = strict_parameters(cleaned)
        if key not in required:
            if not isinstance(cleaned.get("type"), str):
                raise EngineError("optional parameter without a single type")
            cleaned = {**cleaned, "type": [cleaned["type"], "null"]}
        props[key] = cleaned
    return {"type": "object", "properties": props, "required": list(props), "additionalProperties": False}


def response_format(tools: list) -> dict:
    choices = [{"type": "object",
                "properties": {"name": {"type": "string", "enum": [t["function"]["name"]]},
                               "arguments": strict_parameters(t["function"]["parameters"])},
                "required": ["name", "arguments"], "additionalProperties": False} for t in tools]
    return {"type": "json_schema", "json_schema": {"name": "actions", "strict": True, "schema": {
        "type": "object",
        "properties": {"calls": {"type": "array", "items": {"anyOf": choices}},
                       "answer": {"type": ["string", "null"]}},
        "required": ["calls", "answer"], "additionalProperties": False}}}


def case_reference(unit: str) -> str:
    return "pp-" + hashlib.sha256(unit.encode("utf-8")).hexdigest()[:16]


def initial_messages(gates, candidate, task, tools, unit: str) -> list:
    native = gates.coach_messages(candidate, task)
    if [m["role"] for m in native] != ["system", "user"]:
        raise EngineError("unexpected native opening")
    listed = json.dumps([t["function"] for t in tools], ensure_ascii=False, sort_keys=True, indent=1)
    system = native[0]["content"] + "\n\n" + PROTOCOL.format(calls=MAX_CALLS, turns=MAX_TURNS, tools=listed)
    user = native[1]["content"] + "\n\nCase reference: " + case_reference(unit)
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


def _arguments(tool: dict, arguments):
    """Drop nulls the strict schema forced onto optional top-level arguments; keep everything else."""
    if not isinstance(arguments, dict):
        return arguments
    required = set(tool["function"]["parameters"].get("required") or ())
    return {k: v for k, v in arguments.items() if v is not None or k in required}


def _output(text):
    try:
        return json.loads(text)
    except (TypeError, ValueError):
        return text


def advance(evaluate_v3, gates, unit: str, contents: list, *, end: str | None = None) -> dict:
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
    opening = {"unit": unit, "task_sha256": _digest(task),
               "initial_messages_sha256": _digest(messages), "action_schema_sha256": _digest(fmt)}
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
            if not isinstance(call, dict) or set(call) != {"name", "arguments"} or not isinstance(call["name"], str):
                finish = "invalid_actions"
                break
            name = call["name"]
            counts[name] = counts.get(name, 0) + 1
            args = _arguments(by_name[name], call["arguments"]) if name in by_name else call["arguments"]
            results.append({"name": name, "output": _output(world.call(name, args))})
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
        verify_tree(root, request["files"])
        evaluate_v3, gates = _load(root)
        if request["op"] == "advance":
            answer = advance(evaluate_v3, gates, request["unit"], request["contents"], end=request.get("end"))
        elif request["op"] == "openings":
            answer = {"openings": [advance(evaluate_v3, gates, u, [])
                                   for u in request["units"]]}
        else:
            raise EngineError("unknown op")
    except EngineError as exc:
        print(json.dumps({"error": str(exc)}))
        return 3
    sys.stdout.write(json.dumps(answer, ensure_ascii=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
