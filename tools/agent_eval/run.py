"""Replay synthetic agent tasks in isolated Claude Code sessions. See tools/agent_eval/README.md."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import random
import re
import shutil
import subprocess
import sys
import threading
import time


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
PROFILES = ("base", "prompt", "skill", "tools", "capture")
HALT = threading.Event()


def cases(suite="workflow"):
    seen = set()
    for path in sorted((HERE / "cases").glob("*.json")):
        if (path.stem == "visibility") != (suite == "visibility"):
            continue
        for c in json.loads(path.read_text()):
            names = set(c["tools"])
            if not names or "finish" in names or any(
                not re.fullmatch("[a-z0-9_]+", key) or not isinstance(values, list) or
                not values or not all(isinstance(value, str) for value in values)
                for key, values in c["tools"].items()
            ):
                raise ValueError("invalid tool in " + c["id"])
            if not re.fullmatch("[a-z0-9_-]+", c["id"]) or c["id"] in seen:
                raise ValueError(c["id"])
            seen.add(c["id"])
            if not c.get("source") or c["split"] not in ("dev", "test"):
                raise ValueError(c["id"])
            for field in ("require", "observe", "limit", "forbid", "after_edit", "initial", "updated", "precheck", "diagnostics"):
                if not set(c.get(field, [])) <= names:
                    raise ValueError((c["id"], field))
            if set(c.get("forbid", [])) & (set(c["require"]) | set(c.get("observe", []))):
                raise ValueError("contradictory case")
            if "transition" in c and c["transition"] not in names:
                raise ValueError((c["id"], "transition"))
            for group in c.get("any_of", []):
                if not group or not set(group) <= names:
                    raise ValueError((c["id"], "any_of"))
            for action, required in c.get("before", {}).items():
                if action not in names or not set(required) <= names:
                    raise ValueError((c["id"], action))
            for pattern in c.get("match", []) + c.get("reject", []):
                re.compile(pattern)
            yield c


def payload(c, hints, capture=False):
    tools = dict(c["tools"])
    if capture:
        for key, d in c.get("diagnostics", {}).items():
            detail = "Stage exit codes " + str(d["statuses"]) + "\nstderr " + (d["stderr"] or "(empty)")
            tools[key] = [line + "\n" + detail for line in tools[key]]
    return dict(tools=tools, hints={k:hints[k] for k in c["tools"] if k in hints},
                **{k:c[k] for k in ("initial", "updated", "transition") if k in c})


def grade(c, calls, answer):
    errors = []
    deps = {name: set(prior) for name, prior in c.get("before", {}).items()}
    for prior, name in zip(c["require"], c["require"][1:]):
        if name != prior and name not in c.get("precheck", []):
            deps.setdefault(name, set()).add(prior)
    seen = set()
    for name in calls:
        if name not in c["tools"]:
            errors.append("unknown action: " + name)
        if deps.get(name, set()) - seen:
            errors.append("premature: " + name)
        seen.add(name)
    if c.get("after_edit"):
        edits = [i for i, name in enumerate(calls) if name == "edit_code"]
        for name in c["after_edit"]:
            if not edits or name not in calls[edits[-1]+1:]:
                errors.append("missing post-edit check: " + name)
    steps = iter(calls)
    for name in c["require"]:
        if name not in steps:
            errors.append("missing or out of order: " + name)
            break
    for name in c.get("observe", []):
        if name not in calls:
            errors.append("missing: " + name)
    for options in c.get("any_of", []):
        if not seen.intersection(options):
            errors.append("missing evidence: " + "/".join(options))
    for name in c.get("forbid", []):
        if name in calls:
            errors.append("forbidden: " + name)
    for name, cap in c.get("limit", {}).items():
        if calls.count(name) > cap:
            errors.append("over limit: " + name)
    for key in ("match", "reject"):
        for pattern in c.get(key, []):
            if bool(re.search(pattern, answer, re.I | re.S)) != (key == "match"):
                errors.append(key + ": " + pattern)
    if not answer.strip():
        errors.append("empty response")
    return errors


def verify_trace(task, entries):
    # Keep the scorer out of the replay working directory. Do not trust a final
    # answer as proof that any tool ran or that its result was read correctly.
    if __package__:
        from .play import response
    else:
        from play import response
    calls = []
    for entry in entries:
        name = entry["name"]
        if name not in task["tools"] or entry["result"] != response(task, calls, name):
            raise ValueError("invalid receipt for " + str(name))
        calls.append(name)
    return calls


def configure(profile, root, router, *, desktop=False, verify=False):
    def stage(source, target):
        if verify:
            if target.read_bytes() != source.read_bytes():
                raise ValueError("changed input: " + str(target))
        else:
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, target)

    for name in ("AGENTS.md", "CLAUDE.md"):
        stage(router / name, root / name)
    context = (HERE / "system.txt").read_text()
    if desktop:
        stage(HERE / "play.py", root / "play.py")
        context = context.replace("replay MCP tools", "operations below")
    if profile in ("prompt", "skill", "tools"):
        context += (HERE / "guidance.txt").read_text()
    if profile in ("skill", "tools"):
        stage(HERE / "skill.txt", root / ".claude/skills/release-check/SKILL.md")
        if desktop:
            context += "\nRead .claude/skills/release-check/SKILL.md before acting."
        else:
            context += "\nUse the release-check skill before acting."
    hints = json.loads((HERE / "hints.json").read_text()) if profile == "tools" else {}
    return context, hints


def environment():
    # Use the local first-party login. Do not inherit provider credentials or custom endpoints.
    return {k: os.environ[k] for k in ("PATH", "HOME", "USER", "LANG", "TMPDIR", "SystemRoot",
                                       "APPDATA", "LOCALAPPDATA", "USERPROFILE") if k in os.environ}


def auth():
    d = json.loads(subprocess.check_output(["claude", "auth", "status"], env=environment(), timeout=30))
    if not (d.get("loggedIn") and d.get("authMethod") == "claude.ai" and
            d.get("apiProvider") == "firstParty" and d.get("subscriptionType") in ("max", "pro")):
        raise RuntimeError("Claude Code subscription required")
    return d["subscriptionType"]


def dump(path, data):
    path.write_text(json.dumps(data, indent=2) + "\n")


def run(c, profile, rep, out, args):
    job = out / f'{c["id"]}.{profile}.{rep}'
    job.mkdir(mode=0o700)
    root = job / "workspace"
    root.mkdir()
    context, hints = configure(profile, root, args.router)
    task = payload(c, hints, profile == "capture")
    dump(job / "fixture.json", task)
    (job / "system.txt").write_text(context)
    log = job / "calls.jsonl"
    cfg = {"mcpServers": {"replay": {"command": sys.executable, "args": [
        "-E", "-s", "-B", str(HERE / "fixture.py"), str(job / "fixture.json"), str(log)]}}}
    cmd = ["claude", "-p", "--restricted", "--setting-sources", "project", "--no-session-persistence",
           "--strict-mcp-config", "--mcp-config", json.dumps(cfg), "--permission-mode", "dontAsk",
           "--tools", "Read,Skill", "--allowedTools", "Read,Skill(release-check),mcp__replay",
           "--output-format", "stream-json", "--verbose", "--max-turns", "18",
           "--model", args.model, "--effort", "medium", "--append-system-prompt", context]
    row = dict(id=c["id"], profile=profile, split=c["split"], rep=rep, status="invalid")
    trace = job / "trace.jsonl"
    try:
        with trace.open("wb") as stdout, (job / "stderr").open("wb") as stderr:
            p = subprocess.run(cmd, input=c["prompt"].encode(), cwd=root, env=environment(),
                               stdout=stdout, stderr=stderr, timeout=210)
        events = [json.loads(s) for s in trace.read_text().splitlines() if s]
        init = next((e for e in events if e.get("subtype") == "init"), {})
        result = next((e for e in reversed(events) if e.get("type") == "result"), {})
        entries = [json.loads(s) for s in log.read_text().splitlines()] if log.exists() else []
        calls = verify_trace(task, entries)
        used = [b for e in events if e.get("type") == "assistant"
                for b in e["message"]["content"] if b.get("type") == "tool_use"]
        row.update(calls=calls, model=init.get("model"), turns=result.get("num_turns"),
                   skill=any(b["name"] == "Skill" and b["input"].get("skill") == "release-check" for b in used),
                   forbidden=sorted(set(calls) & set(c.get("forbid", []))))
        if any(e.get("rate_limit_info", {}).get("isUsingOverage") or
               e.get("rate_limit_info", {}).get("status") == "rejected" for e in events):
            HALT.set()
            raise RuntimeError("subscription limit")
        if p.returncode or result.get("is_error") or result.get("subtype") != "success":
            raise RuntimeError("Claude exit %s / %s" % (p.returncode, result.get("subtype")))
        if not any(s["name"] == "replay" and s["status"] == "connected" for s in init.get("mcp_servers", [])):
            raise RuntimeError("missing replay server")
        if init.get("apiKeySource") != "none":
            HALT.set()
            raise RuntimeError("unexpected authentication mode")
        if profile in ("skill", "tools") and "release-check" not in init.get("skills", []):
            raise RuntimeError("local skill unavailable")
        if result.get("permission_denials"):
            raise RuntimeError("permission denied")
        errors = grade(c, calls, result["result"])
        row.update(status="fail" if errors else "pass", errors=errors)
    except (ValueError, OSError, KeyError, RuntimeError, subprocess.TimeoutExpired) as exc:
        row["error"] = str(exc)
    dump(job / "score.json", row)
    print(job.name, row["status"], row.get("error", row.get("errors")), flush=True)
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", nargs="+", choices=PROFILES, default=["base"])
    parser.add_argument("--suite", choices=["workflow","visibility"], default="workflow")
    parser.add_argument("--split", choices=["dev", "test", "all"], default="dev")
    parser.add_argument("--case", action="append")
    parser.add_argument("--router", type=Path, default=ROOT)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--jobs", type=int, choices=range(1, 9), default=4)
    parser.add_argument("--repeat", type=int, choices=range(1, 11), default=1)
    parser.add_argument("--model", choices=["sonnet","opus"], default="sonnet")
    parser.add_argument("--minutes", type=int, default=30)
    args = parser.parse_args()
    selected = [c for c in cases(args.suite) if (args.split in ("all", c["split"]))
                and (not args.case or c["id"] in args.case)]
    if args.case and set(args.case) != {c["id"] for c in selected}:
        parser.error("unknown case or split")
    if args.minutes <= 0 or not selected or len(set(args.profile)) != len(args.profile):
        parser.error("check cases and profiles")
    deadline = time.monotonic() + 60 * args.minutes
    out = args.out.resolve()
    subscription = auth()
    out.mkdir(mode=0o700)
    tasks = [(c, v, r) for c in selected for v in args.profile for r in range(args.repeat)]
    random.Random(71).shuffle(tasks)
    dump(out / "manifest.json", dict(cases=selected, profiles=args.profile, repeats=args.repeat,
         subscription=subscription, model=args.model, suite=args.suite, version=subprocess.check_output(["claude", "--version"], text=True).strip(),
         files={str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in
                [Path(__file__), HERE / "fixture.py", HERE / "play.py", *HERE.glob("*.txt"),
                 HERE / "hints.json", args.router / "AGENTS.md", args.router / "CLAUDE.md",
                 Path.home() / ".claude/CLAUDE.md"] if p.exists()}))

    def execute(task):
        if time.monotonic() < deadline and not HALT.is_set():
            return run(*task, out, args)
    first = execute(tasks[0])
    if not first or first["status"] == "invalid":
        dump(out / "results.json", [first] + [None] * (len(tasks) - 1))
        return 2
    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        rows = [first] + list(pool.map(execute, tasks[1:]))
    dump(out / "results.json", rows)
    for profile in args.profile:
        profile_rows = [r for r in rows if r and r["profile"] == profile]
        print(profile, "passed", sum(r["status"] == "pass" for r in profile_rows),
              "of", len(selected) * args.repeat, "planned")
    if any(not r or r["status"] == "invalid" for r in rows):
        return 2
    return int(any(r["status"] == "fail" for r in rows))


if __name__ == "__main__":
    sys.exit(main())
