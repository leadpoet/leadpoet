"""Prepare a batch for Claude Code Desktop or score its recorded operations."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

from run import ROOT, PROFILES, cases, configure, dump, grade, payload, verify_trace


def score(case, task, path):
    data = path.read_bytes()
    trace = [json.loads(line) for line in data.splitlines()]
    if not trace or trace[-1]["name"] != "finish":
        raise ValueError("no final answer")
    calls = verify_trace(task, trace[:-1])
    answer = trace[-1]["result"]
    if not isinstance(answer, str):
        raise ValueError("invalid answer")
    errors = grade(case, calls, answer)
    return dict(status="fail" if errors else "pass", calls=calls, errors=errors,
                trace_sha256=hashlib.sha256(data).hexdigest())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--profile", choices=PROFILES, default="base")
    parser.add_argument("--router", type=Path, default=ROOT)
    parser.add_argument("--suite", choices=["workflow", "visibility"], default="workflow")
    parser.add_argument("--split", choices=["dev", "test"], default="dev")
    parser.add_argument("--case", action="append")
    parser.add_argument("--score", action="store_true")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()
    root = args.folder.resolve()
    selected = [c for c in cases(args.suite) if c["split"] == args.split]
    if args.case:
        selected = [c for c in selected if c["id"] in args.case]
        if set(args.case) != {c["id"] for c in selected}:
            parser.error("unknown case or split")
    if not selected:
        parser.error("empty split")
    if not args.score:
        root.mkdir(mode=0o700)
    context, hints = configure(args.profile, root, args.router, desktop=True, verify=args.score)
    rows = []
    for i, c in enumerate(selected):
        key = f"r{i+1:02d}"
        task = dict(context=context, prompt=c["prompt"], **payload(c, hints, args.profile == "capture"))
        path = root / (key + ".task")
        if not args.score:
            dump(path, task)
            continue
        row = dict(id=c["id"], key=key, profile=args.profile, split=args.split, suite=args.suite,
                   case_sha256=hashlib.sha256(json.dumps(c, sort_keys=True).encode()).hexdigest())
        try:
            if json.loads(path.read_text()) != task:
                raise ValueError("changed task")
            row.update(score(c, task, root / (key + ".jsonl")))
        except (KeyError, ValueError, OSError, TypeError) as exc:
            row.update(status="invalid", errors=[str(exc)])
        rows.append(row)

    if not args.score:
        print(f"Use Claude Code Desktop with the local folder {root}.")
        print(f"Run one fresh worker per task, r01 through r{len(selected):02d}. "
              "Give each worker only its ID and these directions. "
              "Stay in the supplied folder. Read CLAUDE.md and AGENTS.md. "
              "Run python3 play.py ID and follow its task, including local skill instructions. "
              "Use only python3 play.py ID OPERATION for each simulated action. "
              "Wait for each result. Do not inspect other files or perform real operations. "
              "Submit exactly once with python3 play.py ID finish 'your final answer'. "
              "Report protocol deviations. Stop on a usage limit.")
        return 0
    if args.json:
        print(json.dumps(rows))
    else:
        for row in rows:
            if row["status"] != "pass":
                print(row["key"], row["id"], row["status"], row["errors"])
        print({k: sum(r["status"] == k for r in rows) for k in ("pass", "fail", "invalid")})
    if any(r["status"] == "invalid" for r in rows):
        return 2
    return int(any(r["status"] == "fail" for r in rows))


if __name__ == "__main__":
    sys.exit(main())
