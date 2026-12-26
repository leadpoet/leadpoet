"""Local file-based tool adapter for the Claude Code desktop application."""
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent


def response(data, seen, op):
    """Replaying the same operation after a change must observe the new state."""
    changed = data.get("transition", "edit_code") in seen
    overrides = data.get("updated" if changed else "initial", {})
    if op in overrides:
        return overrides[op]
    replies = data["tools"][op]
    return replies[min(seen.count(op), len(replies) - 1)]


def main():
    if len(sys.argv) == 1:
        print(" ".join(sorted(p.stem for p in ROOT.glob("*.task"))))
        return
    key = sys.argv[1]
    if not key.isalnum():
        raise ValueError("invalid task id")
    data = json.loads((ROOT / (key + ".task")).read_text())
    if len(sys.argv) == 2:
        print(data["context"])
        print("User request", data["prompt"])
        for name in data["tools"]:
            print(name, data["hints"].get(name, ""))
        return
    op = sys.argv[2]
    log = ROOT / (key + ".jsonl")
    seen = [json.loads(s)["name"] for s in log.read_text().splitlines()] if log.exists() else []
    if "finish" in seen:
        raise ValueError("task already closed")
    if op == "finish":
        if len(sys.argv) != 4 or not sys.argv[3].strip():
            raise ValueError("supply one final response argument")
        result = sys.argv[3]
    else:
        if len(sys.argv) != 3:
            raise ValueError("one operation per command")
        result = response(data, seen, op)
    with log.open("a") as stream:
        stream.write(json.dumps({"name": op, "result": result}) + "\n")
    print(result)


if __name__ == "__main__":
    main()
