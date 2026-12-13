"""Run one stored P-panel replay in an isolated interpreter, advancing in request order."""

import json
import os
from pathlib import Path
import runpy
import sys
from types import SimpleNamespace


def main():
    if not (sys.flags.isolated and sys.flags.no_site and sys.flags.dont_write_bytecode):
        raise RuntimeError("run the replay engine as python -I -S -B")
    root = os.path.realpath(sys.argv[1])
    protocol = sys.argv[2]
    filename = {"v1": "p_panel_engine.py", "v2": "p_panel_engine_v2.py"}[protocol]
    # Execute the pinned source directly. An import could pick up cached bytecode.
    engine = SimpleNamespace(**runpy.run_path(str(Path(__file__).with_name(filename))))
    harness = engine if protocol == "v1" else engine.v1
    for line in sys.stdin:
        request = json.loads(line)
        try:
            harness.verify_tree(root, request["files"])
            # Recheck module origins on every turn. Python reuses the verified imports.
            loaded = harness._load(root)
            answer = engine.advance(*loaded, request["unit"], request["contents"], end=request.get("end"))
        except engine.EngineError as exc:
            print(json.dumps({"error": str(exc)}), flush=True)
            return 3
        print(json.dumps(answer, sort_keys=True), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
