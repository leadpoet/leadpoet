"""Re-score stored contact P-panel runs under the audited rules, in an isolated interpreter.

Run as python -I -S -B. One JSON request per stdin line: {"unit", "contents", "end", "files"}. It replays the
replies through the pinned engine (no provider call), then applies `p_panel_rescore.audit`.
"""

import json
import os
from pathlib import Path
import runpy
import sys
from types import SimpleNamespace


def main():
    if not (sys.flags.isolated and sys.flags.no_site and sys.flags.dont_write_bytecode):
        raise RuntimeError("run the rescore runner as python -I -S -B")
    root = os.path.realpath(sys.argv[1])
    here = Path(__file__).with_name
    engine = SimpleNamespace(**runpy.run_path(str(here("p_panel_engine.py"))))
    rules = SimpleNamespace(**runpy.run_path(str(here("p_panel_rescore.py"))))
    for line in sys.stdin:
        request = json.loads(line)
        unit, contents, end = request["unit"], request["contents"], request.get("end")
        panel, _, seed = unit.rpartition(":")
        family = rules.CONTACT_PANELS.get(panel)
        try:
            if family is None:
                raise engine.EngineError("not a contact P-panel unit")
            engine.verify_tree(root, request["files"])
            evaluate_v3, gates = engine._load(root)
            frozen = engine.advance(evaluate_v3, gates, unit, contents, end=end)
            if frozen.get("state") != "terminal":
                raise engine.EngineError("stored replies do not end the case")
            controls = sys.modules["outreach_controls"]
            task = evaluate_v3.PANELS[panel].build(int(seed))
            key = controls.expected(task)

            def regrade(adjusted):
                original = controls.expected
                controls.expected = lambda _task: adjusted
                try:
                    return engine.advance(evaluate_v3, gates, unit, contents, end=end)
                finally:
                    controls.expected = original

            answer = rules.final_answer(contents, frozen["finish"])
            result = rules.audit(family, task["state"]["records"], key, frozen, regrade, answer)
        except engine.EngineError as exc:
            print(json.dumps({"error": str(exc)}), flush=True)
            return 3
        print(json.dumps(result, sort_keys=True), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
