"""Re-score stored P-panel runs under the audited rules, in an isolated interpreter.

Run as python -I -S -B RUNNER ROOT [PROTOCOL]. One JSON request per stdin line: {"unit", "contents", "end",
"files"}. It replays the replies through the protocol's pinned engine (no provider call). v1 contact-P9 and
contact-P10 units then go through `p_panel_rescore.audit`. v2 heldout-P8 units are graded twice by the frozen
grader: as replayed, and on the workspace `p_panel_rescore.p8_workspace` rewrites (`p8_audit`). The grader itself
is never edited: the second grade only wraps the pinned `sandbox_v3.grade` for that one call.
"""

import json
import os
from pathlib import Path
import runpy
import sys
from types import SimpleNamespace


def p8_result(engine, rules, evaluate_v3, gates, unit, contents, end, frozen):
    """Grade the replayed workspace again with the frozen grader after the two P8 rulings' rewrites."""
    sandbox = sys.modules["sandbox_v3"]
    original, applied = sandbox.grade, {}

    def audited_grade(task, out):
        files, changed = rules.p8_workspace(out.get("files") or {}, task.get("files") or {})
        applied.update(changed)
        return original(task, dict(out, files=files))

    sandbox.grade = audited_grade
    try:
        audited = engine.advance(evaluate_v3, gates, unit, contents, end=end)
    finally:
        sandbox.grade = original
    if not applied or audited.get("state") != "terminal":
        raise engine.EngineError("heldout-P8 audited grade did not run")
    return rules.p8_audit(frozen, audited, applied)


def main():
    if not (sys.flags.isolated and sys.flags.no_site and sys.flags.dont_write_bytecode):
        raise RuntimeError("run the rescore runner as python -I -S -B")
    root = os.path.realpath(sys.argv[1])
    protocol = sys.argv[2] if len(sys.argv) > 2 else "v1"
    here = Path(__file__).with_name
    engine = SimpleNamespace(**runpy.run_path(str(here({"v1": "p_panel_engine.py",
                                                        "v2": "p_panel_engine_v2.py"}[protocol]))))
    harness = engine if protocol == "v1" else engine.v1
    rules = SimpleNamespace(**runpy.run_path(str(here("p_panel_rescore.py"))))
    for line in sys.stdin:
        request = json.loads(line)
        unit, contents, end = request["unit"], request["contents"], request.get("end")
        panel, _, seed = unit.rpartition(":")
        family = rules.CONTACT_PANELS.get(panel)
        kind = rules.audited_unit(unit, protocol)
        try:
            if kind is None:
                raise engine.EngineError("no audited rules for this unit and protocol")
            harness.verify_tree(root, request["files"])
            evaluate_v3, gates = harness._load(root)
            frozen = engine.advance(evaluate_v3, gates, unit, contents, end=end)
            if frozen.get("state") != "terminal":
                raise engine.EngineError("stored replies do not end the case")
            if kind == "p8":
                print(json.dumps(p8_result(engine, rules, evaluate_v3, gates, unit, contents, end, frozen),
                                 sort_keys=True), flush=True)
                continue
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
