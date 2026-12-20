"""Run one authored contact case on Poet's clear desk, for a reference read that Poet scores itself.

Cards contact-independent-v1 and contact-independent-v2 ask references to work authored P9 and P10
cases on ``contact_authored.desk("clear")``, not on the held-out panel's own World. The loop, the
action format, the tree check and the loader are v1's (``p_panel_engine.py``, loaded from its
sibling file). Only three things differ: the task is a row of the card's ``tasks.jsonl`` instead of
a generated draw, the World is the clear desk, and the end returns the saved plan instead of a
grade, because the card's own key scores it.

Run like v1, as a separate isolated process (``python -I -S -B p_panel_engine_clear.py ROOT``).
The caller checks the task file's digest and passes one row. ``desk_served`` is the ``edition`` of
the World object that ran the case, read from that object. A row cut for another desk is refused
before its opening is shown. Standard library only.
"""

from __future__ import annotations

import hashlib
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
DESK = "clear"
FAMILIES = ("P9", "P10")
ROW_FIELDS = {"case_id", "family", "task", "desk"}


def _load(root: str):
    """v1's modules plus the authored desk; every loaded module passes v1's origin check."""
    _, gates = v1._load(root)
    import contact_authored  # noqa: E402  (pinned tree, checked by the caller)
    import contact_heldout  # noqa: E402
    world = contact_authored.desk(DESK)  # imports the clear desk's own module
    v1._load(root)
    return gates, contact_heldout, world


def check_row(unit: str, row) -> dict:
    """The row's task, once the row and its task agree on the unit's card, case and family."""
    card, _, case_id = unit.partition(":")
    if not isinstance(row, dict) or set(row) != ROW_FIELDS or not isinstance(row["task"], dict):
        raise EngineError("task row lacks case_id, family, task or desk")
    task = row["task"]
    if not case_id or row["case_id"] != case_id or task.get("case_id") != case_id:
        raise EngineError("task row names another case")
    if task.get("evaluation_edition") != card:
        raise EngineError("task row belongs to another card")
    if row["family"] not in FAMILIES or task.get("id") != row["family"]:
        raise EngineError("task row names another family")
    return task


class _Case:
    """One authored case in the shape v1's loop reads from a panel: one seed, its task and its World."""

    def __init__(self, unit, row, heldout, world):
        self.unit, self.row, self.desk = unit, row, world
        self.task = check_row(unit, row)
        self.CHARTER = heldout.ContactPanel.CHARTER
        self.seed = int(hashlib.sha256(unit.encode("utf-8")).hexdigest(), 16)  # names the case, draws nothing
        self.SEEDS = (self.seed,)
        self.world = None

    def build(self, seed):
        return self.task

    def World(self, task):  # noqa: N802 - the name v1's loop calls
        world = self.desk(task)
        if not isinstance(self.row["desk"], str) or getattr(world, "edition", None) != self.row["desk"]:
            raise EngineError("the desk served differs from the task's desk")
        self.world = world
        return world

    def grade(self, task, world, answer):
        return {"score": None, "hard_fail": None, "ungraded": "the card's own key scores this plan"}


def advance(gates, heldout, world, unit: str, row: dict, contents: list, *, end: str | None = None) -> dict:
    case = _Case(unit, row, heldout, world)
    panel = "contact-" + row["family"]
    answer = v1.advance(types.SimpleNamespace(PANELS={panel: case}), gates, f"{panel}:{case.seed}", contents, end=end)
    answer["unit"] = unit
    if answer["state"] != "terminal":
        return answer
    plan = case.world.s["plan"]
    return {**answer, "passed": None, "reference_row": {
        "case_id": case.task["case_id"], "evaluation_edition": case.task["evaluation_edition"],
        "desk": row["desk"], "desk_served": case.world.edition,
        "plan": plan, "status": "ok" if plan is not None else "no_plan"}}


def main() -> int:
    if len(sys.argv) != 2:
        print(json.dumps({"error": "usage"}))
        return 2
    root = os.path.realpath(sys.argv[1])
    try:
        if not (sys.flags.isolated and sys.flags.no_site and sys.flags.dont_write_bytecode):
            raise EngineError("run the engine as python -I -S -B")
        request = json.loads(sys.stdin.buffer.read())
        v1.verify_tree(root, request["files"])
        loaded = _load(root)
        if request["op"] == "advance":
            answer = advance(*loaded, request["unit"], request["rows"][0], request["contents"], end=request.get("end"))
        elif request["op"] == "openings":
            if len(request["units"]) != len(request["rows"]):
                raise EngineError("each unit needs its task row")
            answer = {"openings": [advance(*loaded, unit, row, [])
                                   for unit, row in zip(request["units"], request["rows"])]}
        else:
            raise EngineError("unknown op")
    except EngineError as exc:
        print(json.dumps({"error": str(exc)}))
        return 3
    sys.stdout.write(json.dumps(answer, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
