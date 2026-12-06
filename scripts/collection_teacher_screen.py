"""Prepare the P8 matched teacher screen from verified C4 evidence."""

import json
from pathlib import Path

from lab_arena import collection_programs as programs
from lab_arena.collection_intake import INKLING_SMALL, INKLING_SMALL_ROUTE
from scripts.collection_review import read_file, write_new

MODEL = "amazon/ergo-1.0"
REVISION = "amazon/ergo-1.0-20261201"
ROUTE = "amazon-bedrock/us"
ARMS = (MODEL, "deepseek/deepseek-v4.1-flash-1017", programs.FAR, programs.INKLING_STUDENT)
MAX_PATTERNS = 50


def add_commands(sub):
    check = sub.add_parser("check-teacher-screen", help="Check public catalog evidence for a P8 teacher")
    check.add_argument("--model", choices=(MODEL, INKLING_SMALL), default=MODEL)
    cmd = sub.add_parser("freeze-teacher-screen", help="Freeze a private comparison cohort from verified P8 C4 packs")
    cmd.add_argument("--batch", type=Path, action="append", required=True)
    for name in ("inputs", "prompt", "champion-repo", "poet-repo", "output"):
        cmd.add_argument("--" + name, type=Path, required=True)


def select_cases(rows):
    # Hash order is independent of teacher outputs and stable across input-file order.
    seen = set()
    selected = []
    for row in sorted(rows, key=lambda r: (r["source_sha256"], r["batch_id"])):
        if row["pattern"] not in seen:
            seen.add(row["pattern"])
            selected.append(row)
            if len(selected) == MAX_PATTERNS:
                break
    if not selected:
        raise ValueError("no verified untuned Mini failures on eligible training patterns")
    return selected


def freeze(args):
    from lab_arena.collection_experiment import load_experiment, read_inputs, source_revisions
    from lab_arena.collection_workflow import workflow_sources

    prompt = json.loads(read_file(args.prompt))
    rows, batches = [], set()
    for path in args.batch:
        spec = load_experiment(json.loads(read_file(path)), prompt)
        program = spec.raw.get("program") or {}
        if program.get("collection") != "C4" or program.get("sandbox") != "P8" or programs.is_retired_program(program):
            raise ValueError("expected current P8 C4 source packs")
        if spec.batch_id in batches:
            raise ValueError("repeated source batch")
        batches.add(spec.batch_id)
        agent, builder = source_revisions(spec.raw)
        with workflow_sources(args.champion_repo, args.poet_repo, corrections=True,
                              agent_revision=agent, builder_revision=builder) as sources:
            resolved, _, _ = read_inputs(spec, args.inputs, sources, prompt=prompt)
        for case in spec.raw["cases"]:
            source, _ = resolved[case["source_sha256"]]
            if source["student_model"] != programs.INKLING_STUDENT:
                continue
            if program["source_kind"] == "node_student" and source.get("student_model_revision") != programs.INKLING_STUDENT_REVISION:
                continue
            if source["rejected_fatal"] is not True and source.get("failure", {}).get("unrepaired_grounding") is not True:
                continue
            metadata = programs.run_metadata(spec.raw, case["scenario_id"])
            rows.append(dict(case, batch_id=spec.batch_id, pattern=metadata["case_pattern"],
                             checkpoint_sha256=source["checkpoint_sha256"], source_kind=program["source_kind"]))
    cases = select_cases(rows)
    write_new(args.output, {
        "schema": "collection.ergo-p8-teacher-screen.v1", "source_batches": sorted(batches),
        "model": MODEL, "revision": REVISION, "route": ROUTE, "arms": list(ARMS),
        "cases": cases, "max_patterns": MAX_PATTERNS,
    })
    return len(cases)


def teacher_screen(args):
    if args.action == "freeze-teacher-screen":
        print(json.dumps({"frozen_cases": freeze(args), "queued_slots": 0}))
        return 0
    from lab_arena.collection_prices import CatalogError, check_teacher_catalog

    model = getattr(args, "model", MODEL)
    revision, route = INKLING_SMALL_ROUTE if model == INKLING_SMALL else (REVISION, ROUTE)
    status = {"model": model, "revision": revision, "route": route}
    try:
        check_teacher_catalog(model, route, revision)
    except CatalogError as exc:
        print(json.dumps(dict(status, catalog=exc.code, funding_approved=False)))
        return 1
    if model == INKLING_SMALL:
        status["training_basis"] = "owner_reviewed_apache_2_0"
    print(json.dumps(dict(status, catalog="passed", funding_approved=False)))
    return 0
