"""Read-only: per-teacher acceptance gap between reasoning-off and reasoning-on C1 base draws.

    python -m scripts.c1_reasoning_lane_report --specs DIR --prompt PROMPT.json \\
        --since 2026-12-12T18:00:00Z (--dsn-env COLLECTION_READ_DSN | --jobs JOBS.jsonl)

DIR holds the frozen standing manifests (``pool-<sha256>.json``). Each job's requested
effort is re-derived from its (batch_id, slot) with ``collection_programs.draw_reasoning``,
the same rule the worker used. ``--since`` must be after the last pre-lane worker exited
on the deploy that started the lane: draws created earlier ran the frozen "low" effort
for every slot.

Only windows where a teacher has both off and on draws are compared, so the control is
matched. Acceptance is accepted / (accepted + rejected + failed); running jobs are left
out. The historical per-teacher threshold flag is diagnostic. For refill decisions use
task_quality[teacher].families, which counts every native off grade for the Dec 13
20% floor. A partial window cannot itself change training policy. Nothing is written to the database.

The separate task_quality section counts accepted jobs with an original artifact and a native
training_status of accepted (pass) or code_rejected (fail). Each matched (batch, scenario, arm)
contributes equally to each teacher's two rates. Unmatched cells and missing grades supply no
pass rate. Lane provenance is derived from the frozen slot unless a supplied JSON job includes its
completed artifact's experiment metadata, which must agree. Status-only JSON retains the original
acceptance report. Task quality never changes the acceptance flag.
"""
import argparse
from collections import Counter, defaultdict
from contextlib import closing
from datetime import datetime
import json
import os
from pathlib import Path
import re
import sys

from lab_arena.collection_programs import draw_reasoning
from lab_arena.collection_generation import REASONING_OFF_EFFORT
from lab_arena.collection_training_eligibility import C1_EVALUATION_ONLY

THRESHOLD_POINTS = 10.0
# With a ~10% control, a teacher needs this many terminal reasoning-on draws before a gap counts.
MIN_CONTROL_DRAWS = 30
TERMINAL = ("accepted", "rejected", "failed")
BATCH = re.compile(r"pool-[0-9a-f]{64}")
QUERY = """
    select j.batch_id, j.slot, j.model, j.status, j.scenario_id,
           j.quality->>'training_status' as training_status, j.artifact_sha256
      from public.collection_jobs j
     where j.batch_id = any(%s) and j.mode = 'live' and j.network = 'finney' and j.netuid = 71
       and j.created_at >= %s and j.status = any(%s)
"""


def _assignments(specs, jobs):
    """Resolve terminal jobs to their reviewed teacher, scenario, arm and assigned effort."""
    for job in jobs:
        spec = specs.get(job["batch_id"])
        if spec is None or job["status"] not in TERMINAL:
            continue
        slot = job["slot"]
        if type(slot) is not int or not 0 <= slot < len(spec.slots):
            raise ValueError("job slot outside its frozen experiment")
        case, arm, repeat = spec.slots[slot]
        if job["model"] != arm["model"]:
            raise ValueError("job model differs from its frozen slot")
        effort, control = draw_reasoning(spec.raw, arm, spec.batch_id, slot)
        if control is None:
            continue
        yield job, spec, case["scenario_id"], arm["id"], repeat, effort, control


def lane_draws(specs, jobs):
    """Yield the original technical-acceptance inputs."""
    for job, spec, _, _, _, effort, _ in _assignments(specs, jobs):
        yield job["model"], spec.batch_id, ("off" if effort == REASONING_OFF_EFFORT else "on"), job["status"]


def gap_report(draws, threshold=THRESHOLD_POINTS, min_control=MIN_CONTROL_DRAWS):
    """Pool each teacher's draws over the windows that have both lanes and compare acceptance."""
    cells = defaultdict(lambda: {"off": [0, 0], "on": [0, 0]})
    for teacher, batch, lane, status in draws:
        cell = cells[teacher, batch][lane]
        cell[0] += status == "accepted"
        cell[1] += 1
    teachers = {}
    for (teacher, _), lanes in sorted(cells.items()):
        out = teachers.setdefault(teacher, {"windows": 0, "unmatched_windows": 0,
                                            "off": {"accepted": 0, "terminal": 0},
                                            "on": {"accepted": 0, "terminal": 0}})
        if not (lanes["off"][1] and lanes["on"][1]):
            out["unmatched_windows"] += 1
            continue
        out["windows"] += 1
        for lane in ("off", "on"):
            out[lane]["accepted"] += lanes[lane][0]
            out[lane]["terminal"] += lanes[lane][1]
    for out in teachers.values():
        for lane in ("off", "on"):
            n = out[lane]["terminal"]
            out[lane]["rate"] = round(out[lane]["accepted"] / n, 4) if n else None
        off, on = out["off"]["rate"], out["on"]["rate"]
        out["gap_points"] = None if off is None or on is None else round((on - off) * 100, 2)
        out["enough_control_draws"] = out["on"]["terminal"] >= min_control
        out["return_to_evaluation_only"] = (
            out["enough_control_draws"] and out["gap_points"] is not None and out["gap_points"] > threshold
        )
    return {"threshold_points": threshold, "min_control_draws": min_control, "acceptance": "accepted / (accepted + rejected + failed)",
            "teachers": teachers}


def task_quality_report(specs, jobs):
    """Compare native passes only where both lanes have grades on the same frozen case and arm."""
    teachers = {}
    cells = defaultdict(lambda: {"off": [], "on": []})
    for job, spec, scenario, arm, repeat, effort, control in _assignments(specs, jobs):
        model = job["model"]
        out = teachers.setdefault(model, {
            "families": {},
            "matched_cells": 0, "unmatched_cells": 0, "excluded": Counter(), "lane_provenance": Counter(),
            **{lane: {"passed": 0, "graded": 0, "mean_cell_pass_rate": 0.0} for lane in ("off", "on")},
        })
        grade = job.get("training_status")
        if job["status"] != "accepted" or grade not in ("accepted", "code_rejected"):
            out["excluded"]["no_native_grade"] += 1
            continue
        artifact = job.get("artifact_sha256")
        if not isinstance(artifact, str) or not re.fullmatch(r"sha256:[0-9a-f]{64}", artifact):
            out["excluded"]["no_original_artifact"] += 1
            continue
        if job.get("scenario_id", scenario) != scenario:
            out["excluded"]["scenario_mismatch"] += 1
            continue
        provenance = "assigned_from_slot"
        if "experiment" in job:
            recorded = job["experiment"]
            expected = {"arm": arm, "repeat": repeat, "settings_sha256": spec.settings_hash, "reasoning_effort": effort}
            if (not isinstance(recorded, dict) or recorded.get("reasoning_control") is not control
                    or any(recorded.get(k) != v for k, v in expected.items())):
                out["excluded"]["unconfirmed_experiment"] += 1
                continue
            provenance = "recorded"
        out["lane_provenance"][provenance] += 1
        if not control:
            family = spec.raw["program"]["sandbox"]
            counts = out["families"].setdefault(family, {
                "off_graded": 0, "off_passed": 0, "evaluation_only": (model, family) in C1_EVALUATION_ONLY,
            })
            counts["off_graded"] += 1
            counts["off_passed"] += int(grade == "accepted")
            counts["meets_grade_floor"] = 5 * counts["off_passed"] >= counts["off_graded"]
        lane = "on" if control else "off"
        cells[model, spec.batch_id, scenario, arm][lane].append(grade == "accepted")

    for (model, _, _, _), lanes in cells.items():
        out = teachers[model]
        if not all(lanes.values()):
            out["unmatched_cells"] += 1
            continue
        out["matched_cells"] += 1
        for lane, grades in lanes.items():
            passed = sum(grades)
            out[lane]["passed"] += passed
            out[lane]["graded"] += len(grades)
            out[lane]["mean_cell_pass_rate"] += passed / len(grades)

    for out in teachers.values():
        count = out["matched_cells"]
        rates = {}
        for lane in ("off", "on"):
            rates[lane] = out[lane]["mean_cell_pass_rate"] / count if count else None
            out[lane]["mean_cell_pass_rate"] = round(rates[lane], 4) if count else None
        out["gap_points"] = round(100 * (rates["on"] - rates["off"]), 2) if count else None
    return teachers


def load_specs(directory, prompt):
    from lab_arena.collection_experiment import load_experiment

    specs = {}
    for path in sorted(Path(directory).glob("pool-*.json")):
        if not BATCH.fullmatch(path.stem):
            continue
        raw = json.loads(path.read_text(encoding="utf-8"))
        program = raw.get("program") or {}
        if (program.get("collection"), program.get("variant")) != ("C1", "base"):
            continue
        spec = load_experiment(raw, prompt, for_archive=True)
        if spec.batch_id != path.stem:
            raise ValueError(f"{path.name} is not the frozen manifest of its batch")
        specs[spec.batch_id] = spec
    return specs


def read_jobs(dsn, batches, since):
    import psycopg2

    with closing(psycopg2.connect(dsn, connect_timeout=10, application_name="c1_reasoning_lane_report")) as conn:
        conn.set_session(readonly=True)
        with conn, conn.cursor() as cur:
            cur.execute("set local statement_timeout = '30s'")
            cur.execute(QUERY, (sorted(batches), since, list(TERMINAL)))
            return [dict(zip(("batch_id", "slot", "model", "status", "scenario_id", "training_status", "artifact_sha256"), row)) for row in cur.fetchall()]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--specs", type=Path, required=True)
    parser.add_argument("--prompt", type=Path, required=True)
    parser.add_argument("--since", required=True, help="ISO time at or after the lane's worker deploy")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--dsn-env", help="Environment variable holding a read-only database DSN")
    source.add_argument("--jobs", type=Path, help="JSON lines of {batch_id, slot, model, status, created_at}")
    parser.add_argument("--threshold", type=float, default=THRESHOLD_POINTS)
    parser.add_argument("--min-control-draws", type=int, default=MIN_CONTROL_DRAWS)
    args = parser.parse_args(argv)
    since = datetime.fromisoformat(args.since.replace("Z", "+00:00"))
    if since.tzinfo is None:
        parser.error("--since needs a time zone")
    specs = load_specs(args.specs, json.loads(args.prompt.read_text(encoding="utf-8")))
    if args.jobs:
        jobs = [json.loads(line) for line in args.jobs.read_text(encoding="utf-8").splitlines() if line.strip()]
        jobs = [j for j in jobs if datetime.fromisoformat(j["created_at"].replace("Z", "+00:00")) >= since]
    else:
        dsn = os.environ.get(args.dsn_env)
        if not dsn:
            parser.error(f"{args.dsn_env} is not set")
        jobs = read_jobs(dsn, specs, since)
    report = gap_report(lane_draws(specs, jobs), args.threshold, args.min_control_draws)
    report["task_quality"] = task_quality_report(specs, jobs)
    report.update(since=since.isoformat(), windows=len(specs))
    json.dump(report, sys.stdout, indent=2, sort_keys=True)
    print()
    return 0


if __name__ == "__main__":
    sys.exit(main())
