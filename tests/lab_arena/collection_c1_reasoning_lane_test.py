"""C1 base draws run reasoning-off as the training lane with a ~10% reasoning-on matched control."""

from copy import deepcopy
import json
from types import SimpleNamespace

import pytest

from lab_arena import collection_experiment as xp
from lab_arena import collection_programs as v3
from lab_arena.collection_broker import REFERENCE_MODEL, REFERENCE_ROUTE
from lab_arena.collection_generation import REASONING_OFF_EFFORT
from lab_arena.collection_intake import GENERATOR_ROUTES
from lab_arena.collection_training_eligibility import (
    ANTHROPIC_OUTPUT,
    EXPORT_EXCLUSIONS,
    REASONING_CONTROL,
    REASONING_ON_OUTPUT,
    reasoning_extraction_exclusion,
    training_export_exclusion,
)
from scripts import c1_reasoning_lane_report as report
from scripts.collection_program_schedule import _arm_effort, _pack
from tests.lab_arena.collection_judge_test import PROMPT

CASE = {"scenario_id": "P10-s10000000"}


@pytest.mark.parametrize("model,family", [
    ("nvidia/nemotron-3.5-super-vl", "P9"),
    ("nvidia/nemotron-3.5-super-vl", "P10"),
    ("deepseek/deepseek-v4.1-flash-1017", "P7"),
])
def test_reviewed_low_pass_pairs_are_measurement_only_at_freeze(model, family):
    from lab_arena.collection_training_eligibility import row_training_exclusion
    program = v3.program("C1", family, "base")
    experiment = {"program": program, "reasoning_control": False, "reasoning_effort": "none"}
    row = dict(model=model, scenario_id=family+"-s10000002", tokens={"reasoning_tokens": 0},
               experiment=experiment, verified_complete=True, verified_task_pass=True)
    assert training_export_exclusion(row) == "c1_grade_floor"
    assert "c1_grade_floor" in EXPORT_EXCLUSIONS
    assert row_training_exclusion(row) is None
    assert training_export_exclusion(dict(row, verified_task_pass=False)) == "c1_grade_floor"
    assert training_export_exclusion(dict(row, model=v3.FAR)) is None
    assert training_export_exclusion(dict(row, tokens={"reasoning_tokens": 1})) == REASONING_ON_OUTPUT
    assert training_export_exclusion(dict(row, experiment=dict(experiment, reasoning_control=True))) == REASONING_CONTROL
    for collection, other, variant in (("C2", family, "brief"), ("C4", family, "base"), ("C1", "P8", "base")):
        replacement = dict(program, collection=collection, sandbox=other, variant=variant)
        assert training_export_exclusion(dict(row, scenario_id=other+"-s10000002",
                                               experiment=dict(experiment, program=replacement))) is None


def _c1(models=v3.TEACHERS):
    raw = _pack(v3.program("C1", "P10", "base"), [CASE], list(models), dict.fromkeys(models, 65_000))
    return xp.load_experiment(raw, PROMPT)


def test_grade_floor_preserves_raw_evidence_outside_training(tmp_path, monkeypatch):
    from zipfile import ZipFile
    from scripts import freeze_sales_sandbox as freeze
    from tests.lab_arena.sales_training_freeze_test import row

    model = "nvidia/nemotron-3.5-super-vl"
    runs = [row("under", model, 1, True), row("negative", model, 2, False),
            row("keep", v3.FAR, 1, True)]
    for run in runs:
        run["experiment"].update(reasoning_effort="none", reasoning_control=False)
    monkeypatch.setattr(freeze, "packs", lambda *_: ((run, None, "original") for run in runs))
    dest = tmp_path / "freeze"
    result = freeze.freeze(tmp_path, dest, snapshot="a" * 64)
    assert result["diagnostic_runs"] == {"c1_grade_floor": 2}
    assert result["training_eligible_runs"] == 1
    with ZipFile(dest / "sources.zip") as archive:
        for run in runs[:2]:
            assert json.loads(archive.read("diagnostics/runs/" + run["run_id"] + ".jsonl")) == run
        assert json.loads(archive.read("runs/keep.jsonl")) == runs[2]
    for arm in freeze.ARM_ORDER + freeze.SUBNET_ARM_ORDER:
        recipe = (dest / "arms" / (arm + ".jsonl")).read_text()
        assert '"under"' not in recipe and '"negative"' not in recipe


def test_the_control_share_is_a_reproducible_hash_of_batch_and_slot():
    batch = "pool-" + "a" * 64
    draws = [v3.reasoning_control_draw(batch, slot) for slot in range(20_000)]
    assert draws == [v3.reasoning_control_draw(batch, slot) for slot in range(20_000)]
    assert 0.09 < sum(draws) / len(draws) < 0.11
    # Pinned rule: first 32 bits of sha256("<batch_id>:<slot>") mod 10 == 0.
    from hashlib import sha256
    for slot in range(200):
        expected = int(sha256(f"{batch}:{slot}".encode()).hexdigest()[:8], 16) % 10 == 0
        assert v3.reasoning_control_draw(batch, slot) is expected
    for bad in ((batch, -1), (batch, True), (None, 1)):
        with pytest.raises(ValueError):
            v3.reasoning_control_draw(*bad)


def test_c1_base_off_capable_teachers_draw_off_except_the_control_share():
    spec = _c1()
    seen = {}
    for slot, (_, arm, _) in enumerate(spec.slots):
        effort, control = v3.draw_reasoning(spec.raw, arm, spec.batch_id, slot)
        assert arm["reasoning_effort"] == "low"  # The frozen manifest is unchanged.
        if arm["model"] in v3.REASONING_OFF_TEACHERS:
            assert control is v3.reasoning_control_draw(spec.batch_id, slot)
            assert effort == ("low" if control else REASONING_OFF_EFFORT)
        else:
            assert (effort, control) == ("low", None)
        seen.setdefault(arm["model"], set()).add(effort)
    assert seen[v3.MISTRAL_LARGE] == {"low"}
    assert all(REASONING_OFF_EFFORT in seen[m] for m in v3.REASONING_OFF_TEACHERS)


@pytest.mark.parametrize("control,sent", [(False, {"enabled": False}), (True, {"effort": "low", "exclude": False})])
def test_each_draw_records_and_sends_its_requested_effort(control, sent, monkeypatch):
    spec = _c1()
    monkeypatch.setattr(v3, "reasoning_control_draw", lambda batch, slot: control)
    slot = next(i for i, (_, arm, _) in enumerate(spec.slots) if arm["model"] == v3.CLOSE)
    case, arm, repeat = spec.slots[slot]
    meta = xp.experiment_metadata(spec, case, arm, repeat, slot=slot)
    frozen = xp.experiment_metadata(spec, case, arm, repeat)
    assert meta == dict(frozen, reasoning_effort="low" if control else "none", reasoning_control=control)
    # Exports accept the lane record and, for draws run before the lane, the frozen one.
    assert xp.slot_metadata(spec, slot) == (meta, frozen)
    seen = []

    def dispatch(request, body):
        seen.append(body["reasoning"])
        return {"id": request, "model": v3.CLOSE, "usage": {"completion_tokens": 5}}

    meter = xp.ExperimentMeter(SimpleNamespace(model_call=dispatch, versions={v3.CLOSE: "fixture"}), xp.draw_arm(arm, meta))
    meter.model_call("generate-1", {"model": v3.CLOSE, "max_tokens": 8192})
    assert seen == [sent]


def test_routes_that_cannot_turn_reasoning_off_and_other_collections_keep_the_frozen_effort():
    spec = _c1()
    arms = {arm["model"]: arm for arm in spec.raw["arms"]}
    assert not v3.c1_base_reasoning_lane(spec.raw, arms[v3.MISTRAL_LARGE])
    slot = next(i for i, (_, a, _) in enumerate(spec.slots) if a["model"] == v3.MISTRAL_LARGE)
    assert xp.slot_metadata(spec, slot) == (xp.experiment_metadata(spec, *spec.slots[slot]),)
    for model in ("anthropic/claude-fable-5.2", "~anthropic/claude-opus-5.5"):
        assert not v3.c1_base_reasoning_lane(spec.raw, dict(arms[v3.CLOSE], model=model))
    # Only C1 base standing draws: brief/review, corrections, effort measurements and
    # non-pool experiments are unchanged.
    for collection, variant, use in (("C2", "brief", "training"), ("C2", "review", "training"),
                                     ("C4", "base", "training"), ("C5", "base", "pass_rate_only"),
                                     ("C1", "base", "pass_rate_only")):
        other = dict(spec.raw, program=dict(spec.raw["program"], collection=collection, variant=variant, use=use))
        assert not any(v3.c1_base_reasoning_lane(other, a) for a in other["arms"])
    assert not v3.c1_base_reasoning_lane(dict(spec.raw, payment_rule=None), arms[v3.CLOSE])
    assert not v3.c1_base_reasoning_lane(spec.raw, dict(arms[v3.CLOSE], reasoning_effort="high"))
    # A route other than the reviewed one, or a map holding the Inkling Small/Flash pair, stays low.
    assert not v3.c1_base_reasoning_lane(dict(spec.raw, routes=dict(spec.raw["routes"], **{v3.CLOSE: "other/fp8"})),
                                         arms[v3.CLOSE])
    paired = dict(spec.raw, routes=dict(spec.raw["routes"], **{v3.INKLING_SMALL: "deepinfra/fp4"}))
    assert not v3.c1_base_reasoning_lane(paired, arms[v3.CLOSE])
    # DeepSeek V4 Pro is off on both of its reviewed routes.
    for route in (REFERENCE_ROUTE, GENERATOR_ROUTES[REFERENCE_MODEL].tag):
        raw = dict(spec.raw, routes=dict(spec.raw["routes"], **{REFERENCE_MODEL: route}))
        assert v3.c1_base_reasoning_lane(raw, arms[REFERENCE_MODEL])


def test_the_student_default_is_unchanged():
    assert _arm_effort("C3", v3.INKLING_STUDENT, [v3.INKLING_STUDENT]) == "low"
    assert v3.arm_efforts("C3", v3.INKLING_STUDENT, [v3.INKLING_STUDENT])[0] == "low"
    arm = {"model": v3.INKLING_STUDENT, "role": "student", "reasoning_effort": "low"}
    doc = {"payment_rule": "verified_actual_cost_v1",
           "program": {"collection": "C3", "variant": "base", "use": "training"},
           "routes": {v3.INKLING_STUDENT: "primeintellect/fp4"}}
    assert v3.draw_reasoning(doc, arm, "pool-" + "b" * 64, 0) == ("low", None)


@pytest.mark.parametrize("experiment,tokens,reason", [
    ({"reasoning_effort": "none", "reasoning_control": False}, 0, None),
    ({"reasoning_effort": "none", "reasoning_control": False}, 3, REASONING_ON_OUTPUT),
    ({"reasoning_effort": "low", "reasoning_control": True}, 0, REASONING_CONTROL),
    ({"reasoning_effort": "low", "reasoning_control": True}, 900, REASONING_CONTROL),
    ({"reasoning_effort": "low", "reasoning_control": "yes"}, 0, REASONING_CONTROL),
    ({"reasoning_effort": "low"}, 900, REASONING_ON_OUTPUT),
])
def test_control_draws_stay_evaluation_only_even_with_zero_reasoning_tokens(experiment, tokens, reason):
    row = {"run_id": "r", "scenario_id": "P10-s10000000", "model": v3.CLOSE,
           "tokens": {"reasoning_tokens": tokens}, "experiment": experiment}
    assert reasoning_extraction_exclusion(row) == reason
    assert training_export_exclusion(row) == reason
    assert REASONING_CONTROL in EXPORT_EXCLUSIONS
    assert reasoning_extraction_exclusion(dict(row, model="anthropic/claude-fable-5.2")) == ANTHROPIC_OUTPUT


def test_off_draws_and_their_controls_are_never_one_repeat_group():
    from lab_arena.collection_trajectories import trajectory_row
    from tests.lab_arena.collection_trajectory_export_test import examples

    def group(**experiment):
        kw = examples()
        kw["job"] = dict(kw["job"], batch_id="pool-" + "e" * 64)
        return trajectory_row(**kw, experiment={"arm": "expert-5", **experiment})["repeat_group_id"]

    off = group(reasoning_effort="none", reasoning_control=False)
    assert off == group(reasoning_effort="none", reasoning_control=False)
    assert off != group(reasoning_effort="low", reasoning_control=True)
    # Draws without the lane keep their existing repeat groups.
    assert group(reasoning_effort="low") == group(reasoning_effort="high")


def test_report_flags_a_teacher_more_than_ten_points_worse_off():
    batch, other = "pool-" + "c" * 64, "pool-" + "d" * 64
    draws = (
        [(v3.CLOSE, batch, "off", "accepted")] * 80 + [(v3.CLOSE, batch, "off", "rejected")] * 20
        + [(v3.CLOSE, batch, "on", "accepted")] * 19 + [(v3.CLOSE, batch, "on", "failed")]
        + [("moonshotai/kimi-k3.1-pro", batch, "off", "accepted")] * 9 + [("moonshotai/kimi-k3.1-pro", batch, "off", "rejected")]
        + [("moonshotai/kimi-k3.1-pro", batch, "on", "accepted")] * 9 + [("moonshotai/kimi-k3.1-pro", batch, "on", "rejected")]
        # An unmatched window (no control draws) is left out of the comparison.
        + [(v3.CLOSE, other, "off", "rejected")] * 50
    )
    out = report.gap_report(draws, min_control=20)["teachers"]
    # Too few control draws never flag a teacher.
    assert not report.gap_report(draws)["teachers"][v3.CLOSE]["return_to_evaluation_only"]
    assert out[v3.CLOSE]["off"] == {"accepted": 80, "terminal": 100, "rate": 0.8}
    assert out[v3.CLOSE]["on"] == {"accepted": 19, "terminal": 20, "rate": 0.95}
    assert out[v3.CLOSE]["gap_points"] == 15.0 and out[v3.CLOSE]["return_to_evaluation_only"]
    assert out[v3.CLOSE]["unmatched_windows"] == 1 and out[v3.CLOSE]["windows"] == 1
    kimi = out["moonshotai/kimi-k3.1-pro"]
    assert kimi["gap_points"] == 0.0 and not kimi["return_to_evaluation_only"]


def test_report_derives_each_jobs_lane_from_its_frozen_slot(tmp_path, monkeypatch):
    spec = _c1()
    (tmp_path / (spec.batch_id + ".json")).write_text(json.dumps(spec.raw))
    (tmp_path / "prompt.json").write_text(json.dumps(PROMPT))
    jobs = []
    for slot, (_, arm, _) in enumerate(spec.slots):
        jobs.append({"batch_id": spec.batch_id, "slot": slot, "model": arm["model"], "status": "accepted",
                     "created_at": "2026-12-13T00:00:00Z"})
    jobs.append(dict(jobs[0], slot=0, created_at="2026-12-01T00:00:00Z"))  # before the lane: ignored
    (tmp_path / "jobs.jsonl").write_text("\n".join(json.dumps(j) for j in jobs))
    specs = report.load_specs(tmp_path, PROMPT)
    draws = list(report.lane_draws(specs, jobs[:-1]))
    assert {d[0] for d in draws} == set(v3.REASONING_OFF_TEACHERS) & set(v3.TEACHERS)
    expected = {}
    for slot, (_, arm, _) in enumerate(spec.slots):
        if arm["model"] in v3.REASONING_OFF_TEACHERS:
            expected.setdefault(arm["model"], []).append("on" if v3.reasoning_control_draw(spec.batch_id, slot) else "off")
    observed = {}
    for teacher, batch, lane, _ in draws:
        assert batch == spec.batch_id
        observed.setdefault(teacher, []).append(lane)
    assert observed == expected
    bad = deepcopy(jobs[0])
    bad["model"] = "other/model"
    with pytest.raises(ValueError, match="model differs"):
        list(report.lane_draws(specs, [bad]))
    printed = []
    monkeypatch.setattr(report.json, "dump", lambda doc, *a, **k: printed.append(doc))
    assert report.main(["--specs", str(tmp_path), "--prompt", str(tmp_path / "prompt.json"),
                        "--since", "2026-12-12T00:00:00Z", "--jobs", str(tmp_path / "jobs.jsonl")]) == 0
    assert printed[0]["windows"] == 1 and printed[0]["threshold_points"] == 10.0


def test_report_separates_completed_job_acceptance_from_verified_task_pass(monkeypatch):
    spec = _c1()
    monkeypatch.setattr(v3, "reasoning_control_draw", lambda batch, slot: slot == on)
    slots = [i for i, (_, arm, _) in enumerate(spec.slots) if arm["model"] == v3.CLOSE]
    off, on = slots[:2]

    def job(slot, label):
        case, arm, repeat = spec.slots[slot]
        return {"batch_id": spec.batch_id, "slot": slot, "model": arm["model"], "status": "accepted",
                "scenario_id": case["scenario_id"], "training_status": label, "artifact_sha256": "sha256:" + "a" * 64,
                "experiment": xp.experiment_metadata(spec, case, arm, repeat, slot)}

    jobs = [job(off, "code_rejected"), job(on, "accepted")]
    specs = {spec.batch_id: spec}
    original = report.gap_report(report.lane_draws(specs, jobs))["teachers"][v3.CLOSE]
    assert original["off"]["rate"] == original["on"]["rate"] == 1
    q = report.task_quality_report(specs, jobs)[v3.CLOSE]
    assert q["matched_cells"] == 1 and q["gap_points"] == 100
    assert q["off"] == {"passed": 0, "graded": 1, "mean_cell_pass_rate": 0}
    assert q["on"] == {"passed": 1, "graded": 1, "mean_cell_pass_rate": 1}
    assert q["lane_provenance"] == {"recorded": 2}
    assert q["families"]["P10"] == {"off_graded": 1, "off_passed": 0,
                                    "meets_grade_floor": False, "evaluation_only": False}

    # Count every native grade once, including cells without an on-lane counterpart.
    only_off = [job(off, "code_rejected") for _ in range(4)] + [job(off, "accepted")]
    floor = report.task_quality_report(specs, only_off)[v3.CLOSE]["families"]["P10"]
    assert floor["off_graded"] == 5 and floor["off_passed"] == 1 and floor["meets_grade_floor"]
    assert report.task_quality_report(specs, [job(on, "accepted")])[v3.CLOSE]["families"] == {}

    # The same batch and teacher cannot establish a comparison across different seeds.
    other_case = {"scenario_id": "P10-s10000001"}
    raw = _pack(v3.program("C1", "P10", "base"), [CASE, other_case], list(v3.TEACHERS),
                dict.fromkeys(v3.TEACHERS, 65_000))
    other = xp.load_experiment(raw, PROMPT)
    off, on = (next(i for i, (case, arm, _) in enumerate(other.slots) if case == wanted and arm["model"] == v3.CLOSE)
               for wanted in (CASE, other_case))
    jobs = [{"batch_id": other.batch_id, "slot": slot, "model": v3.CLOSE, "status": "accepted",
             "training_status": "accepted", "artifact_sha256": "sha256:" + "b" * 64} for slot in (off, on)]
    q = report.task_quality_report({other.batch_id: other}, jobs)[v3.CLOSE]
    assert q["matched_cells"] == 0 and q["unmatched_cells"] == 2 and q["gap_points"] is None
    assert q["off"]["mean_cell_pass_rate"] is None and q["on"]["graded"] == 0
    assert q["lane_provenance"] == {"assigned_from_slot": 2}


def test_task_quality_excludes_ungraded_historical_and_mismatched_evidence(monkeypatch):
    spec = _c1()
    monkeypatch.setattr(v3, "reasoning_control_draw", lambda batch, slot: False)
    slot = next(i for i, (_, a, _) in enumerate(spec.slots) if a["model"] == v3.CLOSE)
    case, arm, repeat = spec.slots[slot]
    old = {"batch_id": spec.batch_id, "slot": slot, "model": v3.CLOSE, "status": "accepted"}
    graded = dict(old, training_status="accepted", artifact_sha256="sha256:" + "e" * 64)
    jobs = [old, dict(graded, status="failed"), dict(graded, artifact_sha256=None),
            dict(graded, experiment=xp.experiment_metadata(spec, case, arm, repeat)),
            dict(graded, scenario_id="P10-s10000001")]
    q = report.task_quality_report({spec.batch_id: spec}, jobs)[v3.CLOSE]
    assert q["excluded"] == {"no_native_grade": 2, "no_original_artifact": 1, "unconfirmed_experiment": 1,
                             "scenario_mismatch": 1}
    assert q["matched_cells"] == 0 and q["gap_points"] is None


def test_task_quality_weights_shared_cases_equally_when_repeats_differ(monkeypatch):
    cases = [CASE, {"scenario_id": "P10-s10000001"}]
    raw = _pack(v3.program("C1", "P10", "base"), cases, list(v3.TEACHERS), dict.fromkeys(v3.TEACHERS, 65_000))
    spec = xp.load_experiment(raw, PROMPT)
    jobs, controls = [], set()
    for case in cases:
        slots = [i for i, (s, arm, _) in enumerate(spec.slots) if s == case and arm["model"] == v3.CLOSE]
        controls.add(slots[-1])
        # Two failed off draws in the first cell, one passing off draw in the second.
        for slot in ([slots[0], slots[1], slots[-1]] if case == CASE else [slots[0], slots[-1]]):
            passed = slot in controls or case != CASE
            jobs.append({"batch_id": spec.batch_id, "slot": slot, "model": v3.CLOSE, "status": "accepted",
                         "training_status": "accepted" if passed else "code_rejected",
                         "artifact_sha256": "sha256:" + "c" * 64})
    monkeypatch.setattr(v3, "reasoning_control_draw", lambda batch, slot: slot in controls)
    q = report.task_quality_report({spec.batch_id: spec}, jobs)[v3.CLOSE]
    assert q["matched_cells"] == 2
    assert q["off"] == {"passed": 1, "graded": 3, "mean_cell_pass_rate": 0.5}
    assert q["gap_points"] == 50.0
