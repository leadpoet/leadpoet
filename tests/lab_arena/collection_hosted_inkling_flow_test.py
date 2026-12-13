"""Exercise the funded hosted student, frozen correction and training export together."""
from copy import deepcopy
import json
from zipfile import ZipFile

import pytest

from lab_arena import collection_experiment as xp, collection_programs as programs
from lab_arena.collection_experiment_export import write_dataset
from scripts import collection_program_schedule as schedule, freeze_sales_sandbox as freeze
from scripts.collection_export_snapshots import observe
from scripts.collection_review import write_new
from tests.lab_arena.collection_hosted_inkling_c3_test import _hosted_inkling_row
from tests.lab_arena.collection_judge_test import PROMPT
from tests.lab_arena.collection_pool_worker_test import pool_fixture, simulation
from tests.lab_arena.collection_sales_evidence_test import OriginalReply


@pytest.mark.parametrize("route,revision", [
    (None, "thinkingmachines/inkling-2-mini-20261120"),
    ("primeintellect/fp4", programs.INKLING_STUDENT_REVISION),
])
def test_hosted_student_requires_matching_route_and_revision(route, revision):
    row = _hosted_inkling_row("student", 1, True)
    row.update(provider_route=route, model_revision=revision)
    with pytest.raises(ValueError, match="student"):
        freeze.observation(row, 256)


@pytest.mark.parametrize("pool_fixture", ["v3"], indirect=True)
def test_funded_hosted_failure_rescue_and_freeze(pool_fixture, tmp_path, monkeypatch):
    env = pool_fixture
    env.assignment_rate = 15_000
    pilot = tmp_path / "pilot"
    offers = pilot / "paid/offers"
    offers.mkdir(parents=True, mode=0o700)
    exports = tmp_path / "exports"
    monkeypatch.setenv("LAB_ARENA_COLLECTION_EXPORT_DIRECTORY", str(exports))
    seed = programs.BAND
    sid = f"P9-s{seed}"
    raw = schedule._pack(programs.program("C3", "P9", "base"),
        [{"scenario_id": sid}], (programs.INKLING_STUDENT,), {programs.INKLING_STUDENT: 15_000})
    spec = xp.load_experiment(raw, PROMPT)
    write_new(offers / (spec.batch_id + ".json"), raw)
    write_new(pilot / "prompt.json", PROMPT)
    producer = env.sources[1]
    reference = producer.perfect(producer.build("P9", seed))
    good = list(reference["calls"]) + [reference["answer"]]
    bad = deepcopy(good)
    for item in bad[-2][1]["plan"]:
        item["disposition"] = "release"
    simulation(env, raw, [bad, *([good] * 7)])
    monkeypatch.setattr("scripts.collection_export_snapshots._reader_tree", lambda: "same-reader")
    last = env.jobs[-1]["job_id"]
    env.grants[last]["unresolved"] = 1
    first = observe(pilot, exports, env.db, env.objects)
    assert first["released"] == 7 and first["pending"] == 1
    env.grants[last]["unresolved"] = 0
    native_replays = []
    replay = xp.pool_verified_result

    def count_replay(objects, job, spec):
        native_replays.append(job["job_id"])
        return replay(objects, job, spec)

    with monkeypatch.context() as counted:
        counted.setattr(xp, "pool_verified_result", count_replay)
        status = observe(pilot, exports, env.db, env.objects, first)
    # A cached student row can predate the sampling marker. Recheck every
    # authenticated student manifest, including the seven already released.
    assert sorted(native_replays) == sorted(job["job_id"] for job in env.jobs)
    assert status["released"] == 8 and not status["held"]
    index = json.loads((exports / "snapshots" / (status["snapshot"] + ".json")).read_bytes())
    archive = exports / spec.batch_id / index["offers"][spec.batch_id][sid]["file"]
    fresh = tmp_path / "fresh-student.zip"
    write_dataset(spec, env.db, env.objects, fresh, full_trajectories=True, publish=False,
                  only_jobs={j["job_id"] for j in env.jobs}, prompt=PROMPT)
    with ZipFile(archive) as reused, ZipFile(fresh) as original:
        assert reused.namelist() == original.namelist()
        assert all(reused.read(n) == original.read(n) for n in original.namelist())
    kw = dict(directory=offers, inputs=env.inputs, exports=exports, prompt=PROMPT,
              database=env.db, objects=env.objects, max_cases=10)
    assert schedule.stage_followups(**kw) == []
    result = schedule.stage_followups(**kw, include_c3=True, c4_teacher_cap_microusd=55_000)
    [child] = [batch for group in result for batch in group["staged"]]
    correction = json.loads((offers / (child["batch"] + ".json")).read_bytes())
    assert {a["model"]: a["budget_microusd"] for a in correction["arms"]} == {
        programs.CLOSE: 55_000, programs.FAR: 55_000}
    assert schedule.stage_followups(**kw, include_c3=True) == []
    # Only replies with explicit zero reasoning usage can supply a training target.
    monkeypatch.setattr(OriginalReply, "reasoning_off", True)
    simulation(env, correction, [good[-2:]] * 4)
    status = observe(pilot, exports, env.db, env.objects, status)
    assert status["released"] == 12 and not status["held"]
    for job in env.jobs:
        assert job["status"] == "accepted"
        assert job["price_microusd"] == (env.grants[job["job_id"]]["miner_cost_microusd"] * 3 + 1) // 2
    bundle = tmp_path / "frozen"
    manifest = freeze.freeze(exports, bundle, snapshot=status["snapshot"],
                             student_model=programs.INKLING_STUDENT)
    assert manifest["source_counts"]["hosted_quantized_student"] == 8
    assert manifest["arm_counts"]["A8"]["examples"] == 4
    assert manifest["subnet_arm_counts"]["S2"]["examples"] == 4
    for arm in ("A1", "A2", "A3", "A10", "A12", "A13", "A14"):
        assert manifest["arm_counts"][arm]["examples"] == 0
    assert manifest["subnet_arm_counts"]["S3"]["examples"] == 0
    out = tmp_path / "s1.jsonl"
    freeze.materialize(bundle, "S1", out)
    for line in out.read_text().splitlines():
        example = json.loads(line)
        assert example["label_turns"] and example["messages"][-1]["role"] == "assistant"
        assistant = [i for i, msg in enumerate(example["messages"]) if msg["role"] == "assistant"]
        assert set(assistant[:-2]) <= set(example["no_loss_turns"])
        assert set(example["label_turns"]) - set(example["no_loss_turns"]) == set(assistant[-2:])
    index = json.loads((exports / "snapshots" / (status["snapshot"] + ".json")).read_bytes())
    with ZipFile(exports / spec.batch_id / index["offers"][spec.batch_id][sid]["file"]) as z:
        assert not any(name == "preferences.jsonl" for name in z.namelist())
        assert len([name for name in z.namelist() if name.startswith("trajectories/")]) == 8


def test_fp4_preference_needs_a_distinct_teacher_action_and_source(tmp_path, monkeypatch):
    from tests.lab_arena.sales_training_freeze_test import row

    failed = _hosted_inkling_row("failed", 1, False)
    teacher = row("teacher", programs.FAR, 1, True)
    failed["messages"][2] = dict(teacher["messages"][2], reasoning="Different reasoning only")
    node = row("node", programs.QWEN_STUDENT, 1, False, student=True)
    node["messages"][2]["content"] = "different"
    monkeypatch.setattr(freeze, "packs", lambda *_: iter(
        (r, None, "archive") for r in (failed, teacher)))
    ink = freeze.freeze(tmp_path, tmp_path / "ink", snapshot="1" * 64,
                        student_model=programs.INKLING_STUDENT)
    assert ink["arm_counts"]["A4"]["examples"] == 0
    assert ink["subnet_arm_counts"]["S2"]["examples"] == 0
    # Enabling hosted failure mining must preserve existing bf16 arm selection.
    qwen = freeze.freeze(tmp_path, tmp_path / "qwen", snapshot="1" * 64, node_rows=[(node, "signed")],
                         student_model=programs.QWEN_STUDENT)
    assert qwen["arm_counts"]["A4"]["examples"] == 1
    assert qwen["subnet_arm_counts"]["S2"]["examples"] == 0
