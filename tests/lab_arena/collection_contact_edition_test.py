"""The collection revision selects the same prospective desk in execution and native replay."""
from copy import deepcopy
import json
import os
from zipfile import ZipFile

import pytest

from lab_arena import collection_experiment as experiment, collection_programs as programs
from lab_arena.collection_experiment_export import write_dataset
from lab_arena.collection_workflow import build_scenario, workflow_sources
from scripts.collection_program_schedule import _pack
from scripts.collection_review import write_new
from tests.lab_arena.collection_judge_test import PROMPT
from tests.lab_arena.collection_pool_worker_test import pool_fixture, simulation


FEEDBACK_REV = "0e20366f4f447186310aead9d8f8acc7fd9948ef"


@pytest.mark.parametrize("pool_fixture", ["external-builder"], indirect=True)
@pytest.mark.parametrize("family", ["P9", "P10"])
def test_opted_in_contact_source_is_consistent_in_run_branch_and_export(pool_fixture, family, monkeypatch, tmp_path):
    env = pool_fixture
    env.assignment_rate = 15000
    old = programs.sandbox(family)
    versions = deepcopy(programs._builtins())
    entry = {**old, "builder": FEEDBACK_REV}
    versions[family][programs._hash(entry)] = entry
    monkeypatch.setattr(programs, "_builtins", lambda: versions)
    args = (os.environ["COLLECTION_TEST_AGENT_REPO"], os.environ["COLLECTION_TEST_POET_REPO"])
    case = f"{family}-s20000007"
    for rev, enabled in ((old["builder"], False), (FEEDBACK_REV, True)):
        with workflow_sources(*args, corrections=True, builder_revision=rev) as (_, builders):
            task = build_scenario(builders, case)
            expected = builders.perfect(task)
            first = expected["calls"][-1]
            worlds = (builders.world(task), builders.branch.tr.world(task))
            for world in worlds:
                for name, op in expected["calls"][:-1]:
                    world.call(name, op)
                assert "error" not in json.loads(world.call(*first))
                repeat = json.loads(world.call(*first))
                assert "error" in repeat
                assert ("final answer" in repeat["error"]) is enabled
            assert worlds[0].s == worlds[1].s
            assert builders.tools_of(task)[-1] == worlds[0].schemas()[0]
            if enabled:
                other_task = builders.build("P8", 20_000_007)
                assert type(builders.world(other_task)) is builders.sandbox_v3.World
                assert type(builders.branch.tr.world(other_task)) is builders.sandbox_v3.World
                assert programs._hash(builders.world(task).schemas()) != programs._hash(
                    builders.sandbox_v3.World(task).schemas()
                )
                split = programs.producer_partition(builders, family, task["seed"])
                assert programs._hash(split) == entry["partition"]
                write_new(env.inputs / (entry["partition"][7:] + ".json"), split)
                calls = [*expected["calls"], expected["answer"]]
                partial = list(calls)
                partial[-2] = (first[0], {"op": "commit", "plan": first[1]["plan"][:1]})
    with workflow_sources(*args, corrections=True, builder_revision=FEEDBACK_REV) as env.sources:
        raw = _pack(programs.program("C2", family, "brief"), [{"scenario_id": case}],
                    programs.TEACHERS, dict.fromkeys(programs.TEACHERS, 100000))
        spec = simulation(env, raw, [calls, partial])
        job, negative = env.jobs
        failed_grade = experiment.pool_verified_result(env.objects, negative, spec)[1]
        assert failed_grade["task_pass"] is False and failed_grade["complete_verified"]
        assert negative["price_microusd"] == failed_grade["earned_target_microusd"] > 0
        verifier = experiment.pool_verified_result(env.objects, job, spec)[1]
        assert verifier["task_pass"] and verifier["earned_target_microusd"] == job["price_microusd"]
        out = tmp_path / "dataset.zip"
        stats = write_dataset(spec, env.db, env.objects, out, full_trajectories=True, prompt=PROMPT)
        assert stats["trajectory_rows"] == 2
        with ZipFile(out) as archive:
            row = json.loads(archive.read("trajectories/" + job["job_id"] + ".jsonl"))
            dropped = json.loads(archive.read("trajectories/" + negative["job_id"] + ".jsonl"))
        assert dropped["verified_task_pass"] is False and dropped["label_turns"]
        assert row["verified_task_pass"] and row["label_turns"]
        assert any("The submitted plan is locked" in str(m.get("content", ""))
                   for m in row["messages"] if m["role"] == "tool")
