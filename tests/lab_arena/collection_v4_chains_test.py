"""Exercise the deployed grader and export path against Poet-9B's immutable V4 source."""

from copy import deepcopy
import json
import os
from pathlib import Path
from zipfile import ZipFile

import pytest

from lab_arena import collection_programs as programs, collection_experiment as experiment
from lab_arena.collection_experiment_export import write_dataset
from lab_arena.collection_pool_source import funded_source
from lab_arena.collection_quality import admit_built_split
from lab_arena.collection_workflow import build_scenario, workflow_sources
from scripts.collection_program_schedule import _pack
from scripts.collection_review import write_new
from tests.lab_arena.collection_pool_worker_test import pool_fixture, simulation
from tests.lab_arena.collection_judge_test import PROMPT

# Poet-9B #34 introduced these producers. This fixture represents signed test
# admissions only; the production registry must independently satisfy all gates.
POET_V4 = "da776821321a823a5ddf99f1a5984246d6b0aad4"
PARTITIONS = {
    "P12": "bba450cc105ff074883eeacbfae290fa527b0e42804734ad0db9d892322b62b9",
    "P13": "230946c713b11dbe5f4aeb829054b14fc126e1bccb922a4fd44a55e5314a4133",
    "P14": "9203b1dd2de77b3d55a6c1978c5f93e8569dafc0d7a03f0217c5c218e9ca8604",
    "P15": "c2e844f3ba3e8f4eda5650bf5bdf546234ba591ad63a9d901058f80fe44ca1c7",
}


@pytest.mark.parametrize("pool_fixture", ["external-builder"], indirect=True)
@pytest.mark.parametrize("family", PARTITIONS)
def test_native_chain_run_recovery_and_freeze_input(pool_fixture, family, monkeypatch, tmp_path):
    env = pool_fixture
    env.assignment_rate = 15000
    original = deepcopy(programs._builtins())
    entry = dict(programs.sandbox("P9"), family=family, grader="chain", patterns=36,
                 builder=POET_V4, partition="sha256:" + PARTITIONS[family])
    original[family] = {programs._hash(entry): entry}
    monkeypatch.setattr(programs, "_builtins", lambda: original)
    with workflow_sources(os.environ["COLLECTION_TEST_AGENT_REPO"], os.environ["COLLECTION_TEST_POET_REPO"],
                          corrections=True, builder_revision=POET_V4) as env.sources:
        b = env.sources[1]
        split = programs.producer_partition(b, family, programs.BAND)
        assert programs._hash(split) == entry["partition"]
        write_new(env.inputs / (PARTITIONS[family] + ".json"), split)
        for band in (1, 2, 3):
            task = build_scenario(b, f"{family}-s{band * programs.BAND + 7}")
            assert admit_built_split(b, task, None, split)["template_id"] == family
            assert b.grade(task, b.play(task, b.perfect(task)))["score"] == 1
        for seed in (40_000_007, 91_000_000):
            with pytest.raises((ValueError, RuntimeError)):
                build_scenario(b, f"{family}-s{seed}")
            with pytest.raises((ValueError, RuntimeError)):
                programs.producer_partition(b, family, seed)
        case = f"{family}-s10000007"
        ref = b.perfect(build_scenario(b, case))
        calls = ref["calls"]
        good = [*calls, ref["answer"]]
        # A wrong final reply after a fully correct last commit must branch at
        # the terminal reply, never at the correct plan.
        bad = [*calls, "wrong receipt"]
        raw = _pack(programs.program("C1", family, "base"), [{"scenario_id": case}],
                    programs.TEACHERS, dict.fromkeys(programs.TEACHERS, 100000))
        stage_turn = next(i for i, (_, args) in enumerate(calls) if args["op"] == "checkpoint")
        bad_stage = deepcopy(calls[:stage_turn + 1])
        bad_stage[-1][1]["outcome"] = "incorrect"
        spec = simulation(env, raw, [good, bad, [*bad_stage, "stopped"]])
        assert [experiment.pool_verified_result(env.objects, j, spec)[1]["task_pass"] for j in env.jobs] == [True, False, False]
        for job in env.jobs:
            proof = experiment.pool_verified_result(env.objects, job, spec)[1]
            assert job["price_microusd"] == proof["earned_target_microusd"] == (3 * proof["cost_microusd"] + 1) // 2
        failure = funded_source(env.db, env.objects, spec.batch_id, env.jobs[1]["job_id"], PROMPT)
        assert failure["failure"]["reason"] == "incorrect_terminal_decision"
        assert failure["rejected"]["content"] == "wrong receipt"
        failed_stage = funded_source(env.db, env.objects, spec.batch_id, env.jobs[2]["job_id"], PROMPT)
        assert failed_stage["failure"]["reason"] == "incorrect_irreversible_plan"
        assert failed_stage["branch_turn"] == stage_turn
        out = tmp_path / "data.zip"
        stats = write_dataset(spec, env.db, env.objects, out, full_trajectories=True, prompt=PROMPT)
        assert stats["trajectory_rows"] == 3
        with ZipFile(out) as z:
            for j, passed in zip(env.jobs, (True, False, False), strict=True):
                row = json.loads(z.read("trajectories/" + j["job_id"] + ".jsonl"))
                assert row["verified_task_pass"] is passed and row["messages"] and row["label_turns"]
