"""Exercise the pinned native verifier, not a substitute model verdict."""

from copy import deepcopy
import json
from uuid import uuid5
from zipfile import ZipFile

from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
import pytest

from lab_arena import collection_experiment as xp, collection_programs as programs
from lab_arena.collection_experiment_export import write_dataset
from lab_arena.collection_node_runs import (
    RESTATEMENTS, restatement_verifier, verified_restatements,
)
from scripts.collection_program_schedule import _pack
from scripts.prepare_collection_experiment import sign, store_private_json
from tests.lab_arena.collection_judge_test import PROMPT
from tests.lab_arena.collection_pool_worker_test import pool_fixture, simulation


@pytest.mark.parametrize("pool_fixture", ["v3"], indirect=True)
@pytest.mark.parametrize("model,revision", [
    ("Qwen/Qwen3.5-4B", programs.QWEN_STUDENT_REVISION),
    ("thinkingmachines/inkling-2-mini", programs.INKLING_STUDENT_REVISION),
])
def test_pinned_restatement_verifier_accepts_each_approved_student(
    pool_fixture, tmp_path, model, revision,
):
    env = pool_fixture
    producer = env.sources[1]
    case = "P9-s10000000"
    raw = _pack(programs.program("C1", "P9", "base"), [{"scenario_id": case}],
                programs.TEACHERS, dict.fromkeys(programs.TEACHERS, 100000))
    reference = producer.perfect(producer.build("P9", programs.BAND))
    spec = simulation(env, raw, [list(reference["calls"]) + [reference["answer"]]])
    archive = tmp_path / "teacher.zip"
    write_dataset(spec, env.db, env.objects, archive, full_trajectories=True, prompt=PROMPT)
    with ZipFile(archive) as z:
        teacher = json.loads(z.read("trajectories/" + env.jobs[0]["job_id"] + ".jsonl"))
    native = restatement_verifier(producer)
    at = teacher["label_turns"][0]
    source = native._teacher_state(teacher, at)
    key = Ed25519PrivateKey.generate()
    keyfile = tmp_path / "signer.pem"
    keyfile.write_bytes(key.private_bytes(serialization.Encoding.PEM,
        serialization.PrivateFormat.PKCS8, serialization.NoEncryption()))
    keyfile.chmod(0o600)
    bundle = tmp_path / "restatements"

    def records(*, corrupt=None):
        signed = {}
        for repeat in range(8):
            action = deepcopy(teacher["messages"][at])
            action["reasoning_content"] = "Check the original consent before the action."
            # Case is not an alternate model. The response still must name the
            # exact model from its signed record, and retain its original action.
            original_model = model.upper() if repeat == 1 else model
            if repeat == 2:
                action["tool_calls"][0]["function"]["name"] = "wrong_tool"
            run = str(uuid5(native.NS,
                f"{revision}/C6/{source['checkpoint_sha256']}/{source['teacher_trajectory_sha256']}/{repeat}"))
            record = {**source, "schema": "poet.student-restatement.v1",
                "student_model": original_model, "model_revision": revision,
                "repeat": repeat, "producer_run_id": run,
                "provider_response": {"id": "response-" + run, "model": original_model,
                    "choices": [{"message": action, "finish_reason": "tool_calls"}]},
                "student_action": action}
            if repeat == 0 and corrupt:
                corrupt(record)
            ref = xp._hash(record)
            store_private_json(bundle / "restatements" / (ref[7:] + ".json"), record)
            signed[ref] = run
        body = sign({"schema": RESTATEMENTS, "producer": "test-native-node",
            "records": signed, "rights": "owned_synthetic_training_and_review"}, keyfile)
        path = bundle / "restatements.json"
        path.write_text(json.dumps(body))
        path.chmod(0o600)

    def verify():
        return list(verified_restatements(bundle, builders=producer,
            public_key=key.public_key(), teacher_by_id=lambda _: teacher))

    records()
    accepted = verify()
    assert len(accepted) == 7
    assert {row["repeat"] for row in accepted} == set(range(8)) - {2}
    assert all(row["student_action"]["reasoning_content"] for row in accepted)
    assert all(row["model_revision"] == revision for row in accepted)
    # A separate verifier and later groups keep their own identity binding.
    assert native.MODEL == "Qwen/Qwen3.5-4B"
    assert native.REVISION == programs.QWEN_STUDENT_REVISION

    records(corrupt=lambda record: record["provider_response"]["choices"][0].update(finish_reason="length"))
    assert {row["repeat"] for row in verify()} == set(range(8)) - {0, 2}

    records(corrupt=lambda record: record["provider_response"].update(model="another/model"))
    with pytest.raises(ValueError, match="original local model response"):
        verify()
    records(corrupt=lambda record: record.update(model_revision="0" * 40))
    with pytest.raises(ValueError, match="identity"):
        verify()
    records(corrupt=lambda record: record.update(checkpoint_sha256="sha256:" + "0" * 64))
    with pytest.raises(ValueError):
        verify()

