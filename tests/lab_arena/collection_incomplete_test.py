import hashlib
import json

import pytest

from lab_arena.collection_incomplete import (
    cooldown_interruption_cause,
    incomplete_generator_proof,
)
from lab_arena.collection_intake import IntakeError, _validate_quality
from lab_arena.collection_workflow import store_artifact
from lab_arena.service import LocalObjectStore

BATCH = "pool-" + "a" * 64
JOB = "original-job"


def source(
    tmp_path, *, completed=False, answer="", batch=BATCH, job=JOB,
    cause="CollectionCallError",
):
    objects = LocalObjectStore(tmp_path)
    prefix = f"collection/{batch}/{job}/"
    output = store_artifact(
        objects,
        batch,
        job,
        "workflow-output",
        {
            "schema": "collection.private-workflow.v1",
            "run_id": job,
            "finish": "interrupted",
            "out": {"answer": answer},
        },
    )
    objects.put(prefix + "saved/workflow-output.json", json.dumps(output).encode())
    last = json.dumps(
        {"index": 0, "kind": "interrupted", "error_type": cause}
    ).encode()
    objects.put(prefix + "events/00000.json", last)
    ref = store_artifact(
        objects,
        batch,
        job,
        "interruption",
        {
            "job_id": job,
            "generator_finished": completed,
            "archived": {"workflow-output": output},
            "events": ["sha256:" + hashlib.sha256(last).hexdigest()],
            "cause": cause,
        },
    )
    objects.put(prefix + "interruption.json", json.dumps(ref).encode())
    return objects, prefix, ref


def test_accept_only_the_original_unfinished_output(tmp_path):
    objects, prefix, ref = source(tmp_path)
    assert incomplete_generator_proof(objects, BATCH, JOB) == ref["sha256"]
    # An independently recoverable terminal pointer wins over an older prefix.
    objects.put(prefix + "saved/generator.json", b"{}")
    assert incomplete_generator_proof(objects, BATCH, JOB) is None


@pytest.mark.parametrize("finished,answer", [(True, ""), (False, "terminal answer")])
def test_storage_interruption_or_terminal_answer_keeps_reward_room(
    tmp_path, finished, answer
):
    objects, _, _ = source(tmp_path, completed=finished, answer=answer)
    assert incomplete_generator_proof(objects, BATCH, JOB) is None


def test_missing_or_corrupt_source_does_not_prove_incompleteness(tmp_path):
    objects, prefix, ref = source(tmp_path)
    assert incomplete_generator_proof(objects, BATCH, "unseen") is None
    (tmp_path / (prefix + "interruption.json")).write_bytes(
        json.dumps(dict(ref, sha256="sha256:" + "0" * 64)).encode()
    )
    with pytest.raises(ValueError):
        incomplete_generator_proof(objects, BATCH, JOB)


def test_quality_marker_only_applies_to_unfinished_worker_failure():
    proof = {"incomplete_generator_sha256": "sha256:" + "1" * 64}
    _validate_quality(proof, status="failed")
    for status in ("accepted", "rejected"):
        with pytest.raises(IntakeError):
            _validate_quality(proof, status=status)
    with pytest.raises(IntakeError):
        _validate_quality(dict(proof, training_status="accepted"), status="failed")


def test_a_later_detached_journal_event_keeps_the_hold(tmp_path):
    objects, prefix, _ = source(tmp_path)
    objects.put(prefix + "events/00001.json", b'{"index":1,"kind":"finish"}')
    assert incomplete_generator_proof(objects, BATCH, JOB) is None


@pytest.mark.parametrize(
    "cause,expected",
    [("CollectionRouteBackoff", "CollectionRouteBackoff"),
     ("CollectionCallError", "CollectionCallError"), ("TimeoutError", None)],
)
def test_reimbursement_requires_original_cause_and_pinned_proof(tmp_path, cause, expected):
    objects, _, ref = source(tmp_path, cause=cause)
    assert cooldown_interruption_cause(objects, BATCH, JOB, ref["sha256"]) == expected
    assert cooldown_interruption_cause(objects, BATCH, JOB, "sha256:" + "0" * 64) is None
    assert incomplete_generator_proof(objects, BATCH, JOB) == ref["sha256"]
