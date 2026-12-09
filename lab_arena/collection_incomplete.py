"""Identify an unfinished funded generator from its original private objects."""

import hashlib
import json

from lab_arena.collection_journal import MAX_EVENTS, MAX_EVENT_BYTES
from lab_arena.collection_workflow import read_artifact


def incomplete_generator_proof(objects, batch, job_id):
    proof = _verified_interruption(objects, batch, job_id)
    return proof[0] if proof else None


COOLDOWN_CAUSES = ("CollectionRouteBackoff", "CollectionCallError")


def verified_interruption_cause(objects, batch, job_id, expected_digest):
    """Return the cause of the original interruption pinned by expected_digest."""
    proof = _verified_interruption(objects, batch, job_id)
    if not proof or proof[0] != expected_digest:
        return None
    return proof[1]


def cooldown_interruption_cause(objects, batch, job_id, expected_digest):
    """Verify the original interruption; a generic call error also needs a ledger 429."""
    cause = verified_interruption_cause(objects, batch, job_id, expected_digest)
    return cause if cause in COOLDOWN_CAUSES else None


def _verified_interruption(objects, batch, job_id):
    prefix = f"collection/{batch}/{job_id}/"
    pointer = objects.get_optional_bounded(prefix + "interruption.json", 8192)
    if not pointer:
        return None
    ref = json.loads(pointer)
    interruption = read_artifact(objects, batch, job_id, "interruption", ref, 16 << 20)
    archived = interruption.get("archived")
    if (
        interruption.get("job_id") != job_id
        or interruption.get("generator_finished") is not False
        or not isinstance(archived, dict)
    ):
        return None

    # A completed trajectory can outlive a lost finish response. Look for its
    # independent recovery pointers as well as the interruption's own index.
    for kind in (
        "generator",
        "generation-receipts",
        "judge-input",
        "native-verification",
        "manifest",
    ):
        if kind in archived or objects.get_optional_bounded(
            prefix + f"saved/{kind}.json", 8192
        ):
            return None
    pointer = objects.get_optional_bounded(prefix + "saved/workflow-output.json", 8192)
    if not pointer or (output_ref := json.loads(pointer)) != archived.get(
        "workflow-output"
    ):
        return None
    output = read_artifact(
        objects, batch, job_id, "workflow-output", output_ref, 128 << 20
    )
    if (
        output.get("schema") != "collection.private-workflow.v1"
        or output.get("run_id") != job_id
        or output.get("finish") != "interrupted"
        or (output.get("out") or {}).get("answer") != ""
    ):
        return None
    hashes = interruption.get("events")
    if not isinstance(hashes, list) or not 0 < len(hashes) <= MAX_EVENTS:
        return None
    index = len(hashes) - 1
    last = objects.get_optional_bounded(
        prefix + f"events/{index:05d}.json", MAX_EVENT_BYTES
    )
    if last is None or hashes[index] != "sha256:" + hashlib.sha256(last).hexdigest():
        return None
    event = json.loads(last)
    if (
        event.get("index") != index
        or event.get("kind") != "interrupted"
        or not interruption.get("cause")
        or event.get("error_type") != interruption["cause"]
        or objects.get_optional_bounded(
            prefix + f"events/{index+1:05d}.json", MAX_EVENT_BYTES
        )
        is not None
    ):
        return None
    return ref["sha256"], interruption["cause"]
