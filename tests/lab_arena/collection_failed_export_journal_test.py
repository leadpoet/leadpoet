"""Failed full-trajectory exports stream each journal event only once."""

import json
from zipfile import ZipFile

import pytest

from lab_arena import collection_experiment as experiments
from lab_arena import collection_experiment_export as exports
from lab_arena import collection_judge as judge
from lab_arena import collection_trajectories as trajectories
from lab_arena.collection_journal import WorkflowJournal
from lab_arena.collection_workflow import store_artifact
from lab_arena.service import LocalObjectStore
from tests.lab_arena.collection_judge_test import PROMPT
from tests.lab_arena.collection_pool_worker_test import pool_raw


@pytest.mark.parametrize(
    ("sealed", "corrupt_split_and_index"),
    [
        pytest.param(False, False, id="open-prefix"),
        pytest.param(True, False, id="sealed-prefix"),
        pytest.param(True, True, id="corrupt-split-and-index"),
    ],
)
def test_failed_full_trajectory_export_reads_each_event_once(
    tmp_path, monkeypatch, sealed, corrupt_split_and_index
):
    raw = pool_raw(repeats=1)
    spec = experiments.load_experiment(raw, PROMPT)
    case, arm, _ = spec.slots[0]
    rid = "failed-run"
    batch = spec.batch_id
    objects = LocalObjectStore(tmp_path / "objects")
    job = {
        "job_id": rid,
        "batch_id": batch,
        "mode": "live",
        "slot": 0,
        "attempt": 1,
        "scenario_id": case["scenario_id"],
        "model": arm["model"],
        "harness_commit": experiments.source_revisions(raw)[0],
        "status": "failed",
        "artifact_sha256": None,
        "unresolved": 0,
        "generator_calls": 0,
        "miner_cost_microusd": 0,
        "price_microusd": 0,
    }
    journal = WorkflowJournal(objects, batch, rid)
    journal.append(
        {
            "index": 0,
            "kind": "start",
            "model": job["model"],
            "messages": [],
            "tools": [],
            "visible_training_safe": True,
        }
    )
    journal.save("split", {"template_id": "P9", "verified": True})
    journal.save("split-stamp", {"template_id": "P9", "verified": True})
    event_hashes = ["sha256:" + "0" * 64] if corrupt_split_and_index else journal.hashes
    if sealed:
        interruption = store_artifact(
            objects, batch, rid, "interruption", {"events": event_hashes}
        )
        objects.put(
            f"collection/{batch}/{rid}/interruption.json",
            judge._json(interruption).encode(),
        )

    consent = {"body": {"terms_sha256": raw["terms_sha256"]}}
    grant = {
        "consent": consent,
        "unresolved": 0,
        "generator_calls": 0,
        "miner_cost_microusd": 0,
    }
    monkeypatch.setattr(
        trajectories,
        "verified_grants",
        lambda *args, **kwargs: {rid: grant},
    )
    monkeypatch.setattr(
        exports,
        "_hash",
        lambda _: "sha256:" + "f" * 64 if corrupt_split_and_index else raw["split_sha256"],
    )
    monkeypatch.setattr(exports, "verify_split", lambda *args: None)

    class Database:
        def rpc(self, name, params):
            assert name == "collection_batch_jobs_v1"
            return [job]

    expected = list(WorkflowJournal(objects, batch, rid).read())
    expected_reads = len(expected) + int(not sealed)
    expected_bytes = sum(len(event) for event, _ in expected)
    interruption_key = f"collection/{batch}/{rid}/interruption.json"
    event_prefix = f"collection/{batch}/{rid}/events/"
    original_optional = objects.get_optional_bounded
    observed_reads = []
    observed_bytes = 0

    def count_event_reads(key, limit):
        nonlocal observed_bytes
        if key == interruption_key and not sealed:
            return None
        value = original_optional(key, limit)
        if key.startswith(event_prefix):
            observed_reads.append(key)
            observed_bytes += len(value or b"")
        return value

    monkeypatch.setattr(objects, "get_optional_bounded", count_event_reads)
    output = tmp_path / f"{('sealed' if sealed else 'open')}.zip"
    if corrupt_split_and_index:
        with pytest.raises(ValueError, match="partial source uses a different split") as split_error:
            exports.write_dataset(
                spec,
                Database(),
                objects,
                output,
                full_trajectories=True,
                only_jobs={rid},
                publish=False,
                prompt=PROMPT,
            )
        assert observed_reads == [] and not output.exists()
        with pytest.raises(ValueError, match="run journal is missing or changed") as journal_error:
            list(WorkflowJournal(objects, batch, rid).read(event_hashes))
        from scripts.collection_export_snapshots import _reason

        assert _reason(split_error.value) == _reason(journal_error.value) == "unverified_evidence"
        return

    exports.write_dataset(
        spec,
        Database(),
        objects,
        output,
        full_trajectories=True,
        only_jobs={rid},
        publish=False,
        prompt=PROMPT,
    )
    expected_keys = [event_prefix + f"{index:05d}.json" for index in range(len(expected))]
    if not sealed:
        expected_keys.append(event_prefix + f"{len(expected):05d}.json")
    assert observed_reads == expected_keys, (
        f"{('sealed' if sealed else 'open')} prefix read {len(observed_reads)} event objects, "
        f"expected {expected_reads}"
    )
    assert observed_bytes == expected_bytes, (
        f"{('sealed' if sealed else 'open')} prefix read {observed_bytes} event bytes, "
        f"expected {expected_bytes}"
    )
    with ZipFile(output) as archive:
        row = json.loads(archive.read(f"trajectories/{rid}.jsonl"))
    assert row["partial"] and not row["verified_complete"]
    assert row["verified_task_pass"] is None and row["messages"] == []


def test_failed_export_with_bad_split_and_missing_wire_stays_held(tmp_path, monkeypatch):
    from lab_arena import collection_worker
    from scripts.collection_export_snapshots import _reason

    raw = pool_raw(repeats=1)
    spec = experiments.load_experiment(raw, PROMPT)
    case, arm, _ = spec.slots[0]
    rid = "failed-wire-run"
    batch = spec.batch_id
    objects = LocalObjectStore(tmp_path / "objects")
    job = {
        "job_id": rid,
        "batch_id": batch,
        "mode": "live",
        "slot": 0,
        "attempt": 1,
        "scenario_id": case["scenario_id"],
        "model": arm["model"],
        "harness_commit": experiments.source_revisions(raw)[0],
        "status": "failed",
        "artifact_sha256": None,
        "unresolved": 0,
        "generator_calls": 1,
        "miner_cost_microusd": 0,
        "price_microusd": 0,
    }
    journal = WorkflowJournal(objects, batch, rid)
    journal.append(
        {
            "index": 0,
            "kind": "start",
            "model": job["model"],
            "messages": [],
            "tools": [],
            "visible_training_safe": True,
        }
    )
    journal.append(
        {
            "index": 1,
            "kind": "reply",
            "model": job["model"],
            "message": {"role": "assistant", "content": "observed"},
            "turn": 0,
            "visible_training_safe": True,
        }
    )
    journal.save("split", {"template_id": "P9", "verified": True})
    journal.save("split-stamp", {"template_id": "P9", "verified": True})
    interruption = store_artifact(
        objects, batch, rid, "interruption", {"events": journal.hashes}
    )
    objects.put(
        f"collection/{batch}/{rid}/interruption.json",
        judge._json(interruption).encode(),
    )

    grant = {
        "consent": {"body": {"terms_sha256": raw["terms_sha256"]}},
        "unresolved": 0,
        "generator_calls": 1,
        "miner_cost_microusd": 0,
    }
    monkeypatch.setattr(
        trajectories,
        "verified_grants",
        lambda *args, **kwargs: {rid: grant},
    )
    monkeypatch.setattr(exports, "verify_split", lambda *args: None)
    hash_value = ["sha256:" + "f" * 64]
    monkeypatch.setattr(exports, "_hash", lambda _: hash_value[0])
    wire_checks = []

    def missing_wire(*args, **kwargs):
        wire_checks.append(True)
        raise FileNotFoundError("original provider wire is missing")

    monkeypatch.setattr(collection_worker, "_paid_reply", missing_wire)

    class Database:
        def rpc(self, name, params):
            assert name == "collection_batch_jobs_v1"
            return [job]

    split_path = tmp_path / "bad-split.zip"
    with pytest.raises(ValueError, match="partial source uses a different split") as split_error:
        exports.write_dataset(
            spec,
            Database(),
            objects,
            split_path,
            full_trajectories=True,
            only_jobs={rid},
            publish=False,
            prompt=PROMPT,
        )
    assert _reason(split_error.value) == "unverified_evidence"
    assert not wire_checks and not split_path.exists()

    hash_value[0] = raw["split_sha256"]
    wire_path = tmp_path / "missing-wire.zip"
    with pytest.raises(FileNotFoundError, match="original provider wire is missing") as wire_error:
        exports.write_dataset(
            spec,
            Database(),
            objects,
            wire_path,
            full_trajectories=True,
            only_jobs={rid},
            publish=False,
            prompt=PROMPT,
        )
    assert _reason(wire_error.value) == "missing_artifact"
    assert wire_checks and not wire_path.exists()
