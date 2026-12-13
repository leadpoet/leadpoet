"""Verify private student reasoning without exposing it in a C4 training pair."""
from copy import deepcopy
import json
from types import SimpleNamespace
from zipfile import ZipFile

from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
import pytest

from lab_arena import collection_experiment as xp, collection_programs as programs
from lab_arena.collection_checkpoint import prepare_student_source
from lab_arena.collection_experiment_export import _rejected_with_node_reasoning, write_dataset
from scripts.collection_program_schedule import _pack
from scripts.prepare_collection_experiment import sign, store_private_json
from tests.lab_arena.collection_judge_test import PROMPT
from tests.lab_arena.collection_pool_worker_test import pool_fixture, simulation
from tests.lab_arena.collection_sales_evidence_test import OriginalReply


@pytest.fixture
def node_correction(pool_fixture, tmp_path, monkeypatch):
    env = pool_fixture
    harness, producer = env.sources
    task = producer.build("P9", programs.BAND)
    reference = producer.perfect(task)
    wrong = deepcopy(reference)
    for item in wrong["calls"][-1][1]["plan"]:
        item["disposition"] = "release"
    folder = tmp_path / "node-failure"
    producer.branch.fake_source(folder, ("P9", programs.BAND, producer.PLAIN), task, wrong)
    _, tools = producer.branch.fresh(task, tmp_path / "initial")
    messages = [json.loads(line) for line in (folder / "transcript.jsonl").read_text().splitlines()]
    messages[0]["content"] = producer.branch.run_any.SYSTEM.format(
        names=", ".join(t["function"]["name"] for t in tools),
        today=producer.branch.run_any.TODAY_TEXT)
    for i, message in enumerate(messages):
        if message.get("role") == "assistant":
            message["reasoning_content"] = f"Original local decision rationale at message {i}."
    (folder / "transcript.jsonl").write_text("".join(json.dumps(m) + "\n" for m in messages))
    meta = json.loads((folder / "meta.json").read_bytes())
    meta.update(model=programs.INKLING_STUDENT, local=True, run=0, last_finish_reason="stop")
    (folder / "meta.json").write_text(json.dumps(meta))
    source = prepare_student_source(harness, producer, folder,
        model=programs.INKLING_STUDENT, model_revision=programs.INKLING_STUDENT_REVISION)
    original_source = deepcopy(source)
    assert not source["rejected"].get("reasoning_content")
    key = Ed25519PrivateKey.generate()
    private = tmp_path / "private.pem"
    public = tmp_path / "public.pem"
    private.write_bytes(key.private_bytes(serialization.Encoding.PEM,
        serialization.PrivateFormat.PKCS8, serialization.NoEncryption()))
    private.chmod(0o600)
    public.write_bytes(key.public_key().public_bytes(serialization.Encoding.PEM,
        serialization.PublicFormat.SubjectPublicKeyInfo))
    monkeypatch.setenv("LAB_ARENA_COLLECTION_TRAINER_PUBLIC_KEY_FILE", str(public))
    source_hash = xp._hash(source)
    receipt = sign({"schema": "collection.poet-student-sources.v2", "producer": "native-inkling",
        "registry_sha256": programs._hash(programs.sandbox("P9")),
        "split_sha256": programs.sandbox("P9")["partition"],
        "sources": {source_hash: {"role": "untuned_student", "model": programs.INKLING_STUDENT,
            "model_revision": programs.INKLING_STUDENT_REVISION, "source_run_id": "local-failure",
            "rights": "owned_synthetic_training_and_review", "split": "training"}}}, private)
    raw = _pack(programs.program("C4", "P9", "base", source_kind="node_student"),
        [programs.source_case(source)], (programs.CLOSE, programs.FAR),
        dict.fromkeys((programs.CLOSE, programs.FAR), 100000), receipts=receipt)
    store_private_json(env.inputs / (source_hash[7:] + ".json"), source)
    store_private_json(env.inputs / (xp._hash(receipt)[7:] + ".json"), receipt)
    # The teacher reports zero reasoning tokens even though the private student source has reasoning.
    monkeypatch.setattr(OriginalReply, "reasoning_off", True)
    spec = simulation(env, raw, [[reference["calls"][-1], reference["answer"]]])
    return SimpleNamespace(env=env, source=source, original_source=original_source,
        spec=spec, messages=messages, source_hash=source_hash)


@pytest.mark.parametrize("pool_fixture", ["v3"], indirect=True)
def test_native_node_correction_strips_student_reasoning_without_changing_checkpoint(
    node_correction, tmp_path, monkeypatch,
):
    fixture = node_correction
    dest = tmp_path / "correction.zip"
    stats = write_dataset(fixture.spec, fixture.env.db, fixture.env.objects, dest,
        full_trajectories=True, prompt=PROMPT)
    assert stats["correction_pairs"] == 1
    with ZipFile(dest) as z:
        pair = json.loads(z.read("pairs/" + fixture.env.jobs[-1]["job_id"] + ".jsonl"))
        row = json.loads(z.read("trajectories/" + fixture.env.jobs[-1]["job_id"] + ".jsonl"))
    assistant = [m for m in fixture.messages if m.get("role") == "assistant"]
    original = assistant[fixture.source["branch_turn"]]
    verified = _rejected_with_node_reasoning(fixture.source)
    assert verified["reasoning_content"] == original["reasoning_content"]
    assert pair["student_reasoning"]["stripped"] is True
    assert pair["rejected"] == fixture.source["rejected"]
    assert original["reasoning_content"] not in json.dumps(pair)
    assert pair["source_sha256"] == fixture.source_hash
    assert pair["checkpoint_sha256"] == fixture.source["checkpoint_sha256"]
    assert fixture.source == fixture.original_source
    assert json.loads((fixture.env.inputs / (fixture.source_hash[7:] + ".json")).read_bytes()) == fixture.original_source

    from scripts import freeze_sales_sandbox as freeze
    monkeypatch.setattr(freeze, "packs", lambda *_: iter([(row, pair, "verified-test-archive")]))
    bundle = tmp_path / "freeze"
    manifest = freeze.freeze(tmp_path, bundle, snapshot="0" * 64)
    assert manifest["arm_counts"]["A8"]["examples"] == 1
    materialized = tmp_path / "A8.jsonl"
    freeze.materialize(bundle, "A8", materialized, keep_short_reasoning=True)
    target = json.loads(materialized.read_text())
    assert target["rejected"]["messages"][-1] == {**pair["rejected"], "reasoning_content": ""}
    assert original["reasoning_content"] not in json.dumps(target)
    assert target["rejected"]["label_turns"] == [len(pair["context"])]


@pytest.mark.parametrize("pool_fixture", ["v3"], indirect=True)
def test_node_correction_reasoning_requires_exact_original_turn(node_correction):
    source = node_correction.source
    for damage in (
        lambda s: s.update(branch_turn=True),
        lambda s: s.update(branch_turn=s["branch_turn"] + 1),
        lambda s: s.update(source_sha256="0" * 64),
        lambda s: s["rejected"].update(content="another action"),
        lambda s: s["student_history"]["turns"].pop(),
        lambda s: s.update(student_model_revision="0" * 40),
    ):
        changed = deepcopy(source)
        damage(changed)
        with pytest.raises(ValueError):
            _rejected_with_node_reasoning(changed)
    assert source == node_correction.original_source

    # Older checkpoints without pinned local weights keep their existing target.
    legacy = deepcopy(source)
    legacy.pop("student_model_revision")
    assert _rejected_with_node_reasoning(legacy) == source["rejected"]

    # The other native plaintext form is preserved without adding thoughts to
    # the model-visible checkpoint or changing its action.
    raw = deepcopy(source)
    lines = [json.loads(line) for line in raw["original"]["transcript.jsonl"].splitlines()]
    native = [m for m in lines if m.get("role") == "assistant"][raw["branch_turn"]]
    native.pop("reasoning_content")
    native["raw_content"] = "<think>Original exported thought.</think>"
    raw["original"]["transcript.jsonl"] = "".join(json.dumps(m) + "\n" for m in lines)
    raw["source_sha256"] = xp._hash(raw["original"])[7:]
    enriched = _rejected_with_node_reasoning(raw)
    assert enriched["reasoning"] == "Original exported thought."
    assert raw["checkpoint"] == source["checkpoint"]

    native["reasoning_content"] = {"encrypted_content": "not plaintext"}
    raw["original"]["transcript.jsonl"] = "".join(json.dumps(m) + "\n" for m in lines)
    raw["source_sha256"] = xp._hash(raw["original"])[7:]
    with pytest.raises(ValueError):
        _rejected_with_node_reasoning(raw)
