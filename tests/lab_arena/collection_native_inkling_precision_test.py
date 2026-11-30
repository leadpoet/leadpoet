import json
from zipfile import ZipFile

import pytest

from scripts import freeze_sales_sandbox as freeze
from lab_arena import collection_programs as programs
from tests.lab_arena.sales_training_freeze_test import row


def test_original_local_inkling_checkpoint_keeps_evidence_and_pairs(tmp_path, monkeypatch):
    # The native producer pins this exact revision and a shard containing packed experts.
    revision = programs.INKLING_STUDENT_REVISION
    nodes=[]
    for i in range(8):
        r=row(f"node-{i}", programs.INKLING_STUDENT, i, i<4, student=True)
        r["model_revision"] = revision
        r["messages"][-1]["content"] = f"student-choice-{i}"
        r["native_sha256"] = "sha256:" + f"{i+1:064x}"
        nodes.append(r)
    teacher=row("teacher",freeze.CLOSE,1,True)
    teacher["messages"][-1]["content"]="grounded teacher correction"
    monkeypatch.setattr(freeze,"packs",lambda *args:iter([(teacher,None,"archive")]))
    dest=tmp_path/"bundle"
    m=freeze.freeze(tmp_path,dest,snapshot="1"*64,node_rows=[(r,"signed-native") for r in nodes])
    assert all(m["arm_counts"][a]["examples"]==0 for a in ("A1","A2","A3","A10","A12","A13","A14"))
    assert m["arm_counts"]["A4"]["examples"]==4
    assert m["subnet_arm_counts"]["S2"]["examples"]==4
    assert m["subnet_arm_counts"]["S3"]["examples"]==0
    with ZipFile(dest/"sources.zip") as z:
        for n in nodes:
            assert json.loads(z.read("runs/"+n["run_id"]+".jsonl"))["messages"] == n["messages"]
    o=freeze.observation(nodes[0],256,node=True)
    assert o.origin=="verified_node_mixed_checkpoint"


def test_legacy_reward_group_cannot_supply_bf16_training(tmp_path, monkeypatch):
    monkeypatch.setattr(freeze, "packs", lambda *_: iter(()))
    rows = [
        row(str(i), programs.INKLING_STUDENT, i, i < 4, student=True)
        for i in range(8)
    ]
    for i, record in enumerate(rows):
        record["model_revision"] = programs.INKLING_STUDENT_REVISION
        record["native_sha256"] = "sha256:" + f"{i+1:064x}"
    bundle = tmp_path / "legacy"
    with monkeypatch.context() as before:
        before.setattr(freeze, "original_native_inkling", lambda *_: False)
        manifest = freeze.freeze(tmp_path, bundle, snapshot="1"*64,
                                 node_rows=[(record, "signed-node") for record in rows])
    assert manifest["arm_counts"]["A14"]["examples"] == 1
    output = tmp_path / "unsafe.jsonl"
    with pytest.raises(ValueError, match="mixed-weight"):
        freeze.materialize(bundle, "A14", output)
    assert not output.exists()



def test_native_content_revision_resolves_to_its_same_measured_checkpoint():
    from hashlib import sha256
    shards = {"model-00001-of-00001.safetensors": freeze.INKLING_NATIVE_WEIGHT_SHA256,
              "mtp.safetensors": "7c3b651317f01f73bcf4e1dceba66ef8b7e1a1eac6bc171e882e690a4b10a1d2"}
    material = "".join(f"{name}:{shards[name]}\n" for name in sorted(shards))
    rev = sha256(material.encode()).hexdigest()[:40]
    assert freeze.original_native_inkling(programs.INKLING_STUDENT, rev)
    assert not freeze.original_native_inkling(programs.QWEN_STUDENT, rev)
