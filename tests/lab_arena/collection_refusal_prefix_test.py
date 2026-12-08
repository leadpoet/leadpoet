"""A refused provider turn cannot become training text or erase earlier safe, delivered turns."""
import json
import re
from types import SimpleNamespace
from zipfile import ZipFile

import pytest

from lab_arena.collection_broker import CollectionCallError
from lab_arena.collection_generation import GenerationCapture
from lab_arena.collection_journal import WorkflowJournal
from lab_arena import collection_experiment_export as exporter
from scripts import collection_export_snapshots as snapshots
from scripts.collection_review import write_new
from tests.lab_arena.collection_judge_test import PROMPT
from tests.lab_arena.collection_pool_worker_test import pool_fixture, pool_raw, scripts_for, simulation
from tests.lab_arena.collection_sales_evidence_test import OriginalReply


def test_previously_held_refusal_releases_only_verified_prefix(pool_fixture, tmp_path, monkeypatch):
    env = pool_fixture
    raw = pool_raw(repeats=2)
    actions, _ = scripts_for(env, "P9")
    spec = simulation(env, raw, [actions])
    original = OriginalReply.model_call

    def refuse_second(broker, request, params):
        if request == "generate-2":
            rid = env.jobs[-1]["job_id"]
            journal = WorkflowJournal(env.objects, spec.batch_id, rid)
            # Use the exact broker refusal marker written by the production recorder.
            capture = GenerationCapture(rid, SimpleNamespace(KEYS=re.compile(r"sk-or-[A-Za-z0-9]{20,}")), journal.save)
            capture.wire_response(request, "a" * 64, "b" * 64, 503, None, None, None)
            raise CollectionCallError("provider reply unavailable or unverified")
        return original(broker, request, params)

    monkeypatch.setattr(OriginalReply, "model_call", refuse_second)
    with pytest.raises(RuntimeError, match="experiment interrupted"):
        simulation(env, raw, [actions])
    rid = env.jobs[-1]["job_id"]
    env.grants[rid].update(generator_calls=1, miner_cost_microusd=10, unresolved=1)
    root, output = tmp_path / "private", tmp_path / "exports"
    offers = root / "paid" / "offers"
    offers.mkdir(parents=True)
    write_new(root / "prompt.json", PROMPT)
    write_new(offers / (spec.batch_id + ".json"), raw)
    case = raw["cases"][0]["scenario_id"]

    def group(state):
        manifest = json.loads((output / "snapshots" / (state["snapshot"] + ".json")).read_bytes())
        return manifest["offers"][spec.batch_id][case]

    # Reproduce the old, already-published hold with its original reader revision.
    with monkeypatch.context() as old:
        old.setattr(exporter, "_refusal_after_prefix", lambda *args: False, raising=False)
        old.setattr(snapshots, "_group_export_version", lambda r, m: snapshots._export_version(r), raising=False)
        before = snapshots.observe(root, output, env.db, env.objects)
    frozen = group(before)
    assert frozen["held"] == {rid: "quarantine"}
    old_zip = (output / spec.batch_id / frozen["file"]).read_bytes()
    # A conflicting billed-call count leaves the private boundary intact.
    env.grants[rid]["generator_calls"] = 0
    other = tmp_path / "conflicting-ledger"
    conflicting = snapshots.observe(root, other, env.db, env.objects)
    observed = json.loads((other / "snapshots" / (conflicting["snapshot"] + ".json")).read_bytes())
    assert observed["offers"][spec.batch_id][case]["held"] == {rid: "quarantine"}
    env.grants[rid]["generator_calls"] = 1
    state = snapshots.observe(root, output, env.db, env.objects, before)
    # Format upgrades with previously published siblings use the bounded retry pass.
    for _ in range(4):
        if rid in group(state).get("released", []):
            break
        state = snapshots.observe(root, output, env.db, env.objects, state)
    g = group(state)
    assert rid in g["released"] and rid not in g["held"]
    assert (output / spec.batch_id / frozen["file"]).read_bytes() == old_zip
    with ZipFile(output / spec.batch_id / g["file"]) as z:
        row = json.loads(z.read(f"trajectories/{rid}.jsonl"))
        assert row["partial"] and not row["verified_complete"] and row["verified_task_pass"] is None
        assert not row["payment_eligible"] and row["earned_target_microusd"] == 0
        assert row["miner_cost_microusd"] is None and row["unresolved_miner_calls"] == 1
        assert row["label_turns"] == row["no_loss_turns"]
        assert sum(m["role"] == "assistant" for m in row["messages"]) == 1
        assert any(m["role"] == "tool" for m in row["messages"])
        assert any(m.get("reasoning") for m in row["messages"])
        assert row["withheld_provider_response"] == {"request_id": "generate-2", "http_status": 503}
        assert row["failure_cause"] == "CollectionCallError" and row["generator_finished"] is False
        assert not any(n.startswith("pairs/") for n in z.namelist())
    again = snapshots.observe(root, output, env.db, env.objects, state)
    assert again["snapshot"] == state["snapshot"]


def test_failure_fields_name_only_the_recorded_exception_class():
    assert exporter._failure_fields({"cause": "ReservationExceedsBudget", "generator_finished": False}) == {
        "failure_cause": "ReservationExceedsBudget", "generator_finished": False}
    # Older or malformed records never put free text or a non-boolean into a training row.
    assert exporter._failure_fields({"cause": "provider said: rate limited"}) == {}
    assert exporter._failure_fields({"cause": "X" * 81, "generator_finished": "false"}) == {}
    assert exporter._failure_fields({}) == {}


@pytest.mark.parametrize("field, replacement", [
    ("http_status", 200), ("http_status", 0), ("http_status", "503"),
    ("request_id", "generate-1"), ("request_id", "generate-3"), ("run_id", "other"),
    ("stage", "provider-reply"), ("response_sha256", "invalid"), ("body_utf8", "unknown body"),
])
def test_other_quarantines_stay_held(field, replacement):
    marker = dict(stage="unverified-provider-response", run_id="run", request_id="generate-2",
                  http_status=520, request_sha256="a" * 64, response_sha256="b" * 64,
                  provider_generation_id=None, miner_cost_microusd=None)
    interruption = dict(job_id="run", generator_finished=False, cause="CollectionCallError")
    final = dict(kind="interrupted", error_type="CollectionCallError")
    assert exporter._refusal_after_prefix(marker, "run", interruption, final, 1)
    assert not exporter._refusal_after_prefix({**marker, field: replacement}, "run", interruption, final, 1)
    assert not exporter._refusal_after_prefix(marker, "run", interruption, final, 0)
    assert not exporter._refusal_after_prefix(marker, "run", {"job_id": "other"}, final, 1)
    assert not exporter._refusal_after_prefix(marker, "run", interruption, {"kind": "finish"}, 1)
