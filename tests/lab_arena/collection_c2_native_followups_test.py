"""Native variant failures retain their exact state and explicit correction caps."""
from copy import deepcopy
import json
from zipfile import ZipFile

import pytest

from lab_arena import collection_programs as v3, collection_experiment as xp
from lab_arena.collection_experiment_export import write_dataset
from scripts import collection_program_schedule as compiler
from scripts.collection_export_snapshots import observe
from scripts.collection_review import write_new
from tests.lab_arena.collection_judge_test import PROMPT
from tests.lab_arena.collection_sales_evidence_test import OriginalReply
from tests.lab_arena.collection_pool_worker_test import pool_fixture, simulation


def test_unsupported_collection_cannot_request_null_followups():
    raw = compiler._pack(
        v3.program("C4", "P9", "base", source_kind="funded_failure"),
        [{"scenario_id": "P9-s10000000", "source_sha256": "sha256:" + "1" * 64,
          "decision_sha256": "sha256:" + "2" * 64}],
        (v3.CLOSE, v3.FAR), dict.fromkeys((v3.CLOSE, v3.FAR), 100_000),
    )
    assert xp.load_experiment(raw, PROMPT)
    raw["followups"] = None
    with pytest.raises(ValueError, match="follow-ups"):
        xp.load_experiment(raw, PROMPT)


@pytest.mark.parametrize("pool_fixture", ["v3"], indirect=True)
@pytest.mark.parametrize("band,variant", [(2, "brief"), (3, "review")])
@pytest.mark.parametrize("failed_model", [v3.CLOSE, v3.FAR])
@pytest.mark.parametrize("teachers", [None, "fast"])
def test_native_variant_failure_to_exact_state_correction(
    pool_fixture, tmp_path, monkeypatch, band, variant, failed_model, teachers,
):
    env = pool_fixture
    folder = tmp_path / "pilot"
    offers = folder / "paid/offers"
    offers.mkdir(parents=True)
    exports = tmp_path / "exports"
    monkeypatch.setenv("LAB_ARENA_COLLECTION_EXPORT_DIRECTORY", str(exports))
    sid = f"P9-s{band * v3.BAND}"
    caps = {v3.CLOSE: 80_000, v3.FAR: 120_000}
    raw = compiler._pack(v3.program("C2", "P9", variant),
        [{"scenario_id": sid}], (v3.CLOSE, v3.FAR), caps)
    spec = xp.load_experiment(raw, PROMPT)
    write_new(offers / (spec.batch_id + ".json"), raw)
    write_new(folder / "prompt.json", PROMPT)
    original_bytes = (offers / (spec.batch_id + ".json")).read_bytes()
    producer = env.sources[1]
    reference = producer.perfect(producer.build("P9", band * v3.BAND))
    good = list(reference["calls"]) + [reference["answer"]]
    bad = deepcopy(good)
    for item in bad[-2][1]["plan"]:
        item["disposition"] = "release"
    scripts = [good] * 8
    scripts[next(i for i, (_, arm, _) in enumerate(spec.slots) if arm["model"] == failed_model)] = bad
    simulation(env, raw, scripts)
    observe(folder, exports, env.db, env.objects)
    args = dict(directory=offers, inputs=env.inputs, exports=exports,
        prompt=PROMPT, database=env.db, objects=env.objects, max_cases=10, c4_teachers=teachers)
    assert compiler.stage_followups(**args) == []
    reviewed = compiler.stage_followups(**args, include_c2=True)
    staged = [entry for group in reviewed for entry in group["staged"]]
    assert len(staged) == 1
    correction = json.loads((offers / (staged[0]["batch"] + ".json")).read_bytes())
    assert correction["program"]["collection"] == "C4"
    assert correction["program"]["variant"] == variant
    assert correction["split_sha256"] == raw["split_sha256"]
    assert correction["max_slots"] == 4 and len(correction["arms"]) == 2
    assert all(arm["repeats"] == 2 and arm["role"] == "continuation"
        for arm in correction["arms"])
    if teachers == "fast":
        expected = {"deepseek/deepseek-v4.1-flash-1017",
                    "mistralai/mistral-large-4-0" if failed_model == v3.CLOSE else v3.CLOSE}
    else:
        expected = {v3.FAR if failed_model == v3.CLOSE else v3.CLOSE, "nvidia/nemotron-3.5-super-vl"}
    assert {arm["model"]: arm["budget_microusd"] for arm in correction["arms"]} == {
        model: compiler.RECOMMENDED_CAPS_MICROUSD[model] for model in expected
    }
    # Training pairs require explicit zero reasoning usage in every reply.
    monkeypatch.setattr(OriginalReply, "reasoning_off", True)
    child = simulation(env, correction, [good[-2:]] * 4)
    out = tmp_path / "corrected.zip"
    meta = write_dataset(child, env.db, env.objects, out,
        full_trajectories=True, prompt=PROMPT)
    assert meta["correction_pairs"] == meta["trajectory_rows"] == 4
    with ZipFile(out) as archive:
        for job in env.jobs[-4:]:
            row = json.loads(archive.read("trajectories/" + job["job_id"] + ".jsonl"))
            pair = json.loads(archive.read("pairs/" + job["job_id"] + ".jsonl"))
            assert row["verified_complete"] and row["verified_task_pass"] and row["payment_eligible"]
            assert row["experiment"]["program"]["variant"] == variant
            assert pair["scenario_id"] == sid and pair["step_checks"]["same_pre_state"]
            assert pair["source_sha256"] == correction["cases"][0]["source_sha256"]
    assert (offers / (spec.batch_id + ".json")).read_bytes() == original_bytes
    assert compiler.stage_followups(**args, include_c2=True) == []


def test_reconcile_entrypoint_bounds_only_object_reads_and_closes_its_pool(tmp_path, monkeypatch):
    from datetime import date, timedelta
    from hashlib import sha256
    from types import SimpleNamespace
    from lab_arena.collection_journal import ExportReads, VerifiedObjectCache
    from scripts.collection_review import write_new

    prompt = tmp_path / "prompt.json"
    write_new(prompt, PROMPT)
    raw = b"same original"
    key = f"collection/batch/run/manifest-{sha256(raw).hexdigest()}.json"
    cache_root = tmp_path / "export-object-cache"
    yesterday = date.today() - timedelta(days=1)
    VerifiedObjectCache(cache_root, today=yesterday).put(key, raw)
    old = cache_root / "2020-01-01"
    old.mkdir()
    reads = []

    def read(ref, limit):
        reads.append(ref)
        return raw

    source = SimpleNamespace(get_bounded=read, get_optional_bounded=read)
    db = object()
    observed = []
    monkeypatch.setattr("scripts.run_lab_arena_service.load_scoped_environment", lambda _: None)
    monkeypatch.setattr("scripts.run_locked_collection.evidence_stores", lambda: (db, source))

    def stage(**args):
        assert args["database"] is db
        reader = args["objects"]
        assert isinstance(reader, ExportReads) and reader.objects is source and reader.width == 4
        assert reader.executor.submit(reader.get_bounded, key, 64).result() == raw
        assert not reads
        quarantine = "collection/batch/run/saved/quarantine.json"
        other = key.replace("/run/", "/other/")
        assert reader.get_optional_bounded(quarantine, 64) == raw
        assert reader.get_bounded(other, 64) == raw
        assert reads == [quarantine, other]
        # The watcher may neither rotate the export cache nor populate it.
        assert old.is_dir() and not (cache_root / date.today().isoformat()).exists()
        assert args["collections"] == "C3,C2" and args["c4_teachers"] == "fast"
        observed.append(reader.executor)
        raise ValueError("source evidence did not verify")

    monkeypatch.setattr(compiler, "stage_followups", stage)
    paths = [arg for name in ("directory", "inputs", "exports", "environment-file")
             for arg in ("--" + name, str(tmp_path / name))]
    with pytest.raises(ValueError, match="source evidence did not verify"):
        compiler.reconcile_cli(["--prompt", str(prompt), "--collections", "C3,C2",
                                "--c4-teachers", "fast", *paths])
    with pytest.raises(RuntimeError, match="shutdown"):
        observed[0].submit(lambda: None)


def test_sales_panel_shares_directory_without_owning_training_slots(tmp_path, monkeypatch):
    from lab_arena import collection_sales_index, ranked_campaign

    raw = {"schema": "sales-1000-dev1", "arms": [{"model": "test", "role": "evaluation", "repeats": 1}],
           "cases": [{"scenario_id": "Test-s1"}], "routes": {"test": "test"},
           "protocol_sha256": "0"*64}
    batch = "pool-" + ranked_campaign.digest(raw)
    monkeypatch.setitem(collection_sales_index.BATCHES, batch, 1)
    path = tmp_path / (batch + ".json")
    write_new(path, raw)
    before = path.read_bytes()

    def publish():
        return compiler.publish([], PROMPT, tmp_path, (tmp_path, {}), new_only=True)

    assert publish() == []
    assert path.read_bytes() == before
    renamed = tmp_path / ("pool-" + "a"*64 + ".json")
    path.rename(renamed)
    with pytest.raises(ValueError, match="batch identity"):
        publish()
    renamed.rename(path)
    monkeypatch.delitem(collection_sales_index.BATCHES, batch)
    with pytest.raises(ValueError, match="unregistered sales offer"):
        publish()
