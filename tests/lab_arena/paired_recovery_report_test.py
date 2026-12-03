from copy import deepcopy
from types import SimpleNamespace

import pytest

from lab_arena.collection_programs import INKLING_STUDENT, source_case
from scripts.paired_recovery_report import report


def fixture():
    cases, rows, specs = [], [], {}
    for i in range(2):
        scenario = f"P8-s{400+i}"
        source = {"source_sha256": f"{i:064x}", "student_model": INKLING_STUDENT, "scenario_id": scenario,
                  "checkpoint_sha256": f"{i+2:064x}", "rejected": {"content": "released"},
                  "checkpoint": {"tools": [], "messages": [{"role": "user", "content": "evidence"}]}}
        case = {"source": source, "failure_type": "unsupported_claim", "corrective_hint": "verify the date"}
        for arm in ["retry", "correction"]:
            key = f"{arm}-{i}"
            case[arm] = {"batch_id": key, "slot": 0, "arm_id": arm}
            native_arm = {"id": arm, "model": INKLING_STUDENT, "budget_microusd": 200,
                          "max_steps": 8, "max_tokens": 40, "max_run_tokens": 120}
            specs[key] = SimpleNamespace(settings_hash=key, slots=[(source_case(source), native_arm, 1)])
            messages = list(source["checkpoint"]["messages"])
            if arm == "correction":
                messages.append({"role": "user", "content": "verify the date"})
            rows.append(({"student_source_sha256": source["source_sha256"], "scenario_id": scenario,
                          "run_id": key, "batch_id": key, "slot": 0, "model": INKLING_STUDENT,
                          "model_revision": "r", "provider_route": "native", "builder_commit": "b",
                          "harness_commit": "h", "settings_sha256": key,
                          "split": {"manifest_sha256": "s"},
                          "experiment": {"arm": arm, "reasoning_effort": "low"},
                          "tools": [], "messages": messages + [{"role": "assistant", "content": "look up"}],
                          "verified_complete": True, "verified_task_pass": i == 1 or arm == "correction",
                          "miner_cost_microusd": 100}, None, "export_hash"))
        cases.append(case)
    return {"intervention": "same_solver_hint", "cases": cases}, rows, specs


def test_paired_yield_and_missing_costs():
    plan, rows, specs = fixture()
    scored = report(plan, rows, specs)
    assert scored["status"] == "complete"
    assert "not training value" in scored["measures"]
    assert scored["net_rescues_on_verified_pairs"] == 1
    assert scored["net_rescues_per_correction_generator_dollar"] == 5000
    missing = report(plan, rows[:-1], specs)
    assert missing["status"] == "incomplete"
    assert missing["assigned_sources"] == 2
    assert missing["missing"] == {"retry": 0, "correction": 1}
    assert not {"net_rescues_on_verified_pairs", "net_rescues_per_correction_generator_dollar",
                "outcomes", "by_failure_type"} & set(missing)
    rows[0][0].update(verified_complete=False, billing_status="pending")
    partial = report(plan, rows, specs)
    assert partial["status"] == "incomplete"
    assert partial["incomplete"] == {"retry": 1, "correction": 0}
    assert "net_rescues_on_verified_pairs" not in partial
    assert partial["settled_generator_microusd"]["retry"] is None


@pytest.mark.parametrize("intervention", ["same_solver_hint", "expert_continuation"])
def test_cross_arm_report_checks_registered_later_turn_allowance(intervention):
    plan, rows, specs = fixture()
    plan["intervention"] = intervention
    for row, _, _ in rows:
        if intervention == "expert_continuation" and row["experiment"]["arm"] == "correction":
            row["messages"].pop(1)
            row["model"] = specs[row["batch_id"]].slots[0][1]["model"] = "deepseek/deepseek-v4-pro-0813"
    for spec in specs.values():
        spec.slots[0][1].update(max_tokens=8192, max_run_tokens=65536)
    before = report(plan, rows, specs)
    assert "registered_later_turn_retries" not in before
    specs["correction-0"].slots[0][1]["budget_retry_tokens"] = 6144
    for observations in (rows, []):
        with pytest.raises(ValueError, match="later-turn retry allowances differ"):
            report(plan, observations, specs)
    specs["retry-0"].slots[0][1]["budget_retry_tokens"] = 6144
    matched = report(plan, rows, specs)
    assert matched.pop("registered_later_turn_retries") == [{"max_tokens": 6144, "assigned_sources": 1}]
    assert matched == before


def test_expert_origin_and_changed_tool_catalog_are_refused():
    plan, rows, specs = fixture()
    case = plan["cases"][0]
    case["source"]["student_model"] = "deepseek/deepseek-v4-pro-0813"
    for arm in ("retry", "correction"):
        batch = case[arm]["batch_id"]
        _, native_arm, repeat = specs[batch].slots[0]
        specs[batch].slots[0] = (source_case(case["source"]), native_arm, repeat)
    with pytest.raises(ValueError, match="student model"):
        report(plan, rows, specs)
    plan, rows, specs = fixture()
    rows[1][0]["tools"] = [{"type": "function", "function": {"name": "look_up"}}]
    with pytest.raises(ValueError, match="tools"):
        report(plan, rows, specs)


def test_hint_comparison_requires_original_student():
    plan, rows, specs = fixture()
    for row, _, _ in rows:
        specs[row["batch_id"]].slots[0][1]["model"] = row["model"] = "expert"
    with pytest.raises(ValueError, match="original student"):
        report(plan, rows, specs)


def test_plan_must_cover_every_source_in_each_named_batch():
    plan, rows, specs = fixture()
    other = source_case(plan["cases"][1]["source"])
    specs["retry-0"].slots.append((other, specs["retry-0"].slots[0][1], 1))
    with pytest.raises(ValueError, match="omits 1 of 2 registered sources in batch 'retry-0'"):
        report(plan, rows, specs)


def test_unknown_batch_and_repeat_order_are_refused():
    plan, rows, specs = fixture()
    del specs["correction-1"]
    with pytest.raises(ValueError, match="'correction-1', which is not among its frozen experiments"):
        report(plan, rows, specs)
    plan, rows, specs = fixture()
    plan["intervention"] = "repeat_control"
    with pytest.raises(ValueError, match="earlier repeat of one registered arm"):
        report(plan, rows, specs)


def test_reject_unpaired_receipts_or_duplicates():
    plan, rows, specs = fixture()
    with pytest.raises(ValueError, match="multiple trajectories"):
        report(plan, rows + [rows[0]], specs)
    specs["retry-0"].slots[0][1]["max_run_tokens"] += 1
    with pytest.raises(ValueError, match="allowances differ"):
        report(plan, rows, specs)
    rows[1][0]["messages"].pop(1)
    with pytest.raises(ValueError, match="context differs"):
        report(plan, rows, specs)
    plan["cases"].append(deepcopy(plan["cases"][0]))
    with pytest.raises(ValueError, match="duplicate native failed decision"):
        report(plan, rows, specs)


def test_expert_contrast_names_solver_change():
    plan, rows, specs = fixture()
    plan["intervention"] = "expert_continuation"
    for row, _, _ in rows:
        if row["experiment"]["arm"] == "correction":
            row["messages"].pop(1)
    with pytest.raises(ValueError, match="distinct expert"):
        report(plan, rows, specs)
    for row, _, _ in rows:
        if row["experiment"]["arm"] == "correction":
            specs[row["batch_id"]].slots[0][1]["model"] = row["model"] = "expert"
    assert report(plan, rows, specs)["verified_pairs_of_runs"] == 2


@pytest.mark.skipif(__import__("os").name != "posix", reason="native exports require POSIX private-file permissions")
@pytest.mark.parametrize("teacher_index", [0, 1])
def test_cli_reads_native_pack_and_private_snapshot(tmp_path, monkeypatch, capsys, teacher_index):
    import hashlib
    import json
    import sys
    from zipfile import ZipFile
    from lab_arena import collection_programs as programs
    from lab_arena.collection_experiment import load_experiment
    from scripts.collection_program_schedule import _pack
    from scripts.paired_recovery_report import main

    def write(path, obj):
        raw = json.dumps(obj).encode()
        path.write_bytes(raw)
        path.chmod(0o600)
        return hashlib.sha256(raw).hexdigest()

    source = fixture()[0]["cases"][0]["source"]
    source["scenario_id"] = f"P8-s{programs.BAND+400}"
    models = (programs.CLOSE, programs.FAR)
    offer = _pack(programs.program("C4", "P8", "base", source_kind="funded_failure"),
                  [source_case(source)], models, dict.fromkeys(models, 100000))
    spec = load_experiment(offer, {})
    write(tmp_path / "offer.json", offer)
    write(tmp_path / "prompt.json", {})
    write(tmp_path / "source.json", source)
    case = {"source_file": "source.json", "failure_type": "unsupported_claim"}
    directory = tmp_path / spec.batch_id
    directory.mkdir()
    archive = directory / ("1" * 64 + ".zip")
    run_ids = []
    with ZipFile(archive, "w") as z:
        z.writestr("metadata.json", json.dumps({"dataset_sha256": "dataset"}))
        for index, (_, arm, repeat) in enumerate(spec.slots):
            if arm["model"] != models[teacher_index]:
                continue
            label = "retry" if repeat == 1 else "correction"
            case[label] = {"batch_id": spec.batch_id, "slot": index, "arm_id": arm["id"]}
            row = fixture()[1][0][0]
            row.update(run_id=f"run_{repeat}", batch_id=spec.batch_id, slot=index,
                       scenario_id=source["scenario_id"], model=arm["model"],
                       settings_sha256=spec.settings_hash, verified_task_pass=repeat == 1)
            row["experiment"]["arm"] = arm["id"]
            run_ids.append(row["run_id"])
            z.writestr(f"trajectories/{row['run_id']}.jsonl", json.dumps(row))
    group = {"released": run_ids, "file": archive.name, "dataset_sha256": "dataset",
             "archive_sha256": hashlib.sha256(archive.read_bytes()).hexdigest()}
    snapshots = tmp_path / "snapshots"
    snapshots.mkdir()
    digest = write(snapshots / "temp", {"schema": "collection.private-export-index.v1",
                   "offers": {spec.batch_id: {source["scenario_id"]: group},
                              "pool-" + "0" * 64: {"unrelated": {"released": ["outside-the-plan"]}}}})
    (snapshots / "temp").rename(snapshots / (digest + ".json"))
    plan_path = tmp_path / "plan.json"
    write(plan_path, {"intervention": "repeat_control", "cases": [case],
                      "experiments": [{"manifest": "offer.json", "prompt": "prompt.json"}]})
    monkeypatch.setattr(sys, "argv", ["paired_recovery_report", str(plan_path), str(tmp_path), digest])
    main()
    out = json.loads(capsys.readouterr().out)
    assert out["status"] == "complete"
    assert "registered_later_turn_retries" not in out
    assert out["verified_pairs_of_runs"] == 1
    assert out["net_rescues_on_verified_pairs"] == -1
    assert out["net_rescues_per_correction_generator_dollar"] is None
