"""Historical source replay across a newly reserved selection range."""
from collections import Counter
from copy import deepcopy
from zipfile import ZipFile
import json

import pytest

from lab_arena import collection_programs as programs
from lab_arena.collection_experiment import load_experiment
from lab_arena.collection_training_eligibility import DESK_CONFLICT, ORIGINAL_DESKS
from scripts import collection_daily_case_map as case_map
from scripts import collection_program_schedule as schedule
from scripts import freeze_sales_sandbox as freezer
from tests.lab_arena.collection_export_snapshots_test import FIRST, lab, private
from tests.lab_arena.collection_judge_test import PROMPT
from tests.lab_arena.sales_training_freeze_test import row


def retired(scenario):
    program = programs.program("C2", "P9", "brief", registry_sha256=ORIGINAL_DESKS["P9"][0])
    models = (programs.CLOSE, programs.FAR)
    return schedule._pack(program, [{"scenario_id": scenario}], models, dict.fromkeys(models, 35000))


def test_watcher_can_parse_original_manifest_without_admitting_it():
    raw = retired("P9-s20000200")
    with pytest.raises(ValueError, match="roster"):
        load_experiment(raw, PROMPT)
    spec = load_experiment(raw, PROMPT, for_archive=True)
    assert spec.raw == raw and spec.slots[0][0]["scenario_id"] == raw["cases"][0]["scenario_id"]
    invalid = deepcopy(raw)
    invalid['cases'][0]['scenario_id'] = "P10-s20000200"
    with pytest.raises(ValueError):
        load_experiment(invalid, PROMPT, for_archive=True)


def test_live_watch_entry_keeps_other_packs_exporting(lab):
    raw = retired("P9-s20000200")
    batch = load_experiment(raw, PROMPT, for_archive=True).batch_id
    private(lab.root / "prompt.json", PROMPT)
    private(lab.root / "paid" / "offers" / (batch + ".json"), raw)
    lab.jobs[batch] = []
    lab.add(batch, "original", case="P9-s20000200", status="running")
    lab.add(FIRST, "sibling")
    result = lab.tick()
    assert result["released"] == 1 and result["pending"] == 1
    assert lab.index()[FIRST]["P7-s1"]["released"] == ["sibling"]


def test_reserved_sources_survive_a_freeze_as_diagnostics_only(tmp_path, monkeypatch):
    historical = row("retired", freezer.CLOSE, 1, True, family="P9", variant="brief", ordinal=200)
    program = retired(historical["scenario_id"])["program"]
    historical["experiment"]["program"] = program
    entry = programs.program_entry(program)
    historical["builder_commit"] = entry["builder"]
    historical["split"]["manifest_sha256"] = entry["partition"][7:]
    reserved = row("reserved", freezer.CLOSE, 1, True, family="P9", ordinal=399)
    good = row("sibling", freezer.CLOSE, 1, True, family="P9", ordinal=400)
    def archive(*_):
        for item in (historical, reserved, good):
            yield item, None, "original-archive"
    monkeypatch.setattr(freezer, "packs", archive)
    monkeypatch.setattr(case_map, "packs", archive)
    with pytest.raises(ValueError, match="program identity"):
        freezer.observation(reserved, 256)
    bundle = tmp_path/"freeze"
    m = freezer.freeze(tmp_path, bundle, snapshot="a"*64)
    assert m["training_eligible_runs"] == 1 and m["diagnostic_runs"] == {
        DESK_CONFLICT: 1, "reserved_dev_ordinal": 1,
    }
    with ZipFile(bundle/"sources.zip") as z:
        for item in (historical, reserved):
            assert json.loads(z.read("diagnostics/runs/"+item["run_id"]+".jsonl")) == item
        assert json.loads(z.read("runs/sibling.jsonl")) == good
    for arm in [*m["arm_counts"], *m["subnet_arm_counts"]]:
        directory = bundle/"arms"
        rows = (directory/(arm+".jsonl")).read_text()
        assert '"retired"' not in rows and '"reserved"' not in rows
    reasons = Counter()
    counts, _, _ = case_map.released_counts(tmp_path, "a"*64, reasons)
    assert reasons == m["diagnostic_runs"] and sum(v["excluded"] for v in counts.values()) == 2
    reserved["experiment"]["case_pattern"] += 1
    with pytest.raises(ValueError, match="program identity"):
        freezer.freeze(tmp_path, tmp_path/"invalid", snapshot="a"*64)
