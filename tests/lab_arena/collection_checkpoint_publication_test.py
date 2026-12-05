"""Multiple reconcilers can discover the same failure before either publishes its panel."""
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier
import json

import pytest

from lab_arena import collection_programs as programs
from lab_arena import collection_ranked_spec
from lead_order_vault import icp_fit
from scripts import collection_program_schedule as schedule
from scripts.collection_review import write_new
from tests.lab_arena.collection_overnight_throughput_test import _install_fake_p9_sources
from tests.lab_arena.collection_judge_test import PROMPT


def test_concurrent_panels_only_purchase_one_copy_per_decision_and_keep_new_siblings(tmp_path, monkeypatch):
    entry, split = _install_fake_p9_sources(monkeypatch)
    source_docs = [
        {"scenario_id": f"P9-s2000000{ordinal}", "student_model": "source",
         "checkpoint_sha256": f"{ordinal:064x}", "rejected": {"role":"assistant","content":"incorrect"}}
        for ordinal in (1, 2, 3)
    ]
    cases = [programs.source_case(source) for source in source_docs]
    inputs = {case["source_sha256"]: source for case, source in zip(cases, source_docs)}
    inputs[entry["partition"]] = split
    program = programs.program("C4", "P9", "brief", source_kind="funded_failure")
    legacy = (programs.FAR, "nvidia/nemotron-3.5-super-vl")
    fast = ("deepseek/deepseek-v4.1-flash-1017", programs.CLOSE)
    panels = [schedule._pack(program, selected, models, schedule.RECOMMENDED_CAPS_MICROUSD)
              for selected, models in ((cases[:2], legacy), (cases[1:], fast))]
    offers = tmp_path/"offers"
    offers.mkdir()
    ranked, ranked_id, _ = collection_ranked_spec.plan()
    measurements = {ranked_id: ranked, icp_fit.batch_id(): icp_fit.manifest()}
    for batch, raw in measurements.items():
        write_new(offers / (batch + ".json"), raw)
    gate = Barrier(2)
    def publish(panel):
        gate.wait(timeout=5)
        return schedule.publish([panel], PROMPT, offers, (tmp_path/"inputs", inputs))
    with ThreadPoolExecutor(2) as executor:
        entries = list(executor.map(publish, panels))
    assert sum(item["slots"] for result in entries for item in result) == 12
    saved = [json.loads(p.read_bytes()) for p in offers.glob("pool-*.json") if p.stem not in measurements]
    for batch, raw in measurements.items():
        assert json.loads((offers / (batch + ".json")).read_bytes()) == raw
    assert sorted(len(pack["cases"]) for pack in saved) == [1, 2]
    assert sorted(c["source_sha256"] for pack in saved for c in pack["cases"]) == sorted(c["source_sha256"] for c in cases)
    assert all(pack["max_slots"]==len(pack["cases"])*4 and pack["budget_microusd"]==len(pack["cases"])*sum(a["repeats"]*a["budget_microusd"] for a in pack["arms"]) for pack in saved)
    before = {p.name:p.read_bytes() for p in offers.glob("pool-*.json")}
    for panel in panels:
        schedule.publish([panel], PROMPT, offers, (tmp_path/"inputs", inputs))
    assert before == {p.name:p.read_bytes() for p in offers.glob("pool-*.json")}


def test_changed_measurement_cannot_hide_an_existing_slot(tmp_path):
    raw, batch, _ = collection_ranked_spec.plan()
    raw["cases"][0]["scenario_id"] = "P9-s20000001"
    write_new(tmp_path / (batch + ".json"), raw)
    with pytest.raises(ValueError, match="frozen experiment"):
        schedule.publish([], PROMPT, tmp_path, (tmp_path / "inputs", {}))


def test_measurement_under_wrong_batch_name_blocks_publication(tmp_path):
    write_new(tmp_path / ("pool-" + "0" * 64 + ".json"), icp_fit.manifest())
    with pytest.raises(ValueError, match="batch identity"):
        schedule.publish([], PROMPT, tmp_path, (tmp_path / "inputs", {}))


def test_bounded_reconcile_rotates_between_p8_p9_brief_and_review(tmp_path):
    from hashlib import sha256
    from zipfile import ZipFile
    from lab_arena.collection_experiment import load_experiment

    offers, exports, inputs = (tmp_path/name for name in ("offers", "exports", "inputs"))
    offers.mkdir()
    (exports/"snapshots").mkdir(parents=True)
    roster = {}
    for family in ("P8","P9"):
        for band, variant in ((2,"brief"),(3,"review")):
            ids = [f"{family}-s{band * programs.BAND + i}" for i in (0,2,4,6)]
            raw = schedule._pack(programs.program("C2",family,variant),
                                 [{"scenario_id":sid} for sid in ids],
                                 (programs.CLOSE, programs.FAR), schedule.RECOMMENDED_CAPS_MICROUSD)
            raw["followups"] = ["C4"]
            batch = load_experiment(raw,PROMPT).batch_id
            write_new(offers/(batch+".json"), raw)
            (exports/batch).mkdir()
            roster[batch] = {}
            for sid in ids:
                key=sha256(sid.encode()).hexdigest()
                archive=exports/batch/(key+".zip")
                row=dict(verified_complete=True, verified_task_pass=True, scenario_id=sid,
                         run_id=sid, model=programs.CLOSE, experiment=dict(program=raw["program"],role="expert",repeat=1))
                with ZipFile(archive,'w') as z:z.writestr("trajectories/"+sid+".jsonl",json.dumps(row))
                archive.chmod(0o600)
                roster[batch][sid]=dict(file=archive.name,dataset_sha256="sha256:"+key,
                                        archive_sha256=sha256(archive.read_bytes()).hexdigest(),released=[sid])
    blob=json.dumps({"offers":roster}).encode()
    key=sha256(blob).hexdigest()
    snapshot=exports/"snapshots"/(key+".json");snapshot.write_bytes(blob);snapshot.chmod(0o600)
    write_new(exports/"current.json",{"snapshot":key})
    previous=set()
    for _ in range(2):
        reviewed=schedule.stage_followups(directory=offers,inputs=inputs,exports=exports,
             prompt=PROMPT,database=None,objects=None,collections="C3,C2",max_cases=4)
        current={r["scenario"] for r in reviewed}
        assert {programs.identity(s)[:2] for s in current} == {
            ("P8","brief"),("P8","review"),("P9","brief"),("P9","review")}
        assert current.isdisjoint(previous)
        previous=current
