"""Multiple reconcilers can discover the same failure before either publishes its panel."""
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier
import json

from lab_arena import collection_programs as programs
from scripts import collection_program_schedule as schedule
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
    gate = Barrier(2)
    def publish(panel):
        gate.wait(timeout=5)
        return schedule.publish([panel], PROMPT, offers, (tmp_path/"inputs", inputs))
    with ThreadPoolExecutor(2) as executor:
        entries = list(executor.map(publish, panels))
    assert sum(item["slots"] for result in entries for item in result) == 12
    saved = [json.loads(p.read_bytes()) for p in offers.glob("pool-*.json")]
    assert sorted(len(pack["cases"]) for pack in saved) == [1, 2]
    assert sorted(c["source_sha256"] for pack in saved for c in pack["cases"]) == sorted(c["source_sha256"] for c in cases)
    assert all(pack["max_slots"]==len(pack["cases"])*4 and pack["budget_microusd"]==len(pack["cases"])*sum(a["repeats"]*a["budget_microusd"] for a in pack["arms"]) for pack in saved)
    before = {p.name:p.read_bytes() for p in offers.glob("pool-*.json")}
    for panel in panels:
        schedule.publish([panel], PROMPT, offers, (tmp_path/"inputs", inputs))
    assert before == {p.name:p.read_bytes() for p in offers.glob("pool-*.json")}
