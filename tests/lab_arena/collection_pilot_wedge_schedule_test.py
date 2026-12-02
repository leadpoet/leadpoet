"""Pilot collection buys all intended train draws exactly once across existing packs."""

import json

from lab_arena import collection_programs as programs
from scripts import collection_program_schedule as schedule
from scripts.collection_review import write_new
from tests.lab_arena.collection_judge_test import PROMPT
from tests.lab_arena.collection_overnight_throughput_test import _install_fake_p9_sources


def test_wedge_finishes_first_wave_teacher_cohort_with_or_without_existing_packs(tmp_path, monkeypatch):
    _install_fake_p9_sources(monkeypatch)
    prompt = tmp_path / "prompt.json"
    write_new(prompt, PROMPT)
    offers = tmp_path / "offers"
    common = ["--family", "P9", "--prompt", str(prompt), "--inputs", str(tmp_path / "inputs"),
              "--directory", str(offers), "--champion-repo", str(tmp_path), "--poet-repo", str(tmp_path)]
    # Only ordinal zero has already bought the matched pair. Ordinal two has no owners.
    assert schedule.cli(["C2", "--recommended-caps", "--ordinal-count", "1", *common]) == 0
    before = {p.name: p.read_bytes() for p in offers.glob("pool-*.json")}
    assert schedule.cli(["pilot-wedge", "--ordinal-count", "1", *common]) == 0
    after = {p.name: p.read_bytes() for p in offers.glob("pool-*.json")}
    assert before.items() <= after.items()
    slots = [s for doc in after.values() for s in schedule.slot_keys(json.loads(doc))]
    assert len(slots) == len(set(slots))
    for ordinal in (0, 1, 2, 199):
        for band in (2, 3):
            draws = {(s[3], s[6]) for s in slots if s[4] == "expert"
                     and s[1] == f"P9-s{band * programs.BAND + ordinal}"}
            assert draws == {(m, r) for m in programs.TEACHERS for r in range(1, 5)}
    assert all(programs.is_eligible_training_ordinal(programs.identity(s[1])[2]) for s in slots)


def test_wedge_accepts_explicit_student_and_teacher_repeat_controls(tmp_path, monkeypatch):
    _install_fake_p9_sources(monkeypatch)
    prompt = tmp_path / "prompt.json"
    write_new(prompt, PROMPT)
    offers = tmp_path / "offers"
    assert schedule.cli(["pilot-wedge", "--family", "P9", "--student-model", programs.INKLING_STUDENT,
                         "--repeats", "4", "--ordinal-start", "400", "--ordinal-count", "1",
                         "--prompt", str(prompt), "--inputs", str(tmp_path / "inputs"),
                         "--directory", str(offers), "--champion-repo", str(tmp_path),
                         "--poet-repo", str(tmp_path)]) == 0
    for path in offers.glob("pool-*.json"):
        doc = json.loads(path.read_bytes())
        for arm in doc["arms"]:
            assert arm["repeats"] == (8 if arm["role"] == "student" else 4)
