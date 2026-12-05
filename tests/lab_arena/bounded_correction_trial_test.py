from io import BytesIO
from pathlib import Path
import json
import os
from zipfile import ZipFile

import pytest

from lab_arena import collection_programs as programs, ranked_cases, ranked_campaign
from lab_arena import collection_ranked_campaign as native
from scripts.collection_export_snapshots import _inkling_pair_runs
from scripts.collection_frontier_priority import choose, _released_mistakes
from scripts.collection_ranked_prospecting import preview
from scripts.collection_program_schedule import RECOMMENDED_CAPS_MICROUSD
from scripts.ranked_inkling_canary import InklingContract, verify_receipt


def test_only_the_new_canary_can_be_previewed():
    receipt, totals = preview("canary", bounded_actions=True)
    assert len(receipt["slots"]) == 2 and totals["maximum_inference_microusd"] == 11660000
    assert totals["scope_sha256"] == "55edf8cd773a9b670bc90be9744035acaec2b0868d0c28e4250c6601aafd06a0"
    with pytest.raises(ValueError, match="first matched pair"):
        preview("remainder", bounded_actions=True)


@pytest.mark.skipif(not os.getenv("LEADPOET_RANKED_HARNESS"), reason="requires pinned fixtures")
def test_all_matched_inputs_and_real_24_action_limit():
    harness = native.load_harness(Path(os.environ["LEADPOET_RANKED_HARNESS"]))
    for case in ranked_cases.cases(True):
        fixture = native.load_case(harness, case.market, case.seed, bounded_actions=True)
        for model in ranked_campaign.MODELS:
            paid = ranked_campaign.build_request(fixture, model, fixture.messages, fixture.response_format)
            mini = InklingContract.build_request(fixture, programs.INKLING_STUDENT, fixture.messages, fixture.response_format)
            assert (mini["messages"], mini["response_format"]) == (paid["messages"], paid["response_format"])
        assert "Send at most 24 tool calls per turn." in fixture.messages[0]["content"]
    def generate(request):
        calls = [{"name": "directory", "arguments": {}}] * 26
        return {"model": request["model"], "choices": [{"finish_reason": "stop", "message": {
            "content": json.dumps({"calls": calls}), "role": "assistant"}}],
            "usage": {"prompt_tokens": 1, "completion_tokens": 1}}
    assert native.run_case(fixture, ranked_campaign.SONNET, generate, public_actions=True)["finish"] == "invalid_actions"


@pytest.mark.skipif(not os.getenv("LEADPOET_RANKED_HARNESS"), reason="requires pinned fixtures")
def test_mini_replays_the_bounded_input_and_rejects_a_changed_receipt():
    harness = native.load_harness(Path(os.environ["LEADPOET_RANKED_HARNESS"]))
    case = ranked_cases.cases(True)[0]
    fixture = native.load_case(harness, case.market, case.seed, bounded_actions=True)
    original = []

    def submit(request):
        response = {"model": request["model"], "usage": {"prompt_tokens": 10, "completion_tokens": 8},
                    "choices": [{"finish_reason": "stop", "message": {"role": "assistant", "content":
                        json.dumps({"calls": [{"name": "submit", "arguments": {"slots": []}}]})}}]}
        original.append({"request_sha256": ranked_campaign.digest(request), "response": response})
        return response

    grade = native._run_case(fixture, programs.INKLING_STUDENT, submit, InklingContract, True)
    assert verify_receipt(harness, {"grade": grade, "turns": original}) == 0
    original[0]["request_sha256"] = "f" * 64
    with pytest.raises(ValueError, match="diverged"):
        verify_receipt(harness, {"grade": grade, "turns": original})


def test_export_counts_only_released_original_inkling_pairs():
    case = {"scenario_id": "s", "source_sha256": "original-source"}
    group = {"released": ["one", "repeat", "held", "other"], "diagnostic_runs": {"held": "privacy"}}
    with ZipFile(BytesIO(), mode="w") as z:
        for rid in group["released"]:
            pair = dict(case, run_id=rid, student_model=programs.INKLING_STUDENT if rid != "other" else "expert")
            z.writestr(f"pairs/{rid}.jsonl", json.dumps(pair))
        assert _inkling_pair_runs(z, group, case) == ["one", "repeat"]
        with pytest.raises(ValueError, match="bind"):
            _inkling_pair_runs(z, group, dict(case, source_sha256="other-source"))


def test_distinct_repair_precedes_repeats_and_is_not_promoted_twice():
    from tests.lab_arena.collection_frontier_priority_test import pack, QWEN
    one = pack(QWEN)
    sid = one["cases"][0]
    repair = dict(one, collection="C4", mistakes={sid: "mistake"})
    packs = {"ordinary": one, "a": repair, "b": repair}
    rows = [(b,i,2,RECOMMENDED_CAPS_MICROUSD[QWEN]) for b in packs for i in (0,1)]
    picks, _ = choose(packs, rows, set(), 1)
    assert len(picks) == 1 and picks[0]["b"] == "a"
    assert not choose(packs, rows, set(), 1, attempted={"mistake"})[0]
    assert not choose(packs, [(b,i,0 if (b,i)==("b",0) else rank,cap) for b,i,rank,cap in rows], set(), 2)[0]


def test_export_proof_checks_pointer_and_excludes_diagnostic_pairs(tmp_path):
    from hashlib import sha256
    group = {"inkling_decision_sha256":"one", "file":"verified.zip","inkling_pair_runs":["r"],"released":["r"]}
    packs = {"batch":{"mistakes":{"s":"one", "t":"two"}}}
    snapshot = {"offers":{"batch":{"s":group,"t":dict(group, inkling_decision_sha256="two", diagnostic_runs={"r":"excluded"})}}}
    frozen = json.dumps(snapshot).encode()
    pin = sha256(frozen).hexdigest()
    (tmp_path/"snapshots").mkdir()
    (tmp_path/"current.json").write_text(json.dumps({"snapshot":pin}))
    path = tmp_path/"snapshots"/(pin+".json")
    path.write_bytes(frozen)
    path.chmod(0o600)
    (tmp_path/"current.json").chmod(0o600)
    assert _released_mistakes(packs,tmp_path) == {"one"}
    path.write_bytes(b"{}")
    with pytest.raises(ValueError, match="changed"):
        _released_mistakes(packs,tmp_path)
