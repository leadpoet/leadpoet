"""Subnet training recipes retain real action and generator-policy distinctions."""
from copy import deepcopy
import json
import os
from pathlib import Path
import subprocess
import sys

import pytest

from lab_arena.collection_programs import TEACHERS
from scripts import freeze_sales_sandbox as freeze
from tests.lab_arena.sales_training_freeze_test import row


def action_row(run, passed, *, call_id="call-a", arguments='{"decision":"hold","count":1}', repeat=1):
    record = row(run, freeze.CLOSE, repeat, passed)
    record["provider_route"] = "same/route"
    record["messages"] = record["messages"][:2] + [
        {"role": "assistant", "content": "", "reasoning_content": "Check consent.",
         "tool_calls": [{"id": call_id, "type": "function", "function": {
             "name": "commit_plan", "arguments": arguments}}]},
        {"role": "tool", "tool_call_id": call_id, "content": "Recorded."},
        {"role": "assistant", "content": "Done."},
    ]
    record["label_turns"] = [2, 4]
    return record


def test_s2_rotates_within_model_then_falls_back_to_distinct_actions():
    from dataclasses import replace

    def run(name, passed, action, model=freeze.CLOSE):
        item = action_row(name, passed, arguments=json.dumps({"decision": action}))
        return replace(freeze.observation(item, 256), model=model)

    cases = [
        run("a", True, "hold"), run("b", True, "hold"), run("c", True, "wait", freeze.FAR),
        run("d", False, "send"), run("e", False, "send"), run("f", False, "hold"),
        run("g", False, "send"),
        replace(run("s", False, "hold", freeze.STUDENT), role="student", origin="hosted_quantized_student"),
    ]
    assert freeze.make_subnet_arms(reversed(cases), {})["S2"] == [
        {"chosen": "a", "rejected": "d"},
        {"chosen": "b", "rejected": "e"},
        {"chosen": "c", "rejected": "f"},
        {"chosen": "b", "rejected": "g"},
        {"chosen": "c", "rejected": "s"},
    ]


def test_s2_transport_ids_and_equivalent_json_are_not_different_actions():
    good = action_row("good", True)
    same = action_row("same", False, call_id="other-id", arguments=' { "count": 1, "decision": "hold" } ', repeat=2)
    same["messages"][-1]["content"] = "  Done.\n"
    changed = action_row("changed", False, arguments='{"decision":"release","count":1}', repeat=3)
    original = deepcopy([good, same, changed])
    observations = [freeze.observation(r, 256) for r in [good, same, changed]]
    assert observations[0].action_digest == observations[1].action_digest
    assert observations[0].action_digest != observations[2].action_digest
    assert freeze._same_actions(good["messages"], same["messages"])
    assert not freeze._same_actions(good["messages"], changed["messages"])
    arms = freeze.make_subnet_arms(observations, {}, distinct_pair_runs=set())
    assert arms["S2"] == [{"chosen": "good", "rejected": "changed"}]
    assert [good, same, changed] == original


def test_s2_equal_final_actions_do_not_hide_earlier_differences():
    start, middle, end = [{"role": "assistant", "content": text} for text in ("open", "hold", "close")]
    sequence = [start, middle, end]
    assert not freeze._same_actions(sequence, [start, start, end])
    assert not freeze._same_actions(sequence, [middle, end])
    assert not freeze._same_actions([middle, end], sequence)


@pytest.mark.parametrize("difference", ["model", "model_revision", "provider_route", "reasoning_effort", "repeat_group_id", "repeat"])
def test_s3_requires_one_frozen_generator_policy_and_distinct_draws(difference):
    rows = [action_row(f"run-{i}", i % 2 == 0, repeat=i + 1) for i in range(8)]
    changed = rows[-1]
    if difference == "reasoning_effort":
        changed["experiment"][difference] = "medium"
    elif difference == "repeat":
        changed["experiment"][difference] = 1
    else:
        changed[difference] = TEACHERS[0] if difference == "model" else "different"
    observations = [freeze.observation(r, 256) for r in rows]
    assert freeze.make_subnet_arms(observations, {}, distinct_pair_runs=set())["S3"] == []


@pytest.fixture
def reward_bundle(tmp_path, monkeypatch):
    rows = [action_row(f"run-{i}", i % 2 == 0, repeat=i + 1) for i in range(8)]
    monkeypatch.setattr(freeze, "packs", lambda *_: ((r, None, "archive") for r in rows))
    bundle = tmp_path / "freeze"
    manifest = freeze.freeze(tmp_path, bundle, snapshot="1" * 64)
    assert manifest["subnet_arm_counts"]["S3"]["examples"] == 1
    return bundle, rows, manifest


def test_s3_complete_same_policy_group_preserves_origin_when_materialized(tmp_path, monkeypatch, reward_bundle):
    bundle, rows, manifest = reward_bundle
    output = tmp_path / "S3.jsonl"
    reads = []
    read = freeze.read_member

    def track(archive, name):
        reads.append(name)
        return read(archive, name)

    def unexpected_comparison(*args):
        pytest.fail("rendering an existing reward group repeated preference analysis")

    monkeypatch.setattr(freeze, "_stripped_assistant_turn", unexpected_comparison)
    monkeypatch.setattr(freeze, "read_member", track)
    freeze.materialize(bundle, "S3", output)
    assert sorted(reads) == [f"runs/run-{i}.jsonl" for i in range(8)]
    group = json.loads(output.read_text())
    assert group["scenario_id"] == rows[0]["scenario_id"]
    assert len(group["members"]) == 8
    assert group["behavior"] == {
        "model": freeze.CLOSE, "model_revision": rows[0]["model_revision"],
        "provider_route": "same/route", "reasoning_effort": "low",
        "repeat_group_id": rows[0]["repeat_group_id"],
    }
    assert {m["reward"] for m in group["members"]} == {0, 1}
    assert tuple(manifest["arm_counts"]) == freeze.ARM_ORDER


def test_s3_rechecks_the_frozen_reward_against_the_source(reward_bundle):
    bundle, _, _ = reward_bundle
    recipe = json.loads((bundle / "arms" / "S3.jsonl").read_bytes())
    recipe["group"][0][1] = 0.5
    with freeze.open_bundle(bundle) as frozen:
        with pytest.raises(ValueError, match="subnet reward group"):
            list(frozen._examples("S3", freeze.encoded(recipe), False))


def test_s2_stops_comparing_when_the_final_actions_differ(tmp_path, monkeypatch):
    good = action_row("good", True)
    bad = action_row("bad", False, repeat=2)
    bad["messages"][-1]["content"] = "Cancelled."
    monkeypatch.setattr(freeze, "packs", lambda *_: ((r, None, "archive") for r in (good, bad)))
    bundle, output = tmp_path / "freeze", tmp_path / "S2.jsonl"
    freeze.freeze(tmp_path, bundle, snapshot="1" * 64)
    compared = []
    strip = freeze._stripped_assistant_turn

    def track(message):
        compared.append(message["content"])
        return strip(message)

    monkeypatch.setattr(freeze, "_stripped_assistant_turn", track)
    assert freeze.materialize(bundle, "S2", output) == 1
    assert sorted(compared) == ["Cancelled.", "Done."]
    assert json.loads(output.read_bytes())["rejected"]["messages"][-1]["content"] == "Cancelled."


def test_actual_inkling_consumer_confirms_transport_only_difference_is_identical():
    poet = os.getenv("COLLECTION_TEST_POET_REPO")
    tokenizer = os.getenv("COLLECTION_TEST_INKLING_TOKENIZER")
    if not poet or not tokenizer:
        pytest.skip("exact Poet checkout and pinned Inkling tokenizer required")
    good = action_row("good", True)
    same = action_row("same", False, call_id="other-id", arguments=' { "count": 1, "decision": "hold" } ')
    same["messages"][-1]["content"] = "  Done.\n"
    code = '''
import json,os,sys
from pathlib import Path
poet,tokenizer=map(Path,sys.argv[1:])
sys.path[:0]=[str(poet),str(poet/'node')]
os.environ['INKLING_TEMPLATE']=str(tokenizer/'chat_template.jinja')
from transformers import AutoTokenizer
import train_inkling
tok=AutoTokenizer.from_pretrained(tokenizer,local_files_only=True,trust_remote_code=False)
rows=json.load(sys.stdin)
examples=[list(train_inkling.prepared(tok,r,reasoning='strip')) for r in rows]
assert examples[0] and examples[0]==examples[1]
assert all(any(mask) for ids,mask in examples[0])
print('identical_tokenized_targets')
'''
    result = subprocess.run([sys.executable, "-B", "-c", code, poet, tokenizer],
        input=json.dumps([freeze.trainer_row(good), freeze.trainer_row(same)]),
        text=True, capture_output=True, timeout=60, check=True)
    assert result.stdout.strip() == "identical_tokenized_targets"
