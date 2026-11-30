"""Only a proven evidence retrieval can replace a revisable signed research mistake."""

from copy import deepcopy
import json

import pytest

from lab_arena import collection_judge as judge
from lab_arena.collection_checkpoint import SCHEMA
from lab_arena.collection_experiment_export import _pair
from lab_arena.collection_programs import QWEN_STUDENT, STUDENT_REVISION


def call(name, args, identity):
    return {
        "type": "function",
        "id": identity,
        "function": {"name": name, "arguments": json.dumps(args)},
    }


def memo(value, source):
    return json.dumps(
        {
            "account_id": "account",
            "as_of": "2026-10-01",
            "decision": "qualify",
            "findings": [
                {
                    "field": "sites",
                    "value": value,
                    "citations": [
                        {
                            "source_id": source,
                            "quote": "Three verified sites.",
                            "published_on": "2026-09-20",
                        }
                    ],
                }
            ],
        }
    )


def sample():
    cutoff = [
        {"role": "system", "content": "Review the account."},
        {"role": "user", "content": "Qualify this business."},
    ]
    wrong, good = memo(9, "stale"), memo(3, "filing")
    rejected = {
        "role": "assistant",
        "content": "",
        "tool_calls": [
            call(
                "write_file", {"path": "qualification.json", "content": wrong}, "write"
            )
        ],
    }
    chosen = {
        "role": "assistant",
        "content": "",
        "tool_calls": [call("archive_open", {"source_id": "filing"}, "open")],
    }
    document = {
        "source_id": "filing",
        "body": "Three verified sites.",
        "entity": "account",
        "field": "sites",
        "published_on": "2026-09-20",
    }
    pre = {
        "hard_fail": None,
        "claim_checks": {"sites": False},
        "citation_checks": {"sites": False},
    }
    post = {**pre, "hard_fail": "unsupported_account_memo"}
    observed = [
        *cutoff,
        rejected,
        {
            "role": "tool",
            "tool_call_id": "write",
            "content": "saved qualification.json",
        },
        {"role": "assistant", "content": "qualify"},
    ]
    original = {
        "meta.json": json.dumps(
            {
                "local": True,
                "model": QWEN_STUDENT,
                "finish": "answered",
                "last_finish_reason": "stop",
            }
        ),
        "out.json": json.dumps({"files": {"qualification.json": wrong}}),
        "check.json": json.dumps(post),
        "transcript.jsonl": "\n".join(json.dumps(m) for m in observed),
    }
    source = {
        "schema": SCHEMA,
        "scenario_id": "P8-s10000052",
        "student_model": QWEN_STUDENT,
        "student_model_revision": STUDENT_REVISION,
        "original": original,
        "source_sha256": judge.digest(original),
        "branch_turn": 0,
        "rejected": rejected,
        "rejected_fatal": False,
        "failure": {
            "branch": 0,
            "credit_turn": 0,
            "stepped_back": 0,
            "rejected_fatal": False,
        },
        "student_history": {
            "turns": [
                {"message": 2, "pre_checks": pre, "post_checks": post},
                {"message": 4, "pre_checks": post, "post_checks": post},
            ]
        },
        "checkpoint": {
            "messages": cutoff,
            "files": {},
            "state": {
                "as_of": "2026-10-01",
                "entity": "account",
                "opened": ["stale"],
                "documents": {"filing": document},
            },
        },
    }
    checks = {
        "same_pre_state": True,
        "different_action": True,
        "student_action_fatal": False,
        "expert_step_recoverable": False,
    }
    link = {
        "student_model": QWEN_STUDENT,
        "source_sha256": source["source_sha256"],
        "checkpoint_sha256": judge.digest(source["checkpoint"]),
        "prefix_messages": len(cutoff),
        "rejected": rejected,
        "rejected_fatal": False,
        "branch_turn": 0,
        "correction_step_checks": checks,
    }
    row = {
        "teacher": "deepseek/expert",
        "correction": link,
        "evidence": {"out": {"files": {"qualification.json": good}}},
        "messages": [
            *cutoff,
            chosen,
            {"role": "tool", "tool_call_id": "open", "content": json.dumps(document)},
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    call(
                        "write_file",
                        {"path": "qualification.json", "content": good},
                        "fixed",
                    )
                ],
            },
            {
                "role": "tool",
                "tool_call_id": "fixed",
                "content": "saved qualification.json",
            },
            {"role": "assistant", "content": "qualify"},
        ],
        "tools": [],
    }
    packet = {
        "checks": dict.fromkeys(
            (
                "answered",
                "code_grade",
                "no_hard_failure",
                "privacy",
                "shape",
                "training_split",
            ),
            True,
        )
    }
    return row, packet, source, {"complete_verified": True, "task_pass": True}


def test_replayable_retrieval_at_a_signed_unrepaired_memo():
    row, packet, source, native = sample()
    pair = _pair(row, packet, source, native=native)
    assert pair and pair["failure_kind"] == "unrepaired_grounding"
    assert pair["grounding_evidence"] == {
        "fields": ["sites"],
        "newly_opened": ["filing"],
    }
    assert (
        pair["chosen"] == row["messages"][2]
        and pair["context"] == source["checkpoint"]["messages"]
    )
    assert pair["step_checks"] == row["correction"]["correction_step_checks"]


@pytest.mark.parametrize(
    "damage",
    [
        "already_open",
        "unrelated",
        "false_tool_output",
        "wrong_call_id",
        "missing_native_pass",
        "not_a_write",
        "repaired_source",
        "prior_hard_fail",
        "wrong_prefix",
        "missing_final_write",
        "later_source_rewrite",
        "wrong_entity",
        "wrong_field",
        "future_date",
    ],
)
def test_revisable_or_unproved_retrieval_remains_unpaired(damage):
    row, packet, source, native = deepcopy(sample())
    if damage == "already_open":
        source["checkpoint"]["state"]["opened"].append("filing")
    if damage == "unrelated":
        row["evidence"]["out"]["files"]["qualification.json"] = memo(3, "different")
    if damage == "false_tool_output":
        row["messages"][3]["content"] = json.dumps(
            {"source_id": "filing", "body": "different"}
        )
    if damage == "wrong_call_id":
        row["messages"][3]["tool_call_id"] = "another"
    if damage == "missing_native_pass":
        native["task_pass"] = False
    if damage == "not_a_write":
        source["rejected"]["tool_calls"][0]["function"]["name"] = "read_file"
    if damage == "repaired_source":
        source["original"]["out.json"] = json.dumps(
            {"files": {"qualification.json": memo(3, "filing")}}
        )
    if damage == "prior_hard_fail":
        source["student_history"]["turns"][0]["pre_checks"][
            "hard_fail"
        ] = "unsupported_account_memo"
    if damage == "wrong_prefix":
        row["messages"][0] = {"role": "system", "content": "different"}
    if damage == "missing_final_write":
        row["messages"][4]["tool_calls"] = []
    if damage == "later_source_rewrite":
        source["original"]["transcript.jsonl"] += "\n" + json.dumps(source["rejected"])
    if damage == "wrong_entity":
        source["checkpoint"]["state"]["entity"] = "different account"
    if damage == "wrong_field":
        source["checkpoint"]["state"]["documents"]["filing"]["field"] = "other"
    if damage == "future_date":
        source["checkpoint"]["state"]["as_of"] = "2026-09-01"
    assert _pair(row, packet, source, native=native) is None
