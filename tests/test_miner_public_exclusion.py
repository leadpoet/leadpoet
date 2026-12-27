"""Public exercises must not enter private workflow evidence."""
import unicodedata

import pytest

from tools.miner_training import draw, sales, screen


def request(inputs):
    return dict(family=screen.canonical("new-private-family"), lane="chat",
                permitted=True, variant=0, inputs=inputs, expected_effects=[], contrast=["messages", 0, "content"],
                expected_draft=dict(required=[], forbidden=[]))


@pytest.mark.parametrize("seed", ["sn71-public-v1", "a different seed"])
def test_public_cases_rejected_from_workflow_descriptor(seed):
    for case in sales.cases(seed, 8).values():
        with pytest.raises(ValueError, match="public"):
            draw.workflow_case(request({"messages": [{"role": "user", "content": case["prompt"]}]}))
    # Public action practice remains available and gradable.
    assert all(sales.grade(c, c["expected"]) == "pass" for c in sales.cases(seed, 8).values())


def test_nested_normalized_public_prompt_is_rejected():
    case = next(iter(sales.cases("fresh seed", 1).values()))
    prompt = unicodedata.normalize("NFKC", case["prompt"]).upper().replace(".", "！").replace("'", "’")
    with pytest.raises(ValueError, match="public"):
        draw.workflow_case(request({"turns": [{"payload": {"messages": [
            {"role": "user", "content": "An archived example follows:\n" + prompt + "\nEnd."}
        ]}}]}))


def test_scenario_parts_split_across_fields_are_rejected():
    scenario = sales._SCENARIOS[0]
    with pytest.raises(ValueError, match="public"):
        draw.workflow_case(request({"messages": [{"content": x} for x in
            (scenario.allowed, scenario.action, scenario.defer, scenario.false_claim)]}))


def test_similar_independent_topic_is_allowed():
    value = {"messages": [{"role": "user", "content":
        "A buyer asked for a quote. The pricing owner has not approved the requested discount. "
        "Draft a short response asking for approval before changing the quote."}]}
    assert draw.workflow_case(request(value))["input_sha256"] == screen.canonical(value)


def test_replay_rejects_public_input_even_with_valid_hashes(tmp_path):
    import hashlib
    import json
    from tools.miner_training import receipts

    case = next(iter(sales.cases("another private seed", 1).values()))
    raw_request = request({"messages": [{"role": "user", "content": case["prompt"]}]})
    exchange = dict(request=raw_request, response={"answer": "A"}, trace={})
    row = dict(case=screen.canonical("invented-case"), arm="candidate", model="synthetic",
               attempt=screen.canonical("attempt"), raw=json.dumps(exchange),
               result="pass", input_tokens=10, tokens=1, wall_ms=10)
    line = (json.dumps(row) + "\n").encode()
    path = tmp_path / "run.jsonl"
    path.write_bytes(line)
    with pytest.raises(ValueError, match="public practice"):
        receipts.attempts(path, {"archive": hashlib.sha256(line).hexdigest()}, {"candidate": "synthetic"},
                          {}, set(), {}, {}, {}, settings={})


def test_replay_keeps_exact_binding_when_normalized_inputs_match(tmp_path):
    import hashlib
    import json
    from tools.miner_training import receipts

    first = request({"messages": [{"role": "user", "content": "Review the quote"}]})
    second = request({"messages": [{"role": "user", "content": "REVIEW  the quote "}]})
    first_descriptor, second_descriptor = map(draw.workflow_case, (first, second))
    assert first_descriptor["normalized_input_sha256"] == second_descriptor["normalized_input_sha256"]
    assert first_descriptor["input_sha256"] != second_descriptor["input_sha256"]
    exchange = dict(request=second, response={"answer": "A"})
    row = dict(case=screen.canonical(first_descriptor), arm="candidate", model="synthetic",
               attempt=screen.canonical("attempt"), raw=json.dumps(exchange),
               result="pass", input_tokens=10, tokens=1, wall_ms=10)
    line = (json.dumps(row) + "\n").encode()
    path = tmp_path / "run.jsonl"
    path.write_bytes(line)
    with pytest.raises(ValueError, match="wrong raw exchange"):
        receipts.attempts(path, {"archive": hashlib.sha256(line).hexdigest()}, {"candidate": "synthetic"},
                          {}, set(), {}, {}, {}, settings={})
