import json
from types import SimpleNamespace

from lab_arena.collection_node_runs import native_assistant_sources


def test_nudge_keeps_terminal_empty_replies_with_the_correct_original_reasoning(tmp_path):
    # The native replay removes the empty action before Continue. Both actions
    # look identical after their exposed reasoning has been stripped.
    literal = [{"role": "system", "content": "sales"}, {"role": "user", "content": "qualify"},
               {"role": "assistant", "content": "", "reasoning_content": "first discarded thought"},
               {"role": "user", "content": "Continue."},
               {"role": "assistant", "content": "", "reasoning_content": "actual final thought"}]

    def reader(folder):
        rows = [json.loads(line) for line in (folder / "transcript.jsonl").read_text().splitlines()]
        retained = [rows[i] for i in (0, 1, 4)]
        lines = [{k: v for k, v in m.items() if k != "reasoning_content"} for m in retained]
        return {"lines": lines, "messages": [{"role": a["role"], "content": a["content"]} for a in lines],
                "turns": [2], "nudges": 1}

    (tmp_path / "transcript.jsonl").write_text("".join(json.dumps(x) + "\n" for x in literal))
    hist = reader(tmp_path)
    original, extra = native_assistant_sources(literal, hist, SimpleNamespace(history_of=reader), tmp_path)
    assert original == [literal[4]]
    assert extra["native_transcript"] == literal
    assert extra["native_assistant_message_indices"] == [4]


def test_old_complete_messages_keep_the_original_projection(tmp_path):
    reply = {"role": "assistant", "reasoning_content": "check the receipt", "content": "done"}
    assert native_assistant_sources([reply], {"turns": [0]}, None, tmp_path) == ([reply], {})
