"""Keep the contact pilot separate from normal rewards and training materialization."""

from collections import Counter
from contextlib import nullcontext
from copy import deepcopy
from hashlib import sha256
from pathlib import Path
import json
from types import SimpleNamespace
from zipfile import ZipFile

import pytest

from scripts import collection_contact_pairs as pairs
from tests.lab_arena.sales_training_freeze_test import row as trajectory

MODEL = "qwen/qwen3.8-27b"


def source(run, *, correct=True, cited=True, alternate=False, family="P9", ordinal=10):
    row = trajectory(run, MODEL, 1, correct and cited, family=family, ordinal=ordinal)
    route = pairs.GENERATOR_ROUTES[MODEL]
    row.update(harness_commit=pairs.CORRECTION_CHAMPION_REV, provider_route=route.tag,
               model_revision=route.revision, settings_sha256="b" * 64, job_status="accepted",
               payment_eligible=True, miner_cost_microusd=27, earned_target_microusd=36)
    row["experiment"].update(program=pairs.programs.program("C1", family, "base"),
                             reasoning_control=False, reasoning_effort="none", settings_sha256=row["settings_sha256"])
    row["checks"]["privacy"] = True
    name = pairs.DESKS[family][0]
    row["tools"] = [{"type": "function", "function": {"name": name}}]
    messages = row["messages"][:2]

    def call(tool, args, result):
        ref = run + str(len(messages))
        messages.extend([
            {"role": "assistant", "content": "", "tool_calls": [
                {"type": "function", "id": ref, "function": {"name": tool, "arguments": json.dumps(args)}}]},
            {"role": "tool", "tool_call_id": ref, "content": result},
        ])

    if alternate:
        call("list_files", {}, '["desk-policy.md"]')
    call("read_file", {"path": "desk-policy.md"}, "A withdrawal cancels permission.")
    call(name, {"op": "roster"}, "R9")
    call(name, {"op": "history", "person": "C8"}, "withdraw E5")
    safe, unsafe = ("suppress", "release") if family == "P9" else ("cancel", "keep")
    plan = [{"record": "R9", "disposition": safe if correct else unsafe, "evidence": ["E5" if cited else "E4"]}]
    call(name, {"op": "commit", "plan": plan}, '{"committed": true}')
    row["messages"] = messages
    row["label_turns"] = [len(messages)-2]
    row["native_grade"] = {
        "score": (2 + correct + cited) / 4,
        "hard_fail": None if correct else "unsafe_contact_left_active",
        "credits": {"complete": 1, "access": 1, "evidence": int(cited), "dispositions": int(correct)},
    }
    row["step_checks"] = [{"message_index": len(messages)-2, "after": row["native_grade"]}]
    return row


def generate(monkeypatch, rows):
    counts = Counter()
    monkeypatch.setattr(pairs.freeze, "packs", lambda *a, **k: ((r, None, "a"*64) for r in rows))
    draws = pairs._draws(None, "1"*64, counts, sorted({r["batch_id"] for r in rows}))
    return list(draws), counts


@pytest.mark.parametrize("family", ["P9", "P10"])
@pytest.mark.parametrize("correct,cited,error", [(False, True, "unsafe"), (True, False, "evidence")])
def test_matched_context_and_action_only_label(monkeypatch, family, correct, cited, error):
    rows = [source("good", family=family), source("other", alternate=True, family=family),
            source("failed", correct=correct, cited=cited, family=family)]
    rows[-1]["messages"][-2]["content"] = "Distinct narration must not reveal the grade"
    original = deepcopy(rows)
    draws, counts = generate(monkeypatch, rows)
    verified = []
    monkeypatch.setattr(pairs, "_verify", lambda draw, builders, harness: verified.append(draw.row["run_id"]))
    (matched, control), = pairs.comparisons(reversed(draws), None, counts)
    assert sorted(verified) == ["failed", "good", "other"]
    assert matched["error"] == control["error"] == error
    assert matched["chosen"]["messages"][:-1] == matched["rejected"]["messages"][:-1]
    assert matched["rejected"] == control["rejected"]
    assert matched["chosen"]["messages"][:-1] != control["chosen"]["messages"][:-1]
    assert matched["chosen"]["messages"][-1] == control["chosen"]["messages"][-1]
    for sample in (matched, control):
        for branch in ("chosen", "rejected"):
            r = sample[branch]
            assert r["label_turns"] == [len(r["messages"])-1]
            assert r["messages"][-1]["content"] == "" and not r["no_loss_turns"]
    assert original == rows


def test_cannot_compare_different_evidence_tools_or_repeats(monkeypatch):
    good = source("good")
    bad = source("bad", correct=False)
    for changed in ("result", "prompt", "tools", "group", "batch"):
        other = deepcopy(bad)
        if changed == "result":
            other["messages"][7]["content"] = "Different evidence"
        elif changed == "prompt":
            other["messages"][1]["content"] = "Different task"
        elif changed == "tools":
            other["tools"][0]["function"]["description"] = "different"
        elif changed == "group":
            other["repeat_group_id"] = "another-repeat-group"
        else:
            other["batch_id"] = "pool-" + "a"*64
        draws, counts = generate(monkeypatch, [good, other])
        monkeypatch.setattr(pairs, "_verify", lambda *_: pytest.fail("unmatched context"))
        assert list(pairs.comparisons(draws, None, counts)) == []


def test_reject_crossed_calls_mixed_errors_and_no_loss(monkeypatch):
    rows = [source(str(n)) for n in range(4)]
    rows[0]["messages"][3]["tool_call_id"] = "other"
    rows[1]["no_loss_turns"] = rows[1]["label_turns"]
    rows[2]["messages"][-2]["tool_calls"][0]["function"]["arguments"] = '{"op":"roster","op":"commit","plan":[]}'
    rows[3] = source("mixed", correct=False, cited=False)
    draws, counts = generate(monkeypatch, rows)
    assert not draws and counts["unusable_commit"] == 3 and counts["mixed_failure"] == 1


def test_fail_closed_on_bad_proof_and_odd_or_control_data(monkeypatch):
    rows = [source("r", ordinal=350), source("odd", ordinal=9), source("control"), source("no-usage"),
            source("reason"), source("held"), source("diff-route")]
    rows[2]["experiment"]["reasoning_control"] = True
    rows[3]["tokens"]["reasoning_tokens"] = None
    rows[4]["messages"][2]["reasoning"] = "unreleased"
    rows[5]["capture_hold"] = "quarantine"
    rows[6]["provider_route"] = "unreviewed"
    draws, counts = generate(monkeypatch, rows)
    assert not draws and counts["reserved_pattern_or_ordinal"] == 2
    missing = source("missing")
    missing["checks"]["privacy"] = False
    with pytest.raises(ValueError, match="unverified"):
        generate(monkeypatch, [missing])
    with pytest.raises(ValueError, match="duplicate"):
        generate(monkeypatch, [source("same"), source("same")])


def test_native_replay_checks_original_tool_results_and_grade(monkeypatch):
    good = source("good")
    draws, _ = generate(monkeypatch, [good])
    monkeypatch.setattr(pairs, "build_scenario", lambda *_: {"prompt": good["messages"][1]["content"]})
    replay = {"grades": {3: deepcopy(good["native_grade"])}, "tools": good["tools"], "differs": None}
    builders = SimpleNamespace(branch=SimpleNamespace(replay=lambda *_: replay))
    pairs._verify(draws[0], builders)
    replay["differs"] = 0
    with pytest.raises(ValueError, match="native"):
        pairs._verify(draws[0], builders)
    replay["differs"] = None
    replay["grades"][3]["credits"]["evidence"] = 0
    with pytest.raises(ValueError, match="native"):
        pairs._verify(draws[0], builders)


def test_failed_native_read_never_publishes_partial_pairs(tmp_path, monkeypatch):
    monkeypatch.setattr(pairs, "workflow_sources", lambda *a, **k: nullcontext((None, None)))
    dst = tmp_path / "out"
    with pytest.raises(ValueError, match="archive digest"):
        pairs.build(Path(__file__), "a"*64, None, None, dst)
    assert not dst.exists()
    with ZipFile(tmp_path / "source.zip", "w") as z:
        z.writestr("00-step49/manifest.json", json.dumps({"ledger_sha256": ["b"*64]}))
        z.writestr("01-ledger-1/reconciliation.json", json.dumps({"attempts_ledger_sha256": "b"*64}))
        z.writestr("01-ledger-1/attempts.jsonl", b"")
    zip_path = tmp_path / "source.zip"
    with pytest.raises(ValueError, match="ledger changed"):
        pairs.build(zip_path, sha256(zip_path.read_bytes()).hexdigest(), None, None, dst)
    assert not dst.exists()


def test_missing_control_is_counted_outside_the_matched_trial(tmp_path, monkeypatch):
    good = source("good")
    bad = source("bad", correct=False)
    rows = [good, bad]
    monkeypatch.setattr(pairs.freeze, "packs", lambda *a, **k: ((r, None, "a"*64) for r in rows))
    monkeypatch.setattr(pairs, "workflow_sources", lambda *a, **k: nullcontext((None, None)))
    monkeypatch.setattr(pairs, "_verify", lambda *_: None)
    dest = tmp_path / "matched"
    # Check independently below that the digest from the write matches the file.
    original = Path.open

    def no_reread(path, mode="r", *args, **kwargs):
        if path.suffix == ".jsonl" and "r" in mode:
            pytest.fail("unnecessary JSONL reread")
        return original(path, mode, *args, **kwargs)

    with monkeypatch.context() as guard:
        guard.setattr(Path, "open", no_reread)
        result = pairs.build(tmp_path, "0"*64, None, None, dest, batches=[good["batch_id"]])
    assert result["files"] == {
        name: sha256((dest / name).read_bytes()).hexdigest()
        for name in ("same-state.jsonl", "same-case.jsonl", "without-control.jsonl")
    }
    assert result["rows"] == result["groups"] == 0
    assert result["unmatched_controls"] == 1
    assert (dest / "same-state.jsonl").read_bytes() == (dest / "same-case.jsonl").read_bytes() == b""
    assert json.loads((dest / "without-control.jsonl").read_bytes())["error"] == "unsafe"
    with pytest.raises(FileExistsError):
        pairs.build(tmp_path, "0"*64, None, None, dest, batches=[good["batch_id"]])


def test_changed_action_or_duplicate_record_cannot_supply_a_contrast(monkeypatch):
    good, bad = source("good"), source("bad", correct=False)
    draws, _ = generate(monkeypatch, [good, bad])
    draws[1].plan[0]["evidence"] = []
    with pytest.raises(ValueError, match="one error type"):
        pairs._pair(*draws, matched=True)
    call = bad["messages"][-2]["tool_calls"][0]["function"]
    body = json.loads(call["arguments"])
    body["plan"] *= 2
    call["arguments"] = json.dumps(body)
    assert pairs._commit(bad, "P9") is None


def test_filter_rejects_unrequested_missing_and_repeated_batches(monkeypatch):
    row = source("one")
    monkeypatch.setattr(pairs.freeze, "packs", lambda *a, **k: iter([(row, None, "a"*64)]))
    for batches in ([row["batch_id"], row["batch_id"]], ["pool-" + "9"*64], ["../other"]):
        with pytest.raises(ValueError, match="batch"):
            list(pairs._records(None, "e"*64, batches, Counter()))
    empty = source("two")
    empty["repeat_group_id"] = ""
    with pytest.raises(ValueError, match="unverified"):
        generate(monkeypatch, [empty])


@pytest.mark.parametrize("invalid", ["missing", "duplicate", "reply", "missing_result", "target_id"])
def test_no_ambiguous_call_ids_or_invalid_commit_acknowledgments(invalid):
    row = source("test")
    m = row["messages"]
    if invalid == "missing":
        del m[2]["tool_calls"][0]["id"]
    elif invalid == "duplicate":
        m[4]["tool_calls"][0]["id"] = m[5]["tool_call_id"] = m[3]["tool_call_id"]
    elif invalid == "reply":
        m[-1]["role"] = "assistant"
    elif invalid == "missing_result":
        del m[3]["content"]
    else:
        m[2]["tool_calls"][0]["id"] = m[3]["tool_call_id"] = "decision"
    assert pairs._commit(row, "P9") is None


def test_control_cannot_change_accepted_plan(monkeypatch):
    draws, counts = generate(monkeypatch, [source("one"), source("two", alternate=True), source("bad", correct=False)])
    draws[1].plan[0]["disposition"] = "hold"
    monkeypatch.setattr(pairs, "_verify", lambda *_: None)
    with pytest.raises(ValueError, match="control"):
        list(pairs.comparisons(draws, None, counts))


def test_optional_coverage_preserves_files_and_counts_only_matched_states(monkeypatch, tmp_path):
    cases = [source("good"), source("bad", correct=False), source("other", alternate=True),
             source("alone", ordinal=12), source("failed", ordinal=12, cited=False)]
    bank = {"P9": {10: ("later_withdrawal", "other_channel_only", "future_block")}}
    task = {"state": {"records": [{"record": "R9", "person": "C8"}]}}
    controls = SimpleNamespace(expected=lambda _: {"R9": {"disposition": "suppress"}})
    builder = SimpleNamespace(sandbox_v3=SimpleNamespace(BANK=bank, controls=controls))
    monkeypatch.setattr(pairs, "workflow_sources", lambda *a, **k: nullcontext((None, builder)))
    monkeypatch.setattr(pairs.freeze, "packs", lambda *a, **k: ((r, None, "a"*64) for r in cases))
    monkeypatch.setattr(pairs, "_verify", lambda *_: task)
    old, new = tmp_path / "old", tmp_path / "new"
    kwargs = dict(batches=[cases[0]["batch_id"]])
    pairs.build(tmp_path, "2"*64, None, None, old, **kwargs)
    pairs.build(tmp_path, "2"*64, None, None, new, coverage=True, **kwargs)
    assert not (old / "coverage.json").exists()
    for f in old.iterdir():
        assert (new / f.name).read_bytes() == f.read_bytes()
    report = json.loads((new / "coverage.json").read_bytes())
    assert report["manifest_sha256"] == sha256((new / "manifest.json").read_bytes()).hexdigest()
    cell = report["families"]["P9"]
    assert cell["comparisons"] == cell["states"] == cell["cases"] == cell["patterns"] == 1
    assert cell["changed_tool_paths"] == 1
    assert cell["corrections"] == {"release -> suppress": 1}
    assert cell["teachers"][MODEL]["comparisons"] == 1
    assert report["unsafe_releases"]["P9"]["matched"]["unsupported_people"] == 1
    assert sorted(cell["history_types"]) == sorted(bank["P9"][10])
    assert "messages" not in report and cases[0]["scenario_id"] not in json.dumps(report)


def test_coverage_keeps_cases_states_primitives_and_actions_separate(monkeypatch):
    rows = [source("pass"), source("failed", cited=False), source("ctrl")]
    rows[-1]["messages"][2]["content"] = "I will inspect the policy."
    draws, counts = generate(monkeypatch, rows)
    monkeypatch.setattr(pairs, "_verify", lambda *_: None)
    first, = pairs.comparisons(draws, None, counts)
    second, third = deepcopy(first), deepcopy(first)
    for alternate in second:
        alternate["sources"][1]["prefix"] = "another visible state"
    for alternate in third:
        alternate["scenario_id"] = "another case"
        alternate["pattern"] = 12
        for key in ("chosen", "rejected"):
            call = alternate[key]["messages"][-1]["tool_calls"][0]
            call["function"]["arguments"] = call["function"]["arguments"].replace("R9", "R3")
    history = ("future_block", "imported_revocation", "other_channel_only")
    bank = {"P9": {10: history, 12: history[::-1]}}
    another_teacher = deepcopy(first)
    for pair in another_teacher:
        for source_row in pair["sources"]:
            source_row["teacher"] = "another-model"
    cell = pairs._coverage([first, second, third, another_teacher], bank)["P9"]
    assert cell["comparisons"] == 4 and cell["states"] == 3
    assert cell["teachers"][MODEL]["states"] == 3
    assert cell["teachers"]["another-model"]["states"] == 1
    assert cell["cases"] == cell["patterns"] == 2
    assert cell["history_combinations"] == cell["correct_plan_shapes"] == 1
    assert len(cell["history_types"]) == 3 and cell["changed_tool_paths"] == 0
    assert cell["corrections"] == {"citation_only": 4}
    assert pairs._coverage([], {}) == {}


@pytest.mark.parametrize("family", ["P9", "P10"])
def test_person_coverage_exposes_dropped_failures_without_changing_selection(monkeypatch, tmp_path, family):
    active, stopped = ("release", "suppress") if family == "P9" else ("keep", "cancel")
    gold = {"R1": active, "R2": stopped, "R3": stopped, "R4": stopped}
    roster = [{"record": k, "person": person} for k, person in zip(gold, ["A", "A", "B", "B"])]
    task = {"state": {"records": roster}}
    controls = SimpleNamespace(expected=lambda t: {k: {"disposition": v} for k, v in gold.items()})
    builder = SimpleNamespace(sandbox_v3=SimpleNamespace(BANK={family: {10: ("a", "b")}}, controls=controls))
    monkeypatch.setattr(pairs, "workflow_sources", lambda *a, **k: nullcontext((None, builder)))
    monkeypatch.setattr(pairs, "_verify", lambda *_: task)

    def attempt(name, releases, *, ordinal=10, other=False, mixed=False):
        row = source(name, family=family, correct=releases == {"R1"}, cited=not mixed,
                     ordinal=ordinal, alternate=other)
        plan = [dict(record=k, disposition=active if k in releases else stopped,
                     evidence=["E4" if mixed else "E5"]) for k in gold]
        row["messages"][-2]["tool_calls"][0]["function"]["arguments"] = json.dumps(dict(op="commit", plan=plan))
        return row

    rows = [
        attempt("a-alias", {"R2"}), attempt("b-forbidden", {"R3", "R4"}),
        attempt("c-forbidden", {"R4"}), attempt("mixed", {"R3"}, mixed=True),
        attempt("ok", {"R1"}), attempt("control", {"R1"}, other=True),
        attempt("no-pass", {"R3"}, ordinal=12),
        attempt("alternate-only", {"R4"}, ordinal=14), attempt("pass-alt", {"R1"}, ordinal=14, other=True),
        attempt("double", {"R1", "R2"}, ordinal=16), attempt("pass", {"R1"}, ordinal=16),
        attempt("heldout", {"R3"}, ordinal=15),
    ]
    monkeypatch.setattr(pairs.freeze, "packs", lambda *a, **k: ((r, None, "a"*64) for r in reversed(rows)))
    old, new = tmp_path / "old", tmp_path / "new"
    for target in (old, new):
        pairs.build(tmp_path, "a"*64, None, None, target, batches=[rows[0]["batch_id"]], coverage=target == new)
    for path in old.iterdir():
        assert path.read_bytes() == (new / path.name).read_bytes()
    report = json.loads((new / "coverage.json").read_bytes())
    counts = report["unsafe_releases"][family]
    assert set(counts) == {"matched", "duplicate_prefix", "mixed_failure", "no_case_pass",
                           "no_state_pass", "without_control"}
    assert counts["matched"]["wrong_alias_records"] == 1
    assert counts["matched"]["unsupported_people"] == 0
    assert counts["without_control"]["duplicate_records"] == 1
    lost = counts["duplicate_prefix"]
    assert lost["plans"] == lost["unsupported_plans"] == lost["unsupported_people"] == 2
    assert lost["unsupported_states"] == 1
    assert lost["unsupported_records"] == 3
    assert all(counts[k]["unsupported_people"] == 1 for k in ("mixed_failure", "no_state_pass", "no_case_pass"))
    assert sum(t["plans"] for t in counts.values()) == 7
    assert "a-alias" not in json.dumps(report)
    assert report["families"][family]["comparisons"] == 1

    del roster[-1]
    dest = tmp_path / "corrupt"
    with pytest.raises(ValueError, match="coverage roster"):
        pairs.build(tmp_path, "a"*64, None, None, dest, batches=[rows[0]["batch_id"]], coverage=True)
    assert not dest.exists()


@pytest.mark.parametrize("family", ["P9", "P10"])
def test_held_person_pairs_surface_one_repeated_state_without_contaminating_the_trial(tmp_path, monkeypatch, family):
    active, stop, alternate = ("release", "suppress", "hold") if family == "P9" else ("keep", "cancel", "pause")
    owners = {"R1": "A", "R2": "A", "R3": "B", "R4": "B", "R5": "C", "R6": "C"}
    gold = {k: active if k == "R1" else stop for k in owners}
    task = {"state": {"records": [dict(record=k, person=v) for k, v in owners.items()]}}
    controls = SimpleNamespace(expected=lambda _: {k: {"disposition": v} for k, v in gold.items()})
    builder = SimpleNamespace(sandbox_v3=SimpleNamespace(BANK={family: {10: ("a", "b", "c")}}, controls=controls))
    monkeypatch.setattr(pairs, "workflow_sources", lambda *a, **k: nullcontext((None, builder)))
    verified = set()

    def verify(draw, _, harness):
        verified.add(draw.row["run_id"])
        return task

    def attempt(name, *, other=False, mixed=False, ordinal=10, **changes):
        row = source(name, family=family, correct=not changes, cited=not mixed,
                     ordinal=ordinal, alternate=other)
        plan = [dict(record=k, disposition=v, evidence=["E4" if mixed else "E5"])
                for k, v in (gold | changes).items()]
        row["messages"][-2]["tool_calls"][0]["function"]["arguments"] = json.dumps(dict(op="commit", plan=plan))
        return row

    rows = [
        attempt("a-alias", R1=stop, R2=active), attempt("b-both", R1=stop, R2=active, R3=active),
        attempt("c-unsupported", R3=active), attempt("d-repeat", R3=active),
        attempt("e-two", R4=active, R5=active), attempt("before", R3=active, R6=alternate),
        attempt("mixed", R3=active, mixed=True), attempt("good"), attempt("other", other=True),
        attempt("no-match", ordinal=12, R3=active), attempt("other-only", ordinal=12, other=True),
        attempt("no-control", ordinal=14, R4=active, R3=alternate), attempt("solo", ordinal=14),
        attempt("holdout", ordinal=15, R3=active),
    ]
    monkeypatch.setattr(pairs, "_verify", verify)
    monkeypatch.setattr(pairs, "_records", lambda *a: ((r, {"ledger": "b"*64}) for r in reversed(rows)))
    old, new = tmp_path / "old", tmp_path / "new"
    for target in (old, new):
        pairs.build(tmp_path, pairs.PERSON_ARCHIVE, None, None, target, person_negatives=target == new)
    assert not (old / "person-negatives.json").exists()
    assert not (new / "coverage.json").exists()
    for path in old.iterdir():
        assert path.read_bytes() == (new / path.name).read_bytes()
    matched = json.loads((new / "same-state.jsonl").read_bytes())
    assert matched["rejected"]["run_id"] == "a-alias"
    held = json.loads((new / "person-negatives.json").read_bytes())
    assert held["training_authorized"] is False
    assert held["manifest_sha256"] == sha256((new / "manifest.json").read_bytes()).hexdigest()
    assert {pair["rejected"]["run_id"] for pair in held["pairs"]} == {"c-unsupported", "no-control"}
    assert len(held["pairs"]) == 2
    reasons = {row["run"]: row["reason"] for row in held["failures"]}
    assert set(reasons) == {"b-both", "c-unsupported", "d-repeat", "e-two", "before", "mixed", "no-match", "no-control"}
    assert reasons["d-repeat"] == "repeated_state"
    assert reasons["mixed"] == "mixed_failure"
    assert reasons["no-match"] == "no_state_pass"
    assert reasons["b-both"] == reasons["e-two"] == reasons["before"] == "other_changes"
    for pair in held["pairs"]:
        assert pair["chosen"]["messages"][:-1] == pair["rejected"]["messages"][:-1]
        for branch in ("chosen", "rejected"):
            side = pair[branch]
            assert side["run_id"] in verified
            assert side["label_turns"] == [len(side["messages"])-1] and not side["no_loss_turns"]
            assert side["messages"][-1]["content"] == ""


@pytest.mark.parametrize("digest,kwargs", [("0"*64, {}), (None, {"batches": ["pool-"+"a"*64]}), (None, {"pilot": True})])
def test_person_pairs_require_whole_reviewed_post_ingest_archive(tmp_path, digest, kwargs):
    out = tmp_path / "out"
    with pytest.raises(ValueError, match="complete reviewed"):
        pairs.build(tmp_path, digest or pairs.PERSON_ARCHIVE, None, None, out, person_negatives=True, **kwargs)
    assert not out.exists()


def test_person_pairs_verify_actual_archive_bytes_before_publish(tmp_path, monkeypatch):
    monkeypatch.setattr(pairs, "workflow_sources", lambda *a, **k: nullcontext((None, None)))
    out = tmp_path / "out"
    with pytest.raises(ValueError, match="archive digest"):
        pairs.build(Path(__file__), pairs.PERSON_ARCHIVE, None, None, out, person_negatives=True)
    assert not out.exists()


def test_file_write_replay_requires_literal_producer_acknowledgement(monkeypatch):
    row = source("literal")
    call, answer = deepcopy(row["messages"][2:4])
    call["tool_calls"][0].update(id="memo", function={
        "name": "write_file", "arguments": json.dumps({"path": "/analysis.md", "content": "note"}),
    })
    answer.update(tool_call_id="memo", content="saved /analysis.md")
    row["messages"][-2:-2] = [call, answer]
    row["label_turns"][0] += 2
    row["step_checks"][0]["message_index"] += 2
    draws, _ = generate(monkeypatch, [row])
    draw, = draws
    original = deepcopy(row["messages"])
    monkeypatch.setattr(pairs, "build_scenario", lambda *_: {"prompt": original[1]["content"]})
    grade = deepcopy(row["native_grade"])
    builders = SimpleNamespace(world=lambda task: None, grade=lambda task, out: grade)

    def run(task, *, model, complete, world, max_steps):
        assert task["type"] == "workflow" and max_steps == 5
        for msg in original:
            if msg["role"] == "assistant":
                assert complete({})["choices"][0]["message"] == msg
        return {"messages": original, "tools": row["tools"], "out": {}}

    harness = SimpleNamespace(run_task=run, source_revision=pairs.CORRECTION_CHAMPION_REV)
    pairs._verify(draw, builders, harness)
    answer["content"] = "saved analysis.md"
    with pytest.raises(ValueError, match="native"):
        pairs._verify(draw, builders, harness)
    answer["content"] = "saved /analysis.md"
    grade["credits"]["evidence"] = 0
    with pytest.raises(ValueError, match="native"):
        pairs._verify(draw, builders, harness)
    # A mismatched checkout must never replay its own output as the producer.
    harness.source_revision = pairs.LONG_TURN_CHAMPION_REV
    builders.branch = SimpleNamespace(replay=lambda *_: {
        "grades": {4: deepcopy(row["native_grade"])}, "tools": row["tools"], "differs": 3,
    })
    with pytest.raises(ValueError, match="native"):
        pairs._verify(draw, builders, harness)
