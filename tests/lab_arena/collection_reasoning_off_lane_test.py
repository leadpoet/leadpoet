"""Training-lane generation runs with reasoning off; evaluation and pass-rate arms keep reasoning on."""

from copy import deepcopy
from types import SimpleNamespace

import pytest

from lab_arena import collection_experiment as xp
from lab_arena import collection_programs as v3
from lab_arena.collection_generation import REASONING_OFF_EFFORT, arm_reasoning
from lab_arena.collection_intake import CORRECTION_PAIRS
from lab_arena.collection_training_eligibility import (
    ANTHROPIC_OUTPUT,
    EXPORT_EXCLUSION_FIELD,
    row_training_exclusion,
    REASONING_ON_OUTPUT,
    reasoning_extraction_exclusion,
    training_export_exclusion,
)
from lab_arena.evaluation_request_options import REASONING_OFF
from scripts.collection_program_schedule import _arm_effort, _pack, slot_keys
from tests.lab_arena.collection_judge_test import PROMPT

KIMI, FLASH, NEMOTRON = "moonshotai/kimi-k3.1-pro", "deepseek/deepseek-v4.1-flash-1017", "nvidia/nemotron-3.5-super-vl"
FUNDED = {"scenario_id": "P10-s30000000", "source_sha256": "sha256:" + "a" * 64, "decision_sha256": "sha256:" + "b" * 64}


def test_off_effort_sends_openrouters_off_switch_and_other_efforts_are_unchanged():
    assert arm_reasoning(REASONING_OFF_EFFORT, True) == REASONING_OFF["reasoning"] == {"enabled": False}
    assert arm_reasoning(REASONING_OFF_EFFORT, False) == {"enabled": False}
    assert arm_reasoning("low", True) == {"effort": "low", "exclude": False}
    assert arm_reasoning("high", False) == {"effort": "high", "exclude": True}


def test_the_off_switch_is_admitted_by_operations_and_the_standing_vault_chat_check():
    from lab_arena import operations
    from lead_order_vault.provider_inference import chat_reasoning

    checked = operations.validate_operation_request("openrouter.chat", {
        "model": v3.CLOSE, "messages": [{"role": "user", "content": "x"}], "max_tokens": 64,
        "reasoning": {"enabled": False}})
    assert checked["reasoning"] == {"enabled": False}
    assert chat_reasoning({"enabled": False}, 8192)
    assert not chat_reasoning({"enabled": False, "effort": "low"}, 8192)


def test_the_attested_training_path_pins_the_effort_shape_so_the_registered_pair_keeps_low():
    import json
    from lead_order_vault.provider_inference import InferenceError, _validate_openrouter_body

    def body(reasoning):
        doc = {"model": FLASH, "messages": [{"role": "user", "content": "x"}], "max_tokens": 64,
               "usage": {"include": True}, "reasoning": reasoning,
               "provider": {"only": ["particle-ai/us/flex"], "zdr": True, "allow_fallbacks": False}}
        return json.dumps(doc).encode(), doc

    with pytest.raises(InferenceError, match="training_settings_invalid"):
        _validate_openrouter_body(*body({"enabled": False}), training=True)
    for pair in CORRECTION_PAIRS:
        for model in pair:
            assert v3.arm_efforts("C4", model, pair) == ("low",)


@pytest.mark.parametrize("model", sorted(v3.REASONING_OFF_TEACHERS))
def test_correction_teachers_that_can_turn_reasoning_off_default_to_off(model):
    other = next(m for m in v3.TEACHERS if m != model)
    assert v3.arm_efforts("C4", model, (model, other))[0] == REASONING_OFF_EFFORT
    # Earlier frozen correction manifests keep loading.
    assert "low" in v3.arm_efforts("C4", model, (model, other))


def test_routes_that_refuse_or_force_reasoning_and_all_evaluation_arms_keep_reasoning_on():
    assert v3.MISTRAL_LARGE not in v3.REASONING_OFF_TEACHERS
    assert v3.INKLING_SMALL not in v3.REASONING_OFF_TEACHERS
    assert v3.arm_efforts("C4", v3.MISTRAL_LARGE, (v3.MISTRAL_LARGE, v3.CLOSE)) == ("low",)
    for model in v3.TEACHERS:
        for collection in ("C1", "C2"):
            assert v3.arm_efforts(collection, model, v3.TEACHERS) == ("low",)
        for collection in v3.EFFORT_MEASUREMENTS:
            assert v3.arm_efforts(collection, model, v3.TEACHERS) == ("high",)


def test_c4_pack_freezes_off_for_capable_teachers_and_low_for_mistral():
    doc = v3.program("C4", "P10", "review", source_kind="funded_failure")
    models = [v3.CLOSE, v3.MISTRAL_LARGE]
    raw = _pack(doc, [FUNDED], models, dict.fromkeys(models, 100_000))
    assert {a["model"]: a["reasoning_effort"] for a in raw["arms"]} == {v3.CLOSE: "none", v3.MISTRAL_LARGE: "low"}
    spec = xp.load_experiment(raw, PROMPT)
    # The same correction frozen before this change still loads, under its own batch.
    legacy = deepcopy(raw)
    for arm in legacy["arms"]:
        arm["reasoning_effort"] = "low"
    assert xp.load_experiment(legacy, PROMPT).batch_id != spec.batch_id
    # An arm cannot select off for a route that refused it.
    refused = deepcopy(raw)
    refused["arms"][1]["reasoning_effort"] = "none"
    with pytest.raises(ValueError, match="registered arm effort"):
        xp.load_experiment(refused, PROMPT)


def test_correction_identity_is_unchanged_so_no_decision_is_bought_twice():
    from scripts.collection_program_schedule import _correction_key

    doc = v3.program("C4", "P10", "review", source_kind="funded_failure")
    models = [KIMI, NEMOTRON]
    new = _pack(doc, [FUNDED], models, dict.fromkeys(models, 180_000))
    legacy = deepcopy(new)
    for arm in legacy["arms"]:
        arm["reasoning_effort"] = "low"
    assert _correction_key(new, FUNDED) == _correction_key(legacy, FUNDED)
    assert {key[5] for key in slot_keys(new)} == {"none"}


def test_c3_mini_student_keeps_reasoning_on_unless_a_window_selects_off():
    assert v3.arm_efforts("C3", v3.INKLING_STUDENT, [v3.INKLING_STUDENT]) == ("low", "none")
    assert _arm_effort("C3", v3.INKLING_STUDENT, [v3.INKLING_STUDENT]) == "low"
    assert _arm_effort("C3", v3.INKLING_STUDENT, [v3.INKLING_STUDENT], "none") == "none"
    assert v3.arm_efforts("C3", v3.QWEN_STUDENT, [v3.QWEN_STUDENT]) == ("low",)
    with pytest.raises(ValueError, match="off-capable student"):
        _arm_effort("C3", v3.QWEN_STUDENT, [v3.QWEN_STUDENT], "none")
    # Teachers never take the student switch.
    assert _arm_effort("C1", v3.CLOSE, v3.TEACHERS, "none") == "low"


def test_experiment_arm_accepts_none_and_rejects_unknown_efforts():
    doc = v3.program("C4", "P10", "review", source_kind="funded_failure")
    models = [v3.CLOSE, v3.FAR]
    raw = _pack(doc, [FUNDED], models, dict.fromkeys(models, 100_000))
    assert {a["reasoning_effort"] for a in xp.load_experiment(raw, PROMPT).raw["arms"]} == {"none"}
    for effort in ("off", "minimal", None):
        invalid = deepcopy(raw)
        invalid["arms"][0]["reasoning_effort"] = effort
        with pytest.raises(ValueError):
            xp.load_experiment(invalid, PROMPT)


@pytest.mark.parametrize("effort,sent", [("none", {"enabled": False}), ("low", {"effort": "low", "exclude": False})])
def test_meter_sends_each_arms_frozen_reasoning(effort, sent):
    seen = []

    def dispatch(request, body):
        seen.append(body["reasoning"])
        return {"id": request, "model": v3.CLOSE,
                "usage": {"completion_tokens": 5, "completion_tokens_details": {"reasoning_tokens": 0}}}

    arm = {"model": v3.CLOSE, "max_tokens": 8192, "max_run_tokens": 65536, "max_steps": 32,
           "reasoning_effort": effort, "capture_reasoning": True}
    meter = xp.ExperimentMeter(SimpleNamespace(model_call=dispatch, versions={v3.CLOSE: "fixture"}), arm)
    meter.model_call("generate-1", {"model": v3.CLOSE, "max_tokens": 8192, "reasoning": {"effort": "low"}})
    assert seen == [sent]
    assert meter.calls[0]["usage"]["completion_tokens_details"] == {"reasoning_tokens": 0}


def _row(model=v3.CLOSE, reasoning=0, **extra):
    return {"run_id": "r", "scenario_id": "P10-s30000000", "model": model,
            "tokens": {"reasoning_tokens": reasoning}, **extra}


@pytest.mark.parametrize("row,reason", [
    (_row(), None),
    (_row(reasoning=1), REASONING_ON_OUTPUT),
    (_row(reasoning=None), REASONING_ON_OUTPUT),  # unknown usage never passes as zero
    ({"run_id": "r", "scenario_id": "P10-s30000000", "model": v3.CLOSE}, REASONING_ON_OUTPUT),
    (_row(model="anthropic/claude-fable-5.2"), ANTHROPIC_OUTPUT),
    (_row(model="~Anthropic/claude-opus-5.5"), ANTHROPIC_OUTPUT),
    (_row(model=None), ANTHROPIC_OUTPUT),
])
def test_training_export_keeps_only_zero_reasoning_open_model_rows(row, reason):
    assert reasoning_extraction_exclusion(row) == reason
    assert training_export_exclusion(row) == reason


def test_an_earlier_exclusion_still_wins_over_the_reasoning_filter():
    assert training_export_exclusion(_row(sampled_privacy=True)) == "sampled_privacy"
    assert training_export_exclusion(_row(reasoning=7, training_exclusion="prior")) == "prior"


def test_final_freeze_excludes_reasoning_on_rows_from_archives_built_before_the_filter(tmp_path, monkeypatch):
    import json
    from zipfile import ZipFile
    from scripts import freeze_sales_sandbox as f
    from tests.lab_arena.sales_training_freeze_test import row

    off = row("off", f.CLOSE, 1, True)
    on = row("on", f.FAR, 1, True)
    on["tokens"] = {"reasoning_tokens": 812}  # an unstamped row from an earlier archive
    unknown = row("unknown", f.CLOSE, 2, True)
    del unknown["tokens"]
    monkeypatch.setattr(f, "packs", lambda *_: ((r, None, "private") for r in (off, on, unknown)))
    m = f.freeze(tmp_path, tmp_path / "frozen", snapshot="a" * 64)
    assert m["training_eligible_runs"] == 1
    assert m["diagnostic_runs"] == {REASONING_ON_OUTPUT: 2}
    with ZipFile(tmp_path / "frozen" / "sources.zip") as z:
        assert [n for n in z.namelist() if n.startswith("runs/")] == ["runs/off.jsonl"]
        assert json.loads(z.read("diagnostics/runs/on.jsonl")) == on


def _trajectory(run, **extra):
    return {"run_id": run, "scenario_id": "P10-s30000000", "model": v3.CLOSE, "model_revision": "pinned",
            "provider_route": "deepinfra/fp8", "tokens": {"reasoning_tokens": 0}, "partial": False,
            "unanswered": False, "verified_task_pass": run.endswith("pass"), "final_turn_present": True,
            "judgment_status": "complete", "messages": [{"role": "assistant", "content": "x"}],
            "label_turns": [0], "no_loss_turns": [], "repeat_group_id": "g", **extra}


def test_every_archive_writer_marks_reasoning_on_and_anthropic_rows_excluded(tmp_path):
    """write_exports, write_dataset trajectories and snapshot builds all write through TrajectoryArchive."""
    import json
    from zipfile import ZipFile
    from lab_arena.collection_trajectories import TrajectoryArchive

    rows = [
        _trajectory("off-pass"), _trajectory("off-fail"),
        _trajectory("on-pass", tokens={"reasoning_tokens": 300}),
        _trajectory("anthropic-fail", model="anthropic/claude-sonnet-5.5"),
    ]
    pair = {"chosen": {"role": "assistant", "content": "x"}}
    with ZipFile(tmp_path / "a.zip", "w") as z:
        archive = TrajectoryArchive(z)
        for row in rows:
            archive.write(row, pair)
        archive.finish()
    with ZipFile(tmp_path / "a.zip") as z:
        names = set(z.namelist())
        on = json.loads(z.read("trajectories/on-pass.jsonl"))
        anthropic = json.loads(z.read("trajectories/anthropic-fail.jsonl"))
        preferences = [json.loads(line) for line in z.read("preferences.jsonl").splitlines()]
    assert on[EXPORT_EXCLUSION_FIELD] == REASONING_ON_OUTPUT
    assert anthropic[EXPORT_EXCLUSION_FIELD] == ANTHROPIC_OUTPUT
    # training_exclusion still means "unusable as a source or measurement"; these rows are not.
    assert "training_exclusion" not in on and row_training_exclusion(on) is None
    assert {"pairs/off-pass.jsonl", "pairs/off-fail.jsonl",
            "diagnostics/pairs/on-pass.jsonl", "diagnostics/pairs/anthropic-fail.jsonl"} <= names
    assert not {"pairs/on-pass.jsonl", "pairs/anthropic-fail.jsonl"} & names
    assert [(p["chosen"]["path"], p["rejected"]["path"]) for p in preferences] == [
        ("trajectories/off-pass.jsonl", "trajectories/off-fail.jsonl")]


@pytest.mark.parametrize("kwargs", [
    {"publish": False, "qualification": None},
    {"publish": False, "qualification": {"test": True}, "full_trajectories": True},
])
def test_write_dataset_pricing_measurement_needs_a_qualified_pilot_pair_count(tmp_path, kwargs):
    from lab_arena.collection_experiment_export import write_dataset

    spec = SimpleNamespace(raw={"mode": "pilot", "payment_rule": "fixed"}, batch_id="b" * 64)
    with pytest.raises(ValueError, match="pricing measurement"):
        write_dataset(spec, None, None, tmp_path / "x.zip", pricing_measurement=True, **kwargs)
    assert not (tmp_path / "x.zip").exists()



@pytest.mark.parametrize("measurement", [False, True])
def test_qualified_correction_pairs_are_filtered_unless_only_measured(measurement):
    """The pairs-only path of write_dataset (collection_batch corrections --qualification)."""
    from lab_arena.collection_experiment_export import _pair_exclusion

    def calls(reasoning):
        return [{"usage": {"completion_tokens": 9, "completion_tokens_details": {"reasoning_tokens": reasoning}}}]

    job = {"model": v3.CLOSE, "generator_calls": 1}
    assert _pair_exclusion(job, calls(0), pricing_measurement=measurement) is None
    expected = None if measurement else REASONING_ON_OUTPUT
    assert _pair_exclusion(job, calls(120), pricing_measurement=measurement) == expected
    assert _pair_exclusion(job, [{"usage": {}}], pricing_measurement=measurement) == expected
    anthropic = dict(job, model="anthropic/claude-sonnet-5.5")
    assert _pair_exclusion(anthropic, calls(0), pricing_measurement=measurement) == (
        None if measurement else ANTHROPIC_OUTPUT)


def test_freeze_keeps_restatements_of_reasoning_on_teachers_out_of_training(tmp_path, monkeypatch):
    from zipfile import ZipFile
    from scripts import freeze_sales_sandbox as f
    from tests.lab_arena.sales_training_freeze_test import row

    off, on = row("off-pass", f.CLOSE, 1, True), row("on-pass", f.FAR, 1, True)
    on["tokens"] = {"reasoning_tokens": 512}
    monkeypatch.setattr(f, "packs", lambda *_: ((r, None, "private") for r in (off, on)))
    student = row("unused", v3.QWEN_STUDENT, 1, True, student=True)
    of_on_teacher = dict(student, run_id="restate-on", teacher_run_id="on-pass")
    unmeasured = dict(student, run_id="restate-unknown", teacher_run_id="off-pass")
    del unmeasured["tokens"]  # real local node records report no reasoning-token count
    m = f.freeze(tmp_path, tmp_path / "frozen", snapshot="a" * 64, restated=[of_on_teacher, unmeasured])
    assert m["diagnostic_restatements"] == {REASONING_ON_OUTPUT: 2}
    with ZipFile(tmp_path / "frozen" / "sources.zip") as z:
        names = set(z.namelist())
    assert {"diagnostics/restatements/restate-on.jsonl", "diagnostics/restatements/restate-unknown.jsonl"} <= names
    assert not any(n.startswith("restatements/") for n in names)


def test_a_reasoning_excluded_correction_still_counts_as_repairing_its_decision():
    import json
    from io import BytesIO
    from zipfile import ZipFile
    from scripts.collection_export_snapshots import _inkling_pair_runs

    case = {"scenario_id": "s", "source_sha256": "src"}
    group = {"released": ["off", "on", "private", "untagged"], "diagnostic_runs": {"private": "privacy"}}
    with ZipFile(BytesIO(), mode="w") as z:
        z.writestr("pairs/off.jsonl", json.dumps(dict(case, run_id="off", student_model=v3.INKLING_STUDENT)))
        for rid, mark in (("on", REASONING_ON_OUTPUT), ("private", REASONING_ON_OUTPUT), ("untagged", None)):
            z.writestr(f"diagnostics/pairs/{rid}.jsonl", json.dumps(dict(case, run_id=rid, student_model=v3.INKLING_STUDENT)))
            z.writestr(f"trajectories/{rid}.jsonl", json.dumps({"run_id": rid, EXPORT_EXCLUSION_FIELD: mark}))
        assert _inkling_pair_runs(z, group, case) == ["off", "on"]


def _student_pair(rejected, **extra):
    from tests.lab_arena.sales_training_freeze_test import row
    from scripts import freeze_sales_sandbox as f

    run = row(extra.pop("run", "fork"), f.FAR, 1, True)
    run["experiment"]["role"] = "continuation"
    run["experiment"]["program"].update(collection="C4", source_kind="funded_failure")
    run["messages"].insert(2, {"role": "assistant", "content": "<think>student plan</think>look up",
                               "reasoning_content": "student plan"})
    run["messages"].insert(3, {"role": "user", "content": "result"})
    run["label_turns"] = [len(run["messages"]) - 1]
    pair = dict(run_id=run["run_id"], scenario_id=run["scenario_id"], split=run["split"],
                context=run["messages"][:-1], chosen=run["messages"][-1], rejected=rejected, tools=[],
                student_model=f.CLOSE, expert_model=f.FAR, source_sha256="aa", checkpoint_sha256="bb",
                step_checks={"same_pre_state": True}, **extra)
    return run, pair


def test_student_reasoning_is_stripped_from_context_and_rejected_but_actions_stay():
    from lab_arena.collection_training_eligibility import strip_pair_reasoning

    call = {"id": "c", "type": "function", "function": {"name": "send", "arguments": "{}"}}
    _, pair = _student_pair({"role": "assistant", "content": "<think>why</think> send now",
                             "reasoning": "why", "reasoning_details": [{"type": "reasoning.text"}],
                             "tool_calls": [call]})
    out = strip_pair_reasoning(pair)
    assert out["rejected"] == {"role": "assistant", "content": "send now", "tool_calls": [call]}
    student_turn = out["context"][2]
    assert student_turn == {"role": "assistant", "content": "look up"}
    assert out["context"][0] == pair["context"][0] and out["chosen"] == pair["chosen"]


@pytest.mark.parametrize("change, reason", [
    ({}, None),
    ({"expert_model": "QWEN/qwen3.8-27b"}, "student_is_expert"),
    ({"rejected": {"role": "assistant", "content": "  hold ", "reasoning": "different words"}}, "student_action_tie"),
])
def test_the_students_action_is_never_the_chosen_side(change, reason):
    from lab_arena.collection_training_eligibility import student_side_flip

    _, pair = _student_pair({"role": "assistant", "content": "send"})
    pair.update(change)
    if "expert_model" in change:
        pair["student_model"] = "qwen/qwen3.8-27b"
    assert student_side_flip(pair) == reason


def test_freeze_drops_a_pair_that_would_flip_and_strips_the_rest(tmp_path, monkeypatch):
    import json
    from collections import Counter
    from zipfile import ZipFile
    from scripts import freeze_sales_sandbox as f

    kept = _student_pair({"role": "assistant", "content": "send", "reasoning": "student why"}, run="kept")
    tie = _student_pair({"role": "assistant", "content": "hold", "reasoning": "student why"}, run="tie")
    exact = _student_pair({}, run="exact")  # equal once stripped: dropped, not a failed freeze
    exact[1]["rejected"] = dict(exact[1]["chosen"], reasoning="student why")
    monkeypatch.setattr(f, "packs", lambda *_: ((r, p, "private") for r, p in (kept, tie, exact)))
    m = f.freeze(tmp_path, tmp_path / "frozen", snapshot="a" * 64)
    assert m["diagnostic_correction_pairs"] == {"student_action_tie": 2}
    assert m["training_eligible_runs"] == 3  # the tie's run still trains; only its pair is dropped
    with ZipFile(tmp_path / "frozen" / "sources.zip") as z:
        names = set(z.namelist())
        assert {"pairs/kept.jsonl", "diagnostics/pairs/tie.jsonl"} <= names and "pairs/tie.jsonl" not in names
        pair = json.loads(z.read("pairs/kept.jsonl"))
    assert pair["rejected"] == {"role": "assistant", "content": "send"}
    assert not any(k in m for m in pair["context"] for k in ("reasoning", "reasoning_content"))
    assert Counter(m["content"] for m in pair["context"] if m["role"] == "assistant") == {"look up": 1}


def test_funded_student_effort_and_tokens_are_read_from_its_receipts(monkeypatch):
    from lab_arena import collection_pool_source as source

    student = {"origin": {"batch_id": "b", "job_id": "j", "artifact_sha256": "s"}}
    docs = {"manifest": {"experiment": {"reasoning_effort": "none"}, "calls": {"sha256": "c"}},
            "generation-receipts": [{"usage": {"completion_tokens_details": {"reasoning_tokens": 0}}}] * 3}
    monkeypatch.setattr(source, "read_artifact", lambda _o, _b, _r, kind, *_: docs[kind])
    monkeypatch.setattr(source, "_SOURCE_REASONING", {})
    assert source.funded_source_reasoning(None, student) == {"requested_effort": "none", "reasoning_tokens": 0}
    source._SOURCE_REASONING.clear()
    docs["generation-receipts"] = [{"usage": {}}]  # an unreported count stays unknown, never zero
    del docs["manifest"]["experiment"]["reasoning_effort"]
    assert source.funded_source_reasoning(None, student) == {"requested_effort": None, "reasoning_tokens": None}
    assert source.funded_source_reasoning(None, {}) == {"requested_effort": None, "reasoning_tokens": None}


def test_short_reasoning_is_never_kept_on_a_continuations_student_prefix():
    from scripts import freeze_sales_sandbox as f
    from tests.lab_arena.sales_training_freeze_test import row

    run = row("c4", f.FAR, 1, True)
    run["messages"][2]["reasoning"] = "student says skip"  # the student's prefix turn
    run["messages"] += [{"role": "user", "content": "result"},
                        {"role": "assistant", "content": "hold", "reasoning": "teacher short note"}]
    run["label_turns"], run["no_loss_turns"] = [2, 4], [2]
    shaped = f.trainer_row(run, short_words=256)
    assert shaped["messages"][2]["reasoning_content"] == ""
    assert shaped["messages"][4]["reasoning_content"] == "teacher short note"
    assert all("reasoning" not in m for m in shaped["messages"])


def test_student_self_runs_reach_a1_only_with_zero_reasoning_tokens(tmp_path, monkeypatch):
    import json
    from scripts import freeze_sales_sandbox as f
    from tests.lab_arena.sales_training_freeze_test import row

    def student(run, rep, tokens):
        r = row(run, f.STUDENT, rep, True, student=True, ordinal=145)
        r["tokens"] = {"reasoning_tokens": tokens}
        return r

    hosted = [student("hosted-off", 1, 0), student("hosted-on", 2, 9)]  # archive (hosted) path
    for r in hosted:
        r["repeat_group_id"] = "hosted-group"  # repeat groups never mix node and hosted origins
    node = [student("node-off", 3, 0), student("node-on", 4, 5)]  # node-row path
    del node[0]["tokens"]["reasoning_tokens"]  # local nodes record no count yet: excluded
    node.append(student("node-zero", 5, 0))
    monkeypatch.setattr(f, "packs", lambda *_: ((r, None, "arc") for r in hosted))
    dest = tmp_path / "out"
    m = f.freeze(tmp_path, dest, snapshot="1" * 64, node_rows=[(r, "node") for r in node])
    a1 = [json.loads(line)["run"] for line in (dest / "arms" / "A1.jsonl").read_text().splitlines()]
    assert sorted(a1) == ["hosted-off", "node-zero"]
    assert m["diagnostic_runs"] == {REASONING_ON_OUTPUT: 3}


def test_a_failure_diagnosis_keeps_no_reasoning_on_the_attempt_it_quotes(tmp_path, monkeypatch):
    import json
    from scripts import freeze_sales_sandbox as f
    from tests.lab_arena.sales_training_freeze_test import row

    failed = row("failed", f.STUDENT, 1, False, student=True, ordinal=145)
    failed["messages"][2]["reasoning"] = "short note"
    monkeypatch.setattr(f, "packs", lambda *_: iter(()))
    dest = tmp_path / "out"
    f.freeze(tmp_path, dest, snapshot="1" * 64, node_rows=[(failed, "node")])
    assert f.materialize(dest, "A10", tmp_path / "a10", keep_short_reasoning=True) == 1
    example = json.loads((tmp_path / "a10").read_text())
    assert all(not m.get("reasoning_content") for m in example["messages"] if m["role"] == "assistant")
