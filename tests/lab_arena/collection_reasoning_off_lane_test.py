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
