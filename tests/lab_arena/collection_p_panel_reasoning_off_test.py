"""The reasoning-off open-teacher read on contact-P9 and contact-P10 (evaluation only).

Poet-26B docs/component-gap-read.md (2026-12-13), amended by Poet PR 563: the six open teachers run
once on each of the 400 contact-P9 and contact-P10 units with reasoning switched off, Kimi on
baseten/fp8, and a 0.15 USD cap on every slot (Poet PR 569). The gateway binds a reasoning-off request to its
stage's batch by name, so a request with reasoning left on is never paid on one of its jobs, and a
reasoning-off request is never paid on any other roster's job.
"""

from hashlib import sha256
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from lab_arena import collection_p_panel_spec as spec
from lab_arena import collection_p_panel_worker as worker
from lab_arena import collection_vault as gateway
from lab_arena import p_panel_campaign as campaign
from lab_arena import p_panel_cases as cases
from lab_arena import ranked_campaign
from lab_arena.ranked_campaign import DEEPSEEK_V4_PRO, KIMI_K31_PRO, digest
from lead_order_vault import envelope
from scripts.collection_p_panel import preview

TOKEN = "unit-test-only-gateway-authentication"
P9 = "contact-P9:40000000"
P10 = "contact-P10:40000007"
P8 = "heldout-P8:40000000"
PAIRS = {
    "pro_kimi_p9p10_off": ((DEEPSEEK_V4_PRO, "deepinfra/fp8"), (KIMI_K31_PRO, "baseten/fp8")),
    "qwen_flash_p9p10_off": (("qwen/qwen3.8-27b", "deepinfra/fp8"),
                             ("deepseek/deepseek-v4.1-flash-1017", "particle-ai/us/flex")),
    "mistral_nemotron_p9p10_off": (("mistralai/mistral-large-4-0", "mistral/zdr"),
                                   ("nvidia/nemotron-3.5-super-vl", "deepinfra/fp4")),
}


@pytest.mark.parametrize("stage", sorted(PAIRS))
def test_each_off_stage_runs_every_p9_and_p10_unit_once_per_teacher_at_the_capped_slot(stage):
    manifest, batch, slots = spec.plan(stage)
    units = spec.stage_units(stage)
    contact = [unit for unit in cases.units() if cases.parse_unit(unit)[0] in spec.OFF_PANELS]
    assert spec.OFF_STAGES == tuple(PAIRS) and len(units) == 400 and sorted(units) == sorted(contact)
    # The panels alternate, so slots 0-3 are one unit of each panel on both arms.
    assert [cases.parse_unit(unit)[0] for unit in units] == ["contact-P9", "contact-P10"] * 200
    assert len(slots) == 800 and {row[0] for row in slots} == {batch}
    models = tuple(model for model, _ in PAIRS[stage])
    assert spec.stage_models(stage) == models
    assert [row[3] for row in slots] == list(models) * 400
    assert [row[2] for row in slots] == [cases.scenario_id(unit) for unit in units for _ in models]
    assert {row[5] for row in slots} == {150_000} and sum(row[5] for row in slots) == 120_000_000
    assert spec.stage_routes(stage) == dict(PAIRS[stage])
    assert [(arm["model"], arm["route"], arm["budget_microusd"], arm["repeats"]) for arm in manifest["arms"]] == [
        (model, route, 150_000, 1) for model, route in PAIRS[stage]]
    assert manifest["settings"]["provider_reasoning"] == "off" and manifest["settings"]["action_protocol"] == (
        cases.ACTION_PROTOCOLS["v1"])
    assert (manifest["experiment"], manifest["split"], manifest["use"], manifest["reward_rate_bps"]) == (
        spec.OFF_EXPERIMENT, "open_teacher_reasoning_off_read", "evaluation_only", 13000)
    assert spec.stage_reasoning_off(stage) and spec.stage_protocol(stage) == "v1"
    assert not any(spec.stage_reasoning_off(other) for other in spec.ALL_STAGES
                   if other not in PAIRS and other not in spec.SOLO_OFF_STAGES)


@pytest.mark.parametrize("stage", sorted(PAIRS))
def test_an_off_stage_canary_is_one_unit_of_each_panel(stage):
    canary, summary = preview(stage, "canary")
    rest, rest_summary = preview(stage, "remainder")
    assert [row[1] for row in canary["slots"]] == [0, 1, 2, 3]
    assert [row[2][:4] for row in canary["slots"]] == ["PC9-", "PC9-", "PC10", "PC10"]
    assert (summary["selected_slots"], summary["maximum_inference_microusd"]) == (4, 600_000)
    assert (rest_summary["selected_slots"], rest_summary["maximum_inference_microusd"]) == (796, 119_400_000)
    # Batches of at most 200 slots after the canary, whole unit pairs only.
    batch, batch_summary = preview(stage, "slots:4-204")
    assert [row[1] for row in batch["slots"]] == list(range(4, 204)) and batch_summary["selected_slots"] == 200
    for bad in ("slots:2-10", "slots:5-11", "slots:4-801", "slots:x-9"):
        with pytest.raises(ValueError):
            preview(stage, bad)
    # The gap read's canary stays its first slot pair.
    assert preview("price_check", "canary")[1]["selected_slots"] == 2


def test_each_teacher_is_in_one_off_stage_and_only_flash_1214_leaves_its_ranked_route():
    # The six pair teachers, and Flash 1214 on its own stages (collection_p_panel_single_model_test.py).
    assert len(campaign.OFF_MODELS) == len(set(campaign.OFF_MODELS)) == 7
    # Kimi's reasoning-off requests run on its ranked route again (roster B, 965); the pair stage keeps
    # baseten/fp8 frozen in its manifest.
    assert {model: route for model, route in campaign.OFF_ROUTES.items()
            if route != ranked_campaign.ALL_ROUTES.get(model)} == {
        ranked_campaign.DEEPSEEK_V41_FLASH_1214: "parasail/fp8"}
    for stage, pair in PAIRS.items():
        for model, _ in pair:
            if model in (DEEPSEEK_V4_PRO, KIMI_K31_PRO):
                # Rosters A (963) and B (965) supersede pro_kimi_p9p10_off for both its teachers.
                prefix = "pro" if model == DEEPSEEK_V4_PRO else "kimi"
                assert (spec.reasoning_off_stage(model, P9), spec.reasoning_off_stage(model, P10)) == (
                    f"{prefix}_p9_off", f"{prefix}_p10_off")
            else:
                assert spec.reasoning_off_stage(model, P9) == spec.reasoning_off_stage(model, P10) == stage
            assert spec.reasoning_off_stage(model, P8) is None
            assert spec.reasoning_off_stage(model, P8, "v2") is None
    assert spec.reasoning_off_stage(ranked_campaign.SONNET, P9) is None
    # Every off route map is priced as a frozen evaluation route map.
    for stage in PAIRS:
        assert spec.stage_routes(stage) in ranked_campaign.EVALUATION_ROUTE_SETS


def _opening():
    return {"state": "open", "messages": [{"role": "system", "content": "s"}, {"role": "user", "content": "u"}],
            "response_format": {"type": "json_schema", "json_schema": {
                "name": "actions", "strict": True,
                "schema": {"type": "object", "properties": {"answer": {"type": "string"}}, "required": ["answer"],
                           "additionalProperties": False}}}}


def test_an_off_request_switches_reasoning_off_on_its_own_route(monkeypatch):
    opening = _opening()
    monkeypatch.setattr(campaign, "cases", SimpleNamespace(case=lambda unit, protocol="v1": {
        "initial_messages_sha256": digest(opening["messages"]),
        "action_schema_sha256": digest(opening["response_format"])}, MAX_TURNS=cases.MAX_TURNS))
    on = campaign.build_request(P9, KIMI_K31_PRO, opening)
    off = campaign.build_request(P9, KIMI_K31_PRO, opening, "v1", True)
    assert "reasoning" not in on and on["provider"]["only"] == ["deepinfra/bf16"]
    assert off["reasoning"] == {"enabled": False} and off["provider"] == on["provider"]
    assert {k: v for k, v in off.items() if k not in ("reasoning", "provider")} == {
        k: v for k, v in on.items() if k != "provider"}
    assert off["provider"]["max_price"] == on["provider"]["max_price"]
    with pytest.raises(campaign.PPanelCampaignError):
        campaign.build_request(P9, ranked_campaign.SONNET, opening, "v1", True)
    with pytest.raises(campaign.PPanelCampaignError):
        campaign.build_request(P9, KIMI_K31_PRO, opening, "v2", True)


# ---------------------------------------------------------------- gateway


def _fake_hash(unit, model, history, off):
    return sha256(json.dumps([unit, model, list(history), off]).encode()).hexdigest()


@pytest.fixture
def gate(monkeypatch, tmp_path):
    monkeypatch.setenv("LAB_ARENA_STANDING_VAULT", "1")
    monkeypatch.setenv("LEAD_ORDER_VAULT_CALLER_TOKEN", TOKEN)
    monkeypatch.setenv(cases.HARNESS_ENV, str(tmp_path))
    monkeypatch.setattr(gateway, "route_prices", lambda *args, **kwargs: {"internal_reasoning": "0"})
    seen = []

    def wire(root, unit, model, history, protocol="v1", reasoning_off=False, frozen_route=None):
        assert Path(root) == tmp_path and protocol == "v1"
        seen.append((unit, model, reasoning_off))
        return _fake_hash(unit, model, history, reasoning_off)

    monkeypatch.setattr(campaign, "wire_hash", wire)
    return seen


def _doc(model, unit=P9, *, off=True, route=None, turn=0, request_hash=None):
    history = [f"visible reply {index}" for index in range(turn)]
    doc = dict(namespace="evaluation", purpose="evaluation_chat_v1", request=f"eval-{turn}", job="job",
               lease="lease", boot="boot", envelope_hash="b" * 64, hotkey="miner",
               request_hash=request_hash or _fake_hash(unit, model, history, off), model=model,
               route=route or campaign.route(model, off), limits=ranked_campaign.provider_policy(model)["max_price"],
               tokens=campaign.MAX_OUTPUT_TOKENS, wire_bytes=4096,
               initial_messages_sha256="sha256:" + cases.case(unit)["initial_messages_sha256"],
               response_schema_sha256="sha256:" + cases.case(unit)["action_schema_sha256"],
               assistant_history=history)
    if turn:
        doc.update(previous_transcript_prefix_sha256="sha256:" + "c" * 64,
                   previous_assistant_content_sha256="sha256:" + "d" * 64)
    return doc


def _consume(doc, calls):
    def rpc(name, args):
        calls.append((name, args))
        return dict(authorized=True, request_hash=args["p_hash"], boot=args["p_boot"])

    return gateway.consume(SimpleNamespace(rpc=rpc), doc, envelope.reservation_mac(TOKEN.encode(), doc))


@pytest.mark.parametrize("stage", sorted(PAIRS))
@pytest.mark.parametrize("unit", [P9, P10])
@pytest.mark.parametrize("turn", [0, 2])
def test_an_off_request_is_bound_to_its_own_stage_batch(gate, stage, unit, turn):
    for model, _ in PAIRS[stage]:
        calls = []
        doc = _doc(model, unit, turn=turn)
        _consume(doc, calls)
        [(name, args)] = calls
        # DeepSeek V4 Pro's reasoning-off requests bind to roster A (963) and Kimi's to roster B (965),
        # one stage per panel.
        panel = "p9" if unit == P9 else "p10"
        expected = {DEEPSEEK_V4_PRO: f"pro_{panel}_off", KIMI_K31_PRO: f"kimi_{panel}_off"}.get(model, stage)
        assert name == "collection_consume_evaluation_request_v1" and args["p_batch"] == spec.batch_id(expected)
        assert (args["p_scenario"], args["p_model"], args["p_hash"]) == (cases.scenario_id(unit), model,
                                                                         doc["request_hash"])


def test_a_default_request_on_a_shared_route_keeps_the_job_row_path(gate):
    # DeepSeek V4 Pro has one route for both; its default request never names an off batch. On contact-P10 it
    # keeps the job-row path; on contact-P9 it binds to the open-serving screen's named stage (December 16).
    calls = []
    _consume(_doc(DEEPSEEK_V4_PRO, P10, off=False), calls)
    [(name, args)] = calls
    assert name == "collection_consume_evaluation_request_v2" and "p_batch" not in args
    assert gate == [(P10, DEEPSEEK_V4_PRO, False)]
    calls.clear()
    _consume(_doc(DEEPSEEK_V4_PRO, off=False), calls)
    [(name, args)] = calls
    assert name == "collection_consume_evaluation_request_v1"
    assert args["p_batch"] == spec.batch_id("serving_pro_p9") != spec.batch_id("pro_p9_off")


OFF_REFUSALS = {
    # No Kimi request may name the pair stage's baseten/fp8 any more (roster B, 965).
    "kimi_default_on_baseten": (lambda: _doc(KIMI_K31_PRO, off=False, route="baseten/fp8"), "policy"),
    "kimi_off_on_baseten": (lambda: _doc(KIMI_K31_PRO, route="baseten/fp8"), "policy"),
    # A request whose hash is neither setting's matches no request the route may carry.
    "kimi_unknown_wire": (lambda: _doc(KIMI_K31_PRO, request_hash="e" * 64), "wire"),
    # Off stages run contact-P9 and contact-P10 only, and only the six teachers.
    "off_on_heldout_p8": (lambda: _doc(KIMI_K31_PRO, P8, route="baseten/fp8"), "policy"),
    "off_sonnet": (lambda: _doc(ranked_campaign.SONNET, off=False, route="baseten/fp8"), "policy"),
    "off_unknown_route": (lambda: _doc(DEEPSEEK_V4_PRO, route="novita/fp8"), "policy"),
}


@pytest.mark.parametrize("case", sorted(OFF_REFUSALS))
def test_the_gateway_refuses_mismatched_reasoning_off_requests_before_any_reservation(gate, case):
    build, reason = OFF_REFUSALS[case]
    calls = []
    with pytest.raises(ValueError, match=reason):
        _consume(build(), calls)
    assert calls == []


# ---------------------------------------------------------------- per-row reasoning-off check


def _reply(content="{}", *, reasoning=None, details=None, tokens=None):
    message = {"role": "assistant", "content": content}
    if reasoning is not None:
        message["reasoning"] = reasoning
    if details is not None:
        message["reasoning_details"] = details
    usage = {"prompt_tokens": 10, "completion_tokens": 5}
    if tokens is not None:
        usage["completion_tokens_details"] = {"reasoning_tokens": tokens}
    return {"response": json.dumps({"choices": [{"message": message}], "usage": usage})}


@pytest.mark.parametrize("replies,verified,text,reported,tokens", [
    ([_reply(), _reply(tokens=0)], True, 0, 1, 0),
    ([_reply(reasoning=""), _reply(details=[])], True, 0, 0, 0),
    ([_reply(), _reply(reasoning="Let me think")], False, 1, 0, 0),
    ([_reply(details=[{"type": "reasoning.text", "text": "plan"}])], False, 1, 0, 0),
    ([_reply(tokens=0), _reply(tokens=12)], False, 0, 2, 12),
    ([], False, 0, 0, 0),
])
def test_the_report_check_needs_no_reasoning_text_and_zero_reported_reasoning_tokens(replies, verified, text,
                                                                                     reported, tokens):
    assert worker.reasoning_off_check(replies) == {
        "reasoning_off_verified": verified, "replies_with_reasoning_text": text,
        "reasoning_tokens_reported": reported, "reasoning_tokens": tokens}
