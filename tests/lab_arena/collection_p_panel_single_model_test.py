"""Single-model open-teacher rosters (migration 963), evaluation only.

Wave 1, roster A (Poet-26B docs/component-gap-read.md, amended by Poet PR 687): DeepSeek V4 Pro alone on
deepinfra/fp8 with reasoning off, on contact-P10 and contact-P9, one roster per panel. DeepSeek V4.1 Flash
1214 (Poet PR 688) on Cloudflare, on contact-P10, contact-P9 (v1) and heldout-P8 (v2), reasoning off
(effort "none") and provider default. Every slot is capped at 0.15 USD.
"""

from hashlib import sha256
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from lab_arena import collection_p_panel_spec as spec
from lab_arena import collection_vault as gateway
from lab_arena import p_panel_campaign as campaign
from lab_arena import p_panel_cases as cases
from lab_arena import ranked_campaign
from lab_arena.evaluation_request_options import with_options
from lab_arena.ranked_campaign import DEEPSEEK_V41_FLASH_1214 as FLASH, DEEPSEEK_V4_PRO as PRO, KIMI_K31_PRO, digest
from lead_order_vault import envelope
from scripts.collection_p_panel import preview

TOKEN = "unit-test-only-gateway-authentication"
P9 = "contact-P9:40000000"
P10 = "contact-P10:40000007"
P8 = "heldout-P8:40000000"
UNIT_OF = {"contact-P10": P10, "contact-P9": P9, "heldout-P8": P8}
STAGES = {
    "pro_p10_off": ("contact-P10", "v1", PRO, "deepinfra/fp8", True, 2),
    "pro_p9_off": ("contact-P9", "v1", PRO, "deepinfra/fp8", True, 2),
    "flash1214_p10_off": ("contact-P10", "v1", FLASH, "cloudflare", True, 1),
    "flash1214_p9_off": ("contact-P9", "v1", FLASH, "cloudflare", True, 1),
    "flash1214_p8_off": ("heldout-P8", "v2", FLASH, "cloudflare", True, 1),
    "flash1214_p10": ("contact-P10", "v1", FLASH, "cloudflare", False, 1),
    "flash1214_p9": ("contact-P9", "v1", FLASH, "cloudflare", False, 1),
    "flash1214_p8": ("heldout-P8", "v2", FLASH, "cloudflare", False, 1),
}


@pytest.mark.parametrize("stage", list(STAGES))
def test_each_single_model_stage_runs_its_panel_once_at_the_capped_slot(stage):
    panel, protocol, model, route, off, canary = STAGES[stage]
    manifest, batch, slots = spec.plan(stage)
    units = [unit for unit in cases.units() if cases.parse_unit(unit)[0] == panel]
    assert spec.stage_units(stage) == units and len(units) == 200
    assert [row[1:] for row in slots] == [[index, cases.scenario_id(unit), model, 1, 150_000]
                                          for index, unit in enumerate(units)]
    assert spec.stage_models(stage) == (model,) and spec.stage_routes(stage) == {model: route}
    assert spec.stage_routes(stage) in ranked_campaign.EVALUATION_ROUTE_SETS
    assert (spec.stage_protocol(stage), spec.stage_reasoning_off(stage), spec.canary_size(stage)) == (
        protocol, off, canary)
    assert [(arm["model"], arm["route"], arm["budget_microusd"], arm["repeats"]) for arm in manifest["arms"]] == [
        (model, route, 150_000, 1)]
    reasoning = ("off (effort none)" if model == FLASH else "off") if off else "provider_default"
    assert manifest["settings"]["provider_reasoning"] == reasoning
    assert manifest["settings"]["action_protocol"] == cases.ACTION_PROTOCOLS[protocol]
    assert (manifest["experiment"], manifest["use"], manifest["mode"], manifest["reward_rate_bps"]) == (
        spec.OFF_EXPERIMENT, "evaluation_only", "live", 13000)
    assert manifest["split"] == ("open_teacher_reasoning_off_read" if off else "open_teacher_provider_default_read")
    # Same units, in the same order, as the frontier arm's roster for this panel.
    assert [row[2] for row in slots] == [row[2] for row in spec.plan("opus_" + stage.split("_")[1])[2]]
    receipt, summary = preview(stage, "canary")
    assert [row[1] for row in receipt["slots"]] == list(range(canary))
    assert summary["maximum_inference_microusd"] == 150_000 * canary
    # Later batches are whole units after the canary, at most 200 slots.
    assert preview(stage, f"slots:{canary}-200")[1]["selected_slots"] == 200 - canary
    with pytest.raises(ValueError):
        preview(stage, "slots:0-50")


def test_roster_a_keeps_pro_kimis_settings_and_pro_kimi_keeps_its_batch():
    manifest, _, _ = spec.plan("pro_kimi_p9p10_off")
    assert spec.batch_id("pro_kimi_p9p10_off") == (
        "pool-31e0dbb9839e216de5299f6282190fa93d97f735d53e5dd66ca2b40b861a03e8")
    for stage in ("pro_p10_off", "pro_p9_off"):
        solo = spec.plan(stage)[0]
        assert solo["settings"] == manifest["settings"] and solo["arms"][0] == manifest["arms"][0]
        assert solo["cases"] == [case for case in manifest["cases"]
                                 if case in solo["cases"]] and len(solo["cases"]) == 200
    # DeepSeek V4 Pro's reasoning-off requests bind to roster A now; Kimi's still bind to pro_kimi.
    assert spec.reasoning_off_stage(PRO, P10) == "pro_p10_off" and spec.reasoning_off_stage(PRO, P9) == "pro_p9_off"
    assert spec.reasoning_off_stage(KIMI_K31_PRO, P9) == "pro_kimi_p9p10_off"
    assert spec.reasoning_off_stage(PRO, P8) is None and spec.reasoning_off_stage(PRO, P8, "v2") is None


def test_flash_binds_each_setting_to_its_own_stage_and_nothing_else():
    for stage, (panel, protocol, model, _, off, _) in STAGES.items():
        if model != FLASH:
            continue
        unit = UNIT_OF[panel]
        if off:
            assert spec.reasoning_off_stage(FLASH, unit, protocol) == stage
        else:
            assert spec.protocol_stage(protocol, FLASH, unit) == stage
    assert spec.reasoning_off_stage(FLASH, P8, "v1") is None and spec.reasoning_off_stage(FLASH, P9, "v2") is None
    assert spec.protocol_stage("v1", FLASH, P8) is None and spec.protocol_stage("v2", FLASH, P10) is None
    brief = next(unit for unit in cases.units() if cases.parse_unit(unit)[0] == "V3-BRIEF-REVIEW-DEV")
    assert spec.protocol_stage("v2", FLASH, brief) is None and spec.reasoning_off_stage(FLASH, brief, "v2") is None


def _opening():
    return {"state": "open", "messages": [{"role": "system", "content": "s"}, {"role": "user", "content": "u"}],
            "response_format": {"type": "json_schema", "json_schema": {
                "name": "actions", "strict": True,
                "schema": {"type": "object", "properties": {"answer": {"type": "string"}}, "required": ["answer"],
                           "additionalProperties": False}}}}


def test_flash_off_requests_send_effort_none_and_pass_the_vault_check(monkeypatch):
    opening = _opening()
    monkeypatch.setattr(campaign, "cases", SimpleNamespace(case=lambda unit, protocol="v1": {
        "initial_messages_sha256": digest(opening["messages"]),
        "action_schema_sha256": digest(opening["response_format"])}, MAX_TURNS=cases.MAX_TURNS))
    for protocol in ("v1", "v2"):
        on = campaign.build_request(P9, FLASH, opening, protocol)
        off = campaign.build_request(P9, FLASH, opening, protocol, True)
        assert "reasoning" not in on and off["reasoning"] == {"effort": "none"}
        assert on["provider"] == off["provider"] and off["provider"]["only"] == ["cloudflare"]
        assert {k: v for k, v in off.items() if k != "reasoning"} == on
        assert with_options(off) == off  # the vault's own body check admits it
    # DeepSeek V4 Pro keeps the pair stages' switch; only Flash 1214 runs reasoning off under v2.
    assert campaign.build_request(P9, PRO, opening, "v1", True)["reasoning"] == {"enabled": False}
    with pytest.raises(campaign.PPanelCampaignError):
        campaign.build_request(P9, PRO, opening, "v2", True)


# ---------------------------------------------------------------- gateway


def _fake_hash(unit, model, history, off):
    return sha256(json.dumps([unit, model, list(history), off]).encode()).hexdigest()


@pytest.fixture
def gate(monkeypatch, tmp_path):
    monkeypatch.setenv("LAB_ARENA_STANDING_VAULT", "1")
    monkeypatch.setenv("LEAD_ORDER_VAULT_CALLER_TOKEN", TOKEN)
    monkeypatch.setenv(cases.HARNESS_ENV, str(tmp_path))
    priced = []

    def prices(model, route, minute, **kwargs):
        priced.append((model, route, kwargs.get("roster")))
        return {"internal_reasoning": "0"}

    monkeypatch.setattr(gateway, "route_prices", prices)

    def wire(root, unit, model, history, protocol="v1", reasoning_off=False):
        assert Path(root) == tmp_path and protocol == ("v2" if unit == P8 else "v1")
        return _fake_hash(unit, model, history, reasoning_off)

    monkeypatch.setattr(campaign, "wire_hash", wire)
    return priced


def _doc(model, unit, *, off, route, turn=0, protocol="v1"):
    history = [f"visible reply {index}" for index in range(turn)]
    doc = dict(namespace="evaluation", purpose="evaluation_chat_v1", request=f"eval-{turn}", job="job",
               lease="lease", boot="boot", envelope_hash="b" * 64, hotkey="miner",
               request_hash=_fake_hash(unit, model, history, off), model=model, route=route,
               limits=ranked_campaign.provider_policy(model)["max_price"],
               tokens=campaign.MAX_OUTPUT_TOKENS, wire_bytes=4096,
               initial_messages_sha256="sha256:" + cases.case(unit, protocol)["initial_messages_sha256"],
               response_schema_sha256="sha256:" + cases.case(unit, protocol)["action_schema_sha256"],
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


@pytest.mark.parametrize("stage", list(STAGES))
@pytest.mark.parametrize("turn", [0, 2])
def test_each_request_is_bound_to_its_own_stage_batch_and_priced_on_its_route(gate, stage, turn):
    panel, protocol, model, route, off, _ = STAGES[stage]
    calls = []
    doc = _doc(model, UNIT_OF[panel], off=off, route=route, turn=turn, protocol=protocol)
    _consume(doc, calls)
    [(name, args)] = calls
    assert name == "collection_consume_evaluation_request_v1" and args["p_batch"] == spec.batch_id(stage)
    assert (args["p_scenario"], args["p_model"], args["p_hash"]) == (
        cases.scenario_id(UNIT_OF[panel]), model, doc["request_hash"])
    # Flash 1214 is off its ranked route, so its own roster prices it (strict zero retention, no allowance).
    assert gate == [(model, route, stage if model == FLASH else None)]


REFUSALS = {
    # Flash 1214 runs only on Cloudflare, and only on its own panels.
    "flash_other_route": (lambda: _doc(FLASH, P9, off=True, route="relace/fp4"), "policy"),
    "flash_off_brief": (lambda: _doc(FLASH, next(unit for unit in cases.units()
                                                 if cases.parse_unit(unit)[0] == "V3-BRIEF-REVIEW-DEV"),
                                     off=True, route="cloudflare", protocol="v2"), "policy"),
    # DeepSeek V4 Pro has no reasoning-off stage on heldout-P8.
    "pro_off_p8": (lambda: _doc(PRO, P8, off=True, route="deepinfra/fp8", protocol="v2"), "policy"),
}


@pytest.mark.parametrize("case", sorted(REFUSALS))
def test_the_gateway_refuses_requests_outside_the_single_model_stages(gate, case):
    build, reason = REFUSALS[case]
    calls = []
    with pytest.raises(ValueError, match=reason):
        _consume(build(), calls)
    assert calls == []


def test_flash_1214_is_priced_only_under_the_strict_filter_on_cloudflare(monkeypatch):
    from lab_arena import collection_prices

    assert FLASH not in collection_prices.SAFETY_RETENTION_ROSTERS.values()
    for stage in STAGES:
        assert not collection_prices.safety_retention_allowed(stage, spec.stage_routes(stage), STAGES[stage][2])
    endpoint = {"supported_parameters": ["response_format", "structured_outputs", "max_tokens", "reasoning"],
                "pricing": {"prompt": "0.00000015", "completion": "0.0000006", "input_cache_read": "0.000000003"}}
    ranked_campaign.validate_catalog(FLASH, endpoint)
    with pytest.raises(ValueError, match="structured output"):
        ranked_campaign.validate_catalog(FLASH, {**endpoint, "supported_parameters": ["max_tokens"]})
    assert ranked_campaign.REVISIONS[FLASH] == "deepseek/deepseek-v4.1-flash-20261214"
