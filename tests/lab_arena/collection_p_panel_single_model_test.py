"""Single-model open-teacher rosters (migrations 963, 965, 966 and 970), evaluation only.

Wave 1, roster A (Poet-26B docs/component-gap-read.md, amended by Poet PR 687): DeepSeek V4 Pro alone on
deepinfra/fp8 with reasoning off, on contact-P10 and contact-P9, one roster per panel. DeepSeek V4.1 Flash
1214 (Poet PR 688) on Cloudflare, on contact-P10, contact-P9 (v1) and heldout-P8 (v2), reasoning off
(effort "none") and provider default. Every slot is capped at 0.15 USD.

Migration 965: the Flash 1214 arm reruns on parasail/fp8 (Poet PR 704) and the Cloudflare stages retire;
wave 1, roster B (Poet PR 687) runs Kimi K3.1 Pro alone on deepinfra/bf16 with reasoning off.
Migration 966: parasail/fp8 returned 429 at concurrency 1, so the arm moves to its backup crusoe/fp8 and the
parasail stages retire too.
Migrations 970 and 971: crusoe/fp8 returned 429 too, so Poet PRs 724 and 725 pick the route by parallel
one-unit canaries on nine routes. Each route has its own six stages; requests bind to a stage by route as
well as unit. The crusoe stages retire.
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
from lab_arena.ranked_campaign import GLM_53_FLASH as GLM53, GLM_54 as GLM, MINIMAX_M3 as MINIMAX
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
    "flash1214_parasail_p10_off": ("contact-P10", "v1", FLASH, "parasail/fp8", True, 1),
    "flash1214_parasail_p9_off": ("contact-P9", "v1", FLASH, "parasail/fp8", True, 1),
    "flash1214_parasail_p8_off": ("heldout-P8", "v2", FLASH, "parasail/fp8", True, 1),
    "flash1214_parasail_p10": ("contact-P10", "v1", FLASH, "parasail/fp8", False, 1),
    "flash1214_parasail_p9": ("contact-P9", "v1", FLASH, "parasail/fp8", False, 1),
    "flash1214_parasail_p8": ("heldout-P8", "v2", FLASH, "parasail/fp8", False, 1),
    "kimi_p10_off": ("contact-P10", "v1", KIMI_K31_PRO, "deepinfra/bf16", True, 2),
    "kimi_p9_off": ("contact-P9", "v1", KIMI_K31_PRO, "deepinfra/bf16", True, 2),
    "flash1214_crusoe_p10_off": ("contact-P10", "v1", FLASH, "crusoe/fp8", True, 1),
    "flash1214_crusoe_p9_off": ("contact-P9", "v1", FLASH, "crusoe/fp8", True, 1),
    "flash1214_crusoe_p8_off": ("heldout-P8", "v2", FLASH, "crusoe/fp8", True, 1),
    "flash1214_crusoe_p10": ("contact-P10", "v1", FLASH, "crusoe/fp8", False, 1),
    "flash1214_crusoe_p9": ("contact-P9", "v1", FLASH, "crusoe/fp8", False, 1),
    "flash1214_crusoe_p8": ("heldout-P8", "v2", FLASH, "crusoe/fp8", False, 1),
}
PICK = {"parasail": "parasail/fp8", "cohere": "cohere/fp8", "makora": "makora/fp8",
        "inferencenetus": "inference-net/fp8/us", "featherless": "featherless/fp8", "inferencenet": "inference-net/fp8",
        "pareto": "pareto-inference/fp8", "relaceprime": "relace/prime", "relacefp4": "relace/fp4"}
for _name, _route in PICK.items():
    for _suffix, _panel, _protocol, _off in (("p10_off", "contact-P10", "v1", True), ("p9_off", "contact-P9", "v1", True),
                                             ("p8_off", "heldout-P8", "v2", True), ("p10", "contact-P10", "v1", False),
                                             ("p9", "contact-P9", "v1", False), ("p8", "heldout-P8", "v2", False)):
        STAGES[f"flash1214_pick_{_name}_{_suffix}"] = (_panel, _protocol, FLASH, _route, _off, 1)
# The open-serving screen (Poet card open-serving-p9-screen-2026-12-16): provider-default reasoning on contact-P9.
SERVING = {"serving_kimi_p9": (KIMI_K31_PRO, "deepinfra/bf16"), "serving_glm_p9": (GLM, "primeintellect"),
           "serving_pro_p9": (PRO, "deepinfra/fp8"), "serving_minimax_p9": (MINIMAX, "parasail/fast")}
# V4 Pro's serving re-pilot (December 17): four more fp8 routes, one stage each, in order.
PRO_PICK = {"serving_pro_nebius_p9": "nebius/fp8", "serving_pro_coreweave_p9": "coreweave/fp8",
            "serving_pro_parasail_p9": "parasail/fp8", "serving_pro_pearl_p9": "pearl-research/fp8"}
for _stage, (_model, _route) in (SERVING | {stage: (PRO, tag) for stage, tag in PRO_PICK.items()}).items():
    STAGES[_stage] = ("contact-P9", "v1", _model, _route, False, 2)
# Step 1 of the next serving screen (Poet card open-serving-next-panels-2026-12-17): the two contact-P9 survivors on
# contact-P10, each on the route it passed P9 on.
SERVING_P10 = {"serving_kimi_p10": (KIMI_K31_PRO, "deepinfra/bf16"), "serving_pro_nebius_p10": (PRO, "nebius/fp8")}
# Their second rosters (December 18): a lane interruption held the first ones at the canary gate, so they retired.
SERVING_P10 |= {stage + "_r2": row for stage, row in SERVING_P10.items()}
# V4 Pro's third roster (December 18): nebius/fp8 returned 429 and held its r2 roster at probe_failed_review.
SERVING_P10["serving_pro_nebius_p10_r3"] = SERVING_P10["serving_pro_nebius_p10"]
# Kimi's third roster (December 18): deepinfra/bf16 returned 429 and held its r2 roster at probe_failed_review too.
SERVING_P10["serving_kimi_p10_r3"] = SERVING_P10["serving_kimi_p10"]
for _stage, (_model, _route) in SERVING_P10.items():
    STAGES[_stage] = ("contact-P10", "v1", _model, _route, False, 2)
# GLM 5.3 Flash's contact headroom read (card glm-contact-headroom, Poet PR 1226): near-ai/fp8, provider default, on
# Stage 1's contact-P9 and contact-P10 units, each slot capped so a panel's roster holds at most 2.30 USD of provider
# charges (2.99 USD of subnet emissions).
GLM53_STAGES = {"serving_glm53flash_p9": "contact-P9", "serving_glm53flash_p10": "contact-P10"}
for _stage, _panel in GLM53_STAGES.items():
    STAGES[_stage] = (_panel, "v1", GLM53, "near-ai/fp8", False, 2)
# Its near-ai/fp8 contact-P9 canary returned 429 (December 18): one same-route retry stage, which supersedes the first
# P9 stage, and the card's inceptron/fp8 fallback on both panels, each slot capped at 11,200 micro-USD.
GLM53_RECOVERY = {"serving_glm53flash_p9_r2": ("contact-P9", "near-ai/fp8"),
                  "serving_glm53flash_inceptron_p9": ("contact-P9", "inceptron/fp8"),
                  "serving_glm53flash_inceptron_p10": ("contact-P10", "inceptron/fp8")}
# The read moved to inceptron/fp8 (LAB COORDINATOR, December 18) with one-slot canaries: its pilot runs at concurrency 1.
for _stage, (_panel, _route) in GLM53_RECOVERY.items():
    STAGES[_stage] = (_panel, "v1", GLM53, _route, False, 1 if _route == "inceptron/fp8" else 2)
# Step 2 of the open serving screen (Poet card open-serving-confirm-2026-12-17): V4 Pro on heldout-P8 (v2), on the
# route step 1 read contact-P10 on.
SERVING_P8 = {"serving_pro_nebius_p8": (PRO, "nebius/fp8")}
for _stage, (_model, _route) in SERVING_P8.items():
    STAGES[_stage] = ("heldout-P8", "v2", _model, _route, False, 2)
# The inceptron/fp8 contact-P10 roster's one retry (December 18), for its 13 failed slots: same route, units and cap.
GLM53_RETRY = {"serving_glm53flash_inceptron_p10_r2": ("contact-P10", "inceptron/fp8")}
for _stage, (_panel, _route) in GLM53_RETRY.items():
    STAGES[_stage] = (_panel, "v1", GLM53, _route, False, 2)
CAPS = {stage: 11_500 if stage in GLM53_STAGES else 11_200 if stage in GLM53_RECOVERY | GLM53_RETRY else 150_000
        for stage in STAGES}
RETIRED = ("flash1214_p10_off", "flash1214_p9_off", "flash1214_p8_off", "flash1214_p10", "flash1214_p9", "flash1214_p8",
           "flash1214_parasail_p10_off", "flash1214_parasail_p9_off", "flash1214_parasail_p8_off",
           "flash1214_parasail_p10", "flash1214_parasail_p9", "flash1214_parasail_p8",
           "flash1214_crusoe_p10_off", "flash1214_crusoe_p9_off", "flash1214_crusoe_p8_off",
           "flash1214_crusoe_p10", "flash1214_crusoe_p9", "flash1214_crusoe_p8", "serving_glm53flash_p9",
           "serving_pro_nebius_p10_r2", "serving_kimi_p10_r2", "serving_glm53flash_inceptron_p10")
STEP1_RETIRED = ("serving_kimi_p10", "serving_pro_nebius_p10")
BOUND = [stage for stage in STAGES if stage not in RETIRED + STEP1_RETIRED]
OPUS = {"contact-P10": "opus_p10", "contact-P9": "opus_p9", "heldout-P8": "opus_p8"}


def test_the_stage_table_is_this_files_and_only_old_flash_routes_retire():
    # Sol's azure rosters retired too (December 15), step 1's first contact-P10 rosters and GLM 5.3 Flash's first
    # contact-P9 stage (December 18); no other single-model stage than old Flash routes did.
    assert spec.SOLO_STAGES == tuple(STAGES) and spec.RETIRED_STAGES == ("sol_p10", "sol_p9", "sol_p8") + STEP1_RETIRED + RETIRED
    assert {stage: row[4] for stage, row in spec.SOLO_STAGES_TABLE.items()} == {
        stage: row[3] for stage, row in STAGES.items()}
    # Poet PRs 724 and 725's order, each route's contact-P10 reasoning-off canary stage first.
    assert spec.PICK_ROUTES == PICK and list(spec.PICK_STAGES) == list(PICK)
    for name, stages in spec.PICK_STAGES.items():
        assert stages[0] == f"flash1214_pick_{name}_p10_off" and len(stages) == 6
        assert {spec.stage_routes(stage)[FLASH] for stage in stages} == {PICK[name]}
    assert ranked_campaign.provider_policy(FLASH)["only"] == ["parasail/fp8"]
    assert campaign.live_routes(FLASH) == campaign.live_routes(FLASH, True) == tuple(PICK.values())


@pytest.mark.parametrize("stage", list(STAGES))
def test_each_single_model_stage_runs_its_panel_once_at_the_capped_slot(stage):
    panel, protocol, model, route, off, canary = STAGES[stage]
    cap = CAPS[stage]
    manifest, batch, slots = spec.plan(stage)
    units = [unit for unit in cases.units() if cases.parse_unit(unit)[0] == panel]
    assert spec.stage_units(stage) == units and len(units) == 200
    assert [row[1:] for row in slots] == [[index, cases.scenario_id(unit), model, 1, cap]
                                          for index, unit in enumerate(units)]
    assert spec.stage_caps(stage) == {model: cap} and spec.slot_cap(stage, 0, model) == cap
    assert spec.stage_models(stage) == (model,) and spec.stage_routes(stage) == {model: route}
    assert spec.stage_routes(stage) in ranked_campaign.EVALUATION_ROUTE_SETS
    assert (spec.stage_protocol(stage), spec.stage_reasoning_off(stage), spec.canary_size(stage)) == (
        protocol, off, canary)
    assert [(arm["model"], arm["route"], arm["budget_microusd"], arm["repeats"]) for arm in manifest["arms"]] == [
        (model, route, cap, 1)]
    reasoning = ("off (effort none)" if model == FLASH else "off") if off else "provider_default"
    assert manifest["settings"]["provider_reasoning"] == reasoning
    assert manifest["settings"]["action_protocol"] == cases.ACTION_PROTOCOLS[protocol]
    experiment = (spec.GLM53_FLASH_EXPERIMENT if stage in GLM53_STAGES or stage in GLM53_RECOVERY or stage in GLM53_RETRY else spec.SERVING_P10_EXPERIMENT
                  if stage in SERVING_P10 else spec.SERVING_P8_EXPERIMENT if stage in SERVING_P8 else spec.SERVING_EXPERIMENT
                  if stage in SERVING or stage in PRO_PICK else spec.OFF_EXPERIMENT)
    assert (manifest["experiment"], manifest["use"], manifest["mode"], manifest["reward_rate_bps"]) == (
        experiment, "evaluation_only", "live", 13000)
    assert manifest["split"] == ("open_serving_screen" if stage in SERVING or stage in PRO_PICK or stage in SERVING_P10
                                 or stage in SERVING_P8
                                 or stage in GLM53_STAGES or stage in GLM53_RECOVERY or stage in GLM53_RETRY
                                 else "open_teacher_reasoning_off_read"
                                 if off else "open_teacher_provider_default_read")
    # Same units, in the same order, as the frontier arm's roster for this panel.
    assert [row[2] for row in slots] == [row[2] for row in spec.plan(OPUS[panel])[2]]
    receipt, summary = preview(stage, "canary")
    assert [row[1] for row in receipt["slots"]] == list(range(canary))
    assert summary["maximum_inference_microusd"] == cap * canary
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
    # DeepSeek V4 Pro's reasoning-off requests bind to roster A, Kimi's to roster B; none to pro_kimi.
    assert spec.reasoning_off_stage(PRO, P10) == "pro_p10_off" and spec.reasoning_off_stage(PRO, P9) == "pro_p9_off"
    assert spec.reasoning_off_stage(KIMI_K31_PRO, P10) == "kimi_p10_off"
    assert spec.reasoning_off_stage(KIMI_K31_PRO, P9) == "kimi_p9_off"
    assert spec.reasoning_off_stage(PRO, P8) is None and spec.reasoning_off_stage(PRO, P8, "v2") is None
    assert spec.reasoning_off_stage(KIMI_K31_PRO, P8) is None and spec.reasoning_off_stage(KIMI_K31_PRO, P8, "v2") is None


def test_roster_b_keeps_roster_as_settings_and_pro_kimi_keeps_its_frozen_kimi_route():
    pair = spec.plan("pro_kimi_p9p10_off")[0]
    assert spec.stage_routes("pro_kimi_p9p10_off") == {PRO: "deepinfra/fp8", KIMI_K31_PRO: "baseten/fp8"}
    assert campaign.route(KIMI_K31_PRO, True) == "deepinfra/bf16" == ranked_campaign.ALL_ROUTES[KIMI_K31_PRO]
    for stage, pro in (("kimi_p10_off", "pro_p10_off"), ("kimi_p9_off", "pro_p9_off")):
        manifest, roster_a = spec.plan(stage)[0], spec.plan(pro)[0]
        assert manifest["settings"] == roster_a["settings"] == pair["settings"]
        assert manifest["settings"]["provider_reasoning"] == "off" and manifest["cases"] == roster_a["cases"]
        assert manifest["arms"] == [{**pair["arms"][1], "route": "deepinfra/bf16"}]


def test_flash_binds_each_setting_and_route_to_its_own_stage_and_nothing_else():
    for stage, (panel, protocol, model, route, off, _) in STAGES.items():
        if model != FLASH or stage in RETIRED:
            continue
        unit = UNIT_OF[panel]
        if off:
            assert spec.reasoning_off_stage(FLASH, unit, protocol, route) == stage
        else:
            assert spec.protocol_stage(protocol, FLASH, unit, route) == stage
    # The nine routes' stages share their units, so a lookup without the route names no single stage,
    # and a route with no live stage (crusoe and Cloudflare, retired; tenstorrent and inferact, no
    # structured output) names none.
    with pytest.raises(ValueError):
        spec.reasoning_off_stage(FLASH, P10)
    with pytest.raises(ValueError):
        spec.protocol_stage("v1", FLASH, P10)
    for other in ("crusoe/fp8", "cloudflare", "tenstorrent/fp8", "inferact-vllm"):
        assert spec.reasoning_off_stage(FLASH, P10, "v1", other) is None
        assert spec.protocol_stage("v1", FLASH, P10, other) is None
    for route in PICK.values():
        assert spec.reasoning_off_stage(FLASH, P8, "v1", route) is None
        assert spec.reasoning_off_stage(FLASH, P9, "v2", route) is None
        assert spec.protocol_stage("v1", FLASH, P8, route) is None and spec.protocol_stage("v2", FLASH, P10, route) is None
        brief = next(unit for unit in cases.units() if cases.parse_unit(unit)[0] == "V3-BRIEF-REVIEW-DEV")
        assert spec.protocol_stage("v2", FLASH, brief, route) is None
        assert spec.reasoning_off_stage(FLASH, brief, "v2", route) is None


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
        assert on["provider"] == off["provider"] and off["provider"]["only"] == ["parasail/fp8"]
        assert {k: v for k, v in off.items() if k != "reasoning"} == on
        assert with_options(off) == off  # the vault's own body check admits it
        for route in PICK.values():
            # A candidate stage's request differs only in the route it names.
            pinned = campaign.build_request(P9, FLASH, opening, protocol, True, route)
            assert pinned == {**off, "provider": {**off["provider"], "only": [route]}}
            assert with_options(pinned) == pinned
    # DeepSeek V4 Pro keeps the pair stages' switch; only Flash 1214 runs reasoning off under v2.
    assert campaign.build_request(P9, PRO, opening, "v1", True)["reasoning"] == {"enabled": False}
    with pytest.raises(campaign.PPanelCampaignError):
        campaign.build_request(P9, PRO, opening, "v2", True)


# ---------------------------------------------------------------- gateway


def _fake_hash(unit, model, history, off, route):
    return sha256(json.dumps([unit, model, list(history), off, route]).encode()).hexdigest()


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

    def wire(root, unit, model, history, protocol="v1", reasoning_off=False, frozen_route=None):
        assert Path(root) == tmp_path and protocol == ("v2" if unit == P8 else "v1") and frozen_route
        return _fake_hash(unit, model, history, reasoning_off, frozen_route)

    monkeypatch.setattr(campaign, "wire_hash", wire)
    return priced


def _doc(model, unit, *, off, route, turn=0, protocol="v1", limits=None):
    history = [f"visible reply {index}" for index in range(turn)]
    doc = dict(namespace="evaluation", purpose="evaluation_chat_v1", request=f"eval-{turn}", job="job",
               lease="lease", boot="boot", envelope_hash="b" * 64, hotkey="miner",
               request_hash=_fake_hash(unit, model, history, off, route), model=model, route=route,
               limits=limits or ranked_campaign.max_price(model, route),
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


@pytest.mark.parametrize("stage", BOUND)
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
    # Flash 1214, GLM 5.4 and MiniMax M3 are off any ranked route, so their own roster prices them (strict zero
    # retention, no allowance), as are V4 Pro's re-pilot routes. Kimi and V4 Pro on their ranked routes are priced as
    # every ranked evaluation.
    pick_route = stage in PRO_PICK or stage.startswith("serving_pro_nebius_p")
    assert gate == [(model, route, stage if model in (FLASH, GLM, MINIMAX, GLM53) or pick_route else None)]


REFUSALS = {
    # Flash 1214 runs only on the nine routes of Poet PRs 724 and 725, and only on its own panels; Cloudflare
    # and crusoe/fp8 are retired, and routes without structured output are not admitted.
    "flash_other_route": (lambda: _doc(FLASH, P9, off=True, route="tenstorrent/fp8"), "policy"),
    "flash_off_cloudflare": (lambda: _doc(FLASH, P9, off=True, route="cloudflare"), "policy"),
    "flash_default_cloudflare": (lambda: _doc(FLASH, P10, off=False, route="cloudflare"), "policy"),
    "flash_p8_cloudflare": (lambda: _doc(FLASH, P8, off=True, route="cloudflare", protocol="v2"), "policy"),
    "flash_off_crusoe": (lambda: _doc(FLASH, P9, off=True, route="crusoe/fp8"), "policy"),
    "flash_default_crusoe": (lambda: _doc(FLASH, P10, off=False, route="crusoe/fp8"), "policy"),
    "flash_p8_crusoe": (lambda: _doc(FLASH, P8, off=True, route="crusoe/fp8", protocol="v2"), "policy"),
    "flash_off_inferact": (lambda: _doc(FLASH, P10, off=True, route="inferact-vllm"), "policy"),
    # Kimi's reasoning-off requests no longer run on the pair stage's baseten/fp8.
    "kimi_off_baseten": (lambda: _doc(KIMI_K31_PRO, P9, off=True, route="baseten/fp8"), "policy"),
    "flash_off_brief": (lambda: _doc(FLASH, next(unit for unit in cases.units()
                                                 if cases.parse_unit(unit)[0] == "V3-BRIEF-REVIEW-DEV"),
                                     off=True, route="cohere/fp8", protocol="v2"), "policy"),
    # DeepSeek V4 Pro has no reasoning-off stage on heldout-P8.
    "pro_off_p8": (lambda: _doc(PRO, P8, off=True, route="deepinfra/fp8", protocol="v2"), "policy"),
    # The serving screen's new models run only on their own contact-P9 stage, on its one route, reasoning on.
    "glm_p10": (lambda: _doc(GLM, P10, off=False, route="primeintellect"), "policy"),
    "glm_other_route": (lambda: _doc(GLM, P9, off=False, route="mistral/nvfp4"), "policy"),
    # GLM 5.3 Flash's fallback is inceptron/fp8 alone; the other tied fp8 routes are not admitted.
    "glm53_parasail_fp8": (lambda: _doc(GLM53, P9, off=False, route="parasail/fp8"), "policy"),
    "glm53_mistral_fp8": (lambda: _doc(GLM53, P10, off=False, route="mistral/fp8"), "policy"),
    "glm_off": (lambda: _doc(GLM, P9, off=True, route="primeintellect"), "wire"),
    "minimax_p8": (lambda: _doc(MINIMAX, P8, off=False, route="parasail/fast", protocol="v2"), "policy"),
    "minimax_fp8_without_structured_output": (lambda: _doc(MINIMAX, P9, off=False, route="parasail/fp8"), "policy"),
    "kimi_default_off_its_route": (lambda: _doc(KIMI_K31_PRO, P9, off=False, route="fireworks"), "policy"),
    # V4 Pro's re-pilot routes carry provider-default reasoning on contact-P9, and nebius/fp8 on contact-P10 too (its
    # own step 1 stage), and on heldout-P8 (v2) too (its step 2 stage); no other route is admitted.
    "pro_pick_p10_coreweave": (lambda: _doc(PRO, P10, off=False, route="coreweave/fp8"), "policy"),
    "pro_pick_p8_coreweave": (lambda: _doc(PRO, P8, off=False, route="coreweave/fp8", protocol="v2"), "policy"),
    "pro_ranked_route_p8": (lambda: _doc(PRO, P8, off=False, route="deepinfra/fp8", protocol="v2"), "policy"),
    "pro_nebius_p8_off": (lambda: _doc(PRO, P8, off=True, route="nebius/fp8", protocol="v2"), "wire"),
    "pro_nebius_p10_off": (lambda: _doc(PRO, P10, off=True, route="nebius/fp8"), "wire"),
    # Kimi's step 1 stage runs contact-P10 on deepinfra/bf16 only.
    "kimi_default_p10_off_its_route": (lambda: _doc(KIMI_K31_PRO, P10, off=False, route="fireworks"), "policy"),
    "pro_pick_off": (lambda: _doc(PRO, P9, off=True, route="coreweave/fp8"), "wire"),
    "pro_unlisted_route": (lambda: _doc(PRO, P9, off=False, route="baidu/fp8"), "policy"),
    # GLM 5.3 Flash runs only on near-ai/fp8, reasoning on, on its contact-P9 and contact-P10 stages, at its own ceiling.
    "glm53_other_fp8_route": (lambda: _doc(GLM53, P9, off=False, route="parasail/fp8"), "policy"),
    "glm53_fp4_route": (lambda: _doc(GLM53, P10, off=False, route="pearl-research/fp4"), "policy"),
    "glm53_p8": (lambda: _doc(GLM53, P8, off=False, route="near-ai/fp8", protocol="v2"), "policy"),
    "glm53_off": (lambda: _doc(GLM53, P9, off=True, route="near-ai/fp8"), "wire"),
    "glm53_other_ceiling": (lambda: _doc(GLM53, P10, off=False, route="near-ai/fp8",
                                         limits=ranked_campaign.provider_policy(GLM)["max_price"]), "policy"),
    "pro_fp4_route": (lambda: _doc(PRO, P9, off=False, route="baseten/fp4"), "policy"),
    # A re-pilot request names its route's own ceiling, never the model's, and the deepinfra/fp8 wire keeps the model's.
    "pro_pick_model_ceiling": (lambda: _doc(PRO, P9, off=False, route="nebius/fp8",
                                            limits=ranked_campaign.provider_policy(PRO)["max_price"]), "policy"),
    "pro_ranked_route_pick_ceiling": (lambda: _doc(PRO, P9, off=False, route="deepinfra/fp8",
                                                   limits=ranked_campaign.max_price(PRO, "nebius/fp8")), "policy"),
}


@pytest.mark.parametrize("case", sorted(REFUSALS))
def test_the_gateway_refuses_requests_outside_the_single_model_stages(gate, case):
    build, reason = REFUSALS[case]
    calls = []
    with pytest.raises(ValueError, match=reason):
        _consume(build(), calls)
    assert calls == []


def test_retired_rows_replay_only_on_their_frozen_route():
    assert campaign.provider_policy(FLASH, True, "cloudflare")["only"] == ["cloudflare"]
    assert campaign.provider_policy(FLASH, False, "cloudflare")["only"] == ["cloudflare"]
    assert campaign.provider_policy(KIMI_K31_PRO, True, "baseten/fp8")["only"] == ["baseten/fp8"]
    assert campaign.provider_policy(FLASH, True, "crusoe/fp8")["only"] == ["crusoe/fp8"]
    assert campaign.provider_policy(FLASH, False, "crusoe/fp8")["only"] == ["crusoe/fp8"]
    assert campaign.provider_policy(FLASH, True, "parasail/fp8") == campaign.provider_policy(FLASH, True)
    for model, off, other in ((FLASH, True, "tenstorrent/fp8"), (KIMI_K31_PRO, False, "baseten/fp8"),
                              (PRO, True, "cloudflare")):
        with pytest.raises(campaign.PPanelCampaignError):
            campaign.provider_policy(model, off, other)
    # Every stage's own route is one its rows replay on.
    for stage in spec.ALL_STAGES:
        for model, route in spec.stage_routes(stage).items():
            assert campaign.provider_policy(model, spec.stage_reasoning_off(stage), route)["only"] == [route]


def test_flash_1214_is_priced_only_under_the_strict_filter(monkeypatch):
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


def test_the_serving_models_are_priced_only_under_the_strict_filter_at_their_reviewed_tariffs():
    from lab_arena import collection_prices

    for stage, (model, route) in (SERVING | SERVING_P10 | SERVING_P8).items():
        assert model not in collection_prices.SAFETY_RETENTION_ROSTERS.values()
        assert not collection_prices.safety_retention_allowed(stage, spec.stage_routes(stage), model)
        assert spec.stage_routes(stage) == {model: route} in ranked_campaign.EVALUATION_ROUTE_SETS
    assert (ranked_campaign.REVISIONS[GLM], ranked_campaign.REVISIONS[MINIMAX]) == (
        "z-ai/glm-5.4-20261202", "minimax/minimax-m3-20260531")
    supported = ["response_format", "structured_outputs", "max_tokens", "reasoning"]
    ranked_campaign.validate_catalog(GLM, {"supported_parameters": supported,
                                           "pricing": {"prompt": "0.0000012", "completion": "0.000004"}})
    ranked_campaign.validate_catalog(MINIMAX, {"supported_parameters": supported,
                                               "pricing": {"prompt": "0.00000045", "completion": "0.0000018"}})
    with pytest.raises(ValueError, match="tariff"):
        ranked_campaign.validate_catalog(MINIMAX, {"supported_parameters": supported,
                                                   "pricing": {"prompt": "0.0000005", "completion": "0.0000018"}})
    with pytest.raises(ValueError, match="structured output"):
        ranked_campaign.validate_catalog(MINIMAX, {"supported_parameters": ["max_tokens"],
                                                   "pricing": {"prompt": "0.00000045", "completion": "0.0000018"}})


def test_v4_pros_repilot_routes_carry_their_own_ceiling_and_no_other_lane_moves():
    from lab_arena import collection_prices

    assert list(spec.PRO_PICK_STAGES) == list(PRO_PICK) and campaign.live_routes(PRO) == (
        "deepinfra/fp8", *PRO_PICK.values())
    assert campaign.live_routes(PRO, True) == ("deepinfra/fp8",)
    ceiling = {"prompt": 1.32, "completion": 3.96, "request": 0}
    for stage, route in PRO_PICK.items():
        assert not collection_prices.safety_retention_allowed(stage, spec.stage_routes(stage), PRO)
        assert spec.stage_routes(stage) == {PRO: route} in ranked_campaign.EVALUATION_ROUTE_SETS
        assert campaign.provider_policy(PRO, False, route)["max_price"] == ranked_campaign.max_price(PRO, route) == ceiling
    # The model's own ceiling, and so every other V4 Pro lane's wire, is unchanged.
    for policy in (ranked_campaign.provider_policy(PRO), campaign.provider_policy(PRO),
                   campaign.provider_policy(PRO, True), campaign.provider_policy(PRO, False, "deepinfra/fp8")):
        assert policy["max_price"] == {"prompt": 1.5, "completion": 3.0, "request": 0}
    supported = ["response_format", "structured_outputs", "max_tokens", "reasoning"]
    listed = {"prompt": "0.00000132", "completion": "0.00000396"}
    for route in PRO_PICK.values():
        ranked_campaign.validate_catalog(PRO, {"supported_parameters": supported, "pricing": listed}, route)
    with pytest.raises(ValueError, match="tariff"):
        ranked_campaign.validate_catalog(PRO, {"supported_parameters": supported, "pricing": listed})
    with pytest.raises(ValueError, match="tariff"):
        ranked_campaign.validate_catalog(PRO, {"supported_parameters": supported, "pricing": listed}, "deepinfra/fp8")
    with pytest.raises(ValueError, match="tariff"):
        ranked_campaign.validate_catalog(PRO, {"supported_parameters": supported,
                                               "pricing": {**listed, "completion": "0.000004"}}, "nebius/fp8")


def test_the_runner_never_claims_a_roster_whose_frozen_route_no_request_names():
    from lab_arena import collection_p_panel_worker as worker

    unrunnable = set(RETIRED + STEP1_RETIRED) | {"pro_kimi_p9p10_off", "sol_p10", "sol_p9", "sol_p8"}
    assert {stage for stage in spec.ALL_STAGES if not worker.stage_runnable(stage)} == unrunnable
    claims = []
    intake = SimpleNamespace(claim_pool=lambda *args, **kwargs: claims.append(args) or None)
    for stage in sorted(unrunnable):
        raw = SimpleNamespace(raw={"stage": stage})
        assert worker.execute(raw, None, intake, None, None, None, None, None, 0) == 0
    assert claims == []


def test_glm53_flash_runs_stage_1s_units_on_near_ai_under_the_strict_filter_within_the_card_cap():
    from lab_arena import collection_prices

    assert spec.GLM53_FLASH_STAGES == tuple(GLM53_STAGES)
    assert ranked_campaign.provider_policy(GLM53)["only"] == ["near-ai/fp8"] == [campaign.route(GLM53)]
    assert campaign.live_routes(GLM53) == ("near-ai/fp8", "inceptron/fp8")
    with pytest.raises(campaign.PPanelCampaignError):
        campaign.route(GLM53, True)
    assert GLM53 not in ranked_campaign.ALL_ROUTES and GLM53 not in campaign.ROSTER_MODELS
    for stage, panel in GLM53_STAGES.items():
        # The same 200 units, in order, that Sonnet and Mini (gap read), Kimi and V4 Pro (serving) ran on this panel.
        kimi = "serving_kimi_p9" if panel == "contact-P9" else "serving_kimi_p10"
        pro = "serving_pro_nebius_p9" if panel == "contact-P9" else "serving_pro_nebius_p10"
        scenarios = [row[2] for row in spec.plan(stage)[2]]
        assert scenarios == [row[2] for row in spec.plan(kimi)[2]] == [row[2] for row in spec.plan(pro)[2]]
        gap = {row[2] for row in spec.plan("price_check")[2] + spec.plan("remainder")[2] if row[3] in (
            ranked_campaign.SONNET, ranked_campaign.MINI)}
        assert set(scenarios) <= gap and len(set(scenarios)) == 200
        manifest = spec.plan(stage)[0]
        assert manifest["settings"]["provider_temperature"] == manifest["settings"]["provider_reasoning"] == (
            "provider_default")
        assert manifest["settings"]["max_output_tokens"] == campaign.MAX_OUTPUT_TOKENS == 8192
        assert manifest["arms"] == [{"model": GLM53, "revision": "z-ai/glm-5.3-flash-20260826", "route": "near-ai/fp8",
                                     "repeats": 1, "budget_microusd": 11_500}]
        # At most 2.30 USD of provider charges per panel: 2.99 USD of subnet emissions at 13,000 bps, under 3 USD.
        total = sum(row[-1] for row in spec.plan(stage)[2])
        assert total == 2_300_000 and total * manifest["reward_rate_bps"] // 10_000 <= 3_000_000
        # No safety-retention allowance names it: only the strict zero-retention filter prices it.
        assert not collection_prices.safety_retention_allowed(stage, spec.stage_routes(stage), GLM53)
    assert GLM53 not in collection_prices.SAFETY_RETENTION_ROSTERS.values()
    assert ranked_campaign.max_price(GLM53, "near-ai/fp8") == {"prompt": 0.08, "completion": 0.5, "request": 0}
    supported = ["response_format", "structured_outputs", "max_tokens", "reasoning"]
    listed = {"prompt": "0.00000008", "completion": "0.0000005", "input_cache_read": "0.000000012"}
    ranked_campaign.validate_catalog(GLM53, {"supported_parameters": supported, "pricing": listed}, "near-ai/fp8")
    with pytest.raises(ValueError, match="tariff"):
        ranked_campaign.validate_catalog(GLM53, {"supported_parameters": supported,
                                                 "pricing": {**listed, "prompt": "0.000000081"}}, "near-ai/fp8")
    with pytest.raises(ValueError, match="structured output"):
        ranked_campaign.validate_catalog(GLM53, {"supported_parameters": ["max_tokens"], "pricing": listed})
    # The fallback route's own ceiling is its raised December 18 list price, 0.16/0.50; the near-ai ceiling is unchanged.
    assert ranked_campaign.max_price(GLM53, "inceptron/fp8") == {"prompt": 0.16, "completion": 0.5, "request": 0}
    fallback = {"prompt": "0.00000015", "completion": "0.0000005"}
    ranked_campaign.validate_catalog(GLM53, {"supported_parameters": supported, "pricing": fallback}, "inceptron/fp8")
    with pytest.raises(ValueError, match="tariff"):
        ranked_campaign.validate_catalog(GLM53, {"supported_parameters": supported, "pricing": fallback}, "near-ai/fp8")
    for stage in GLM53_RECOVERY | GLM53_RETRY:
        from lab_arena import collection_p_panel_worker as worker
        # The finished inceptron/fp8 P10 roster retired for its retry roster (December 18).
        assert worker.stage_runnable(stage) is (stage != "serving_glm53flash_inceptron_p10")
        total = sum(row[-1] for row in spec.plan(stage)[2])
        assert total == 200 * 11_200


def test_glm53_flash_inceptron_ceiling_admits_its_raised_prompt_price_and_nothing_above():
    # inceptron/fp8 raised its GLM 5.3 Flash prompt price from 0.15 to 0.16 on December 18; 0.17 is still refused.
    supported = ["response_format", "structured_outputs", "max_tokens", "reasoning"]
    raised = {"prompt": "0.00000016", "completion": "0.0000005"}
    ranked_campaign.validate_catalog(GLM53, {"supported_parameters": supported, "pricing": raised}, "inceptron/fp8")
    with pytest.raises(ValueError, match="tariff"):
        ranked_campaign.validate_catalog(GLM53, {"supported_parameters": supported,
                                                 "pricing": {**raised, "prompt": "0.00000017"}}, "inceptron/fp8")
    with pytest.raises(ValueError, match="tariff"):
        ranked_campaign.validate_catalog(GLM53, {"supported_parameters": supported,
                                                 "pricing": {**raised, "completion": "0.00000051"}}, "inceptron/fp8")
    assert spec.GLM53_FLASH_RECOVERY_CAP_MICROUSD == 11_200


def _glm53_catalog(retention, status=0):
    name = "Near AI | z-ai/glm-5.3-flash-20260826"
    row = {"model_id": GLM53, "tag": "near-ai/fp8", "name": name, "status": status, "provider_name": "Near AI",
           "quantization": "fp8", "supported_parameters": ["response_format", "structured_outputs", "max_tokens"],
           "pricing": {"prompt": "0.00000008", "completion": "0.0000005", "input_cache_read": "0.000000012"}}
    pages = {"https://openrouter.ai/api/v1/endpoints/zdr": [{**row, "safety_retention": retention}],
             f"https://openrouter.ai/api/v1/models/{GLM53}/endpoints": {"id": GLM53, "endpoints": [row]}}

    class Response:
        def __init__(self, body):
            self.body = json.dumps({"data": body}).encode()

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def read(self, limit):
            return self.body[:limit]

    return lambda request, timeout: Response(pages[request.full_url])


@pytest.mark.parametrize("stage", list(GLM53_STAGES))
def test_glm53_flash_prices_only_while_near_ai_is_strict_zero_retention(stage):
    from lab_arena import collection_prices

    routes = spec.stage_routes(stage)
    table = collection_prices.endpoint_prices(routes, open_url=_glm53_catalog(False), roster=stage)
    assert table["endpoint_providers"] == {GLM53: "Near AI"} and "safety_retention" not in table
    # A safety-retention tier, or a degraded endpoint, is refused with no exemption.
    with pytest.raises(collection_prices.CatalogError) as refused:
        collection_prices.endpoint_prices(routes, open_url=_glm53_catalog(True), roster=stage)
    assert refused.value.code == "strict_retention_unavailable"
    with pytest.raises(collection_prices.CatalogError) as refused:
        collection_prices.endpoint_prices(routes, open_url=_glm53_catalog(False, status=1), roster=stage)
    assert refused.value.code == "configured_endpoint_unavailable"
