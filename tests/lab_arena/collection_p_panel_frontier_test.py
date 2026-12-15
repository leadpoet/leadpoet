"""Claude Opus 5.5 on heldout-P8, contact-P9 and contact-P10 (evaluation only).

Poet-26B docs/component-gap-read.md (2026-12-14), amended by Poet PR 569: Opus once on each of the
200 units of each panel with Stage 1's settings and 0.50 USD per slot, heldout-P8 under action
protocol v2 and the contact panels under v1. GPT-6.2 Sol runs only on its own three rosters, under
the named safety-retention allowance (collection_safety_retention_allowance_test.py). One stage per panel. The gateway binds each request to its own panel's batch by name; the job-row
path never lists them.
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
from lab_arena.ranked_campaign import OPUS, SOL, SONNET
from lead_order_vault import envelope
from scripts.collection_p_panel import preview

TOKEN = "unit-test-only-gateway-authentication"
STAGES = {
    "opus_p10": ("contact-P10", "v1", "2a6e3680e2a7a341af52faf07c4f9855d79cb21d94bae71acd7a5eb20e8a1493"),
    "opus_p9": ("contact-P9", "v1", "2a6e3680e2a7a341af52faf07c4f9855d79cb21d94bae71acd7a5eb20e8a1493"),
    "opus_p8": ("heldout-P8", "v2", "f11a1510506bfdad140bbbde0532ffbb6382eebff121e8348c7c4fd6187ea947"),
}
P8, P9, P10, BRIEF = "heldout-P8:40000003", "contact-P9:40000003", "contact-P10:40000003", "V3-BRIEF-REVIEW-DEV:1"


@pytest.mark.parametrize("stage", sorted(STAGES))
def test_each_frontier_stage_runs_its_panel_once_per_model_at_stage_1_settings(stage):
    panel, protocol, cases_sha = STAGES[stage]
    manifest, batch, slots = spec.plan(stage)
    units = spec.stage_units(stage)
    assert spec.FRONTIER_STAGES == tuple(STAGES) and spec.stage_protocol(stage) == protocol
    assert units == [unit for unit in cases.units() if cases.parse_unit(unit)[0] == panel] and len(units) == 200
    assert len(slots) == 200 and [row[3] for row in slots] == [OPUS] * 200
    assert [row[2] for row in slots] == [cases.scenario_id(unit) for unit in units]
    assert [row[5] for row in slots] == [500_000] * 200 and [row[1] for row in slots] == list(range(200))
    assert [(arm["model"], arm["route"], arm["budget_microusd"]) for arm in manifest["arms"]] == [
        (OPUS, "google-vertex/global", 500_000)]
    assert spec.stage_routes(stage) == ranked_campaign.P_PANEL_OPUS_ROUTES
    assert spec.stage_routes(stage) in ranked_campaign.EVALUATION_ROUTE_SETS
    assert manifest["cases_sha256"] == cases_sha and manifest["harness_commit"] == cases.HARNESS_COMMIT
    assert manifest["settings"]["provider_reasoning"] == "provider_default"
    assert manifest["settings"]["action_protocol"] == cases.ACTION_PROTOCOLS[protocol]
    assert manifest["settings"]["max_output_tokens"] == 8192 and manifest["settings"]["max_turns"] == 64
    assert (manifest["experiment"], manifest["split"], manifest["use"]) == (
        spec.FRONTIER_EXPERIMENT, "frontier_arms_read", "evaluation_only")
    canary, summary = preview(stage, "canary")
    assert [row[1] for row in canary["slots"]] == [0, 1] and summary["maximum_inference_microusd"] == 1_000_000
    first, first_summary = preview(stage, "slots:2-52")
    assert first_summary["selected_slots"] == 50 and [row[2] for row in first["slots"]] == [
        cases.scenario_id(unit) for unit in units[2:52]]
    assert preview(stage, "slots:152-200")[1]["selected_slots"] == 48
    with pytest.raises(ValueError):
        preview(stage, "slots:1-51")


def test_sol_runs_only_on_its_own_stages():
    assert campaign.FRONTIER_MODELS == (OPUS,) and campaign.SOL_MODELS == (SOL,)
    assert [stage for stage in spec.ALL_STAGES if SOL in spec.stage_models(stage)] == list(spec.SOL_STAGES)
    # Three panels on azure (retired December 15), then the same three on openai.
    assert spec.SOL_STAGES == ("sol_p10", "sol_p9", "sol_p8", "sol_openai_p10", "sol_openai_p9", "sol_openai_p8")
    assert set(spec.SOL_STAGES[:3]) <= set(spec.RETIRED_STAGES)


def test_frontier_requests_name_exactly_one_stage():
    assert spec.protocol_stage("v1", OPUS, P10) == "opus_p10"
    assert spec.protocol_stage("v1", OPUS, P9) == "opus_p9" and spec.protocol_stage("v1", SOL, P9) == "sol_openai_p9"
    assert spec.protocol_stage("v1", SOL, P10) == "sol_openai_p10"
    assert spec.protocol_stage("v2", SOL, P8) == "sol_openai_p8"
    assert spec.protocol_stage("v1", SOL, P8) is None and spec.protocol_stage("v1", SOL, BRIEF) is None
    assert spec.protocol_stage("v2", OPUS, P8) == "opus_p8"
    assert spec.protocol_stage("v2", SONNET, P8) == "rerun"
    assert spec.protocol_stage("v1", OPUS, P8) is None and spec.protocol_stage("v2", OPUS, P9) is None
    assert spec.protocol_stage("v1", OPUS, BRIEF) is None and spec.protocol_stage("v1", SONNET, P9) is None
    assert spec.protocol_stage("v1") is None


# ---------------------------------------------------------------- gateway


def _fake_hash(unit, model, history, protocol):
    return sha256(json.dumps([unit, model, list(history), protocol]).encode()).hexdigest()


@pytest.fixture
def gate(monkeypatch, tmp_path):
    monkeypatch.setenv("LAB_ARENA_STANDING_VAULT", "1")
    monkeypatch.setenv("LEAD_ORDER_VAULT_CALLER_TOKEN", TOKEN)
    monkeypatch.setenv(cases.HARNESS_ENV, str(tmp_path))
    monkeypatch.setattr(gateway, "route_prices", lambda *args, **kwargs: {"internal_reasoning": "0"})

    def wire(root, unit, model, history, protocol="v1", reasoning_off=False, frozen_route=None):
        assert Path(root) == tmp_path and not reasoning_off
        return _fake_hash(unit, model, history, protocol)

    monkeypatch.setattr(campaign, "wire_hash", wire)


def _doc(model, unit, protocol, *, turn=0, request_hash=None):
    history = [f"visible reply {index}" for index in range(turn)]
    doc = dict(namespace="evaluation", purpose="evaluation_chat_v1", request=f"eval-{turn}", job="job",
               lease="lease", boot="boot", envelope_hash="b" * 64, hotkey="miner",
               request_hash=request_hash or _fake_hash(unit, model, history, protocol), model=model,
               route=campaign.route(model), limits=ranked_campaign.provider_policy(model)["max_price"],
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


@pytest.mark.parametrize("model", [OPUS])
@pytest.mark.parametrize("unit,protocol,stage", [(P10, "v1", "opus_p10"), (P9, "v1", "opus_p9"),
                                                 (P8, "v2", "opus_p8")])
@pytest.mark.parametrize("turn", [0, 3])
def test_a_frontier_request_is_bound_to_its_panel_batch(gate, model, unit, protocol, stage, turn):
    calls = []
    doc = _doc(model, unit, protocol, turn=turn)
    _consume(doc, calls)
    [(name, args)] = calls
    assert name == "collection_consume_evaluation_request_v1" and args["p_batch"] == spec.batch_id(stage)
    assert (args["p_scenario"], args["p_model"]) == (cases.scenario_id(unit), model)


@pytest.mark.parametrize("model,unit,protocol,stage", [
    (SOL, P10, "v1", "sol_openai_p10"), (SOL, P9, "v1", "sol_openai_p9"), (SOL, P8, "v2", "sol_openai_p8"),
    (OPUS, P10, "v1", None), (OPUS, P8, "v2", None)])
def test_only_a_sol_request_is_priced_under_its_rosters_safety_retention_allowance(
        gate, monkeypatch, model, unit, protocol, stage):
    seen = []
    monkeypatch.setattr(gateway, "route_prices",
                        lambda *args, **kwargs: seen.append(kwargs) or {"internal_reasoning": "0"})
    calls = []
    _consume(_doc(model, unit, protocol), calls)
    assert [kwargs.get("roster") for kwargs in seen] == [stage]
    if stage:
        assert calls[0][1]["p_batch"] == spec.batch_id(stage)


def test_the_rerun_keeps_its_batch(gate):
    calls = []
    _consume(_doc(SONNET, P8, "v2"), calls)
    assert calls[0][1]["p_batch"] == spec.batch_id("rerun")


REFUSALS = {
    "opus_brief_unit": (lambda: _doc(OPUS, BRIEF, "v1"), "policy"),
    "opus_v1_on_p8": (lambda: _doc(OPUS, P8, "v1"), "policy"),
    "opus_v2_on_p9": (lambda: _doc(OPUS, P9, "v2"), "policy"),
    "sol_brief_unit": (lambda: _doc(SOL, BRIEF, "v1"), "policy"),
    "sol_v1_on_p8": (lambda: _doc(SOL, P8, "v1"), "policy"),
    "sol_on_the_opus_route": (lambda: {**_doc(SOL, P9, "v1"), "route": "google-vertex/global"}, "policy"),
    "opus_on_the_sol_route": (lambda: {**_doc(OPUS, P9, "v1"), "route": "openai"}, "policy"),
    "sol_on_its_retired_azure_route": (lambda: {**_doc(SOL, P9, "v1"), "route": "azure"}, "policy"),
    "sol_on_openai_fast": (lambda: {**_doc(SOL, P9, "v1"), "route": "openai/fast"}, "policy"),
    "opus_wrong_request": (lambda: _doc(OPUS, P9, "v1", request_hash=_fake_hash(P9, OPUS, [], "v2")), "wire"),
}


@pytest.mark.parametrize("case", sorted(REFUSALS))
def test_the_gateway_refuses_frontier_requests_outside_their_stage(gate, case):
    build, reason = REFUSALS[case]
    calls = []
    with pytest.raises(ValueError, match=reason):
        _consume(build(), calls)
    assert calls == []
