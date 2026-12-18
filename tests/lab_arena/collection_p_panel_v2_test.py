"""P-panel action protocol v2: each call is keyed by its tool's name (evaluation only).

Under v1 a call is {"name", "arguments"}; on the wire, as sorted canonical JSON, "arguments" comes
first, so a provider that decodes the strict schema in order commits to an argument key before it
names the tool. On heldout-P8, Sonnet 5.5 started every file write with "path", which only
read_file accepts, and never wrote a file. v2 runs beside v1 on the same tree, units and tasks; v1,
its manifest and every v1 batch stay byte-identical. The `rerun` stage reruns the gap read's two arms
on heldout-P8 and V3-BRIEF-REVIEW-DEV under v2; migration 939 withdraws the remainder's unissued
Sonnet V3-BRIEF-REVIEW-DEV draws and migration 940 registers the rerun.
"""

from contextlib import nullcontext
from hashlib import sha256
import json
import os
from pathlib import Path
import re
from types import SimpleNamespace

import pytest

from lab_arena import collection_p_panel_spec as spec
from lab_arena import collection_vault as gateway
from lab_arena import p_panel_campaign as campaign
from lab_arena import p_panel_cases as cases
from lab_arena import p_panel_engine as engine_v1
from lab_arena import p_panel_engine_v2 as engine_v2
from lab_arena import ranked_campaign
from lab_arena.collection_pool import POOL_TERMS_HASH
from lab_arena.contracts import canonical_json
from lab_arena.ranked_campaign import REVISIONS, digest
from lead_order_vault import envelope

SONNET, MINI = campaign.MODELS
SCRIPTS = Path(__file__).resolve().parents[2] / "scripts"
WITHDRAW = SCRIPTS / "939-withdraw-p-panel-remainder-brief-sonnet-draws.sql"
RERUN = SCRIPTS / "940-p-panel-rerun-evaluation-roster.sql"
NAMED_ROSTERS = SCRIPTS / "953-p-panel-frontier-and-reasoning-off-rosters.sql"
SOL_ROSTERS = SCRIPTS / "954-p-panel-sol-safety-retention-rosters.sql"
# The three azure Sol rosters migration 954 registered (retired December 15 for the openai ones).
SOL_954 = ("sol_p10", "sol_p9", "sol_p8")
SINGLE_ROSTERS = SCRIPTS / "963-p-panel-single-model-open-teacher-rosters.sql"
PARASAIL_KIMI_ROSTERS = SCRIPTS / "965-p-panel-parasail-flash-kimi-open-teacher-rosters.sql"
CRUSOE_ROSTERS = SCRIPTS / "966-p-panel-crusoe-flash-open-teacher-rosters.sql"
PICK_ROSTERS = SCRIPTS / "970-p-panel-flash-route-pick-canary-rosters.sql"
MORE_PICK_ROSTERS = SCRIPTS / "971-p-panel-flash-route-pick-more-canary-rosters.sql"
SOL_OPENAI_ROSTERS = SCRIPTS / "972-p-panel-sol-openai-safety-retention-route.sql"
PARASAIL_PICK_ROSTERS = SCRIPTS / "973-p-panel-flash-parasail-open-teacher-rosters.sql"
# The single-model stages each migration registered, in plan order.
SOLO_963 = ("pro_p10_off", "pro_p9_off", "flash1214_p10_off", "flash1214_p9_off",
            "flash1214_p8_off", "flash1214_p10", "flash1214_p9", "flash1214_p8")
SOLO_965 = ("flash1214_parasail_p10_off", "flash1214_parasail_p9_off", "flash1214_parasail_p8_off",
            "flash1214_parasail_p10", "flash1214_parasail_p9", "flash1214_parasail_p8", "kimi_p10_off", "kimi_p9_off")
SOLO_966 = ("flash1214_crusoe_p10_off", "flash1214_crusoe_p9_off", "flash1214_crusoe_p8_off",
            "flash1214_crusoe_p10", "flash1214_crusoe_p9", "flash1214_crusoe_p8")
# 970 registers only each Poet PR 724 candidate route's contact-P10 reasoning-off canary stage.
SOLO_970 = ("flash1214_pick_parasail_p10_off", "flash1214_pick_cohere_p10_off", "flash1214_pick_makora_p10_off",
            "flash1214_pick_inferencenetus_p10_off")
# 971 adds Poet PR 725's five routes, fp4 included, in its order.
SOLO_971 = ("flash1214_pick_featherless_p10_off", "flash1214_pick_inferencenet_p10_off", "flash1214_pick_pareto_p10_off",
            "flash1214_pick_relaceprime_p10_off", "flash1214_pick_relacefp4_p10_off")
SOL_972 = ("sol_openai_p10", "sol_openai_p9", "sol_openai_p8")
# 973 registers the picked route's (parasail/fp8) other five stages.
SOLO_973 = ("flash1214_pick_parasail_p9_off", "flash1214_pick_parasail_p8_off", "flash1214_pick_parasail_p10",
            "flash1214_pick_parasail_p9", "flash1214_pick_parasail_p8")
FRONTIER_P10_BATCH_1 = SCRIPTS / "956-approve-p-panel-frontier-contact-p10-batch-1.sql"
HARNESS = os.environ.get("P_PANEL_TEST_HARNESS")
requires_harness = pytest.mark.skipif(not HARNESS or not Path(HARNESS).is_dir(),
                                      reason="set P_PANEL_TEST_HARNESS to a staged P-panel Poet tree")
TOKEN = "unit-test-only-gateway-authentication"
P8 = "heldout-P8:40000000"
BRIEF = "V3-BRIEF-REVIEW-DEV:1"
CONTACT = "contact-P9:40000000"
RERUN_BATCH = "pool-482694d46c8644059ac316ebd0bb564489380791ff4ef0f6d01d5353c4b763e7"

# Computed on origin/main before protocol v2 existed; none of these may ever change.
V1_BATCHES = {
    "price_check": ("pool-959c74246bae25664e7bd492daa512059339e1fed3fc6c563a5d3f70114fb721", 80, 161_600_000),
    "remainder": ("pool-04db66531b1318264cea04c6e40f14500b43436efb488b12d224803a1511397b", 1520, 3_070_400_000),
    "qwen_deepseek_price_check": ("pool-229354a5556900de9046e521a90c3abf390e71faca4569189de6fdcb36a64e99", 80,
                                  14_700_000),
    "kimi_mistral_price_check": ("pool-907e0816645f1e0ce19ddcfad15ef4034c786d4041cf2f941d1147fa550b3578", 80,
                                 15_700_000),
    "nemotron_flash_price_check": ("pool-5f542f2c86f65184b0488c2f3c0981e71babfffa8c11f86530e7345f51b2eca6", 80,
                                   12_700_000),
    "qwen_deepseek_remainder": ("pool-44ff423cf2ed8e2feb4f38f38ace51007f41b363c2c283102e373caeda977036", 1520,
                                2_280_000_000),
    "kimi_mistral_remainder": ("pool-2aef08f42928b224ad1afdc0a8dac887a4245ffc3a2e77d06875c51e08770197", 1520,
                               3_040_000_000),
    "nemotron_flash_remainder": ("pool-d5279b853c3a8b202fbb17ea702630fa918f69c09e41904d373606be1703fad8", 1520,
                                 760_000_000),
}
V1_ENGINE_FILE = "88eeb3c094b596549fafe6d220c9186e965f6db3728114b7328af9701408fadb"
V1_CASES_FILE = "2a6e3680e2a7a341af52faf07c4f9855d79cb21d94bae71acd7a5eb20e8a1493"

TOOLS = [
    {"function": {"name": "list_files", "parameters": {"type": "object", "properties": {}}}},
    {"function": {"name": "read_file", "parameters": {"type": "object", "properties": {"path": {"type": "string"}},
                                                     "required": ["path"]}}},
    {"function": {"name": "write_file", "parameters": {"type": "object", "properties": {
        "path": {"type": "string"}, "content": {"type": "string"}}, "required": ["path", "content"]}}},
    {"function": {"name": "lookup", "parameters": {"type": "object", "properties": {
        "query": {"type": "string"}, "limit": {"type": "integer"}}, "required": ["query"]}}},
]


# ---------------------------------------------------------------- v1 stays byte-identical


@pytest.mark.parametrize("stage", sorted(V1_BATCHES))
def test_every_v1_stage_keeps_its_batch_slots_and_caps(stage):
    batch, count, cap = V1_BATCHES[stage]
    manifest, planned, slots = spec.plan(stage)
    assert planned == spec.batch_id(stage) == batch and len(slots) == count and sum(row[-1] for row in slots) == cap
    assert spec.stage_protocol(stage) == "v1" and manifest["settings"]["action_protocol"] == "p_panel_json_actions_v1"
    assert (manifest["cases_sha256"], manifest["engine_sha256"]) == (V1_CASES_FILE, V1_ENGINE_FILE)
    assert manifest["cases"] == [cases.case(unit) for unit in spec.stage_units(stage)]


def test_the_v1_engine_and_manifest_files_are_unchanged():
    assert sha256(cases.ENGINE.read_bytes()).hexdigest() == cases.ENGINE_SHA256 == V1_ENGINE_FILE
    assert sha256(cases.CASES.read_bytes()).hexdigest() == cases.CASES_SHA256 == V1_CASES_FILE
    assert cases.pins() == cases.pins("v1") == (V1_CASES_FILE, V1_ENGINE_FILE)
    assert spec.TEACHER_STAGES == tuple(f"{pair}_{stage}" for stage in spec.STAGES for pair in campaign.TEACHER_PAIRS)
    assert spec.ALL_STAGES == (spec.STAGES + spec.TEACHER_STAGES + spec.V2_STAGES + spec.OFF_STAGES + spec.FRONTIER_STAGES
                               + spec.SOL_STAGES + spec.SOLO_STAGES)
    assert spec.V2_STAGES == ("rerun",)
    # The v1 protocol text and schema shape are v1's own; v2 never changes them.
    assert '"name"' in json.dumps(engine_v1.response_format(TOOLS)) and engine_v2.v1 is not engine_v1
    assert engine_v1.PROTOCOL != engine_v2.PROTOCOL


# ---------------------------------------------------------------- the v2 manifest


def test_the_v2_manifest_has_v1_tasks_and_tree_and_its_own_openings():
    first, second = cases.manifest("v1"), cases.manifest("v2")
    assert sha256(cases.CASES_V2.read_bytes()).hexdigest() == cases.CASES_V2_SHA256
    assert sha256(cases.ENGINE_V2.read_bytes()).hexdigest() == cases.ENGINE_V2_SHA256
    assert second["schema"] == "collection.p-panel-cases.v2" and second["action_protocol"] == "p_panel_json_actions_v2"
    assert {key: second[key] for key in ("experiment", "files", "harness_commit", "source")} == {
        key: first[key] for key in ("experiment", "files", "harness_commit", "source")}
    assert len(second["cases"]) == len(first["cases"]) == 800
    for old, new in zip(first["cases"], second["cases"]):
        assert set(new) == set(old)
        assert (new["unit"], new["scenario_id"], new["task_sha256"]) == (old["unit"], old["scenario_id"], old["task_sha256"])
        assert new["initial_messages_sha256"] != old["initial_messages_sha256"]
        assert new["action_schema_sha256"] != old["action_schema_sha256"]
    # Every opening and every schema names one unit and one protocol, never both protocols.
    openings, schemas = cases.by_initial_hash(), cases.action_schema_hashes()
    assert len(openings) == 1600 and sorted(set(openings.values())) == sorted(
        (unit, protocol) for unit in cases.units() for protocol in cases.PROTOCOLS)
    assert len(schemas) == 14 and sorted(schemas.values()) == ["v1"] * 7 + ["v2"] * 7
    for protocol in cases.PROTOCOLS:
        for case in cases.manifest(protocol)["cases"]:
            assert openings[case["initial_messages_sha256"]] == (case["unit"], protocol)
            assert schemas[case["action_schema_sha256"]] == protocol
    with pytest.raises(cases.PPanelError, match="unknown"):
        cases.manifest("v3")


def test_a_changed_v2_manifest_is_refused(tmp_path, monkeypatch):
    changed = tmp_path / "p_panel_cases_v2.json"
    changed.write_bytes(cases.CASES_V2.read_bytes().replace(b"PH8-s40000000", b"PH8-s40000001", 1))
    monkeypatch.setattr(cases, "CASES_V2", changed)
    cases.manifest.cache_clear()
    try:
        with pytest.raises(cases.PPanelError, match="pinned release"):
            cases.manifest("v2")
    finally:
        monkeypatch.undo()
        cases.manifest.cache_clear()
    assert cases.manifest("v2")["action_protocol"] == "p_panel_json_actions_v2"


# ---------------------------------------------------------------- the v2 action schema


def _key_order(text):
    """Each object's keys in the order the text writes them."""
    found = []
    json.loads(text, object_pairs_hook=lambda pairs: found.append([key for key, _ in pairs]) or dict(pairs))
    return found


def test_the_v2_schema_keys_each_call_by_its_tool_name():
    fmt = engine_v2.response_format(TOOLS)
    assert (fmt["type"], fmt["json_schema"]["name"], fmt["json_schema"]["strict"]) == ("json_schema", "actions", True)
    schema = fmt["json_schema"]["schema"]
    assert schema["required"] == ["answer", "calls"] and schema["additionalProperties"] is False
    assert schema["properties"]["answer"] == {"type": ["string", "null"]}
    assert set(schema["properties"]) == {"answer", "calls"} and schema["properties"]["calls"]["type"] == "array"
    branches = schema["properties"]["calls"]["items"]["anyOf"]
    assert len(branches) == len(TOOLS)
    for tool, branch in zip(TOOLS, branches):
        name = tool["function"]["name"]
        assert branch == {"type": "object", "properties": {name: engine_v1.strict_parameters(tool["function"]["parameters"])},
                          "required": [name], "additionalProperties": False}


def test_on_the_wire_each_v2_call_starts_with_the_tool_name_and_v1_calls_did_not():
    for tool, branch in zip(TOOLS, engine_v2.response_format(TOOLS)["json_schema"]["schema"]["properties"]["calls"]
                            ["items"]["anyOf"]):
        name = tool["function"]["name"]
        wire = canonical_json(branch)
        # The call object's properties are the outermost "properties" written; its first key is the tool.
        properties = json.loads(wire)["properties"]
        assert list(properties) == [name]
        assert wire.index('"properties":{"' + name + '":') < wire.index('"required"')
    for branch in engine_v1.response_format(TOOLS)["json_schema"]["schema"]["properties"]["calls"]["items"]["anyOf"]:
        # The defect: v1's call writes "arguments" before "name", so the tool is chosen last.
        assert list(json.loads(canonical_json(branch))["properties"]) == ["arguments", "name"]
    # write_file's own arguments come in sorted order, "content" then "path"; under v1 a reply that starts
    # an argument object with "path" fits read_file only. Under v2 the tool is already named by then.
    write = next(b for b in engine_v2.response_format(TOOLS)["json_schema"]["schema"]["properties"]["calls"]["items"]
                 ["anyOf"] if "write_file" in b["properties"])
    assert list(json.loads(canonical_json(write))["properties"]["write_file"]["properties"]) == ["content", "path"]


def test_the_v2_protocol_text_keeps_v1_rules_and_names_the_new_call_shape():
    text = engine_v2.PROTOCOL.format(calls=24, turns=64, tools="[]")
    assert "Each call is an object with exactly one key, the tool's name, whose value is that tool's arguments" in text
    assert '{"<tool name>": {<its arguments>}}' in text
    for rule in ('empty "calls" list and your final reply in "answer"; that ends the case', "Unused optional "
                 "arguments are null.", "At most 24 calls per reply and 64 replies in all.", "\n\nTools:\n[]"):
        assert rule in text and rule in engine_v1.PROTOCOL.format(calls=24, turns=64, tools="[]")
    assert (engine_v2.MAX_CALLS, engine_v2.MAX_TURNS, engine_v2.PANELS) == (
        engine_v1.MAX_CALLS, engine_v1.MAX_TURNS, engine_v1.PANELS)
    assert engine_v2.EngineError is engine_v2.v1.EngineError


@pytest.mark.parametrize("call,parsed", [
    ({"write_file": {"path": "a", "content": "b"}}, ("write_file", {"path": "a", "content": "b"})),
    ({"list_files": {}}, ("list_files", {})),
    ({"no_such_tool": {}}, ("no_such_tool", {})),
    ({}, None),
    ({"read_file": {"path": "a"}, "write_file": {"path": "a", "content": ""}}, None),
    ({"name": "write_file", "arguments": {"path": "a", "content": ""}}, None),  # a v1 call is not a v2 call
    (["write_file", {}], None),
    ("write_file", None),
])
def test_a_v2_call_is_an_object_with_exactly_one_tool_key(call, parsed):
    assert engine_v2._call(call) == parsed


def test_the_v2_engine_loads_v1_from_its_sibling_source_without_touching_v1():
    assert engine_v2.v1.__file__ == str(Path(engine_v1.__file__).resolve())
    for name in ("verify_tree", "_load", "strict_parameters", "_arguments", "_output", "_digest", "case_reference"):
        assert getattr(engine_v2.v1, name).__code__.co_filename == engine_v2.v1.__file__
    # v1's own module keeps its own protocol text; v2's text never leaks into it.
    assert engine_v1.PROTOCOL == engine_v2.v1.PROTOCOL != engine_v2.PROTOCOL
    source = Path(engine_v2.__file__).read_text(encoding="utf-8")
    assert re.findall(r"^(?:import|from) (\S+)", source, re.M) == ["__future__", "json", "os", "sys", "types"]


# ---------------------------------------------------------------- the rerun stage


def test_the_rerun_runs_both_gap_read_arms_on_heldout_p8_and_brief_under_v2():
    manifest, batch, slots = spec.plan("rerun")
    assert batch == spec.batch_id("rerun") == RERUN_BATCH and spec.protocol_stage("v2", SONNET, P8) == "rerun"
    assert spec.stage_protocol("rerun") == "v2" and spec.protocol_stage("v1") is None
    units = spec.stage_units("rerun")
    assert units == [unit for unit in cases.units() if unit.startswith(("heldout-P8:", "V3-BRIEF-REVIEW-DEV:"))]
    assert len(units) == 400 and len(slots) == 800 and [row[1] for row in slots] == list(range(800))
    assert sorted(units) == sorted(unit for stage in spec.STAGES for unit in spec.stage_units(stage)
                                   if not unit.startswith("contact-"))
    for index, unit in enumerate(units):
        sonnet, mini = slots[2 * index:2 * index + 2]
        assert sonnet[2] == mini[2] == cases.scenario_id(unit)
        assert (sonnet[3], mini[3], sonnet[4], mini[4], sonnet[5], mini[5]) == (SONNET, MINI, 1, 1, 3_890_000, 150_000)
    # The ceiling: 400 units x (3,890,000 + 150,000) micro-USD of provider caps, 1,616.00 USD.
    assert sum(row[-1] for row in slots) == 400 * sum(campaign.CAPS_MICROUSD.values()) == 1_616_000_000
    assert manifest["settings"]["action_protocol"] == "p_panel_json_actions_v2"
    assert (manifest["cases_sha256"], manifest["engine_sha256"]) == (cases.CASES_V2_SHA256, cases.ENGINE_V2_SHA256)
    assert manifest["cases"] == [cases.case(unit, "v2") for unit in units]
    remainder = spec.plan("remainder")[0]
    same = ("schema", "mode", "use", "terms_sha256", "payment_rule", "reward_rate_bps", "harness_commit", "arms",
            "experiment", "split")
    assert {key: manifest[key] for key in same} == {key: remainder[key] for key in same}
    assert {**manifest["settings"], "action_protocol": None} == {**remainder["settings"], "action_protocol": None}
    assert set(manifest) == set(remainder) and manifest["stage"] == "rerun"
    assert manifest["terms_sha256"] == POOL_TERMS_HASH and manifest["reward_rate_bps"] == 13000
    assert all(spec.slot_cap("rerun", row[1], row[3]) == row[-1] for row in slots)
    loaded = spec.load(manifest)
    assert loaded.batch_id == batch and len(loaded.slots) == 800


def test_the_rerun_receipts_are_the_ones_migration_940_approves():
    preview = pytest.importorskip("scripts.collection_p_panel").preview
    sql = RERUN.read_text(encoding="utf-8")
    _, _, slots = spec.plan("rerun")
    for scope, rows, cost, digest_hex in (
            ("canary", slots[:2], 4_040_000, "47faf88f625020b0a8b6bf857c844e9a550f4c30f81503e73887be3d71bceeae"),
            ("remainder", slots[2:], 1_611_960_000, "da5ef6226cc4720344bb9b93fc453d9c7b8959ebb5447e37174e01810019de62")):
        receipt, result = preview("rerun", scope)
        assert receipt["slots"] == rows and receipt["scope"] == f"{spec.EXPERIMENT}-rerun-{scope}"
        assert (result["scope_sha256"], result["maximum_inference_microusd"]) == (digest_hex, cost)
        assert sql.count(f"'{digest_hex}'") == 2 and f"('{digest_hex}',{len(rows)},{cost}::bigint)" in sql
        assert f",{len(rows)},{cost})" in sql
    assert preview("rerun")[1]["scope_sha256"] not in sql
    assert sorted(set(re.findall(r"'([0-9a-f]{64})'", sql))) == sorted([
        "47faf88f625020b0a8b6bf857c844e9a550f4c30f81503e73887be3d71bceeae",
        "da5ef6226cc4720344bb9b93fc453d9c7b8959ebb5447e37174e01810019de62"])


# ---------------------------------------------------------------- campaign and replay (stub engine)


def _stub(monkeypatch):
    """A stub engine that records the protocol it was asked for and returns that protocol's opening."""
    asked = []
    opening = [{"role": "system", "content": "system"}, {"role": "user", "content": "user"}]
    formats = {"v1": {"type": "json_schema", "json_schema": {"name": "v1"}},
               "v2": {"type": "json_schema", "json_schema": {"name": "v2"}}}

    def registered(unit, protocol="v1"):
        return {"unit": unit, "scenario_id": cases.scenario_id(unit), "task_sha256": "a" * 64,
                "initial_messages_sha256": digest(opening), "action_schema_sha256": digest(formats[protocol])}

    def advance(root, unit, contents, *, end=None, protocol="v1"):
        asked.append(protocol)
        identity = {k: registered(unit, protocol)[k] for k in ("unit", "task_sha256", "initial_messages_sha256",
                                                               "action_schema_sha256")}
        messages = [dict(m) for m in opening]
        for index, content in enumerate(contents):
            if not json.loads(content)["calls"]:
                return {**identity, "state": "terminal", "finish": "answered", "turns": len(contents),
                        "tool_call_counts": {"write_file": index}, "passed": True, "score": 1.0, "hard_fail": False,
                        "verdict": {}}
            messages += [{"role": "assistant", "content": content}, {"role": "user", "content": str(index)}]
        return {**identity, "state": "open", "messages": messages, "response_format": formats[protocol],
                "tool_call_counts": {}}

    monkeypatch.setattr(campaign, "cases", SimpleNamespace(
        advance=advance, replay_session=lambda *_: nullcontext(advance), case=registered, pins=cases.pins,
        scenario_id=cases.scenario_id, MAX_TURNS=cases.MAX_TURNS,
        HARNESS_COMMIT=cases.HARNESS_COMMIT))
    return asked, formats


def _scripted(model, script):
    sent = []

    def call(body):
        index = len(sent)
        reply = {"id": f"gen-{index}", "model": REVISIONS[model],
                 "usage": {"prompt_tokens": 100, "completion_tokens": 10},
                 "choices": [{"finish_reason": "stop", "message": {"role": "assistant", "content": script[index]}}]}
        sent.append((body, reply))
        return reply

    return call, sent


def _exchanges(sent):
    return [{"id": f"eval-{i}", "request_sha256": digest(body), "generation_id": reply["id"],
             "response": json.dumps(reply)} for i, (body, reply) in enumerate(sent)]


WRITE_V2 = json.dumps({"answer": None, "calls": [{"write_file": {"path": "qualification.json", "content": "{}"}}]})
DONE = json.dumps({"answer": "insufficient", "calls": []})


@pytest.mark.parametrize("model", campaign.MODELS)
def test_a_v2_run_sends_the_v2_schema_records_v2_provenance_and_replays_only_as_v2(monkeypatch, model):
    asked, formats = _stub(monkeypatch)
    call, sent = _scripted(model, [WRITE_V2, DONE])
    grade = campaign.run_case("root", P8, model, call, protocol="v2")
    assert set(asked) == {"v2"} and [body["response_format"] for body, _ in sent] == [formats["v2"]] * 2
    assert (grade["finish"], grade["passed"], grade["turns"]) == ("answered", True, 2)
    assert (grade["provenance"]["cases_sha256"], grade["provenance"]["engine_sha256"]) == cases.pins("v2")
    assert grade["provenance"]["action_schema_sha256"] == digest(formats["v2"])
    asked.clear()
    replayed = campaign.replay("root", P8, model, _exchanges(sent), protocol="v2")
    assert set(asked) == {"v2"}
    assert {k: v for k, v in replayed.items() if k != "seconds"} == {k: v for k, v in grade.items() if k != "seconds"}
    # The same exchanges never replay under v1: the first request it would build differs.
    with pytest.raises(campaign.PPanelCampaignError, match="differs from the original provider exchange"):
        campaign.replay("root", P8, model, _exchanges(sent))
    # A v1 run of the same unit keeps the v1 grade shape and the v1 pins.
    v1_call, _ = _scripted(model, [WRITE_V2, DONE])
    v1_grade = campaign.run_case("root", P8, model, v1_call)
    assert set(v1_grade) == set(grade) and set(v1_grade["provenance"]) == set(grade["provenance"])
    assert (v1_grade["provenance"]["cases_sha256"], v1_grade["provenance"]["engine_sha256"]) == cases.pins("v1")


# ---------------------------------------------------------------- gateway


def _fake_hash(unit, model, history, protocol):
    return sha256(json.dumps([unit, model, list(history), protocol]).encode()).hexdigest()


@pytest.fixture
def gate(monkeypatch, tmp_path):
    monkeypatch.setenv("LAB_ARENA_STANDING_VAULT", "1")
    monkeypatch.setenv("LEAD_ORDER_VAULT_CALLER_TOKEN", TOKEN)
    monkeypatch.setenv(cases.HARNESS_ENV, str(tmp_path))
    monkeypatch.setattr(gateway, "route_prices", lambda *args, **kwargs: {"internal_reasoning": "0"})
    seen = []

    def wire(root, unit, model, history, protocol="v1", frozen_route=None):
        assert Path(root) == tmp_path
        seen.append((unit, model, list(history), protocol))
        return _fake_hash(unit, model, history, protocol)

    monkeypatch.setattr(campaign, "wire_hash", wire)
    return seen


def _doc(protocol, model=SONNET, unit=P8, turn=0, *, opening=None, schema=None, request_hash=None):
    history = [f"visible reply {index}" for index in range(turn)]
    doc = dict(namespace="evaluation", purpose="evaluation_chat_v1", request=f"eval-{turn}", job="job",
               lease="lease", boot="boot", envelope_hash="b" * 64, hotkey="miner",
               request_hash=request_hash or _fake_hash(unit, model, history, protocol), model=model,
               route=campaign.ROSTER_ROUTES[model], limits=campaign.provider_policy(model)["max_price"],
               tokens=campaign.MAX_OUTPUT_TOKENS, wire_bytes=4096,
               initial_messages_sha256="sha256:" + cases.case(unit, opening or protocol)["initial_messages_sha256"],
               response_schema_sha256="sha256:" + cases.case(unit, schema or protocol)["action_schema_sha256"],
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


@pytest.mark.parametrize("model", campaign.MODELS)
@pytest.mark.parametrize("unit", [P8, BRIEF])
@pytest.mark.parametrize("turn", [0, 2])
def test_a_v2_request_is_rebuilt_by_the_v2_engine_and_bound_to_the_rerun_batch(gate, model, unit, turn):
    calls = []
    doc = _doc("v2", model, unit, turn)
    _consume(doc, calls)
    [(name, args)] = calls
    assert name == "collection_consume_evaluation_request_v1" and args["p_batch"] == RERUN_BATCH
    assert (args["p_scenario"], args["p_model"], args["p_hash"]) == (cases.scenario_id(unit), model, doc["request_hash"])
    assert gate == [(unit, model, doc["assistant_history"], "v2")]


def test_a_v1_request_of_the_same_unit_keeps_the_job_row_path(gate):
    calls = []
    _consume(_doc("v1", MINI, P8, 1), calls)
    [(name, args)] = calls
    assert name == "collection_consume_evaluation_request_v2" and "p_batch" not in args
    assert gate == [(P8, MINI, ["visible reply 0"], "v1")]


V2_REFUSALS = {
    # Neither protocol's opening verifies with the other's schema.
    "v2_opening_with_v1_schema": (lambda: _doc("v2", schema="v1"), "policy"),
    "v1_opening_with_v2_schema": (lambda: _doc("v1", schema="v2"), "policy"),
    # A request rebuilt under the other protocol is not the request the engine expects.
    "v2_opening_with_the_v1_request": (lambda: _doc("v2", request_hash=_fake_hash(P8, SONNET, [], "v1")), "wire"),
    "v1_opening_with_the_v2_request": (lambda: _doc("v1", request_hash=_fake_hash(P8, SONNET, [], "v2")), "wire"),
    # The rerun has heldout-P8 and V3-BRIEF-REVIEW-DEV only, and only the gap read's two arms.
    "v2_contact_unit": (lambda: _doc("v2", unit=CONTACT), "policy"),
    "v2_teacher": (lambda: _doc("v2", campaign.ROSTER_MODELS[2]), "policy"),
    "v2_mini_on_the_sonnet_route": (lambda: {**_doc("v2", MINI), "route": campaign.ROUTES[SONNET]}, "policy"),
}


@pytest.mark.parametrize("case", sorted(V2_REFUSALS))
def test_the_gateway_refuses_cross_protocol_and_out_of_stage_requests_before_any_reservation(gate, case):
    build, reason = V2_REFUSALS[case]
    calls = []
    with pytest.raises(ValueError, match=reason):
        _consume(build(), calls)
    assert calls == []


# ---------------------------------------------------------------- the real engine (staged tree)


def _v1_form(content):
    action = json.loads(content)
    return json.dumps({"calls": [{"name": name, "arguments": args} for call in action["calls"]
                                 for name, args in call.items()], "answer": action["answer"]})


def _script(unit):
    write = {"write_file": {"path": "qualification.json", "content": json.dumps({"decision": "insufficient"})}}
    return [json.dumps({"answer": None, "calls": [{"list_files": {}}]}),
            json.dumps({"answer": None, "calls": [{"read_file": {"path": "research-order.md"}}]}),
            json.dumps({"answer": None, "calls": [write]}),
            json.dumps({"answer": None, "calls": [{"list_files": {}}]}),
            json.dumps({"answer": "insufficient", "calls": []})]


@requires_harness
@pytest.mark.parametrize("protocol", ["v1", "v2"])
def test_replay_matches_fresh_processes_even_after_a_workspace_write(protocol):
    history = _script(P8)
    if protocol == "v1":
        history = [_v1_form(action) for action in history]
    with cases.replay_session(HARNESS, protocol) as step:
        for count in range(len(history) + 1):
            expected = cases.advance(HARNESS, P8, history[:count], protocol=protocol)
            assert step(HARNESS, P8, history[:count], protocol=protocol) == expected


@requires_harness
@pytest.mark.parametrize("unit", [P8, BRIEF])
def test_a_scripted_v2_run_writes_its_file_and_grades_as_the_same_v1_actions_do(unit):
    script = _script(unit)
    v2_open = cases.advance(HARNESS, unit, script[:-1], protocol="v2")
    v1_open = cases.advance(HARNESS, unit, [_v1_form(c) for c in script[:-1]])
    assert v2_open["state"] == v1_open["state"] == "open"
    assert v2_open["action_schema_sha256"] == cases.case(unit, "v2")["action_schema_sha256"]
    # Every tool result is the same under both protocols; the write landed in the workspace.
    v2_results = [m["content"] for m in v2_open["messages"][3::2]]
    v1_results = [m["content"] for m in v1_open["messages"][3::2]]
    assert v2_results == v1_results and len(v2_results) == 4
    assert "qualification.json" in json.loads(v2_results[3])["tool_results"][0]["output"]
    assert v2_open["tool_call_counts"] == v1_open["tool_call_counts"] == {"list_files": 2, "read_file": 1,
                                                                          "write_file": 1}
    # Only the opening and the action schema differ: v2's carries v2's protocol and its own schema.
    assert v2_open["messages"][0]["content"] != v1_open["messages"][0]["content"]
    assert v2_open["messages"][1] == v1_open["messages"][1]
    assert v2_open["task_sha256"] == v1_open["task_sha256"]
    v2_end = cases.advance(HARNESS, unit, script, protocol="v2")
    v1_end = cases.advance(HARNESS, unit, [_v1_form(c) for c in script])
    keys = ("state", "finish", "turns", "tool_call_counts", "score", "hard_fail", "passed", "verdict")
    assert {k: v2_end[k] for k in keys} == {k: v1_end[k] for k in keys}
    assert v2_end["finish"] == "answered"
    # A call in the other protocol's shape is an invalid action, graded like any other.
    assert cases.advance(HARNESS, unit, [_v1_form(script[0])], protocol="v2")["finish"] == "invalid_actions"
    assert cases.advance(HARNESS, unit, [script[0]])["finish"] == "invalid_actions"


@requires_harness
@pytest.mark.parametrize("unit", [P8, BRIEF])
def test_the_real_v2_schema_names_every_tool_first(unit):
    opening = cases.advance(HARNESS, unit, [], protocol="v2")
    branches = opening["response_format"]["json_schema"]["schema"]["properties"]["calls"]["items"]["anyOf"]
    names = [next(iter(branch["properties"])) for branch in branches]
    assert "write_file" in names and "read_file" in names
    for name, branch in zip(names, branches):
        assert list(json.loads(canonical_json(branch))["properties"]) == [name] and branch["required"] == [name]
    assert "Each call is an object with exactly one key" in opening["messages"][0]["content"]


@requires_harness
@pytest.mark.parametrize("model", campaign.MODELS)
def test_the_real_v2_run_replays_as_v2_and_never_as_v1(model):
    script = _script(P8)
    call, sent = _scripted(model, script)
    grade = campaign.run_case(HARNESS, P8, model, call, protocol="v2")
    assert grade["finish"] == "answered" and grade["counts"]["requests"] == 5
    assert grade["provenance"]["action_schema_sha256"] == cases.case(P8, "v2")["action_schema_sha256"]
    replayed = campaign.replay(HARNESS, P8, model, _exchanges(sent), protocol="v2")
    assert {k: v for k, v in replayed.items() if k != "seconds"} == {k: v for k, v in grade.items() if k != "seconds"}
    with pytest.raises(campaign.PPanelCampaignError, match="differs from the original provider exchange"):
        campaign.replay(HARNESS, P8, model, _exchanges(sent))
    # The gateway's wire check: v1 builds a different opening request, and v1 reads a v2 history as an
    # invalid action that has already ended the unit.
    assert campaign.wire_hash(HARNESS, P8, model, script[:2], protocol="v2") == digest(sent[2][0])
    assert campaign.wire_hash(HARNESS, P8, model, [], protocol="v2") == digest(sent[0][0])
    assert campaign.wire_hash(HARNESS, P8, model, []) != digest(sent[0][0])
    with pytest.raises(ValueError, match="p_panel_evaluation_already_terminal"):
        campaign.wire_hash(HARNESS, P8, model, script[:2])


# ---------------------------------------------------------------- migrations 939 and 940


def _sql(path):
    return path.read_text(encoding="utf-8")


def _numbers():
    return sorted(int(path.name.split("-", 1)[0]) for path in SCRIPTS.glob("[0-9]*-*.sql"))


def test_939_withdraws_only_the_unissued_sonnet_brief_draws_of_the_remainder():
    sql = _sql(WITHDRAW)
    assert _numbers().count(939) == 1
    _, batch, slots = spec.plan("remainder")
    assert f"p_panel_remainder constant text:='{batch}';" in sql and batch == V1_BATCHES["remainder"][0]
    assert f"sonnet constant text:='{SONNET}';" in sql
    brief = [row for row in slots if row[2].startswith("PBR-")]
    assert [row[1] for row in brief] == list(range(380, 760))
    withdrawn = [row[1] for row in brief if row[3] == SONNET]
    assert withdrawn == list(range(380, 759, 2)) and len(withdrawn) == 190
    assert all(row[3] == MINI for row in brief if row[1] % 2)
    # One DELETE, of selected draws with no job, in exactly that slot range; nothing else is written.
    assert sql.count("DELETE FROM") == 1 and "DELETE FROM public.collection_selected_slots t" in sql
    assert sql.count("t.slot BETWEEN 380 AND 758 AND t.slot%2=0") == 2
    assert sql.count("AND NOT EXISTS (SELECT FROM public.collection_jobs j") == 2
    for verb in ("UPDATE ", "INSERT ", "ALTER ", "CREATE ", "DROP ", "TRUNCATE"):
        assert verb not in sql.split("BEGIN;", 1)[1], verb
    assert "work_rank" not in sql.split("BEGIN;", 1)[1] and "held_evaluation_draws" not in sql.split("BEGIN;", 1)[1]
    assert "(x.scenario LIKE 'PBR-s%') <> (x.n-1 BETWEEN 380 AND 759)" in sql
    assert "IF left_ready<>0 OR removed>190 THEN" in sql
    assert spec.batch_id("rerun") not in sql


def _constants(sql):
    return dict(re.findall(r"^\s*([a-z0-9_]+) constant text:='([^']*)';", sql, re.M))


def _concat(expr, names, known=None):
    out = []
    for part in (piece.strip() for piece in expr.split("||")):
        literal = re.fullmatch(r"'((?:[^']|'')*)'", part)
        quoted = re.fullmatch(r"quote_literal\(([a-z0-9_]+)\)", part)
        if part == "known":
            out.append(known)
        elif quoted:
            out.append("'" + names[quoted[1]] + "'")
        elif literal:
            out.append(literal[1].replace("''", "'"))
        else:
            raise AssertionError("unexpected expression part: " + part)
    return "".join(out)


def _predicates(sql):
    names = _constants(sql)
    known = _concat(re.search(r"^\s*known text:=(.*);$", sql, re.M)[1], names)
    return tuple(_concat(re.search(rf"^\s*{which} text:=(.*);$", sql, re.M)[1], names, known)
                 for which in ("marker", "extended"))


def _dispatch(sql, which):
    names = _constants(sql)
    found = re.search(rf"^\s*{which}:=format\('((?:[^']|'')*)',(.*)\);$", sql, re.M)
    parts = found[1].replace("''", "'").split("%L")
    args = [names[name.strip()] for name in found[2].split(",")]
    return parts[0] + "".join("'" + arg + "'" + part for arg, part in zip(args, parts[1:]))


def test_940_registers_exactly_the_rerun_plan():
    sql = _sql(RERUN)
    names = _constants(sql)
    manifest, batch, slots = spec.plan("rerun")
    assert _numbers().count(940) == 1
    assert names["p_panel_rerun"] == batch == RERUN_BATCH
    assert names["poet_commit"] == cases.HARNESS_COMMIT and names["terms"] == POOL_TERMS_HASH
    assert (names["sonnet"], names["mini"]) == campaign.MODELS
    units = json.loads(re.search(r"pp_units constant jsonb:='(\[.*?\])'::jsonb;", sql, re.S)[1])
    assert units == [row[2] for row in slots[::2]] == [row[2] for row in slots[1::2]] and len(set(units)) == 400
    assert "generate_series(0,799)" in sql and "slot BETWEEN 0 AND 799" in sql and sql.count("slot BETWEEN") == 2
    assert "jsonb_agg(CASE WHEN slot%2=0 THEN sonnet ELSE mini END ORDER BY slot)" in sql
    assert "VALUES(p_panel_rerun,'evaluation','evaluation_chat_v1',pp_routes,pp_caps,ARRAY[0,1],64)" in sql
    assert ("pp_routes constant jsonb:=jsonb_build_object(sonnet,'google-vertex/global',mini,'primeintellect/flex');"
            in sql and campaign.ROUTES == {SONNET: "google-vertex/global", MINI: "primeintellect/flex"})
    assert "pp_caps constant jsonb:=jsonb_build_object(sonnet,3890000,mini,150000);" in sql
    assert campaign.CAPS_MICROUSD == {SONNET: 3_890_000, MINI: 150_000}
    assert "budget_microusd=CASE WHEN slot%%2=0 THEN 3890000 ELSE 150000 END" in sql
    assert re.findall(r"scenario_id ~ '([^']+)'", sql) == [r"^(PH8|PBR)-s[1-9][0-9]{0,7}$"]
    assert all(re.fullmatch(r"^(PH8|PBR)-s[1-9][0-9]{0,7}$", unit) for unit in units)
    assert "deepline_key_id IS NULL AND reward_rate_bps IS NOT DISTINCT FROM 13000" in sql
    assert "WHERE b.batch_id IN (p_panel_price_check,p_panel_remainder) AND u ~ '^(PH8|PBR)-')" in sql
    assert names["p_panel_price_check"] == V1_BATCHES["price_check"][0]
    assert names["p_panel_remainder"] == V1_BATCHES["remainder"][0]
    # 1,616.00 USD of caps paid by miners, 2,100.80 USD of SN71 subnet emissions at the 1.30x rate.
    assert "1,616,000,000 micro-USD" in sql and "2,100.80 USD of SN71 subnet emissions" in sql
    assert 1_616_000_000 * 13_000 // 10_000 == 2_100_800_000


def test_940_chains_onto_929_922_and_leaves_the_v1_job_row_list_alone():
    sql = _sql(RERUN)
    before = _sql(SCRIPTS / "929-p-panel-open-teacher-price-check-rosters.sql")
    remainder = _sql(SCRIPTS / "922-p-panel-remainder-evaluation-roster.sql")
    marker_929, extended_929 = _predicates(before)
    marker, extended = _predicates(sql)
    assert marker == extended_929 and extended == marker[:-1] + ",'" + RERUN_BATCH + "')"
    names_929, names = _constants(before), _constants(sql)
    assert all(names[name] == value for name, value in names_929.items() if value.startswith("pool-"))
    assert "IF NOT EXISTS (SELECT FROM public.collection_evaluation_rosters WHERE batch_id=pp_open_nemotron_flash)" in sql
    assert "IF strpos(body,pp_open_nemotron_flash)=0 THEN RAISE EXCEPTION 'unexpected synthetic key scope predecessor'" in sql
    # 922 last wrote the Mini dispatch guard and the roster sizes; nothing between 922 and 940 rewrote them.
    assert _dispatch(sql, "old_dispatch") == _dispatch(remainder, "new_dispatch")
    assert _dispatch(sql, "new_dispatch") == _dispatch(sql, "old_dispatch")[:-2] + ",'" + RERUN_BATCH + "'))"
    sizes = "total NOT IN (72,80,96,160,200,600,1520)"
    assert remainder.count(sizes) == 2 and sql.count(sizes) == 2
    assert sql.count("total NOT IN (72,80,96,160,200,600,800,1520)") == 2
    for path in SCRIPTS.glob("[0-9]*-*.sql"):
        if 922 < int(path.name.split("-", 1)[0]) < 940:
            text = _sql(path)
            assert "total NOT IN" not in text and "old_dispatch" not in text, path.name
    # The job-row path (v2 consume, the v1 protocol's) never names the rerun batch.
    assert "CREATE OR REPLACE FUNCTION" not in sql and "EXECUTE replace(body,v2_marker" not in sql
    for path in SCRIPTS.glob("[0-9]*-*.sql"):
        text = _sql(path)
        if path == SCRIPTS / "986-base-skill-mini-evaluation-rosters.sql":
            # 986 pins the exact end of 940's Mini Flex dispatch predicate.
            # It may mention the rerun only there. The PG test checks v2 byte-for-byte.
            suffix = _dispatch(sql, "new_dispatch").rsplit(",", 1)[1]
            assert suffix == "'" + RERUN_BATCH + "'))"
            dispatch = text.split("f := 'public.collection_dispatch_vault_reservation_v1(", 1)[1]
            guard = dispatch.split("old_marker := format('%L,%L))',", 1)[1].split(";", 1)[0]
            assert guard.strip().endswith("'" + RERUN_BATCH + "')")
            assert text.count(RERUN_BATCH) == 1
        elif RERUN_BATCH in text:  # 953 carries it forward only as a predecessor in its predicate lists
            assert path in (RERUN, NAMED_ROSTERS), path.name
    assert "the v1 job-row path names the v2 rerun batch" in sql
    # The single-turn size list is checked only where it lives (consume), never in the job guard.
    assert "OR (f=consume_fn AND strpos(body,'CASE WHEN total IN (96,160,200,600) THEN 1')=0) THEN" in sql
    assert "'CASE WHEN total IN (96,160,200,600) THEN 1'" in _sql(SCRIPTS / "911-email-rl-evaluation-rosters.sql")
    # 940 refuses to run before 939 has withdrawn the remainder's unissued Sonnet BRIEF draws.
    assert "THEN RAISE EXCEPTION 'migration 940 requires migration 939'; END IF;" in sql
    assert sql.count("t.slot BETWEEN 380 AND 758 AND t.slot%2=0") == 1
    assert "<> 2 THEN" in sql and "approved 940 evaluation scopes differ" in sql


def test_953_chains_onto_940_and_registers_only_named_batch_rosters():
    from lab_arena import collection_p_panel_spec as spec

    sql, before = _sql(NAMED_ROSTERS), _sql(RERUN)
    assert _numbers().count(953) == 1
    marker_940, extended_940 = _predicates(before)
    marker, extended = _predicates(sql)
    added = spec.FRONTIER_STAGES + spec.OFF_STAGES
    assert marker == extended_940
    assert extended == marker[:-1] + "".join(",'" + spec.batch_id(stage) + "'" for stage in added) + ")"
    names_940, names = _constants(before), _constants(sql)
    assert all(names[name] == value for name, value in names_940.items() if value.startswith("pool-"))
    assert {names["pp_" + stage] for stage in added} == {spec.batch_id(stage) for stage in added}
    # 953 keeps every roster size; its three 200-slot Opus rosters alone stay multi-turn, by name.
    assert "total NOT IN (" not in sql.replace("strpos(body,'total NOT IN (72,80,96,160,200,600,800,1520)')=0", "")
    assert "single_turn constant text:='CASE WHEN total IN (96,160,200,600) THEN 1';" in sql
    assert ("multi_turn:=format('CASE WHEN total IN (96,160,200,600) AND b.batch_id NOT IN (%L,%L,%L) THEN 1',"
            "pp_opus_p10,pp_opus_p9,pp_opus_p8);") in sql
    assert "'CASE WHEN total IN (96,160,200,600) THEN 1'" in _sql(SCRIPTS / "911-email-rl-evaluation-rosters.sql")
    for path in SCRIPTS.glob("[0-9]*-*.sql"):
        if 940 < int(path.name.split("-", 1)[0]) < 953:
            text = _sql(path)
            assert "total NOT IN" not in text and "collection_synthetic_key_scope" not in text, path.name
            assert not any(spec.batch_id(stage) in text for stage in added), path.name
    # No function is created; the job-row path (v2 consume) is only read, never rewritten.
    assert "CREATE OR REPLACE FUNCTION" not in sql and "the job-row path names a named-batch P-panel roster" in sql
    assert "THEN RAISE EXCEPTION 'migration 953 requires migration 940'; END IF;" in sql
    # Only the four canaries are approved: 10 slots, 3,600,000 micro-USD of caps.
    assert "<> 4 THEN" in sql and "approved 953 evaluation scopes differ" in sql
    assert sql.count("SN71 P-panel") == 4 and "remainder" not in sql.split("approved_scopes(", 1)[1]


def test_954_chains_onto_953_and_registers_only_the_three_sol_rosters():
    from lab_arena import collection_p_panel_spec as spec

    sql = _sql(SOL_ROSTERS)
    assert _numbers().count(954) == 1
    # Only a later P-panel roster migration supersedes this roster: 963 chains onto it, then 965 through 973.
    rosters = sorted(SCRIPTS.glob("[0-9]*-p-panel-*-rosters.sql"), key=lambda path: int(path.name.split("-", 1)[0]))
    assert rosters[-7:] == [SOL_ROSTERS, SINGLE_ROSTERS, PARASAIL_KIMI_ROSTERS, CRUSOE_ROSTERS, PICK_ROSTERS,
                            MORE_PICK_ROSTERS, PARASAIL_PICK_ROSTERS]
    names = _constants(sql)
    marker, extended = (_concat(re.search(rf"^\s*{which} text:=(.*);$", sql, re.M)[1], names)
                        for which in ("marker", "extended"))
    # 954's marker is the tail of 953's predicate list; it appends exactly the three Sol batches.
    assert _predicates(_sql(NAMED_ROSTERS))[1].endswith(marker)
    assert marker.startswith("'" + spec.batch_id("opus_p10") + "'")
    assert extended == marker[:-1] + "".join(",'" + spec.batch_id(stage) + "'" for stage in SOL_954) + ")"
    assert {names["pp_" + stage] for stage in SOL_954} == {spec.batch_id(stage) for stage in SOL_954}
    assert all(names["pp_" + stage] == spec.batch_id(stage)
               for stage in spec.FRONTIER_STAGES + spec.OFF_STAGES + SOL_954)
    # Sol on azure at 300,000 micro-USD per job; multi-turn by name like the Opus rosters.
    assert "pp_caps:=jsonb_build_object(sol,300000);" in sql and "pp_routes:=jsonb_build_object(sol,'azure');" in sql
    assert names["sol"] == "openai/gpt-6.2-sol"
    assert ("multi_turn:=format('CASE WHEN total IN (96,160,200,600) AND b.batch_id NOT IN (%L,%L,%L,%L,%L,%L) THEN 1',"
            in sql)
    assert "CREATE OR REPLACE FUNCTION" not in sql and "the job-row path names a named-batch P-panel roster" in sql
    assert "THEN RAISE EXCEPTION 'migration 954 requires migration 953'; END IF;" in sql
    # Only one canary per panel: 3 scopes, 6 slots, each saying safety retention was in effect.
    approvals = sql.split("approved_scopes(", 1)[1]
    assert "<> 3 THEN" in sql and "approved 954 evaluation scopes differ" in sql
    assert approvals.count("SN71 P-panel GPT-6.2-Sol") == 3 == approvals.count("safety retention in effect")
    from scripts.collection_p_panel import preview
    for stage in SOL_954:
        receipt, summary = preview(stage, "canary")
        assert (summary["selected_slots"], summary["maximum_inference_microusd"]) == (2, 600_000)
        assert f"('{summary['scope_sha256']}',2,600000::bigint)" in sql
    assert "SAFETY RETENTION IS IN EFFECT" in sql and "every new exemption needs its own named decision" in sql


def test_956_approves_the_same_50_contact_p10_units_for_opus_and_sol():
    from lab_arena import collection_p_panel_spec as spec
    from scripts.collection_p_panel import preview

    sql = _sql(FRONTIER_P10_BATCH_1)
    assert _numbers().count(956) == 1
    units = []
    for stage, cap, digest_hex in (
            ("opus_p10", 25_000_000, "a114c2e1f7b34d0207d710545c9e90bfd4f8e5bae2d3f24729a6c0cc53a19580"),
            ("sol_p10", 15_000_000, "09d0e4b43bd74d396f079d460068c067a3bf1268dc54d5d0548bf71e43f0b47f")):
        receipt, summary = preview(stage, "slots:2-52")
        assert summary["batch"] == spec.batch_id(stage) and f"'{spec.batch_id(stage)}'" in sql
        assert (summary["scope_sha256"], summary["selected_slots"], summary["maximum_inference_microusd"]) == (
            digest_hex, 50, cap)
        assert sql.count(f"'{digest_hex}'") == 2 and f"('{digest_hex}',50,{cap}::bigint)" in sql
        assert [row[1] for row in receipt["slots"]] == list(range(2, 52))
        units.append([row[2] for row in receipt["slots"]])
    assert units[0] == units[1] and units[0][0] == "PC10-s40000002" and units[0][-1] == "PC10-s40000051"
    assert sorted(set(re.findall(r"'([0-9a-f]{64})'", sql))) == sorted([
        "09d0e4b43bd74d396f079d460068c067a3bf1268dc54d5d0548bf71e43f0b47f",
        "a114c2e1f7b34d0207d710545c9e90bfd4f8e5bae2d3f24729a6c0cc53a19580"])
    assert "<> 2 THEN" in sql and "approved 956 evaluation scopes differ" in sql
    assert "CREATE OR REPLACE FUNCTION" not in sql and "DELETE" not in sql.upper().replace("DELETES", "")


FRONTIER_BATCHES = {
    "957-approve-p-panel-frontier-batches-p10-rest-p9-p8-first.sql": [
        (stage, scope) for scope in ("slots:52-102", "slots:102-152", "slots:152-200")
        for stage in ("opus_p10", "sol_p10")
    ] + [(stage, "slots:2-52") for stage in ("opus_p9", "sol_p9", "opus_p8", "sol_p8")],
    "958-approve-p-panel-frontier-batches-p9-p8-rest.sql": [
        (f"{model}_{panel}", scope) for panel in ("p9", "p8")
        for scope in ("slots:52-102", "slots:102-152", "slots:152-200") for model in ("opus", "sol")
    ],
}


@pytest.mark.parametrize("name", sorted(FRONTIER_BATCHES))
def test_frontier_batch_migrations_approve_exactly_their_planned_receipts(name):
    from scripts.collection_p_panel import preview

    sql = _sql(SCRIPTS / name)
    number = int(name.split("-", 1)[0])
    assert _numbers().count(number) == 1
    digests, by_scope = [], {}
    for stage, scope in FRONTIER_BATCHES[name]:
        receipt, summary = preview(stage, scope)
        assert f"'{summary['batch']}'" in sql
        cap = {"opus": 500_000, "sol": 300_000}[stage.split("_")[0]]
        assert summary["maximum_inference_microusd"] == cap * summary["selected_slots"]
        row = f"('{summary['scope_sha256']}',{summary['selected_slots']},{summary['maximum_inference_microusd']}::bigint)"
        assert sql.count(f"'{summary['scope_sha256']}'") == 2 and row in sql
        digests.append(summary["scope_sha256"])
        by_scope.setdefault((stage.split("_")[1], scope), []).append([r[2] for r in receipt["slots"]])
    # Opus and Sol always get the same units, and nothing beyond these receipts is approved.
    assert all(len(units) == 2 and units[0] == units[1] for units in by_scope.values())
    assert sorted(set(re.findall(r"'([0-9a-f]{64})'", sql))) == sorted(digests)
    assert f"<> {len(digests)} THEN" in sql and f"approved {number} evaluation scopes differ" in sql
    assert "CREATE OR REPLACE FUNCTION" not in sql and "DELETE " not in sql.upper()


def test_963_chains_onto_954_and_registers_only_the_eight_single_model_rosters():
    from lab_arena import collection_p_panel_spec as spec
    from scripts.collection_p_panel import preview

    sql = _sql(SINGLE_ROSTERS)
    assert _numbers().count(963) == 1
    rosters = sorted(SCRIPTS.glob("[0-9]*-p-panel-*-rosters.sql"), key=lambda path: int(path.name.split("-", 1)[0]))
    assert rosters[-6:] == [SINGLE_ROSTERS, PARASAIL_KIMI_ROSTERS, CRUSOE_ROSTERS, PICK_ROSTERS, MORE_PICK_ROSTERS,
                            PARASAIL_PICK_ROSTERS]
    names = _constants(sql)
    marker, extended = (_concat(re.search(rf"^\s*{which} text:=(.*);$", sql, re.M)[1], names)
                        for which in ("marker", "extended"))
    # 963's marker is 954's extended list; it appends exactly the eight single-model batches, in plan order.
    sol_names = _constants(_sql(SOL_ROSTERS))
    assert marker == _concat(re.search(r"^\s*extended text:=(.*);$", _sql(SOL_ROSTERS), re.M)[1], sol_names)
    assert extended == marker[:-1] + "".join(",'" + spec.batch_id(stage) + "'" for stage in SOLO_963) + ")"
    assert all(names["pp_" + stage] == spec.batch_id(stage)
               for stage in spec.FRONTIER_STAGES + spec.OFF_STAGES + SOL_954 + SOLO_963)
    assert spec.SOLO_STAGES[:22] == SOLO_963 + SOLO_965 + SOLO_966
    assert set(SOLO_970) < set(spec.SOLO_STAGES[22:])
    # Each roster's units, model and route are the plan's.
    for stage in SOLO_963:
        _, batch, slots = spec.plan(stage)
        units = re.search(rf"^ u_{stage} constant jsonb:='(.*?)'::jsonb;$", sql, re.M | re.S)[1]
        assert json.loads(units) == [slot[2] for slot in slots]
        (model, route), = spec.stage_routes(stage).items()
        alias = {ranked_campaign.DEEPSEEK_V4_PRO: "deepseek_pro", ranked_campaign.DEEPSEEK_V41_FLASH_1214: "flash_1214"}
        assert names[alias[model]] == model
        assert f"(pp_{stage},u_{stage},'" in sql and re.search(
            rf"\(pp_{stage},u_{stage},'[^']+',{alias[model]},'{re.escape(route)}'\)", sql)
    assert "pp_caps:=jsonb_build_object(r.model,150000);" in sql and "budget_microusd=150000" in sql
    # Multi-turn by name: the six frontier rosters and these eight.
    multi = re.search(r"multi_turn:=format\('CASE WHEN total IN \(96,160,200,600\) AND b\.batch_id NOT IN \(((?:%L,?)+)\) THEN 1',"
                      r"\s*([^;]+)\);", sql)
    assert multi[1].count("%L") == 14
    assert [name.strip() for name in multi[2].split(",")] == (
        ["pp_opus_p10", "pp_opus_p9", "pp_opus_p8", "pp_sol_p10", "pp_sol_p9", "pp_sol_p8"]
        + ["pp_" + stage for stage in SOLO_963])
    assert "CREATE OR REPLACE FUNCTION" not in sql and "the job-row path names a named-batch P-panel roster" in sql
    assert "THEN RAISE EXCEPTION 'migration 963 requires migration 954'; END IF;" in sql
    # Canaries only: the first two units of each DeepSeek V4 Pro roster, the first unit of each Flash 1214
    # roster. 8 scopes, 10 slots, 1,500,000 micro-USD of caps.
    approvals = sql.split("approved_scopes(", 1)[1]
    assert "<> 8 THEN" in sql and "approved 963 evaluation scopes differ" in sql and approvals.count("SN71 P-panel") == 8
    total = [0, 0]
    for stage in SOLO_963:
        receipt, summary = preview(stage, "canary")
        size = 1 if stage.startswith("flash1214_") else 2
        assert (summary["selected_slots"], summary["maximum_inference_microusd"]) == (size, 150_000 * size)
        assert [row[1] for row in receipt["slots"]] == list(range(size))
        assert f"('{summary['scope_sha256']}',{size},{150_000 * size}::bigint)" in sql
        total = [total[0] + size, total[1] + 150_000 * size]
    assert total == [10, 1_500_000]


OPEN_TEACHER_BATCHES = SCRIPTS / "964-approve-p-panel-open-teacher-batches.sql"
# 964: the rest of each 963 roster after its canary. Pro canaries are slots 0-1 and Flash canaries slot 0;
# the canary gate checks slots 0 and 1, so each Flash receipt starts at slot 1.
OPEN_TEACHER_RECEIPTS = [
    ("pro_p10_off", "slots:2-200", "b67dfb90d3fd1ea6a638dda7a961c34e803157155e35908c2ca473769caaa9dd"),
    ("pro_p9_off", "slots:2-200", "20d05702deafe44b22970f3b69d68679fbb0f7944e4780b3ba69b7df5befb2b8"),
    ("flash1214_p10_off", "slots:1-200", "a2dc4779e9a4a868a837698aa2fd259ee031cacf346f9c356544b88a6c8bb99e"),
    ("flash1214_p9_off", "slots:1-200", "070c0a29113a43a4dfdf2abbe69a02725d7e0e2f7bd5c214266f764d97ffa2bc"),
    ("flash1214_p8_off", "slots:1-200", "6558fcb4d7271cdefe329fe668f2554a22938c38cef398143c651390bb622037"),
    ("flash1214_p10", "slots:1-200", "9bef6abae102fbc70532006515e59122a32a043c68f05e8748de2be09d304483"),
    ("flash1214_p9", "slots:1-200", "14956ea95d855f129b0a26f582697ffa6e781d9c5d098572c955d501d141be18"),
    ("flash1214_p8", "slots:1-200", "05d9e5bc2d1a39a2b7042ebce776cf130fae936cf65966f6a827bdafe6d25171"),
]


@pytest.mark.parametrize("stage,scope,digest_hex", OPEN_TEACHER_RECEIPTS)
def test_964_approves_the_planned_rest_of_each_single_model_roster(stage, scope, digest_hex):
    from scripts.collection_p_panel import preview

    sql = _sql(OPEN_TEACHER_BATCHES)
    receipt, summary = preview(stage, scope)
    first = 2 if stage.startswith("pro_") else 1
    slots = [row[1] for row in receipt["slots"]]
    assert summary["batch"] == spec.batch_id(stage) and f"'{summary['batch']}'" in sql
    assert slots == list(range(first, 200)) and len(slots) <= 200
    assert (summary["scope_sha256"], summary["selected_slots"], summary["maximum_inference_microusd"]) == (
        digest_hex, 200 - first, 150_000 * (200 - first))
    assert sql.count(f"'{digest_hex}'") == 2 and f"('{digest_hex}',{200 - first},{150_000 * (200 - first)}::bigint)" in sql
    assert [row[2] for row in receipt["slots"]] == [slot[2] for slot in spec.plan(stage)[2]][first:200]


def test_964_approves_only_those_receipts_and_changes_nothing_else():
    sql = _sql(OPEN_TEACHER_BATCHES)
    assert _numbers().count(964) == 1
    assert sorted(set(re.findall(r"'([0-9a-f]{64})'", sql))) == sorted(d for _, _, d in OPEN_TEACHER_RECEIPTS)
    assert {stage for stage, _, _ in OPEN_TEACHER_RECEIPTS} == set(SOLO_963)
    assert "<> 8 THEN" in sql and "approved 964 evaluation scopes differ" in sql
    assert "'migration 964 requires migration 963'" in sql and sql.count("SN71 P-panel") == 8
    assert "CREATE OR REPLACE FUNCTION" not in sql and "DELETE " not in sql.upper() and "UPDATE " not in sql.upper()


def test_965_chains_onto_963_and_registers_only_the_eight_parasail_flash_and_kimi_rosters():
    from scripts.collection_p_panel import preview

    sql = _sql(PARASAIL_KIMI_ROSTERS)
    assert _numbers().count(965) == 1
    names = _constants(sql)
    marker, extended = (_concat(re.search(rf"^\s*{which} text:=(.*);$", sql, re.M)[1], names)
                        for which in ("marker", "extended"))
    # 965's marker is 963's extended list; it appends exactly the eight new batches, in plan order.
    assert marker == _concat(re.search(r"^\s*extended text:=(.*);$", _sql(SINGLE_ROSTERS), re.M)[1],
                             _constants(_sql(SINGLE_ROSTERS)))
    assert extended == marker[:-1] + "".join(",'" + spec.batch_id(stage) + "'" for stage in SOLO_965) + ")"
    assert all(names["pp_" + stage] == spec.batch_id(stage)
               for stage in spec.FRONTIER_STAGES + spec.OFF_STAGES + SOL_954 + SOLO_963 + SOLO_965)
    assert spec.SOLO_STAGES[8:16] == SOLO_965 and set(spec.RETIRED_STAGES) - set(SOL_954) - {"serving_kimi_p10", "serving_pro_nebius_p10", "serving_glm53flash_p9", "serving_pro_nebius_p10_r2", "serving_kimi_p10_r2", "serving_glm53flash_inceptron_p10"} == set(SOLO_963[2:] + SOLO_965[:6] + SOLO_966)
    # Each roster's units, model and route are the plan's: Flash 1214 on parasail/fp8, Kimi on deepinfra/bf16.
    alias = {ranked_campaign.DEEPSEEK_V41_FLASH_1214: "flash_1214", ranked_campaign.KIMI_K31_PRO: "kimi"}
    for stage in SOLO_965:
        _, batch, slots = spec.plan(stage)
        units = re.search(rf"^ u_{stage} constant jsonb:='(.*?)'::jsonb;$", sql, re.M | re.S)[1]
        assert json.loads(units) == [slot[2] for slot in slots]
        (model, route), = spec.stage_routes(stage).items()
        assert route == ("parasail/fp8" if model == ranked_campaign.DEEPSEEK_V41_FLASH_1214 else "deepinfra/bf16")
        assert names[alias[model]] == model
        assert re.search(rf"\(pp_{stage},u_{stage},'[^']+',{alias[model]},'{re.escape(route)}'\)", sql)
    # No retired or earlier roster is registered again.
    for stage in SOLO_963:
        assert f"(pp_{stage},u_{stage}," not in sql and f"u_{stage} constant" not in sql
    assert "pp_caps:=jsonb_build_object(r.model,150000);" in sql and "budget_microusd=150000" in sql
    # Multi-turn by name: 963's fourteen rosters and these eight.
    multi = re.search(r"multi_turn:=format\('CASE WHEN total IN \(96,160,200,600\) AND b\.batch_id NOT IN \(((?:%L,?)+)\) THEN 1',"
                      r"\s*([^;]+)\);", sql)
    assert multi[1].count("%L") == 22
    assert [name.strip() for name in multi[2].split(",")] == (
        ["pp_opus_p10", "pp_opus_p9", "pp_opus_p8", "pp_sol_p10", "pp_sol_p9", "pp_sol_p8"]
        + ["pp_" + stage for stage in SOLO_963 + SOLO_965])
    previous = re.search(r"multi_turn_963:=format\('(.*?)',\s*([^;]+)\);", sql, re.S)
    assert previous[2].split(",") == re.search(r"^ multi_turn:=format\('.*?',\s*([^;]+)\);", _sql(SINGLE_ROSTERS),
                                                re.M | re.S)[1].replace("\n", "").replace(" ", "").split(",")
    assert "CREATE OR REPLACE FUNCTION" not in sql and "the job-row path names a named-batch P-panel roster" in sql
    assert "THEN RAISE EXCEPTION 'migration 965 requires migration 963'; END IF;" in sql
    assert "DELETE " not in sql.upper() and "UPDATE " not in sql.upper()
    # Canaries only: one unit of each Flash 1214 roster, the first two units of each Kimi roster.
    # 8 scopes, 10 slots, 1,500,000 micro-USD of caps.
    approvals = sql.split("approved_scopes(", 1)[1]
    assert "<> 8 THEN" in sql and "approved 965 evaluation scopes differ" in sql and approvals.count("SN71 P-panel") == 8
    digests, total = [], [0, 0]
    for stage in SOLO_965:
        receipt, summary = preview(stage, "canary")
        size = 1 if stage.startswith("flash1214_") else 2
        assert (summary["selected_slots"], summary["maximum_inference_microusd"]) == (size, 150_000 * size)
        assert [row[1] for row in receipt["slots"]] == list(range(size))
        assert f"('{summary['scope_sha256']}',{size},{150_000 * size}::bigint)" in sql
        digests.append(summary["scope_sha256"])
        total = [total[0] + size, total[1] + 150_000 * size]
    assert total == [10, 1_500_000]
    assert sorted(set(re.findall(r"'([0-9a-f]{64})'", sql))) == sorted(digests)


def test_966_chains_onto_965_and_registers_only_the_six_crusoe_flash_rosters():
    from scripts.collection_p_panel import preview

    sql = _sql(CRUSOE_ROSTERS)
    assert _numbers().count(966) == 1
    names = _constants(sql)
    marker, extended = (_concat(re.search(rf"^\s*{which} text:=(.*);$", sql, re.M)[1], names)
                        for which in ("marker", "extended"))
    # 966's marker is 965's extended list; it appends exactly the six new batches, in plan order.
    assert marker == _concat(re.search(r"^\s*extended text:=(.*);$", _sql(PARASAIL_KIMI_ROSTERS), re.M)[1],
                             _constants(_sql(PARASAIL_KIMI_ROSTERS)))
    assert extended == marker[:-1] + "".join(",'" + spec.batch_id(stage) + "'" for stage in SOLO_966) + ")"
    assert all(names["pp_" + stage] == spec.batch_id(stage)
               for stage in spec.FRONTIER_STAGES + spec.OFF_STAGES + SOL_954 + SOLO_963 + SOLO_965 + SOLO_966)
    assert spec.SOLO_STAGES[16:22] == SOLO_966
    for stage in SOLO_966:
        _, batch, slots = spec.plan(stage)
        units = re.search(rf"^ u_{stage} constant jsonb:='(.*?)'::jsonb;$", sql, re.M | re.S)[1]
        assert json.loads(units) == [slot[2] for slot in slots]
        assert spec.stage_routes(stage) == {ranked_campaign.DEEPSEEK_V41_FLASH_1214: "crusoe/fp8"}
        assert re.search(rf"\(pp_{stage},u_{stage},'[^']+',flash_1214,'crusoe/fp8'\)", sql)
    assert names["flash_1214"] == ranked_campaign.DEEPSEEK_V41_FLASH_1214
    # No earlier roster is registered again.
    for stage in SOLO_963 + SOLO_965:
        assert f"(pp_{stage},u_{stage}," not in sql and f"u_{stage} constant" not in sql
    multi = re.search(r"multi_turn:=format\('CASE WHEN total IN \(96,160,200,600\) AND b\.batch_id NOT IN \(((?:%L,?)+)\) THEN 1',"
                      r"\s*([^;]+)\);", sql)
    assert multi[1].count("%L") == 28
    assert [name.strip() for name in multi[2].split(",")] == (
        ["pp_opus_p10", "pp_opus_p9", "pp_opus_p8", "pp_sol_p10", "pp_sol_p9", "pp_sol_p8"]
        + ["pp_" + stage for stage in SOLO_963 + SOLO_965 + SOLO_966])
    previous = re.search(r"multi_turn_965:=format\('(.*?)',\s*([^;]+)\);", sql, re.S)
    assert previous[2].split(",") == re.search(r"^ multi_turn:=format\('.*?',\s*([^;]+)\);",
                                                _sql(PARASAIL_KIMI_ROSTERS),
                                                re.M | re.S)[1].replace("\n", "").replace(" ", "").split(",")
    assert "CREATE OR REPLACE FUNCTION" not in sql and "the job-row path names a named-batch P-panel roster" in sql
    assert "THEN RAISE EXCEPTION 'migration 966 requires migration 965'; END IF;" in sql
    assert "DELETE " not in sql.upper() and "UPDATE " not in sql.upper()
    # Canaries only: one unit of each roster; 6 scopes, 6 slots, 900,000 micro-USD of caps.
    approvals = sql.split("approved_scopes(", 1)[1]
    assert "<> 6 THEN" in sql and "approved 966 evaluation scopes differ" in sql and approvals.count("SN71 P-panel") == 6
    digests = []
    for stage in SOLO_966:
        receipt, summary = preview(stage, "canary")
        assert (summary["selected_slots"], summary["maximum_inference_microusd"]) == (1, 150_000)
        assert f"('{summary['scope_sha256']}',1,150000::bigint)" in sql
        digests.append(summary["scope_sha256"])
    assert sorted(set(re.findall(r"'([0-9a-f]{64})'", sql))) == sorted(digests)


KIMI_BATCHES = SCRIPTS / "967-approve-p-panel-kimi-open-teacher-batches.sql"
# 967: the rest of each 965 Kimi roster after its two-slot canary (slots 0-1).
KIMI_RECEIPTS = [
    ("kimi_p10_off", "slots:2-200", "a0c283884aaa952d222789202ab79339272cd11f946413a704125dcc3d201915"),
    ("kimi_p9_off", "slots:2-200", "e111457d4587d9748b1a88a7a4fd551880e838cc6fa86915aa8ecb15709fdb5f"),
]


@pytest.mark.parametrize("stage,scope,digest_hex", KIMI_RECEIPTS)
def test_967_approves_the_planned_rest_of_each_kimi_roster(stage, scope, digest_hex):
    from scripts.collection_p_panel import preview

    sql = _sql(KIMI_BATCHES)
    receipt, summary = preview(stage, scope)
    slots = [row[1] for row in receipt["slots"]]
    assert summary["batch"] == spec.batch_id(stage) and f"'{summary['batch']}'" in sql
    assert slots == list(range(2, 200)) and len(slots) <= 200
    assert (summary["scope_sha256"], summary["selected_slots"], summary["maximum_inference_microusd"]) == (
        digest_hex, 198, 150_000 * 198)
    assert sql.count(f"'{digest_hex}'") == 2 and f"('{digest_hex}',198,{150_000 * 198}::bigint)" in sql
    assert [row[2] for row in receipt["slots"]] == [slot[2] for slot in spec.plan(stage)[2]][2:200]


def test_967_approves_only_those_receipts_and_changes_nothing_else():
    sql = _sql(KIMI_BATCHES)
    assert _numbers().count(967) == 1
    assert sorted(set(re.findall(r"'([0-9a-f]{64})'", sql))) == sorted(d for _, _, d in KIMI_RECEIPTS)
    assert {stage for stage, _, _ in KIMI_RECEIPTS} == set(SOLO_965[6:])
    assert "<> 2 THEN" in sql and "approved 967 evaluation scopes differ" in sql
    assert "'migration 967 requires migration 965'" in sql and sql.count("SN71 P-panel") == 2
    assert "CREATE OR REPLACE FUNCTION" not in sql and "DELETE " not in sql.upper() and "UPDATE " not in sql.upper()


def test_970_chains_onto_966_and_registers_only_the_four_route_canary_rosters():
    from scripts.collection_p_panel import preview

    sql = _sql(PICK_ROSTERS)
    assert _numbers().count(970) == 1
    names = _constants(sql)
    marker, extended = (_concat(re.search(rf"^\s*{which} text:=(.*);$", sql, re.M)[1], names)
                        for which in ("marker", "extended"))
    # 970's marker is 966's extended list; it appends exactly the four canary batches, in Poet PR 724's order.
    assert marker == _concat(re.search(r"^\s*extended text:=(.*);$", _sql(CRUSOE_ROSTERS), re.M)[1],
                             _constants(_sql(CRUSOE_ROSTERS)))
    assert extended == marker[:-1] + "".join(",'" + spec.batch_id(stage) + "'" for stage in SOLO_970) + ")"
    assert all(names["pp_" + stage] == spec.batch_id(stage)
               for stage in spec.FRONTIER_STAGES + spec.OFF_STAGES + SOL_954 + SOLO_963 + SOLO_965
               + SOLO_966 + SOLO_970)
    assert SOLO_970 + SOLO_971 == tuple(stages[0] for stages in spec.PICK_STAGES.values())
    routes = ("parasail/fp8", "cohere/fp8", "makora/fp8", "inference-net/fp8/us")
    for stage, route in zip(SOLO_970, routes):
        _, batch, slots = spec.plan(stage)
        units = re.search(rf"^ u_{stage} constant jsonb:='(.*?)'::jsonb;$", sql, re.M | re.S)[1]
        assert json.loads(units) == [slot[2] for slot in slots] and len(slots) == 200
        assert spec.stage_routes(stage) == {ranked_campaign.DEEPSEEK_V41_FLASH_1214: route}
        assert spec.stage_reasoning_off(stage) and spec.stage_protocol(stage) == "v1"
        assert re.search(rf"\(pp_{stage},u_{stage},'[^']+',flash_1214,'{route}'\)", sql)
    assert "/fp4" not in sql
    # No earlier roster, and none of the four routes' other five stages, is registered here.
    for stage in SOLO_963 + SOLO_965 + SOLO_966 + SOLO_971 + tuple(st for sts in spec.PICK_STAGES.values() for st in sts[1:]):
        assert f"(pp_{stage},u_{stage}," not in sql and f"u_{stage} constant" not in sql
    multi = re.search(r"multi_turn:=format\('CASE WHEN total IN \(96,160,200,600\) AND b\.batch_id NOT IN \(((?:%L,?)+)\) THEN 1',"
                      r"\s*([^;]+)\);", sql)
    assert multi[1].count("%L") == 32
    assert [name.strip() for name in multi[2].split(",")] == (
        ["pp_opus_p10", "pp_opus_p9", "pp_opus_p8", "pp_sol_p10", "pp_sol_p9", "pp_sol_p8"]
        + ["pp_" + stage for stage in SOLO_963 + SOLO_965 + SOLO_966 + SOLO_970])
    previous = re.search(r"multi_turn_966:=format\('(.*?)',\s*([^;]+)\);", sql, re.S)
    assert previous[2].replace("\n", "").replace(" ", "").split(",") == re.search(
        r"^ multi_turn:=format\('.*?',\s*([^;]+)\);", _sql(CRUSOE_ROSTERS),
        re.M | re.S)[1].replace("\n", "").replace(" ", "").split(",")
    assert "CREATE OR REPLACE FUNCTION" not in sql and "the job-row path names a named-batch P-panel roster" in sql
    assert "THEN RAISE EXCEPTION 'migration 970 requires migration 966'; END IF;" in sql
    assert "DELETE " not in sql.upper() and "UPDATE " not in sql.upper()
    # Canaries only: one unit of each roster; 4 scopes, 4 slots, 600,000 micro-USD of caps.
    approvals = sql.split("approved_scopes(", 1)[1]
    assert "<> 4 THEN" in sql and "approved 970 evaluation scopes differ" in sql and approvals.count("SN71 P-panel") == 4
    digests = []
    for stage in SOLO_970:
        receipt, summary = preview(stage, "canary")
        assert (summary["selected_slots"], summary["maximum_inference_microusd"]) == (1, 150_000)
        assert [row[1] for row in receipt["slots"]] == [0]
        assert f"('{summary['scope_sha256']}',1,150000::bigint)" in sql
        digests.append(summary["scope_sha256"])
    assert sorted(set(re.findall(r"'([0-9a-f]{64})'", sql))) == sorted(digests)


def test_971_chains_onto_970_and_registers_only_the_five_more_route_canary_rosters():
    from scripts.collection_p_panel import preview

    sql = _sql(MORE_PICK_ROSTERS)
    assert _numbers().count(971) == 1
    names = _constants(sql)
    marker, extended = (_concat(re.search(rf"^\s*{which} text:=(.*);$", sql, re.M)[1], names)
                        for which in ("marker", "extended"))
    # 971's marker is 970's extended list; it appends exactly the five canary batches, in Poet PR 725's order.
    assert marker == _concat(re.search(r"^\s*extended text:=(.*);$", _sql(PICK_ROSTERS), re.M)[1],
                             _constants(_sql(PICK_ROSTERS)))
    assert extended == marker[:-1] + "".join(",'" + spec.batch_id(stage) + "'" for stage in SOLO_971) + ")"
    assert all(names["pp_" + stage] == spec.batch_id(stage)
               for stage in spec.FRONTIER_STAGES + spec.OFF_STAGES + SOL_954 + SOLO_963 + SOLO_965
               + SOLO_966 + SOLO_970 + SOLO_971)
    assert SOLO_970 + SOLO_971 == tuple(stages[0] for stages in spec.PICK_STAGES.values())
    routes = ("featherless/fp8", "inference-net/fp8", "pareto-inference/fp8", "relace/prime", "relace/fp4")
    for stage, route in zip(SOLO_971, routes):
        _, batch, slots = spec.plan(stage)
        units = re.search(rf"^ u_{stage} constant jsonb:='(.*?)'::jsonb;$", sql, re.M | re.S)[1]
        assert json.loads(units) == [slot[2] for slot in slots] and len(slots) == 200
        assert spec.stage_routes(stage) == {ranked_campaign.DEEPSEEK_V41_FLASH_1214: route}
        assert spec.stage_reasoning_off(stage) and spec.stage_protocol(stage) == "v1"
        assert re.search(rf"\(pp_{stage},u_{stage},'[^']+',flash_1214,'{route}'\)", sql)
    # No earlier roster, and none of the four routes' other five stages, is registered here.
    for stage in SOLO_963 + SOLO_965 + SOLO_966 + SOLO_970 + tuple(st for sts in spec.PICK_STAGES.values() for st in sts[1:]):
        assert f"(pp_{stage},u_{stage}," not in sql and f"u_{stage} constant" not in sql
    multi = re.search(r"multi_turn:=format\('CASE WHEN total IN \(96,160,200,600\) AND b\.batch_id NOT IN \(((?:%L,?)+)\) THEN 1',"
                      r"\s*([^;]+)\);", sql)
    assert multi[1].count("%L") == 37
    assert [name.strip() for name in multi[2].split(",")] == (
        ["pp_opus_p10", "pp_opus_p9", "pp_opus_p8", "pp_sol_p10", "pp_sol_p9", "pp_sol_p8"]
        + ["pp_" + stage for stage in SOLO_963 + SOLO_965 + SOLO_966 + SOLO_970 + SOLO_971])
    previous = re.search(r"multi_turn_970:=format\('(.*?)',\s*([^;]+)\);", sql, re.S)
    assert previous[2].replace("\n", "").replace(" ", "").split(",") == re.search(
        r"^ multi_turn:=format\('.*?',\s*([^;]+)\);", _sql(PICK_ROSTERS),
        re.M | re.S)[1].replace("\n", "").replace(" ", "").split(",")
    assert "CREATE OR REPLACE FUNCTION" not in sql and "the job-row path names a named-batch P-panel roster" in sql
    assert "THEN RAISE EXCEPTION 'migration 971 requires migration 970'; END IF;" in sql
    assert "DELETE " not in sql.upper() and "UPDATE " not in sql.upper()
    # Canaries only: one unit of each roster; 5 scopes, 5 slots, 750,000 micro-USD of caps.
    approvals = sql.split("approved_scopes(", 1)[1]
    assert "<> 5 THEN" in sql and "approved 971 evaluation scopes differ" in sql and approvals.count("SN71 P-panel") == 5
    digests = []
    for stage in SOLO_971:
        receipt, summary = preview(stage, "canary")
        assert (summary["selected_slots"], summary["maximum_inference_microusd"]) == (1, 150_000)
        assert [row[1] for row in receipt["slots"]] == [0]
        assert f"('{summary['scope_sha256']}',1,150000::bigint)" in sql
        digests.append(summary["scope_sha256"])
    assert sorted(set(re.findall(r"'([0-9a-f]{64})'", sql))) == sorted(digests)


def test_973_chains_onto_972_and_runs_all_six_rosters_on_the_picked_route():
    from scripts.collection_p_panel import preview

    sql = _sql(PARASAIL_PICK_ROSTERS)
    assert _numbers().count(973) == 1
    names = _constants(sql)
    marker, extended = (_concat(re.search(rf"^\s*{which} text:=(.*);$", sql, re.M)[1], names)
                        for which in ("marker", "extended"))
    # 973's marker is 972's extended list (Sol openai); it appends exactly the five parasail/fp8 batches.
    assert marker == _concat(re.search(r"^\s*extended text:=(.*);$", _sql(SOL_OPENAI_ROSTERS), re.M)[1],
                             _constants(_sql(SOL_OPENAI_ROSTERS)))
    assert extended == marker[:-1] + "".join(",'" + spec.batch_id(stage) + "'" for stage in SOLO_973) + ")"
    assert all(names["pp_" + stage] == spec.batch_id(stage)
               for stage in spec.FRONTIER_STAGES + spec.OFF_STAGES + SOL_954 + SOLO_963 + SOLO_965
               + SOLO_966 + SOLO_970 + SOLO_971 + SOL_972 + SOLO_973)
    assert SOLO_973 == spec.PICK_STAGES["parasail"][1:]
    for stage in SOLO_973:
        _, batch, slots = spec.plan(stage)
        units = re.search(rf"^ u_{stage} constant jsonb:='(.*?)'::jsonb;$", sql, re.M | re.S)[1]
        assert json.loads(units) == [slot[2] for slot in slots] and len(slots) == 200
        assert spec.stage_routes(stage) == {ranked_campaign.DEEPSEEK_V41_FLASH_1214: "parasail/fp8"}
        assert re.search(rf"\(pp_{stage},u_{stage},'[^']+',flash_1214,'parasail/fp8'\)", sql)
    # No other route's stages are registered here.
    for stage in SOLO_970 + SOLO_971 + tuple(st for name, sts in spec.PICK_STAGES.items() if name != "parasail" for st in sts):
        assert f"(pp_{stage},u_{stage}," not in sql and f"u_{stage} constant" not in sql
    multi = re.search(r"multi_turn:=format\('CASE WHEN total IN \(96,160,200,600\) AND b\.batch_id NOT IN \(((?:%L,?)+)\) THEN 1',"
                      r"\s*([^;]+)\);", sql)
    assert [name.strip() for name in multi[2].split(",")] == (
        ["pp_opus_p10", "pp_opus_p9", "pp_opus_p8", "pp_sol_p10", "pp_sol_p9", "pp_sol_p8"]
        + ["pp_" + stage for stage in SOLO_963 + SOLO_965 + SOLO_966 + SOLO_970 + SOLO_971 + SOL_972 + SOLO_973])
    assert multi[1].count("%L") == 37 + 3 + 5
    previous = re.search(r"multi_turn_972:=format\('(.*?)',\s*([^;]+)\);", sql, re.S)
    assert previous[2].replace("\n", "").replace(" ", "").split(",") == re.search(
        r"^ multi_turn:=format\('.*?',\s*([^;]+)\);", _sql(SOL_OPENAI_ROSTERS),
        re.M | re.S)[1].replace("\n", "").replace(" ", "").split(",")
    assert "CREATE OR REPLACE FUNCTION" not in sql and "the job-row path names a named-batch P-panel roster" in sql
    assert "THEN RAISE EXCEPTION 'migration 973 requires migration 972'; END IF;" in sql
    assert "DELETE " not in sql.upper() and "UPDATE " not in sql.upper()
    # Five one-unit canaries and six slots 1-199 batch receipts: 11 scopes.
    approvals = sql.split("approved_scopes(", 1)[1]
    assert "<> 11 THEN" in sql and "approved 973 evaluation scopes differ" in sql and approvals.count("SN71 P-panel") == 11
    digests = []
    for stage in SOLO_973:
        receipt, summary = preview(stage, "canary")
        assert (summary["selected_slots"], [row[1] for row in receipt["slots"]]) == (1, [0])
        assert f"('{summary['scope_sha256']}',1,150000::bigint)" in sql
        digests.append(summary["scope_sha256"])
    for stage in spec.PICK_STAGES["parasail"]:
        receipt, summary = preview(stage, "slots:1-200")
        assert [row[1] for row in receipt["slots"]] == list(range(1, 200))
        assert f"('{summary['scope_sha256']}',199,29850000::bigint)" in sql
        digests.append(summary["scope_sha256"])
    assert sorted(set(re.findall(r"'([0-9a-f]{64})'", sql))) == sorted(digests)


def test_the_open_serving_screen_registers_four_rosters_and_approves_only_their_ten_unit_pilots():
    from scripts.collection_p_panel import preview

    (path,) = SCRIPTS.glob("*-open-serving-p9-screen-rosters.sql")
    number = int(path.name.split("-", 1)[0])
    sql = _sql(path)
    assert number > 992 and _numbers().count(number) == 1
    names = _constants(sql)
    stages = spec.SERVING_STAGES
    assert stages == ("serving_kimi_p9", "serving_glm_p9", "serving_pro_p9", "serving_minimax_p9")
    assert all(names["pp_" + stage] == spec.batch_id(stage) for stage in stages)
    # It appends to the tail 977 left on the named-batch lists and to 973's multi-turn list, and needs 991.
    assert names["fl8"] == spec.batch_id("flash1214_pick_parasail_p8") and names["fl8"] in _sql(PARASAIL_PICK_ROSTERS)
    assert f"THEN RAISE EXCEPTION 'migration {number} requires migration 991'; END IF;" in sql
    assert names["mc8"] in (SCRIPTS / "991-mini-calibration-rosters.sql").read_text(encoding="utf-8")
    units = re.search(r"^ units constant jsonb:='(.*?)'::jsonb;$", sql, re.M | re.S)[1]
    for stage in stages:
        _, batch, slots = spec.plan(stage)
        assert json.loads(units) == [slot[2] for slot in slots] and len(slots) == 200
        assert [slot[2] for slot in slots] == [slot[2] for slot in spec.plan("flash1214_pick_parasail_p9")[2]]
        (model, route), = spec.stage_routes(stage).items()
        assert f"(pp_{stage},'{model}','{route}')" in sql and f"(pp_{stage},'{model}')" in sql
        assert not spec.stage_reasoning_off(stage) and spec.canary_size(stage) == 2
    assert "CREATE OR REPLACE FUNCTION" not in sql and "the job-row path names a named-batch P-panel roster" in sql
    assert "DELETE " not in sql.upper() and "UPDATE " not in sql.upper()
    # Three receipts per roster: the canary (slots 0-1), slots 2-5 and slots 6-9. Nothing after slot 9.
    assert "<> 12 THEN" in sql and sql.split("approved_scopes(", 1)[1].count("SN71 P-panel open-serving screen") == 24
    digests = []
    for stage in stages:
        for scope, first, end in (("canary", 0, 2), ("slots:2-6", 2, 6), ("slots:6-10", 6, 10)):
            receipt, summary = preview(stage, scope)
            assert [row[1] for row in receipt["slots"]] == list(range(first, end))
            assert f"('{summary['scope_sha256']}','SN71 P-panel open-serving screen " in sql
            assert f"{end - first},{150_000 * (end - first)}::bigint)" in sql
            digests.append(summary["scope_sha256"])
    assert sorted(set(re.findall(r"'([0-9a-f]{64})'", sql))) == sorted(digests)


def test_v4_pros_repilot_registers_four_route_rosters_and_approves_its_pilots_and_the_next_blocks():
    from scripts.collection_p_panel import preview

    (path,) = SCRIPTS.glob("*-open-serving-p9-pro-repilot-rosters.sql")
    (serving,) = SCRIPTS.glob("*-open-serving-p9-screen-rosters.sql")
    number = int(path.name.split("-", 1)[0])
    sql = _sql(path)
    assert number > int(serving.name.split("-", 1)[0]) and _numbers().count(number) == 1
    names = _constants(sql)
    stages = spec.PRO_PICK_STAGES
    assert stages == ("serving_pro_nebius_p9", "serving_pro_coreweave_p9", "serving_pro_parasail_p9",
                      "serving_pro_pearl_p9")
    assert all(names["pp_" + stage] == spec.batch_id(stage) for stage in stages + spec.SERVING_STAGES)
    # It appends to the tail 993 left and needs 993's rosters.
    assert f"THEN RAISE EXCEPTION 'migration {number} requires migration 993'; END IF;" in sql
    assert all(spec.batch_id(stage) in _sql(serving) for stage in spec.SERVING_STAGES)
    units = re.search(r"^ units constant jsonb:='(.*?)'::jsonb;$", sql, re.M | re.S)[1]
    for stage in stages:
        _, batch, slots = spec.plan(stage)
        assert json.loads(units) == [slot[2] for slot in slots] == [slot[2] for slot in spec.plan("serving_pro_p9")[2]]
        (model, route), = spec.stage_routes(stage).items()
        assert f"(pp_{stage},'{model}','{route}')" in sql and f"(pp_{stage},'{model}')" in sql
        assert not spec.stage_reasoning_off(stage) and spec.canary_size(stage) == 2
    assert "CREATE OR REPLACE FUNCTION" not in sql and "the job-row path names a named-batch P-panel roster" in sql
    assert "DELETE " not in sql.upper() and "UPDATE " not in sql.upper()
    expected = [(stage, scope) for stage in stages for scope in ("canary", "slots:2-6", "slots:6-10")]
    expected += [(stage, f"slots:{a}-{min(a + 25, 200)}") for stage in ("serving_kimi_p9", "serving_glm_p9")
                 for a in range(10, 200, 25)]
    assert "<> 28 THEN" in sql
    digests = []
    for stage, scope in expected:
        receipt, summary = preview(stage, scope)
        n = len(receipt["slots"])
        assert f"('{summary['scope_sha256']}','SN71 P-panel open-serving screen " in sql
        assert f"{n},{150_000 * n}::bigint)" in sql
        digests.append(summary["scope_sha256"])
    assert sorted(set(re.findall(r"'([0-9a-f]{64})'", sql))) == sorted(digests)


def test_v4_pros_nebius_blocks_only_approve_receipts_on_its_repilot_roster():
    from scripts.collection_p_panel import preview

    (path,) = SCRIPTS.glob("*-open-serving-p9-pro-nebius-blocks.sql")
    (repilot,) = SCRIPTS.glob("*-open-serving-p9-pro-repilot-rosters.sql")
    number = int(path.name.split("-", 1)[0])
    sql = _sql(path)
    assert number > int(repilot.name.split("-", 1)[0]) and _numbers().count(number) == 1
    assert f"THEN RAISE EXCEPTION 'migration {number} requires migration 995'; END IF;" in sql
    assert spec.batch_id("serving_pro_nebius_p9") in sql and spec.batch_id("serving_pro_nebius_p9") in _sql(repilot)
    for forbidden in ("CREATE ", "ALTER ", "DROP ", "DELETE ", "UPDATE ", "GRANT ", "REVOKE "):
        assert forbidden not in sql.upper()
    digests = []
    for a in range(10, 200, 25):
        receipt, summary = preview("serving_pro_nebius_p9", f"slots:{a}-{min(a + 25, 200)}")
        n = len(receipt["slots"])
        assert f"('{summary['scope_sha256']}','SN71 P-panel open-serving screen DeepSeek-V4-Pro nebius/fp8 " in sql
        assert f"{n},{150_000 * n}::bigint)" in sql
        digests.append(summary["scope_sha256"])
    assert "<> 8 THEN" in sql and sorted(set(re.findall(r"'([0-9a-f]{64})'", sql))) == sorted(digests)


def test_serving_step1_registers_two_contact_p10_rosters_and_approves_their_pilots_and_blocks():
    from scripts.collection_p_panel import preview

    (path,) = SCRIPTS.glob("*-open-serving-p10-step1-rosters.sql")
    (repilot,) = SCRIPTS.glob("*-open-serving-p9-pro-repilot-rosters.sql")
    number = int(path.name.split("-", 1)[0])
    sql = _sql(path)
    assert number > int(repilot.name.split("-", 1)[0]) and _numbers().count(number) == 1
    names = _constants(sql)
    stages = spec.SERVING_P10_STAGES[:2]
    assert stages == ("serving_kimi_p10", "serving_pro_nebius_p10")
    old = spec.SERVING_STAGES + spec.PRO_PICK_STAGES
    assert all(names["pp_" + stage] == spec.batch_id(stage) for stage in stages + old)
    # It appends to the tail 995 left and needs 993's and 995's rosters.
    assert f"THEN RAISE EXCEPTION 'migration {number} requires migrations 993 and 995'; END IF;" in sql
    assert all(spec.batch_id(stage) in _sql(repilot) for stage in spec.PRO_PICK_STAGES)
    units = re.search(r"^ units constant jsonb:='(.*?)'::jsonb;$", sql, re.M | re.S)[1]
    for stage in stages:
        _, batch, slots = spec.plan(stage)
        assert json.loads(units) == [slot[2] for slot in slots] == [slot[2] for slot in spec.plan("opus_p10")[2]]
        (model, route), = spec.stage_routes(stage).items()
        assert f"(pp_{stage},'{model}','{route}')" in sql and f"(pp_{stage},'{model}')" in sql
        assert not spec.stage_reasoning_off(stage) and spec.canary_size(stage) == 2
    assert spec.stage_routes("serving_kimi_p10") == {"moonshotai/kimi-k3.1-pro": "deepinfra/bf16"}
    assert spec.stage_routes("serving_pro_nebius_p10") == {"deepseek/deepseek-v4-pro-0813": "nebius/fp8"}
    assert "CREATE OR REPLACE FUNCTION" not in sql and "the job-row path names a named-batch P-panel roster" in sql
    assert "DELETE " not in sql.upper() and "UPDATE " not in sql.upper()
    expected = [(stage, scope) for stage in stages for scope in
                ["canary", "slots:2-10"] + [f"slots:{a}-{min(a + 25, 200)}" for a in range(10, 200, 25)]]
    assert "<> 20 THEN" in sql
    digests = []
    for stage, scope in expected:
        receipt, summary = preview(stage, scope)
        n = len(receipt["slots"])
        assert f"('{summary['scope_sha256']}','SN71 P-panel open-serving step 1 " in sql
        assert f"{n},{150_000 * n}::bigint)" in sql
        digests.append(summary["scope_sha256"])
    assert sum(len(preview(stage, scope)[0]["slots"]) for stage, scope in expected) == 400
    assert sorted(set(re.findall(r"'([0-9a-f]{64})'", sql))) == sorted(digests)


def test_glm53_flash_registers_its_contact_p9_and_p10_rosters_within_the_card_cap():
    from scripts.collection_p_panel import preview

    (path,) = SCRIPTS.glob("*-glm53-flash-contact-rosters.sql")
    (step1,) = SCRIPTS.glob("*-open-serving-p10-step1-rosters.sql")
    number = int(path.name.split("-", 1)[0])
    sql = _sql(path)
    assert number > int(step1.name.split("-", 1)[0]) and _numbers().count(number) == 1
    names = _constants(sql)
    stages = spec.GLM53_FLASH_STAGES
    assert stages == ("serving_glm53flash_p9", "serving_glm53flash_p10")
    old = spec.SERVING_STAGES + spec.PRO_PICK_STAGES + spec.SERVING_P10_STAGES[:2]
    assert all(names["pp_" + stage] == spec.batch_id(stage) for stage in stages + old)
    # It appends to the tail 1002 left and needs 993's, 995's and 1002's rosters.
    assert f"THEN RAISE EXCEPTION 'migration {number} requires migrations 993, 995 and 1002'; END IF;" in sql
    assert all(spec.batch_id(stage) in _sql(step1) for stage in spec.SERVING_P10_STAGES[:2])
    for stage, name, other in (("serving_glm53flash_p9", "units_p9", "serving_kimi_p9"),
                               ("serving_glm53flash_p10", "units_p10", "serving_kimi_p10")):
        units = re.search(rf"^ {name} constant jsonb:='(.*?)'::jsonb;$", sql, re.M | re.S)[1]
        _, batch, slots = spec.plan(stage)
        # Stage 1's units, the same ones the earlier serving stages ran on this panel.
        assert json.loads(units) == [slot[2] for slot in slots] == [slot[2] for slot in spec.plan(other)[2]]
        (model, route), = spec.stage_routes(stage).items()
        assert (model, route) == ("z-ai/glm-5.3-flash", "near-ai/fp8")
        assert f"(pp_{stage},'{model}','{route}',{name}," in sql and f"(pp_{stage},'{model}','^PC" in sql
        assert not spec.stage_reasoning_off(stage) and spec.canary_size(stage) == 2
    assert "pp_caps:=jsonb_build_object(r.model,11500);" in sql and "budget_microusd=11500" in sql
    assert "CREATE OR REPLACE FUNCTION" not in sql and "the job-row path names a named-batch P-panel roster" in sql
    assert "DELETE " not in sql.upper() and "UPDATE " not in sql.upper()
    expected = [(stage, scope) for stage in stages for scope in
                ["canary", "slots:2-10"] + [f"slots:{a}-{min(a + 25, 200)}" for a in range(10, 200, 25)]]
    assert "<> 20 THEN" in sql
    digests = []
    for stage, scope in expected:
        receipt, summary = preview(stage, scope)
        n = len(receipt["slots"])
        assert f"('{summary['scope_sha256']}','SN71 P-panel GLM-5.3-Flash near-ai/fp8 provider-default " in sql
        assert f"{n},{11_500 * n}::bigint)" in sql
        digests.append(summary["scope_sha256"])
    # 2.30 USD of provider charges per panel (2.99 USD of subnet emissions at 13,000 bps), 4.60 USD in all.
    for stage in stages:
        assert sum(preview(stage, scope)[1]["maximum_inference_microusd"]
                   for scope in [s for st, s in expected if st == stage]) == 2_300_000
    assert sum(len(preview(stage, scope)[0]["slots"]) for stage, scope in expected) == 400
    assert sorted(set(re.findall(r"'([0-9a-f]{64})'", sql))) == sorted(digests)


def test_step1_r2_registers_the_second_contact_p10_rosters_after_the_glm53_tail():
    from scripts.collection_p_panel import preview

    (path,) = SCRIPTS.glob("*-open-serving-p10-step1-r2-rosters.sql")
    (glm,) = SCRIPTS.glob("*-glm53-flash-contact-rosters.sql")
    number = int(path.name.split("-", 1)[0])
    sql = _sql(path)
    assert number > int(glm.name.split("-", 1)[0]) and _numbers().count(number) == 1
    names = _constants(sql)
    stages = spec.SERVING_P10_STAGES[2:4]
    assert stages == ("serving_kimi_p10_r2", "serving_pro_nebius_p10_r2")
    first = spec.SERVING_P10_STAGES[:2]
    # Both r2 rosters retired in turn after their routes' 429s (December 18, migrations 1016 and 1018).
    assert set(first) <= set(spec.RETIRED_STAGES) and set(stages) <= set(spec.RETIRED_STAGES)
    old = spec.SERVING_STAGES + spec.PRO_PICK_STAGES + first + spec.GLM53_FLASH_STAGES
    assert all(names["pp_" + stage] == spec.batch_id(stage) for stage in stages + old)
    assert f"THEN RAISE EXCEPTION 'migration {number} requires migrations 993, 995, 1002 and 1006'; END IF;" in sql
    assert "<>12" in sql and "strpos(body,pp_serving_glm53flash_p10)=0" in sql
    units = re.search(r"^ units constant jsonb:='(.*?)'::jsonb;$", sql, re.M | re.S)[1]
    for stage, before in zip(stages, first):
        # The same model, route, units and settings as the retired roster; only the stage name differs.
        assert spec.stage_routes(stage) == spec.stage_routes(before) and spec.batch_id(stage) != spec.batch_id(before)
        manifest, _, slots = spec.plan(stage)
        old_manifest, _, old_slots = spec.plan(before)
        assert {k: v for k, v in manifest.items() if k != "stage"} == {k: v for k, v in old_manifest.items() if k != "stage"}
        assert json.loads(units) == [slot[2] for slot in slots] == [slot[2] for slot in old_slots]
        (model, route), = spec.stage_routes(stage).items()
        assert f"(pp_{stage},'{model}','{route}')" in sql and f"(pp_{stage},'{model}')" in sql
        assert spec.canary_size(stage) == 2
    assert "CREATE OR REPLACE FUNCTION" not in sql and "the job-row path names a named-batch P-panel roster" in sql
    assert "DELETE " not in sql.upper() and "UPDATE " not in sql.upper()
    expected = [(stage, scope) for stage in stages for scope in
                ["canary", "slots:2-10"] + [f"slots:{a}-{min(a + 25, 200)}" for a in range(10, 200, 25)]]
    assert "<> 20 THEN" in sql
    digests = []
    for stage, scope in expected:
        receipt, summary = preview(stage, scope)
        n = len(receipt["slots"])
        assert f"('{summary['scope_sha256']}','SN71 P-panel open-serving step 1 " in sql
        assert f"{n},{150_000 * n}::bigint)" in sql
        digests.append(summary["scope_sha256"])
    assert sorted(set(re.findall(r"'([0-9a-f]{64})'", sql))) == sorted(digests)


def test_glm53_flash_recovery_retries_p9_once_and_holds_the_fallback_within_the_card_cap():
    from scripts.collection_p_panel import preview

    (path,) = SCRIPTS.glob("*-glm53-flash-p9-retry-and-fallback-rosters.sql")
    (first,) = SCRIPTS.glob("*-glm53-flash-contact-rosters.sql")
    number = int(path.name.split("-", 1)[0])
    sql, first_sql = _sql(path), _sql(first)
    assert number > int(first.name.split("-", 1)[0]) and _numbers().count(number) == 1
    names = _constants(sql)
    stages = spec.GLM53_FLASH_RECOVERY_STAGES
    assert stages == ("serving_glm53flash_p9_r2", "serving_glm53flash_inceptron_p9", "serving_glm53flash_inceptron_p10")
    old = spec.SERVING_STAGES + spec.PRO_PICK_STAGES + spec.SERVING_P10_STAGES[:4] + spec.GLM53_FLASH_STAGES
    assert all(names["pp_" + stage] == spec.batch_id(stage) for stage in stages + old)
    assert f"THEN RAISE EXCEPTION 'migration {number} requires migrations 993, 995, 1002, 1006 and 1007'; END IF;" in sql
    # It follows 1007 (step 1's second contact-P10 rosters): their batches are the last tail it extends.
    assert "WHERE batch_id=ANY(prior))<>14" in sql and "strpos(body,pp_serving_pro_nebius_p10_r2)=0" in sql
    assert all(names["pp_" + stage] == spec.batch_id(stage) for stage in ("serving_kimi_p10_r2", "serving_pro_nebius_p10_r2"))
    routes = {"serving_glm53flash_p9_r2": "near-ai/fp8", "serving_glm53flash_inceptron_p9": "inceptron/fp8",
              "serving_glm53flash_inceptron_p10": "inceptron/fp8"}
    for stage, name, other in (("serving_glm53flash_p9_r2", "units_p9", "serving_glm53flash_p9"),
                               ("serving_glm53flash_inceptron_p9", "units_p9", "serving_glm53flash_p9"),
                               ("serving_glm53flash_inceptron_p10", "units_p10", "serving_glm53flash_p10")):
        units = re.search(rf"^ {name} constant jsonb:='(.*?)'::jsonb;$", sql, re.M | re.S)[1]
        _, batch, slots = spec.plan(stage)
        assert json.loads(units) == [slot[2] for slot in slots] == [slot[2] for slot in spec.plan(other)[2]]
        (model, route), = spec.stage_routes(stage).items()
        assert (model, route) == ("z-ai/glm-5.3-flash", routes[stage])
        assert spec.stage_caps(stage) == {model: 11_200} and spec.stage_caps(other) == {model: 11_500}
        assert f"(pp_{stage},'{model}','{route}',{name}," in sql and f"(pp_{stage},'{model}','^PC" in sql
        assert not spec.stage_reasoning_off(stage) and spec.canary_size(stage) == (2 if stage.endswith("_r2") else 1)
        assert spec.stage_arms(stage)[:3] == spec.stage_arms(other)[:3]
    # The fallback pays only on its own stages, at its own ceiling; the near-ai stages keep the model's ceiling.
    assert campaign.provider_policy("z-ai/glm-5.3-flash", False, "inceptron/fp8")["max_price"] == {
        "prompt": 0.16, "completion": 0.5, "request": 0}
    assert campaign.provider_policy("z-ai/glm-5.3-flash")["only"] == ["near-ai/fp8"]
    assert campaign.provider_policy("z-ai/glm-5.3-flash")["max_price"]["prompt"] == 0.08
    assert "pp_caps:=jsonb_build_object(r.model,11200);" in sql and "budget_microusd=11200" in sql
    assert "11500" not in sql and "CREATE OR REPLACE FUNCTION" not in sql and "DELETE " not in sql.upper()
    # 1006's near-ai P9 roster is superseded: all ten approvals disabled, by digest.
    old_p9 = re.findall(r"\('([0-9a-f]{64})','SN71 P-panel GLM-5\.3-Flash near-ai/fp8 provider-default contact-P9 [^']*',"
                        r"(\d+),(\d+)::bigint\)", first_sql)
    assert len(old_p9) == 10 and "UPDATE arena_ops.approved_scopes SET enabled=false" in sql
    assert all(f"('{d}',{n},{c}::bigint)" in sql for d, n, c in old_p9)
    expected = [("serving_glm53flash_p9_r2", scope) for scope in
                ["canary", "slots:2-10"] + [f"slots:{a}-{min(a + 25, 200)}" for a in range(10, 200, 25)]]
    expected += [("serving_glm53flash_inceptron_p9", "canary"), ("serving_glm53flash_inceptron_p10", "canary")]
    assert "<> 12 THEN" in sql
    digests = []
    import scripts.collection_p_panel as plan_cli
    sized = plan_cli.canary_size
    # 1009 approved two-slot inceptron canaries; 1013 replaced them with one-slot canaries (concurrency 1).
    plan_cli.canary_size = lambda stage: 2 if stage in spec.GLM53_FLASH_RECOVERY_STAGES else sized(stage)
    try:
        previews = {(stage, scope): plan_cli.preview(stage, scope) for stage, scope in expected}
    finally:
        plan_cli.canary_size = sized
    preview = lambda stage, scope: previews[stage, scope]
    for stage, scope in expected:
        receipt, summary = preview(stage, scope)
        n = len(receipt["slots"])
        assert f"('{summary['scope_sha256']}','SN71 P-panel GLM-5.3-Flash {'near-ai/fp8 retry' if stage.endswith('_r2') else 'inceptron/fp8'} provider-default " in sql
        assert f"{n},{11_200 * n}::bigint)" in sql
        digests.append(summary["scope_sha256"])
    new_caps = sum(preview(stage, scope)[1]["maximum_inference_microusd"] for stage, scope in expected)
    assert new_caps == 204 * 11_200
    # Every approval of the card: 1006's spent P9 canary, its P10 roster and these, within 6.00 USD of subnet emissions.
    total = 23_000 + 2_300_000 + new_caps
    assert total == 4_607_800 and total * 13_000 // 10_000 <= 6_000_000
    assert f"<> {total - 23_000} THEN RAISE EXCEPTION 'GLM 5.3 Flash approvals exceed the card cap'" in sql
    assert sorted(set(re.findall(r"'([0-9a-f]{64})'", sql)) - {d for d, _, _ in old_p9}) == sorted(digests)


def test_glm53_flash_inceptron_read_disables_unused_approvals_and_serializes_the_pilot():
    from scripts.collection_p_panel import preview

    (path,) = SCRIPTS.glob("*-glm53-flash-inceptron-read-approvals.sql")
    (prior,) = SCRIPTS.glob("*-glm53-flash-p9-retry-and-fallback-rosters.sql")
    (first,) = SCRIPTS.glob("*-glm53-flash-contact-rosters.sql")
    number = int(path.name.split("-", 1)[0])
    sql, prior_sql, first_sql = _sql(path), _sql(prior), _sql(first)
    assert number > int(prior.name.split("-", 1)[0]) and _numbers().count(number) == 1
    assert "DELETE " not in sql.upper() and "CREATE " not in sql.upper() and "collection_jobs" not in sql
    _, ip9, ip10 = spec.GLM53_FLASH_RECOVERY_STAGES
    assert spec.GLM53_FLASH_SERIAL_STAGES == (ip9, ip10)
    assert spec.canary_size(ip9) == spec.canary_size(ip10) == 1
    row = r"\('([0-9a-f]{64})','(SN71 P-panel GLM-5\.3-Flash [^']*)',(\d+),(\d+)::bigint\)"
    old_p10 = {(d, int(n), int(c)) for d, purpose, n, c in re.findall(row, first_sql)
               if "near-ai/fp8 provider-default contact-P10 " in purpose}
    retry = {purpose: (d, int(n), int(c)) for d, purpose, n, c in re.findall(row, prior_sql)}
    unreleased = {v for purpose, v in retry.items() if "near-ai/fp8 retry" in purpose and " block " in purpose}
    two_slot = {v for purpose, v in retry.items() if "inceptron/fp8" in purpose}
    issued = sum(c for purpose, (_, _, c) in retry.items() if "near-ai/fp8 retry" in purpose and " pilot " in purpose)
    assert (len(old_p10), len(unreleased), len(two_slot), issued) == (10, 8, 2, 112_000)
    update = sql[sql.index("UPDATE arena_ops.approved_scopes SET enabled=false"):sql.index("INSERT INTO")]
    disabled = {(d, int(n), int(c)) for d, n, c in re.findall(r"\('([0-9a-f]{64})',(\d+),(\d+)::bigint\)", update)}
    assert disabled == old_p10 | unreleased | two_slot
    expected = [(ip9, "canary")] + [(ip9, f"slots:{k}-{k + 1}") for k in range(1, 10)]
    expected += [(ip9, f"slots:{a}-{min(a + 25, 200)}") for a in range(10, 200, 25)]
    expected += [(ip10, "canary"), (ip10, "slots:1-25")] + [(ip10, f"slots:{a}-{a + 25}") for a in range(25, 200, 25)]
    digests, caps = [], 0
    for stage, scope in expected:
        receipt, summary = preview(stage, scope)
        n = len(receipt["slots"])
        # The P9 pilot (units 1-10) is released one slot at a time, so it runs at concurrency 1.
        assert n == 1 or stage == ip10 or int(scope[6:].split("-")[0]) >= 10
        assert f"('{summary['scope_sha256']}','SN71 P-panel GLM-5.3-Flash inceptron/fp8 provider-default " in sql
        assert f"{n},{11_200 * n}::bigint)" in sql
        digests.append(summary["scope_sha256"])
        caps += summary["maximum_inference_microusd"]
    assert len(digests) == 27 and caps == 400 * 11_200 == 4_480_000
    # Every approval of the card: 1006's issued P9 canary, the retry's issued canary and pilot, and these.
    total = 23_000 + issued + caps
    assert total == 4_615_000 and total * 13_000 // 10_000 <= 6_000_000
    assert f"<> {issued + caps} THEN RAISE EXCEPTION 'GLM 5.3 Flash approvals exceed the card cap'" in sql
    # It fails closed unless exactly the issued scopes were released, and none of those it disables.
    issued_digests = {d for purpose, (d, _, _) in retry.items() if "near-ai/fp8 retry" in purpose and " pilot " in purpose}
    issued_digests |= {d for d, n, c in re.findall(r"\('([0-9a-f]{64})',(\d+),(\d+)::bigint\)", prior_sql) if (n, c) == ("2", "23000")}
    assert len(issued_digests) == 3 and "pg_advisory_xact_lock(hashtextextended('lab-arena-claim-control',0))" in sql
    assert "FROM arena_ops.priority_audit WHERE applied AND scope_sha256 IN (" in sql
    assert "'a GLM 5.3 Flash approval to disable was already released'" in sql
    # 1006's other near-ai P9 approvals (disabled by 1009) must never have been released either.
    old_p9 = {d for d, purpose, _, _ in re.findall(row, first_sql) if "near-ai/fp8 provider-default contact-P9 " in purpose}
    assert len(old_p9) == 10 and len(old_p9 - issued_digests) == 9
    assert all(f"'{d}'" in sql[sql.index("IF EXISTS (SELECT FROM arena_ops.priority_audit"):sql.index("$preflight$;")]
               for d in old_p9 - issued_digests)
    assert sorted(set(re.findall(r"'([0-9a-f]{64})'", sql)) - {d for d, _, _ in disabled} - issued_digests - old_p9) == sorted(digests)


def test_step1_pro_r3_retries_v4_pros_interrupted_units_after_the_glm53_recovery_tail():
    from scripts.collection_p_panel import preview

    (path,) = SCRIPTS.glob("*-open-serving-p10-step1-pro-r3-roster.sql")
    (recovery,) = SCRIPTS.glob("*-glm53-flash-p9-retry-and-fallback-rosters.sql")
    number = int(path.name.split("-", 1)[0])
    sql = _sql(path)
    assert number > int(recovery.name.split("-", 1)[0]) and _numbers().count(number) == 1
    names = _constants(sql)
    stage = spec.SERVING_P10_STAGES[4]
    assert stage == "serving_pro_nebius_p10_r3" and stage not in spec.RETIRED_STAGES
    before = "serving_pro_nebius_p10_r2"
    assert before in spec.RETIRED_STAGES
    old = (spec.SERVING_STAGES + spec.PRO_PICK_STAGES + spec.SERVING_P10_STAGES[:4] + spec.GLM53_FLASH_STAGES
           + spec.GLM53_FLASH_RECOVERY_STAGES)
    assert all(names["pp_" + name] == spec.batch_id(name) for name in (stage,) + old)
    assert f"THEN RAISE EXCEPTION 'migration {number} requires migrations 993, 995, 1002, 1006, 1007 and 1009'; END IF;" in sql
    assert "))<>17" in sql and "strpos(body,pp_serving_glm53flash_inceptron_p10)=0" in sql
    # The same model, route, units and settings as the r2 roster it supersedes; only the stage name differs.
    assert spec.stage_routes(stage) == spec.stage_routes(before) and spec.batch_id(stage) != spec.batch_id(before)
    manifest, _, slots = spec.plan(stage)
    old_manifest, _, old_slots = spec.plan(before)
    assert {k: v for k, v in manifest.items() if k != "stage"} == {k: v for k, v in old_manifest.items() if k != "stage"}
    units = re.search(r"^ units constant jsonb:='(.*?)'::jsonb;$", sql, re.M | re.S)[1]
    assert json.loads(units) == [slot[2] for slot in slots] == [slot[2] for slot in old_slots]
    (model, route), = spec.stage_routes(stage).items()
    assert (model, route) == (ranked_campaign.DEEPSEEK_V4_PRO, "nebius/fp8")
    assert f"(pp_{stage},'{model}','{route}')" in sql and f"(pp_{stage},'{model}')" in sql
    assert spec.canary_size(stage) == 2
    assert "CREATE OR REPLACE FUNCTION" not in sql and "the job-row path names a named-batch P-panel roster" in sql
    assert "DELETE " not in sql.upper()
    # The only UPDATE disables r2's ten approvals (never deleted); every enabled approval it adds is r3's.
    assert sql.upper().count("UPDATE ") == 1 and "UPDATE arena_ops.approved_scopes SET enabled=false" in sql
    old_digests = [preview(before, scope)[1]["scope_sha256"] for scope in
                   ["canary", "slots:2-10"] + [f"slots:{a}-{min(a + 25, 200)}" for a in range(10, 200, 25)]]
    # The canary, r2's 16 interrupted units (their one retry) and the 79 units r2 never ran, at most ten per scope.
    retry = [84, 100, 101, 102, 103, 104, 105, 110, 111, 112, 114, 116, 117, 118, 119, 120]
    scopes = ["canary", "slots:84-85", "slots:100-106", "slots:110-113", "slots:114-115", "slots:116-121"] + [
        f"slots:{a}-{min(a + 10, 200)}" for a in range(121, 200, 10)]
    assert "<> 14 THEN" in sql
    digests, covered = [], []
    for scope in scopes:
        receipt, summary = preview(stage, scope)
        n = len(receipt["slots"])
        assert n <= 10 and f"('{summary['scope_sha256']}','SN71 P-panel open-serving step 1 " in sql
        assert f"{n},{150_000 * n}::bigint)" in sql
        digests.append(summary["scope_sha256"])
        covered += [slot[1] for slot in receipt["slots"]]
    assert covered == [0, 1] + retry + list(range(121, 200))
    assert sorted(set(re.findall(r"'([0-9a-f]{64})'", sql))) == sorted(digests + old_digests)


def test_step1_kimi_r3_retries_kimis_interrupted_units_after_the_pro_r3_tail():
    from scripts.collection_p_panel import preview

    (path,) = SCRIPTS.glob("*-open-serving-p10-step1-kimi-r3-roster.sql")
    (recovery,) = SCRIPTS.glob("*-open-serving-p10-step1-pro-r3-roster.sql")
    number = int(path.name.split("-", 1)[0])
    sql = _sql(path)
    assert number > int(recovery.name.split("-", 1)[0]) and _numbers().count(number) == 1
    names = _constants(sql)
    (stage,) = spec.SERVING_P10_STAGES[5:]
    assert stage == "serving_kimi_p10_r3" and stage not in spec.RETIRED_STAGES
    before = "serving_kimi_p10_r2"
    assert before in spec.RETIRED_STAGES
    old = (spec.SERVING_STAGES + spec.PRO_PICK_STAGES + spec.SERVING_P10_STAGES[:4] + spec.GLM53_FLASH_STAGES
           + spec.GLM53_FLASH_RECOVERY_STAGES + ("serving_pro_nebius_p10_r3",))
    assert all(names["pp_" + name] == spec.batch_id(name) for name in (stage,) + old)
    assert f"THEN RAISE EXCEPTION 'migration {number} requires migrations 993, 995, 1002, 1006, 1007, 1009 and 1016'; END IF;" in sql
    assert "))<>18" in sql and "strpos(body,pp_serving_pro_nebius_p10_r3)=0" in sql
    # The same model, route, units and settings as the r2 roster it supersedes; only the stage name differs.
    assert spec.stage_routes(stage) == spec.stage_routes(before) and spec.batch_id(stage) != spec.batch_id(before)
    manifest, _, slots = spec.plan(stage)
    old_manifest, _, old_slots = spec.plan(before)
    assert {k: v for k, v in manifest.items() if k != "stage"} == {k: v for k, v in old_manifest.items() if k != "stage"}
    units = re.search(r"^ units constant jsonb:='(.*?)'::jsonb;$", sql, re.M | re.S)[1]
    assert json.loads(units) == [slot[2] for slot in slots] == [slot[2] for slot in old_slots]
    (model, route), = spec.stage_routes(stage).items()
    assert (model, route) == (ranked_campaign.KIMI_K31_PRO, "deepinfra/bf16")
    assert f"(pp_{stage},'{model}','{route}')" in sql and f"(pp_{stage},'{model}')" in sql
    assert spec.canary_size(stage) == 2
    assert "CREATE OR REPLACE FUNCTION" not in sql and "the job-row path names a named-batch P-panel roster" in sql
    assert "DELETE " not in sql.upper()
    # The only UPDATE disables r2's ten approvals and the 20 of 1002's first rosters (never deleted).
    assert sql.upper().count("UPDATE ") == 1 and "UPDATE arena_ops.approved_scopes SET enabled=false" in sql
    old_digests = [preview(name, scope)[1]["scope_sha256"] for name in (before,) + spec.SERVING_P10_STAGES[:2] for scope in
                   ["canary", "slots:2-10"] + [f"slots:{a}-{min(a + 25, 200)}" for a in range(10, 200, 25)]]
    assert len(set(old_digests)) == 30 and ")<>30" in sql
    # The canary, r2's 7 interrupted units (their one retry) and the 59 units r2 never ran, at most ten per scope.
    retry = [127, 135, 136, 137, 138, 139, 140]
    scopes = ["canary", "slots:127-128", "slots:135-141"] + [f"slots:{a}-{min(a + 10, 200)}" for a in range(141, 200, 10)]
    assert "<> 9 THEN" in sql
    digests, covered = [], []
    for scope in scopes:
        receipt, summary = preview(stage, scope)
        n = len(receipt["slots"])
        assert n <= 10 and f"('{summary['scope_sha256']}','SN71 P-panel open-serving step 1 " in sql
        assert f"{n},{150_000 * n}::bigint)" in sql
        digests.append(summary["scope_sha256"])
        covered += [slot[1] for slot in receipt["slots"]]
    assert covered == [0, 1] + retry + list(range(141, 200))
    assert sorted(set(re.findall(r"'([0-9a-f]{64})'", sql))) == sorted(digests + old_digests)


def test_step2_registers_v4_pros_heldout_p8_roster_after_the_kimi_r3_tail():
    from scripts.collection_p_panel import preview

    (path,) = SCRIPTS.glob("*-open-serving-p8-step2-pro-roster.sql")
    (tail,) = SCRIPTS.glob("*-open-serving-p10-step1-kimi-r3-roster.sql")
    number = int(path.name.split("-", 1)[0])
    sql = _sql(path)
    assert number > int(tail.name.split("-", 1)[0]) and _numbers().count(number) == 1
    names = _constants(sql)
    (stage,) = spec.SERVING_P8_STAGES
    assert stage == "serving_pro_nebius_p8" and stage not in spec.RETIRED_STAGES
    old = (spec.SERVING_STAGES + spec.PRO_PICK_STAGES + spec.SERVING_P10_STAGES[:4] + spec.GLM53_FLASH_STAGES
           + spec.GLM53_FLASH_RECOVERY_STAGES + ("serving_pro_nebius_p10_r3", "serving_kimi_p10_r3"))
    assert all(names["pp_" + name] == spec.batch_id(name) for name in (stage,) + old)
    assert len(old) == 19 and "))<>19" in sql and "strpos(body,pp_serving_kimi_p10_r3)=0" in sql
    assert (f"THEN RAISE EXCEPTION 'migration {number} requires migrations 993, 995, 1002, 1006, 1007, 1009, 1016 "
            "and 1018'; END IF;") in sql
    # V4 Pro on step 1's route, provider-default reasoning, on Stage 1's 200 heldout-P8 units under protocol v2,
    # in the order Stage 1's rerun (its Sonnet and Mini controls) and the Opus arm ran them.
    (model, route), = spec.stage_routes(stage).items()
    assert (model, route) == (ranked_campaign.DEEPSEEK_V4_PRO, "nebius/fp8")
    assert spec.stage_routes(stage) == spec.stage_routes("serving_pro_nebius_p10_r3")
    manifest, _, slots = spec.plan(stage)
    assert manifest["cases_sha256"] == "f11a1510506bfdad140bbbde0532ffbb6382eebff121e8348c7c4fd6187ea947"
    assert (manifest["experiment"], manifest["use"], manifest["split"]) == (
        "open-serving-confirm-v1", "evaluation_only", "open_serving_screen")
    assert spec.stage_protocol(stage) == "v2" and not spec.stage_reasoning_off(stage) and spec.canary_size(stage) == 2
    units = re.search(r"^ units constant jsonb:='(.*?)'::jsonb;$", sql, re.M | re.S)[1]
    stage1 = [slot[2] for slot in spec.plan("rerun")[2][::2] if slot[2].startswith("PH8-")]
    assert json.loads(units) == [slot[2] for slot in slots] == stage1 == [slot[2] for slot in spec.plan("opus_p8")[2]]
    assert f"(pp_{stage},'{model}','{route}')" in sql and f"(pp_{stage},'{model}')" in sql
    assert "CREATE OR REPLACE FUNCTION" not in sql and "the job-row path names a named-batch P-panel roster" in sql
    # It retires nothing and disables no approval.
    assert "DELETE " not in sql.upper() and "UPDATE " not in sql.upper()
    # The two-unit canary, pilot units 3-10 one slot per scope (concurrency 1), then ten-slot scopes to unit 200.
    scopes = ["canary"] + [f"slots:{a}-{a + 1}" for a in range(2, 10)] + [f"slots:{a}-{a + 10}" for a in range(10, 200, 10)]
    assert "<> 28 THEN" in sql
    digests, covered = [], []
    for scope in scopes:
        receipt, summary = preview(stage, scope)
        n = len(receipt["slots"])
        assert n <= 10 and f"('{summary['scope_sha256']}','SN71 P-panel open-serving step 2 DeepSeek-V4-Pro " in sql
        assert f"{n},{150_000 * n}::bigint)" in sql
        digests.append(summary["scope_sha256"])
        covered += [slot[1] for slot in receipt["slots"]]
    assert covered == list(range(200))
    assert sorted(set(re.findall(r"'([0-9a-f]{64})'", sql))) == sorted(digests)


def test_glm53_flash_inceptron_p10_r2_retries_only_the_13_failed_slots_after_the_p8_tail():
    from scripts.collection_p_panel import preview

    (path,) = SCRIPTS.glob("*-glm53-flash-inceptron-p10-retry-roster.sql")
    (prior,) = SCRIPTS.glob("*-open-serving-p8-step2-pro-roster.sql")
    number = int(path.name.split("-", 1)[0])
    sql = _sql(path)
    assert number > int(prior.name.split("-", 1)[0]) and _numbers().count(number) == 1
    names = _constants(sql)
    (stage,) = spec.GLM53_FLASH_RETRY_STAGES
    before = "serving_glm53flash_inceptron_p10"
    assert stage == before + "_r2" and stage not in spec.RETIRED_STAGES and before in spec.RETIRED_STAGES
    old = (spec.SERVING_STAGES + spec.PRO_PICK_STAGES + spec.SERVING_P10_STAGES + spec.GLM53_FLASH_STAGES
           + spec.GLM53_FLASH_RECOVERY_STAGES + spec.SERVING_P8_STAGES)
    assert all(names["pp_" + name] == spec.batch_id(name) for name in (stage,) + old)
    assert ("THEN RAISE EXCEPTION 'migration 1024 requires migrations 993, 995, 1002, 1006, 1007, 1009, 1013, 1016, "
            "1018 and 1023'; END IF;") in sql
    assert "pp_serving_pro_nebius_p8))<>20" in sql and "strpos(body,pp_serving_pro_nebius_p8)=0" in sql
    # The same model, route, units, cap and settings as the roster it retries; only the stage name differs.
    assert spec.stage_routes(stage) == spec.stage_routes(before) and spec.batch_id(stage) != spec.batch_id(before)
    assert spec.stage_caps(stage) == spec.stage_caps(before) == {ranked_campaign.GLM_53_FLASH: 11_200}
    manifest, _, slots = spec.plan(stage)
    old_manifest, _, old_slots = spec.plan(before)
    assert {k: v for k, v in manifest.items() if k != "stage"} == {k: v for k, v in old_manifest.items() if k != "stage"}
    units = re.search(r"^ units constant jsonb:='(.*?)'::jsonb;$", sql, re.M | re.S)[1]
    assert json.loads(units) == [slot[2] for slot in slots] == [slot[2] for slot in old_slots]
    (model, route), = spec.stage_routes(stage).items()
    assert (model, route) == (ranked_campaign.GLM_53_FLASH, "inceptron/fp8")
    assert f"(pp_{stage},'{model}','{route}')" in sql and f"(pp_{stage},'{model}')" in sql
    assert "pp_caps:=jsonb_build_object(r.model,11200);" in sql and "budget_microusd=11200" in sql
    assert "CREATE OR REPLACE FUNCTION" not in sql and "the job-row path names a named-batch P-panel roster" in sql
    assert "DELETE " not in sql.upper() and "UPDATE " not in sql.upper()
    # Fails closed unless the original roster is finished and none of the retried slots was accepted.
    retry = list(spec.GLM53_FLASH_P10_RETRY_SLOTS)
    assert retry == [71, 75, *range(125, 135), 152]
    assert f"status='accepted' AND slot IN ({','.join(map(str, retry))}))" in sql
    assert "AND status IN ('running','ready'))" in sql
    # The two-unit canary (the claim gate opens other slots only after it), then only the 13 failed units, one scope
    # per contiguous run, 11,200 micro-USD per slot.
    digests, covered, caps = [], [], 0
    for scope in ("canary", "slots:71-72", "slots:75-76", "slots:125-135", "slots:152-153"):
        receipt, summary = preview(stage, scope)
        n = len(receipt["slots"])
        assert f"('{summary['scope_sha256']}','SN71 P-panel GLM-5.3-Flash inceptron/fp8 provider-default contact-P10 retry " in sql
        assert f"{n},{11_200 * n}::bigint)" in sql
        digests.append(summary["scope_sha256"])
        covered += [slot[1] for slot in receipt["slots"]]
        caps += summary["maximum_inference_microusd"]
    assert covered == [0, 1] + retry and caps == 15 * 11_200 == 168_000
    assert "<> 5 THEN" in sql and sorted(set(re.findall(r"'([0-9a-f]{64})'", sql))) == sorted(digests)
    # 1013 left the card's enabled approvals at 4,592,000; this adds only the retry's caps.
    assert "NOT IN (4592000,4592000+168000)" in sql and "<> 4592000+168000 THEN" in sql
    # With 1006's issued P9 canary (23,000) the card's approvals pass its 6.00 USD of subnet emissions; the desk checks
    # the card's settled spend before release (stated in the migration).
    assert (4_592_000 + 23_000 + caps) * 13_000 // 10_000 == 6_217_900
    assert "above the card's 6.00 USD" in sql
    # 1025 counts the retired original roster in queue depth.
    (queue,) = SCRIPTS.glob(f"{number + 1}-count-active-collection-queue.sql")
    assert spec.batch_id(before) in _sql(queue)
