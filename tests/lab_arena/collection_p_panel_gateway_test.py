"""Gateway admission and database roster for the P-panel price check (evaluation only).

The gateway admits a P-panel request only when the pinned engine rebuilds the same request from the
visible history, on the roster's model, route, token limit and price ceiling. Migration 910 registers
exactly the stage plan and chains onto the function bodies migration 909 left behind.
"""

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
from lab_arena import ranked_campaign, ranked_cases
from lab_arena.collection_pool import POOL_TERMS_HASH
from lead_order_vault import envelope

SONNET, MINI = campaign.MODELS
SCRIPTS = Path(__file__).resolve().parents[2] / "scripts"
MIGRATION = SCRIPTS / "910-p-panel-evaluation-roster.sql"
PREDECESSOR = SCRIPTS / "909-luna-icp-ranked-and-qwen-submit-checks.sql"
TOKEN = "unit-test-only-gateway-authentication"
UNIT = cases.price_check_units()[0]
TERMINAL = json.dumps({"calls": [], "answer": "done"})
HARNESS = os.environ.get("P_PANEL_TEST_HARNESS")


def _sql(path=MIGRATION):
    return path.read_text(encoding="utf-8")


# ---------------------------------------------------------------- migration 910


def _constants(sql):
    return dict(re.findall(r"^\s*([a-z0-9_]+) constant text:='([^']*)';", sql, re.M))


def _concat(expr, names, known=None):
    """Evaluate the plain `quote_literal(name)||','||...` expressions the roster migrations use."""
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
    marker = _concat(re.search(r"^\s*marker text:=(.*);$", sql, re.M)[1], names, known)
    extended = _concat(re.search(r"^\s*extended text:=(.*);$", sql, re.M)[1], names, known)
    return marker, extended


def _dispatch(sql, which):
    names = _constants(sql)
    found = re.search(rf"^\s*{which}:=format\('((?:[^']|'')*)',(.*)\);$", sql, re.M)
    parts = found[1].replace("''", "'").split("%L")
    args = [names[name.strip()] for name in found[2].split(",")]
    assert len(parts) == len(args) + 1
    return parts[0] + "".join("'" + arg + "'" + part for arg, part in zip(args, parts[1:]))


def _v2_batches(sql):
    body = sql[sql.index("CREATE OR REPLACE FUNCTION public.collection_consume_evaluation_request_v2"):]
    body = body[:body.index("$$;")]
    listed, rest = body.split("j.batch_id IN (", 1)[1].split(")", 1)
    return re.findall(r"'(pool-[0-9a-f]{64})'", listed), rest


def _receipt(scope, rows):
    """The ranked queue-priority receipt shape (scripts/collection_ranked_prospecting.py `preview`)."""
    receipt = {"scope": f"{spec.EXPERIMENT}-price_check-{scope}",
               "slot_fields": ["batch_id", "slot", "scenario_id", "model", "repeat", "original_cap_microusd"],
               "slots": rows}
    return sha256((json.dumps(receipt, indent=2, sort_keys=True) + "\n").encode()).hexdigest()


def test_909_is_the_predecessor_and_no_later_migration_changed_the_roster_sizes():
    numbers = sorted(int(path.name.split("-", 1)[0]) for path in SCRIPTS.glob("[0-9]*-*.sql"))
    assert max(n for n in numbers if n < 910) == 909 and numbers.count(910) == 1
    # 889 wrote both size guards; nothing between 889 and 910 rewrote them.
    sizes = "total NOT IN (72,96,160)"
    assert _sql(next(SCRIPTS.glob("889-*.sql"))).count(sizes) == 2
    consume_v1 = "collection_consume_evaluation_request_v1(uuid,text,text,text,text,text,text,text,bigint,uuid,text,text,text,text)"
    for number in range(890, 910):
        for path in SCRIPTS.glob(f"{number}-*.sql"):
            text = _sql(path)
            assert "total NOT IN" not in text
            assert "FUNCTION public.collection_evaluation_job_guard_v1" not in text
            assert "collection_evaluation_job_guard_v1()'::regprocedure" not in text
            assert "CREATE OR REPLACE FUNCTION public.collection_consume_evaluation_request_v1" not in text
            assert consume_v1 + "'::regprocedure" not in text


def test_migration_registers_exactly_the_price_check_plan():
    manifest, batch, slots = spec.plan("price_check")
    sql = _sql()
    names = _constants(sql)
    assert names["p_panel_price_check"] == batch == spec.batch_id("price_check")
    assert names["poet_commit"] == cases.HARNESS_COMMIT == manifest["harness_commit"]
    assert names["terms"] == POOL_TERMS_HASH == manifest["terms_sha256"]
    assert (names["sonnet"], names["mini"]) == campaign.MODELS
    units = json.loads(re.search(r"pp_units constant jsonb:='(\[.*?\])'::jsonb;", sql, re.S)[1])
    assert units == [slot[2] for slot in slots[::2]] == [slot[2] for slot in slots[1::2]]
    assert len(units) == len(set(units)) == 40 and len(slots) == 80
    assert [slot[1] for slot in slots] == list(range(80)) and "generate_series(0,79)" in sql

    def build(name):
        args = re.search(rf"{name} constant jsonb:=jsonb_build_object\(([^)]*)\);", sql)[1].split(",")
        values = [json.loads(value.replace("'", '"')) for value in args[1::2]]
        return {names[key]: value for key, value in zip(args[::2], values)}

    assert build("pp_routes") == campaign.ROUTES == {arm["model"]: arm["route"] for arm in manifest["arms"]}
    assert build("pp_caps") == campaign.CAPS_MICROUSD
    assert build("pp_prices") == dict.fromkeys(campaign.MODELS, 0)
    # The SQL puts Sonnet on even slots and Mini on odd ones, each at its own cap.
    assert all(slot[3] == campaign.MODELS[slot[1] % 2] and slot[4] == 1
               and slot[5] == campaign.CAPS_MICROUSD[slot[3]] for slot in slots)
    assert "jsonb_agg(CASE WHEN slot%2=0 THEN sonnet ELSE mini END ORDER BY slot)" in sql
    assert "VALUES(p_panel_price_check,'evaluation','evaluation_chat_v1',pp_routes,pp_caps,ARRAY[0,1],64)" in sql
    assert manifest["settings"]["max_turns"] == cases.MAX_TURNS == 64

    # The synthetic key scope admits these 80 jobs and no other slot, model, cap or rate.
    pattern = re.search(r"scenario_id ~ '([^']+)'", sql)[1]
    assert pattern == "^(" + "|".join(cases.SCENARIO_PREFIX.values()) + r")-s[1-9][0-9]{0,7}$"
    assert all(re.fullmatch(pattern, slot[2]) for slot in slots)
    assert "slot BETWEEN 0 AND 79" in sql and "body,p_panel_price_check,sonnet,mini);" in sql
    assert ("budget_microusd=CASE WHEN slot%%2=0 THEN 3890000 ELSE 150000 END" in sql
            and campaign.CAPS_MICROUSD == {SONNET: 3_890_000, MINI: 150_000})
    assert "reward_rate_bps IS NOT DISTINCT FROM 13000" in sql and manifest["reward_rate_bps"] == 13000


def test_migration_admits_the_canary_and_remainder_receipts():
    _, _, slots = spec.plan("price_check")
    sql = _sql()
    spends = []
    for scope, rows in (("canary", slots[:2]), ("remainder", slots[2:])):
        digest, spend = _receipt(scope, rows), sum(row[-1] for row in rows)
        assert sql.count(f"'{digest}'") == 2
        assert f",{len(rows)},{spend})" in sql and f"('{digest}',{len(rows)},{spend}::bigint)" in sql
        spends.append(spend)
    assert f"canary (2 slots, {slots[0][2]})" in sql
    assert spends == [4_040_000, 157_560_000] and sum(spends) == 40 * sum(campaign.CAPS_MICROUSD.values())


def test_admitted_digests_are_the_operator_script_receipts():
    preview = pytest.importorskip("scripts.collection_p_panel").preview
    _, _, slots = spec.plan("price_check")
    for scope, rows in (("canary", slots[:2]), ("remainder", slots[2:])):
        receipt, result = preview("price_check", scope)
        assert receipt["slots"] == rows and result["scope_sha256"] == _receipt(scope, rows)


def test_migration_chains_onto_the_909_function_bodies():
    before, after = _sql(PREDECESSOR), _sql()
    batch = spec.batch_id("price_check")
    marker_909, extended_909 = _predicates(before)
    marker, extended = _predicates(after)
    assert marker == extended_909 and marker != marker_909
    assert extended == marker[:-1] + ",'" + batch + "')"
    assert _dispatch(after, "old_dispatch") == _dispatch(before, "new_dispatch")
    assert _dispatch(after, "new_dispatch") == _dispatch(after, "old_dispatch")[:-2] + ",'" + batch + "'))"
    listed_909, rest_909 = _v2_batches(before)
    listed, rest = _v2_batches(after)
    assert listed == listed_909 + [batch] and rest == rest_909
    # 909 added qwen_submit_checks last to the synthetic key scope; 910 builds on exactly that.
    assert "body,icp_mini_luna,mini,luna,ranked_mini_luna,mini,luna,qwen_submit_checks,qwen27b);" in before
    assert ("IF strpos(body,qwen_submit_checks)=0 THEN RAISE EXCEPTION 'unexpected synthetic key scope predecessor'"
            in after)
    assert _constants(after)["qwen_submit_checks"] == _constants(before)["qwen_submit_checks"]


# ---------------------------------------------------------------- gateway


def _fake_hash(unit, model, history):
    return sha256(json.dumps([unit, model, list(history)]).encode()).hexdigest()


@pytest.fixture
def gate(monkeypatch, tmp_path):
    monkeypatch.setenv("LAB_ARENA_STANDING_VAULT", "1")
    monkeypatch.setenv("LEAD_ORDER_VAULT_CALLER_TOKEN", TOKEN)
    monkeypatch.setenv(cases.HARNESS_ENV, str(tmp_path))
    monkeypatch.setattr(gateway, "route_prices", lambda *args, **kwargs: {"internal_reasoning": "0"})
    seen = []

    def wire(root, unit, model, history):
        assert Path(root) == tmp_path
        seen.append((unit, model, list(history)))
        if TERMINAL in history:
            raise ValueError("p_panel_evaluation_already_terminal")
        return _fake_hash(unit, model, history)

    monkeypatch.setattr(campaign, "wire_hash", wire)
    return seen


def _doc(model=SONNET, turn=0, history=None, request_hash=None, unit=UNIT, **changes):
    registered = cases.case(unit)
    history = [f"visible reply {index}" for index in range(turn)] if history is None else history
    doc = dict(namespace="evaluation", purpose="evaluation_chat_v1", request=f"eval-{turn}", job="job",
               lease="lease", boot="boot", envelope_hash="b" * 64, hotkey="miner",
               request_hash=request_hash or _fake_hash(unit, model, history), model=model,
               route=campaign.ROUTES[model], limits=campaign.provider_policy(model)["max_price"],
               tokens=campaign.MAX_OUTPUT_TOKENS, wire_bytes=4096,
               initial_messages_sha256="sha256:" + registered["initial_messages_sha256"],
               response_schema_sha256="sha256:" + registered["action_schema_sha256"],
               assistant_history=history)
    if turn:
        doc.update(previous_transcript_prefix_sha256="sha256:" + "c" * 64,
                   previous_assistant_content_sha256="sha256:" + "d" * 64)
    doc.update(changes)
    return doc


def _consume(doc, calls):
    def rpc(name, args):
        calls.append((name, args))
        return dict(authorized=True, request_hash=args["p_hash"], boot=args["p_boot"])

    return gateway.consume(SimpleNamespace(rpc=rpc), doc, envelope.reservation_mac(TOKEN.encode(), doc))


@pytest.mark.parametrize("model", campaign.MODELS)
@pytest.mark.parametrize("turn", [0, 3])
def test_gateway_admits_the_rebuilt_request_and_binds_the_registered_scenario(gate, model, turn):
    calls = []
    doc = _doc(model, turn)
    accepted = _consume(doc, calls)
    [(name, args)] = calls
    assert name == "collection_consume_evaluation_request_v2" and "p_batch" not in args
    assert (args["p_scenario"], args["p_model"], args["p_route"]) == ("PH8-s40000053", model, campaign.ROUTES[model])
    assert args["p_hash"] == doc["request_hash"] and args["p_minimum"] > 0
    assert args["p_previous_transcript_prefix_sha256"] == doc.get("previous_transcript_prefix_sha256")
    assert args["p_previous_assistant_content_sha256"] == doc.get("previous_assistant_content_sha256")
    assert gate == [(UNIT, model, doc["assistant_history"])]
    assert all(accepted[field] == doc[field] for field in (
        "request_hash", "model", "route", "limits", "tokens", "initial_messages_sha256", "response_schema_sha256"))


def test_gateway_scenarios_are_the_roster_scenarios_for_every_panel(gate):
    _, _, slots = spec.plan("price_check")
    for index, unit in enumerate(cases.price_check_units()):
        if index % 10:
            continue
        calls = []
        _consume(_doc(MINI, 1, unit=unit), calls)
        assert calls[0][1]["p_scenario"] == cases.scenario_id(unit) == slots[2 * index + 1][2]


def _other_schema_unit():
    schema = cases.case(UNIT)["action_schema_sha256"]
    return next(unit for unit in cases.units() if cases.case(unit)["action_schema_sha256"] != schema)


REFUSALS = {
    "sonnet_on_mini_route": (lambda: _doc(SONNET, route=campaign.ROUTES[MINI]), "policy"),
    "mini_on_sonnet_route": (lambda: _doc(MINI, route=campaign.ROUTES[SONNET]), "policy"),
    "opus_on_the_sonnet_route": (lambda: {**_doc(SONNET), "model": ranked_campaign.OPUS}, "policy"),
    "model_outside_roster": (lambda: {**_doc(SONNET), "model": ranked_campaign.SOL,
                                      "route": ranked_campaign.ALL_ROUTES[ranked_campaign.SOL],
                                      "limits": ranked_campaign.provider_policy(ranked_campaign.SOL)["max_price"]},
                             "policy"),
    "ranked_token_limit": (lambda: _doc(SONNET, tokens=ranked_campaign.MAX_OUTPUT_TOKENS), "policy"),
    "other_model_limits": (lambda: _doc(SONNET, limits=campaign.provider_policy(MINI)["max_price"]), "policy"),
    "raised_limits": (lambda: _doc(MINI, limits={"prompt": 1, "completion": 1, "request": 0}), "policy"),
    "other_purpose": (lambda: _doc(SONNET, purpose="evaluation_chat_v0"), "policy"),
    "schema_of_another_unit": (lambda: _doc(SONNET, response_schema_sha256="sha256:" + cases.case(
        _other_schema_unit())["action_schema_sha256"]), "policy"),
    "initial_of_another_schema": (lambda: _doc(SONNET, initial_messages_sha256="sha256:" + cases.case(
        _other_schema_unit())["initial_messages_sha256"]), "policy"),
    "unregistered_initial": (lambda: _doc(SONNET, initial_messages_sha256="sha256:" + "e" * 64), "policy"),
    "initial_without_prefix": (lambda: _doc(SONNET, initial_messages_sha256=cases.case(UNIT)[
        "initial_messages_sha256"]), "policy"),
    "history_shorter_than_turn": (lambda: _doc(SONNET, 2, ["only one"]), "wire"),
    "history_longer_than_turn": (lambda: _doc(MINI, 1, ["one", "two"]), "wire"),
    "history_at_turn_zero": (lambda: _doc(MINI, 0, ["one"]), "wire"),
    "history_not_text": (lambda: _doc(SONNET, 1, [{"calls": []}], request_hash="a" * 64), "wire"),
    "history_not_a_list": (lambda: _doc(SONNET, 1, "one", request_hash="a" * 64), "wire"),
    "terminal_unit": (lambda: _doc(MINI, 1, [TERMINAL], request_hash="a" * 64), "already_terminal"),
    "other_request_hash": (lambda: _doc(SONNET, 1, request_hash="f" * 64), "wire"),
    "other_models_request": (lambda: _doc(MINI, 1, request_hash=_fake_hash(UNIT, SONNET, ["visible reply 0"])),
                             "wire"),
}


@pytest.mark.parametrize("case", sorted(REFUSALS))
def test_gateway_refuses_before_any_reservation(gate, case):
    build, reason = REFUSALS[case]
    calls = []
    with pytest.raises(ValueError, match=reason):
        _consume(build(), calls)
    assert calls == []


def test_engine_failures_and_a_missing_tree_refuse_as_value_errors(gate, monkeypatch):
    def broken(root, unit, model, history):
        raise cases.PPanelError("p_panel_engine_refused: staged tree differs from the manifest")

    monkeypatch.setattr(campaign, "wire_hash", broken)
    calls = []
    with pytest.raises(ValueError, match="p_panel_engine_refused"):
        _consume(_doc(SONNET), calls)
    monkeypatch.delenv(cases.HARNESS_ENV)
    with pytest.raises(ValueError, match="p_panel_gateway_fixture_unavailable"):
        _consume(_doc(SONNET), calls)
    assert calls == []


def test_ranked_requests_never_read_the_p_panel_manifest(monkeypatch):
    monkeypatch.setenv("LAB_ARENA_STANDING_VAULT", "1")
    monkeypatch.setenv("LEAD_ORDER_VAULT_CALLER_TOKEN", TOKEN)
    monkeypatch.setattr(gateway, "route_prices", lambda *args, **kwargs: {"internal_reasoning": "0"})
    monkeypatch.setattr(gateway, "_ranked_wire_hash", lambda *args, **kwargs: "a" * 64)

    def unreadable():
        raise AssertionError("a ranked request loaded the P-panel manifest")

    monkeypatch.setattr(cases, "action_schema_hashes", unreadable)
    case = ranked_cases.cases(True)[0]
    model = ranked_campaign.MINI
    for schema in (ranked_cases.ACTION_SCHEMA_SHA256, ranked_cases.STRICT_ACTION_SCHEMA_SHA256):
        doc = dict(namespace="evaluation", purpose="evaluation_chat_v1", request="eval-0", job="job",
                   lease="lease", boot="boot", envelope_hash="b" * 64, hotkey="miner", request_hash="a" * 64,
                   model=model, route=ranked_campaign.ALL_ROUTES[model],
                   limits=ranked_campaign.provider_policy(model)["max_price"],
                   tokens=ranked_campaign.ranked_max_output_tokens(model),
                   initial_messages_sha256="sha256:" + case.ranked_initial_messages_sha256,
                   response_schema_sha256="sha256:" + schema, wire_bytes=512, assistant_history=[])
        calls = []
        _consume(doc, calls)
        assert calls[0][0] == "collection_consume_evaluation_request_v2"
        assert calls[0][1]["p_scenario"] == "RP-s1"


def test_both_roster_routes_are_priced_on_the_evaluation_catalog(monkeypatch):
    from lab_arena.collection_intake import CORRECTION_TEACHERS
    from lead_order_vault import icp_fit

    seen = []

    def prices(routes, *, models=None, **kwargs):
        seen.append((dict(routes), list(models or ()), kwargs))
        return {"models": {model: {"prompt": "0", "completion": "0"} for model in models}}

    gateway.route_prices.cache_clear()
    monkeypatch.setattr(gateway, "endpoint_prices", prices)
    try:
        for model in campaign.MODELS:
            assert model not in CORRECTION_TEACHERS
            gateway.route_prices(model, campaign.ROUTES[model], 1)
    finally:
        gateway.route_prices.cache_clear()
    # Mini reaches the ICP evaluation catalog first, as every Mini evaluation roster does; Sonnet the ranked one.
    assert seen == [(dict(ranked_campaign.ALL_ROUTES), [SONNET], {}), (dict(icp_fit.ROUTES), [MINI], {})]
    assert icp_fit.ROUTES[MINI] == campaign.ROUTES[MINI] and ranked_campaign.ALL_ROUTES[SONNET] == campaign.ROUTES[SONNET]


@pytest.mark.skipif(not HARNESS or not Path(HARNESS).is_dir(),
                    reason="needs the staged Poet tree named by P_PANEL_TEST_HARNESS")
@pytest.mark.parametrize("model", campaign.MODELS)
def test_gateway_admits_the_real_engine_request_and_refuses_after_the_end(monkeypatch, model):
    monkeypatch.setenv("LAB_ARENA_STANDING_VAULT", "1")
    monkeypatch.setenv("LEAD_ORDER_VAULT_CALLER_TOKEN", TOKEN)
    monkeypatch.setenv(cases.HARNESS_ENV, HARNESS)
    monkeypatch.setattr(gateway, "route_prices", lambda *args, **kwargs: {"internal_reasoning": "0"})
    reply = json.dumps({"calls": [{"name": "no_such_tool", "arguments": {}}], "answer": None})
    opening = campaign.wire_hash(HARNESS, UNIT, model, [])
    follow_up = campaign.wire_hash(HARNESS, UNIT, model, [reply])
    assert opening != follow_up
    calls = []
    _consume(_doc(model, 0, [], opening), calls)
    _consume(_doc(model, 1, [reply], follow_up), calls)
    assert [args["p_hash"] for _, args in calls] == [opening, follow_up]
    with pytest.raises(ValueError, match="standing_vault_invalid_evaluation_wire"):
        _consume(_doc(model, 1, [reply], opening), calls)
    with pytest.raises(ValueError, match="p_panel_evaluation_already_terminal"):
        _consume(_doc(model, 1, [TERMINAL], follow_up), calls)
    with pytest.raises(ValueError, match="p_panel_evaluation_already_terminal"):
        _consume(_doc(model, 1, ["not json"], follow_up), calls)
    assert len(calls) == 2
