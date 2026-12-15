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
REMAINDER_MIGRATION = SCRIPTS / "922-p-panel-remainder-evaluation-roster.sql"
TEACHER_MIGRATION = SCRIPTS / "929-p-panel-open-teacher-price-check-rosters.sql"
TEACHER_PREDECESSOR = SCRIPTS / "928-email-rl-mistral-low-roster.sql"
TEACHER_REST_MIGRATION = SCRIPTS / "931-approve-p-panel-open-teacher-price-check-remainder.sql"
TEACHERS = campaign.ROSTER_MODELS[2:]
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


# ---------------------------------------------------------------- migration 929


def _teacher_plans():
    return {pair: spec.plan(f"{pair}_price_check") for pair in campaign.TEACHER_PAIRS}


def test_929_registers_exactly_the_three_teacher_price_check_plans():
    sql = _sql(TEACHER_MIGRATION)
    names = _constants(sql)
    units = json.loads(re.search(r"pp_units constant jsonb:='(\[.*?\])'::jsonb;", sql, re.S)[1])
    gap_units = json.loads(re.search(r"pp_units constant jsonb:='(\[.*?\])'::jsonb;", _sql(), re.S)[1])
    # The units are the gap-read price check's, and the database must hold that same list.
    assert units == gap_units == [slot[2] for slot in spec.plan("price_check")[2][::2]] and len(set(units)) == 40
    assert "WHERE b.batch_id=p_panel_price_check AND b.scenario_ids=pp_scenarios)" in sql
    assert names["p_panel_price_check"] == spec.batch_id("price_check")
    assert names["poet_commit"] == cases.HARNESS_COMMIT and names["terms"] == POOL_TERMS_HASH
    rows = re.findall(r"^  \((pp_open_[a-z_]+),([a-z0-9_]+),'([^']+)',([0-9]+),([a-z0-9_]+),'([^']+)',([0-9]+)\),?$",
                      sql, re.M)
    assert [row[0] for row in rows] == [f"pp_open_{pair}" for pair in campaign.TEACHER_PAIRS] and len(rows) == 3
    for (const, even, even_route, even_cap, odd, odd_route, odd_cap), (pair, plan) in zip(rows, _teacher_plans().items()):
        manifest, batch, slots = plan
        models = campaign.TEACHER_PAIRS[pair]
        assert names[const] == batch == spec.batch_id(f"{pair}_price_check")
        assert (names[even], names[odd]) == models == tuple(arm["model"] for arm in manifest["arms"])
        routes = {names[even]: even_route, names[odd]: odd_route}
        caps = {names[even]: int(even_cap), names[odd]: int(odd_cap)}
        assert routes == {arm["model"]: arm["route"] for arm in manifest["arms"]}
        assert routes == {model: ranked_campaign.ALL_ROUTES[model] for model in models}
        assert routes in ranked_campaign.EVALUATION_ROUTE_SETS
        assert caps == {arm["model"]: arm["budget_microusd"] for arm in manifest["arms"]}
        assert caps == {model: ranked_campaign.CAPS_MICROUSD[model] for model in models}
        assert [slot[2] for slot in slots[::2]] == units == [slot[2] for slot in slots[1::2]]
        assert [slot[1] for slot in slots] == list(range(80))
        # 929 registers the model caps; 931 later caps slots 2 to 79 at 150,000 each.
        assert all(slot[3] == models[slot[1] % 2] and slot[4] == 1
                   and slot[5] == (caps[slot[3]] if slot[1] < 2 else 150_000) for slot in slots)
        assert f"budget_microusd=CASE WHEN slot%%2=0 THEN {even_cap} ELSE {odd_cap} END" in sql
        assert manifest["reward_rate_bps"] == 13000 and manifest["settings"]["max_turns"] == cases.MAX_TURNS == 64
    # The SQL puts each pair's first model on even slots, and admits those 240 jobs and no other.
    assert "jsonb_agg(CASE WHEN slot%2=0 THEN pair.even_model ELSE pair.odd_model END ORDER BY slot)" in sql
    assert sql.count("generate_series(0,79)") == 2 and sql.count("slot BETWEEN 0 AND 79") == 3
    assert "VALUES(pair.batch,'evaluation','evaluation_chat_v1',pp_routes,pp_caps,ARRAY[0,1],64)" in sql
    assert ("body,pp_open_qwen_deepseek,qwen27b,deepseek_pro,pp_open_kimi_mistral,kimi,mistral,"
            "pp_open_nemotron_flash,nemotron,flash);") in sql
    pattern = "^(" + "|".join(cases.SCENARIO_PREFIX.values()) + r")-s[1-9][0-9]{0,7}$"
    assert re.findall(r"scenario_id ~ '([^']+)'", sql) == [pattern] * 3
    assert sql.count("deepline_key_id IS NULL AND reward_rate_bps IS NOT DISTINCT FROM 13000") == 3


def test_929_admits_only_the_canary_receipts_and_nothing_of_the_remainder():
    preview = pytest.importorskip("scripts.collection_p_panel").preview
    sql = _sql(TEACHER_MIGRATION)
    admitted, held, slots, spend = [], [], 0, 0
    for pair, (_, _, plan_slots) in _teacher_plans().items():
        stage = f"{pair}_price_check"
        for scope, rows in (("canary", plan_slots[:2]), ("remainder", plan_slots[2:])):
            receipt, result = preview(stage, scope)
            digest = result["scope_sha256"]
            assert receipt["slots"] == rows and receipt["scope"] == f"{spec.TEACHER_EXPERIMENT}-{stage}-{scope}"
            assert digest == sha256((json.dumps(receipt, indent=2, sort_keys=True) + "\n").encode()).hexdigest()
            if scope == "remainder":
                # Slots 2 to 79 wait for a later migration sized from the canaries' settled costs.
                held.append(digest)
                continue
            cost = sum(row[-1] for row in rows)
            assert sql.count(f"'{digest}'") == 2
            assert f",{len(rows)},{cost})" in sql and f"('{digest}',{len(rows)},{cost}::bigint)" in sql
            admitted.append(digest)
            slots, spend = slots + len(rows), spend + cost
        assert f"canary (2 slots, {plan_slots[0][2]})" in sql
    # The approved scopes bound the price check at the sum of the six canary slots' caps.
    assert (slots, spend) == (6, 8_000_000) and "<> 3 THEN" in sql
    assert sorted(set(re.findall(r"'([0-9a-f]{64})'", sql))) == sorted(admitted) and len(set(admitted)) == 3
    assert "remainder (78 slots" not in sql
    # Nothing of the price check's other 234 slots or of the 760-unit stages: no batch, no receipt,
    # in this or any other migration, except that 931 later approves the three held receipts.
    absent = list(held)
    for pair in campaign.TEACHER_PAIRS:
        absent.append(spec.batch_id(f"{pair}_remainder"))
        absent += [preview(f"{pair}_remainder", scope)[1]["scope_sha256"] for scope in ("canary", "remainder", None)]
        absent.append(preview(f"{pair}_price_check")[1]["scope_sha256"])
    assert len(set(absent)) == 18
    for path in SCRIPTS.glob("[0-9]*-*.sql"):
        text = _sql(path)
        banned = absent[len(held):] if path == TEACHER_REST_MIGRATION else absent
        assert not any(value in text for value in banned), path.name
    pools = {value for value in _constants(sql).values() if value.startswith("pool-")}
    assert pools - set(_constants(_sql(TEACHER_PREDECESSOR)).values()) == {
        spec.batch_id(f"{pair}_price_check") for pair in campaign.TEACHER_PAIRS}
    assert sql.count("slot BETWEEN") == 3 == sql.count("slot BETWEEN 0 AND 79")


def test_931_approves_only_the_three_capped_price_check_remainder_receipts():
    preview = pytest.importorskip("scripts.collection_p_panel").preview
    sql, canaries = _sql(TEACHER_REST_MIGRATION), _sql(TEACHER_MIGRATION)
    numbers = sorted(int(path.name.split("-", 1)[0]) for path in SCRIPTS.glob("[0-9]*-*.sql"))
    assert numbers.count(931) == 1 and 929 in numbers
    required, approved, slots, spend = [], [], 0, 0
    for pair, (manifest, batch, plan_slots) in _teacher_plans().items():
        stage = f"{pair}_price_check"
        caps = {arm["model"]: arm["budget_microusd"] for arm in manifest["arms"]}
        # The canary pair keeps the model caps and the receipt 929 approved; every later slot is capped.
        assert [row[-1] for row in plan_slots[:2]] == [caps[row[3]] for row in plan_slots[:2]]
        assert {row[-1] for row in plan_slots[2:]} == {spec.CAPPED_SLOT_MICROUSD} == {150_000}
        assert all(spec.slot_cap(stage, row[1], row[3]) == row[-1] for row in plan_slots)
        canary = preview(stage, "canary")[1]["scope_sha256"]
        canary_cost = sum(row[-1] for row in plan_slots[:2])
        receipt, result = preview(stage, "remainder")
        digest, rows = result["scope_sha256"], plan_slots[2:]
        cost = sum(row[-1] for row in rows)
        assert receipt["slots"] == rows and len(rows) == 78 and cost == 78 * 150_000
        assert digest == sha256((json.dumps(receipt, indent=2, sort_keys=True) + "\n").encode()).hexdigest()
        # 931 refuses to run unless 929's canary scope is approved, then approves the capped remainder
        # receipt at its own 78 slots and the sum of their 0.15 USD caps.
        assert f"('{canary}',2,{canary_cost}::bigint)" in sql and f"('{canary}',2,{canary_cost}::bigint)" in canaries
        assert sql.count(f"'{digest}'") == 2 and f"remainder (78 slots, 39 units, 0.15 USD each)',78,{cost})" in sql
        assert f"('{digest}',78,{cost}::bigint)" in sql
        # The per-slot cap names this batch, and the job scope rewrite names its model caps.
        assert f"'{batch}'" in sql
        required.append(canary)
        approved.append(digest)
        slots, spend = slots + len(rows), spend + cost
    # 35.10 USD of caps, 45.63 USD of SN71 subnet emissions at 1.30x; 56.03 USD with the canaries' 8.00 USD.
    assert (slots, spend) == (234, 35_100_000) and spend * 13_000 // 10_000 == 45_630_000
    assert (spend + 8_000_000) * 13_000 // 10_000 == 56_030_000 <= 60_000_000
    # The full-cap remainder receipts are named only to refuse them.
    full_cap = ["0dbf60d4bfe053be3aa10c6f89db6cd9762bcf9053d612f2e9d36f8c8d57d044",
                "999036ee4022f0cad6f950406e8efdbb18d7ddbc2b5f800665485e43ce071949",
                "8f6787466560fbb79ac9f28be03c5d5f0d11e41d48666b63ffcf02d0c3a505c9"]
    assert sorted(set(re.findall(r"'([0-9a-f]{64})'", sql))) == sorted(required + approved + full_cap)
    assert "'a full-cap open-teacher remainder receipt is approved'" in sql
    # Production never applied 872, so its claim has one generator draw-cap check, not 872's second.
    assert "'draw_cap=(p_budgets->>generator)::bigint'," in sql and (
        "CASE WHEN strpos(body,'IF training_pair.teacher IS NOT NULL AND NOT EXISTS (')>0 THEN 2 ELSE 1 END)" in sql)
    assert "IF training_pair.teacher IS NOT NULL AND NOT EXISTS (" in _sql(SCRIPTS / "872-consented-training-inference.sql")
    assert "approved_scopes') IS NULL\n" in sql and "<> 3 THEN" in sql
    # The 760-unit stages stay unopened: no batch and no receipt of theirs.
    for pair in campaign.TEACHER_PAIRS:
        assert spec.batch_id(f"{pair}_remainder") not in sql
        for scope in ("canary", "remainder", None):
            assert preview(f"{pair}_remainder", scope)[1]["scope_sha256"] not in sql
    # Only the three price-check batches have a slot cap, and only slots 2 to 79.
    assert spec.slot_cap("price_check", 2, campaign.MINI) == campaign.CAPS_MICROUSD[campaign.MINI]
    for pair, models in campaign.TEACHER_PAIRS.items():
        for slot in (0, 1, 80, None):
            assert spec.slot_cap(f"{pair}_price_check", slot, models[0]) == campaign.ROSTER_CAPS_MICROUSD[models[0]]
        assert spec.slot_cap(f"{pair}_remainder", 2, models[0]) == campaign.ROSTER_CAPS_MICROUSD[models[0]]


def test_929_chains_onto_the_928_predicates_and_the_922_job_row_list():
    before, after = _sql(TEACHER_PREDECESSOR), _sql(TEACHER_MIGRATION)
    batches = [spec.batch_id(f"{pair}_price_check") for pair in campaign.TEACHER_PAIRS]
    added = "".join(",'" + batch + "'" for batch in batches)
    numbers = sorted(int(path.name.split("-", 1)[0]) for path in SCRIPTS.glob("[0-9]*-*.sql"))
    assert numbers.count(929) == 1 and 928 in numbers
    marker_928, extended_928 = _predicates(before)
    marker, extended = _predicates(after)
    assert marker == extended_928 and marker != marker_928
    assert extended == marker[:-1] + added + ")"
    names_928, names = _constants(before), _constants(after)
    assert all(names[name] == value for name, value in names_928.items() if value.startswith("pool-"))
    assert "IF NOT EXISTS (SELECT FROM public.collection_evaluation_rosters WHERE batch_id=email_mistral_low)" in after
    assert "RAISE EXCEPTION 'migration 929 requires migration 928'" in after
    # 928 added email_mistral_low last to the synthetic key scope; 929 builds on exactly that.
    assert "body,email_mistral_low,mistral);" in before and "IF strpos(body,email_mistral_low)=0" in after
    # 922 wrote the job-row list last, ending with the gap-read remainder; no later migration touched it.
    listed_922, _ = _v2_batches(_sql(REMAINDER_MIGRATION))
    assert listed_922[-1] == spec.batch_id("remainder") == names["p_panel_remainder"]
    for path in SCRIPTS.glob("[0-9]*-*.sql"):
        if 922 < int(path.name.split("-", 1)[0]) < 929:
            assert "collection_consume_evaluation_request_v2" not in _sql(path), path.name
    v2_marker = _concat(re.search(r"^\s*v2_marker text:=(.*);$", after, re.M)[1], names)
    v2_extended = _concat(re.search(r"^\s*v2_extended text:=(.*);$", after, re.M)[1], names)
    assert v2_marker == "'" + listed_922[-1] + "')" and _sql(REMAINDER_MIGRATION).count(v2_marker) == 1
    assert v2_extended == v2_marker[:-1] + added + ")"
    assert "CREATE OR REPLACE FUNCTION" not in after and "EXECUTE replace(body,v2_marker,v2_extended);" in after
    # 80-slot multi-turn rosters and their models need no other guard: no size or dispatch change.
    assert "total NOT IN" not in after and "dispatch" not in after and "primeintellect" not in after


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

    def wire(root, unit, model, history, protocol="v1", frozen_route=None):
        assert Path(root) == tmp_path and protocol == "v1"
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
               route=campaign.ROSTER_ROUTES[model], limits=campaign.provider_policy(model)["max_price"],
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


@pytest.mark.parametrize("model", campaign.ROSTER_MODELS)
@pytest.mark.parametrize("turn", [0, 3])
def test_gateway_admits_the_rebuilt_request_and_binds_the_registered_scenario(gate, model, turn):
    calls = []
    doc = _doc(model, turn)
    accepted = _consume(doc, calls)
    [(name, args)] = calls
    assert name == "collection_consume_evaluation_request_v2" and "p_batch" not in args
    assert (args["p_scenario"], args["p_model"], args["p_route"]) == (
        "PH8-s40000053", model, ranked_campaign.ALL_ROUTES[model])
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
    "teacher_on_another_teacher_route": (lambda: _doc(TEACHERS[0], route=campaign.ROSTER_ROUTES[TEACHERS[2]]),
                                         "policy"),
    "teacher_on_the_sonnet_route": (lambda: _doc(TEACHERS[3], route=campaign.ROUTES[SONNET]), "policy"),
    "sonnet_on_a_teacher_route": (lambda: _doc(SONNET, route=campaign.ROSTER_ROUTES[TEACHERS[5]]), "policy"),
    "teacher_with_sonnet_limits": (lambda: _doc(TEACHERS[4], limits=campaign.provider_policy(SONNET)["max_price"]),
                                   "policy"),
    "teacher_ranked_token_limit": (lambda: _doc(TEACHERS[1], tokens=ranked_campaign.MAX_OUTPUT_TOKENS), "policy"),
    "other_teachers_request": (lambda: _doc(TEACHERS[5], 1, request_hash=_fake_hash(UNIT, TEACHERS[4],
                                                                                     ["visible reply 0"])), "wire"),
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
    def broken(root, unit, model, history, protocol="v1", frozen_route=None):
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


def test_every_teacher_route_is_priced_on_the_ranked_evaluation_catalog(monkeypatch):
    from lab_arena.collection_intake import CORRECTION_TEACHERS
    from lead_order_vault import icp_fit

    seen = []

    def prices(routes, *, models=None, **kwargs):
        seen.append((dict(routes), list(models or ()), kwargs))
        return {"models": {model: {"prompt": "0", "completion": "0"} for model in models}}

    gateway.route_prices.cache_clear()
    monkeypatch.setattr(gateway, "endpoint_prices", prices)
    try:
        for model in TEACHERS:
            assert model not in CORRECTION_TEACHERS and model not in icp_fit.ROUTES
            gateway.route_prices(model, campaign.ROSTER_ROUTES[model], 1)
    finally:
        gateway.route_prices.cache_clear()
    assert seen == [(dict(ranked_campaign.ALL_ROUTES), [model], {}) for model in TEACHERS] and len(seen) == 6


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
