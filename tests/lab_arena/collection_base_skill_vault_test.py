from types import SimpleNamespace

import pytest

from lab_arena import broker, collection_base_skills, collection_vault, ranked_campaign
from lead_order_vault import envelope


def _document(roster, *, request_hash=None, route=None, tokens=None):
    model = roster.MODEL
    return {
        "namespace": "evaluation",
        "purpose": "evaluation_chat_v1",
        "job": "base-skill-job",
        "lease": "base-skill-lease",
        "request": "eval-0",
        "boot": "base-skill-boot",
        "envelope_hash": "sha256:" + "1" * 64,
        "hotkey": "base-skill-hotkey",
        "request_hash": request_hash or roster.hashes[0],
        "model": model,
        "route": route or roster.ROUTES[model],
        "limits": ranked_campaign.max_price(model),
        "tokens": roster.MAX_TOKENS if tokens is None else tokens,
        "wire_bytes": 100,
        "response_schema_sha256": "sha256:" + roster.schema_hash,
        "initial_messages_sha256": "sha256:" + "2" * 64,
        "assistant_history": [],
    }


def _consume(monkeypatch, document, calls, prices_seen=None):
    token = "base-skill-vault-token" * 4
    monkeypatch.setenv("LAB_ARENA_STANDING_VAULT", "1")
    monkeypatch.setenv("LEAD_ORDER_VAULT_CALLER_TOKEN", token)
    def evaluation_price(*args, **kwargs):
        assert kwargs.get("scorecard") is True
        if prices_seen is not None:
            prices_seen.append((args, kwargs))
        return dict.fromkeys(broker.PRICED_COMPONENTS, "0")

    monkeypatch.setattr(collection_vault, "route_prices", evaluation_price)

    def rpc(name, params):
        calls.append((name, params))
        return {
            "authorized": True,
            "request_hash": params["p_hash"],
            "boot": params["p_boot"],
        }

    db = SimpleNamespace(rpc=rpc)
    caller = envelope.reservation_mac(token.encode(), document)
    return collection_vault.consume(db, document, caller)


@pytest.mark.parametrize("roster", collection_base_skills.ROSTERS)
def test_native_base_skill_roster_uses_exact_slot_and_signed_batch(monkeypatch, roster):
    document = _document(roster)
    calls = []

    result = _consume(monkeypatch, document, calls)

    assert result["authorized"] is True
    assert calls[0][0] == "collection_consume_evaluation_request_v1"
    assert calls[0][1]["p_batch"] == roster.batch_id()
    assert calls[0][1]["p_scenario"] == roster.scenario_for(0)
    assert calls[0][1]["p_hash"] == roster.hashes[0]


def test_native_base_skill_rejects_mutated_route_or_options_before_database(monkeypatch):
    roster = collection_base_skills.QUALIFICATION
    calls = []

    with pytest.raises(ValueError, match="invalid_evaluation_policy"):
        _consume(monkeypatch, _document(roster, route="provider/not-the-frozen-route"), calls)
    assert calls == []

    with pytest.raises(ValueError, match="invalid_evaluation_policy"):
        _consume(monkeypatch, _document(roster, tokens=4095), calls)
    assert calls == []


def test_native_base_skill_requires_the_pinned_schema_and_wire(monkeypatch):
    roster = collection_base_skills.WORKFLOW
    calls = []
    document = _document(roster)
    document["response_schema_sha256"] = "sha256:" + "0" * 64

    with pytest.raises(ValueError):
        _consume(monkeypatch, document, calls)
    assert calls == []


def test_native_base_skill_rejects_nonempty_history_on_single_turn(monkeypatch):
    roster = collection_base_skills.QUALIFICATION
    document = _document(roster)
    document["assistant_history"] = ["answer from an earlier turn"]
    calls = []

    with pytest.raises(ValueError, match="invalid_evaluation_wire"):
        _consume(monkeypatch, document, calls)
    assert calls == []


def test_native_base_skill_same_schema_does_not_widen_to_an_unpinned_wire(monkeypatch):
    # Qualification deliberately shares the historical GTM schema. A schema match
    # without this roster's exact request digest must still receive no reservation.
    roster = collection_base_skills.QUALIFICATION
    document = _document(roster, request_hash="0" * 64)
    calls = []

    with pytest.raises(ValueError):
        _consume(monkeypatch, document, calls)
    assert calls == []


@pytest.mark.parametrize("roster", [r for r in collection_base_skills.ROSTERS if r.slot_schemas])
def test_each_workflow_wire_requires_its_own_schema(monkeypatch, roster):
    calls = []
    doc = _document(roster, request_hash=roster.hashes[1])
    # The additions blocks deliberately reuse one schema across all their slots.
    if roster.schema_for(1) == roster.schema_for(0):
        doc["response_schema_sha256"] = "sha256:" + "0" * 64
    assert doc["response_schema_sha256"] != "sha256:" + roster.schema_for(1)
    with pytest.raises(ValueError, match="invalid_evaluation_policy"):
        _consume(monkeypatch, doc, calls)
    assert not calls
    doc["response_schema_sha256"] = "sha256:" + roster.schema_for(1)
    assert _consume(monkeypatch, doc, calls)["authorized"] is True
    assert calls[0][1]["p_scenario"] == roster.scenario_for(1)

def test_mini_output_allowance_bound_to_frozen_wire(monkeypatch):
    calls = []
    long_arm = next(r for r in collection_base_skills.MINI_REASONING_ROSTERS if r.arm == "A136")
    short_arm = collection_base_skills.BUDGET_ROSTERS[0]
    for roster, ceiling in ((long_arm, 16384), (long_arm, 32769), (short_arm, 32768)):
        with pytest.raises(ValueError):
            _consume(monkeypatch, _document(roster, tokens=ceiling), calls)
    assert calls == []


def test_mini_repair_allowance_requires_the_exact_registered_request(monkeypatch):
    for roster in collection_base_skills.MINI_REPAIR_ROSTERS:
        calls = []
        assert _consume(monkeypatch, _document(roster), calls)["authorized"] is True
        assert calls[0][1]["p_scenario"] == roster.scenario_for(0)
        calls.clear()
        for bad in (dict(tokens=16384), dict(tokens=32769), dict(route="primeintellect/fp4"),
                    dict(request_hash="e" * 64)):
            with pytest.raises(ValueError):
                _consume(monkeypatch, _document(roster, **bad), calls)
        assert calls == []


def test_mini_scorecard_catalog_is_distinct_from_measurement(monkeypatch):
    from lab_arena import collection_prices
    from lead_order_vault import icp_fit

    mini = ranked_campaign.MINI
    tag = icp_fit.ROUTES[mini]
    assert tag == ranked_campaign.ALL_ROUTES[mini]
    seen = []

    def price(routes, **kwargs):
        seen.append(routes)
        return {"models": {mini: {}}}

    monkeypatch.setattr(collection_vault, "endpoint_prices", price)
    lookup = collection_vault.route_prices.__wrapped__
    lookup(mini, tag, 1)
    lookup(mini, tag, 1, scorecard=True)
    assert seen[0] == icp_fit.ROUTES and seen[1] in ranked_campaign.EVALUATION_ROUTE_SETS
    monkeypatch.setattr(collection_vault, "endpoint_prices", collection_prices.endpoint_prices)
    monkeypatch.setattr(collection_prices, "_true_zdr_routes", lambda *_: {})
    monkeypatch.setattr(collection_prices, "_pinned_endpoint", lambda *_, **__: {"supported_parameters": []})
    with pytest.raises(collection_prices.CatalogError, match="structured output"):
        lookup(mini, tag, 1, scorecard=True)


@pytest.mark.parametrize("roster", collection_base_skills.ASTRA_ROSTERS)
def test_astra_scorecard_wire_selects_only_its_frozen_retention_roster(monkeypatch, roster):
    calls = []
    prices_seen = []
    _consume(monkeypatch, _document(roster), calls, prices_seen)
    assert calls[0][0] == "collection_consume_evaluation_request_v1"
    assert len(prices_seen) == 1
    args, kwargs = prices_seen[0]
    assert args[:2] == (roster.MODEL, roster.ROUTES[roster.MODEL]) and type(args[2]) is int
    assert kwargs == {"standing": False, "scorecard": True, "roster": roster.ID}
    with pytest.raises(ValueError, match="invalid_evaluation_wire"):
        _consume(monkeypatch, dict(_document(roster), wire_bytes=272000 - 16), calls, prices_seen)
    assert len(calls) == len(prices_seen) == 1


@pytest.mark.parametrize("roster", [
    t for cohort in (collection_base_skills.FIELD_ROSTERS, collection_base_skills.JOURNEY_ROSTERS,
                     collection_base_skills.APPROVAL_ROSTERS, collection_base_skills.INTELLECT_ROSTERS,
                     collection_base_skills.GLIMMER_ROSTERS, collection_base_skills.GLIMMER_TASK_ROSTERS,
                     collection_base_skills.FLASH5_ROSTERS, collection_base_skills.INTELLECT_I15_ROSTERS,
                     collection_base_skills.NANO5_ROSTERS)
    for t in cohort if t.arm in ("A134", "A140", "A326", "A327", "A328", "A329")
])
def test_extended_workflow_budget_requires_the_exact_wire(monkeypatch, roster):
    calls = []
    for i in (0, 2, roster.COUNT - 1):
        doc = _document(roster, request_hash=roster.hashes[i])
        assert _consume(monkeypatch, doc, calls)["authorized"] is True
        assert calls[-1][1]["p_scenario"] == roster.scenario_for(i)
    calls.clear()
    for bad in (dict(tokens=16384), dict(tokens=32769), dict(route="other/provider"),
                dict(request_hash="e" * 64), dict(model=ranked_campaign.INTELLECT_4 + ":free"),
                dict(limits={"prompt": 0.1, "completion": 0.5, "request": 0})):
        with pytest.raises(ValueError):
            _consume(monkeypatch, dict(_document(roster), **bad), calls)
    assert calls == []


@pytest.mark.parametrize("roster", collection_base_skills.SALES_PANEL_ROSTERS + collection_base_skills.SALES_REVISED_ROSTERS + collection_base_skills.SALES_COUNTED_ROSTERS + collection_base_skills.SALES_COMPLETE_ROSTERS + collection_base_skills.SALES_PRIMARY_ROSTERS)
def test_sales_panel_prices_only_an_exact_short_control(monkeypatch, roster):
    calls, seen = [], []
    n = (6144 - broker.REQUEST_TOKEN_OVERHEAD) // broker.TOKENS_PER_CHAR_BOUND
    _consume(monkeypatch, dict(_document(roster), wire_bytes=n), calls, seen)
    assert len(seen) == len(calls) == 1
    assert seen[0][1] == {"standing": False, "scorecard": True, "roster": roster.ID}
    with pytest.raises(ValueError, match="invalid_evaluation_wire"):
        _consume(monkeypatch, dict(_document(roster), wire_bytes=n + 1), calls, seen)
    assert len(seen) == len(calls) == 1


def test_added_skills_require_the_frozen_default_mini_roster(tmp_path, monkeypatch):
    """A private file is not authority to change the route, length or per-block cost."""
    import hashlib
    import json
    from dataclasses import replace

    def digest(i):
        return hashlib.sha256(str(i).encode()).hexdigest()

    skills = collection_base_skills
    path = tmp_path / "rosters.json"
    caps = (5248, 5244, 5244, 5245, 5243, 5249, 5134, 5138, 5138, 5145, 5138, 5146)
    assert skills.addition_rosters(path, ()) == ()
    rows = []
    for i, cap in enumerate(caps):
        prefix = ("AW" if i < 6 else "AR") + f"{i % 6:02d}"
        rows.append(dict(ID=f"base-skills-additions-{prefix.lower()}-a134", prefix=prefix, arm="A134",
                         lane="additions_fit" if i < 6 else "additions_handoff", model=ranked_campaign.MINI,
                         tokens=32768, cap=cap, block=digest(-i-1), schemas=[digest(i+120)]*10,
                         hashes=[digest(i*10+j) for j in range(10)]))

    def publish(values):
        raw = ranked_campaign.wire_bytes(values)
        path.write_bytes(raw)
        path.chmod(0o600)
        monkeypatch.setattr(skills, "ADDITION_PIN", hashlib.sha256(raw).hexdigest())

    publish(rows)
    # Exclude the installed copy only from this synthetic fixture. Preserve the collision check.
    others = tuple(r for r in skills.ROSTERS if r not in skills.ADDITION_ROSTERS)
    batch = skills.addition_rosters(path, others)
    assert len(batch) == 12
    assert skills.addition_rosters(path, batch) == ()
    path.chmod(0o644)
    assert skills.addition_rosters(path, ()) == ()
    for change in ({"arm": "A135"}, {"tokens": 8192}, {"cap": 5249}, {"lane": "contrast"},
                   {"block": rows[1]["block"]}, {"hashes": rows[2]["hashes"]}, {"schemas": []}):
        publish([dict(rows[0], **change)] + rows[1:])
        assert skills.addition_rosters(path, ()) == ()

    monkeypatch.setattr(skills, "ADDITION_ROSTERS", batch)
    monkeypatch.setattr(skills, "ROSTERS", batch)
    for i, roster in enumerate(batch):
        assert roster.CAP_MICROUSD == caps[i] and roster.manifest()["arms"][0]["reasoning"] == "default"
        assert not roster._matches_reasoning({"reasoning": {"enabled": False}})
        calls = []
        assert _consume(monkeypatch, _document(roster), calls)["authorized"]
        assert len(calls) == 1 and calls[0][1]["p_batch"] == roster.batch_id()
        expected = dict(fit=["p"], misleading=[]) if i < 6 else dict(actions=["p skip"], corrections=[])
        reply = dict(choices=[dict(finish_reason="stop", message=dict(role="assistant", content=json.dumps(expected)))])
        assert roster.parse(reply) == expected
        reply["choices"][0]["message"]["content"] = '{"unrelated":[]}'
        with pytest.raises(ValueError):
            roster.parse(reply)
    fake = replace(batch[0], ID="not-in-the-roster")
    monkeypatch.setattr(skills, "ROSTERS", (fake,))
    calls = []
    with pytest.raises(ValueError):
        _consume(monkeypatch, _document(fake), calls)
    assert not calls


@pytest.mark.parametrize("model,route,named", [
    (ranked_campaign.ASTRA, "openai", True), (ranked_campaign.SOL, "openai", True),
    (ranked_campaign.OPUS_56, "google-vertex/global", True), (ranked_campaign.FABLE, "google-vertex/global", True),
    (ranked_campaign.LUNA, "azure", False)])
def test_sales_wire_selects_the_retention_roster_from_its_registered_batch(monkeypatch, model, route, named):
    from lab_arena import collection_sales_workflows

    roster = SimpleNamespace(MODEL=model, hashes=["3" * 64], ROUTES={model: route}, MAX_TOKENS=8192, schema_hash="4" * 64)
    owned = {"scenario_id": "Sales1000w1d1-s1", "batch_id": "pool-" + "5" * 64}
    monkeypatch.setattr(collection_sales_workflows, "gateway_claim", lambda document: owned)
    document, calls, seen = dict(_document(roster), roster="caller-label"), [], []
    with pytest.raises(ValueError, match="standing_vault_invalid"):
        _consume(monkeypatch, document, calls, seen)
    assert not seen and not calls

    result = _consume(monkeypatch, _document(roster), calls, seen)
    assert result["authorized"] is True and calls[0][1]["p_batch"] == owned["batch_id"]
    assert [kwargs.get("roster") for _, kwargs in seen] == [owned["batch_id"] if named else None]
