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
        "limits": ranked_campaign.provider_policy(model)["max_price"],
        "tokens": roster.MAX_TOKENS if tokens is None else tokens,
        "wire_bytes": 100,
        "response_schema_sha256": "sha256:" + roster.schema_hash,
        "initial_messages_sha256": "sha256:" + "2" * 64,
        "assistant_history": [],
    }


def _consume(monkeypatch, document, calls):
    token = "base-skill-vault-token" * 4
    monkeypatch.setenv("LAB_ARENA_STANDING_VAULT", "1")
    monkeypatch.setenv("LEAD_ORDER_VAULT_CALLER_TOKEN", token)
    monkeypatch.setattr(
        collection_vault,
        "route_prices",
        lambda *args, **kwargs: dict.fromkeys(broker.PRICED_COMPONENTS, "0"),
    )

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


@pytest.mark.parametrize("roster", collection_base_skills.ADMITTED_ROSTERS)
def test_native_base_skill_roster_uses_exact_slot_and_signed_batch(monkeypatch, roster):
    document = _document(roster)
    calls = []

    result = _consume(monkeypatch, document, calls)

    assert result["authorized"] is True
    assert calls[0][0] == "collection_consume_evaluation_request_v1"
    assert calls[0][1]["p_batch"] == roster.batch_id()
    assert calls[0][1]["p_scenario"] == roster.scenario_for(0)
    assert calls[0][1]["p_hash"] == roster.hashes[0]


@pytest.mark.parametrize("closed", collection_base_skills.CLOSED_ROSTERS)
def test_closed_fragment_wire_resolves_only_to_its_retry_batch(monkeypatch, closed):
    # MF and MR share wires. The vault names only the MR batch, and the database binds
    # a consume to the leased job's own batch, so an MF lease cannot be paid.
    retry, = [r for r in collection_base_skills.FRAGMENT_RETRY_ROSTERS if r.hashes == closed.hashes]
    assert retry.batch_id() != closed.batch_id()
    calls = []
    result = _consume(monkeypatch, _document(closed), calls)
    assert result["authorized"] is True
    assert calls[0][1]["p_batch"] == retry.batch_id()
    assert calls[0][1]["p_scenario"] == retry.scenario_for(0)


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
    assert roster.schema_for(1) != roster.schema_for(0)
    with pytest.raises(ValueError, match="invalid_evaluation_policy"):
        _consume(monkeypatch, doc, calls)
    assert not calls
    doc["response_schema_sha256"] = "sha256:" + roster.schema_for(1)
    assert _consume(monkeypatch, doc, calls)["authorized"] is True
    assert calls[0][1]["p_scenario"] == roster.scenario_for(1)
