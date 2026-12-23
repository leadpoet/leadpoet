from hashlib import sha256
import json
from types import SimpleNamespace
from unittest.mock import Mock
from urllib.parse import urlsplit

import pytest

from lab_arena import broker, collection_scorecard as scorecard, collection_vault as gateway, ranked_campaign
from lead_order_vault import envelope
from lead_order_vault.vault import EVALUATION_NAMESPACE, EVALUATION_PURPOSE, Vault, VaultError


def _body(item_count=3):
    return scorecard.request_for({
        "instruction": "Return only the requested object.",
        "input": {"scorecard": {"rules": [f"Q{i + 1}. rule" for i in range(item_count)]}},
    })


def _authorize(monkeypatch, body, request_index, calls):
    wire = ranked_campaign.wire_bytes(body)
    model = scorecard.MODEL
    token = "fixture-token" * 4
    monkeypatch.setenv("LAB_ARENA_STANDING_VAULT", "1")
    monkeypatch.setenv("LEAD_ORDER_VAULT_CALLER_TOKEN", token)
    monkeypatch.setattr(scorecard, "request_index", lambda: request_index)
    monkeypatch.setattr(gateway, "route_prices", lambda *a, **k: dict.fromkeys(broker.PRICED_COMPONENTS, "0"))

    def native(name, params):
        calls.append((name, params.get("p_batch"), params["p_scenario"], params["p_route"]))
        return {"authorized": True, "request_hash": params["p_hash"], "boot": params["p_boot"]}

    db = SimpleNamespace(rpc=Mock(side_effect=native))
    vault = Vault.__new__(Vault)
    vault.boot_id = "boot-1"
    scope = dict(namespace=EVALUATION_NAMESPACE, purpose=EVALUATION_PURPOSE, job="job-1", lease="lease-1",
                 request="eval-0")
    vault._standing_decision = lambda document: gateway.consume(
        db, document, envelope.reservation_mac(token.encode(), document)
    )
    return Vault._authorize_standing(vault, scope, "POST", urlsplit("/api/v1/chat/completions"),
                                     wire, "sealed", SimpleNamespace(provider="openrouter", miner_hotkey="miner"))


def test_scorecard_manifest_round_trips_through_experiment_loader():
    from lab_arena.collection_experiment import load_experiment

    raw = json.loads(json.dumps(scorecard.manifest()))
    spec = scorecard.load(raw)
    assert spec.batch_id == scorecard.batch_id()
    assert load_experiment(raw, "").batch_id == spec.batch_id
    assert len(spec.slots) == scorecard.COUNT


def test_astra_scorecard_pricing_is_bound_to_the_matched_roster(monkeypatch):
    from lab_arena import collection_base_skills, collection_private_evaluation

    roster = collection_base_skills.ASTRA_ROSTERS[0]
    monkeypatch.setattr(scorecard, "roster_for", lambda batch: roster)
    monkeypatch.setattr(type(roster), "installed", lambda self, inputs: [])
    monkeypatch.setattr(collection_private_evaluation, "run_private_evaluation",
                        lambda *args, **kwargs: args[5])
    pricing = lambda model, *, roster=None: (model, roster)
    bound = scorecard.run(SimpleNamespace(batch_id=roster.batch_id()), object(), None, None, None, None,
                          pricing, None, None)
    assert bound(ranked_campaign.ASTRA) == (ranked_campaign.ASTRA, roster.ID)


def test_qualification_is_bound_to_its_own_roster_and_schema(monkeypatch):
    from lab_arena import collection_qualification as sec
    from lab_arena.collection_experiment import load_experiment
    from scripts import collection_scorecard as planner

    raw = sec.manifest()
    spec = load_experiment(raw, "")
    assert spec.batch_id == "pool-7b62bb0bad4f3963ca8c75bda46d27476010582c84374d8b6fdda78edbe669b4"
    assert scorecard.roster_for(spec.batch_id) is sec
    assert len(spec.slots) == len(sec.request_index()) == 800
    windows = list(planner.windows(sec.COUNT))
    assert windows[0] == (0, 2) and windows[-1] == (782, 800)
    assert sum(planner.plan(spec, lo)["selected_slots"] for lo, _ in windows) == 800
    assert not set(sec.slot_hashes()).intersection(scorecard.slot_hashes())
    with pytest.raises(ValueError, match="frozen"):
        load_experiment(dict(raw, id=scorecard.ID), "")
    with pytest.raises(ValueError, match="frozen"):
        load_experiment(dict(raw, protocol_sha256=scorecard.manifest()["protocol_sha256"]), "")

    body = sec.request_for({"instruction": "Use only the records.", "input": {"policy": [], "records": []}})
    wire = ranked_campaign.digest(body)
    schema = ranked_campaign.digest(body["response_format"])
    assert schema not in scorecard.RESPONSE_SCHEMA_HASHES
    assert body["provider"]["zdr"] and body["provider"]["only"] == ["google-vertex/global"]
    calls = []
    with pytest.raises(VaultError):
        _authorize(monkeypatch, body, {(sec.MODEL, wire): ("SC-s1", schema)}, calls)
    assert not calls
    monkeypatch.setattr(sec, "request_index", lambda: {(sec.MODEL, wire): ("SEC-s1", schema)})
    assert _authorize(monkeypatch, body, {}, calls) is False
    assert calls == [("collection_consume_evaluation_request_v1", spec.batch_id, "SEC-s1", sec.ROUTES[sec.MODEL])]


def test_broker_rejects_a_request_from_another_scorecard_slot(monkeypatch):
    from lab_arena.collection_broker import CollectionBroker, CollectionCallError

    body = _body()
    wire_hash = sha256(ranked_campaign.wire_bytes(body)).hexdigest()
    monkeypatch.setattr(scorecard, "slot_hashes", lambda: (wire_hash, "0" * 64))
    client = CollectionBroker.__new__(CollectionBroker)
    client.job = {"batch_id": scorecard.batch_id(), "slot": 0, "mode": "live",
                  "budget_microusd": scorecard.CAP_MICROUSD, "model": scorecard.MODEL}
    client.routes = dict(scorecard.ROUTES)
    client.pricing = {}
    monkeypatch.setattr(broker, "max_openrouter_cost_microusd", lambda *a, **k: 10_000)
    sent = []
    client._call = lambda *args, **kwargs: sent.append((args[0], kwargs.get("timeout", 120))) or {"ok": True}
    assert client.scorecard_decision(body) == {"ok": True}
    client.job = dict(client.job, slot=1)
    with pytest.raises(CollectionCallError, match="scorecard lease"):
        client.scorecard_decision(body)
    assert sent == [("eval-0", 600)]  # One window includes the shared vault wait. Never resend.


def test_vault_binds_scorecard_schema_to_the_frozen_wire(monkeypatch):
    body = _body(3)
    wire_hash = sha256(ranked_campaign.wire_bytes(body)).hexdigest()
    schema = ranked_campaign.digest(body["response_format"])
    calls = []
    assert _authorize(monkeypatch, body, {(scorecard.MODEL, wire_hash): ("SC-s1", schema)}, calls) is False
    assert calls == [("collection_consume_evaluation_request_v1", scorecard.batch_id(), "SC-s1", scorecard.ROUTES[scorecard.MODEL])]

    other = _body(4)
    other_hash = sha256(ranked_campaign.wire_bytes(other)).hexdigest()
    calls.clear()
    with pytest.raises(VaultError):
        _authorize(monkeypatch, other, {(scorecard.MODEL, other_hash): ("SC-s1", schema)}, calls)
    assert calls == []


def test_production_stage_requires_frozen_watcher_identity(tmp_path, monkeypatch):
    from pathlib import Path
    from lab_arena import collection_qualification
    from scripts.collection_scorecard import cli

    root = tmp_path / "collection"
    monkeypatch.setattr("scripts.collection_scorecard._COLLECTION", root)
    offers = root / "pilot/paid/offers"
    offers.mkdir(parents=True)
    watcher = root / "watch-runner"
    roster = collection_qualification
    monkeypatch.setattr(roster, "installed", lambda inputs: None)

    def stage(directory):
        return cli(["stage", "--batch", roster.batch_id(), "--directory", str(directory),
                    "--inputs", str(tmp_path)], roster=roster)

    # A separate build directory has no production watcher.
    local = tmp_path / "offline"
    local.mkdir()
    assert stage(local) == 0
    filename = roster.batch_id() + ".json"
    with pytest.raises(ValueError, match="watch-runner"):
        stage(offers)
    assert not (offers / filename).exists()
    # A stale watcher cannot inherit the pilot's newer imports.
    module = watcher / "lab_arena"
    module.mkdir(parents=True)
    (module / "__init__.py").touch()
    reader = module / "collection_experiment.py"
    reader.write_text("def load_experiment(raw, prompt): raise ValueError('unknown roster')\n")
    monkeypatch.setenv("PYTHONPATH", str(Path(__file__).resolve().parents[2]))
    with pytest.raises(ValueError, match="watch-runner"):
        stage(offers)
    assert not (offers / filename).exists()
    reader.write_text("def load_experiment(raw, prompt): return type('Batch', (), {'batch_id':'different'})\n")
    with pytest.raises(ValueError, match="watch-runner"):
        stage(offers)
    assert not (offers / filename).exists()
    reader.write_text(
        "from types import SimpleNamespace\n"
        f"def load_experiment(raw, prompt): return SimpleNamespace(batch_id={roster.batch_id()!r})\n"
    )
    assert stage(offers) == 0
    assert (offers / filename).read_bytes() == (local / filename).read_bytes()
