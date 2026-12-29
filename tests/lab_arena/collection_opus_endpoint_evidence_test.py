"""Prospective missing-tag evidence is narrow and bound to a signed exchange."""

from copy import deepcopy
from hashlib import sha256

import pytest
from cryptography.hazmat.primitives import hashes
from cryptography.hazmat.primitives.asymmetric import ec

from lab_arena import collection_sales_studies as studies, collection_sales_workflows as sales
from lab_arena import ranked_campaign as ranked
from lab_arena.collection_broker import prospective_opus_location
from lead_order_vault import vault
from lead_order_vault.envelope import RECEIPT_SCHEMA, canonical, compressed


@pytest.fixture
def exchange(monkeypatch):
    name, batch, model = "opus-confirm-1315", "pool-" + "1" * 64, ranked.OPUS_56
    _, prefix, count = studies.OPUS_COMPARISONS[name]
    monkeypatch.setitem(studies.STUDIES, name, dict(prefix=prefix, models=[model], batches={batch: count}))
    monkeypatch.setitem(studies.OPUS_RETENTION_BATCHES, batch, name)
    job = dict(batch_id=batch, model=model, mode="live", attempt=1, slot=1,
               job_id="run", miner_hotkey="miner")
    request = dict(model=model, provider=sales.policy(model), reasoning=sales.OPUS_MEDIUM,
                   usage={"include": True}, max_tokens=8192,
                   messages=[dict(role="user", content="Choose A.")])
    reply = dict(id="gen-test", model=model, provider="Google", usage={"cost": "0.003", "completion_tokens": 15},
                 choices=[dict(finish_reason="stop", message=dict(role="assistant", content="A"))],
                 openrouter_metadata=dict(attempt=1, requested=model, strategy="direct", is_byok=False,
                     summary="available=1, selected=Google",
                     endpoints=dict(total=9, available=[dict(selected=True, provider="Google",
                                                             model=ranked.REVISIONS[model])])))
    key = ec.generate_private_key(ec.SECP256K1())
    identity = dict(boot_id="boot", receipts=dict(public_key=compressed(key.public_key()).hex()))

    def signed(req=request, response=reply, changes=None):
        wire, raw = ranked.wire_bytes(req), ranked.wire_bytes(response)
        digest = lambda b: sha256(b).hexdigest()
        doc = dict(schema=RECEIPT_SCHEMA, boot_id="boot", provider="openrouter", method="POST",
                   host="openrouter.ai", path="/api/v1/chat/completions",
                   target_sha256=digest(b"/api/v1/chat/completions"), outcome="response",
                   response_status=200, standing_job="run", miner_hotkey="miner",
                   standing_request="eval-0", request_sha256=digest(wire), response_sha256=digest(raw),
                   generation_id="gen-test", **(vault._evaluation_response_binding(req["messages"], raw) or {}))
        doc.update(changes or {})
        signature = key.sign(canonical(doc), ec.ECDSA(hashes.SHA256())).hex()
        return wire, raw, dict(document=doc, signature=signature)

    def locate(req=request, response=reply, changes=None, assigned=job, turn="eval-0",
               cost=3000, reserve=5000, generation="gen-test"):
        wire, raw, proof = signed(req, response, changes)
        return prospective_opus_location(wire, raw, proof, identity, assigned, turn, cost, reserve, generation)

    return name, batch, job, request, reply, identity, signed, locate


def test_registered_exact_signed_response_location_status(exchange):
    _, _, _, _, reply, *_, locate = exchange
    assert locate() == "served_location_unverified"
    changed = deepcopy(reply)
    changed["openrouter_metadata"]["endpoints"]["available"][0]["tag"] = "google-vertex/global"
    assert locate(response=changed) == "served_tag_verified"


@pytest.mark.parametrize("change", [
    {"batch_id": "pool-" + "0" * 64}, {"mode": "pilot"}, {"attempt": 2},
    {"attempt": True}, {"slot": True}, {"slot": 1440}, {"model": "other"},
])
def test_rejects_foreign_or_invalid_job(exchange, change):
    _, _, job, *_, locate = exchange
    assert locate(assigned={**job, **change}) is None


def test_disabled_unregistered_and_historical_batches_stay_closed(exchange, monkeypatch):
    _, batch, job, *_, locate = exchange
    monkeypatch.delitem(studies.OPUS_RETENTION_BATCHES, batch)
    assert locate() is None
    monkeypatch.setitem(studies.OPUS_RETENTION_BATCHES, batch, "opus-confirm-1315")
    monkeypatch.delitem(studies.STUDIES, "opus-confirm-1315")
    assert locate() is None
    old = next(k for k, v in studies.OPUS_RETENTION_BATCHES.items() if v == "opus-decision-1252")
    assert locate(assigned={**job, "batch_id": old}) is None


@pytest.mark.parametrize("field,value", [
    ("tag", None), ("tag", ""), ("tag", False), ("tag", "google-vertex/us-east5"),
    ("provider", "Other"), ("model", "wrong-revision"), ("route", "other"),
])
def test_rejects_explicit_bad_selected_evidence(exchange, field, value):
    _, _, _, _, reply, *_, locate = exchange
    changed = deepcopy(reply)
    changed["openrouter_metadata"]["endpoints"]["available"][0][field] = value
    assert locate(response=changed) is None


@pytest.mark.parametrize("field,value", [
    ("attempt", None), ("attempt", False), ("attempt", 2), ("requested", "other"),
    ("is_byok", True), ("strategy", "fallback"), ("summary", "selected=Other"),
    ("used_fallback", True), ("route", "other"), ("attempts", []),
    ("attempts", [{"provider": "Other", "model": "other", "status": 200}]),
])
def test_rejects_contradictory_metadata(exchange, field, value):
    _, _, _, _, reply, *_, locate = exchange
    changed = deepcopy(reply)
    if field == "attempt" and value is None:
        del changed["openrouter_metadata"][field]
    else:
        changed["openrouter_metadata"][field] = value
    assert locate(response=changed) is None


def test_rejects_multiple_selected_and_conflicting_attempt_tag(exchange):
    _, _, _, _, reply, *_, locate = exchange
    changed = deepcopy(reply)
    available = changed["openrouter_metadata"]["endpoints"]["available"]
    available.append(dict(available[0]))
    assert locate(response=changed) is None
    changed = deepcopy(reply)
    changed["openrouter_metadata"]["attempts"] = [
        dict(provider="Google", model=ranked.OPUS_56, status=200, tag=None)]
    assert locate(response=changed) is None


def test_rejects_unbound_receipt_wire_and_bill(exchange):
    _, _, _, request, _, *_, locate = exchange
    for changes in ({"boot_id": "other"}, {"target_sha256": "0" * 64}, {"host": "other"},
                    {"standing_request": "eval-1"}, {"request_sha256": "0" * 64},
                    {"response_sha256": "0" * 64}, {"assistant_content_sha256": "wrong"}):
        assert locate(changes=changes) is None
    assert locate(turn="eval-1") is None
    assert locate(cost=None) is None and locate(cost=2999) is None and locate(reserve=2999) is None
    assert locate(generation="other") is None
    changed = deepcopy(request)
    changed["provider"]["allow_fallbacks"] = True
    assert locate(req=changed) is None
    changed = deepcopy(request)
    changed["reasoning"]["effort"] = "low"
    assert locate(req=changed) is None


def test_rejects_forged_signature(exchange):
    _, _, job, _, _, identity, signed, _ = exchange
    wire, raw, proof = signed()
    proof["signature"] = "00"
    assert prospective_opus_location(wire, raw, proof, identity, job, "eval-0", 3000, 5000, "gen-test") is None


@pytest.mark.parametrize("name", ["opus-escalation-1267-5", "opus-escalation-1267-7",
                                   "opus-escalation-1267-9", "opus-routing-1253-d1p1",
                                   "opus-routing-1253-d1p2", "opus-routing-1253-d2p1"])
def test_only_separately_registered_comparison_shapes(exchange, monkeypatch, name):
    _, batch, job, request, _, _, _, locate = exchange
    _, prefix, count = studies.OPUS_COMPARISONS[name]
    schema_request = dict(request,
        messages=[dict(role="system", content="Synthetic instruction."), *request["messages"]],
        response_format=dict(type="json_schema", json_schema=dict(
            name="sales_workflow", strict=True, schema={"type": "object"})))
    # The two message formats must not be interchangeable across registrations.
    assert locate(req=schema_request) is None
    monkeypatch.setitem(studies.STUDIES, name, dict(prefix=prefix, models=[ranked.OPUS_56],
                                                   batches={batch: count}))
    monkeypatch.setitem(studies.OPUS_RETENTION_BATCHES, batch, name)
    assert locate(assigned=job) is None
    assert locate(req=schema_request, assigned=job) == "served_location_unverified"


def test_retired_1252_keeps_strict_tag_requirement(exchange, monkeypatch):
    _, batch, job, _, reply, _, _, locate = exchange
    name = "opus-decision-1252"
    _, prefix, count = studies.OPUS_COMPARISONS[name]
    monkeypatch.setitem(studies.STUDIES, name, dict(prefix=prefix, models=[ranked.OPUS_56],
                                                   batches={batch: count}))
    monkeypatch.setitem(studies.OPUS_RETENTION_BATCHES, batch, name)
    assert locate(assigned=job) is None
    from lab_arena.collection_broker import _verified_opus_endpoint
    selected = reply["openrouter_metadata"]["endpoints"]["available"][0]
    assert not _verified_opus_endpoint(reply, selected, ranked.OPUS_56)


def test_consistent_optional_attempt_is_permitted(exchange):
    _, _, _, _, reply, *_, locate = exchange
    changed = deepcopy(reply)
    changed["openrouter_metadata"]["attempts"] = [
        dict(provider="Google", model=ranked.REVISIONS[ranked.OPUS_56], status=200)]
    assert locate(response=changed) == "served_location_unverified"


@pytest.mark.parametrize("tag", [None, "google-vertex/global"])
@pytest.mark.parametrize("conflict", ["strategy", "region", "location", "total", "attempt", "provider"])
def test_conflicts_rejected_for_tagged_and_untagged(exchange, tag, conflict):
    _, _, _, _, reply, *_, locate = exchange
    changed = deepcopy(reply)
    meta = changed["openrouter_metadata"]
    row = meta["endpoints"]["available"][0]
    if tag is not None:
        row["tag"] = tag
    if conflict == "strategy":
        meta["strategy"] = "fallback"
    elif conflict in ("region", "location"):
        row[conflict] = "us-east5"
    elif conflict == "total":
        meta["endpoints"]["total"] = 0
    elif conflict == "attempt":
        meta["attempts"] = [dict(provider="Google", model=ranked.OPUS_56, status=200, tag=None)]
    else:
        row["provider"] = "Other"
    assert locate(response=changed) is None


def test_edge_region_does_not_verify_served_location(exchange):
    _, _, _, _, reply, *_, locate = exchange
    changed = deepcopy(reply)
    changed["openrouter_metadata"]["region"] = "us-east5"
    assert locate(response=changed) == "served_location_unverified"


def test_signed_cut_is_not_eligible(exchange):
    _, _, _, _, reply, *_, locate = exchange
    changed = deepcopy(reply)
    changed["choices"][0]["finish_reason"] = "length"
    assert locate(response=changed) is None


@pytest.mark.parametrize("tag,conflict,accepted", [
    (None, None, True), ("google-vertex/global", None, True),
    (None, "strategy", False), ("google-vertex/global", "strategy", False),
    ("google-vertex/global", "region", False), (None, "cut", False),
])
def test_native_call_checks_signed_evidence_and_records_charge(
        exchange, monkeypatch, tmp_path, tag, conflict, accepted):
    from types import SimpleNamespace
    from lab_arena import collection_vault
    from lab_arena.broker import ProviderResponse
    from lab_arena.collection_broker import CollectionCallError
    from lab_arena.service import LocalObjectStore
    from tests.lab_arena.collection_provider_capture_before_receipt_test import Database, make_broker

    _, _, job, request, reply, identity, signed, _ = exchange
    changed = deepcopy(reply)
    meta = changed["openrouter_metadata"]
    if tag is not None:
        meta["endpoints"]["available"][0]["tag"] = tag
    if conflict == "strategy":
        meta["strategy"] = "fallback"
    elif conflict == "region":
        meta["endpoints"]["available"][0]["region"] = "us-east5"
    elif conflict == "cut":
        changed["choices"][0]["finish_reason"] = "length"
    wire, raw, proof = signed(request, changed)
    events, exchanges = [], []
    db = Database(events=events)
    meter = make_broker(db, events=events, objects=LocalObjectStore(tmp_path))
    meter.job.update(job)
    model = ranked.OPUS_56
    meter.routes, meter.versions = {model: "google-vertex/global"}, {model: ranked.REVISIONS[model]}
    meter.pricing["endpoint_providers"] = {model: "Google"}
    meter.intake = SimpleNamespace(credential=lambda *_: "lov1.fixture")
    meter.record_exchange = lambda *args, **kwargs: exchanges.append(args)

    def transport(scoped):
        def send(**kwargs):
            assert kwargs["body"] == wire
            scoped.receipt = proof
            events.append("post")
            return ProviderResponse(200, {}, raw)
        return SimpleNamespace(send=send)

    def rpc(method, params):
        if method != "collection_record_vault_call_v1":
            return db.rpc(method, params)
        assert params["p_receipt"] == proof and params["p_cost"] == 3000
        events.append("receipt")
        return {"status": "recorded"}

    meter.database = SimpleNamespace(rpc=rpc)
    monkeypatch.setattr(collection_vault, "client", lambda: SimpleNamespace(_identity=identity))
    monkeypatch.setattr(collection_vault, "VaultTransport", transport)
    def call():
        return meter._call("eval-0", "openrouter", "https://openrouter.ai/api/v1/chat/completions",
                           wire, 5000, model=model)
    if accepted:
        assert call()["id"] == "gen-test"
        assert len(exchanges) == 1 and events == ["reserve", "post", "receipt", "usage"]
    else:
        with pytest.raises(CollectionCallError, match="assigned model revision"):
            call()
        assert not exchanges and events == ["reserve", "post", "receipt"]


def test_native_finish_and_attempt_number_conflicts_are_closed(exchange):
    _, _, _, _, reply, *_, locate = exchange
    changed = deepcopy(reply)
    changed["choices"][0]["native_finish_reason"] = "max_tokens"
    assert locate(response=changed) is None
    changed = deepcopy(reply)
    changed["openrouter_metadata"]["attempts"] = [
        dict(provider="Google", model=ranked.OPUS_56, status=200, attempt=2)]
    assert locate(response=changed) is None
