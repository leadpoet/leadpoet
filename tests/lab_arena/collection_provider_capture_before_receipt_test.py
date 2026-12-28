"""Provider replies survive a transient billing-ledger write failure."""

import base64
import hashlib
import json
from types import SimpleNamespace

import pytest

from lab_arena.collection_journal import WorkflowJournal
from lab_arena.contracts import ArenaContractError
from lab_arena.service import LocalObjectStore
from lab_arena.broker import ProviderResponse, ProviderTransportError
from lab_arena.collection_broker import CollectionBroker, CollectionCallError, RawCaptureError, VERSIONS
from lab_arena.collection_intake import GENERATOR_ROUTES
from lab_arena.collection_judge import QUALIFICATION_JUDGES
from lab_arena.collection_generation import encoded
from tests.lab_arena.collection_trajectory_export_test import examples


MODEL = "moonshotai/kimi-k3.1-pro"
PROVIDER = "DeepInfra"


class Credentials:
    def credential(self, job_id, lease, provider):
        assert (job_id, lease, provider) == ("run", "lease", "openrouter")
        return "test-key"


class Database:
    def __init__(self, *, fail_receipt=False, events=None):
        self.fail_receipt = fail_receipt
        self.events = events if events is not None else []

    def rpc(self, name, params):
        if name == "collection_reserve_call_v1":
            self.reservation = params
            self.events.append("reserve")
            return {"status": "reserved"}
        if name == "collection_record_call_v1":
            self.events.append("receipt")
            self.receipt = params
            if self.fail_receipt:
                raise RuntimeError("simulated receipt database outage")
            return {"status": "recorded"}
        if name == "collection_record_call_usage_v1":
            self.events.append("usage")
            assert params["p_completion_tokens"] == 15
            assert params["p_reasoning_tokens"] is None
            return {"status": "recorded"}
        raise AssertionError(name)


class Transport:
    def __init__(self, response):
        self.response = response

    def send(self, **kwargs):
        assert kwargs["method"] == "POST"
        assert kwargs["url"] == "https://openrouter.ai/api/v1/chat/completions"
        return self.response


def response():
    body = {
        "id": "gen-exact-capture-test",
        "model": MODEL,
        "provider": PROVIDER,
        "openrouter_metadata": {
            "endpoints": {
                "available": [
                    {
                        "selected": True,
                        "model": VERSIONS[MODEL],
                        "provider": PROVIDER,
                    }
                ]
            }
        },
        "usage": {"cost": "0.003183", "completion_tokens": 15},
        "choices": [
            {
                "finish_reason": "stop",
                "message": {
                    "role": "assistant",
                    "content": "A bounded verifier result.",
                    "reasoning": "Check the cited evidence before choosing.",
                },
            }
        ],
    }
    return ProviderResponse(200, {"content-type": "application/json"}, encoded(body))


def make_broker(database, *, events, objects=None):
    routes = {model: route.tag for model, route in GENERATOR_ROUTES.items()}
    routes.update({model: route.route for model, route in QUALIFICATION_JUDGES.items()})
    return CollectionBroker(
        Credentials(),
        database,
        Transport(response()),
        {
            "job_id": "run",
            "batch_id": "pool-" + "a" * 64,
            "lease_token": "lease",
            "mode": "live",
            "model": MODEL,
        },
        {
            "endpoint_providers": {MODEL: PROVIDER},
            "data_collection": "deny",
            "zdr": True,
        },
        routes=routes,
        objects=objects,
    )


def call(broker, request_id="generate-2"):
    return broker._call(
        request_id,
        "openrouter",
        "https://openrouter.ai/api/v1/chat/completions",
        encoded(
            {
                "model": MODEL,
                "messages": [{"role": "user", "content": "Check the evidence."}],
                "tools": [],
                "max_tokens": 512,
            }
        ),
        20_000,
        model=MODEL,
    )


def test_valid_provider_response_is_durable_before_billing_write_fails():
    events = []
    db = Database(fail_receipt=True, events=events)
    saved = []

    def capture(*args, **kwargs):
        events.append("capture")
        saved.append((args, kwargs))

    broker = make_broker(db, events=events)
    broker.record_exchange = capture

    with pytest.raises(RuntimeError, match="simulated receipt database outage"):
        call(broker)

    assert events == ["reserve", "capture", "receipt"]
    assert len(saved) == 1
    assert saved[0][0][0] == "generate-2"
    assert saved[0][0][3] == 200
    assert json.loads(saved[0][0][7])["id"] == "gen-exact-capture-test"


@pytest.mark.parametrize("wrapped", [False, True])
@pytest.mark.parametrize(("request_id", "unpriced"), [
    ("generate-2", False), ("generate-research-0", False), ("generate-2", True),
])
def test_vault_signature_survives_receipt_outage_without_entering_transcript(
    monkeypatch, tmp_path, wrapped, request_id, unpriced
):
    import re
    from lab_arena import collection_vault
    from lab_arena.collection_generation import GenerationCapture
    from lab_arena.collection_workflow import read_artifact
    from lab_arena.lead_orders.vault_client import VaultResponse

    objects = LocalObjectStore(tmp_path)
    events = []
    db = Database(events=events)
    meter = make_broker(db, events=events, objects=objects)
    job = meter.job
    journal = WorkflowJournal(objects, job["batch_id"], job["job_id"])
    capture = GenerationCapture(job["job_id"], SimpleNamespace(KEYS=re.compile(r"(?!)")), journal.save)
    if request_id == "generate-2":
        meter.record_exchange = capture.exchange
    meter.intake = SimpleNamespace(credential=lambda *_: "lov1.fixture")
    reply = response()
    if unpriced:
        document = json.loads(reply.body)
        del document["usage"]["cost"]
        reply = ProviderResponse(200, {}, encoded(document))
    signed = {"signature": "fixture-signature", "document": {
        "outcome": "response", "standing_job": "run", "standing_request": request_id,
        "provider": "openrouter", "response_status": 200,
        "response_sha256": hashlib.sha256(reply.body).hexdigest(),
    }}

    def transport(scoped):
        def send(**kwargs):
            if kwargs["method"] == "GET":
                events.append("readback")
                pending = journal.read_interrupted_call(request_id, db.reservation["p_hash"])
                assert pending["vault_receipt"] == signed and pending["outcome"] == "unverified_response"
                assert base64.b64decode(pending["body_b64"]) == reply.body
                assert "lov1.fixture" not in json.dumps(pending)
                data = {"id": "gen-exact-capture-test", "total_cost": "0.003183"}
                return ProviderResponse(200, {}, encoded({"data": data}))
            signed["document"]["request_sha256"] = hashlib.sha256(kwargs["body"]).hexdigest()
            scoped.receipt = signed
            events.append("post")
            if wrapped:
                return reply  # A transport wrapper can expose just the provider fields.
            return VaultResponse(status=200, headers={}, body=reply.body, vault_receipt=signed)
        return SimpleNamespace(send=send)

    def rpc(name, params):
        if name == "collection_reserve_call_v1":
            return db.rpc(name, params)
        assert name == "collection_record_vault_call_v1" and params["p_receipt"] == signed
        assert params["p_cost"] == 3183
        events.append("receipt")
        raise RuntimeError("simulated database outage")

    meter.database = SimpleNamespace(rpc=rpc)
    monkeypatch.setattr(collection_vault, "client", lambda: object())
    monkeypatch.setattr(collection_vault, "VaultTransport", transport)
    with pytest.raises(RuntimeError, match="simulated database outage"):
        call(meter, request_id)
    assert events == (["reserve", "post", "readback", "receipt"] if unpriced else ["reserve", "post", "receipt"])

    if request_id != "generate-2":
        assert list(tmp_path.rglob("saved/research-response-*.json"))
        doc = journal.read_research_response(request_id, db.reservation["p_hash"])
        assert base64.b64decode(doc["body_b64"]) == response().body
        assert json.loads(base64.b64decode(doc["request_b64"]))["model"] == MODEL
        assert doc["vault_receipt"] == signed
        assert doc["verified"] is False
        assert doc["cost_microusd"] == 3183
        assert doc["provider_generation_id"] == "gen-exact-capture-test"
        assert "lov1.fixture" not in json.dumps(doc)
        with pytest.raises(ValueError, match="differs from reservation"):
            journal.read_research_response(request_id, "0" * 64)
        return

    def read(kind):
        pointer = objects.get_bounded(f"collection/{job['batch_id']}/run/saved/{kind}.json", 8192)
        return read_artifact(objects, job["batch_id"], "run", kind, json.loads(pointer), 128 * 1024 * 1024)

    wire = read("wire-generate-2")
    assert wire["request_sha256"] == db.reservation["p_hash"]
    assert wire["body_utf8"].encode() == reply.body
    assert wire.get("vault_receipt") == signed
    assert "fixture-signature" not in json.dumps(read("provider-0002"))
    assert "lov1.fixture" not in json.dumps(wire)


@pytest.mark.parametrize("provider, raw", [
    ("openrouter", b'{"id":"gen-exact-capture-test","usage":{"cost":"1e1000000"}}'),
    ("deepline", b'{"billing":{"credits":"1e1000000"}}'),
])
def test_research_original_survives_an_unreadable_bill(tmp_path, provider, raw):
    db = Database()
    meter = make_broker(db, events=db.events, objects=LocalObjectStore(tmp_path))
    meter.intake = SimpleNamespace(credential=lambda *_: "fixture-only")
    rid = "generate-research-5"

    def send(**request):
        db.events.append(request["method"])
        return ProviderResponse(200, {}, raw)

    meter.transport.send = send
    with pytest.raises(ArithmeticError):
        if provider == "openrouter":
            call(meter, rid)
        else:
            meter._call(rid, provider, "https://code.deepline.com/api/v2/integrations/test/execute", b'{"tool":"test"}', 1)
    assert db.events == ["reserve", "POST"]
    journal = WorkflowJournal(meter.objects, meter.job["batch_id"], "run")
    saved = journal.read_research_response(rid, db.reservation["p_hash"])
    assert saved["cost_microusd"] is None and saved["verified"] is False
    assert base64.b64decode(saved["body_b64"]) == raw


@pytest.mark.parametrize("provider, header, upstream", [
    ("openrouter", "x-generation-id", "gen-exact-capture-test"),
    ("deepline", "x-deepline-request-id", "exec_licensed_1"),
])
def test_forwarded_research_failure_keeps_the_original_vault_receipt(monkeypatch, tmp_path, provider, header, upstream):
    from lab_arena import collection_vault

    db = Database()
    meter = make_broker(db, events=db.events, objects=LocalObjectStore(tmp_path))
    meter.intake = SimpleNamespace(credential=lambda *_: "lov1.fixture")
    rid = "generate-research-6"
    signed = {"signature": "fixture-signature", "document": {
        "outcome": "transport_error", "standing_job": "run", "standing_request": rid, "provider": provider,
    }}

    def standing_call(document, scope, timeout):
        assert document["method"] == "POST" and scope["request"] == rid
        db.events.append("post")
        return {"receipt": signed, "transport_error": "interrupted", "observed_status": 200,
                "observed_headers": [[header, upstream]]}

    def rpc(name, params):
        if name == "collection_reserve_call_v1":
            return db.rpc(name, params)
        assert name == "collection_record_vault_call_v1" and params["p_receipt"] == signed
        assert params["p_provider_id"] == upstream and params["p_status"] == 0 and params["p_cost"] is None
        db.events.append("receipt")
        return {"status": "recorded"}

    # Keep both StandingRequest and VaultTransport real. The signed failure
    # is a vault result before it is exposed as a transport exception.
    monkeypatch.setattr(collection_vault, "client", lambda: SimpleNamespace(standing_call=standing_call))
    meter.database = SimpleNamespace(rpc=rpc)
    with pytest.raises(CollectionCallError, match="transport failed"):
        if provider == "openrouter":
            call(meter, rid)
        else:
            meter._call(rid, provider, "https://code.deepline.com/api/v2/integrations/test/execute", b'{"tool":"test"}', 1)
    assert db.events == ["reserve", "post", "receipt"]
    journal = WorkflowJournal(meter.objects, meter.job["batch_id"], "run")
    saved = journal.read_interrupted_call(rid, db.reservation["p_hash"])
    assert saved["vault_receipt"] == signed and saved["provider_generation_id"] == upstream
    assert saved["body_state"] == "unavailable" and saved["body_b64"] is None


@pytest.mark.parametrize("status", [200, 429, 0])
def test_research_deepline_original_survives_interruption_before_receipt(tmp_path, status):
    events = []
    db = Database(fail_receipt=True, events=events)
    meter = make_broker(db, events=events, objects=LocalObjectStore(tmp_path))
    meter.intake = SimpleNamespace(credential=lambda *_: "fixture-only")
    data = b' { "fixture": true }\n' if status else b'{"fixture":'
    request = b'{"tool":"example"}'
    rid = "generate-research-1"

    def send(**kwargs):
        assert kwargs["method"] == "POST"
        events.append("post")
        if not status:
            raise ProviderTransportError("interrupted", observed_body=data, observed_status=200)
        return ProviderResponse(status, {}, data)

    meter.transport = SimpleNamespace(send=send)
    with pytest.raises(RuntimeError, match="simulated receipt database outage"):
        meter._call(rid, "deepline", "https://offline.invalid", request, 1)
    assert events == ["reserve", "post", "receipt"]
    assert list(tmp_path.rglob("saved/*.json"))
    journal = WorkflowJournal(meter.objects, meter.job["batch_id"], "run")
    read = journal.read_research_response if status == 200 else journal.read_interrupted_call
    doc = read(rid, db.reservation["p_hash"])
    assert doc["provider"] == "deepline"
    assert doc["body_state"] == ("received" if status else "partial")
    assert doc["observed_status"] == (status or 200)
    assert base64.b64decode(doc["request_b64"]) == request
    assert base64.b64decode(doc["body_b64"]) == data


def test_research_capture_failure_does_not_skip_billing_or_resend(tmp_path, monkeypatch):
    events = []
    db = Database(events=events)
    meter = make_broker(db, events=events, objects=LocalObjectStore(tmp_path))

    def offline(*args, **kwargs):
        events.append("unavailable")
        raise OSError("storage unavailable")

    monkeypatch.setattr(meter.objects, "put", offline)
    with pytest.raises(RawCaptureError):
        call(meter, "generate-research-2")
    assert events == ["reserve", "unavailable", "receipt", "usage"]
    assert db.receipt["p_cost"] == 3183


@pytest.mark.parametrize("provider", ["openrouter", "judge"])
def test_invalid_bill_keeps_private_unverified_reply(tmp_path, provider):
    db = Database()
    meter = make_broker(db, events=db.events, objects=LocalObjectStore(tmp_path))
    meter.judge_key = "fixture-judge"
    meter.record_exchange = lambda *_a, **_kw: pytest.fail("unverified exchange")
    reply = json.loads(response().body)
    reply["usage"]["cost"] = "1e1000000"
    original = encoded(reply)
    rid = "generate-2" if provider == "openrouter" else "review"

    def send(**request):
        db.events.append(request["method"])
        return ProviderResponse(200, {}, original)

    meter.transport.send = send
    with pytest.raises(ArithmeticError):
        if provider == "openrouter":
            call(meter, rid)
        else:
            meter._call(rid, provider, "https://offline.invalid", b"{}", 10_000, model=MODEL)
    assert db.events == ["reserve", "POST"]
    journal = WorkflowJournal(meter.objects, meter.job["batch_id"], "run")
    saved = journal.read_interrupted_call(rid, db.reservation["p_hash"])
    assert saved["outcome"] == "unverified_response" and saved["complete"] is False
    assert "cost_microusd" not in saved
    assert base64.b64decode(saved["body_b64"]) == original
    assert not list(tmp_path.rglob("judge-response-*.json"))


@pytest.mark.parametrize("result", ["resolved", "unresolved", "interrupted", "archive_failure"])
def test_generator_original_is_durable_before_cost_readback(tmp_path, result):
    db = Database()
    meter = make_broker(db, events=db.events, objects=LocalObjectStore(tmp_path))
    journal = WorkflowJournal(meter.objects, meter.job["batch_id"], "run")
    reply = json.loads(response().body)
    del reply["usage"]["cost"]
    original = encoded(reply)
    pending = []
    if result == "archive_failure":
        def unavailable(*args, **kwargs):
            db.events.append("archive")
            raise OSError("private store down")

        meter._save_call_evidence = unavailable

    def send(**request):
        db.events.append(request["method"])
        if request["method"] == "POST":
            return ProviderResponse(200, {}, original)
        if result != "archive_failure":
            doc = journal.read_interrupted_call("generate-2", db.reservation["p_hash"])
            assert doc["outcome"] == "unverified_response" and doc["complete"] is False
            assert "cost_microusd" not in doc
            assert base64.b64decode(doc["body_b64"]) == original
            pending.append(doc)
        if result == "interrupted":
            raise KeyboardInterrupt
        if result == "unresolved":
            raise ProviderTransportError("price unavailable")
        return ProviderResponse(200, {}, encoded({"data": {"id": reply["id"], "total_cost": "0.003183"}}))

    meter.transport.send = send
    if result == "interrupted":
        with pytest.raises(KeyboardInterrupt):
            call(meter)
        assert db.events == ["reserve", "POST", "GET"]
    elif result == "archive_failure":
        with pytest.raises(RawCaptureError, match="capture failed"):
            call(meter)
        assert db.events == ["reserve", "POST", "archive", "GET", "receipt", "usage"]
        assert db.receipt["p_cost"] == 3183
        return
    else:
        if result == "resolved":
            assert call(meter) == reply
            assert db.receipt["p_cost"] == 3183
        else:
            with pytest.raises(CollectionCallError, match="unavailable or unverified"):
                call(meter)
            assert db.receipt["p_cost"] is None
        assert db.events == ["reserve", "POST", "GET", "receipt", "usage"]
    assert pending == [journal.read_interrupted_call("generate-2", db.reservation["p_hash"])]


def test_research_post_survives_an_interrupted_price_lookup(tmp_path):
    db = Database()
    meter = make_broker(db, events=db.events, objects=LocalObjectStore(tmp_path))
    journal = WorkflowJournal(meter.objects, meter.job["batch_id"], "run")
    request_id = "generate-research-3"
    reply = json.loads(response().body)
    del reply["usage"]["cost"]
    original = encoded(reply)

    def send(**request):
        db.events.append(request["method"])
        if request["method"] == "POST":
            return ProviderResponse(200, {}, original)
        saved = journal.read_research_response(request_id, db.reservation["p_hash"])
        assert base64.b64decode(saved["body_b64"]) == original
        assert saved["cost_microusd"] is None and saved["verified"] is False
        raise ProviderTransportError("lookup interrupted")

    meter.transport.send = send
    with pytest.raises(CollectionCallError, match="unavailable or unverified"):
        call(meter, request_id)
    assert db.events == ["reserve", "POST", "GET", "receipt", "usage"]
    assert db.receipt["p_cost"] is None


def test_research_never_saves_a_key_echo_as_an_original(tmp_path):
    db = Database()
    meter = make_broker(db, events=db.events, objects=LocalObjectStore(tmp_path))
    request_id = "generate-research-4"
    reply = response().body.replace(b"A bounded verifier result.", rb"test\u002dkey")
    meter.transport.response = ProviderResponse(200, {}, reply)
    with pytest.raises(CollectionCallError, match="unavailable or unverified"):
        call(meter, request_id)
    journal = WorkflowJournal(meter.objects, meter.job["batch_id"], "run")
    saved = journal.read_interrupted_call(request_id, db.reservation["p_hash"])
    assert saved["body_state"] == "credential_withheld" and saved["body_b64"] is None
    assert saved["response_sha256"] == hashlib.sha256(reply).hexdigest()
    assert db.receipt["p_cost"] == 3183
    with pytest.raises(ArenaContractError, match="object store has no object"):
        journal.read_research_response(request_id, db.reservation["p_hash"])


@pytest.mark.parametrize("status, observed", [(200, None), (429, None), (0, None), (0, 200), (0, 429)])
@pytest.mark.parametrize("storage_down", [False, True])
def test_deepline_private_capture_and_billing_are_independent(status, observed, storage_down):
    events = []
    db = Database(fail_receipt=not storage_down, events=events)
    broker = make_broker(db, events=events)
    broker.intake = SimpleNamespace(credential=lambda *_: "fixture-only")
    body = b'{"fixture":true}' if status else b'{"fixture":'

    def send(**kwargs):
        assert kwargs["method"] == "POST"
        events.append("send")
        if status == 0:
            raise ProviderTransportError("interrupted", observed_body=body, observed_status=observed)
        return ProviderResponse(status, {}, body)

    def save(*args):
        events.append(args)
        if storage_down:
            raise OSError("storage unavailable")

    broker.transport = SimpleNamespace(send=send)
    broker.raw_response_sink = save
    if storage_down:
        error = pytest.raises(RawCaptureError, match="capture failed")
    else:
        error = pytest.raises(RuntimeError, match="simulated receipt database outage")
    with error:
        broker._call("evidence-info", "deepline", "https://offline.invalid", b"{}", 1)
    assert events == ["reserve", "send", ("evidence-info", observed or status, body), "receipt"]
    assert db.receipt["p_status"] == status


def test_original_panel_refuses_other_lanes_before_reservation(monkeypatch):
    from lab_arena import collection_sales_studies as studies, ranked_campaign as ranked

    events = []
    meter = make_broker(Database(events=events), events=events)
    model = ranked.OPUS_56
    meter.job["model"] = model
    meter.routes = {model: "google-vertex/global"}
    batch, name = meter.job["batch_id"], "opus-decision-1252"
    _, prefix, size = studies.OPUS_COMPARISONS[name]
    monkeypatch.setitem(studies.OPUS_RETENTION_BATCHES, batch, name)
    monkeypatch.setitem(studies.STUDIES, name, dict(prefix=prefix, models=[model], batches={batch: size}))
    for request_id, provider in (("generate-2", "openrouter"), ("eval-1", "openrouter"), ("eval-0", "judge")):
        with pytest.raises(CollectionCallError, match="unregistered original-panel"):
            meter._call(request_id, provider, "https://openrouter.ai/api/v1/chat/completions",
                        b"{}", 20000, model=model)
    assert not events


@pytest.mark.parametrize("problem", [
    None, "no_details", "synthetic", "missing_provider", "wrong_provider", "no_tag", "region", "no_attempt", "retried",
    "attempt_provider", "attempt_tag", "attempt_status", "multiple", "ambiguous", "malformed",
])
def test_opus_route_evidence_precedes_continuation(monkeypatch, tmp_path, problem):
    from lab_arena import collection_sales_studies as studies, collection_vault, ranked_campaign as ranked

    events, exchanges = [], []
    db = Database(events=events)
    meter = make_broker(db, events=events, objects=LocalObjectStore(tmp_path))
    model, route = ranked.OPUS_56, "google-vertex/global"
    batch = meter.job["batch_id"]
    name = "opus-decision-1252"
    _, prefix, size = studies.OPUS_COMPARISONS[name]
    monkeypatch.setitem(studies.OPUS_RETENTION_BATCHES, batch, name)
    monkeypatch.setitem(studies.STUDIES, name, dict(prefix=prefix, models=[model], batches={batch: size}))
    meter.job["model"] = model
    meter.routes, meter.versions = {model: route}, {model: ranked.REVISIONS[model]}
    meter.pricing["endpoint_providers"] = {model: "Google"}
    meter.intake = SimpleNamespace(credential=lambda *_: "lov1.fixture")
    meter.record_exchange = lambda *args, **kwargs: exchanges.append(args)
    endpoint = dict(selected=True, provider="Google", model=ranked.REVISIONS[model], tag=route)
    attempt = dict(provider="Google", model=model, status=200)
    meta = dict(endpoints=dict(available=[endpoint]), attempt=1, attempts=[attempt])
    body = dict(json.loads(response().body), model=model, provider="Google", openrouter_metadata=meta)
    if problem == "no_details":
        meta.pop("attempts")
    elif problem == "missing_provider":
        body.pop("provider")
    elif problem == "wrong_provider":
        body["provider"] = "Other"
    elif problem == "no_tag":
        endpoint.pop("tag")
    elif problem == "region":
        endpoint["tag"] = "google-vertex/us-east5"
    elif problem == "no_attempt":
        meta.pop("attempt")
    elif problem == "retried":
        meta["attempt"] = 2
    elif problem == "attempt_provider":
        attempt["provider"] = "Other"
    elif problem == "attempt_tag":
        attempt["tag"] = "google-vertex"
    elif problem == "attempt_status":
        attempt["status"] = 429
    elif problem == "multiple":
        meta["attempts"].append(dict(attempt))
    elif problem == "ambiguous":
        meta["endpoints"]["available"].append(dict(endpoint))
    elif problem == "malformed":
        meta["endpoints"]["available"].append(None)

    raw = encoded(body)
    signed = {"signature": "fixture", "document": {
        "outcome": "response", "standing_job": "run", "standing_request": "eval-0",
        "provider": "openrouter", "response_status": 200, "response_sha256": hashlib.sha256(raw).hexdigest(),
    }}

    def transport(scoped):
        def send(**kwargs):
            assert kwargs["method"] == "POST" and kwargs["headers"]["X-OpenRouter-Metadata"] == "enabled"
            signed["document"]["request_sha256"] = hashlib.sha256(kwargs["body"]).hexdigest()
            scoped.receipt = signed
            events.append("post")
            return ProviderResponse(200, {}, raw, internal_provenance="internal" if problem == "synthetic" else None)
        return SimpleNamespace(send=send)

    def rpc(method, params):
        if method != "collection_record_vault_call_v1":
            return db.rpc(method, params)
        assert params["p_receipt"] == signed and params["p_cost"] == 3183
        events.append("receipt")
        return {"status": "recorded"}

    meter.database = SimpleNamespace(rpc=rpc)
    monkeypatch.setattr(collection_vault, "client", lambda: object())
    monkeypatch.setattr(collection_vault, "VaultTransport", transport)
    def run():
        return meter._call("eval-0", "openrouter", "https://openrouter.ai/api/v1/chat/completions",
                           encoded({"model": model, "provider": {"only": [route]}}), 20000, model=model)
    if problem in (None, "no_details"):
        assert run()["provider"] == "Google" and len(exchanges) == 1
        assert events == ["reserve", "post", "receipt", "usage"]
    else:
        with pytest.raises(CollectionCallError, match="assigned model revision"):
            run()
        assert not exchanges and events == ["reserve", "post", "receipt"]
        journal = WorkflowJournal(meter.objects, batch, "run")
        doc = journal.read_interrupted_call("eval-0", db.reservation["p_hash"])
        assert doc["outcome"] == "unverified_response" and doc["vault_receipt"] == signed
        if problem == "synthetic":
            assert doc["body_b64"] is None
        else:
            assert base64.b64decode(doc["body_b64"]) == raw


@pytest.mark.parametrize("request_id", ["generate-2", "generate-research-5"])
def test_invalid_provider_identity_is_not_captured_as_training_reply(tmp_path, request_id):
    events = []
    db = Database(events=events)
    saved = []
    exchange = []
    bad = response()
    body = json.loads(bad.body)
    body["openrouter_metadata"]["endpoints"]["available"][0]["model"] = "wrong-revision"
    broker = make_broker(db, events=events, objects=LocalObjectStore(tmp_path))
    broker.transport.response = ProviderResponse(200, {}, encoded(body))
    broker.record_exchange = lambda *args, **kwargs: exchange.append((args, kwargs))
    broker.record_generation = lambda *args, **kwargs: saved.append((args, kwargs))

    with pytest.raises(Exception, match="assigned model revision"):
        call(broker, request_id)

    journal = WorkflowJournal(broker.objects, broker.job["batch_id"], "run")
    if request_id == "generate-2":
        doc = journal.read_interrupted_call(request_id, db.reservation["p_hash"])
        assert doc["outcome"] == "unverified_response"
    else:
        doc = journal.read_research_response(request_id, db.reservation["p_hash"])
        assert doc["verified"] is False
    assert doc["body_state"] == "received"
    assert base64.b64decode(doc["body_b64"]) == encoded(body)
    assert not exchange
    assert saved and saved[0][0][6] is None
    assert events == ["reserve", "receipt"]


@pytest.mark.parametrize("reasoning_fields, expected_field, expected_text", [
    ({"reasoning_content": "Compare the source date with the requested cutoff."},
     "reasoning_content", "Compare the source date with the requested cutoff."),
    ({"reasoning_details": [
        {"type": "reasoning.text", "text": "Read the source date."},
        {"type": "reasoning.encrypted", "data": "synthetic-opaque-sidecar"},
        {"type": "reasoning.text", "text": "Compare it with the cutoff."},
    ]}, "reasoning", "Read the source date.\nCompare it with the cutoff."),
    ({"reasoning_details": [{"type": "reasoning.encrypted", "data": "synthetic-opaque-sidecar"}]},
     "reasoning", None),
    ({"reasoning": "Complete plaintext", "reasoning_details": [
        {"type": "reasoning.text", "text": "Duplicate sidecar"},
    ]}, "reasoning", "Complete plaintext"),
])
def test_receipt_failure_exports_the_exact_durable_reply_as_ungraded_partial(
    tmp_path, reasoning_fields, expected_field, expected_text,
):
    from hashlib import sha256
    import re

    from lab_arena.collection_generation import GenerationCapture
    from lab_arena.collection_trajectories import partial_generator, trajectory_row
    from lab_arena.collection_workflow import store_artifact

    objects = LocalObjectStore(tmp_path / "store")
    job = examples()["job"]
    job.update(
        job_id="durable-run",
        batch_id="pool-" + "b" * 64,
        model=MODEL,
        status="failed",
        generator_calls=2,
        unresolved=1,
    )
    journal = WorkflowJournal(objects, job["batch_id"], job["job_id"])

    def save(kind, data):
        ref = store_artifact(objects, job["batch_id"], job["job_id"], kind, data)
        objects.put(
            f"collection/{job['batch_id']}/{job['job_id']}/saved/{kind}.json",
            encoded(ref),
        )
        return ref

    capture = GenerationCapture(
        job["job_id"],
        SimpleNamespace(KEYS=re.compile(r"(?!)")),
        save,
    )
    first_request = {
        "model": MODEL,
        "messages": [{"role": "user", "content": "Inspect this account."}],
        "tools": [],
        "max_tokens": 512,
    }
    start = {
        "index": 0,
        "kind": "start",
        "model": MODEL,
        "messages": first_request["messages"],
        "tools": [],
        "visible_training_safe": True,
    }
    journal.append(start)
    capture.observe(start)

    first_reply = {
        "id": "generation-one",
        "model": MODEL,
        "usage": {"completion_tokens": 7},
        "choices": [
            {
                "finish_reason": "tool_calls",
                "message": {
                    "role": "assistant",
                    "content": "",
                    "reasoning": "Find a source.",
                    "tool_calls": [],
                },
            }
        ],
    }
    first_body = encoded(first_reply)
    capture.wire_response(
        "generate-1",
        sha256(encoded(first_request)).hexdigest(),
        sha256(first_body).hexdigest(),
        200,
        7,
        "generation-one",
        first_body,
    )
    capture.returned("generate-1", first_request, first_reply, 512)
    reply_event = {
        "index": 1,
        "kind": "reply",
        "model": MODEL,
        "message": first_reply["choices"][0]["message"],
        "usage": first_reply["usage"],
        "finish_reason": "tool_calls",
        "turn": 0,
        "visible_training_safe": True,
    }
    journal.append(reply_event)
    capture.observe(reply_event)
    tool_event = {
        "index": 2,
        "kind": "tool",
        "call_id": "account-source",
        "output": "A dated registry source.",
        "turn": 0,
        "visible_training_safe": True,
    }
    journal.append(tool_event)
    capture.observe(tool_event)

    second_request = {
        **first_request,
        "messages": [
            *first_request["messages"],
            first_reply["choices"][0]["message"],
            {
                "role": "tool",
                "tool_call_id": "account-source",
                "content": tool_event["output"],
            },
        ],
    }
    second_reply = json.loads(response().body)
    second_reply.update(
        id="generation-two", usage={"cost": "0.003183", "completion_tokens": 15}
    )
    second_reply["choices"][0]["message"] = {
        "role": "assistant",
        "content": "The dated evidence supports the conclusion.",
        **reasoning_fields,
    }
    second_reply["choices"][0]["finish_reason"] = "stop"
    body = encoded(second_reply)
    db = Database(fail_receipt=True)
    broker = make_broker(db, events=[])
    broker.transport.response = ProviderResponse(200, {}, body)
    exchange_errors = []
    exchange_calls = []

    def exchange(*args):
        exchange_calls.append(args[0])
        try:
            capture.exchange(*args)
        except Exception as exc:
            exchange_errors.append(type(exc).__name__ + ": " + str(exc))
            raise

    broker.record_exchange = exchange
    with pytest.raises(RuntimeError, match="simulated receipt database outage"):
        broker._call(
            "generate-2",
            "openrouter",
            "https://openrouter.ai/api/v1/chat/completions",
            encoded(second_request),
            20_000,
            model=MODEL,
        )

    partial, calls, hold = partial_generator(objects, job, journal.hashes)
    assert hold is None
    projected = trajectory_row(
        **{
            **examples(),
            "job": job,
            "generator": partial,
            "packet": None,
            "calls": calls,
            "partial": True,
        }
    )
    assert projected["partial"] and projected["verified_task_pass"] is None
    assert not projected["final_turn_present"]
    assert projected["messages"][-1].get(expected_field) == expected_text
    assert "reasoning_details" not in projected["messages"][-1]
    assert "synthetic-opaque-sidecar" not in json.dumps(projected)
    assert calls[-1]["provider_generation_id"] == "generation-two"
    assert not exchange_errors and exchange_calls == ["generate-2"]
    assert "The dated evidence" in projected["messages"][-1]["content"]
    assert calls[-1]["usage"] == second_reply["usage"]
    assert "tool" in [message["role"] for message in projected["messages"]]


def test_proved_receipt_rollback_repeats_only_the_idempotent_database_write():
    from lab_arena.store import ArenaStoreUnavailable

    class OnceRolledBack(Database):
        def rpc(self, name, params):
            if name == "collection_record_call_v1" and self.events.count("receipt") == 0:
                self.events.append("receipt")
                raise ArenaStoreUnavailable(
                    "transient receipt conflict",
                    transaction_rolled_back=True,
                    operation="rpc",
                    resource="collection_record_call_v1",
                    http_status=500,
                    code="55P03",
                )
            return super().rpc(name, params)

    events = []
    db = OnceRolledBack(events=events)
    captures = []
    broker = make_broker(db, events=events)
    broker.record_exchange = lambda *args: (events.append("capture"), captures.append(args))
    result = call(broker)

    assert result["id"] == "gen-exact-capture-test"
    assert len(captures) == 1
    assert events == ["reserve", "capture", "receipt", "receipt", "usage"]
    assert db.events.count("reserve") == 1


def test_successful_return_reuses_the_prebilling_request_capture():
    from hashlib import sha256
    import re

    from lab_arena.collection_generation import GenerationCapture

    saved = []

    def save(kind, body):
        saved.append(kind)
        return {"sha256": sha256(encoded(body)).hexdigest()}

    capture = GenerationCapture(
        "run", SimpleNamespace(KEYS=re.compile(r"(?!)")), save
    )
    request = {
        "model": MODEL,
        "messages": [{"role": "user", "content": "Check an account."}],
        "tools": [],
        "max_tokens": 512,
        "usage": {"include": True},
    }
    reply = json.loads(response().body)
    capture.exchange(
        "generate-1",
        sha256(encoded(request)).hexdigest(),
        sha256(encoded(reply)).hexdigest(),
        200,
        3183,
        reply["id"],
        encoded(request),
        encoded(reply),
    )
    capture.returned("generate-1", request, reply, 512)

    assert saved.count("provider-0001") == 1
    assert not capture.pre_saved_provider_requests
    assert capture.calls[0][2] == "stop"


@pytest.mark.parametrize("receipt_outage", [True, False])
def test_normal_workflow_binds_broker_exchange_before_receipt_and_restores_hooks(monkeypatch, receipt_outage):
    """Exercise the normal None-initialized adapter, the real broker and the workflow binder."""
    import re
    from hashlib import sha256
    from lab_arena.collection_workflow import play_workflow

    events = []
    db = Database(fail_receipt=receipt_outage, events=events)
    broker = make_broker(db, events=events)
    original_generation = broker.record_generation
    assert broker.record_exchange is None
    broker.job["scenario_id"] = "P7-s42"
    broker.pricing["models"] = {MODEL: {
        "prompt": "0.000001", "completion": "0.000001", "internal_reasoning": "0",
        "request": "0", "web_search": "0",
    }}
    posts, saved = [], {}

    def send(**kwargs):
        posts.append(kwargs["body"])
        return response()

    broker.transport.send = send
    task = {"files": {}, "state": {}, "tools": [], "prompt": "Check the evidence."}
    monkeypatch.setattr("lab_arena.collection_workflow.build_scenario", lambda *_: task)
    builders = SimpleNamespace(KEYS=re.compile(r"(?!)"), world=lambda _: SimpleNamespace(s={}, log=[]))

    def task_call(task_args, *, model, complete, world):
        outer_hooks = (broker.record_generation, broker.record_exchange)
        def nested(*args, **kwargs):
            assert broker.record_exchange is not outer_hooks[1]
            raise RuntimeError("nested interruption")
        with pytest.raises(RuntimeError, match="nested interruption"):
            play_workflow(SimpleNamespace(run_task=nested), builders, broker.job, broker, save=save)
        assert (broker.record_generation, broker.record_exchange) == outer_hooks
        complete({"model": model, "messages": [{"role": "user", "content": task["prompt"]}],
                  "tools": [], "max_tokens": 512})
        raise RuntimeError("stop after the verified reply")

    def save(kind, value):
        events.append(kind)
        saved[kind] = value
        return {"sha256": "sha256:" + sha256(encoded(value)).hexdigest()}

    with pytest.raises(RuntimeError, match="simulated receipt database outage" if receipt_outage else "stop after the verified reply"):
        play_workflow(SimpleNamespace(run_task=task_call), builders, broker.job, broker, save=save)
    assert broker.record_generation is original_generation
    assert broker.record_exchange is None
    assert len(posts) == 1
    assert events.count("provider-0001") == 1
    assert events.index("wire-generate-1") < events.index("provider-0001") < events.index("receipt")
    packet = saved["provider-0001"]
    wire = saved["wire-generate-1"]
    posted = posts[0]
    assert encoded(dict(packet["request_options"], messages=packet["messages"])) == posted
    assert packet["request_sha256"] == wire["request_sha256"] == sha256(posted).hexdigest()
    assert wire["response_sha256"] == sha256(response().body).hexdigest()
    assert wire["body_utf8"].encode() == response().body
    assert events.count("usage") == int(not receipt_outage)


@pytest.mark.parametrize(("metadata", "cause"), [
    ({"limit_source": "openrouter_key_limit", "scope": "key_limit"}, "OpenRouterBudgetRefusal"),
    ({"reasons": ["private reason"], "flagged_input": "private excerpt"}, "OpenRouterPolicyRefusal"),
    ({"patterns": ["private pattern"]}, "OpenRouterPolicyRefusal"),
    ({"raw": "private provider error"}, "CollectionCallError"),
])
def test_forbidden_reply_keeps_raw_body_private_and_reports_only_fixed_reason_and_bill(metadata, cause, tmp_path):
    events = []
    b = make_broker(Database(events=events), events=events, objects=LocalObjectStore(tmp_path))
    body = {"error": {"code": 403, "message": "private account details", "metadata": metadata}}
    b.transport.response = ProviderResponse(403, {}, encoded(body))
    saved = []
    b.record_generation = lambda *args: saved.append(args)
    with pytest.raises(RuntimeError) as err:
        call(b)
    assert type(err.value).__name__ == cause
    assert "private" not in str(err.value)
    if cause == "OpenRouterBudgetRefusal":
        from lab_arena.collection_intake import _validate_quality, IntakeError
        tag = err.value.funding_refusal
        assert tag == {"request_id": "generate-2", "response_hash": saved[0][2], "limit_source": metadata["limit_source"]}
        _validate_quality({"funding_refusal": tag}, status="failed")
        with pytest.raises(IntakeError):
            _validate_quality({"funding_refusal": tag}, status="accepted")
    else:
        assert not hasattr(err.value, "funding_refusal")
    assert events == ["reserve", "receipt"]
    assert len(saved) == 1 and saved[0][3:] == (403, None, None, None)
    doc = WorkflowJournal(b.objects, b.job["batch_id"], "run").read_interrupted_call("generate-2", saved[0][1])
    assert base64.b64decode(doc["body_b64"]) == encoded(body)


@pytest.mark.parametrize("status, partial", [
    (200, b'{"choices":[{"message":"incomplete \xe2\x82'),
    (429, b'{"error":"rate limited"}'),
    (None, b"\x00\xff"),
    (200, None),
])
def test_interrupted_openrouter_survives_receipt_outage(tmp_path, status, partial, capsys):
    events, sent = [], []
    db = Database(fail_receipt=True, events=events)
    meter = make_broker(db, events=events, objects=LocalObjectStore(tmp_path))

    def send(**request):
        sent.append(request["body"])
        raise ProviderTransportError("private-detail", observed_status=status,
                                     observed_body=partial, openrouter_generation_id="gen-exact")

    meter.transport.send = send
    meter.record_exchange = lambda *a, **kw: events.append("exchange")
    meter.record_generation = lambda *a, **kw: events.append("generation")
    with pytest.raises(RuntimeError, match="simulated receipt database outage"):
        call(meter)
    assert events == ["reserve", "receipt"] and len(sent) == 1
    assert db.receipt["p_status"] == 0 and db.receipt["p_cost"] is None
    # Recover through the published reference using a fresh reader after the failure.
    journal = WorkflowJournal(LocalObjectStore(tmp_path), meter.job["batch_id"], "run")
    doc = journal.read_interrupted_call("generate-2", db.reservation["p_hash"])
    with pytest.raises(ValueError, match="differs from reservation"):
        journal.read_interrupted_call("generate-2", "f" * 64)
    assert doc["request_id"] == db.receipt["p_request"]
    assert doc["provider_generation_id"] == db.receipt["p_provider_id"] == "gen-exact"
    assert doc["observed_status"] == status and doc["complete"] is False
    assert doc["response_sha256"] == db.receipt["p_hash"] == hashlib.sha256(partial or b"").hexdigest()
    assert doc["request_sha256"] == hashlib.sha256(sent[0]).hexdigest()
    assert base64.b64decode(doc["request_b64"], validate=True) == sent[0]
    if partial is None:
        assert doc["body_state"] == "unavailable" and doc["body_b64"] is None
    else:
        assert doc["body_state"] == "partial"
        assert base64.b64decode(doc["body_b64"], validate=True) == partial
    assert not any(p.name.startswith(("wire-", "provider-")) for p in tmp_path.rglob("*.json"))
    assert "private-detail" not in capsys.readouterr().err


@pytest.mark.parametrize("body", [
    b'{"error":"test-key', b'{"private":"test%2Dkey',
    br'{"error":"test\u002dkey', br'{"error":"\u0074est%2Dkey',
])
@pytest.mark.parametrize("missing_index", [False, True])
def test_interruption_withholds_credential_even_in_unfinished_strings(tmp_path, body, missing_index):
    events = []
    db = Database(events=events)
    meter = make_broker(db, events=events, objects=LocalObjectStore(tmp_path))
    put = meter.objects.put

    def store(key, data):
        if missing_index and "/saved/" in key and not key.endswith(".unindexed.json"):
            raise OSError("index unavailable")
        put(key, data)

    def send(**request):
        raise ProviderTransportError("lost", observed_body=body, openrouter_generation_id="test-key")

    meter.objects.put = store
    meter.transport.send = send
    if missing_index:
        with pytest.raises(RawCaptureError, match="capture failed"):
            call(meter)
    else:
        with pytest.raises(CollectionCallError, match="reservation retained"):
            call(meter)
    journal = WorkflowJournal(meter.objects, meter.job["batch_id"], "run")
    if missing_index:
        with pytest.raises(ArenaContractError):
            journal.read_interrupted_call("generate-2", db.reservation["p_hash"])
        journal = journal.unindexed_calls()
    doc = journal.read_interrupted_call("generate-2", db.reservation["p_hash"])
    assert doc["body_b64"] is None and doc["body_state"] == "credential_withheld"
    assert doc["response_sha256"] == hashlib.sha256(body).hexdigest()
    assert doc["provider_generation_id"] is db.receipt["p_provider_id"] is None


@pytest.mark.parametrize("failure", ["artifact", "pointer"])
def test_interruption_storage_error_preserves_receipt_and_privacy_watch(tmp_path, failure):
    events = []
    db = Database(events=events)

    class Corrupt(LocalObjectStore):
        def get_bounded(self, key, limit):
            if ("/saved/" in key) == (failure == "pointer"):
                return b"private storage detail"
            return super().get_bounded(key, limit)

    meter = make_broker(db, events=events, objects=Corrupt(tmp_path))
    watch = SimpleNamespace(sweep=lambda: None, add=lambda *a, **kw: events.append("watch"))
    meter.intake.logging_watch = lambda _: watch

    def send(**request):
        events.append("send")
        raise ProviderTransportError("lost", observed_status=200, observed_body=b"partial",
                                     openrouter_generation_id="gen-123")

    meter.transport.send = send
    with pytest.raises(RawCaptureError, match="capture failed") as caught:
        call(meter)
    assert "private" not in str(caught.value)
    assert events == ["reserve", "send", "receipt", "watch"]
    assert db.receipt["p_status"] == 0 and db.receipt["p_cost"] is None


@pytest.mark.parametrize("failure", ["receipt", "storage", "pointer", None])
def test_original_judge_reply_precedes_billing_and_grading(tmp_path, failure):
    db = Database(fail_receipt=failure == "receipt")
    objects = LocalObjectStore(tmp_path)
    meter = make_broker(db, events=db.events, objects=objects)
    meter.judge_key = "fixture-judge"
    meter.record_exchange = lambda *args, **kw: pytest.fail("judge entered generator transcript")
    wire = b'{"messages": []}'
    original = response().body.replace(b'"stop"', b'"length"') + b"\n"
    meter.transport.response = ProviderResponse(200, {}, original)
    put = objects.put

    def save(key, data):
        if "/saved/" in key:
            backup = key.endswith(".unindexed.json")
            db.events.append("recovery" if backup else "checkpoint")
            if failure == "storage" or (failure == "pointer" and not backup):
                raise OSError("private storage unavailable")
        put(key, data)

    objects.put = save

    def invoke():
        return meter._call("review-1", "judge", "https://openrouter.ai/api/v1/chat/completions",
                           wire, 10_000, model=MODEL)

    if failure in ("storage", "pointer"):
        with pytest.raises(RawCaptureError):
            invoke()
    elif failure == "receipt":
        with pytest.raises(RuntimeError, match="receipt database outage"):
            invoke()
    else:
        assert invoke() == json.loads(original)
    failed_index = failure in ("storage", "pointer")
    assert db.events == ["reserve", "checkpoint"] + (["recovery"] if failed_index else []) + ["receipt"]
    assert db.receipt["p_cost"] == 3183
    journal = WorkflowJournal(objects, meter.job["batch_id"], "run")
    if failed_index:
        with pytest.raises(ArenaContractError):
            journal.read_judge_response("review-1", db.reservation["p_hash"])
        journal = journal.unindexed_calls()
    if failure == "storage":
        with pytest.raises(ArenaContractError):
            journal.read_judge_response("review-1", db.reservation["p_hash"])
    else:
        saved = journal.read_judge_response("review-1", db.reservation["p_hash"])
        assert saved.get("unindexed") is (True if failed_index else None)
        assert base64.b64decode(saved["request_b64"], validate=True) == wire
        assert base64.b64decode(saved["body_b64"], validate=True) == original
        assert saved["response_sha256"] == db.receipt["p_hash"]
        assert saved["cost_microusd"] == db.receipt["p_cost"]
        assert saved["provider_generation_id"] == "gen-exact-capture-test"
        with pytest.raises(ValueError, match="reservation"):
            journal.read_judge_response("review-1", "0" * 64)
        with pytest.raises(ArenaContractError, match="object store has no object"):
            journal.read_interrupted_call("review-1", db.reservation["p_hash"])


@pytest.mark.parametrize("resolved", [False, True])
def test_unpriced_judge_body_survives_cost_readback(tmp_path, resolved):
    from lab_arena.collection_judge import JudgeUnavailable

    db = Database()
    objects = LocalObjectStore(tmp_path)
    meter = make_broker(db, events=db.events, objects=objects)
    meter.judge_key = "fixture-judge"
    reply = json.loads(response().body)
    del reply["usage"]["cost"]
    original = encoded(reply)
    observed = []
    journal = WorkflowJournal(objects, meter.job["batch_id"], "run")

    def send(**request):
        if request["method"] == "POST":
            return ProviderResponse(200, {}, original)
        assert request["method"] == "GET"
        pending = journal.read_interrupted_call("review", db.reservation["p_hash"])
        observed.append(base64.b64decode(pending["body_b64"]))
        if not resolved:
            raise ProviderTransportError("lookup interrupted")
        data = {"id": reply["id"], "total_cost": "0.003183"}
        return ProviderResponse(200, {}, encoded({"data": data}))

    meter.transport.send = send
    args = ("review", "judge", "https://offline.invalid", b"{}", 10_000)
    if resolved:
        assert meter._call(*args, model=MODEL) == reply
        assert journal.read_judge_response("review", db.reservation["p_hash"])["cost_microusd"] == 3183
    else:
        with pytest.raises(JudgeUnavailable):
            meter._call(*args, model=MODEL)
        assert db.receipt["p_cost"] is None
        with pytest.raises(ArenaContractError, match="object store has no object"):
            journal.read_judge_response("review", db.reservation["p_hash"])
    assert observed == [original]


@pytest.mark.parametrize("synthetic", [False, True])
def test_judge_never_accepts_or_saves_a_substitute_as_an_original(tmp_path, synthetic):
    from lab_arena.collection_judge import JudgeUnavailable

    db = Database()
    meter = make_broker(db, events=db.events, objects=LocalObjectStore(tmp_path))
    meter.judge_key = "fixture-judge"
    reply = response().body
    if synthetic:
        meter.transport.response = ProviderResponse(200, {}, reply, internal_provenance="local")
    else:
        reply = reply.replace(b"A bounded verifier result.", b"fixture\\u002djudge")
        meter.transport.response = ProviderResponse(200, {}, reply)
    with pytest.raises(RawCaptureError if synthetic else JudgeUnavailable):
        meter._call("review-2", "judge", "https://openrouter.ai/api/v1/chat/completions",
                    b"{}", 10_000, model=MODEL)
    journal = WorkflowJournal(meter.objects, meter.job["batch_id"], "run")
    saved = journal.read_interrupted_call("review-2", db.reservation["p_hash"])
    assert saved["body_b64"] is None
    assert saved["body_state"] == ("synthetic" if synthetic else "credential_withheld")
    assert db.receipt["p_cost"] == 3183
    with pytest.raises(ArenaContractError, match="object store has no object"):
        journal.read_judge_response("review-2", db.reservation["p_hash"])


@pytest.mark.parametrize("interrupted", [True, False])
def test_launch_judge_preserves_each_attempt(tmp_path, interrupted):
    from uuid import uuid4

    from lab_arena.collection_judge import JudgeUnavailable
    from lab_arena.collection_launch_review import LaunchReviewBroker

    objects = LocalObjectStore(tmp_path)
    job = dict(job_id="run", batch_id="batch", artifact_sha256="a" * 64)
    receipts, attempts = [], [str(uuid4()), str(uuid4())]

    def rpc(name, fields):
        if name == "collection_reserve_launch_judge_v1":
            return {"status": "reserved"}
        assert name == "collection_record_launch_judge_v1"
        receipts.append(fields)
        return {"status": "recorded"}

    def send(**request):
        if interrupted:
            raise ProviderTransportError("interrupted", observed_status=200, observed_body=request["body"])
        return response()

    for attempt in attempts:
        meter = LaunchReviewBroker(
            SimpleNamespace(rpc=rpc), SimpleNamespace(send=send), job, {"endpoint_providers": {MODEL: PROVIDER}},
            routes=dict.fromkeys(VERSIONS, "fixture"), objects=objects,
            judge_key="fixture-judge", attempt_id=attempt,
        )
        args = ("review", "judge", "https://offline.invalid", attempt.encode(), 10_000)
        if interrupted:
            with pytest.raises(JudgeUnavailable):
                meter._call(*args, model=MODEL)
        else:
            assert meter._call(*args, model=MODEL) == json.loads(response().body)
    assert [r["p_attempt"] for r in receipts] == attempts
    journal = WorkflowJournal(objects, "batch", "run")
    read = journal.read_interrupted_call if interrupted else journal.read_judge_response
    for attempt in attempts:
        doc = read(attempt + ":review", hashlib.sha256(attempt.encode()).hexdigest())
        assert doc["request_id"] == attempt + ":review"
        assert base64.b64decode(doc["request_b64"], validate=True) == attempt.encode()
        expected = attempt.encode() if interrupted else response().body
        assert base64.b64decode(doc["body_b64"], validate=True) == expected


@pytest.mark.parametrize("extra", [0, 1])
def test_interrupted_http_stream_never_archives_a_clipped_body(tmp_path, extra):
    from lab_arena import broker
    from tests.lab_arena.transport_failure_body_capture_test import transport_fixture

    payload = b"x" * (broker._UPSTREAM_RESPONSE_CAPTURE_MAX_BYTES + extra)
    db = Database()
    meter = make_broker(db, events=db.events, objects=LocalObjectStore(tmp_path))
    meter.transport, stream, sent = transport_fixture(payload, generation=True)
    try:
        with pytest.raises(CollectionCallError, match="reservation retained"):
            call(meter)
    finally:
        meter.transport.close()
    assert stream.closed and len(sent) == 1 and db.events == ["reserve", "receipt"]
    journal = WorkflowJournal(meter.objects, meter.job["batch_id"], "run")
    doc = journal.read_interrupted_call("generate-2", db.reservation["p_hash"])
    if extra:
        assert doc["body_state"] == "over_limit" and doc["body_b64"] is None
    else:
        assert doc["body_state"] == "partial" and base64.b64decode(doc["body_b64"]) == payload


@pytest.mark.parametrize("status, raw", [
    (429, b' { "id": "gen-exact", "error": {"message": "private detail"} }\n'),
    (404, b'{"error":{"code":404},"usage":{"cost":0.1,"cost":0}}'),
    (502, b"\x00\xff"),
    (503, b""),
])
def test_http_error_is_private_before_readback_and_receipt(tmp_path, status, raw, capsys):
    events = []
    db = Database(fail_receipt=True, events=events)
    meter = make_broker(db, events=events, objects=LocalObjectStore(tmp_path))
    journal = WorkflowJournal(meter.objects, meter.job["batch_id"], "run")
    meter.record_exchange = meter.record_generation = lambda *a, **kw: pytest.fail("published a failure")

    def send(**request):
        events.append(request["method"])
        if request["method"] == "GET":
            assert journal.read_interrupted_call("generate-2", db.reservation["p_hash"])["body_state"] == "received"
            return ProviderResponse(404, {}, b"{}")
        return ProviderResponse(status, {"x-internal": "private header"}, raw)

    meter.transport.send = send
    with pytest.raises(RuntimeError, match="simulated receipt database outage"):
        call(meter)
    doc = journal.read_interrupted_call("generate-2", db.reservation["p_hash"])
    assert doc["observed_status"] == db.receipt["p_status"] == status
    assert doc["outcome"] == "http_error" and doc["complete"] is False
    assert doc["body_state"] == "received" and base64.b64decode(doc["body_b64"], validate=True) == raw
    assert doc["response_sha256"] == db.receipt["p_hash"] == hashlib.sha256(raw).hexdigest()
    assert doc["provider_generation_id"] == db.receipt["p_provider_id"] == ("gen-exact" if status == 429 else None)
    assert doc["request_b64"] and doc["vault_receipt"] is db.receipt["p_cost"] is None
    assert "private header" not in json.dumps(doc)
    assert "private" not in capsys.readouterr().err
    assert events == (["reserve", "POST", "GET", "receipt"] if status == 429 else ["reserve", "POST", "receipt"])


@pytest.mark.parametrize("reply, expected", [
    (ProviderResponse(500, {}, b'{"error":"test%2Dkey"}'), "credential_withheld"),
    (ProviderResponse(502, {}, b"generic", internal_provenance="local"), "synthetic"),
])
def test_http_evidence_never_presents_secrets_or_placeholders_as_originals(tmp_path, reply, expected):
    db = Database()
    meter = make_broker(db, events=db.events, objects=LocalObjectStore(tmp_path))
    meter.transport.response = reply
    with pytest.raises(CollectionCallError, match="unavailable"):
        call(meter)
    doc = WorkflowJournal(meter.objects, meter.job["batch_id"], "run").read_interrupted_call(
        "generate-2", db.reservation["p_hash"]
    )
    assert doc["body_state"] == expected and doc["body_b64"] is None
    assert doc["response_sha256"] == db.receipt["p_hash"]


def offline(*args):
    raise OSError("private path")


def test_failed_http_capture_preserves_charge_watch_and_cooldown(tmp_path):
    db = Database()
    events = db.events
    meter = make_broker(db, events=events, objects=LocalObjectStore(tmp_path))
    meter.objects.put = offline
    meter.intake.logging_watch = lambda _: SimpleNamespace(
        sweep=lambda: None, add=lambda *args: events.append("watch")
    )
    meter.intake.respect_retry_after = lambda model, value: events.append(value)
    meter.transport.response = ProviderResponse(429, {"Retry-After": "65"}, b'{"id":"gen-exact","usage":{"cost":"0.003"}}')
    with pytest.raises(RawCaptureError, match="capture failed"):
        call(meter)
    assert events == ["reserve", "receipt", "watch", "65"]
    assert db.receipt["p_status"] == 429 and db.receipt["p_cost"] == 3000


@pytest.mark.parametrize("provider, status, body", [
    ("judge", 429, {}),
    ("judge", 502, {}),
    ("judge", 200, {"usage": {"cost": "0.001"}}),
    ("judge", 200, {}),
    ("openrouter", 403, {"error": {"code": 403, "metadata": {"limit_source": "openrouter_key_limit"}}}),
    ("openrouter", 403, {"error": {"code": 403, "metadata": {"patterns": ["private"]}}}),
])
def test_archive_outage_cannot_become_a_verdict_or_hide_a_funding_stop(tmp_path, provider, status, body):
    from lab_arena.collection_broker import OpenRouterBudgetRefusal

    db = Database()
    meter = make_broker(db, events=db.events, objects=LocalObjectStore(tmp_path))
    meter.judge_key = "fixture-judge"
    meter.transport.response = ProviderResponse(status, {}, encoded(body))

    meter.objects.put = offline
    with pytest.raises(RawCaptureError) as caught:
        meter._call("check", provider, "https://openrouter.ai/api/v1/chat/completions", b"{}", 10_000, model=MODEL)
    assert db.events == ["reserve", "receipt"] and db.receipt["p_status"] == status
    assert "private" not in str(caught.value)
    if "limit_source" in body.get("error", {}).get("metadata", {}):
        assert isinstance(caught.value, OpenRouterBudgetRefusal)
        assert caught.value.funding_refusal["response_hash"] == db.receipt["p_hash"]
