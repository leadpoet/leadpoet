"""A missing private index must not promote, replace or conceal a provider reply."""

import base64
from hashlib import sha256
import json

import pytest

from lab_arena.collection_broker import RawCaptureError
from lab_arena.collection_journal import DecisionExchange, WorkflowJournal
from lab_arena.contracts import ArenaContractError
from lab_arena.service import LocalObjectStore
from tests.lab_arena.collection_provider_capture_before_receipt_test import Database, call, make_broker, response


@pytest.mark.parametrize("fault", ["pointer", "object_ack", "object_read", "pointer_read", "pointer_ack"])
def test_provider_reply_stays_inspectable_without_billing_or_dispatch_authority(tmp_path, fault):
    db = Database()
    objects = LocalObjectStore(tmp_path)
    meter = make_broker(db, events=db.events, objects=objects)
    request = "generate-research-3"
    kind = "research-response-" + sha256(request.encode()).hexdigest()
    batch = meter.job["batch_id"]
    pointer = f"collection/{batch}/run/saved/{kind}.json"
    put, get, send = objects.put, objects.get_bounded, meter.transport.send
    reads, sends = [], []

    def post(**kwargs):
        sends.append(kwargs["body"])
        return send(**kwargs)

    def publish(key, data):
        if fault == "pointer" and key == pointer:
            raise OSError("pointer upload rejected")
        put(key, data)
        lost_pointer = fault == "pointer_ack" and key == pointer
        lost_object = fault == "object_ack" and "/research-response-" in key and "/saved/" not in key
        if lost_pointer or lost_object:
            raise OSError("lost write acknowledgement")

    def read(key, limit):
        data = get(key, limit)
        reads.append(key)
        if (fault == "object_read" and len(reads) == 1) or (fault == "pointer_read" and key == pointer):
            raise OSError("lost read acknowledgement")
        return data

    meter.transport.send = post
    objects.put, objects.get_bounded = publish, read
    with pytest.raises(RawCaptureError):
        call(meter, request)
    [wire] = sends
    assert db.events == ["reserve", "receipt", "usage"]
    assert db.receipt["p_cost"] == 3183
    # The broker journal no longer exists. Supply only coordinates and the original reservation.
    journal = WorkflowJournal(LocalObjectStore(tmp_path), batch, "run")
    request_hash = db.reservation["p_hash"]
    if fault in ("pointer", "object_ack", "object_read"):
        with pytest.raises(ArenaContractError):
            journal.read_research_response(request, request_hash)
    else:
        assert journal.read_research_response(request, request_hash)["verified"] is False
    path = tmp_path / f"collection/{batch}/run/saved/{kind}.unindexed.json"
    assert path.is_file()
    recovery = journal.unindexed_calls()
    saved = recovery.read_research_response(request, request_hash)
    assert saved["unindexed"] is True and saved["verified"] is False
    assert base64.b64decode(saved["request_b64"], validate=True) == wire
    assert base64.b64decode(saved["body_b64"], validate=True) == response().body
    assert saved["cost_microusd"] == db.receipt["p_cost"]
    assert not hasattr(recovery, "save") and not hasattr(recovery, "read_provider_error")
    with pytest.raises(ValueError, match="reservation"):
        recovery.read_research_response(request, "0" * 64)
    links = json.loads(path.read_bytes())["unindexed"]
    assert set(links) == {kind} and set(links[kind]) == {"key", "sha256"}
    assert b"test-key" not in path.read_bytes() and b"lease" not in path.read_bytes()
    other = WorkflowJournal(LocalObjectStore(tmp_path), batch, "other")
    with pytest.raises(ValueError):
        other.unindexed_calls(links).read_research_response(request, request_hash)
    (tmp_path / links[kind]["key"]).write_bytes(b"{}")
    with pytest.raises(ValueError, match="match review"):
        recovery.read_research_response(request, request_hash)
    assert sends == [wire] and db.events == ["reserve", "receipt", "usage"]


@pytest.mark.parametrize("stop", [KeyboardInterrupt, SystemExit])
@pytest.mark.parametrize("fail_recovery", [False, True])
def test_stop_during_first_decision_checkpoint_preserves_exit_and_never_certifies_it(tmp_path, stop, fail_recovery):
    objects = LocalObjectStore(tmp_path)
    job = dict(batch_id="batch", job_id="run", budget_microusd=100)
    wire, body = b'{"prompt":"fixture"}', b'{"reply":"fixture"}'
    req = sha256(wire).hexdigest()
    decision = DecisionExchange(objects, job, "eval-0", req)
    put = objects.put

    def interrupt(key, data):
        if key.endswith("/saved/decision-exchange.json"):
            raise stop(71)
        if fail_recovery and key.endswith(".unindexed.json"):
            raise OSError("no recovery pointer")
        put(key, data)

    objects.put = interrupt
    with pytest.raises(stop) as stopped:
        decision.record("eval-0", req, sha256(body).hexdigest(), 200, 9, "gen", wire, body)
    assert stopped.value.args == (71,) and decision.saved is None
    journal = WorkflowJournal(LocalObjectStore(tmp_path), "batch", "run")
    with pytest.raises(ArenaContractError):
        journal.read_decision_exchange("eval-0", req)
    refs = decision.journal.recovery_fields()["unindexed"]
    if fail_recovery:
        with pytest.raises(ArenaContractError):
            journal.unindexed_calls().read_decision_exchange("eval-0", req)
    else:
        assert journal.unindexed_calls().read_decision_exchange("eval-0", req)["response"].encode() == body
    evidence = journal.unindexed_calls(refs).read_decision_exchange("eval-0", req)
    assert evidence["unindexed"] is True and evidence["request_utf8"].encode() == wire
    with pytest.raises(ValueError):
        journal.unindexed_calls(refs).read_decision_exchange("eval-1", req)


@pytest.mark.parametrize("fault", ["wrong_kind", "bad_digest", "cross_run", "not_an_object", "not_a_link", "absent"])
def test_manual_unindexed_references_cannot_change_the_object_or_caller(tmp_path, fault):
    from lab_arena.collection_workflow import store_artifact

    objects = LocalObjectStore(tmp_path)
    journal = WorkflowJournal(objects, "batch", "run")
    req = sha256(b"wire").hexdigest()
    kind = "decision-exchange"
    original = {
        "run_id": "run", "request_id": "eval-0", "request_sha256": req, "http_status": 200,
        "request_utf8": "wire", "response": "answer", "response_sha256": sha256(b"answer").hexdigest(),
    }
    value = list(original.items()) if fault == "not_an_object" else original
    ref = store_artifact(objects, "batch", "run", kind, value)
    if fault == "cross_run":
        ref["key"] = ref["key"].replace("/run/", "/other/")
    if fault == "bad_digest":
        ref["sha256"] = "sha256:../../other"
    if fault == "not_a_link":
        del ref["key"]
    refs = {"wire-eval-0" if fault == "wrong_kind" else kind: ref}
    reader = journal.unindexed_calls({} if fault == "absent" else refs)
    reads = []
    get = objects.get_bounded

    def read(key, size):
        reads.append(key)
        return get(key, size)

    objects.get_bounded = read
    with pytest.raises(ValueError):
        reader.read_decision_exchange("eval-0", req)
    assert reads == ([ref["key"]] if fault == "not_an_object" else [])
    assert not list(tmp_path.rglob("saved/*.json"))


@pytest.mark.parametrize("first,second,expected", [
    (SystemExit(71), KeyboardInterrupt(72), 71),
    (KeyboardInterrupt(71), SystemExit(72), 71),
    (OSError("write failed"), KeyboardInterrupt(72), 72),
    (OSError("write failed"), SystemExit(72), 72),
])
def test_first_stop_request_survives_a_second_fault_in_recovery(tmp_path, first, second, expected):
    objects = LocalObjectStore(tmp_path)
    journal = WorkflowJournal(objects, "batch", "run")
    put = objects.put
    attempts = []

    def stop(key, data):
        if "/saved/" in key:
            attempts.append(key)
            raise first if len(attempts) == 1 else second
        put(key, data)

    objects.put = stop
    index = {}
    with pytest.raises((KeyboardInterrupt, SystemExit)) as caught:
        journal.save("wire-eval-0", {"private": "original"}, index=index)
    assert caught.value is (first if expected == 71 else second)
    assert caught.value.args == (expected,)
    assert len(attempts) == 2 and not index
    assert set(journal.recovery_fields()["unindexed"]) == {"wire-eval-0"}
