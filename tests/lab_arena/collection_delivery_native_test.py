"""Real native digest delivery with fabricated markers and an isolated PostgreSQL database."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
import json

import pytest

from lab_arena.store import ArenaStoreError, PsycopgTransport
from scripts import collection_delivery_native as delivery
from tests.lab_arena.collection_funding_concentration_pg_test import (  # noqa: F401
    current, db, fund, funding, install, pool, ranked_pool, replica,
)
from tests.lab_arena.collection_v3_governor_pg_test import capacity


@pytest.fixture
def markers(tmp_path):
    root = tmp_path.resolve()
    a, b = root / "sender", root / "receiver"
    delivery.key(a)
    delivery.key(b)
    packet = root / "packet"
    pin = delivery.prepare(packet, a / "public.der", b / "public.der")["manifest_sha256"]
    return packet, pin, a / "key.pem", b / "key.pem"


def test_no_rehearsal_or_inference(markers):
    from scripts import collection_delivery, collection_queue_receipts
    path, pin, a, b = markers
    with pytest.raises(ValueError):
        delivery.prepare(path.parent / "same", a.with_name("public.der"), a.with_name("public.der"))
    with pytest.raises((ValueError, KeyError)):
        collection_delivery._check(path, pin)
    for marker in path.glob("*.json"):
        with pytest.raises(ValueError):
            collection_queue_receipts.review([marker])
    (path / "7.json").write_bytes((path / "6.json").read_bytes())
    with pytest.raises(ValueError, match="marker"):
        delivery.issue(path, pin, a, None)


@pytest.fixture
def operator(funding, markers):
    p = funding
    install(p, 932)
    install(p, 1273)
    with closing(PsycopgTransport(lambda: p.driver.connect(**p.dsn))) as gateway:
        with pytest.raises(ArenaStoreError, match="no rows"):
            delivery._call(gateway, "status", markers[1])
        p.sql("insert into public.collection_excluded_delivery(study,manifest_sha256,issue_until) "
              "values(%s,%s,now()+interval '1 hour')", (delivery.CARD, markers[1]), owner=True)
        yield gateway


def test_funded_once_without_job_or_credits(operator, markers, funding):
    packet, pin, sender, receiver = markers
    p = funding
    before = p.sql("select array[(select count(*) from collection_jobs),"
                   "(select count(*) from collection_calls),(select count(*) from collection_governed_jobs)]",
                   owner=True)
    with pytest.raises(ValueError, match="custodian"):
        delivery.issue(packet, pin, receiver, operator)
    with pytest.raises(ArenaStoreError, match="no current funded"):
        delivery.issue(packet, pin, sender, operator)
    assert delivery._call(operator, "status", pin)["state"] == "ready"
    fund(p, 13, "cohort", 100_000)
    assert capacity(p, epoch=400)
    state = delivery.issue(packet, pin, sender, operator)
    assert state["claim"]["research_room_microusd"] > 0 and state["claim"]["provider_room_microusd"] == 100_000
    with pytest.raises(ArenaStoreError, match="spent"):
        delivery._call(operator, "issue", pin)
    with pytest.raises(ValueError, match="custodian"):
        delivery.accept(packet, pin, sender)
    sender_file = packet / "sent.json"
    original = sender_file.read_bytes()
    issue = json.loads(original)
    assert len(issue["receipts"]) == 12
    issue["receipts"][6] = issue["receipts"][7]
    sender_file.write_bytes(delivery._wire(issue))
    with pytest.raises(ValueError, match="wrong signed"):
        delivery.accept(packet, pin, receiver)
    sender_file.write_bytes(original)
    assert delivery.accept(packet, pin, receiver)["native_confirmed"] is False
    with pytest.raises(ValueError, match="already"):
        delivery.accept(packet, pin, receiver)
    with pytest.raises(ValueError, match="native return"):
        delivery.verify(packet, pin, db=operator)
    class LostAck:
        def rpc(self, function, params):
            result = operator.rpc(function, params)
            if params["p_action"] == "redeem":
                raise TimeoutError("response lost after commit")
            return result

    with pytest.raises(TimeoutError):
        delivery.verify(packet, pin, db=LostAck(), redeem=True)
    review = delivery.verify(packet, pin, db=operator)
    assert review == delivery.verify(packet, pin, db=operator)
    assert review["verified_receipts"] == 12 and review["model_calls"] == review["max_spend_microusd"] == 0
    assert review["routes"] == {"decision": 4, "chat": 4, "auto": 4}
    assert review["native_confirmed"] and not review["training"] and not review["evaluation"]
    with pytest.raises(ValueError, match="consumed"):
        delivery.verify(packet, pin, db=operator, redeem=True)
    before2 = p.sql("select array[(select count(*) from collection_jobs),"
                    "(select count(*) from collection_calls),(select count(*) from collection_governed_jobs)]",
                    owner=True)
    assert before == before2
    file = packet / "received.json"
    data = json.loads(file.read_bytes())
    data["receipts"][3] = data["receipts"][2]
    file.write_bytes(delivery._wire(data))
    with pytest.raises(ValueError, match="wrong signed"):
        delivery.verify(packet, pin, db=operator)


def test_acl_expiry_and_state_races(operator, markers, funding):
    p, (packet, pin, sender, receiver) = funding, markers
    rpc = "public.collection_excluded_delivery_v1(text,text,text)"
    for role in ("anon", "authenticated", "service_role", "arena_queue_priority", "lab_arena_service"):
        assert p.sql("select has_function_privilege(%s,%s,'EXECUTE')", (role, rpc), owner=True) == (
            role == "lab_arena_service")
        assert not p.sql("select has_table_privilege(%s,'public.collection_excluded_delivery',"
                         "'SELECT,INSERT,UPDATE,DELETE,TRUNCATE')", (role,), owner=True)
    assert not p.sql("select has_schema_privilege('lab_arena_owner','public','create')", owner=True)
    with pytest.raises(ArenaStoreError, match="no rows"):
        delivery._call(operator, "status", "0"*64)
    with pytest.raises(ArenaStoreError, match="no rows"):
        delivery._call(operator, "redeem", pin, "0"*64)
    fund(p, 13, "cohort", 100_000)
    assert capacity(p, epoch=400)
    replica(p, "update collection_epoch_capacity set validated_at=now()-interval '6 minutes' where epoch=400")
    with pytest.raises(ArenaStoreError, match="funded"):
        delivery.issue(packet, pin, sender, operator)
    assert capacity(p, epoch=401)

    def contest(action, proof):
        try:
            return delivery._call(operator, action, pin, proof)
        except ArenaStoreError as error:
            assert "spent" in str(error) or "no rows" in str(error)
            return None

    for command, proof in [("issue", None), ("redeem", "f"*64)]:
        with ThreadPoolExecutor(max_workers=4) as workers:
            results = list(workers.map(lambda _: contest(command, proof), range(4)))
        assert sum(bool(r) for r in results) == 1
    assert delivery._call(operator, "status", pin)["receipt_sha256"] == "f"*64


def test_unpriced_or_unknown_wallet_not_funding(operator, markers, funding, monkeypatch):
    packet, pin, sender, receiver = markers
    p = funding
    assert capacity(p, epoch=400)
    fund(p, 7, "no-credit", 0)
    fund(p, 8, "unvaulted", 5000, vaulted=False)
    with pytest.raises(ArenaStoreError, match="funded"):
        delivery.issue(packet, pin, sender, operator)
    fund(p, 9, "later", 5000)
    active = delivery.issue(packet, pin, sender, operator)
    monkeypatch.setattr(delivery.time, "time", lambda: active["claim"]["expires"])
    with pytest.raises(ValueError, match="acknowledgement"):
        delivery.accept(packet, pin, receiver)
    assert not (packet / "received.json").exists()


def test_committed_issue_without_ack_is_never_reissued(operator, markers, funding):
    packet, pin, sender, receiver = markers
    fund(funding, 14, "new", 5000)
    assert capacity(funding, epoch=400)

    class LostAck:
        def rpc(self, function, params):
            operator.rpc(function, params)
            raise TimeoutError("response lost after commit")

    with pytest.raises(TimeoutError):
        delivery.issue(packet, pin, sender, LostAck())
    assert not (packet / "sent.json").exists()
    first = delivery._call(operator, "status", pin)
    assert first["state"] == "issued" and first["receipt_sha256"] is None
    with pytest.raises(ArenaStoreError, match="spent"):
        delivery.issue(packet, pin, sender, operator)
    assert delivery._call(operator, "status", pin) == first
    with pytest.raises(FileNotFoundError):
        delivery.accept(packet, pin, receiver)


def test_native_operator_refuses_wrong_service_identity_before_claim(monkeypatch):
    from unittest.mock import Mock
    from lab_arena import store

    db = Mock()
    db.rpc.return_value = {"schema_version": store.WHOAMI_SCHEMA_VERSION, "current_user": "other",
                           "rolsuper": False, "rolbypassrls": False, "rolcanlogin": False}
    monkeypatch.setenv("LAB_ARENA_SUPABASE_URL", "http://localhost")
    monkeypatch.setenv("LAB_ARENA_SERVICE_KEY", "test")
    monkeypatch.setattr(store, "PostgrestTransport", lambda *a, **kw: db)
    with pytest.raises(store.ArenaRoleError):
        delivery._database()
    db.rpc.assert_called_once_with("lab_arena_whoami", {})
    db.close.assert_called_once_with()


def test_gateway_whitelist_has_native_delivery():
    from lab_arena import store

    assert store.FUNCTION_SIGNATURES[delivery.RPC] == (
        ("p_action", "text"), ("p_pin", "text"), ("p_receipt", "text"))
