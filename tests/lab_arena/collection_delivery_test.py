"""Offline packets cannot be selected, counted as collection or billed."""
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json

import pytest

from lab_arena.contracts import canonical_json, document_hash
from lab_arena.signing import LocalSigner, sign_document
from scripts import collection_delivery as delivery, collection_queue_receipts as receipts
from tools.miner_training import draw, practice


def test_delivery_rehearsal_and_independent_replay(tmp_path, capsys, monkeypatch):
    def offline(*args, **kwargs):
        pytest.fail("offline rehearsal tried to use a service")

    monkeypatch.setattr("socket.socket.connect", offline)
    root = tmp_path / "test"
    receipts.main(["--rehearse-delivery", str(root)])
    result = json.loads(capsys.readouterr().out)
    pin = result["manifest_sha256"]
    assert sha256((root / "manifest.json").read_bytes()).hexdigest() == pin
    assert result == dict(manifest_sha256=pin, routes={"decision": 4, "chat": 4, "auto": 4},
                          mode="offline-rehearsal", verified_packets=12, native_deliveries=0,
                          model_calls=0, dispatchable_requests=0, max_spend_microusd=0)
    receipts.main(["--verify-delivery", pin, str(root)])
    assert json.loads(capsys.readouterr().out) == result
    assert all(p.stat().st_mode & 0o077 == 0 for p in root.iterdir())
    manifest = json.loads((root / "manifest.json").read_bytes())
    assert len({slot["packet_sha256"] for slot in manifest["slots"]}) == 12
    for i, slot in enumerate(manifest["slots"]):
        raw = (root / f"{i}.json").read_bytes()
        assert sha256(raw).hexdigest() == slot["packet_sha256"]
        assert json.loads(raw)["excluded_from"] == ["training", "evaluation"]
        with pytest.raises(ValueError):
            draw.workflow_case(json.loads(raw))
        with pytest.raises(TypeError):
            practice.encode(None, json.loads(raw))
    # No paid roster or training inputs can be derived from the proof.
    for path in root.iterdir():
        with pytest.raises(ValueError):
            receipts.review([path])
    for args in (["--rehearse-delivery"], ["--verify-delivery", "f" * 64],
                 ["--verify-delivery", pin, "--progress", "--local-port", "1", "--ca-file", "x"],
                 ["--verify-delivery", pin, str(root)]):
        with pytest.raises(SystemExit):
            receipts.main([*args, str(root)])
    assert not capsys.readouterr().out


def test_interruption_keeps_original_pin_and_no_success(tmp_path, monkeypatch, capsys):
    root = tmp_path / "partial"
    record = delivery.record

    def interrupt(directory, pin, proof, **kw):
        if delivery.RECEIVED in proof:
            raise KeyboardInterrupt()
        record(directory, pin, proof, **kw)

    monkeypatch.setattr(delivery, "record", interrupt)
    with pytest.raises(KeyboardInterrupt):
        receipts.main(["--rehearse-delivery", str(root)])
    output = capsys.readouterr()
    pin = sha256((root / "manifest.json").read_bytes()).hexdigest()
    assert not output.out and output.err.strip().endswith(pin)
    original = (root / "sent.json").read_bytes()
    for flags in (["--verify-delivery", pin], ["--rehearse-delivery"]):
        with pytest.raises(SystemExit):
            receipts.main([*flags, str(root)])
        assert not capsys.readouterr().out
    assert not (root / "received.json").exists() and (root / "sent.json").read_bytes() == original


def _pin(signer):
    return dict(der=signer.public_key_der.hex(), hash=signer.public_key_hash)


@pytest.fixture
def handoff(tmp_path, monkeypatch):
    monkeypatch.setattr(delivery.time, "time", lambda: 110)
    sender, receiver = LocalSigner.generate(), LocalSigner.generate()
    manifest = delivery._manifest(_pin(sender), _pin(receiver), "a" * 64, 100)
    raw = canonical_json(manifest).encode()
    pin = sha256(raw).hexdigest()
    receipts._publish(tmp_path / "manifest.json", raw)
    for i, packet in enumerate(delivery._packets(manifest["nonce"])):
        receipts._publish(tmp_path / f"{i}.json", canonical_json(packet).encode())
    return tmp_path, pin, sender, receiver


def signed(handoff, sent_at=101, received_at=105):
    _, pin, sender, receiver = handoff
    sent = sign_document(sender, delivery._proof(pin, sent_at), hash_field=delivery.SENT)
    received = sign_document(receiver, delivery._proof(pin, received_at, sent), hash_field=delivery.RECEIVED)
    return sent, received


def test_exactly_once_and_interrupted_handoff(handoff):
    root, pin, *_ = handoff
    sent, received = signed(handoff)
    with pytest.raises(FileNotFoundError):
        delivery.record(root, pin, received, now=110)
    delivery.record(root, pin, sent, now=110)
    with pytest.raises(FileNotFoundError):
        delivery.review(root, pin)
    with pytest.raises(ValueError, match="overwrite"):
        delivery.record(root, pin, sent, now=110)
    _, other = signed(handoff, sent_at=102)
    with pytest.raises(ValueError):
        delivery.record(root, pin, other, now=110)

    def resume(_):
        try:
            delivery.record(root, pin, received, now=999)
        except ValueError as e:
            assert "overwrite" in str(e)
            return 0
        return 1

    with ThreadPoolExecutor(max_workers=4) as pool:
        assert sum(pool.map(resume, range(8))) == 1
    assert delivery.review(root, pin)["verified_packets"] == 12


@pytest.mark.parametrize("at,ack,now", [
    (99, 101, 110), (105, 104, 110), (True, 105, 110), (101, 105.0, 110),
    (101, 111, 110), (101, 700, 701), (102, 110, 700), (101, 101, 100),
])
def test_window_and_time_types(handoff, at, ack, now):
    root, pin, *_ = handoff
    sent, received = signed(handoff, at, ack)
    with pytest.raises(ValueError):
        delivery.record(root, pin, sent, now=now)
        delivery.record(root, pin, received, now=now)
    assert not (root / "received.json").exists()


@pytest.mark.parametrize("pos", range(12))
def test_receiver_recomputes_every_packet_from_exact_bytes(handoff, pos):
    root, pin, *_ = handoff
    sent, received = signed(handoff)
    delivery.record(root, pin, sent, now=110)
    packet = root / f"{pos}.json"
    packet.write_bytes(packet.read_bytes() + b"\n")
    with pytest.raises(ValueError, match="differs"):
        delivery.record(root, pin, received, now=110)
    assert not (root / "received.json").exists()


@pytest.mark.parametrize("change", [
    {"model": "model"}, {"provider": "provider"}, {"max_spend_microusd": 1},
    {"dispatch": 0}, {"emissions_bps": True}, {"training": True}, {"evaluation": True},
    {"domain": "live"}, {"claim": "anything"}, {"expires": 1700}, {"attempt": 2},
    {"slots": []}, {"study": "other"}, {"new_field": 0},
])
def test_new_digest_cannot_change_the_protocol(handoff, change):
    root, pin, sender, _ = handoff
    file = root / "manifest.json"
    raw = canonical_json({**json.loads(file.read_bytes()), **change}).encode()
    file.write_bytes(raw)
    replacement = sha256(raw).hexdigest()
    for key in (pin, replacement):
        proof = sign_document(sender, delivery._proof(key, 101), hash_field=delivery.SENT)
        with pytest.raises(ValueError):
            delivery.record(root, key, proof, now=110)


def test_sender_receiver_and_scope_are_independent(handoff):
    root, pin, sender, receiver = handoff
    sent, received = signed(handoff)
    with pytest.raises(ValueError):
        delivery._manifest(_pin(sender), _pin(sender), "a" * 64, 100)
    wrong_sender = sign_document(receiver, delivery._proof(pin, 101), hash_field=delivery.SENT)
    for proof in [wrong_sender, {**sent, "at": 102}, {**sent, "at": True}]:
        with pytest.raises(ValueError):
            delivery.record(root, pin, proof, now=110)
    delivery.record(root, pin, sent, now=110)
    wrong_role = sign_document(sender, delivery._proof(pin, 105, sent), hash_field=delivery.RECEIVED)
    extra = dict(delivery._proof(pin, 105, sent), claim="approved")
    del extra[delivery.RECEIVED]
    extra[delivery.RECEIVED] = document_hash(extra)
    for proof in [wrong_role, {**received, "signature": sent["signature"]},
                  sign_document(receiver, extra, hash_field=delivery.RECEIVED)]:
        with pytest.raises(ValueError):
            delivery.record(root, pin, proof, now=110)
    delivery.record(root, pin, received, now=110)
    original = root / "sent.json"
    original.write_bytes(b'{"at":101,' + original.read_bytes()[1:])
    with pytest.raises(ValueError):
        delivery.review(root, pin)
