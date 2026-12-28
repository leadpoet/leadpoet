"""Excluded Glimmer transport fixtures. No paid slots, launch, claim or external data.

The sender commits once to all twelve original byte strings. The receiver
re-reads them and acknowledges that exact signed commitment. A partial directory
is evidence of interruption, never permission to repeat a handoff.
"""
from hashlib import sha256
import json
import secrets
import time

from lab_arena.contracts import canonical_json, document_hash
from lab_arena.signing import LocalSigner, sign_document, verify_document_signature
from scripts.collection_queue_receipts import _publish
from scripts.collection_review import read_file
from tools.miner_training.custody import check_pin
from tools.miner_training.screen import digest, require

STUDY = "sn71-glimmer-miner-adapter-2026-12-26"
DOMAIN = "sn71.glimmer.excluded-rehearsal.v1"
ROUTES = ("decision", "chat", "auto")
SENT = "excluded_sender_hash"
RECEIVED = "excluded_receiver_hash"


def _wire(value):
    return canonical_json(value).encode()


def _read(path):
    raw = read_file(path, maximum=16384)
    value = json.loads(raw.decode())
    require(isinstance(value, dict) and _wire(value) == raw, "expected one canonical object")
    return value


def _packets(nonce):
    for route in ROUTES:
        for ordinal in range(4):
            yield dict(domain=DOMAIN, nonce=nonce, route=route, ordinal=ordinal,
                       excluded_from=["training", "evaluation"])


def _manifest(sender, receiver, nonce, opens):
    require(type(opens) is int and opens > 0, "invalid opening")
    require(check_pin(sender) != check_pin(receiver), "distinct transport keys required")
    slots = [dict(slot=i, route=packet["route"], packet_sha256=sha256(_wire(packet)).hexdigest())
             for i, packet in enumerate(_packets(digest(nonce)))]
    return dict(domain=DOMAIN, study=STUDY, sender=sender, receiver=receiver, nonce=nonce,
                opens=opens, expires=opens + 600, attempt=1, slots=slots,
                claim=None, model=None, provider=None, max_spend_microusd=0,
                emissions_bps=0, dispatch=False, training=False, evaluation=False)


def _check(root, pin):
    manifest = _read(root / "manifest.json")
    require(sha256(_wire(manifest)).hexdigest() == digest(pin), "unrecognized rehearsal")
    expected = _manifest(manifest["sender"], manifest["receiver"], manifest["nonce"], manifest["opens"])
    require(_wire(manifest) == _wire(expected), "different delivery scope")
    for slot in expected["slots"]:
        raw = read_file(root / f'{slot["slot"]}.json', maximum=1024)
        require(sha256(raw).hexdigest() == slot["packet_sha256"], "packet differs from roster")
    return expected


def _proof(pin, at, sent=None):
    body = dict(domain=DOMAIN, manifest_sha256=pin, at=at)
    if sent is not None:
        body["sender_receipt"] = document_hash(sent)
    field = SENT if sent is None else RECEIVED
    return {**body, field: document_hash(body)}


def _verify(manifest, pin, proof, now, sent=None):
    field, role = (SENT, "sender") if sent is None else (RECEIVED, "receiver")
    at = proof.get("at")
    start = manifest["opens"] if sent is None else sent["at"]
    require(type(at) is int and start <= at <= now and at < manifest["expires"], "invalid receipt time")
    body = {k: v for k, v in proof.items() if k != "signature"}
    require(_wire(body) == _wire(_proof(pin, at, sent)), "wrong receipt scope")
    key = manifest[role]
    verify_document_signature(proof, hash_field=field, public_key_der=check_pin(key),
                              expected_public_key_hash=key["hash"])


def record(root, pin, proof, *, now):
    """Append only. Late reconciliation of timely evidence cannot start a new attempt."""
    require(type(now) is int and type(proof) is dict, "invalid observation")
    manifest = _check(root, pin)
    if SENT in proof:
        require(now < manifest["expires"], "expired handoff")
        _verify(manifest, pin, proof, now)
        _publish(root / "sent.json", _wire(proof))
    else:
        sent = _read(root / "sent.json")
        _verify(manifest, pin, sent, now)
        _verify(manifest, pin, proof, now, sent)
        _publish(root / "received.json", _wire(proof))


def review(root, pin):
    """Verify only. The caller supplies the pin independently of the receipt directory."""
    manifest = _check(root, pin)
    now = int(time.time())
    sent = _read(root / "sent.json")
    _verify(manifest, pin, sent, now)
    _verify(manifest, pin, _read(root / "received.json"), now, sent)
    return dict(manifest_sha256=pin, mode="offline-rehearsal", verified_packets=len(manifest["slots"]),
                routes={lane: 4 for lane in ROUTES}, native_deliveries=0, model_calls=0,
                dispatchable_requests=0, max_spend_microusd=0)


def rehearse(root, *, opened=None):
    """Run both roles locally with throwaway keys. No claim of independent custody."""
    def key(signer):
        return dict(der=signer.public_key_der.hex(), hash=signer.public_key_hash)

    sender, receiver = LocalSigner.generate(), LocalSigner.generate()
    opens = int(time.time())
    manifest = _manifest(key(sender), key(receiver), secrets.token_hex(32), opens)
    pin = sha256(_wire(manifest)).hexdigest()
    root.mkdir(mode=0o700)
    _publish(root / "manifest.json", _wire(manifest))
    if opened is not None:
        opened(pin)
    for i, packet in enumerate(_packets(manifest["nonce"])):
        _publish(root / f"{i}.json", _wire(packet))
    _check(root, pin)
    sent = sign_document(sender, _proof(pin, opens), hash_field=SENT)
    record(root, pin, sent, now=int(time.time()))
    _check(root, pin)
    received = sign_document(receiver, _proof(pin, int(time.time()), sent), hash_field=RECEIVED)
    record(root, pin, received, now=int(time.time()))
    return review(root, pin)
