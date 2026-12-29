"""Single-use SN71 transport of 12 excluded markers, without inference or payable work.

Each custodian generates a dedicated P-256 identity outside the transferable
bundle. Only the normal gateway database role may claim or redeem. Successful
offline verification alone cannot attest that a native transaction committed.
"""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import secrets
import time

from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import ec

from lab_arena import signing
from lab_arena.contracts import document_hash
from scripts.collection_delivery import ROUTES, _read, _wire
from scripts.collection_queue_receipts import _publish
from scripts.collection_review import read_file
from tools.miner_training.custody import check_pin
from tools.miner_training.screen import digest, fields, require

CARD = "sn71-glimmer-delivery-2026-12-29"
DOMAIN = "sn71.glimmer.excluded-native.v1"
RPC = "collection_excluded_delivery_v1"
SENT, RECEIVED = "excluded_native_sender_hash", "excluded_native_receiver_hash"


def _hash(data):
    return sha256(data).hexdigest()


def _public(key):
    return key.public_key().public_bytes(
        serialization.Encoding.DER, serialization.PublicFormat.SubjectPublicKeyInfo
    )


def _pin(der):
    pin = dict(der=der.hex(), hash=signing.public_key_hash(der))
    check_pin(pin)
    return pin


def _private(path):
    require(path.resolve() == path.absolute() and not path.is_symlink(), "unsafe directory")
    require(not any((p / ".git").exists() for p in (path, *path.parents)), "keep material outside Git")


def key(path):
    _private(path)
    path.mkdir(mode=0o700)
    one = ec.generate_private_key(ec.SECP256R1())
    _publish(path / "key.pem", one.private_bytes(
        serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8, serialization.NoEncryption()
    ))
    _publish(path / "public.der", _public(one))
    return dict(public_key_hash=signing.public_key_hash(_public(one)))


def _markers(nonce):
    for route in ROUTES:
        for i in range(4):
            yield _wire(dict(domain=DOMAIN, study=CARD, nonce=digest(nonce), route=route,
                             ordinal=i, excluded_from=["training", "evaluation"]))


def _manifest(sender, receiver, nonce):
    require(check_pin(sender) != check_pin(receiver), "independent role keys required")
    slots = [dict(slot=i, route=ROUTES[i // 4], packet_sha256=_hash(raw))
             for i, raw in enumerate(_markers(nonce))]
    return dict(domain=DOMAIN, study=CARD, nonce=nonce, sender=sender, receiver=receiver,
                slots=slots, attempt=1, max_spend_microusd=0, emissions_bps=0,
                model_calls=0, training=False, evaluation=False)


def prepare(root, sender_der, receiver_der):
    _private(root)
    pins = [_pin(read_file(p, maximum=256, private=False)) for p in (sender_der, receiver_der)]
    manifest = _manifest(*pins, secrets.token_hex(32))
    root.mkdir(mode=0o700)
    _publish(root / "manifest.json", _wire(manifest))
    for i, raw in enumerate(_markers(manifest["nonce"])):
        _publish(root / f"{i}.json", raw)
    return dict(manifest_sha256=_hash(_wire(manifest)), markers=12, issued=False)


def _check(root, pin):
    _private(root)
    allowed = {"manifest.json", "sent.json", "received.json", *(f"{i}.json" for i in range(12))}
    require(all(p.name in allowed and p.is_file() and not p.is_symlink() for p in root.iterdir()),
            "unrecognized bundle member")
    value = _read(root / "manifest.json")
    require(_hash(_wire(value)) == digest(pin), "unreviewed input")
    manifest = _manifest(value["sender"], value["receiver"], value["nonce"])
    require(_wire(value) == _wire(manifest), "wrong scope")
    for i, raw in enumerate(_markers(value["nonce"])):
        require(read_file(root / f"{i}.json", maximum=1024) == raw, "wrong marker")
    return manifest


class _Custodian(signing.ArenaSigner):
    """Dedicated marker key. Never load the Arena or miner signing credentials."""
    def __init__(self, root, path, approved):
        _private(path)
        require(not path.is_relative_to(root), "keep the signing key outside the packet")
        self._key = serialization.load_pem_private_key(read_file(path, maximum=1024), password=None)
        require(isinstance(self._key, ec.EllipticCurvePrivateKey)
                and _public(self._key) == check_pin(approved), "wrong custodian")
        self.public_key_der = _public(self._key)

    def sign(self, message):
        require(message.startswith(((SENT + ":").encode(), (RECEIVED + ":").encode())), "wrong domain")
        return self._key.sign(message, ec.ECDSA(hashes.SHA256()))


def _proof(body, field):
    return {**body, field: document_hash(body)}


def _verify(proof, body, field, signer):
    require(_wire({k: v for k, v in proof.items() if k != "signature"}) == _wire(_proof(body, field)),
            "wrong signed scope")
    signing.verify_document_signature(proof, hash_field=field, public_key_der=check_pin(signer),
                                      expected_public_key_hash=signer["hash"])


def _sent(claim, pin, at, now, slot):
    fields(claim, "manifest_sha256 claim_id epoch opens expires research_room_microusd provider_room_microusd")
    digest(claim["claim_id"])
    require(claim["manifest_sha256"] == pin
            and all(type(n) is int and n > 0 for n in (at, claim["opens"], claim["expires"], claim["epoch"],
                                                       claim["research_room_microusd"], claim["provider_room_microusd"]))
            and claim["expires"] == claim["opens"] + 600 and claim["opens"] <= at < claim["expires"]
            and at <= now, "invalid or unfunded claim")
    return dict(domain=DOMAIN, study=CARD, claim_sha256=_hash(_wire(claim)), at=at, **slot)


def _read_sender(root, pin, manifest, now):
    sent = _read(root / "sent.json")
    fields(sent, "claim at receipts")
    require(type(sent["receipts"]) is list and len(sent["receipts"]) == 12, "incomplete issue")
    for slot, proof in zip(manifest["slots"], sent["receipts"], strict=True):
        _verify(proof, _sent(sent["claim"], pin, sent["at"], now, slot), SENT, manifest["sender"])
    return sent


def _ack(sent, slot, at, now):
    require(type(at) is int and sent["at"] <= at <= now and at < sent["claim"]["expires"],
            "invalid acknowledgement time")
    return dict(domain=DOMAIN, study=CARD, sender_sha256=_hash(_wire(sent)), at=at, **slot)


def _call(db, action, pin, receipt=None):
    value = db.rpc(RPC, dict(p_action=action, p_pin=digest(pin), p_receipt=receipt))
    fields(value, "state claim receipt_sha256")
    return value


def issue(root, pin, key_path, db):
    manifest = _check(root, pin)
    signer = _Custodian(root, key_path, manifest["sender"])
    require(not (root / "sent.json").exists() and not (root / "received.json").exists(), "already attempted")
    state = _call(db, "issue", pin)
    require(state["state"] == "issued" and state["receipt_sha256"] is None, "not issued")
    now = int(time.time())
    receipts = [signing.sign_document(signer, _proof(_sent(state["claim"], pin, now, now, slot), SENT),
                                      hash_field=SENT) for slot in manifest["slots"]]
    sent = dict(claim=state["claim"], at=now, receipts=receipts)
    _publish(root / "sent.json", _wire(sent))
    _read_sender(root, pin, manifest, now)
    return state


def accept(root, pin, key_path):
    manifest = _check(root, pin)
    signer = _Custodian(root, key_path, manifest["receiver"])
    now = int(time.time())
    sent = _read_sender(root, pin, manifest, now)
    require(not (root / "received.json").exists(), "already acknowledged")
    receipts = [signing.sign_document(signer, _proof(_ack(sent, slot, now, now), RECEIVED), hash_field=RECEIVED)
                for slot in manifest["slots"]]
    _publish(root / "received.json", _wire(dict(receipts=receipts)))
    return verify(root, pin)


def verify(root, pin, *, db=None, redeem=False):
    manifest = _check(root, pin)
    now = int(time.time())
    sent = _read_sender(root, pin, manifest, now)
    reply = _read(root / "received.json")
    fields(reply, "receipts")
    require(type(reply["receipts"]) is list and len(reply["receipts"]) == 12, "incomplete return")
    for slot, proof in zip(manifest["slots"], reply["receipts"], strict=True):
        _verify(proof, _ack(sent, slot, proof["at"], now), RECEIVED, manifest["receiver"])
    receipt = _hash(_wire(reply))
    if redeem:
        require(db is not None, "redemption needs native authority")
        recorded = _call(db, "status", pin)
        require(recorded["state"] == "issued" and _wire(recorded["claim"]) == _wire(sent["claim"]),
                "wrong or consumed claim")
        _call(db, "redeem", pin, receipt)
    if db is not None:
        recorded = _call(db, "status", pin)
        require(recorded["state"] == "redeemed" and _wire(recorded["claim"]) == _wire(sent["claim"])
                and recorded["receipt_sha256"] == receipt, "native return mismatch")
    return dict(study=CARD, manifest_sha256=pin, receipt_sha256=receipt, verified_receipts=12,
                routes={name: 4 for name in ROUTES}, native_confirmed=db is not None,
                model_calls=0, max_spend_microusd=0, emissions_bps=0, training=False, evaluation=False)


def _database():
    from lab_arena import store

    db = store.PostgrestTransport(os.environ["LAB_ARENA_SUPABASE_URL"],
                                  service_key=os.environ["LAB_ARENA_SERVICE_KEY"], timeout_seconds=20)
    try:
        store.ArenaStore(db).require_service_role()
    except BaseException:
        db.close()
        raise
    return db


def main(argv=None):
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    sub.add_parser("key").add_argument("root", type=Path)
    prep = sub.add_parser("prepare")
    prep.add_argument("root", type=Path)
    for role in ("sender", "receiver"):
        prep.add_argument("--" + role + "-der", required=True, type=Path)
    for op in ("issue", "accept", "redeem", "verify", "status", "confirm"):
        cmd = sub.add_parser(op)
        if op != "status":
            cmd.add_argument("root", type=Path)
        cmd.add_argument("pin")
        if op in ("issue", "accept"):
            cmd.add_argument("--key", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.action == "key":
        result = key(args.root)
    elif args.action == "prepare":
        result = prepare(args.root, args.sender_der, args.receiver_der)
    elif args.action == "accept":
        result = accept(args.root, args.pin, args.key)
    elif args.action == "verify":
        result = verify(args.root, args.pin)
    else:
        db = _database()
        try:
            if args.action == "status":
                result = dict(_call(db, "status", args.pin), native_confirmed=False)
            elif args.action == "issue":
                result = issue(args.root, args.pin, args.key, db)
            else:
                result = verify(args.root, args.pin, db=db, redeem=args.action == "redeem")
        finally:
            db.close()
    print(json.dumps(result, sort_keys=True))


if __name__ == "__main__":
    main()
