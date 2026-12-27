"""Synthetic offline CMS transport tests. No production keys or work."""

from datetime import datetime, timedelta, timezone
import hashlib

import pytest

pytest.importorskip("cryptography", minversion="44.0.0")
from cryptography import x509
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import ec, rsa
from cryptography.x509.oid import NameOID

from tools.miner_training import envelope


def recipient(name, key):
    subject = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, name)])
    now = datetime.now(timezone.utc)
    cert = (x509.CertificateBuilder().subject_name(subject).issuer_name(subject)
            .public_key(key.public_key()).serial_number(x509.random_serial_number())
            .not_valid_before(now - timedelta(minutes=1)).not_valid_after(now + timedelta(minutes=5))
            .sign(key, hashes.SHA256()))
    return cert.public_bytes(serialization.Encoding.DER).hex(), key


@pytest.fixture
def keys():
    return [recipient(name, rsa.generate_private_key(public_exponent=65537, key_size=2048))
            for name in ("first", "second")]


def test_roundtrip_and_wrong_key(keys):
    (cert, key), (other_cert, other_key) = keys
    work = {"tasks": [{"prompt": "synthetic private example", "n": 3}], "flag": True}
    envelope.validate_recipient(cert)
    blob = envelope.seal(work, cert)
    assert b"synthetic private example" not in blob
    assert envelope.unseal(blob, cert, key) == work
    assert envelope.seal(work, cert) != blob
    with pytest.raises(ValueError, match="key mismatch"):
        envelope.unseal(blob, cert, other_key)
    with pytest.raises(ValueError, match="invalid envelope"):
        envelope.unseal(blob, other_cert, other_key)


def test_tamper_and_bounds(keys, monkeypatch):
    (cert, key), _ = keys
    blob = envelope.seal({"tasks": ["synthetic"]}, cert)
    # The ticket authenticates the entire ciphertext before decryption.
    changed = bytes([blob[0] ^ 1]) + blob[1:]
    assert hashlib.sha256(changed).digest() != hashlib.sha256(blob).digest()
    with pytest.raises(ValueError, match="invalid envelope"):
        envelope.unseal(changed, cert, key)
    monkeypatch.setattr(envelope, "MAX_WORK", 8)
    with pytest.raises(ValueError, match="work too large"):
        envelope.seal({"a": "too long"}, cert)
    monkeypatch.setattr(envelope, "MAX_ENVELOPE", len(blob) - 1)
    with pytest.raises(ValueError, match="envelope size"):
        envelope.unseal(blob, cert, key)


def test_invalid_recipients_and_work(keys):
    (cert, _), _ = keys
    for invalid in ("", "00", "a", " 00", "0" * (2 * envelope.MAX_CERT + 2)):
        with pytest.raises(ValueError, match="certificate"):
            envelope.validate_recipient(invalid)
    ec_cert, _ = recipient("ec", ec.generate_private_key(ec.SECP256R1()))
    weak_cert, _ = recipient("weak", rsa.generate_private_key(public_exponent=65537, key_size=1024))
    for invalid in (ec_cert, weak_cert):
        with pytest.raises(ValueError, match="RSA key"):
            envelope.validate_recipient(invalid)
    for invalid in ([], {"x": float("nan")}, {"x": object()}, {1: "x"}, {"x": (1, 2)}):
        with pytest.raises(ValueError, match="invalid work"):
            envelope.seal(invalid, cert)
