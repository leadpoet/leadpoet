"""Offline CMS transport to a verifier-approved, per-job supervisor certificate.

The caller must authenticate the ciphertext and work hashes against the signed
validator ticket before calling unseal. CMS EnvelopedData alone is not an
authenticity check. The private key belongs only to the measured supervisor.
"""

import json
import re

MAX_WORK = 16 * 1024 * 1024
MAX_CERT = 16 * 1024
MAX_ENVELOPE = MAX_WORK + 64 * 1024


def _certificate(recipient_der_hex):
    from cryptography import x509
    from cryptography.hazmat.primitives.asymmetric import rsa

    if (type(recipient_der_hex) is not str or not 0 < len(recipient_der_hex) <= 2 * MAX_CERT
            or len(recipient_der_hex) % 2 or not re.fullmatch(r"[0-9a-fA-F]+", recipient_der_hex)):
        raise ValueError("invalid recipient certificate")
    try:
        cert = x509.load_der_x509_certificate(bytes.fromhex(recipient_der_hex))
        key = cert.public_key()
    except Exception:
        raise ValueError("invalid recipient certificate") from None
    if not isinstance(key, rsa.RSAPublicKey) or not 2048 <= key.key_size <= 8192:
        raise ValueError("invalid recipient RSA key")
    return cert


def validate_recipient(recipient_der_hex: str) -> None:
    """Check certificate shape and key size. Approval is the caller's responsibility."""
    _certificate(recipient_der_hex)


def _encode(work):
    if type(work) is not dict:
        raise ValueError("invalid work")
    try:
        data = json.dumps(work, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    except (TypeError, ValueError, RecursionError):
        raise ValueError("invalid work") from None
    if len(data) > MAX_WORK:
        raise ValueError("work too large")
    if json.loads(data) != work:
        raise ValueError("invalid work")
    return data


def seal(work: dict, recipient_der_hex: str) -> bytes:
    from cryptography.hazmat.primitives.ciphers import algorithms
    from cryptography.hazmat.primitives.serialization import Encoding, pkcs7

    cert = _certificate(recipient_der_hex)
    data = _encode(work)
    blob = (pkcs7.PKCS7EnvelopeBuilder().set_data(data).add_recipient(cert)
            .set_content_encryption_algorithm(algorithms.AES256)
            .encrypt(Encoding.DER, [pkcs7.PKCS7Options.Binary]))
    if len(blob) > MAX_ENVELOPE:
        raise ValueError("envelope too large")
    return blob


def unseal(blob: bytes, recipient_der_hex: str, key) -> dict:
    """Decrypt only after the caller verifies the signed ciphertext hash."""
    from cryptography.hazmat.primitives.asymmetric import rsa
    from cryptography.hazmat.primitives.serialization import pkcs7

    if type(blob) is not bytes or not 0 < len(blob) <= MAX_ENVELOPE:
        raise ValueError("invalid envelope size")
    cert = _certificate(recipient_der_hex)
    if (not isinstance(key, rsa.RSAPrivateKey)
            or key.public_key().public_numbers() != cert.public_key().public_numbers()):
        raise ValueError("supervisor key mismatch")
    try:
        data = pkcs7.pkcs7_decrypt_der(blob, cert, key, [])
        if len(data) > MAX_WORK:
            raise ValueError
        work = json.loads(data)
        if _encode(work) != data:
            raise ValueError
    except Exception:
        raise ValueError("invalid envelope content") from None
    return work
