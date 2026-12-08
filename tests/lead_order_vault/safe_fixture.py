"""Deterministic Safe-owner signatures for endpoint-registry tests."""

from __future__ import annotations

from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import ec, utils

from lead_order_vault import chain
from lead_order_vault import endpoint_registry


_CURVE_ORDER = 0xFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFEBAAEDCE6AF48A03BBFD25E8CD0364141


def _compressed(key: ec.EllipticCurvePrivateKey) -> bytes:
    return key.public_key().public_bytes(
        serialization.Encoding.X962,
        serialization.PublicFormat.CompressedPoint,
    )


def _owner(key: ec.EllipticCurvePrivateKey) -> str:
    public = key.public_key().public_bytes(
        serialization.Encoding.X962,
        serialization.PublicFormat.UncompressedPoint,
    )
    return "0x" + chain.keccak256(public[1:])[-20:].hex()


def keys() -> list[ec.EllipticCurvePrivateKey]:
    """Return stable, sorted secp256k1 test keys."""

    values = [ec.derive_private_key(seed, ec.SECP256K1()) for seed in (0x12345, 0x67890)]
    return sorted(values, key=_compressed)


def owners(keyset: list[ec.EllipticCurvePrivateKey]) -> list[str]:
    """Return the Safe owner addresses in the canonical ascending order."""

    return sorted(_owner(key) for key in keyset)


def _recoverable(key: ec.EllipticCurvePrivateKey, digest: bytes) -> str:
    r, s = utils.decode_dss_signature(
        key.sign(digest, ec.ECDSA(utils.Prehashed(hashes.SHA256())))
    )
    s = min(s, _CURVE_ORDER - s)
    for v in (27, 28):
        candidate = r.to_bytes(32, "big") + s.to_bytes(32, "big") + bytes([v])
        if chain.recover(digest, candidate) == _compressed(key):
            return candidate.hex()
    raise AssertionError("could not recover Safe signature")


def sign(keyset: list[ec.EllipticCurvePrivateKey], policy: dict) -> list[str]:
    """Sign a policy in Safe owner order as lowercase 130-hex RSV values."""

    digest = endpoint_registry.safe_message_hash(policy)
    by_owner = {_owner(key): key for key in keyset}
    return [_recoverable(by_owner[owner], digest) for owner in owners(keyset)]


__all__ = ["keys", "owners", "sign"]
