"""Check that a vault public key was issued by Phala's KMS to our app.

dstack's GetKey returns a key with a two-link signature chain:

* link 0: the app's root key signs ``LP("dstack-guest-v1-key-claim") ||
  LP(algorithm) || LP(domain) || LP(public_key)``.
* link 1: the KMS root key signs ``"dstack-kms-issued:" || app_id ||
  app_root_public_key``.

Both are 65-byte ``r || s || v`` secp256k1 signatures over keccak256. The KMS
root key is public on chain (``DstackKms.kmsInfo().k256Pubkey``), so anyone
can check that a vault key belongs to one app id, and that only builds the
app's on-chain owner approved can hold its private half.

The app root key is recovered from link 0 with plain curve math, then both
links are verified with ``cryptography``; recovery alone proves nothing.
"""

from __future__ import annotations

import http.client
import json
import struct
import urllib.request
from typing import Sequence

from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import ec, utils
from Crypto.Hash import keccak  # pycryptodome: requirements-verify.txt; the vault never imports this module

# secp256k1
_P = 0xFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFEFFFFFC2F
_N = 0xFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFEBAAEDCE6AF48A03BBFD25E8CD0364141
_G = (
    0x79BE667EF9DCBBAC55A06295CE870B07029BFCDB2DCE28D959F2815B16F81798,
    0x483ADA7726A3C4655DA4FBFC0E1108A8FD17B448A68554199C47D08FFB10D4B8,
)


class ChainError(ValueError):
    """The signature chain does not tie this key to the expected app."""


def keccak256(data: bytes) -> bytes:
    return keccak.new(digest_bits=256, data=data).digest()


def _lp(value: bytes) -> bytes:
    return struct.pack(">I", len(value)) + value


def claim_message(algorithm: str, domain: str, public_key: bytes) -> bytes:
    return (_lp(b"dstack-guest-v1-key-claim") + _lp(algorithm.encode("ascii"))
            + _lp(domain.encode("utf-8")) + _lp(public_key))


def issued_message(app_id: bytes, app_root_public_key: bytes) -> bytes:
    return b"dstack-kms-issued:" + app_id + app_root_public_key


def _add(a, b):
    if a is None:
        return b
    if b is None:
        return a
    if a[0] == b[0] and (a[1] + b[1]) % _P == 0:
        return None
    if a == b:
        slope = 3 * a[0] * a[0] * pow(2 * a[1], -1, _P)
    else:
        slope = (b[1] - a[1]) * pow(b[0] - a[0], -1, _P)
    x = (slope * slope - a[0] - b[0]) % _P
    return x, (slope * (a[0] - x) - a[1]) % _P


def _mul(k: int, point):
    result = None
    while k:
        if k & 1:
            result = _add(result, point)
        point = _add(point, point)
        k >>= 1
    return result


def _split(signature: bytes):
    if len(signature) != 65:
        raise ChainError("signature_length")
    r = int.from_bytes(signature[:32], "big")
    s = int.from_bytes(signature[32:64], "big")
    v = signature[64]
    if v >= 27:
        v -= 27
    if not (0 < r < _N and 0 < s < _N) or v > 3:
        raise ChainError("signature_invalid")
    return r, s, v


def recover(digest: bytes, signature: bytes) -> bytes:
    """Return the SEC1-compressed public key that could have made ``signature``."""

    r, s, v = _split(signature)
    x = r + (v >> 1) * _N
    if x >= _P:
        raise ChainError("signature_invalid")
    y = pow((pow(x, 3, _P) + 7) % _P, (_P + 1) // 4, _P)
    if (y * y - x * x * x - 7) % _P:
        raise ChainError("signature_invalid")
    if y & 1 != v & 1:
        y = _P - y
    z = int.from_bytes(digest, "big") % _N
    r_inv = pow(r, -1, _N)
    point = _add(_mul(s * r_inv % _N, (x, y)), _mul((-z * r_inv) % _N, _G))
    if point is None:
        raise ChainError("signature_invalid")
    return bytes([2 + (point[1] & 1)]) + point[0].to_bytes(32, "big")


def verify(public_key: bytes, digest: bytes, signature: bytes) -> None:
    r, s, _ = _split(signature)
    try:
        key = ec.EllipticCurvePublicKey.from_encoded_point(ec.SECP256K1(), public_key)
        key.verify(utils.encode_dss_signature(r, s), digest, ec.ECDSA(utils.Prehashed(hashes.SHA256())))
    except (InvalidSignature, ValueError):
        raise ChainError("signature_invalid") from None


def _compressed(public_key: bytes) -> bytes:
    try:
        key = ec.EllipticCurvePublicKey.from_encoded_point(ec.SECP256K1(), public_key)
    except ValueError:
        raise ChainError("public_key_invalid") from None
    return key.public_bytes(serialization.Encoding.X962, serialization.PublicFormat.CompressedPoint)


def app_root_key(*, algorithm: str, domain: str, public_key: bytes, link0: bytes) -> bytes:
    """Recover and verify the app root key that signed the claim (link 0)."""

    digest = keccak256(claim_message(algorithm, domain, public_key))
    root = recover(digest, link0)
    verify(root, digest, link0)
    return root


def verify_key(
    *, algorithm: str, domain: str, public_key_hex: str, signature_chain: Sequence[str],
    app_id_hex: str, kms_root_public_key_hex: str,
) -> None:
    """Raise ``ChainError`` unless the KMS issued this key to ``app_id``."""

    if len(signature_chain) != 2:
        raise ChainError("chain_length")
    try:
        public_key = bytes.fromhex(public_key_hex)
        link0, link1 = (bytes.fromhex(link) for link in signature_chain)
        app_id = bytes.fromhex(app_id_hex.removeprefix("0x"))
        kms_root = _compressed(bytes.fromhex(kms_root_public_key_hex.removeprefix("0x")))
    except ValueError:
        raise ChainError("chain_encoding") from None
    root = app_root_key(algorithm=algorithm, domain=domain, public_key=public_key, link0=link0)
    verify(kms_root, keccak256(issued_message(app_id, root)), link1)


# -- Base ----------------------------------------------------------------------

CHAIN_IDS = {"base": 8453}
BASE_KMS = "0x2f83172a49584c017f2b256f0fb2dca14126ba9c"
# Phala's reviewed Base KmsAuth predates app epochs. Unknown upgrades must answer the epoch RPC.
_LEGACY_BASE_KMS_IMPLEMENTATION = "0x" + "00" * 12 + "9dfe8c7e60196f03d08d9f18704f744f1477b80a"
_IMPLEMENTATION_SLOT = "0x360894a13ba1a3210667c828492db98dca3e2076cc3735a920a3ca505d382bbc"
_TRUE = (1).to_bytes(32, "big")


def _rpc_document(url, document):
    request = urllib.request.Request(url, headers={"content-type": "application/json", "User-Agent": "leadpoet-lead-order-vault/1"},
                                     data=json.dumps(document).encode("ascii"))
    with urllib.request.urlopen(request, timeout=30) as response:
        return json.loads(response.read(1 << 20))


def _rpc(url: str, method: str, params: list):
    reply = _rpc_document(url, {"jsonrpc": "2.0", "id": 1, "method": method, "params": params})
    if "error" in reply:
        raise ChainError("rpc_error")
    return reply["result"]


def _batch_results(url, reads):
    # JSON-RPC batch responses can arrive in any order. Bind every result to one request.
    names = list(reads)
    requests = [{"jsonrpc": "2.0", "id": i, "method": method, "params": params}
                for i, (method, params) in enumerate(reads.values(), start=1)]
    replies = _rpc_document(url, requests)
    if not isinstance(replies, list) or len(replies) != len(names):
        raise ChainError("incomplete_rpc_batch")
    answers = {}
    for reply in replies:
        if not isinstance(reply, dict) or reply.get("jsonrpc") != "2.0":
            raise ChainError("invalid_rpc_batch")
        request_id = reply.get("id")
        if type(request_id) is not int or not 1 <= request_id <= len(names) or names[request_id - 1] in answers:
            raise ChainError("invalid_rpc_batch_id")
        if ("result" in reply) == ("error" in reply):
            raise ChainError("invalid_rpc_batch_result")
        answers[names[request_id - 1]] = reply
    return answers


def _contract_read(contract: bytes, signature: str, argument: bytes = b""):
    data = keccak256(signature.encode("ascii"))[:4] + argument
    return "eth_call", [{"to": "0x" + contract.hex(), "data": "0x" + data.hex()}, "latest"]


def _call(url: str, contract: bytes, signature: str, argument: bytes = b"") -> bytes:
    return bytes.fromhex(_rpc(url, *_contract_read(contract, signature, argument)).removeprefix("0x"))


def kms_public_keys(rpc_url: str, kms: bytes) -> tuple[str, str]:
    """Read the root signing key and the CA identity measured in dstack's key-provider event."""
    return _decode_kms_public_keys(_call(rpc_url, kms, "kmsInfo()"))


def _decode_kms_public_keys(data: bytes) -> tuple[str, str]:
    keys = []
    for index in (0, 1):
        offset = int.from_bytes(data[32 * index:32 * (index + 1)], "big")
        size = int.from_bytes(data[offset:offset + 32], "big")
        if offset < 128 or offset % 32 or not 0 < size <= 1024 or offset + 32 + size > len(data):
            raise ChainError("kms_info_invalid")
        keys.append(data[offset + 32:offset + 32 + size])
    return _compressed(keys[0]).hex(), keys[1].hex()


def on_chain(*, rpc_url: str, chain: str, kms_contract_hex: str, app_id_hex: str,
             kms_root_public_key_hex: str, compose_hash_hex: str, kms_ca_public_key_hex=None, batch: bool = False) -> str:
    """Read the chain itself, never ``deployment.json``, and return the app's owner.

    Raise ``ChainError`` unless the KMS contract holds this root key and has
    registered the app, and the app's owner approved this compose hash.
    """

    try:
        kms, app = (bytes.fromhex(value.removeprefix("0x")) for value in (kms_contract_hex, app_id_hex))
        compose_hash = bytes.fromhex(compose_hash_hex.removeprefix("0x"))
        if len(kms) != 20 or len(app) != 20 or len(compose_hash) != 32:
            raise ChainError("address_invalid")
        reads = {
            "chain": ("eth_chainId", []),
            "keys": _contract_read(kms, "kmsInfo()"),
            "registered": _contract_read(kms, "registeredApps(address)", app.rjust(32, b"\0")),
            "epoch": _contract_read(kms, "currentAppEpoch(address)", app.rjust(32, b"\0")),
            "allowed": _contract_read(app, "allowedComposeHashes(bytes32)", compose_hash),
            "owner": _contract_read(app, "owner()"),
        }
        answers = _batch_results(rpc_url, reads) if batch else None

        def value(name):
            if answers is None:
                return _rpc(rpc_url, *reads[name])
            reply = answers[name]
            if "error" in reply:
                # Only a real EVM revert can select the known pre-epoch KMS path.
                error = reply["error"]
                if name == "epoch" and isinstance(error, dict) and (
                    error.get("code") == 3 or "execution reverted" in str(error.get("message", "")).lower()
                ):
                    raise ChainError("rpc_error")
                raise ChainError("batch_read_failed")
            return reply["result"]

        def read_bytes(name):
            return bytes.fromhex(value(name).removeprefix("0x"))

        if int(value("chain"), 16) != CHAIN_IDS.get(chain):
            raise ChainError("wrong_chain")
        root, ca = _decode_kms_public_keys(read_bytes("keys"))
        if root != _compressed(bytes.fromhex(kms_root_public_key_hex.removeprefix("0x"))).hex():
            raise ChainError("kms_root_mismatch")
        if kms_ca_public_key_hex is not None and ca != kms_ca_public_key_hex:
            raise ChainError("kms_ca_mismatch")
        if read_bytes("registered") != _TRUE:
            raise ChainError("app_not_registered")
        # allowedComposeHashes holds epoch 0 only. Once an owner advances the
        # app's epoch, approvals live elsewhere and epoch-0 keys are retired,
        # so this check refuses rather than read the wrong list. A KMS from
        # before epochs has no currentAppEpoch and is epoch 0.
        try:
            epoch = read_bytes("epoch")
        except ChainError as error:
            if batch and str(error) != "rpc_error":
                raise
            implementation = _rpc(rpc_url, "eth_getStorageAt", [kms_contract_hex, _IMPLEMENTATION_SLOT, "latest"])
            if kms_contract_hex.lower() != BASE_KMS or implementation.lower() != _LEGACY_BASE_KMS_IMPLEMENTATION:
                raise ChainError("app_epoch_unverified") from None
            epoch = bytes(32)
        if epoch != bytes(32):
            raise ChainError("app_epoch_unsupported")
        if read_bytes("allowed") != _TRUE:
            raise ChainError("compose_hash_not_approved")
        owner = read_bytes("owner")
    except ChainError:
        raise
    except (OSError, ValueError, KeyError, TypeError, AttributeError, RecursionError, http.client.HTTPException):
        raise ChainError("chain_unreadable") from None
    if len(owner) != 32:
        raise ChainError("chain_unreadable")
    return "0x" + owner[12:].hex()
