"""Validation for durable Decision Models miner-key enrollment.

The public gateway stores only a native lead-order-vault envelope and the
hotkey-signed consent that names it. Persistence, revocation and status are
database RPCs; this module has no in-memory registry and no activation path.
Decision Models exposes inference but no API-key ownership or paid-USD proof,
so every new record is deliberately ``pending_provider_proof`` until an
independent, reviewed provider proof exists.
"""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
import hashlib
import json
import re
from typing import Any, Callable, Mapping
import uuid


PROVIDER = "decisionmodels"
MODEL = "reax-1.3"
REGION = "eu"
INFERENCE_PATH = "/v1/systemone"
TASK_SCOPE = "live_gtm_research"
CONSENT_SCOPE = "leadpoet.decisionmodels_key.v1"
PENDING_PROVIDER_PROOF = "pending_provider_proof"
REVOKED = "revoked"

_HOTKEY_RE = re.compile(r"^[1-9A-HJ-NP-Za-km-z]{46,48}$")
_ENVELOPE_RE = re.compile(r"^lov1\.[A-Za-z0-9_-]{32,4095}$")
_SHA_RE = re.compile(r"^sha256:[0-9a-f]{64}$")
_MODEL_SCOPE = re.compile(r"(?:\*|[a-z0-9][a-z0-9._-]{0,79})")


class DecisionModelsKeyError(ValueError):
    """Safe validation error that never includes a key or envelope."""


def _canonical(value: Mapping[str, Any]) -> bytes:
    return json.dumps(
        value, ensure_ascii=True, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode("ascii")


def _digest(value: Mapping[str, Any]) -> str:
    return "sha256:" + hashlib.sha256(_canonical(value)).hexdigest()


def _hotkey(value: Any) -> str:
    if not isinstance(value, str) or not _HOTKEY_RE.fullmatch(value):
        raise DecisionModelsKeyError("miner_hotkey_invalid")
    return value


def _submission_id(value: Any) -> str:
    if not isinstance(value, str):
        raise DecisionModelsKeyError("submission_id_invalid")
    try:
        parsed = str(uuid.UUID(value))
    except (ValueError, AttributeError):
        raise DecisionModelsKeyError("submission_id_invalid") from None
    if parsed != value.lower():
        raise DecisionModelsKeyError("submission_id_invalid")
    return parsed


def _envelope(value: Any) -> str:
    if not isinstance(value, str) or not _ENVELOPE_RE.fullmatch(value):
        raise DecisionModelsKeyError("sealed_envelope_invalid")
    return value


def spend_limit_microusd(value: Any) -> int:
    try:
        amount = Decimal(str(value))
    except (InvalidOperation, TypeError, ValueError):
        raise DecisionModelsKeyError("spend_limit_invalid") from None
    if not amount.is_finite() or amount <= 0 or amount != amount.quantize(Decimal("0.000001")):
        raise DecisionModelsKeyError("spend_limit_invalid")
    micros = int(amount * 1_000_000)
    if not 1 <= micros <= 10_000_000_000:
        raise DecisionModelsKeyError("spend_limit_invalid")
    return micros


def consent_document(
    *,
    submission_id: str,
    miner_hotkey: str,
    spend_limit_microusd: int,
    model: str = MODEL,
    opt_in: bool = True,
) -> dict[str, Any]:
    """Build consent metadata used to bind a non-callable vault purpose."""

    sid = _submission_id(submission_id)
    hotkey = _hotkey(miner_hotkey)
    if opt_in is not True:
        raise DecisionModelsKeyError("explicit_opt_in_required")
    if not isinstance(model, str) or not _MODEL_SCOPE.fullmatch(model):
        raise DecisionModelsKeyError("decisionmodels_model_scope_invalid")
    if type(spend_limit_microusd) is not int or not 1 <= spend_limit_microusd <= 10_000_000_000:
        raise DecisionModelsKeyError("spend_limit_invalid")
    return {
        "scope": CONSENT_SCOPE,
        "submission_id": sid,
        "miner_hotkey": hotkey,
        "provider": PROVIDER,
        "model": model,
        "region": REGION,
        "task_scope": TASK_SCOPE,
        "opt_in": True,
        "spend_limit_microusd": spend_limit_microusd,
    }


def enrollment_purpose(consent_sha256: str) -> str:
    """Purpose accepted by the vault only for sealed enrollment material."""

    if not isinstance(consent_sha256, str) or not re.fullmatch(r"sha256:[0-9a-f]{64}", consent_sha256):
        raise DecisionModelsKeyError("consent_hash_invalid")
    return "decisionmodels-enrollment:" + consent_sha256[7:]


def consent_sha256(consent: Mapping[str, Any]) -> str:
    if not isinstance(consent, Mapping) or consent.get("scope") != CONSENT_SCOPE:
        raise DecisionModelsKeyError("consent_invalid")
    return _digest(consent)


@dataclass(frozen=True, slots=True)
class Enrollment:
    """Validated row input for the durable Arena Decision Models RPC."""

    submission_id: str
    miner_hotkey: str
    sealed_envelope: str
    consent: dict[str, Any]
    consent_sha256: str
    spend_limit_microusd: int

    def public_request(self, signed_request: Mapping[str, Any] | None = None) -> dict[str, Any]:
        """RPC input; preserve the gateway-verified signed consent provenance."""

        consent: dict[str, Any] = self.consent
        if signed_request is not None:
            if not isinstance(signed_request, Mapping):
                raise DecisionModelsKeyError("signed_consent_invalid")
            original_body = signed_request.get("body")
            if not isinstance(original_body, Mapping) or original_body.get("envelope") != self.sealed_envelope:
                raise DecisionModelsKeyError("signed_consent_invalid")
            # The ciphertext is already stored in the dedicated envelope column.
            # Keep the verified signature and hashes, and reconstruct the exact
            # signed request from that column when provenance is audited.
            provenance = dict(signed_request)
            provenance["body"] = {key: value for key, value in original_body.items() if key != "envelope"}
            provenance["body_sha256"] = _digest(dict(original_body))
            provenance["request_sha256"] = _digest(dict(signed_request))
            consent = {
                "document": self.consent,
                "signed_request": provenance,
            }

        return {
            "submission_id": self.submission_id,
            "miner_hotkey": self.miner_hotkey,
            "provider": PROVIDER,
            "model": self.consent["model"],
            "region": REGION,
            "task_scope": TASK_SCOPE,
            "consent": consent,
            "consent_sha256": self.consent_sha256,
            "envelope": self.sealed_envelope,
            "spend_limit_microusd": self.spend_limit_microusd,
        }


def reconstruct_signed_request(
    provenance: Mapping[str, Any], sealed_envelope: str
) -> dict[str, Any]:
    """Rebuild the originally signed request from one stored ciphertext."""

    if not isinstance(provenance, Mapping) or not isinstance(provenance.get("body"), Mapping):
        raise DecisionModelsKeyError("signed_consent_invalid")
    body = dict(provenance["body"])
    body["envelope"] = _envelope(sealed_envelope)
    body_hash = provenance.get("body_sha256")
    request_hash = provenance.get("request_sha256")
    if body_hash != _digest(body):
        raise DecisionModelsKeyError("signed_consent_invalid")
    request = {key: value for key, value in provenance.items() if key not in {"body_sha256", "request_sha256"}}
    request["body"] = body
    if request_hash != _digest(request):
        raise DecisionModelsKeyError("signed_consent_invalid")
    return request


def validate_enrollment(
    hotkey: str,
    payload: Mapping[str, Any],
    *,
    read_header: Callable[[str], Any],
) -> Enrollment:
    """Validate a hotkey-authenticated enrollment before the SQL RPC.

    ``read_header`` must be the native vault parser. It authenticates the
    envelope's public header without opening or logging the key. A gateway
    cannot substitute a fake header or a provider request here.
    """

    if not isinstance(payload, Mapping) or set(payload) != {
        "submission_id", "provider", "model", "region", "task_scope",
        "opt_in", "spend_limit_usd", "envelope",
    }:
        raise DecisionModelsKeyError("enrollment_invalid")
    miner_hotkey = _hotkey(hotkey)
    submission_id = _submission_id(payload["submission_id"])
    envelope = _envelope(payload["envelope"])
    if payload["provider"] != PROVIDER or payload["region"] != REGION:
        raise DecisionModelsKeyError("decisionmodels_scope_invalid")
    if payload["task_scope"] != TASK_SCOPE or payload["opt_in"] is not True:
        raise DecisionModelsKeyError("explicit_opt_in_required")
    cap = spend_limit_microusd(payload["spend_limit_usd"])
    try:
        header = read_header(envelope)
    except Exception as exc:  # native adapter exposes safe errors only
        raise DecisionModelsKeyError("sealed_envelope_rejected") from exc
    if isinstance(header, tuple):
        header = header[0]
    provider = getattr(header, "provider", None)
    purpose = getattr(header, "purpose", None)
    header_hotkey = getattr(header, "miner_hotkey", None)
    if isinstance(header, Mapping):
        provider = header.get("provider")
        purpose = header.get("purpose")
        header_hotkey = header.get("miner_hotkey")
    consent = consent_document(
        submission_id=submission_id,
        miner_hotkey=miner_hotkey,
        spend_limit_microusd=cap,
        model=payload["model"],
    )
    consent_hash = consent_sha256(consent)
    if provider != PROVIDER or purpose != enrollment_purpose(consent_hash) or header_hotkey != miner_hotkey:
        raise DecisionModelsKeyError("sealed_envelope_mismatch")
    return Enrollment(
        submission_id=submission_id,
        miner_hotkey=miner_hotkey,
        sealed_envelope=envelope,
        consent=consent,
        consent_sha256=consent_hash,
        spend_limit_microusd=cap,
    )


def public_record(row: Mapping[str, Any]) -> dict[str, Any]:
    """Project a durable row without its ciphertext or internal digest."""

    if not isinstance(row, Mapping):
        raise DecisionModelsKeyError("record_invalid")
    try:
        cap = int(row["spend_limit_microusd"])
    except (KeyError, TypeError, ValueError):
        raise DecisionModelsKeyError("record_invalid") from None
    consent_hash = str(row.get("consent_sha256"))
    if not _SHA_RE.fullmatch(consent_hash):
        raise DecisionModelsKeyError("record_invalid")
    return {
        "submission_id": row.get("submission_id"),
        "provider": PROVIDER,
        "model": row.get("model", MODEL),
        "region": REGION,
        "task_scope": TASK_SCOPE,
        "miner_hotkey": row.get("miner_hotkey"),
        "consent_sha256": consent_hash,
        "spend_limit_usd": f"{Decimal(cap).scaleb(-6):f}",
        "status": row.get("status", PENDING_PROVIDER_PROOF),
        "reason": row.get("reason", "provider_paid_usd_and_ownership_proof_required"),
        "created_at": row.get("created_at"),
        "revoked_at": row.get("revoked_at"),
    }


__all__ = [
    "CONSENT_SCOPE",
    "DecisionModelsKeyError",
    "Enrollment",
    "INFERENCE_PATH",
    "MODEL",
    "PENDING_PROVIDER_PROOF",
    "PROVIDER",
    "REGION",
    "REVOKED",
    "TASK_SCOPE",
    "consent_document",
    "consent_sha256",
    "enrollment_purpose",
    "public_record",
    "reconstruct_signed_request",
    "spend_limit_microusd",
    "validate_enrollment",
]
