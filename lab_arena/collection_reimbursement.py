"""Preflight for prospective, job-bound capped collection reimbursement.

This module is deliberately not wired into enrollment, dispatch, or settlement.
The current native contract pays from actual settled costs. A cap may be used
only after a separately reviewed consent version and native job readbacks exist.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Mapping

from lab_arena import collection_intake, contracts
from lab_arena.collection_pool import is_reward_rate, pool_target_microusd


AGREEMENT_SCHEMA = "leadpoet.collection.job_reimbursement.v1"
ACCEPTANCE_SCHEMA = "leadpoet.collection.job_reimbursement_acceptance.v1"
# No currently reviewed enrollment terms authorize a per-job reimbursement cap.
# Add a hash here only with matching native consent, job-binding, and settlement support.
APPROVED_REIMBURSEMENT_TERMS_HASHES: frozenset[str] = frozenset()
TIME_UNIT = "unix_microseconds"


class ReimbursementPreflightError(ValueError):
    """Consent, native job identity, timing, or verified cost did not bind."""


@dataclass(frozen=True)
class ReimbursementAgreement:
    job_id: str
    registration_id: str
    miner_hotkey: str
    provider: str
    provider_key_id: str
    terms_sha256: str
    agreement_request_id: str
    agreement_sha256: str
    signed_at_unix_s: int
    accepted_at_unix_us: int
    reward_rate_bps: int
    max_reimbursement_microusd: int


@dataclass(frozen=True)
class ReimbursementSettlement:
    agreement: ReimbursementAgreement
    first_dispatch_at_unix_us: int
    actual_provider_cost_microusd: int
    uncapped_reward_target_microusd: int
    reward_target_microusd: int
    capped_amount_microusd: int


def _required_string(value: Any, name: str) -> str:
    if not isinstance(value, str) or not value:
        raise ReimbursementPreflightError(f"{name}_invalid")
    return value


def _required_nonnegative_int(value: Any, name: str) -> int:
    if type(value) is not int or value < 0:
        raise ReimbursementPreflightError(f"{name}_invalid")
    return value


def _native_job_fields(job: Mapping[str, Any]) -> dict[str, Any]:
    if not isinstance(job, Mapping):
        raise ReimbursementPreflightError("job_invalid")
    fields = {
        "job_id": _required_string(job.get("job_id"), "job_id"),
        "registration_id": _required_string(job.get("registration_id"), "registration_id"),
        "miner_hotkey": _required_string(job.get("miner_hotkey"), "miner_hotkey"),
        "provider": _required_string(job.get("provider"), "provider"),
        "provider_key_id": _required_string(job.get("provider_key_id"), "provider_key_id"),
        "terms_sha256": _required_string(job.get("terms_sha256"), "terms_sha256"),
        "reward_rate_bps": job.get("reward_rate_bps"),
    }
    if fields["provider"] != "openrouter":
        raise ReimbursementPreflightError("provider_invalid")
    if not is_reward_rate(fields["reward_rate_bps"]):
        raise ReimbursementPreflightError("reward_rate_invalid")
    return fields


def _verify_agreement(
    *,
    job: Mapping[str, Any],
    agreement: Mapping[str, Any],
    native_readback: Any,
    verify_signature: Callable[[str, str, str], bool],
    verify_native_acceptance: Callable[[Mapping[str, Any], str, Any], Mapping[str, Any]],
    now_unix_us: int,
    historical_signature: bool,
) -> ReimbursementAgreement:
    fields = _native_job_fields(job)
    if fields["terms_sha256"] not in APPROVED_REIMBURSEMENT_TERMS_HASHES:
        raise ReimbursementPreflightError("reimbursement_terms_not_approved")
    if not isinstance(agreement, Mapping):
        raise ReimbursementPreflightError("agreement_invalid")
    signed_at = agreement.get("timestamp")
    if type(signed_at) is not int:
        raise ReimbursementPreflightError("agreement_timestamp_invalid")
    try:
        signed = contracts.validate_signed_request(
            agreement,
            expected_scope=collection_intake.SCOPE["register"],
            expected_round_id=collection_intake.scope_id("live"),
            now=signed_at if historical_signature else now_unix_us // 1_000_000,
            window_seconds=0 if historical_signature else contracts.REQUEST_TIMESTAMP_WINDOW_SECONDS,
            verify_signature=verify_signature,
        )
    except (contracts.ArenaContractError, contracts.ArenaSignatureError, KeyError, TypeError) as exc:
        raise ReimbursementPreflightError("agreement_signature_invalid") from exc

    body = signed["body"]
    expected = {
        "schema": AGREEMENT_SCHEMA,
        **fields,
    }
    if set(body) != set(expected) | {"max_reimbursement_microusd"}:
        raise ReimbursementPreflightError("agreement_shape_invalid")
    if any(body.get(field) != value for field, value in expected.items()):
        raise ReimbursementPreflightError("agreement_job_binding_invalid")
    if signed["hotkey"] != fields["miner_hotkey"]:
        raise ReimbursementPreflightError("agreement_account_binding_invalid")
    maximum = body.get("max_reimbursement_microusd")
    if type(maximum) is not int or not 1 <= maximum <= collection_intake.MAX_MICROUSD:
        raise ReimbursementPreflightError("reimbursement_cap_invalid")

    agreement_hash = contracts.request_bytes_hash(signed)
    try:
        accepted = verify_native_acceptance(job, agreement_hash, native_readback)
    except Exception as exc:  # noqa: BLE001 - native readback verification fails closed.
        raise ReimbursementPreflightError("native_acceptance_unverified") from exc
    if not isinstance(accepted, Mapping):
        raise ReimbursementPreflightError("native_acceptance_unverified")
    accepted_at = accepted.get("accepted_at_unix_us")
    if type(accepted_at) is not int or accepted_at <= signed_at * 1_000_000:
        raise ReimbursementPreflightError("acceptance_time_invalid")
    if accepted_at > now_unix_us:
        raise ReimbursementPreflightError("acceptance_time_invalid")

    expected_readback = {
        "schema": ACCEPTANCE_SCHEMA,
        "status": "accepted",
        **fields,
        "agreement_request_id": signed["request_id"],
        "agreement_sha256": agreement_hash,
        "max_reimbursement_microusd": maximum,
        "accepted_at_unix_us": accepted_at,
    }
    if dict(accepted) != expected_readback:
        raise ReimbursementPreflightError("native_acceptance_binding_invalid")

    return ReimbursementAgreement(
        job_id=fields["job_id"],
        registration_id=fields["registration_id"],
        miner_hotkey=fields["miner_hotkey"],
        provider=fields["provider"],
        provider_key_id=fields["provider_key_id"],
        terms_sha256=fields["terms_sha256"],
        agreement_request_id=signed["request_id"],
        agreement_sha256=agreement_hash,
        signed_at_unix_s=signed_at,
        accepted_at_unix_us=accepted_at,
        reward_rate_bps=fields["reward_rate_bps"],
        max_reimbursement_microusd=maximum,
    )


def validate_reimbursement_predispatch(
    *,
    job: Mapping[str, Any],
    agreement: Mapping[str, Any],
    native_readback: Any,
    now_unix_us: int,
    verify_signature: Callable[[str, str, str], bool],
    verify_native_acceptance: Callable[[Mapping[str, Any], str, Any], Mapping[str, Any]],
) -> ReimbursementAgreement:
    """Validate the signed agreement before dispatch, without needing a bill.

    The job readback must explicitly expose a null ``first_dispatch_at_unix_us``.
    ``now_unix_us`` and native acceptance use UTC Unix microseconds;
    ``verify_native_acceptance`` must authenticate the append-only native row
    and return its exact JSON fields using the interface documented above.
    """
    if not isinstance(job, Mapping) or "first_dispatch_at_unix_us" not in job:
        raise ReimbursementPreflightError("native_dispatch_state_missing")
    if job.get("first_dispatch_at_unix_us") is not None:
        raise ReimbursementPreflightError("job_already_dispatched")
    if type(now_unix_us) is not int or now_unix_us < 0:
        raise ReimbursementPreflightError("current_time_invalid")
    return _verify_agreement(
        job=job,
        agreement=agreement,
        native_readback=native_readback,
        verify_signature=verify_signature,
        verify_native_acceptance=verify_native_acceptance,
        now_unix_us=now_unix_us,
        historical_signature=False,
    )


def settle_reimbursement(
    *,
    job: Mapping[str, Any],
    agreement: Mapping[str, Any],
    native_readback: Any,
    actual_cost_proof: Any,
    now_unix_us: int,
    verify_signature: Callable[[str, str, str], bool],
    verify_native_acceptance: Callable[[Mapping[str, Any], str, Any], Mapping[str, Any]],
    verify_actual_cost: Callable[[Mapping[str, Any], Any], int],
) -> ReimbursementSettlement:
    """Revalidate prior consent and cap only its reward, never actual charges.

    ``now_unix_us`` and native dispatch/acceptance times use UTC Unix microseconds.
    """
    _native_job_fields(job)
    first_dispatch_at = job.get("first_dispatch_at_unix_us")
    if type(first_dispatch_at) is not int or first_dispatch_at < 0:
        raise ReimbursementPreflightError("native_dispatch_time_missing")
    if type(now_unix_us) is not int or now_unix_us < 0:
        raise ReimbursementPreflightError("current_time_invalid")
    if first_dispatch_at > now_unix_us:
        raise ReimbursementPreflightError("dispatch_in_future")
    validated = _verify_agreement(
        job=job,
        agreement=agreement,
        native_readback=native_readback,
        verify_signature=verify_signature,
        verify_native_acceptance=verify_native_acceptance,
        now_unix_us=now_unix_us,
        historical_signature=True,
    )
    if first_dispatch_at <= validated.accepted_at_unix_us:
        raise ReimbursementPreflightError("dispatch_precedes_agreement")
    try:
        actual = verify_actual_cost(job, actual_cost_proof)
    except Exception as exc:  # noqa: BLE001 - receipt verifier errors fail closed.
        raise ReimbursementPreflightError("actual_cost_unverified") from exc
    actual = _required_nonnegative_int(actual, "actual_cost")
    try:
        uncapped = pool_target_microusd(job, actual)
    except (TypeError, ValueError) as exc:
        raise ReimbursementPreflightError("reward_rate_invalid") from exc
    target = min(uncapped, validated.max_reimbursement_microusd)
    return ReimbursementSettlement(
        agreement=validated,
        first_dispatch_at_unix_us=first_dispatch_at,
        actual_provider_cost_microusd=actual,
        uncapped_reward_target_microusd=uncapped,
        reward_target_microusd=target,
        capped_amount_microusd=uncapped - target,
    )
