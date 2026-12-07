import json
import uuid

import pytest

from lab_arena import decisionmodels_keys as dm


HOTKEY = "5" + "A" * 45
ENVELOPE = "lov1." + "x" * 48
SUBMISSION = str(uuid.uuid4())


def _consent():
    return dm.consent_document(
        submission_id=SUBMISSION,
        miner_hotkey=HOTKEY,
        spend_limit_microusd=400_000,
    )


def _payload(envelope=ENVELOPE):
    return {
        "submission_id": SUBMISSION,
        "provider": dm.PROVIDER,
        "model": dm.MODEL,
        "region": dm.REGION,
        "task_scope": dm.TASK_SCOPE,
        "opt_in": True,
        "spend_limit_usd": "0.40",
        "envelope": envelope,
    }


def _header(envelope):
    consent_hash = dm.consent_sha256(_consent())
    return {"provider": dm.PROVIDER, "purpose": dm.enrollment_purpose(consent_hash), "miner_hotkey": HOTKEY}


def test_enrollment_validates_native_header_and_never_returns_plaintext():
    enrollment = dm.validate_enrollment(HOTKEY, _payload(), read_header=_header)
    assert enrollment.consent_sha256 == dm.consent_sha256(enrollment.consent)
    assert enrollment.public_request()["envelope"] == ENVELOPE
    assert "DECISIONMODELS_API_KEY" not in json.dumps(enrollment.public_request())


def test_enrollment_requires_opt_in_and_permission_bound_header():
    bad = _payload()
    bad["opt_in"] = False
    with pytest.raises(dm.DecisionModelsKeyError, match="opt_in"):
        dm.validate_enrollment(HOTKEY, bad, read_header=_header)

    def wrong_owner(_):
        return {"provider": dm.PROVIDER, "purpose": dm.enrollment_purpose(dm.consent_sha256(_consent())), "miner_hotkey": "6" + "A" * 45}

    with pytest.raises(dm.DecisionModelsKeyError, match="mismatch"):
        dm.validate_enrollment(HOTKEY, _payload(), read_header=wrong_owner)


def test_enrollment_is_not_accepted_with_runtime_or_standing_purpose():
    for purpose in ("runtime", "standing-paid:" + "a" * 64):
        with pytest.raises(dm.DecisionModelsKeyError, match="mismatch"):
            dm.validate_enrollment(
                HOTKEY,
                _payload(),
                read_header=lambda _: {"provider": dm.PROVIDER, "purpose": purpose, "miner_hotkey": HOTKEY},
            )


def test_public_record_omits_ciphertext_and_exposes_pending_status():
    row = {
        "submission_id": SUBMISSION,
        "miner_hotkey": HOTKEY,
        "consent_sha256": dm.consent_sha256(_consent()),
        "spend_limit_microusd": 400_000,
        "created_at": "2026-12-04T00:00:00Z",
        "envelope": ENVELOPE,
    }
    public = dm.public_record(row)
    assert public["status"] == dm.PENDING_PROVIDER_PROOF
    assert "envelope" not in public
    assert ENVELOPE not in json.dumps(public)


@pytest.mark.parametrize(
    "allowed_model",
    [
        "reax-1",
        "reax-1.2",
        "reax-1-20261021",
        "s1-pro-2",
        "s1-pro-4",
        "s1-llm-auto-router",
        "future-test-model",
        "*",
    ],
)
def test_model_permission_is_signed_and_cannot_be_widened(allowed_model):
    consent = dm.consent_document(submission_id=SUBMISSION, miner_hotkey=HOTKEY,
                                  spend_limit_microusd=400_000, model=allowed_model)
    header = {**_header(ENVELOPE), "purpose": dm.enrollment_purpose(dm.consent_sha256(consent))}
    enrollment = dm.validate_enrollment(HOTKEY, {**_payload(), "model": allowed_model}, read_header=lambda _: header)
    assert enrollment.public_request()["model"] == allowed_model
    with pytest.raises(dm.DecisionModelsKeyError, match="mismatch"):
        dm.validate_enrollment(HOTKEY, {**_payload(), "model": allowed_model}, read_header=_header)


def test_signed_consent_provenance_reconstructs_from_single_ciphertext():
    enrollment = dm.validate_enrollment(HOTKEY, _payload(), read_header=_header)
    signed = {
        "schema_version": "leadpoet.lab_arena.signed_request.v1",
        "scope": "lab_arena.collection.decisionmodels_register.v1",
        "round_id": "finney:71:locked-collection:live",
        "hotkey": HOTKEY,
        "timestamp": 1,
        "request_id": "a" * 32,
        "body": _payload(),
        "signature": "0x" + "a" * 128,
    }
    stored = enrollment.public_request(signed)["consent"]["signed_request"]
    assert "envelope" not in stored["body"]
    rebuilt = dm.reconstruct_signed_request(stored, ENVELOPE)
    assert rebuilt["body"] == _payload()
