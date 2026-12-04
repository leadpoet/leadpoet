import pytest

from lead_order_vault import envelope


HOTKEY = "5" + "A" * 45
VAULT_KEY = "02" + "11" * 32


def test_decisionmodels_enrollment_is_the_only_non_runtime_purpose():
    valid = envelope.Header("decisionmodels", "decisionmodels-enrollment:" + "a" * 64, HOTKEY, VAULT_KEY)
    envelope._check_header(valid)

    for purpose in ("runtime", "standing-paid:" + "a" * 64, "management"):
        with pytest.raises(envelope.EnvelopeError):
            envelope._check_header(envelope.Header("decisionmodels", purpose, HOTKEY, VAULT_KEY))


def test_other_providers_cannot_use_decisionmodels_enrollment_purpose():
    with pytest.raises(envelope.EnvelopeError, match="purpose_invalid"):
        envelope._check_header(
            envelope.Header("openrouter", "decisionmodels-enrollment:" + "a" * 64, HOTKEY, VAULT_KEY)
        )
