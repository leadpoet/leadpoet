import pytest

from lab_arena import ranked_campaign as policy


def _flash_endpoint(overrides):
    return {
        "supported_parameters": sorted(policy.REQUIRED_PARAMETERS),
        "pricing": {
            "prompt": "0.000000075",
            "completion": "0.0000003",
            "input_cache_read": "0.0000000015",
            "discount": 0,
            "overrides": overrides,
        },
    }


def test_flash_accepts_live_pareto_utc_pricing_overrides():
    policy.validate_catalog(
        policy.DEEPSEEK_V41_FLASH_1214,
        _flash_endpoint([
            {
                "utc_days": ["saturday", "sunday"],
                "prompt": "0.000000075",
                "completion": "0.0000003",
            },
            {
                "utc_days": ["monday", "tuesday", "wednesday", "thursday", "friday"],
                "utc_start": 100,
                "utc_end": 400,
                "prompt": "0.00000015",
                "completion": "0.0000006",
            },
            {
                "utc_days": ["monday", "tuesday", "wednesday", "thursday", "friday"],
                "utc_start": 1000,
                "utc_end": 0,
                "prompt": "0.000000075",
                "completion": "0.0000003",
            },
        ]),
    )


@pytest.mark.parametrize("override", [
    {"utc_days": ["monday", "moonday"], "prompt": "0.000000075"},
    {"utc_days": ["monday"], "utc_start": 100, "prompt": "0.000000075"},
    {"utc_days": ["monday"], "utc_start": 160, "utc_end": 400, "prompt": "0.000000075"},
    {"utc_days": ["monday"], "utc_start": 100, "utc_end": 400, "unknown": 1, "prompt": "0.000000075"},
    {"utc_days": ["monday"], "utc_start": 100, "utc_end": 400, "prompt": "0.00000031"},
    {"utc_days": None},
    {"utc_days": ["monday"], "input_cache_write": "1"},
])
def test_flash_rejects_malformed_or_unreviewed_pareto_tiers(override):
    with pytest.raises(ValueError):
        policy.validate_catalog(policy.DEEPSEEK_V41_FLASH_1214, _flash_endpoint([override]))
