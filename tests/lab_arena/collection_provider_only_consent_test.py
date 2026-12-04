from types import SimpleNamespace

import pytest

from lab_arena import collection_intake as intake, collection_pool as pool
from lab_arena import contracts

@pytest.mark.parametrize("provider", ["openrouter","deepline"])
def test_provider_only_terms_are_separate_and_cover_only_signed_costs(provider):
    published = intake.terms("live", pool.LIVE_RESEARCH_POOL_SCOPE, reward_rate_bps=15000)
    assert "single_provider_terms" not in published
    specific = intake.terms("live", pool.LIVE_RESEARCH_POOL_SCOPE, reward_rate_bps=15000, funded_provider=provider)
    assert specific["funded_provider"]==provider and specific["providers"]==[provider]
    assert specific["terms_sha256"] != published["terms_sha256"]
    body = {"credentials_sha256": "sha256:" + "a"*64, "task_scope": pool.LIVE_RESEARCH_POOL_SCOPE,
            "terms_sha256": specific["terms_sha256"], "priority": 0, "spend_limit_microusd": 777,
            "funded_provider": provider}
    assert intake.standing_limit(body) == 777
    for invalid in ({**body,"terms_sha256":published["terms_sha256"]}, {**body,"funded_provider":"other"},
                    {**body,"task_scope":pool.POOL_SCOPE}, {k:v for k,v in body.items()if k!="funded_provider"}):
        with pytest.raises(intake.IntakeError):
            intake.standing_limit(invalid)


def test_openrouter_inference_opt_in_is_a_sealed_sales_sandbox_registration():
    consent = {
        "scope": "leadpoet.provider_inference.v1",
        "miner_hotkey": "5" + "F" * 47,
        "provider": "openrouter",
        "model": "*",
        "region": "global",
        "task_scope": pool.POOL_SCOPE,
        "opt_in": True,
        "spend_limit_microusd": 400000,
    }
    body = {
        "credentials_sha256": "sha256:" + "a" * 64,
        "task_scope": pool.POOL_SCOPE,
        "terms_sha256": pool.POOL_TERMS_HASH,
        "priority": 1,
        "spend_limit_microusd": 400000,
        "provider_inference_consent": consent,
        "provider_inference_consent_sha256": contracts.document_hash(consent),
    }
    assert intake.standing_limit(body) == 400000
    for invalid in (
        {**body, "provider_inference_consent_sha256": "sha256:" + "b" * 64},
        {**body, "provider_inference_consent": {**consent, "provider": "deepline"}},
        {**body, "provider_inference_consent": {**consent, "spend_limit_microusd": 1}},
        {**body, "provider_inference_consent": {**consent, "task_scope": "live_gtm_research"}},
    ):
        with pytest.raises(intake.IntakeError, match="collection_consent_invalid"):
            intake.standing_limit(invalid)


@pytest.mark.parametrize(("provider","profile"),[(None,None),("openrouter",None),("deepline",None),("deepline","public-company-html-v1")])
def test_research_consent_has_distinct_signed_rate_without_changing_evidence_scope(provider, profile):
    previous = intake.terms("live", pool.LIVE_RESEARCH_POOL_SCOPE, reward_rate_bps=15000, funded_provider=provider, source_profile=profile)
    future = intake.terms("live", pool.LIVE_RESEARCH_POOL_SCOPE, reward_rate_bps=13000, funded_provider=provider, source_profile=profile)
    assert previous["terms"].replace("1.50 times","1.30 times") == future["terms"]
    assert previous["terms_sha256"]!=future["terms_sha256"]
    assert future["reward_multiplier"]=="1.30"
    for offer in (future,previous):
        body={"task_scope":pool.LIVE_RESEARCH_POOL_SCOPE,"terms_sha256":offer["terms_sha256"],
              "credentials_sha256":"sha256:"+"a"*64,"priority":1,"spend_limit_microusd":400000}
        if provider: body["funded_provider"]=provider
        if profile: body["source_profile"]=profile
        assert intake.standing_limit(body)==400000
