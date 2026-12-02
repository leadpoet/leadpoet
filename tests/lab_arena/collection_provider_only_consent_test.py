from types import SimpleNamespace

import pytest

from lab_arena import collection_intake as intake, collection_pool as pool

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
