"""Paid broker calls renew the lease frozen in their Arena round."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

import pytest

from lab_arena import broker, wiring
from tests.lab_arena.test_lab_arena_broker import (
    CONTEXT, FakeLedgerStore, FakeTransport, HOST_KEYS, price_table,
)


class LeaseStore(FakeLedgerStore):
    def __init__(self) -> None:
        super().__init__()
        self.renewals: list[tuple[str, int]] = []
        self.paid_at = datetime(2026, 9, 15, 8, tzinfo=timezone.utc)
        self.lease_expires_at = self.paid_at

    def collection_logging_banned_hotkeys(self):
        return ["logging-finding"]

    def code_review_schema(self, *, require_refusal_fallback=False, require_invalid_review_budget=False,
                           require_prospective_primary=False, require_prospective_alternate=False):
        assert require_refusal_fallback is True
        assert require_invalid_review_budget is True
        assert require_prospective_primary is True
        assert require_prospective_alternate is True
        return {"refusal_fallback": {"max_primary_refusal_claims": 2, "max_alternate_claims": 2}}

    def submission_replacement_schema(self, *, require_per_round_cutoff=False):
        assert require_per_round_cutoff is True
        return {"schema_version": "leadpoet.lab_arena.submission_replacement_schema.v1",
                "version": 258, "replacement_freeze_seconds": 3600,
                "max_replacement_attempts": 1, "per_round_replacement_freeze_seconds": True,
                "default_replacement_freeze_seconds": 600}

    def _renew(self, kind: str, ttl: int) -> None:
        self.renewals.append((kind, ttl))
        # The store's reserve/settle/uncertain SQL writes now + passed TTL.
        self.lease_expires_at = self.paid_at + timedelta(seconds=ttl)

    def reserve_call(self, **kwargs):
        self._renew("reserve", kwargs["lease_ttl_seconds"])
        return super().reserve_call(**kwargs)

    def settle_call(self, **kwargs):
        self._renew("settle", kwargs["lease_ttl_seconds"])
        return super().settle_call(**kwargs)

    def mark_uncertain(self, **kwargs):
        self._renew("uncertain", kwargs["lease_ttl_seconds"])
        return super().mark_uncertain(**kwargs)


def _wired_factory(monkeypatch, *, prices=None):
    store = LeaseStore()
    provider = FakeTransport(responses=[(200, {"data": []})])
    fake_chain = SimpleNamespace(close=lambda: None)
    fake_registry = SimpleNamespace(close=lambda: None)
    digest = "sha256:" + "a" * 64
    monkeypatch.setenv("LAB_ARENA_SERVICE_KEY", "test")

    monkeypatch.setattr(wiring, "_required", lambda name: HOST_KEYS.get(
        name.removeprefix("LAB_ARENA_").removesuffix("_API_KEY").lower(), "test"
    ))
    monkeypatch.setattr(wiring, "PostgrestTransport", lambda *a, **kw: object())
    monkeypatch.setattr(wiring, "ArenaStore", lambda _transport: store)
    monkeypatch.setattr(wiring, "S3ObjectStore", lambda *a, **kw: object())
    monkeypatch.setattr(wiring.chain_module, "ArenaChainConfig", lambda **kw: SimpleNamespace(
        network_name="test", netuid=401,
    ))
    monkeypatch.setattr(wiring.chain_module, "connect_substrate", lambda _config: object())
    monkeypatch.setattr(wiring.chain_module, "ArenaChain", lambda *_a: fake_chain)
    monkeypatch.setattr(wiring, "ChainReadsAdapter", lambda _chain: object())
    monkeypatch.setattr(wiring.atexit, "register", lambda _callback: None)
    monkeypatch.setattr(wiring, "_runner_hotkeys_from_environment", lambda: ())
    monkeypatch.setattr(wiring, "registry_client_from_environment", lambda: fake_registry)
    monkeypatch.setattr(wiring.images, "ImageRules", lambda **kw: object())
    monkeypatch.setattr(wiring.images, "parse_reference", lambda _ref: object())
    monkeypatch.setattr(wiring.images, "resolve_image", lambda *_a: SimpleNamespace(
        image_digest=digest, reference="scorer@" + digest,
    ))
    monkeypatch.setattr(wiring, "_max_image_bytes_from_environment", lambda: 1)
    monkeypatch.setattr(wiring, "_rewards_enabled_from_environment", lambda: False)
    monkeypatch.setattr(wiring, "_max_challengers_from_environment", lambda: 1)
    monkeypatch.setattr(wiring, "_stage_minutes_from_environment", lambda **kw: dict(
        wiring.DEFAULT_STAGE_MINUTES,
    ))
    monkeypatch.setattr(wiring, "_daily_cutoff_hour_from_environment", lambda: None)
    monkeypatch.setattr(wiring, "_pool_percent_from_environment", lambda: 0)
    monkeypatch.setattr(wiring, "_baseline_source_url_from_environment", lambda _mode: "https://example.com/baseline")
    monkeypatch.setattr(wiring.broker_module, "fetch_openrouter_price_table",
                        price_table if prices is None else lambda: prices)
    monkeypatch.setattr(wiring.broker_module, "HttpxProviderTransport", lambda: provider)

    class Keys:
        def __init__(self, **_kw):
            pass

        credential_for = staticmethod(lambda _context, name: HOST_KEYS[name])
        funding_source_for = staticmethod(lambda _context: "host")
        provider_funding_source_for = staticmethod(lambda _context, _provider: "host")
        champion_score_for = staticmethod(lambda _context: False)
        retry_miner_credential_for = staticmethod(lambda _context: False)
        mark_provider_fallback = staticmethod(lambda *_args: {"status": "none"})
        provider_restart_required_for = staticmethod(lambda *_args: False)
        code_review_key = staticmethod(lambda *_args: "test")
        champion_score_for = staticmethod(lambda _context: None)

    monkeypatch.setattr(wiring, "SubmissionProviderKeys", Keys)
    monkeypatch.setattr(wiring, "SubmissionCodeReviewer", lambda **kw: SimpleNamespace(**kw))
    monkeypatch.setattr(wiring, "ServiceConfig", lambda **kw: SimpleNamespace(**kw))
    monkeypatch.setattr(wiring, "ArenaService", lambda config: SimpleNamespace(
        config=config, scorer_policy={"judge_models": {}},
    ))
    monkeypatch.setattr(wiring, "create_app", lambda _service: object())
    service, _app = wiring.build_service_from_environment("shadow")
    return service, store, provider


def test_gateway_factory_combines_operator_bans_with_active_logging_findings(monkeypatch):
    active = False
    monkeypatch.setattr(wiring.collection_logging, "call_checks_active", lambda: active)
    monkeypatch.setattr(wiring, "banned_hotkeys_from_environment", lambda: ["operator-ban"])
    service, _, _ = _wired_factory(monkeypatch)
    assert service.config.banned_hotkeys_source() == ["operator-ban"]
    active = True
    assert service.config.banned_hotkeys_source() == ["logging-finding", "operator-ban"]


def test_pool_percent_environment_uses_future_default_and_preserves_override(monkeypatch):
    monkeypatch.delenv("LAB_ARENA_POOL_PERCENT", raising=False)
    assert wiring._pool_percent_from_environment() == 30

    monkeypatch.setenv("LAB_ARENA_POOL_PERCENT", "25")
    assert wiring._pool_percent_from_environment() == 25


def test_gateway_paid_calls_keep_frozen_45m_round_lease(monkeypatch):
    service, store, provider = _wired_factory(monkeypatch)
    factory = service.config.broker_factory
    current = factory(service, {"configuration_doc": {"lease_ttl_seconds": 3600}})
    legacy = factory(service, {"configuration_doc": {"lease_ttl_seconds": 1200}})
    assert isinstance(current, broker.Broker)
    assert current._lease_ttl_seconds == 3600
    assert legacy._lease_ttl_seconds == 1200

    parameters = {"url": "https://example.com/about"}
    settled = current.execute(CONTEXT, operation_id="scrapingdog.scrape",
                              parameters=parameters, action_sequence=1, timeout_ms=5000)
    assert settled.status == 200
    provider.fail = True
    uncertain = current.execute(CONTEXT, operation_id="scrapingdog.scrape",
                                parameters=parameters, action_sequence=2, timeout_ms=5000)
    assert uncertain.status == 502
    assert uncertain.call["outcome"] == "uncertain"
    assert store.renewals == [
        ("reserve", 3600), ("settle", 3600),
        ("reserve", 3600), ("uncertain", 3600),
    ]
    assert store.paid_at + timedelta(minutes=40) < store.lease_expires_at

    provider.fail = False
    provider.responses.append((200, {"data": []}))
    historical = legacy.execute(CONTEXT, operation_id="scrapingdog.scrape",
                                parameters=parameters, action_sequence=3, timeout_ms=5000)
    assert historical.status == 200
    assert store.renewals[-2:] == [("reserve", 1200), ("settle", 1200)]
    assert store.lease_expires_at == store.paid_at + timedelta(minutes=20)


def test_shadow_replay_route_refuses_unbound_frozen_round_before_paid_call(monkeypatch):
    service, store, provider = _wired_factory(monkeypatch)
    round_id = "arena-2026-10-08-judgeprobea"
    archive_hash = "sha256:" + "a" * 64
    source_url = (
        wiring.scoring_provider_compat.SHADOW_REPLAY_ROUTE_PREFIX
        + "arena-2026-10-07/"
        + archive_hash.removeprefix("sha256:") + ".tar.gz"
    )
    service.config.pinned_round_id = round_id
    service.config.defaults.baseline_source_url = source_url
    service._saved_output_replay = {
        "source_round": "arena-2026-10-07",
        "archive_hash": archive_hash,
        "score_provider_route": wiring.scoring_provider_compat.COMPATIBILITY_VERSION,
    }
    row = {
        "round_id": round_id,
        "configuration_doc": {
            "mode": "shadow", "rewards_enabled": False,
            "baseline_source_url": source_url, "lease_ttl_seconds": 3600,
        },
    }
    selected = service.config.broker_factory(service, row)
    assert selected._host_shadow_score_compat_round_id == round_id
    assert selected._host_shadow_score_compat_source_round_id == "arena-2026-10-07"
    for changed in (
        {**row, "configuration_doc": {**row["configuration_doc"], "rewards_enabled": True}},
        {**row, "configuration_doc": {**row["configuration_doc"], "mode": "live"}},
        {**row, "round_id": "arena-2026-10-08-other"},
    ):
        with pytest.raises(broker.BrokerError, match="broker_unavailable"):
            service.config.broker_factory(service, changed)
    assert not store.calls and not provider.sent


@pytest.mark.parametrize("historical", [False, True])
def test_gateway_broker_uses_round_judge_models_instead_of_current_defaults(monkeypatch, historical):
    from lab_arena import scoring

    current = dict(scoring.DEFAULT_JUDGE_MODELS)
    frozen = dict(current)
    frozen.update({
        "intent_details_review": "anthropic/claude-sonnet-4.5",
        "role_batch_check": "google/gemini-2.5-flash",
    })
    frozen.pop("industry_evidence_review", None)
    table = price_table()
    pricing = {component: "0" for component in broker.PRICED_COMPONENTS}
    pricing.update(prompt="0.000001", completion="0.000002")
    table["models"].update({model: dict(pricing) for model in (*current.values(), *frozen.values())})
    service, _store, _provider = _wired_factory(monkeypatch, prices=table)
    service.scorer_policy = {"judge_models": current}
    selected = frozen if historical else current
    instance = service.config.broker_factory(service, {"configuration_doc": {
        "lease_ttl_seconds": 3600, "scorer_policy": {"judge_models": selected},
    }})
    assert instance._judge_model_roles == selected
    for model in set(selected.values()):
        parameters, _ = instance._openrouter_parameters({
            "model": model, "messages": [{"role": "user", "content": "review"}],
        }, kind="score")
        assert parameters["model"] == model
    for model in set((*current.values(), *frozen.values())) - set(selected.values()):
        with pytest.raises(broker.BrokerError, match="model_not_allowed"):
            instance._openrouter_parameters({"model": model, "messages": []}, kind="score")


@pytest.mark.parametrize("industry_enabled", [False, True])
def test_gateway_frozen_industry_role_controls_outbound_route(monkeypatch, industry_enabled):
    import json
    from dataclasses import replace
    from lab_arena import operations

    model = "openai/gpt-6.1-sol"
    roles = {"company_fit_reverification": model}
    if industry_enabled:
        roles["industry_evidence_review"] = model
    table = price_table()
    pricing = {component: "0" for component in broker.PRICED_COMPONENTS}
    pricing.update(prompt="0.000001", completion="0.000005")
    table["models"][model] = pricing
    service, _store, provider = _wired_factory(monkeypatch, prices=table)
    # Current defaults must not add a role that an older round did not freeze.
    service.scorer_policy = {"judge_models": {"industry_evidence_review": model}}
    instance = service.config.broker_factory(service, {"configuration_doc": {
        "lease_ttl_seconds": 3600, "scorer_policy": {"judge_models": roles},
    }})
    provider.responses[:] = [(200, {"id": "gen-wired-industry", "model": model,
        "choices": [{"message": {"role": "assistant", "content": "ok"},
                     "finish_reason": "stop"}], "usage": {"cost": "0.0002"}})]
    result = instance.execute(replace(CONTEXT, kind="score"),
        operation_id="openrouter.chat", action_sequence=0, timeout_ms=65000,
        parameters={"model": model, "max_tokens": 2000,
                    "messages": [{"role": "user", "content": "review"}]})
    assert result.status == 200
    policy = json.loads(provider.sent[0]["body"])["provider"]
    if industry_enabled:
        assert policy["only"] == ["azure/us", "azure/eu"]
        assert policy["zdr"] is True and policy["data_collection"] == "deny"
    else:
        assert policy == dict(operations.OPENROUTER_STRICT_PROVIDER_POLICY)
