from types import SimpleNamespace
from urllib.parse import urlsplit

import pytest

from lab_arena import collection_sales_workflows as sales
from lead_order_vault import vault


@pytest.fixture
def confirm():
    model = sales.ranked.OPUS_56
    arm = dict(model=model, revision=sales.ranked.REVISIONS[model], policy=sales.policy(model),
               reasoning=dict(sales.OPUS_MEDIUM))
    messages = [dict(role="user", content="Synthetic test prompt")]
    body = sales._body(arm, messages, dict(schema=None, checks={}), 0, study="opus-confirm-1315")
    return arm, messages, body


def test_confirm_visible_wire(confirm):
    _, messages, body = confirm
    assert body["messages"] == messages
    assert "response_format" not in body
    assert body["reasoning"] == sales.OPUS_MEDIUM
    vault.check_evaluation_body(body, len(sales.ranked.wire_bytes(body)))


def test_confirm_rejects_unreviewed_wire_changes(confirm):
    arm, messages, body = confirm
    for changed in (dict(body, temperature=0), dict(body, reasoning={"effort": "low", "exclude": False}),
                    dict(body, response_format=None), dict(body, max_tokens=8193), dict(body, usage={"include": 1}),
                    dict(body, messages=[dict(role="user", content="")]),
                    dict(body, messages=[dict(role="assistant", content="wrong role")]),
                    dict(body, provider=dict(body["provider"], allow_fallbacks=True)),
                    dict(body, provider=dict(body["provider"], data_collection="allow")),
                    dict(body, messages=[dict(role="system", content="extra"), *messages])):
        with pytest.raises(ValueError):
            vault.check_evaluation_body(changed, len(sales.ranked.wire_bytes(changed)))
    with pytest.raises(ValueError):
        sales._body(arm, messages, dict(schema={}, checks={}), 0, study="opus-confirm-1315")


def authorize(body, decision, request="eval-0"):
    fake = SimpleNamespace(boot_id="test-boot", _standing_decision=decision)
    scope = dict(namespace=vault.EVALUATION_NAMESPACE, purpose=vault.EVALUATION_PURPOSE,
                 job="test-job", lease="test-lease", request=request)
    header = SimpleNamespace(provider="openrouter", miner_hotkey="test-hotkey")
    return vault.Vault._authorize_evaluation_chat(fake, scope, "POST", urlsplit("/api/v1/chat/completions"),
                                                 sales.ranked.wire_bytes(body), "test-seal", header)


def test_confirm_vault_binds_single_user_turn(confirm):
    _, messages, body = confirm

    def decision(claim):
        assert claim["initial_messages_sha256"] == "sha256:" + sales.ranked.digest(messages)
        assert claim["response_schema_sha256"] == "sha256:" + sales.ranked.digest(None)
        assert claim["assistant_history"] == [] and claim["zero_retention"] is False
        return dict(claim, authorized=True)

    assert authorize(body, decision) is False  # no optional credit observation
    with pytest.raises(vault.VaultError):
        authorize(body, decision, request="eval-1")


@pytest.mark.parametrize("field", ["authorized", "request_hash", "initial_messages_sha256", "route", "model",
                                   "response_schema_sha256", "zero_retention", "tokens", "limits"])
def test_single_user_needs_the_exact_gateway_approval(confirm, field):
    def decision(claim):
        return {k: v for k, v in dict(claim, authorized=True).items() if k != field}

    with pytest.raises(vault.VaultError):
        authorize(confirm[2], decision)
