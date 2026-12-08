"""Independent Safe SDK reference vector and Base authorization checks."""
import pytest

from lab_arena.lead_orders.registry_authority import check_safe
from lead_order_vault import chain, endpoint_registry as reg


def test_safe_protocol_kit_personal_sign_vector():
    # @safe-global/protocol-kit 8.0.13 calculateSafeMessageHash(
    #   safe, hashSafeMessage(message), "1.5.0", 8453n)
    policy = dict(scope=dict(provider="exa", host="api.exa.ai", auth="x-api-key",
                             signers=list(reg.SAFE_OWNERS)), version=1, issued_at=1800000000,
                  expires_at=1800086400, routes=[dict(method="POST", path="/search")])
    assert reg.safe_domain().hex() == "d18565243feaaf4de133f6b8410856d62763e20ea879b06dd6becc2cdf6a8e84"
    assert reg.safe_message_hash(policy).hex() == "84a27a3b73279fa4fb4e2832ed9ba042fc7693234984bb0980f3b5efc0fbaff4"
    # viem signMessage over the raw SDK digest, Safe-adjusted v. A valid
    # signature from this fixture account must never authorize production.
    sig = ("32f979d6903938a68d69a0ffd67564ef558a804be755c3281b7add3c9e02ead8"
           "3cff5c0fa3686f2647120b712e9b249aadbce8edc5218eacee8dbe6fa8d14c3720")
    assert reg.signer(policy, sig) == "0xae0478140036d14e93a7b7482512e1d91745b650"
    with pytest.raises(ValueError):
        reg.verify(dict(policy=policy, signatures=[sig, sig]), now=1800000001)


@pytest.mark.parametrize("change", [None, "chain", "owner", "owners", "threshold", "domain"])
def test_install_requires_current_two_owner_safe(monkeypatch, change):
    def batch(url, reads):
        assert all(params[-1] == "0xabc" for method, params in reads.values() if method == "eth_call")
        replies = dict(chain="0x2105", owner="0x" + reg.SAFE[2:].zfill(64),
                       owners="0x" + format(32, "064x") + format(2, "064x")
                       + "".join(a[2:].zfill(64) for a in reversed(reg.SAFE_OWNERS)),
                       threshold="0x" + format(2, "064x"), domain="0x" + reg.safe_domain().hex())
        if change:
            replies[change] = "0x" + format(1, "064x")
        return {k: {"result": v} for k, v in replies.items()}

    monkeypatch.setattr(chain, "_rpc", lambda *args: "0xabc")
    monkeypatch.setattr(chain, "_batch_results", batch)
    scope = {"signers": list(reg.SAFE_OWNERS)}
    if change:
        with pytest.raises(ValueError, match="registry_safe_changed"):
            check_safe(scope, "fixture")
    else:
        check_safe(scope, "fixture")
