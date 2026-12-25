"""Evaluation rosters choose bounded chat options; existing rosters stay frozen."""

from types import SimpleNamespace
from unittest.mock import Mock
from urllib.parse import urlsplit

import pytest

from lab_arena import (
    broker,
    collection_gtm_workflows as gtm,
    collection_icp_fit as icp_frontier,
    collection_ranked_spec as ranked_spec,
    collection_vault as gateway,
    ranked_campaign,
)
from lab_arena.collection_sales_workflows import policy as sales_policy
from lab_arena.evaluation_request_options import REASONING_OFF, with_options
from lead_order_vault import envelope, icp_fit
from lead_order_vault.vault import (
    EVALUATION_NAMESPACE,
    EVALUATION_PURPOSE,
    MAX_EVALUATION_MESSAGES,
    MAX_PROVIDER_BODY,
    Vault,
    VaultError,
    check_evaluation_body,
)

# Frozen identities of every evaluation roster registered before rosters could
# set request options. A roster that sets no options must keep them exactly.
GTM_ROSTERS = {
    "gate0": ("pool-cb3d63271ff1eea7085878da00bb391f541b70974d1fe76f7ccd0405a9b60fa9",
              "4b32d157f428027bed7f497165e88d8c6217ac28c657d617f68bd2d1f6502743"),
    "sonnet": ("pool-e029aae0095f09abd5b45166f618735a12b6b8b4051d96a2a0bbddbd0a505d7e",
               "b108a4339ddc159caae7eae249c1ced2919ddaf0597204b6c26655bbcaf8d3f9"),
    "sol_sonnet": ("pool-879940d5f045db2df1ff9227bf5bec13e8046b26691cc5b398ac92556631a6f6",
                   "68d37b63fc6328322c3fc03cdf35399670ec0ad990f589c19ebc94cf91ab731a"),
    "opus_sol": ("pool-8e4bd225a376b4cceba502637e8e104c484153a836b4075b2aab6d301889b5ff",
                 "19bb4afea1adcfd9a03bd5c3cfc1aa03120aae85ef0e05ca95c2d0b62e2f9950"),
    "open27b": ("pool-fa9c7b002b5dff1b51c6df13b0c264cedda16103a8c938e1f2ee9eaaa5ef0415",
                "48a7ac66886bf5cdb33c697c525e523e53c7f597fa6397fcd085786bb997eb70"),
    "kimi_mistral": ("pool-c277713e8d771f3d9e85b9a46803c5fed0dd253ad596539ebbe60d3c703edf3b",
                     "98ea2d7916b7035bb1854f1c7d962155a6cb891d412fcef5ac16474dcdd6bf3f"),
    "nemotron_flash": ("pool-558c992bbb73adeece5e3635909034390f4d884b62943175be25240ac13db9a6",
                       "57e09713a380098543d304ebfead3cd4b6d85e090dd9408d5e0f8c3efad03422"),
    "small_mini": ("pool-d2fd638bc2f7fdbc4c8b836e1da7eba1068a9338fba96753b38fa9fb771597b0",
                   "b0eab7847404d6bcfe86c52b5317713cb828646c5511f9fdb66a8e09fa53daf1"),
}
ICP_FRONTIER_ROSTERS = {
    "frontier": ("pool-f5a432a3fdeddbe348cef434406ca45e589d6d314cad272bfa5735ffed74bd96",
                 "bbb4f2b60977b8ee0a97ed569654ef7a1f2c84c4020671838313602508cb9ac7"),
    "open_qwen_kimi": ("pool-902e532b4b96a676f60286438a88705143121a49542ecea2ba9eee9ae279730b",
                       "b9b60e4a5701b6b10defb15f19e98f3b9d85045d7910d72b0ff4360d29c05790"),
    "small_flash": ("pool-68678c396849f25169ca4c925a519a75735da0d71d31634e6d4ab16a1112fb08",
                    "ce694cbf27431bacf489699ef9e058f572ed4e236f193866771b950c4bc22b5d"),
    "mini_luna": ("pool-6cfde0685cd7619321e069ca4aaa9af1b3a925bd8c08369fba34978f616b780d",
                  "f146132f4ee12d956d025b288591a46eb747caff81fa5d473f7c41acd43b2eb0"),
}
RANKED_BATCHES = {
    "default": "pool-cdee88411edaf34cfb9253409c5296d564935aeaf0d4bd493682514521a6c8aa",
    "public_actions": "pool-278d246327e615b545d1c6c16f5999784e8d1f44db49e6227adaabfb33668afd",
    "bounded_actions": "pool-50a22ff5f7bd980be308923e983292e7966f47c076e73233894e2bc20ad6edf4",
    "gate0": "pool-85db70d1bfb3bc982993dd1b2d851f0e3f3d3aa61cfc5ae8102c62ad09d6dfe8",
    "sol_sonnet": "pool-0fe37a6f2608c07ed25a9c32ac9ba286ef9566d183cf5f78c9c15ae7b9f72c43",
    "open27b": "pool-7372ef85eb63447f9eb9193557de089e45615dd7d56e4a71c4847b36f8a20333",
    "qwen_sol": "pool-945962594a38a22e6f8bb255d00cf42c62aaa1ac9d5ac011d973b638639f8d2d",
    "mini_qwen": "pool-9adfd9ff37eb61ce071251137d1c0459d8759b12589e1c047158c447c35f9e13",
    "kimi_flash": "pool-ade865f1c0c30f5375f96c41224b114085a360d08485cd562f6f0258de3dcc04",
    "small_nemotron": "pool-7d5a00261af76a0f2d5fc9d7e9ba6770a9c0d10e5d8ec8d3fc0e144504e98c26",
    "mini_luna": "pool-88a760d9767a3c4bdfa138934bb45a0686033b40476d3d3ef08ea9c362b8843c",
    "submit_checks": "pool-0a56f3dab21db42cf5e9e5cee26980dd7d75daad8ab895d3dc8565201cb84ca3",
    "qwen_submit_checks": "pool-c9a95baecf6bafb4073e73ae5e41685f9d577ccc21c8d1b34f819abfeeeee411",
}
ICP_FIT_BATCH = "pool-e1230b4a3b15ef6dbf9646881e33235e67ed1b9161f7d46541c4609034b3183d"
CASE = "GTM-s41"


@pytest.mark.parametrize("roster", sorted(GTM_ROSTERS))
def test_existing_gtm_roster_identity_is_unchanged(roster):
    assert (gtm.batch_id(roster), gtm.manifest(roster)["protocol_sha256"]) == GTM_ROSTERS[roster]


@pytest.mark.parametrize("roster", sorted(ICP_FRONTIER_ROSTERS))
def test_existing_icp_frontier_roster_identity_is_unchanged(roster):
    identity = (icp_frontier.frontier_batch_id(roster), icp_frontier.frontier_manifest(roster)["protocol_sha256"])
    assert identity == ICP_FRONTIER_ROSTERS[roster]


@pytest.mark.parametrize("variant", sorted(RANKED_BATCHES))
def test_existing_ranked_batch_identity_is_unchanged(variant):
    assert ranked_spec.batch_id(**({} if variant == "default" else {variant: True})) == RANKED_BATCHES[variant]
    assert icp_fit.batch_id() == ICP_FIT_BATCH


def test_every_existing_frozen_evaluation_request_still_passes_the_vault_body_check():
    models = sorted(gtm._allowed_gtm_models())
    for cid in gtm.cases():
        for model in models:
            request = gtm.request_for(model, cid)
            check_evaluation_body(request, len(ranked_campaign.wire_bytes(request)))
            assert ranked_campaign.digest(with_options(request)) == gtm.request_hashes()[model, cid]
    for cid in icp_fit.cases():
        for model in icp_frontier.all_frontier_routes():
            request = icp_frontier.frontier_request(model, cid)
            check_evaluation_body(request, len(ranked_campaign.wire_bytes(request)))


def test_reasoning_off_option_passes_the_vault_body_check():
    request = gtm.request_for(ranked_campaign.MINI, CASE)
    combined = with_options(request, REASONING_OFF)
    assert combined == {**request, "reasoning": {"enabled": False}}
    assert "reasoning" not in request
    check_evaluation_body(combined, len(ranked_campaign.wire_bytes(combined)))
    # The constant is never shared into a frozen request.
    combined["reasoning"]["enabled"] = True
    assert REASONING_OFF == {"reasoning": {"enabled": False}}


@pytest.mark.parametrize(
    "options, reason",
    [
        ({"reasoning": {"enabled": False, "exclude": True}}, "evaluation_request_options_hide_reasoning"),
        ({"plugins": [{"id": "web"}]}, "evaluation_request_options_invalid"),
        ({"max_tokens": 10}, "evaluation_request_options_invalid"),
        ({"reasoning": {"max_tokens": 100_000}}, "evaluation_request_options_invalid"),
        ({"temperature": 3}, "evaluation_request_options_invalid"),
        ({"temperature": 10**400}, "evaluation_request_options_invalid"),
    ],
)
def test_roster_options_the_vault_would_refuse_fail_before_freezing(options, reason):
    with pytest.raises(ValueError, match=reason):
        with_options(gtm.request_for(ranked_campaign.MINI, CASE), options)


def _authorize_through_gateway(monkeypatch, wire, *, rpc):
    token = "fixture-token" * 4
    monkeypatch.setenv("LAB_ARENA_STANDING_VAULT", "1")
    monkeypatch.setenv("LEAD_ORDER_VAULT_CALLER_TOKEN", token)
    monkeypatch.setattr(gateway, "route_prices", lambda *args, **kwargs: dict.fromkeys(broker.PRICED_COMPONENTS, "0"))
    db = SimpleNamespace(rpc=Mock(side_effect=rpc))
    vault = Vault.__new__(Vault)
    vault.boot_id = "boot-1"
    vault._standing_decision = lambda doc: gateway.consume(db, doc, envelope.reservation_mac(token.encode(), doc))
    scope = dict(namespace=EVALUATION_NAMESPACE, purpose=EVALUATION_PURPOSE, job="job-1", lease="lease-1",
                 request="eval-0")
    header = SimpleNamespace(provider="openrouter", miner_hotkey="miner")
    result = Vault._authorize_standing(
        vault, scope, "POST", urlsplit("/api/v1/chat/completions"), wire, "sealed", header
    )
    return result, db


def test_gateway_refuses_reasoning_for_a_roster_that_did_not_build_it_in(monkeypatch):
    # mini_off_luna (906) freezes reasoning off for Mini; no roster freezes low effort.
    request = with_options(gtm.request_for(ranked_campaign.MINI, CASE), {"reasoning": {"effort": "low"}})

    def never(name, params):
        raise AssertionError("no reservation for a request outside every frozen roster")

    with pytest.raises(VaultError, match="evaluation_reservation_unavailable"):
        _authorize_through_gateway(monkeypatch, ranked_campaign.wire_bytes(request), rpc=never)


def test_gateway_and_vault_authorize_reasoning_off_once_a_roster_freezes_it(monkeypatch):
    model = ranked_campaign.MINI
    request = with_options(gtm.request_for(model, CASE), REASONING_OFF)
    frozen = dict(gtm.request_hashes())
    frozen[model, CASE] = ranked_campaign.digest(request)
    monkeypatch.setattr(gtm, "request_hashes", lambda: frozen)

    def native(name, params):
        assert name == "collection_consume_evaluation_request_v2"
        assert params["p_hash"] == frozen[model, CASE]
        return {"authorized": True, "request_hash": params["p_hash"], "boot": params["p_boot"]}

    result, db = _authorize_through_gateway(monkeypatch, ranked_campaign.wire_bytes(request), rpc=native)
    assert result is False
    assert db.rpc.call_count == 1


@pytest.mark.parametrize("model", sorted(ranked_campaign.PRICE_LIMITS))
def test_every_priced_evaluation_model_fits_the_call_cap_at_the_body_limit(model):
    """A full ranked conversation at the 1 MiB wire limit stays under the per-call cap."""
    messages = [{"role": "system", "content": "s"}, {"role": "user", "content": "u"}]
    filler = "x" * 8_000
    while len(messages) < MAX_EVALUATION_MESSAGES:
        messages += [{"role": "assistant", "content": filler}, {"role": "user", "content": filler}]
    request = {
        "model": model,
        "messages": messages,
        "response_format": {"type": "json_schema", "json_schema": {
            "name": "action", "strict": True, "schema": {"type": "object"}}},
        "max_tokens": max(ranked_campaign.ranked_max_output_tokens(model), 32_768),
        "provider": sales_policy(model),
        "usage": {"include": True},
    }
    size = len(ranked_campaign.wire_bytes(request))
    assert 1_000_000 < size <= MAX_PROVIDER_BODY
    check_evaluation_body(request, size)
