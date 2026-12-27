"""Lead-order boundaries that AGENTS.md used to state in prose (docs/gamma-lead-orders.md)."""

from __future__ import annotations

import json

import pytest

from lab_arena import signing
from lab_arena.lead_orders import receipts
from lab_arena.lead_orders.service import LeadOrderService, LeadOrderServiceError

ALICE = "5" + "A" * 47
RECEIPT_FIELDS = {
    "call_count", "calls_merkle_root", "charge_microusd", "hold_microusd", "hotkey", "keys",
    "leads_delivered", "leads_requested", "mode", "order_id", "policy_hash", "policy_version",
    "receipt_hash", "rewards_microusd", "schema_version", "settled_epoch", "signature",
    "spend_ceiling_microusd", "spend_microusd", "status",
}
KEY_FIELDS = {"provider", "miner_hotkey", "public_fingerprint", "calls", "settled_microusd", "uncertain_calls"}
PRIVATE = {"model": "openai/gpt-x", "messages": [{"role": "user", "content": "lead jane@acme.test"}],
           "operation": "people_search", "prompt": "find VP Sales", "tool_name": "deepline.search"}


def _calls(count):
    return [{"sequence": i, "call_id": f"c{i}", "provider": "openrouter", "miner_hotkey": ALICE,
             "public_fingerprint": "sha256:" + "0" * 32, "reserved_microusd": 5, "status": "settled",
             "cost_microusd": 3, "key_id": "k1", **PRIVATE} for i in range(count)]


def test_receipts_publish_only_totals_and_a_merkle_root():
    order = {"order_id": "o", "hotkey": ALICE, "mode": "shadow", "policy_version": 1, "status": "delivered",
             "leads_requested": 10, "leads_delivered": 10, "hold_microusd": 2_000_000,
             "spend_ceiling_microusd": 5_000_000, "spend_microusd": 15, "charge_microusd": 2_000_000,
             "settled_epoch": 9}
    receipt = receipts.sign_receipt(signing.LocalSigner.generate(), receipts.build_receipt(
        order=order, calls=_calls(5), rewards={ALICE: 18}, policy_hash="sha256:" + "1" * 64))
    assert set(receipt) == RECEIPT_FIELDS
    assert all(set(row) == KEY_FIELDS for row in receipt["keys"])
    text = json.dumps(receipt)
    for value in ("sequence", "key_id", "call_id", *PRIVATE, "jane@acme.test", "VP Sales", "gpt-x"):
        assert value not in text


class _View(LeadOrderService):
    def __init__(self):  # Only the payload checks run; the store is never reached.
        pass

    def _running_view(self, order_id):
        return {"status": "running", "leads_requested": 10}


@pytest.mark.parametrize("url", [
    None, "", "http://files.example/o.csv", "s3://bucket/o.csv", "/srv/gateway/o.csv", "https://" + "a" * 2050,
    "https://", "https:///file.csv", "https://?token=example", "https://#part", "https:// ",
    "https://bad host/o.csv", "https://files.example:bad/o.csv", "https://[broken/o.csv",
    "https://user@files.example/o.csv", "https://files.example/\nfile", "HTTPS://files.example/o.csv",
])
def test_delivered_orders_need_an_external_https_delivery_url(url):
    payload = {"status": "delivered", "leads_delivered": 3}
    if url is not None:
        payload["delivery_url"] = url
    with pytest.raises(LeadOrderServiceError) as refused:
        _View().finish("o", payload)
    assert (refused.value.status, refused.value.code) == (422, "delivery_url_invalid")


def test_finish_refuses_lead_data_in_the_payload():
    with pytest.raises(LeadOrderServiceError) as refused:
        _View().finish("o", {"status": "delivered", "leads_delivered": 1,
                             "delivery_url": "https://f.example/x", "leads": [{"email": "jane@acme.test"}]})
    assert refused.value.code == "finish_invalid"
