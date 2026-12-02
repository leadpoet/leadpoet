"""A research enrollment and its paid fetch must bind the same signed consent and reservation."""
import base64
import hashlib
import json

import pytest

from lead_order_vault import envelope
from lead_order_vault.vault import UpstreamResponse
from tests.lead_order_vault.vault_test import HOTKEY, VAULT_KEY, _call, _vault


@pytest.mark.parametrize("single", [False, True])
def test_research_envelopes_and_paid_fetch_use_one_reserved_request(single):
    keys = {"openrouter_api_key": "test-openrouter", "openrouter_management_key": "test-management",
            "deepline_api_key": "test-deepline"}
    if single:
        keys = {"deepline_api_key": keys["deepline_api_key"]}
    digest = lambda raw: hashlib.sha256(raw).hexdigest()
    consent = {"body": {"credentials_sha256": "sha256:" + digest(envelope.canonical(keys)),
                         "task_scope": "live_gtm_research"}, "hotkey": HOTKEY}
    if single:
        consent["body"]["funded_provider"] = "deepline"
    sealed = envelope.seal_standing_keys(consent, {"encryption": {"public_key": VAULT_KEY}}, keys, paid=True)
    expected = envelope.standing_purpose("paid", "sha256:" + digest(envelope.canonical(consent)))
    sealed_deepline = sealed["envelope" if single else "deepline_envelope"]
    assert envelope.read_header(sealed_deepline)[0].purpose == expected
    fetches = []
    claims = []

    def upstream(method, host, path, headers, body, timeout, max_bytes):
        if host == "gateway.subnet71.com":
            claim = json.loads(body)
            claims.append(claim)
            return UpstreamResponse(200, [], json.dumps(dict(authorized=True, request_hash=claim["request_hash"],
                                                              boot=claim["boot"])).encode())
        assert host == "code.deepline.com"
        fetches.append((method, path))
        return UpstreamResponse(200, [("x-deepline-request-id", "exec_123")], b'{"request_id":"exec_123"}')

    vault = _vault(upstream)
    wire = envelope.canonical({"operation": "exa_search", "provider": "exa", "payload": {"query": "example"}})
    request = _call("https://code.deepline.com/api/v2/integrations/exa_search/execute",
                    sealed_deepline, body_b64=base64.b64encode(wire).decode())
    scope = {"job":"research-job", "lease":"lease", "request":"generate-research-2"}
    paid = vault.standing_call({"request":request, "standing":scope})
    receipt = paid["receipt"]["document"]
    assert claims[0]["request_hash"] == digest(wire)
    assert claims[0]["tool"] == "exa_search"
    assert receipt["deepline_request_id"] == "exec_123"
    assert (receipt["deepline_operation"], receipt["deepline_provider"]) == ("exa_search", "exa")
    lookup = {**request, "method":"GET", "body_b64":None,
              "url":"https://code.deepline.com/api/v2/billing/usage?request_id=exec_123"}
    vault.standing_call({"request":lookup,"standing":{"job":scope["job"],"request":scope["request"],
                                                     "original_receipt":paid["receipt"]}})
    assert [m for m, _ in fetches] == ["POST","GET"]
    assert claims[1]["readback"] is True


def test_only_one_worker_can_consume_the_research_reservation(pool):
    from concurrent.futures import ThreadPoolExecutor
    from uuid import uuid4
    from tests.lab_arena.collection_live_gtm_research_pg_test import (
        SCRIPTS, _claim_research, _research_enrollment, apply, capacity, digest, install_governor, migrate,
    )
    p = pool
    migrate(p)
    install_governor(p)
    for number in (774, 776, 777, 778, 779, 780, 782, 783, 786, 787, 788, 789, 790,
                   791, 792, 793, 794, 795, 797, 798):
        apply(p, next(SCRIPTS.glob(f"{number}-*.sql")))
    p.activate()
    grant = _research_enrollment(p, 0, 1, 100000)
    assert p.rpc("register", *grant)["status"] == "enrolled"
    assert capacity(p)
    token = "sha256:" + digest("leased")
    job = _claim_research(p, "receipt-check", token=token, licensed_registration=grant[0])
    request = "generate-research-1"
    assert p.reserve(job, token, request, 1500, provider="deepline") == "reserved"
    args = (job["job_id"],token,request,str(uuid4()),digest(grant[7].adapted["ciphertext_b64"]),
            job["miner_hotkey"],digest(request),job["registration_id"],job["batch_id"],job["scenario_id"],job["model"])
    assert p.rpc("consume_research_request", *args[:-2], "research-other", args[-1], None, 1) is None
    with ThreadPoolExecutor(2) as workers:
        decisions = list(workers.map(lambda _:p.rpc("consume_research_request",*args,None,1), range(2)))
    assert sum(bool(d and d["authorized"]) for d in decisions) == 1


from tests.lab_arena.collection_standing_pool_pg_test import db, pool  # pytest database fixtures
