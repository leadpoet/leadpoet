"""The Primary relays a public-company job's approved plain-HTML scrape.

On 2026-12-09 the gateway admitted Firecrawl's basic mode for an approved
public-company page, but the Primary's own check of the agent's request did
not. Every approved scrape was refused as invalid_request before it reached the
gateway or a payer, so no research job could make its funded Deepline call.
"""

import base64
import json
import uuid

import pytest

from lab_arena import operations, runner, shim
from lab_arena.collection_workflow import CHAMPION_REV, PUBLIC_COMPANY_AGENT_REV
from lead_order_vault import standing_credit
from scripts import collection_research_worker as worker
from tests.lab_arena.test_deepline_catalog import frozen, row

PAGE = "https://www.example.com/filings/quarterly-report.htm"
SCHEMA = {
    "type": "object",
    "properties": {
        "url": {"type": "string"},
        "onlyMainContent": {"type": "boolean"},
        "formats": {"type": "array", "items": {"type": "string"}},
        "parsers": {"type": "array", "items": {"type": "string"}},
        "proxy": {"type": "string"},
    },
}
CATALOG = frozen(row(
    "firecrawl_scrape", provider="firecrawl", inputSchema=SCHEMA,
    pricing={"unit": "call", "currency": "USD", "summary": standing_credit.FIRECRAWL_BASE_SUMMARY},
))
APPROVED = {"tool": "firecrawl_scrape", "payload": standing_credit.plain_html_payload(PAGE)}
# The agent sent its keys in another order; only the content must match.
AGENT_ORDER = {"tool": "firecrawl_scrape", "payload": {
    "formats": ["markdown"], "onlyMainContent": True, "parsers": [], "proxy": "basic", "url": PAGE}}


class Api:
    def __init__(self):
        self.frames = []

    def provider(self, _run_id, _lease_token, frame):
        self.frames.append(frame)
        return {"status": 200, "headers": {"content-type": "application/json"},
                "body_b64": base64.b64encode(b'{"markdown":"page"}').decode(), "call": {}}


def _job(harness):
    return {"deepline_catalog": CATALOG, "harness_commit": harness}


def _server(tmp_path, lease):
    api = Api()
    state = runner.RunState(lease=lease, lease_token="local")
    return api, runner.WorkerSocketServer(tmp_path / "worker.sock", api, state)


def _error(raw):
    return json.loads(raw).get("error")


def test_public_company_lease_relays_the_approved_scrape(tmp_path):
    lease = worker.research_lease(str(uuid.uuid4()), _job(PUBLIC_COMPANY_AGENT_REV), True)
    assert lease["public_company_html"] is True
    api, server = _server(tmp_path, lease)
    for request in (APPROVED, AGENT_ORDER):
        reply = json.loads(server.handle_frame(shim.build_operation_frame("deepline.execute", request, 60_000)))
        assert reply["status"] == 200
    assert len(api.frames) == 2
    for frame in api.frames:
        assert frame["operation_id"] == "deepline.execute"
        assert frame["parameters"] == APPROVED


@pytest.mark.parametrize("payload", [
    dict(APPROVED["payload"], proxy="stealth"),
    dict(APPROVED["payload"], url=PAGE + "?page=2"),
    dict(APPROVED["payload"], url="https://www.example.com/filings/report.pdf"),
    dict(APPROVED["payload"], onlyMainContent=False),
    dict(APPROVED["payload"], formats=["markdown", "rawHtml"]),
])
def test_public_company_lease_still_refuses_anything_but_plain_html(tmp_path, payload):
    lease = worker.research_lease(str(uuid.uuid4()), _job(PUBLIC_COMPANY_AGENT_REV), True)
    api, server = _server(tmp_path, lease)
    reply = server.handle_frame(shim.build_operation_frame(
        "deepline.execute", {"tool": "firecrawl_scrape", "payload": payload}, 60_000))
    assert _error(reply) == "invalid_request"
    assert api.frames == []


def test_other_leases_keep_refusing_the_proxy_field(tmp_path):
    lease = worker.research_lease(str(uuid.uuid4()), _job(CHAMPION_REV), False)
    assert "public_company_html" not in lease
    for refused in (lease, {**lease, "kind": "score", "public_company_html": True},
                    {**lease, "public_company_html": "true"}):
        api, server = _server(tmp_path, refused)
        reply = server.handle_frame(shim.build_operation_frame("deepline.execute", APPROVED, 60_000))
        assert _error(reply) == "invalid_request"
        assert api.frames == []


def test_http_route_follows_the_same_rule():
    url = "https://code.deepline.com/api/v2/integrations/firecrawl_scrape/execute"
    body = json.dumps({"payload": AGENT_ORDER["payload"]}).encode()
    with pytest.raises(operations.OperationRequestError):
        operations.match_request("POST", url, body, {}, deepline_catalog=CATALOG)
    operation, parameters = operations.match_request(
        "POST", url, body, {}, deepline_catalog=CATALOG, public_company_html=True)
    assert operation == "deepline.execute"
    assert parameters["tool"] == "firecrawl_scrape" and parameters["payload"] == APPROVED["payload"]
