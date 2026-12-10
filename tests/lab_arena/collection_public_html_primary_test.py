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

from lab_arena import contracts, operations, runner, shim
from lab_arena.collection_workflow import CHAMPION_REV, PUBLIC_COMPANY_AGENT_REV
from lead_order_vault import standing_credit
from scripts import collection_research_worker as worker
from tests.lab_arena.test_deepline_catalog import frozen, row
from lab_arena import public_pages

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
APPROVED = {"tool": "firecrawl_scrape", "payload": public_pages.plain_html_payload(PAGE)}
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


def _job(harness, requests=(APPROVED,)):
    return {"deepline_catalog": CATALOG, "harness_commit": harness, "public_company_requests": list(requests)}


def _public_lease():
    return worker.research_lease(str(uuid.uuid4()), _job(PUBLIC_COMPANY_AGENT_REV), True)


def _server(tmp_path, lease):
    api = Api()
    state = runner.RunState(lease=lease, lease_token="local")
    return api, runner.WorkerSocketServer(tmp_path / "worker.sock", api, state)


def _frame(server, request):
    return json.loads(server.handle_frame(shim.build_operation_frame("deepline.execute", request, 60_000)))


def _scrape(url, **changes):
    return {"tool": "firecrawl_scrape", "payload": dict(public_pages.plain_html_payload(url), **changes)}


def test_public_company_lease_relays_the_approved_scrape(tmp_path):
    lease = _public_lease()
    assert lease["public_company_requests"] == [contracts.document_hash(APPROVED)]
    api, server = _server(tmp_path, lease)
    for request in (APPROVED, AGENT_ORDER):
        assert _frame(server, request)["status"] == 200
    assert len(api.frames) == 2
    for frame in api.frames:
        assert frame["operation_id"] == "deepline.execute"
        assert frame["parameters"] == APPROVED


@pytest.mark.parametrize("request_", [
    # Another plain-HTML page, such as an exhibit linked from the approved filing. The gateway would
    # end the whole job on it, so the Primary refuses it locally and the agent can carry on.
    _scrape("https://www.example.com/filings/ex99-1.htm"),
    _scrape("https://other.example.net/anything/exhibit-99.html"),
    _scrape(PAGE, proxy="stealth"),
    _scrape(PAGE + "?page=2"),
    _scrape("https://www.example.com/filings/report.pdf"),
    _scrape(PAGE, onlyMainContent=False),
    _scrape(PAGE, formats=["markdown", "rawHtml"]),
    _scrape(PAGE, waitFor=1000),
    {"tool": "firecrawl_scrape", "payload": {"url": PAGE, "formats": ["markdown"], "onlyMainContent": True,
                                             "parsers": [], "location": {"proxy": "basic"}}},
])
def test_public_company_lease_refuses_everything_but_the_approved_requests(tmp_path, request_):
    api, server = _server(tmp_path, _public_lease())
    assert _frame(server, request_).get("error") == "invalid_request"
    assert api.frames == []


def test_other_leases_keep_refusing_the_proxy_field(tmp_path):
    lease = worker.research_lease(str(uuid.uuid4()), _job(CHAMPION_REV), False)
    assert "public_company_requests" not in lease
    approved = [contracts.document_hash(APPROVED)]
    for refused in (lease, {**lease, "kind": "score", "public_company_requests": approved},
                    {**lease, "public_company_requests": approved[0]},
                    {**lease, "public_company_requests": [None, 7]}):
        api, server = _server(tmp_path, refused)
        assert _frame(server, APPROVED).get("error") == "invalid_request"
        assert api.frames == []


def test_http_route_follows_the_same_rule(tmp_path):
    url = "https://code.deepline.com/api/v2/integrations/firecrawl_scrape/execute"
    body = lambda request: json.dumps({"payload": request["payload"]}).encode()
    api, server = _server(tmp_path, _public_lease())
    status, _headers, _payload = server.handle_http("POST", url, body(AGENT_ORDER), {})
    assert status == 200 and len(api.frames) == 1 and api.frames[0]["parameters"] == APPROVED
    status, _headers, _payload = server.handle_http(
        "POST", url, body(_scrape("https://www.example.com/filings/ex99-1.htm")), {})
    assert status >= 400 and len(api.frames) == 1
    api, server = _server(tmp_path, worker.research_lease(str(uuid.uuid4()), _job(CHAMPION_REV), False))
    status, _headers, _payload = server.handle_http("POST", url, body(APPROVED), {})
    assert status >= 400 and api.frames == []
    # The validator flag alone admits any plain-HTML page; only the runner narrows it to the job.
    with pytest.raises(operations.OperationRequestError):
        operations.match_request("POST", url, body(APPROVED), {}, deepline_catalog=CATALOG)
    assert operations.match_request("POST", url, body(APPROVED), {}, deepline_catalog=CATALOG,
                                    public_company_html=True) == ("deepline.execute", APPROVED)
