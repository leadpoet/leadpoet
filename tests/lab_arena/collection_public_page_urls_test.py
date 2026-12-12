"""The public-company profile fetches exact corporate HTML pages, with or without a page suffix."""

import pytest

from lab_arena import contracts
from lab_arena.collection_research_capture import ResearchGrant
from lab_arena import public_pages


@pytest.mark.parametrize("url", [
    "https://www.upstart.com/news/pr/usf-credit-union-selects-upstart-for-personal-lending",
    "https://www.example.com/",
    "https://www.example.com",
    "https://www.example.com/about-us/",
    "https://ir.example.com/news-releases/news-release-details/acme-inc.-announces-partnership",
    "https://www.sec.gov/Archives/edgar/data/1647639/000164763926000084/0001647639-26-000084-index.htm",
    "https://www.example.com/press/2026/acme-launches-x.html",
    "https://investors.example.com/news/default.aspx",
    "https://ir.upstart.com/news-releases/news-release-details/usf-credit-union-selects-upstart-personal-lending",
    "https://www.example.com/v2.1/about",
])
def test_corporate_pages_are_public_html_requests(url):
    assert public_pages.public_html_page_url(url)
    assert public_pages.plain_html_request(public_pages.plain_html_payload(url))


@pytest.mark.parametrize("url", [
    "http://www.example.com/about",
    "https://www.example.com/about?ref=1",
    "https://www.example.com/about#team",
    "https://user:pw@www.example.com/about",
    "https://www.example.com/reports/annual-report.pdf",
    "https://www.example.com/deck.PPTX",
    "https://www.example.com/feed.xml",
    "https://www.example.com/data/companies.json",
    "https://www.example.com/files/export.tar.gz",
    "https://www.example.com/logo.png",
    "https://www.example.com/.env",
    # Disguised file suffixes and hidden folders that servers resolve to files.
    "https://www.example.com/x.pdf;jsessionid=1",
    "https://www.example.com/x;y/about",
    "https://www.example.com/x%2Epdf",
    "https://www.example.com/x%2epdf",
    "https://www.example.com/x.pd%66",
    "https://www.example.com/x.pdf.",
    "https://www.example.com/x.pdf%20",
    "https://www.example.com/x.pdf~",
    "https://www.example.com/x.json;",
    "https://www.example.com/file.pdf/",
    "https://www.example.com/file.pdf//",
    "https://www.example.com/.git/config",
    "https://www.example.com/a/./b",
    "https://www.example.com/a/../b",
    "https://www.example.com/x%5Cy.pdf",
    "https://www.example.com/x%00.html",
    "https://www.example.com/news/q3%20results",
    "https://www.example.com/news/acme launches",
    "https:///no-host",
    "ftp://www.example.com/file",
    None,
])
def test_non_pages_and_unsafe_urls_stay_refused(url):
    assert not public_pages.public_html_page_url(url)
    if isinstance(url, str):
        assert not public_pages.plain_html_request(public_pages.plain_html_payload(url))


def test_request_shape_is_still_exact():
    url = "https://www.example.com/news/acme-launches-x"
    payload = public_pages.plain_html_payload(url)
    assert public_pages.plain_html_request(payload)
    for change in ({"proxy": "stealth"}, {"parsers": ["pdf"]}, {"onlyMainContent": False}, {"formats": ["html"]}):
        assert not public_pages.plain_html_request(dict(payload, **change))


def _grant(urls, hosts):
    h = "sha256:" + "1" * 64
    return {
        "schema": "collection.public-company-research-grant.v1",
        "approvals": {"delegated_funding": h, "source_reuse": h, "personal_data": h},
        "batch_id": "pool-test",
        "registration_id": None,
        "miner_hotkey": None,
        "owner_coldkey": None,
        "payer_selection": "signed-provider-grants-v1",
        "terms_sha256": h,
        "scenario_id": "research-test",
        "icp_sha256": h,
        "model": "test-model",
        "expires_at": 4102444800,
        "hosts": hosts,
        "public_urls": urls,
        "deepline_requests": sorted({
            contracts.document_hash({"tool": "firecrawl_scrape", "payload": public_pages.plain_html_payload(u)})
            for u in urls
        }),
    }


def _bind(doc):
    return ResearchGrant(doc, contracts.document_hash(doc))


def test_grant_binds_extensionless_company_pages_and_refuses_documents():
    good = _grant([
        "https://www.upstart.com/news/pr/usf-credit-union-selects-upstart-for-personal-lending",
        "https://www.upstart.com/",
        "https://www.sec.gov/Archives/edgar/data/1647639/000164763926000084/0001647639-26-000084-index.htm",
    ], ["www.upstart.com", "www.sec.gov"])
    assert _bind(good).public_company
    for urls, hosts in (
        (["https://www.upstart.com/report.pdf"], ["www.upstart.com"]),
        (["https://www.upstart.com/news"], ["ir.upstart.com"]),
        (["https://www.upstart.com/news?page=2"], ["www.upstart.com"]),
    ):
        with pytest.raises(ValueError, match="exact approved corporate HTML sources"):
            _bind(_grant(urls, hosts))
    tampered = dict(good, deepline_requests=good["deepline_requests"][:1])
    with pytest.raises(ValueError, match="differ from the frozen URLs"):
        _bind(tampered)


@pytest.mark.parametrize("returned", [
    "https://example.com/jobs/?view=filtered",
    "https://example.com/another-page/",
    None,
])
def test_relay_keeps_paid_off_list_page_out_of_journal_and_worker(tmp_path, monkeypatch, returned):
    from types import SimpleNamespace
    from lab_arena import collection_research
    from lab_arena.collection_research_capture import ResearchJournal
    from lab_arena.service import LocalObjectStore

    url = "https://example.com/jobs/"
    grant = _bind(_grant([url], ["example.com"]))
    job = {"job_id": "test-job", "batch_id": "pool-test", "scenario_id": "research-test"}
    journal = ResearchJournal(grant, job, LocalObjectStore(tmp_path))
    frame = {"operation_id": "deepline.execute", "action_sequence": 4, "timeout_ms": 5000,
             "parameters": {"tool": "firecrawl_scrape", "payload": public_pages.plain_html_payload(url)}}
    calls = []

    def billed(request_id, params, *, with_cost):
        assert with_cost and params == frame["parameters"]
        calls.append(request_id)
        return {"status": "completed", "result": {"data": {
            "metadata": {"sourceURL": url, "url": returned}, "markdown": "unapproved-page-body",
        }}}, 2000

    # The catalog is tested in the licensed flow. Exercise the actual grant, journal and relay here.
    monkeypatch.setattr(collection_research.operations, "validate_operation_request", lambda op, p, **kwargs: p)
    broker = SimpleNamespace(job=job, catalog=None, deepline=billed)
    trace = {}
    with pytest.raises(ValueError, match="unverified public page"):
        collection_research._public_call(frame, broker, trace, journal=journal)

    assert calls == ["generate-research-4"] and not trace
    files = list(tmp_path.rglob("*.json"))
    assert files and all(b"unapproved-page-body" not in f.read_bytes() for f in files)


def test_returned_page_keeps_the_exact_source_and_empty_provider_outcomes():
    url = "https://example.com/jobs/"
    public_pages.verify_scraped_page(url, {"result": {"data": {"metadata": {"sourceURL": url, "url": url}}}})
    public_pages.verify_scraped_page(url, {"status": "no_result", "result": None})
    with pytest.raises(ValueError, match="unverified public page"):
        public_pages.verify_scraped_page(url, {"result": {"data": {"metadata": {"sourceURL": url + "other", "url": url}}}})
    with pytest.raises(ValueError, match="unverified public page"):
        public_pages.verify_scraped_page(url, {"status": "no_result", "result": {"data": {"markdown": "some page"}}})
