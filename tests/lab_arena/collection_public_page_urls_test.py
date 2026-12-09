"""The public-company profile fetches exact corporate HTML pages, with or without a page suffix."""

import pytest

from lab_arena import contracts
from lab_arena.collection_research_capture import ResearchGrant
from lead_order_vault import standing_credit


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
    assert standing_credit.public_html_page_url(url)
    assert standing_credit.plain_html_request(standing_credit.plain_html_payload(url))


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
    assert not standing_credit.public_html_page_url(url)
    if isinstance(url, str):
        assert not standing_credit.plain_html_request(standing_credit.plain_html_payload(url))


def test_request_shape_is_still_exact():
    url = "https://www.example.com/news/acme-launches-x"
    payload = standing_credit.plain_html_payload(url)
    assert standing_credit.plain_html_request(payload)
    for change in ({"proxy": "stealth"}, {"parsers": ["pdf"]}, {"onlyMainContent": False}, {"formats": ["html"]}):
        assert not standing_credit.plain_html_request(dict(payload, **change))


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
            contracts.document_hash({"tool": "firecrawl_scrape", "payload": standing_credit.plain_html_payload(u)})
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
