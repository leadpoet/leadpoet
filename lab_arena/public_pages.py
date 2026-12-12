"""Which public corporate pages a funded research job may fetch, and how.

Only the gateway runs these rules: it authorizes each Firecrawl request by its
exact parameters before the vault opens a key. They sit outside the measured
vault image, so a change here needs no vault release. The fixed payload keeps
document parsers off and the basic proxy on, which is what bounds the spend.
"""

from collections.abc import Mapping


def plain_html_payload(url):
    return {"url": url, "formats": ["markdown"], "onlyMainContent": True, "proxy": "basic", "parsers": []}


# A public corporate HTML page: a company's site, product page, newsroom release
# or a filing index. Most such pages are served without a file suffix
# (/news/pr/acme-launches-x, /about/). The signed terms cover HTML pages, so a
# path may end in an HTML page suffix or carry no file suffix at all. Any other
# file type (PDF, office documents, data feeds, images, archives) stays refused,
# and the request still disables document parsers.
PUBLIC_PAGE_SUFFIXES = frozenset({"htm", "html", "shtml", "xhtml", "asp", "aspx", "php", "jsp", "cfm"})


def public_html_page_url(value):
    """True for an exact https corporate page URL that the public profile may fetch."""
    from urllib.parse import unquote, urlsplit

    if not isinstance(value, str) or len(value) > 2048 or any(c.isspace() for c in value):
        return False
    try:
        url = urlsplit(value)
        if not (url.scheme == "https" and url.hostname and url.username is None and url.password is None
                and not url.query and not url.fragment):
            return False
    except ValueError:
        return False
    # Judge the path the server will see: decode escapes (%2E, %66) first.
    path = unquote(url.path)
    if any(c.isspace() or ord(c) < 32 or ord(c) == 127 or c in ";\\" for c in path):
        return False  # path parameters and separators servers strip or remap
    segments = path.split("/")
    if any(part.startswith(".") for part in segments):
        return False  # hidden files and folders, "." and ".." are not pages
    names = [part for part in segments if part]
    if not names:
        return True  # the site root
    # A trailing slash does not hide the file it follows (/report.pdf/).
    name = names[-1]
    if name != name.rstrip(".~"):
        return False  # servers drop a trailing dot or tilde and serve the file
    stem, dot, suffix = name.rpartition(".")
    if not dot or not suffix.isalnum():
        return True  # no file suffix: an ordinary page or directory path
    return suffix.lower() in PUBLIC_PAGE_SUFFIXES


def plain_html_request(payload):
    if not isinstance(payload, Mapping) or not isinstance(payload.get("url"), str):
        return False
    if payload != plain_html_payload(payload["url"]) or payload.get("onlyMainContent") is not True:
        return False
    return public_html_page_url(payload["url"])


def verify_scraped_page(requested_url, response):
    """A paid public scrape may only supply the page the grant approved."""
    result = response.get("result") if isinstance(response, Mapping) else None
    if isinstance(response, Mapping) and response.get("status") == "no_result" and result is None:
        return
    data = result.get("data") if isinstance(result, Mapping) else None
    metadata = data.get("metadata") if isinstance(data, Mapping) else None
    if (not isinstance(metadata, Mapping) or metadata.get("sourceURL") != requested_url
            or metadata.get("url") != requested_url):
        raise ValueError("unverified public page returned by research provider")
