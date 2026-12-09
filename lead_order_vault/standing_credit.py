"""Redacted OpenRouter credit facts shared by the standing worker and measured vault."""

import hashlib
from collections.abc import Mapping
from decimal import Decimal, ROUND_FLOOR


def _dollars(value):
    if isinstance(value, bool) or not isinstance(value, (str, int, float, Decimal)):
        raise ValueError("invalid credit value")
    result = Decimal(str(value))
    if not result.is_finite() or abs(result) > 1_000_000_000:
        raise ValueError("invalid credit value")
    return result


def _micros(value):
    return int(
        (max(value, Decimal(0)) * 1_000_000).to_integral_value(rounding=ROUND_FLOOR)
    )


def owner(info):
    if not isinstance(info, Mapping):
        return None
    org = info["organization_id"]
    owner = org if org is not None else info["creator_user_id"]
    if not isinstance(owner, str) or not owner or len(owner) > 256:
        return None
    return hashlib.sha256(
        (("org:" if org is not None else "user:") + owner).encode()
    ).hexdigest()


def proof(info, wallet, started):
    try:
        digest = owner(info)
        if digest is None:
            return None
        # No finite limit is different from a missing response field.
        cap = info["limit_remaining"]
        if cap is None and info.get("limit") is not None:
            return None
        caps = [] if cap is None else [_dollars(cap)]
        shared_caps = []
        budgets = info.get("budgets", [])
        if not isinstance(budgets, list):
            return None
        effective = info.get("effective_budget")
        for budget in budgets + ([effective] if effective is not None else []):
            if not isinstance(budget, Mapping):
                return None
            remaining = budget.get("remaining_usd")
            if remaining is None:
                if budget.get("limit_usd") is not None:
                    return None
                continue
            target = (
                caps
                if budget.get("scope") in ("key", "key_limit", "workspace_default_key")
                else shared_caps
            )
            target.append(_dollars(remaining))
        credits, usage = _dollars(wallet["total_credits"]), _dollars(
            wallet["total_usage"]
        )
        if usage < 0 or credits < 0:
            return None
        return {
            "account": digest,
            "account_room": _micros(credits - usage),
            "key_room": _micros(min(caps)) if caps else None,
            "shared_room": _micros(min(shared_caps)) if shared_caps else None,
            "observed_at": started,
        }
    except (KeyError, TypeError, ValueError, ArithmeticError):
        return None


def deepline(wallet, started):
    """Current spendable research credits; posted balance can include pending holds."""
    try:
        org = wallet["org_id"]
        if not isinstance(org, str) or not 1 <= len(org) <= 160:
            return None
        room = _dollars(wallet["spendable_balance_credits"])
        posted = _dollars(wallet["posted_balance_credits"])
        if room > posted or room < 0 or posted < 0:
            return None
        # The same 0.10 USD/credit tariff used by native Deepline billing.
        return {
            "account": hashlib.sha256(("deepline:" + org).encode()).hexdigest(),
            "account_room": _micros(room * Decimal("0.10")),
            "key_room": None, "shared_room": None, "observed_at": started,
        }
    except (KeyError, TypeError, ValueError, ArithmeticError):
        return None


# Plain Firecrawl HTML has a fixed base; the separately described premium,
# parsing and ZDR surcharges are never priced from approximate amounts.
PLAIN_HTML_TARIFF = "firecrawl-basic-html-markdown-v1"
FIRECRAWL_BASE_SUMMARY = "Base scrape is 0.02 Deepline credits per page."
FIRECRAWL_BASE_MICROUSD = 2000
FIRECRAWL_TERMS_PATH = "/api/v2/integrations/firecrawl_scrape/get"
BILLING_PLAN_PATH = "/api/v2/billing/entitlements"


def matches_plain_html_tariff(pricing):
    return (isinstance(pricing, Mapping) and pricing.get("unit") == "call"
            and pricing.get("currency") == "USD" and pricing.get("summary") == FIRECRAWL_BASE_SUMMARY)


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


def authenticated_plain_html_tariff(detail, entitlements):
    """The actual payer's managed retail rate, never an estimate or another account's tariff."""
    if not isinstance(detail, Mapping) or not isinstance(entitlements, Mapping):
        return None
    entry = detail.get("data", detail)
    if not isinstance(entry, Mapping):
        return None
    entry = entry.get("tool", entry)
    plan = entitlements.get("plan")
    if not isinstance(entry, Mapping) or not isinstance(plan, Mapping):
        return None
    if (plan.get("sku") != "payg-v1" or entry.get("toolId") != "firecrawl_scrape" or entry.get("provider") != "firecrawl"
            or entry.get("billingSource") != "managed_by_deepline" or entry.get("credentialSource") != "managed"
            or entry.get("callable") is not True or entry.get("deprecated") is not False
            or not isinstance(entry.get("cost"), Mapping) or entry["cost"].get("pricingModel") != "fixed"
            or entry["cost"].get("billingMode") != "post_deduct" or not matches_plain_html_tariff(entry.get("pricing"))):
        return None
    return {PLAIN_HTML_TARIFF: FIRECRAWL_BASE_MICROUSD}
