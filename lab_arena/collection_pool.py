"""Consent shared by standing miner funding, verified sandbox work and training exports."""
from lab_arena import contracts

POOL_SCOPE = "sales_sandbox"
POOL_PAYMENT_RULE = "verified_actual_cost_v1"
# Frozen in every standing experiment manifest, including later assignments.
POOL_TERMS = (
    "I authorize Leadpoet to use my OpenRouter key for operator-run synthetic sales "
    "experiments on Finney subnet 71, including comparisons, same-model repeats, fresh expert "
    "runs and corrections from saved states. The subnet selects the tasks, agents and approved "
    "model routes. My signed spending limit applies to all calls dispatched under this enrollment and does not "
    "reset daily. Settled charges and unresolved reservations consume this limit. I may revoke "
    "funding at any time. Revocation stops new calls; already dispatched calls may still be billed. "
    "Normal keys have priority over reserve keys. Within each priority, available authorized "
    "budget and then earliest enrollment determine selection. For each authorized, verified "
    "complete run, my hotkey earns a USD reward target of 1.25 times its actual settled generator "
    "charges, whether the agent passes or fails the task. Partial or unverifiable work may cost "
    "credits and earns no target. Leadpoet funds private verification. If total targets exceed "
    "available emissions, targets scale proportionally; unpaid differences do not carry forward. "
    "Validator votes, weight rounding and token prices affect realized alpha payments. "
    "Leadpoet may record, store, evaluate, train on, publish and license eligible messages, "
    "provider-exposed reasoning, tools, results, evidence, intermediate states, costs, checks and "
    "outcomes from successful, failed and partial runs, including full trajectories and chosen/"
    "rejected pairs. I assign any rights I hold in these outputs to Leadpoet, or grant a perpetual "
    "worldwide royalty-free transferable and sublicensable license where assignment is unavailable. "
    "Other rights holders' licenses and privacy protections still apply. I will disable provider "
    "input/output logging, sharing and external trace broadcast, keep private run data confidential "
    "and retain no copies beyond my funding statements. The read-only management key verifies "
    "ownership and settings of my runtime key. Live web, hosted search, Deepline and other paid "
    "research tools are outside this authorization."
)
POOL_TERMS_HASH = contracts.hash_bytes(POOL_TERMS.encode())


POOL_TERMS_150 = POOL_TERMS.replace("1.25 times", "1.50 times")
POOL_TERMS_130 = POOL_TERMS.replace("1.25 times", "1.30 times")
POOL_TERMS_BY_RATE = {
    13000: (POOL_TERMS_130, contracts.hash_bytes(POOL_TERMS_130.encode())),
    12500: (POOL_TERMS, POOL_TERMS_HASH),
    15000: (POOL_TERMS_150, contracts.hash_bytes(POOL_TERMS_150.encode())),
}
# Grants signed on these texts keep their fixed rate. New grants sign the
# published-rate text below, so a rate change never requires re-enrollment.
FIXED_POOL_RATE_BY_TERMS = {digest: rate for rate, (_, digest) in POOL_TERMS_BY_RATE.items()}
POOL_TERMS_PUBLISHED_RATE = POOL_TERMS.replace(
    "earns a USD reward target of 1.25 times its actual settled generator charges, "
    "whether the agent passes or fails the task.",
    "earns a USD reward target of the published reward multiplier times its actual settled "
    "generator charges, whether the agent passes or fails the task. Each run uses the multiplier "
    "published when the run is authorized. Leadpoet may change the published multiplier within "
    "1.00 to 2.00. A change applies only to runs authorized after it is published, and my "
    "enrollment, key and spending limit stay in force.",
)
assert POOL_TERMS_PUBLISHED_RATE != POOL_TERMS
POOL_TERMS_PUBLISHED_RATE_HASH = contracts.hash_bytes(POOL_TERMS_PUBLISHED_RATE.encode())
POOL_GRANT_HASHES = frozenset({*FIXED_POOL_RATE_BY_TERMS, POOL_TERMS_PUBLISHED_RATE_HASH})
MIN_REWARD_RATE_BPS, MAX_REWARD_RATE_BPS = 10000, 20000


def require_reward_rate(rate_bps):
    # Published multipliers have two decimals (1.00 to 2.00), so whole hundredths of bps.
    if (type(rate_bps) is not int or not MIN_REWARD_RATE_BPS <= rate_bps <= MAX_REWARD_RATE_BPS
            or rate_bps % 100):
        raise ValueError("unknown standing reward rate")
    return rate_bps


def is_reward_rate(rate_bps):
    try:
        require_reward_rate(rate_bps)
    except ValueError:
        return False
    return True


def pool_grant_rate(terms_hash, published_rate_bps):
    """The rate a sandbox grant earns on a run authorized now, or None if it is not a pool grant."""
    if terms_hash == POOL_TERMS_PUBLISHED_RATE_HASH:
        return require_reward_rate(published_rate_bps)
    return FIXED_POOL_RATE_BY_TERMS.get(terms_hash)


def job_reward_rate(job):
    # Readbacks for grants assigned before the rate migration omit this field.
    return require_reward_rate(job.get("reward_rate_bps", 12500))


def pool_target_microusd(job, settled_microusd):
    if type(settled_microusd) is not int or settled_microusd < 0:
        raise ValueError("invalid settled generator cost")
    return (settled_microusd * job_reward_rate(job) + 9999) // 10000


LIVE_RESEARCH_POOL_SCOPE = "live_gtm_research"
LIVE_RESEARCH_POOL_TERMS_150 = (
    "I authorize Leadpoet to use my OpenRouter key and my enrolled Deepline key for "
    "operator-run grounded B2B sales and GTM research workflows on Finney subnet 71, "
    "including live web research, tool-grounded company and contact discovery, multi-step "
    "qualification, comparisons, same-model repeats and continuations from saved states. "
    "The subnet selects the tasks, agents, Deepline tools and approved model routes, and "
    "may seal and dispatch my enrolled keys through the attested Phala TDX vault. My signed "
    "spending limit applies jointly across all OpenRouter and Deepline calls dispatched "
    "under this enrollment and does not reset daily. Settled charges and unresolved "
    "reservations across both providers consume this limit. I may revoke funding at any "
    "time. Revocation stops new calls; already dispatched calls may still be billed. "
    "Normal keys have priority over reserve keys. Within each priority, available "
    "authorized budget and then earliest enrollment determine selection. For each "
    "authorized, verified complete run, my hotkey earns a USD reward target of 1.50 times "
    "its actual verified settled OpenRouter and Deepline charges, whether the agent passes "
    "or fails the task. Partial or unverifiable work may cost credits and earns no target. "
    "Leadpoet funds private verification. If total targets exceed available emissions, "
    "targets scale proportionally; unpaid differences do not carry forward. Validator "
    "votes, weight rounding and token prices affect realized alpha payments. Leadpoet may "
    "record, store, evaluate, train on, publish and license eligible messages, provider-"
    "exposed reasoning, tool calls, research results, evidence, intermediate states, costs, "
    "checks and outcomes from successful, failed and partial runs, including full "
    "trajectories and chosen/rejected pairs. I assign any rights I hold in these outputs to "
    "Leadpoet, or grant a perpetual worldwide royalty-free transferable and sublicensable "
    "license where assignment is unavailable. Other rights holders' licenses and privacy "
    "protections still apply. I will disable provider input/output logging, sharing and "
    "external trace broadcast, keep private run data confidential and retain no copies "
    "beyond my funding statements. The read-only OpenRouter management key verifies "
    "ownership and settings of my OpenRouter runtime key."
)
_RESEARCH_PROVIDER_COMMON = (
    "I authorize Leadpoet to use only the OpenRouter or Deepline provider named in my "
    "signed funding grant for operator-run grounded B2B sales and GTM research workflows "
    "on Finney subnet 71. The subnet can seal and dispatch my key through its attested "
    "Phala vault for licensed model calls, tool use, live research and continuations. "
    "Another miner may fund the other provider for the same work. My lifetime spending "
    "limit includes my own settled charges and unresolved reservations. Revocation stops "
    "new charges, but already dispatched calls may still incur costs. Within each provider "
    "normal grants precede reserves, then available budget and earliest enrollment decide. "
    "For a verified complete run, whether it passes or fails, my hotkey earns a USD "
    "target of 1.50 times actual verified costs attributable to my provider. Targets share "
    "the original job's integer microdollar rounding. "
    "Incomplete or unverifiable work can consume credits without earning a target. "
    "Leadpoet funds private verification. Existing epoch limits, payout rounding, "
    "validator voting, token prices and the published privacy-forfeiture policy apply. "
    "I authorize recording, training, publishing and licensing of eligible prompts, "
    "provider-exposed reasoning, model replies, source evidence, tool actions, results, "
    "corrections and trajectories, including partial and failed work. I assign my rights "
    "in these outputs to Leadpoet or grant a perpetual worldwide royalty-free transferable "
    "and sublicensable license where assignment is unavailable. Third-party source rights "
    "and privacy protections still apply. "
)
LIVE_RESEARCH_PROVIDER_TERMS = (
    _RESEARCH_PROVIDER_COMMON + "I will disable input/output logging, sharing "
    "and external trace broadcast and retain no private data beyond funding statements. "
    "For OpenRouter, the read-only management key verifies ownership and workspace settings."
)
LIVE_RESEARCH_PROVIDER_TERMS_HASH = contracts.hash_bytes(LIVE_RESEARCH_PROVIDER_TERMS.encode())
PUBLIC_SCRAPE_SCOPE = "public-company-html-v1"
PUBLIC_SCRAPE_TERMS = (
    _RESEARCH_PROVIDER_COMMON + "I fund Deepline only for a prespecified public corporate HTML page "
    "used for internal sales research. Deepline and the page provider may retain ordinary workspace "
    "results. I do not authorize transmitting private ICPs, personal data, contact profiles, search "
    "queries or user-supplied headers through these calls. The case must freeze the exact public URL, "
    "the operation and its price ceiling. A new purpose requires new signed consent."
)
PUBLIC_SCRAPE_TERMS_HASH = contracts.hash_bytes(PUBLIC_SCRAPE_TERMS.encode())
LIVE_RESEARCH_POOL_TERMS_HASH = contracts.hash_bytes(LIVE_RESEARCH_POOL_TERMS_150.encode())


def _research_terms_by_rate(original):
    lower = original.replace("1.50 times", "1.30 times")
    return {15000: (original, contracts.hash_bytes(original.encode())), 13000: (lower, contracts.hash_bytes(lower.encode()))}


LIVE_RESEARCH_POOL_TERMS_BY_RATE = _research_terms_by_rate(LIVE_RESEARCH_POOL_TERMS_150)
LIVE_RESEARCH_PROVIDER_TERMS_BY_RATE = _research_terms_by_rate(LIVE_RESEARCH_PROVIDER_TERMS)
PUBLIC_SCRAPE_TERMS_BY_RATE = _research_terms_by_rate(PUBLIC_SCRAPE_TERMS)
RESEARCH_BATCH_RATE = {digest: rate for rate, (_, digest) in LIVE_RESEARCH_POOL_TERMS_BY_RATE.items()}
# Research grants sign fixed-rate texts. At a published rate without one, research
# keeps publishing its 1.30x text instead of becoming unavailable.
LIVE_RESEARCH_RATE_BPS = 13000


def research_publication_rate(published_rate_bps):
    return published_rate_bps if published_rate_bps in LIVE_RESEARCH_POOL_TERMS_BY_RATE else LIVE_RESEARCH_RATE_BPS


def research_terms_by_rate(funded_provider=None, source_profile=None):
    if source_profile:
        if funded_provider != "deepline" or source_profile != PUBLIC_SCRAPE_SCOPE:
            raise ValueError("invalid research source profile")
        return PUBLIC_SCRAPE_TERMS_BY_RATE
    if funded_provider is not None:
        if funded_provider not in ("openrouter", "deepline"):
            raise ValueError("invalid research provider")
        return LIVE_RESEARCH_PROVIDER_TERMS_BY_RATE
    return LIVE_RESEARCH_POOL_TERMS_BY_RATE


LIVE_RESEARCH_GRANT_HASHES = frozenset(
    digest for _, digest in LIVE_RESEARCH_POOL_TERMS_BY_RATE.values()
)
STANDING_POOL_SCOPES = (POOL_SCOPE, LIVE_RESEARCH_POOL_SCOPE)


def raisable_terms(published_rate_bps):
    """Signed texts whose spending limit a miner may raise at this published multiplier.

    A raise adds new funding under the grant's own signed text. It is open to the
    published-rate agreement and to fixed-rate texts at or below the published
    multiplier, so no raise extends a reward rate above the current one.
    """
    rate = require_reward_rate(published_rate_bps)
    tables = (POOL_TERMS_BY_RATE, LIVE_RESEARCH_POOL_TERMS_BY_RATE,
              LIVE_RESEARCH_PROVIDER_TERMS_BY_RATE, PUBLIC_SCRAPE_TERMS_BY_RATE)
    return sorted({POOL_TERMS_PUBLISHED_RATE_HASH}
                  | {digest for table in tables for signed, (_, digest) in table.items() if signed <= rate})


def standing_terms_for_scope(task_scope, reward_rate_bps=15000):
    if task_scope == POOL_SCOPE:
        require_reward_rate(reward_rate_bps)
        return POOL_TERMS_PUBLISHED_RATE, POOL_TERMS_PUBLISHED_RATE_HASH
    if task_scope == LIVE_RESEARCH_POOL_SCOPE:
        if type(reward_rate_bps) is not int or reward_rate_bps not in LIVE_RESEARCH_POOL_TERMS_BY_RATE:
            raise ValueError("unknown standing reward rate")
        return LIVE_RESEARCH_POOL_TERMS_BY_RATE[reward_rate_bps]
    raise ValueError("unknown standing pool scope")
