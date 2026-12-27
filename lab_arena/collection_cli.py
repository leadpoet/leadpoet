"""Key enrollment CLI using the miner's local wallet and provider environment."""

from __future__ import annotations

from decimal import Decimal, InvalidOperation
import json
import os
import re
import sys
import time
import uuid

import requests

from lab_arena import contracts
from lab_arena.collection_intake import (
    CORRECTION_SCOPE, MAX_DAILY_SLOTS, MAX_MICROUSD, MODELS, PAID_OFFER_ID, PAID_WORKFLOW_TERMS,
    PAID_WORKFLOW_TERMS_HASH, SCOPE, TASK_SCOPE, TERMS, TERMS_HASH, logging_policy_notice, scope_id,
)
from lab_arena.collection_pool import (
    LIVE_RESEARCH_POOL_SCOPE,
    research_terms_by_rate,
    PUBLIC_SCRAPE_SCOPE,
    POOL_SCOPE,
    POOL_TERMS_BY_RATE,
    POOL_TERMS_PUBLISHED_RATE,
    POOL_TERMS_PUBLISHED_RATE_HASH,
    STANDING_POOL_SCOPES,
    require_reward_rate,
)
from lab_arena.credentials import OPENROUTER_FUNDING_FIELDS
from lab_arena.miner_submit import (
    MinerSubmissionError,
    _api_base_url,
    _signed_request,
    read_masked_credential,
    REQUIRED_SUBMISSION_CREDENTIAL_ENV_VARS,
    SUBMISSION_CREDENTIAL_MAX_LENGTH,
    SUBMISSION_CREDENTIAL_MIN_LENGTH,
)


# Only display local guidance. Intake failures may contain echoed credentials.
_ERROR_GUIDANCE = {
    "arena_url_invalid": "Check --api-base-url. Use the gateway address without credentials, a query or a fragment.",
    "arena_url_must_use_https": "Use HTTPS for --api-base-url unless the gateway runs on your own computer.",
    "credential_prompt_unavailable": "Use a terminal that can hide your provider keys as you type.",
    "wallet_signing_failed": "Could not sign the request. Check your wallet and hotkey.",
    "collection_hotkey_unavailable": "Cannot open the signing hotkey. Check --wallet-name, --hotkey-name and --wallet-path.",
    "collection_vault_unavailable": "The attested standing vault could not be verified. No plaintext fallback was sent.",
    "collection_receipts_unverified": "The attested vault could not be verified, so no receipt was checked. Try again later.",
    "collection_vault_unverified": "The gateway has no verified metered standing vault. No funding changes were made.",
    "collection_replacement_ambiguous": "Several standing grants are active. Select exactly one with --replace-registration-id.",
    "collection_replacement_conflict": "The selected active standing grant changed or is unavailable. Read collection-statement and retry. No funding changes were made.",
    "collection_replacement_busy": "The selected grant still funds active work. Let that work finish before replacing it. No funding changes were made.",
    "collection_pool_options_invalid": "Use --spend-limit-usd for a lifetime limit across sandbox experiments. This enrollment has no offer or daily slot limit.",
    "collection_standing_consent_required": "Register with --spend-limit-usd to authorize the live sales sandbox.",
    "collection_pool_inactive": "The live sales sandbox is not accepting standing keys.",
    "registration_conflict": "This key is already submitted. Increase its spending cap, or stop that submission before submitting the key again.",
    "collection_logging_barred": "Funding can't be added while a stored-prompt finding is open for this hotkey, its owner or this key.",
    "collection_prices_unavailable": "Paid enrollment needs a published fixed price. Check collection-terms.",
    "collection_comparison_prices_unavailable": "The gateway has no usable fixed-price offer. Check collection-terms.",
    "collection_offer_changed": "The paid offer changed. Read collection-terms before signing.",
    "collection_terms_unavailable": "Could not verify the enrollment terms. Try collection-terms before registering.",
    "collection_correction_terms_unavailable": "Could not verify correction terms. Check collection-terms --task-scope synthetic_corrections.",
    "collection_slot_opt_in_unavailable": "The gateway did not confirm the daily slot option. Check collection-terms.",
    "daily_cap_invalid": "Enter a positive spending limit of at most $10,000 with up to six decimal places.",
    "collection_terms_changed": "Your mode or terms do not match the gateway. Check collection-terms.",
    "collection_inference_model_invalid": "Use --inference-model with an exact OpenRouter chat model ID or '*' for all eligible models. Auto routing and search models are unavailable.",
    "review_collection_terms_and_supply_published_accept_flags": "Read collection-terms and supply --accept-terms and, for a paid offer, --accept-offer.",
    "collection_enrollment_cancelled": "Enrollment cancelled.",
    "hotkey_unregistered": "Use a hotkey registered on Finney subnet 71.",
    "collection_ineligible_hotkey": "This hotkey is ineligible for collection.",
    "revoke_current_registration_first": "Pass --replace-active to replace your active grant, or use collection-statement to find your active registration, then collection-revoke to change it.",
    "openrouter_api_key_invalid": "Check the dedicated OpenRouter runtime key.",
    "openrouter_funding_credentials_required": "Provide both the OpenRouter runtime key and a read-only management key.",
    "openrouter_api_key_no_credit": "Check your runtime key's available credit and spending limit.",
    "openrouter_management_key_invalid": "Use a read-only management key from the same OpenRouter workspace as your runtime key.",
    "collection_attested_research_credentials_required": "Live research requires the configured Phala vault and both sealed provider keys.",
    "deepline_api_key_invalid": "Check the enrolled Deepline API key.",
    "deepline_api_key_no_credit": "Check your Deepline account balance.",
    "deepline_funding_credential_required": "Provide a valid Deepline API key via --deepline-key or DEEPLINE_API_KEY.",
    "registration_unknown": "Check the registration ID, wallet, hotkey and mode with collection-statement.",
    "submission_rate_limited": "Wait before retrying enrollment.",
    "credential_validation_unavailable": "Provider key verification is temporarily unavailable. Try again later.",
    "collection_cap_changed": "The limit changed since it was shown. Nothing was added. Check your submissions and try again.",
    "collection_cap_increase_revoked": "This submission is stopped, so its limit can't be raised.",
    "collection_cap_increase_unavailable": "This limit can't be raised in place. Check the grant's scope and terms, including any fixed rate above the current rate or separate provider inference consent, before authorizing a replacement.",
    "collection_cap_increase_owner_changed": "This hotkey's owner changed, so the limit can't be raised. Stop the submission, then submit the key again.",
    "collection_cap_increase_unconfirmed": "The increase could not be confirmed. Check your submissions before trying again.",
    "collection_request_failed": "The request failed. Check your submissions before trying again.",
    "collection_cap_unavailable": "Cap unavailable. Check your statement before increasing it. You can still stop this submission.",
    "collection_cap_increase_invalid": "Enter a dollar amount, like $50.",
    "collection_statement_unavailable": "Couldn't load your submissions. Try again in a moment.",
    "collection_cap_increase_cancelled": "Cancelled. Nothing changed.",
    "collection_cap_maximum": "That would pass the $10,000 maximum for one submission.",
    "signature_invalid": "The hotkey signature was not accepted.",
}


def add_commands(commands, common_options):
    for action, help_text in (
        ("terms", "read the published collection terms"),
        ("register", "enroll a funding key with a signed spending cap"),
        ("topup", "replace an active standing enrollment with a new spending cap"),
        ("revoke", "stop new charges on an enrollment"),
        ("increase", "raise an active enrollment's spending limit without resending its keys"),
        ("statement", "check your enrollments, jobs and charges"),
        ("receipts", "verify the vault's signed receipt for each lab call on your key"),
    ):
        parser = commands.add_parser("collection-" + action, help=help_text)
        common_options(parser)
        parser.add_argument(
            "--mode",
            choices=("live",) if action == "increase" else ("pilot", "live"),
            default="live" if action in ("register", "topup") else None,
            required=action in ("statement", "revoke", "receipts"),
        )
        if action == "increase":
            parser.set_defaults(mode="live")
            parser.add_argument("--registration-id", required=True)
            parser.add_argument("--increase-usd", required=True, help="dollars to add to the current lifetime limit")
            parser.add_argument("--yes", action="store_true", help="skip the confirmation prompt")
            continue
        if action == "receipts":
            parser.add_argument(
                "--hours", type=int, choices=range(1, 721), default=24, metavar="1-720",
                help="read calls of jobs started in the last N hours (default 24)",
            )
        if action in ("terms", "register", "topup"):
            parser.add_argument(
                "--task-scope",
                choices=(TASK_SCOPE, CORRECTION_SCOPE, *STANDING_POOL_SCOPES),
            )
        if action in ("terms", "register", "topup"):
            parser.add_argument("--public-company-scrapes", action="store_true", help="Fund scoped public HTML; ordinary provider workspace retention is permitted")
            parser.add_argument("--fund-provider", choices=("openrouter", "deepline"),
                                help="Fund only this provider in attested live GTM research")
        if action == "terms":
            parser.add_argument("--offer", help="Read prices for a specific published offer")
        if action in ("register", "topup"):
            parser.add_argument(
                "--deepline-key",
                help="Deepline runtime API key for live_gtm_research enrollment (defaults to DEEPLINE_API_KEY)",
            )
            parser.add_argument(
                "--replace-registration-id",
                help="replace only this active standing grant; required when several are active",
            )
            vault_group = parser.add_mutually_exclusive_group()
            vault_group.add_argument(
                "--attested-vault",
                action="store_true",
                help="seal a new live standing grant locally to its verified Phala vault",
            )
            vault_group.add_argument(
                "--legacy-kms",
                "--no-attested-vault",
                dest="legacy_kms",
                action="store_true",
                help="opt out of automatic Phala vault sealing and use legacy KMS",
            )
            if action == "register":
                parser.add_argument(
                    "--inference-model", metavar="MODEL_OR_STAR",
                    help="opt into the fixed OpenRouter provider-inference path (live sales sandbox only)",
                )
                parser.add_argument(
                    "--replace-active",
                    action="store_true",
                    help="atomically replace one active standing grant after validating the new funding key and cap",
                )
                parser.add_argument(
                    "--max-slots-per-day", type=int, choices=range(1, MAX_DAILY_SLOTS + 1),
                    help="maximum distinct funded assignments per UTC day (default 1)",
                )
                limits = parser.add_mutually_exclusive_group(required=True)
                limits.add_argument("--spend-limit-usd", help="Total USD this enrollment may spend across sandbox experiments")
                limits.add_argument("--daily-cap-usd", help="Rolling 24h cap for legacy or pilot enrollment")
                parser.add_argument("--accept-offer", metavar="OFFER_ID", help="Published offer ID for unattended paid enrollment")
            else:
                parser.add_argument(
                    "--spend-limit-usd",
                    required=True,
                    help="Total USD this standing enrollment may spend across sandbox experiments",
                )
            parser.add_argument("--priority", type=int, choices=(0, 1), help="Standing key priority: 1 normal (default), 0 reserve")
            parser.add_argument(
                "--accept-terms",
                metavar="SHA256",
                help="Published terms digest for unattended enrollment (interactive enrollment shows the terms)",
            )
        elif action == "revoke":
            parser.add_argument("--registration-id", required=True)


def _published_multiplier(value):
    try:
        if not isinstance(value, str) or len(value) != 4 or value[1] != ".":
            return False
        rate = int(Decimal(value) * 10000)
        return require_reward_rate(rate) == rate and f"{rate / 10000:.2f}" == value
    except (InvalidOperation, ValueError):
        return False


def daily_cap(value):
    try:
        amount = Decimal(value) * 1_000_000
        if (
            amount.is_finite()
            and amount == int(amount)
            and 1 <= amount <= 10_000_000_000
        ):
            return int(amount)
    except (InvalidOperation, ValueError, OverflowError):
        pass
    raise MinerSubmissionError("daily_cap_invalid")


def _review_paid_offer(published, args, cap):
    offer_id = published.get("offer_id")
    quotes = published.get("fixed_quotes")
    if not isinstance(offer_id, str) or not PAID_OFFER_ID.fullmatch(offer_id) or not isinstance(quotes, list) or not quotes:
        raise MinerSubmissionError("collection_comparison_prices_unavailable")
    print("Validator reward targets and maximum OpenRouter spend per assignment (USD)", file=sys.stderr)
    print("Network votes and token prices determine the actual payout.", file=sys.stderr)
    history = published.get("historical_realization")
    if isinstance(history, dict):
        quoted = history.get("quoted_microusd")
        received = history.get("received_microusd_at_signed_price")
        if type(quoted) is int and quoted > 0 and type(received) is int and received >= 0:
            ratio = Decimal(received) / Decimal(quoted)
            print(f"At quote epoch {history['quote_epoch']}, miners received {100*ratio:.1f}% of targets "
                  "at the signed token price. At that rate and the measured average cost, "
                  f"the estimated margin would be {100*(Decimal('1.25')*ratio-1):.1f}%.", file=sys.stderr)
    seen = set()
    for quote in quotes:
        model = quote["model"]
        fee, budget = quote["quote_microusd"], quote["cap_microusd"]
        if (model not in MODELS or model in seen or quote["task_class"] not in {"P", "P8"}
                or any(type(v) is not int or not 0 < v <= MAX_MICROUSD for v in (fee, budget))):
            raise MinerSubmissionError("collection_comparison_prices_unavailable")
        print(f"{model}  target ${Decimal(fee).scaleb(-6):f}  spend cap ${Decimal(budget).scaleb(-6):f}", file=sys.stderr)
        seen.add(model)
    print(f"Your rolling 24-hour cap is ${Decimal(cap).scaleb(-6):f}. "
          f"Maximum assignments per UTC day: {getattr(args, 'max_slots_per_day', None) or 1}.", file=sys.stderr)
    pinned_offer = getattr(args, "accept_offer", None)
    if pinned_offer is not None and pinned_offer != offer_id:
        raise MinerSubmissionError("collection_offer_changed")
    return offer_id


def audit_vault_receipts(rows, identity, hotkey):
    """Check each lab call's receipt against the verified vault.

    A receipt counts only when the vault's attested receipts key signed it and
    it is the paid call's receipt for this hotkey and the job and request it is
    reported under. Never trust the ``public_key`` a receipt carries. Receipt
    numbers are not checked for gaps: free cost look-ups take a number and are
    not stored.
    """
    from lead_order_vault import trust
    from lead_order_vault.envelope import RECEIPT_SCHEMA

    calls, bad, waiting = [], [], []
    for row in rows:
        name = {"job_id": row["job_id"], "request_id": row["request_id"]}
        if row["receipt"] is None:
            waiting.append(dict(name, reserved_at=row["reserved_at"]))
            continue
        try:
            document = trust.verify_signed(identity, row["receipt"])
            if (
                document.get("schema") != RECEIPT_SCHEMA
                # A free cost look-up is signed for the same job and request.
                or document.get("method") != "POST"
                or document.get("miner_hotkey") != hotkey
                or document.get("standing_job") != row["job_id"]
                or document.get("standing_request") != row["request_id"]
                or document.get("provider") != row["provider"]
            ):
                raise trust.TrustError("receipt does not match its call")
        except trust.TrustError:
            bad.append(name)
            continue
        calls.append({
            **name,
            # As Leadpoet records the job; the vault does not sign these two.
            "scenario_id": row["scenario_id"],
            "model": row["model"],
            "at": document["at"],
            "provider": document["provider"],
            "key_fingerprint": document["key_fingerprint"],
            # The ID the provider's own usage log shows for this call.
            "provider_request_id": document.get("deepline_request_id") or document.get("generation_id"),
            "outcome": document["outcome"],
            "response_status": document["response_status"],
            "request_sha256": document["request_sha256"],
        })
    return {"bad_receipts": bad, "awaiting_receipt": waiting, "calls": calls}


def _signing_key(args, wallet):
    from bittensor_wallet.errors import KeyFileError, PasswordError, WalletError

    try:
        return wallet(args)
    except (KeyFileError, PasswordError, WalletError, OSError):
        raise MinerSubmissionError("collection_hotkey_unavailable") from None


def _receipts(args, wallet, base, session):
    keypair = _signing_key(args, wallet)
    body = {"since": int(time.time()) - args.hours * 3600}
    result = {"bad_receipts": [], "awaiting_receipt": [], "calls": []}
    identity, seen = None, set()
    while True:
        signed = _signed_request(
            scope=SCOPE["receipts"], round_id=scope_id(args.mode), body=body, keypair=keypair, now=time.time
        )
        response = session.post(base + "receipts", json=signed, timeout=65, allow_redirects=False)
        if not 200 <= response.status_code < 300:
            return _report_http_failure(response)
        page = response.json()
        rows, more = page["receipts"], page["more"]
        if not isinstance(rows, list) or type(more) is not bool or (more and not rows):
            raise ValueError("invalid receipt page")
        # A full page can be followed by an empty final page. Check every
        # nonempty page, including a short last page, before counting calls.
        fresh = {(row["job_id"], row["request_id"]) for row in rows}
        if len(fresh) != len(rows) or fresh & seen:
            raise ValueError("receipt pages did not advance")
        seen |= fresh
        if identity is None and any(row["receipt"] is not None for row in rows):
            from lead_order_vault import trust

            try:
                deployment = trust.load_deployment()
                identity, _ = trust.connect(deployment)
                trust.on_chain(deployment, identity, trust.BASE_RPC)
            except (trust.TrustError, OSError, ValueError):
                raise MinerSubmissionError("collection_receipts_unverified") from None
        for field, found in audit_vault_receipts(rows, identity, keypair.ss58_address).items():
            result[field] += found
        if not more:
            break
        body = dict(body, after_job=rows[-1]["job_id"], after_request=rows[-1]["request_id"])
    result.update(ok=not result["bad_receipts"], vault_verified=identity is not None)
    print(json.dumps(result, sort_keys=True))
    return 0 if result["ok"] else 2


MAX_LIMIT_MICROUSD = MAX_MICROUSD  # the most one enrollment may authorize
MIN_INCREASE_MICROUSD = 10_000  # one cent


def dollars(microusd):
    """Do not round a signed amount or reservation to the wrong cent."""
    precision = 6 if microusd % 10_000 else 2
    return f"${Decimal(microusd).scaleb(-6):,.{precision}f}"


_AMOUNT = re.compile(r"\$?\s*(\d{1,3}(?:,\d{3})+|\d+)(?:\.(\d{1,2}))?")


def increase_amount(text):
    """Dollars and cents, as typed: 50, $50, 12.50 or $1,000."""
    match = _AMOUNT.fullmatch((text or "").strip())
    if not match:
        raise MinerSubmissionError("collection_cap_increase_invalid")
    micros = int(match[1].replace(",", "")) * 1_000_000 + int((match[2] or "0").ljust(2, "0")) * 10_000
    if micros <= 0:
        raise MinerSubmissionError("collection_cap_increase_invalid")
    if micros > MAX_LIMIT_MICROUSD:
        raise MinerSubmissionError("collection_cap_maximum")
    return micros


def read_statement(base, keypair, mode, session):
    signed = _signed_request(scope=SCOPE["statement"], round_id=scope_id(mode), body={}, keypair=keypair, now=time.time)
    response = session.post(base + "statement", json=signed, timeout=65, allow_redirects=False)
    return response


def standing_submissions(statement):
    """Keep every identifiable active grant revocable even without a reliable balance."""
    rows = statement.get("enrollments") if isinstance(statement, dict) else None
    if not isinstance(rows, list):
        raise MinerSubmissionError("collection_statement_unavailable")
    active = []
    for row in rows:
        if not isinstance(row, dict) or not isinstance(row.get("task_scope"), str):
            raise MinerSubmissionError("collection_statement_unavailable")
        if row.get("revoked_at") is not None or row["task_scope"] not in STANDING_POOL_SCOPES:
            continue
        rid = row.get("registration_id")
        try:
            if not isinstance(rid, str) or str(uuid.UUID(rid)) != rid:
                raise ValueError
        except ValueError:
            raise MinerSubmissionError("collection_statement_unavailable") from None
        active.append(row)
    return active


def submission_cap(entry):
    """Read the lifetime limit and remaining permission as a single observation."""
    limit, left = entry.get("spend_limit_microusd"), entry.get("available_microusd")
    if type(limit) is int and type(left) is int and 0 < limit <= MAX_LIMIT_MICROUSD and 0 <= left <= limit:
        return limit, left
    return None, None


def confirmed_limit(entry):
    limit, _ = submission_cap(entry)
    if limit is None:
        raise MinerSubmissionError("collection_cap_unavailable")
    return limit


def _unconfirmed_grant(registration_id, mode):
    return (
        f"Grant change unconfirmed for {registration_id}. Run `leadpoet collection-statement --mode {mode}` "
        "with the same wallet, hotkey and gateway before retrying."
    )


def send_increase(base, keypair, entry, added, session, *, attempts=3):
    """Sign one raise of this grant's limit and send it, resending the same signature if the reply is lost.

    The gateway applies a signed raise only while the limit is still the one shown, and
    acknowledges the same signature again without applying it twice.
    """
    current = confirmed_limit(entry)
    body = {
        "registration_id": entry["registration_id"],
        "spend_limit_microusd": current,
        "increase_microusd": added,
        "new_spend_limit_microusd": current + added,
    }
    if current + added > MAX_LIMIT_MICROUSD:
        raise MinerSubmissionError("collection_cap_maximum")
    signed = _signed_request(scope=SCOPE["increase"], round_id=scope_id("live"), body=body, keypair=keypair, now=time.time)
    try:
        return _post_increase(base, session, signed, attempts)
    except KeyboardInterrupt:
        # Even during backoff, a previous delivery may have succeeded.
        print(_unconfirmed_grant(body["registration_id"], "live"), file=sys.stderr)
        raise


def _post_increase(base, session, signed, attempts):
    body = signed["body"]
    uncertain = False  # an earlier attempt may have been applied without a reply
    for attempt in range(attempts):
        try:
            response = session.post(base + "increase", json=signed, timeout=65, allow_redirects=False)
        except requests.RequestException:
            uncertain = True
            if attempt + 1 < attempts:
                time.sleep(2 * (attempt + 1))
            continue
        if 500 <= response.status_code < 600:
            uncertain = True
            if attempt + 1 < attempts:
                time.sleep(2 * (attempt + 1))
            continue
        try:
            reply = response.json()
        except (ValueError, RecursionError):
            reply = None
        if 200 <= response.status_code < 300:
            if (isinstance(reply, dict) and reply.get("status") == "increased"
                    and reply.get("registration_id") == body["registration_id"]
                    and reply.get("spend_limit_microusd") == body["new_spend_limit_microusd"]):
                return reply
            raise MinerSubmissionError("collection_cap_increase_unconfirmed")
        code = reply.get("code") if isinstance(reply, dict) else None
        if uncertain or not isinstance(code, str) or code not in _ERROR_GUIDANCE:
            # Only a refusal of the first delivery proves nothing was applied.
            raise MinerSubmissionError("collection_cap_increase_unconfirmed" if uncertain else "collection_request_failed")
        raise MinerSubmissionError(code)
    raise MinerSubmissionError("collection_cap_increase_unconfirmed")


def _has_terminal():
    return sys.stdin is not None and sys.stdin.isatty()


def _increase(args, wallet, base, session):
    added = increase_amount(args.increase_usd)
    if not args.yes and not _has_terminal():
        raise MinerSubmissionError("collection_cap_increase_cancelled")
    keypair = _signing_key(args, wallet)
    response = read_statement(base, keypair, "live", session)
    if not 200 <= response.status_code < 300:
        return _report_http_failure(response)
    entry = next((row for row in standing_submissions(response.json())
                  if row["registration_id"] == args.registration_id), None)
    if entry is None:
        raise MinerSubmissionError("registration_unknown")
    current = confirmed_limit(entry)
    new_limit = current + added
    if new_limit > MAX_LIMIT_MICROUSD:
        raise MinerSubmissionError("collection_cap_maximum")
    print(f"Spending limit: {dollars(current)} -> {dollars(new_limit)}", file=sys.stderr)
    if not args.yes:
        if input("Confirm the increase? (y/n): ").strip().lower() not in ("y", "yes"):
            raise MinerSubmissionError("collection_cap_increase_cancelled")
    result = send_increase(base, keypair, entry, added, session)
    print(json.dumps({"status": "increased", "registration_id": result["registration_id"],
                      "spend_limit_microusd": result["spend_limit_microusd"]}, sort_keys=True))
    return 0


def _report_http_failure(response, *, standing_scope=None):
    try:
        denial = response.json()
    except (ValueError, RecursionError):
        denial = None
    code = denial.get("code") if isinstance(denial, dict) else None
    if standing_scope in STANDING_POOL_SCOPES:
        target = "live research" if standing_scope == LIVE_RESEARCH_POOL_SCOPE else "the sales sandbox"
        if response.status_code == 404 and code == "collection_inactive":
            print(f"Standing enrollment for {target} is closed.", file=sys.stderr)
        else:
            print(f"Could not verify standing enrollment for {target} (HTTP {response.status_code}).", file=sys.stderr)
        return 2
    guidance = _ERROR_GUIDANCE.get(code, "") if isinstance(code, str) else ""
    print(f"Collection request failed (HTTP {response.status_code}). {guidance}".rstrip(), file=sys.stderr)
    return 2


def run(args, wallet, *, session=requests, report=None):
    raw_action = args.command.removeprefix("collection-")
    replacement_id = getattr(args, "replace_registration_id", None)
    replace_active = raw_action == "topup" or getattr(args, "replace_active", False) or replacement_id is not None
    action = "register" if raw_action == "topup" else raw_action
    pending_grant = None
    try:
        base = _api_base_url(args.api_base_url) + "/arena/v1/collection/"
        if action == "receipts":
            return _receipts(args, wallet, base, session)
        if action == "increase":
            return _increase(args, wallet, base, session)
        requested_scope = getattr(args, "task_scope", None)
        standing = getattr(args, "spend_limit_usd", None) is not None
        priority = getattr(args, "priority", None)
        private_vault = getattr(args, "attested_vault", False)
        legacy_kms = getattr(args, "legacy_kms", False)
        identity = None
        if (private_vault or legacy_kms or replace_active) and not standing:
            raise MinerSubmissionError("collection_pool_options_invalid")
        task_scope = requested_scope or (POOL_SCOPE if standing else TASK_SCOPE)
        inference_model = getattr(args, "inference_model", None)
        funded = getattr(args, "fund_provider", None)
        public_scrapes = getattr(args, "public_company_scrapes", False)
        if inference_model is not None and (
            action != "register"
            or not standing
            or args.mode != "live"
            or task_scope != POOL_SCOPE
            or funded is not None
            or public_scrapes
            or legacy_kms
        ):
            raise MinerSubmissionError("collection_pool_options_invalid")
        if inference_model is not None:
            from lead_order_vault import provider_inference

            # Reuse the vault's exact model check before displaying the scope or collecting keys.
            if inference_model != "*" and not provider_inference.chat_model(inference_model):
                raise MinerSubmissionError("collection_inference_model_invalid")
        if public_scrapes and funded != "deepline":
            raise MinerSubmissionError("collection_pool_options_invalid")
        research_offers = research_terms_by_rate(funded, PUBLIC_SCRAPE_SCOPE if public_scrapes else None)

        if funded is not None and (task_scope != LIVE_RESEARCH_POOL_SCOPE
                                   or funded == "openrouter" and getattr(args, "deepline_key", None)):
            raise MinerSubmissionError("collection_pool_options_invalid")
        explicit_deepline = getattr(args, "deepline_key", None)
        if explicit_deepline is not None and task_scope != LIVE_RESEARCH_POOL_SCOPE:
            raise MinerSubmissionError("collection_pool_options_invalid")
        if action == "register" and (
            standing != (task_scope in STANDING_POOL_SCOPES)
            or (not standing and priority is not None)
            or (standing and (args.mode != "live" or getattr(args, "accept_offer", None)
                              or getattr(args, "max_slots_per_day", None) is not None))
        ):
            raise MinerSubmissionError("collection_pool_options_invalid")
        expected = TERMS_HASH
        text = TERMS
        offer_id = None
        if action in ("terms", "register"):
            url = base + "terms" + ("?task_scope=" + task_scope if task_scope in (CORRECTION_SCOPE, *STANDING_POOL_SCOPES) else "")
            if funded:
                url += "&funded_provider=" + funded
                if public_scrapes:
                    url += "&source_profile=" + PUBLIC_SCRAPE_SCOPE
            selected = getattr(args, "offer", None) if action == "terms" else getattr(args, "accept_offer", None)
            if selected:
                if task_scope != TASK_SCOPE or not PAID_OFFER_ID.fullmatch(selected):
                    raise MinerSubmissionError("collection_offer_changed")
                url += "?offer_id=" + selected
            response = session.get(url, timeout=30, allow_redirects=False)
            if response.status_code != 200:
                if action == "terms" or task_scope in STANDING_POOL_SCOPES:
                    return _report_http_failure(response, standing_scope=task_scope)
                raise MinerSubmissionError("collection_correction_terms_unavailable" if task_scope == CORRECTION_SCOPE else "collection_terms_unavailable")
            published = response.json()
            if not isinstance(published, dict):
                raise MinerSubmissionError("collection_terms_changed")
            # Reading a future agreement is allowed. Signing still requires
            # the locally accepted text, rate and provider checks below.
            if task_scope in STANDING_POOL_SCOPES:
                agreement = published.get("terms")
                if (published.get("mode") != "live" or args.mode not in (None, "live")
                        or published.get("task_scope") != task_scope
                        or not isinstance(agreement, str) or not agreement
                        or published.get("terms_sha256") != contracts.hash_bytes(agreement.encode())):
                    raise MinerSubmissionError("collection_terms_changed")
            if action == "register":
                if getattr(args, "max_slots_per_day", None) is not None and published.get(
                    "max_selectable_slots_per_utc_day"
                ) != MAX_DAILY_SLOTS:
                    raise MinerSubmissionError("collection_slot_opt_in_unavailable")
                if standing:
                    terms_table = (
                        research_offers
                        if task_scope == LIVE_RESEARCH_POOL_SCOPE
                        else POOL_TERMS_BY_RATE
                    )
                    if (task_scope != LIVE_RESEARCH_POOL_SCOPE
                            and published.get("terms_sha256") == POOL_TERMS_PUBLISHED_RATE_HASH):
                        # One signature covers every published multiplier from 1.00 to 2.00.
                        text, expected = POOL_TERMS_PUBLISHED_RATE, POOL_TERMS_PUBLISHED_RATE_HASH
                        if not _published_multiplier(published.get("reward_multiplier")):
                            raise MinerSubmissionError("collection_terms_changed")
                    else:
                        for rate, (text, expected) in terms_table.items():
                            if published.get("reward_multiplier") == f"{rate / 10000:.2f}":
                                break
                        else:
                            raise MinerSubmissionError("collection_terms_changed")
                    if funded:
                        if published.get("funded_provider") != funded or published.get("providers") != [funded]:
                            raise MinerSubmissionError("collection_terms_changed")
                elif published.get("task_scope") in STANDING_POOL_SCOPES:
                    raise MinerSubmissionError("collection_standing_consent_required")
                elif args.mode == "live" and task_scope == TASK_SCOPE and "offer_id" in published:
                    expected, text = PAID_WORKFLOW_TERMS_HASH, PAID_WORKFLOW_TERMS
                if (published.get("mode") != args.mode or published.get("task_scope") != task_scope
                        or published.get("terms_sha256") != expected or published.get("terms") != text):
                    raise MinerSubmissionError("collection_terms_changed")
        revoked_ids = []
        if action != "terms":
            creds, body = None, {}
            keypair = None
            if action == "register":
                cap = daily_cap(args.spend_limit_usd if standing else args.daily_cap_usd)
                if args.mode == "live" and not standing and not published.get("fixed_quotes"):
                    raise MinerSubmissionError("collection_prices_unavailable")
                if expected == PAID_WORKFLOW_TERMS_HASH:
                    offer_id = _review_paid_offer(published, args, cap)
                elif getattr(args, "accept_offer", None) is not None:
                    raise MinerSubmissionError("collection_offer_changed")
                if args.mode == "live" and "logging_policy_notice" in published:
                    notice = logging_policy_notice()
                    if published["logging_policy_notice"] == notice:
                        print(f"SN71 policy effective {notice['effective_at']}. {notice['message']}", file=sys.stderr)
                accepted = getattr(args, "accept_terms", None)
                if accepted is not None and accepted != expected:
                    raise MinerSubmissionError("collection_terms_changed")
                if accepted is None or (offer_id and not getattr(args, "accept_offer", None)):
                    if not _has_terminal():
                        raise MinerSubmissionError("review_collection_terms_and_supply_published_accept_flags")
                    print(text, file=sys.stderr)
                    if standing:
                        shown_priority = "preserve the selected grant (1 for a new grant)" if replace_active and priority is None else str(1 if priority is None else priority)
                        print(f"\nTotal spending limit: {dollars(cap)}."
                              + ("" if priority is None and not replace_active else f" Priority: {shown_priority}."),
                              file=sys.stderr)
                        if expected == POOL_TERMS_PUBLISHED_RATE_HASH:
                            print(f"The current reward target is {published['reward_multiplier']}x actual settled generator "
                                  "charges for each authorized, verified complete run. "
                                  "The multiplier is set when each run is authorized.", file=sys.stderr)
                        if inference_model is not None:
                            models = "all eligible models (*)" if inference_model == "*" else inference_model
                            print(f"Additional OpenRouter model consent for {task_scope} (global) covers {models}. "
                                  "This grant's spending limit cannot be increased in place.", file=sys.stderr)
                        elif replace_active and task_scope == POOL_SCOPE:
                            print("This new grant does not carry over optional OpenRouter model consent.", file=sys.stderr)
                        print("We cannot predict whether or when this key will receive work.", file=sys.stderr)
                    if input("Sign this enrollment and spending cap? Type yes to continue: ").strip().lower() != "yes":
                        raise MinerSubmissionError("collection_enrollment_cancelled")
                deployment = None
                if standing and not private_vault and not legacy_kms:
                    from lead_order_vault import trust

                    try:
                        candidate = trust.load_deployment()
                    except trust.VaultNotConfigured:
                        candidate = None
                    except (trust.TrustError, OSError, ValueError):
                        raise MinerSubmissionError("collection_vault_unavailable") from None
                    if (
                        candidate is not None
                        and isinstance(candidate.get("url"), str)
                        and candidate["url"].strip()
                    ):
                        deployment = candidate
                        private_vault = True
                if task_scope == LIVE_RESEARCH_POOL_SCOPE and not private_vault:
                    raise MinerSubmissionError("collection_attested_research_credentials_required")
                if inference_model is not None and not private_vault:
                    raise MinerSubmissionError("collection_attested_research_credentials_required")
                if private_vault:
                    from lead_order_vault import trust

                    try:
                        if deployment is None:
                            deployment = trust.load_deployment()
                        identity, _ = trust.connect(deployment)
                        trust.on_chain(deployment, identity, trust.BASE_RPC)
                    except (trust.TrustError, OSError, ValueError):
                        raise MinerSubmissionError("collection_vault_unavailable") from None
                # After consent and vault verification, check the signer before
                # requesting terminal credentials. Unattended jobs still reject
                # missing configuration before opening the wallet.
                interactive = _has_terminal()
                if interactive:
                    keypair = _signing_key(args, wallet)
                creds = {}
                for field in (() if funded == "deepline" else OPENROUTER_FUNDING_FIELDS):
                    value = os.environ.get(REQUIRED_SUBMISSION_CREDENTIAL_ENV_VARS[field], "")
                    if not value and interactive:
                        prompt = "OpenRouter runtime key: " if field == "openrouter_api_key" else "Read-only OpenRouter management key: "
                        value = read_masked_credential(prompt)
                    creds[field] = value
                if any(
                    not SUBMISSION_CREDENTIAL_MIN_LENGTH
                    <= len(key)
                    <= SUBMISSION_CREDENTIAL_MAX_LENGTH
                    or key != key.strip()
                    for key in creds.values()
                ):
                    raise MinerSubmissionError(
                        "openrouter_funding_credentials_required"
                    )
                if task_scope == LIVE_RESEARCH_POOL_SCOPE and funded != "openrouter":
                    deepline_key = (
                        explicit_deepline
                        if explicit_deepline is not None
                        else os.environ.get(
                            REQUIRED_SUBMISSION_CREDENTIAL_ENV_VARS["deepline_api_key"], ""
                        )
                    )
                    if not deepline_key and explicit_deepline is None and interactive:
                        deepline_key = read_masked_credential("Deepline API key: ")
                    if (
                        not SUBMISSION_CREDENTIAL_MIN_LENGTH <= len(deepline_key) <= SUBMISSION_CREDENTIAL_MAX_LENGTH
                        or deepline_key != deepline_key.strip()
                    ):
                        raise MinerSubmissionError("deepline_funding_credential_required")
                    creds["deepline_api_key"] = deepline_key
                body = {
                    "terms_sha256": expected,
                    "task_scope": task_scope,
                    "credentials_sha256": contracts.document_hash(creds),
                }
                if funded:
                    body["funded_provider"] = funded
                    if public_scrapes:
                        body["source_profile"] = PUBLIC_SCRAPE_SCOPE
                if standing:
                    body.update(spend_limit_microusd=cap, priority=1 if priority is None else priority)
                else:
                    body["daily_cap_microusd"] = cap
                if offer_id:
                    body["offer_id"] = offer_id
                # Omitting the option preserves compatibility with older gateways and signatures.
                slots = getattr(args, "max_slots_per_day", None)
                if slots is not None:
                    body["max_slots_per_utc_day"] = slots
            if action == "revoke":
                body = {"registration_id": args.registration_id}
            if keypair is None:
                keypair = _signing_key(args, wallet)
            if inference_model is not None:
                try:
                    body["provider_inference_consent"] = provider_inference.consent_document(
                        provider="openrouter",
                        model=inference_model,
                        region="global",
                        task_scope=POOL_SCOPE,
                        miner_hotkey=keypair.ss58_address,
                        spend_limit_microusd=body["spend_limit_microusd"],
                    )
                except provider_inference.InferenceError:
                    raise MinerSubmissionError("collection_pool_options_invalid") from None
                body["provider_inference_consent_sha256"] = provider_inference.consent_sha256(
                    body["provider_inference_consent"]
                )
            if action == "register" and replace_active:
                stmt_signed = _signed_request(
                    scope=SCOPE["statement"],
                    round_id=scope_id(args.mode),
                    body={},
                    keypair=keypair,
                    now=time.time,
                )
                stmt_resp = session.post(
                    base + "statement", json=stmt_signed, timeout=65, allow_redirects=False
                )
                if not 200 <= stmt_resp.status_code < 300:
                    return _report_http_failure(stmt_resp)
                stmt = stmt_resp.json()
                enrollments = stmt.get("enrollments") if isinstance(stmt, dict) else None
                if not isinstance(enrollments, list):
                    raise ValueError("invalid statement enrollments")
                active = []
                for entry in enrollments:
                    if not isinstance(entry, dict):
                        raise ValueError("invalid statement enrollment")
                    if (entry.get("revoked_at") is None and entry.get("task_scope") == task_scope
                            and entry.get("funded_provider") == funded
                            and entry.get("source_profile") == (PUBLIC_SCRAPE_SCOPE if public_scrapes else None)):
                        rid = str(uuid.UUID(str(entry["registration_id"])))
                        if rid != entry["registration_id"]:
                            raise ValueError("invalid statement registration ID")
                        active.append(entry)
                if replacement_id is not None:
                    if str(uuid.UUID(replacement_id)) != replacement_id:
                        raise MinerSubmissionError("collection_replacement_conflict")
                    active = [entry for entry in active if entry["registration_id"] == replacement_id]
                    if len(active) != 1:
                        raise MinerSubmissionError("collection_replacement_conflict")
                elif len(active) > 1:
                    raise MinerSubmissionError("collection_replacement_ambiguous")
                if active:
                    entry = active[0]
                    body["replaces_registration_id"] = entry["registration_id"]
                    if priority is None:
                        if type(entry.get("priority")) is not int or entry["priority"] not in (0, 1):
                            raise ValueError("invalid statement priority")
                        body["priority"] = entry["priority"]
                    revoked_ids.append(entry["registration_id"])
            signed = _signed_request(
                scope=SCOPE[action],
                round_id=scope_id(args.mode),
                body=body,
                keypair=keypair,
                now=time.time,
            )
            if private_vault:
                from lead_order_vault.envelope import seal_standing_keys

                creds = seal_standing_keys(signed, identity, creds, paid=True)
            payload = (
                signed
                if creds is None
                else {"authorization": signed, "credentials": creds}
            )
            # The gateway derives a new grant from the signed request. A revoke
            # addresses an existing grant, never the revoke request's own ID.
            if action == "register":
                pending_grant = str(uuid.UUID(hex=signed["request_id"]))
            elif action == "revoke":
                pending_grant = str(uuid.UUID(signed["body"]["registration_id"]))
            response = session.post(
                base + action, json=payload, timeout=65, allow_redirects=False
            )
        if pending_grant and response.status_code >= 500:
            raise ValueError("unconfirmed grant change")
        if not 200 <= response.status_code < 300:
            return _report_http_failure(response)
        result = published if action == "terms" else response.json()
        if action == "terms" and funded:
            offers = {f"{rate / 10000:.2f}": offer for rate, offer in research_offers.items()}
            if (offers.get(result.get("reward_multiplier")) != (result.get("terms"), result.get("terms_sha256"))
                    or result.get("funded_provider") != funded or result.get("source_profile") != (PUBLIC_SCRAPE_SCOPE if public_scrapes else None)):
                raise MinerSubmissionError("collection_terms_changed")
        if pending_grant:
            expected_status = "enrolled" if action == "register" else "revoked"
            if (not isinstance(result, dict) or result.get("status") != expected_status
                    or result.get("registration_id") != pending_grant):
                raise ValueError("unconfirmed grant change")
            result = {
                "status": action,
                "registration_id": pending_grant,
                **({"revoked_registration_ids": revoked_ids} if replace_active else {}),
            }
        if report is not None:
            report(result)
        else:
            print(json.dumps(result, sort_keys=True))
        return 0
    except KeyboardInterrupt:
        if pending_grant:
            print(_unconfirmed_grant(pending_grant, args.mode), file=sys.stderr)
        raise
    except (
        requests.RequestException,
        EOFError,
        ValueError,
        RecursionError,
        KeyError,
        TypeError,
        MinerSubmissionError,
    ) as exc:
        print(
            (
                _ERROR_GUIDANCE.get(exc.code, "Collection request failed.")
                if isinstance(exc, MinerSubmissionError)
                else _unconfirmed_grant(pending_grant, args.mode)
                if pending_grant
                else "Collection request failed."
            ),
            file=sys.stderr,
        )
        return 2
