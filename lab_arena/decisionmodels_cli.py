"""Miner CLI for the opt-in, pending Decision Models enrollment lane."""

from __future__ import annotations

from datetime import datetime
from decimal import Decimal, InvalidOperation
import json
import sys
import time
from urllib.parse import urlsplit
import uuid

import requests

from lab_arena import decisionmodels_keys as dm
from lab_arena.collection_intake import SCOPE, scope_id
from lab_arena.miner_submit import MinerSubmissionError, _api_base_url, _signed_request, read_masked_credential
from lead_order_vault import envelope


# Only known refusals can rule out a write. A record projection can fail
# with HTTP 422 even after storage. Never echo arbitrary server diagnostics.
_REFUSALS = {
    (400, "collection_request_invalid"): "Check the signed request and client version.",
    (403, "collection_ineligible_hotkey"): "This hotkey is ineligible for collection.",
    (403, "hotkey_unregistered"): "Use a hotkey registered on Finney subnet 71.",
    (403, "decisionmodels_submission_not_owned"): "Use the hotkey that enrolled this key.",
    (404, "collection_inactive"): "Decision Models enrollment is closed.",
    (404, "decisionmodels_submission_unknown"): "Check the submission ID in decisionmodels-statement.",
    (409, "decisionmodels_submission_conflict"): "Check the existing submission in decisionmodels-statement.",
    (422, "sealed_envelope_mismatch"): "Check the vault deployment and enrollment scope.",
    (422, "sealed_envelope_rejected"): "Check the vault deployment and client version.",
    (422, "decisionmodels_model_scope_invalid"): "Check the model scope.",
    (429, "submission_rate_limited"): "Wait before retrying enrollment.",
}


def _safe_enrollment(document, hotkey, *, expected=None):
    """Rebuild the public record from consent. Never print the raw gateway reply."""
    if not isinstance(document, dict):
        raise ValueError("response_invalid")
    consent = dm.consent_document(
        submission_id=document.get("submission_id"), miner_hotkey=hotkey,
        spend_limit_microusd=dm.spend_limit_microusd(document.get("spend_limit_usd")),
        model=document.get("model"),
    )
    status = document.get("status")
    if status not in (dm.PENDING_PROVIDER_PROOF, dm.REVOKED):
        raise ValueError("response_invalid")
    if expected is not None and (consent != expected or status != dm.PENDING_PROVIDER_PROOF):
        raise ValueError("enrollment_unconfirmed")
    created, revoked = document.get("created_at"), document.get("revoked_at")
    if (status == dm.REVOKED) != (revoked is not None):
        raise ValueError("response_invalid")
    for stamp in ([created, revoked] if revoked is not None else [created]):
        if not isinstance(stamp, str) or datetime.fromisoformat(stamp).tzinfo is None:
            raise ValueError("response_invalid")
    public = dm.public_record({
        **consent, "consent_sha256": dm.consent_sha256(consent),
        "status": status, "created_at": created, "revoked_at": revoked,
    })
    if status == dm.REVOKED:
        public["reason"] = "revoked_by_miner"
    if any(document.get(field) != value for field, value in public.items()):
        raise ValueError("response_invalid")
    return public


def _post(*, args, keypair, operation, body, session, consent=None) -> int:
    try:
        base = _api_base_url(args.api_base_url)
        signed = _signed_request(
            scope=SCOPE[operation], round_id=scope_id(args.mode), body=body, keypair=keypair, now=time.time,
        )
    except KeyboardInterrupt:
        return 130
    except (MinerSubmissionError, ValueError):
        print("Check the gateway address and signing wallet. No request was sent.", file=sys.stderr)
        return 2

    # Each fresh registration signs a new submission ID. Recover a lost reply
    # through the owner's statement instead of sending a second enrollment.
    try:
        response = session.post(
            base + "/arena/v1/collection/" + operation, json=signed, timeout=65, allow_redirects=False,
        )
        result = response.json()
        if not 200 <= response.status_code < 300:
            code = result.get("code") if isinstance(result, dict) and result.get("status") == "rejected" else None
            guidance = _REFUSALS.get((response.status_code, code)) if isinstance(code, str) else None
            if guidance:
                print(f"Decision Models request rejected. {guidance}", file=sys.stderr)
                return 2
            raise ValueError("request_failed")
        if operation == "decisionmodels_revoke":
            if result != {"status": dm.REVOKED, "submission_id": body["submission_id"]}:
                raise ValueError("revocation_unconfirmed")
        elif operation == "decisionmodels_register":
            result = _safe_enrollment(result, keypair.ss58_address, expected=consent)
        else:
            rows = result.get("enrollments") if isinstance(result, dict) else None
            if not isinstance(rows, list):
                raise ValueError("response_invalid")
            result = {"enrollments": [_safe_enrollment(row, keypair.ss58_address) for row in rows]}
        print(json.dumps(result, sort_keys=True))
        return 0
    except (requests.RequestException, ValueError, InvalidOperation, RecursionError, KeyboardInterrupt) as exc:
        if "submission_id" in body:
            print(
                f"Decision Models change unconfirmed for {body['submission_id']}. "
                "Run `leadpoet decisionmodels-statement` with the same wallet, hotkey and gateway before retrying.",
                file=sys.stderr,
            )
        else:
            print("Decision Models statement unavailable", file=sys.stderr)
        return 130 if isinstance(exc, KeyboardInterrupt) else 2


def register(args, keypair, *, session=requests) -> int:
    submission_id = str(uuid.uuid4())
    try:
        cap = dm.spend_limit_microusd(args.spend_limit_usd)
        consent = dm.consent_document(
            submission_id=submission_id, miner_hotkey=keypair.ss58_address,
            spend_limit_microusd=cap, model=getattr(args, "model", dm.MODEL),
        )
    except (dm.DecisionModelsKeyError, InvalidOperation):
        print("Decision Models spending limit or model scope is invalid", file=sys.stderr)
        return 2
    if sys.stdin is None or not sys.stdin.isatty():
        print("Use a terminal to review enrollment and enter a masked key.", file=sys.stderr)
        return 2
    try:
        base = _api_base_url(args.api_base_url)
    except (MinerSubmissionError, ValueError):
        print("Check the gateway address.", file=sys.stderr)
        return 2
    model = "all models (*)" if consent["model"] == "*" else consent["model"]
    print(
        f"Decision Models enrollment for {keypair.ss58_address} at {urlsplit(base).netloc!a}\n"
        f"{dm.TASK_SCOPE}, {dm.REGION.upper()}, {model}. Your provider spending limit is "
        f"USD {Decimal(cap).scaleb(-6):.6f}.\n"
        "The gateway stores your encrypted key and signed consent. Enrollment stays pending "
        "until provider proof is available. This command activates no calls.\n"
        "Type yes to enroll and sign this scope.",
        file=sys.stderr, flush=True,
    )
    try:
        if input().strip().lower() != "yes":
            print("Enrollment cancelled.", file=sys.stderr)
            return 2
        from lead_order_vault import trust

        deployment = trust.load_deployment()
        identity, _ = trust.connect(deployment)
        trust.on_chain(deployment, identity, trust.BASE_RPC)
        sealed = envelope.seal(
            read_masked_credential("Decision Models API key: ").strip(),
            envelope.Header(
                dm.PROVIDER, dm.enrollment_purpose(dm.consent_sha256(consent)),
                keypair.ss58_address, identity["encryption"]["public_key"],
            ),
        )
    except KeyboardInterrupt:
        return 130
    except Exception:
        # Trust and input failures may contain private diagnostics.
        print("Decision Models vault or masked input unavailable. No enrollment was sent.", file=sys.stderr)
        return 2
    body = {
        "submission_id": submission_id, "provider": dm.PROVIDER, "model": consent["model"],
        "region": dm.REGION, "task_scope": dm.TASK_SCOPE, "opt_in": True,
        "spend_limit_usd": args.spend_limit_usd, "envelope": sealed,
    }
    return _post(args=args, keypair=keypair, operation="decisionmodels_register", body=body,
                 session=session, consent=consent)


def statement(args, keypair, *, session=requests) -> int:
    return _post(args=args, keypair=keypair, operation="decisionmodels_statement", body={}, session=session)


def revoke(args, keypair, *, session=requests) -> int:
    try:
        submission_id = str(uuid.UUID(args.submission_id))
    except (ValueError, AttributeError):
        print("Decision Models submission ID is invalid", file=sys.stderr)
        return 2
    return _post(args=args, keypair=keypair, operation="decisionmodels_revoke",
                 body={"submission_id": submission_id}, session=session)


__all__ = ["register", "revoke", "statement"]
