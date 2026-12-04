"""Miner CLI for the opt-in, pending Decision Models enrollment lane."""

from __future__ import annotations

import getpass
import json
import time
import uuid

import requests

from lab_arena import decisionmodels_keys
from lab_arena.collection_intake import SCOPE, scope_id
from lab_arena.miner_submit import _api_base_url, _signed_request
from lead_order_vault import envelope


_PUBLIC_ENROLLMENT_FIELDS = frozenset({
    "submission_id", "provider", "model", "region", "task_scope", "miner_hotkey",
    "consent_sha256", "spend_limit_usd", "status", "reason", "created_at", "revoked_at",
})


def _safe_enrollment(document: object) -> dict:
    if not isinstance(document, dict):
        raise ValueError("response_invalid")
    return {key: document[key] for key in _PUBLIC_ENROLLMENT_FIELDS if key in document}


def _post_or_raise(response: requests.Response) -> dict:
    if 200 <= response.status_code < 300:
        document = response.json()
        if not isinstance(document, dict):
            raise ValueError("response_invalid")
        return document
    try:
        denial = response.json()
        code = (denial.get("error") or denial.get("code")) if isinstance(denial, dict) else None
    except ValueError:
        code = None
    raise ValueError(str(code or "decisionmodels_request_failed"))


def _post(*, args, keypair, operation: str, body: dict, session) -> dict:
    base = _api_base_url(args.api_base_url).rstrip("/")
    path = "/arena/v1/collection/" + operation
    signed = _signed_request(
        scope=SCOPE[operation],
        round_id=scope_id(args.mode),
        body=body,
        keypair=keypair,
        now=time.time,
    )
    # A lost reply is deliberately not retried: the signed request is already
    # idempotent at the SQL boundary, and statement is the recovery operation.
    response = session.post(
        base + path,
        json=signed,
        timeout=65,
        allow_redirects=False,
    )
    return _post_or_raise(response)


def register(args, keypair, *, session=requests) -> int:
    submission_id = str(uuid.uuid4())
    try:
        cap = decisionmodels_keys.spend_limit_microusd(args.spend_limit_usd)
        consent = decisionmodels_keys.consent_document(
            submission_id=submission_id, miner_hotkey=keypair.ss58_address,
            spend_limit_microusd=cap, model=getattr(args, "model", decisionmodels_keys.MODEL),
        )
    except decisionmodels_keys.DecisionModelsKeyError:
        print("Decision Models spending limit or model scope is invalid")
        return 2
    consent_hash = decisionmodels_keys.consent_sha256(consent)
    try:
        from lead_order_vault import trust

        deployment = trust.load_deployment()
        identity, _ = trust.connect(deployment)
        trust.on_chain(deployment, identity, trust.BASE_RPC)
        sealed = envelope.seal(
            getpass.getpass("Decision Models API key: ").strip(),
            envelope.Header(
                decisionmodels_keys.PROVIDER,
                decisionmodels_keys.enrollment_purpose(consent_hash),
                keypair.ss58_address,
                identity["encryption"]["public_key"],
            ),
        )
    except (ImportError, envelope.EnvelopeError, OSError, ValueError):
        print("Decision Models enrollment failed: vault or key input unavailable")
        return 2
    except Exception:
        # Trust adapters deliberately expose no provider/key material here.
        print("Decision Models enrollment failed: vault or key input unavailable")
        return 2
    body = {
        "submission_id": submission_id,
        "provider": decisionmodels_keys.PROVIDER,
        "model": consent["model"],
        "region": decisionmodels_keys.REGION,
        "task_scope": decisionmodels_keys.TASK_SCOPE,
        "opt_in": True,
        "spend_limit_usd": args.spend_limit_usd,
        "envelope": sealed,
    }
    try:
        result = _post(args=args, keypair=keypair, operation="decisionmodels_register", body=body, session=session)
        print(json.dumps(_safe_enrollment(result), sort_keys=True))
        return 0
    except (requests.RequestException, ValueError):
        print("Decision Models result unavailable; run decisionmodels-statement before retrying")
        return 2


def statement(args, keypair, *, session=requests) -> int:
    try:
        result = _post(args=args, keypair=keypair, operation="decisionmodels_statement", body={}, session=session)
        rows = result.get("enrollments")
        if not isinstance(rows, list):
            raise ValueError("response_invalid")
        print(json.dumps({"enrollments": [_safe_enrollment(row) for row in rows]}, sort_keys=True))
        return 0
    except (requests.RequestException, ValueError):
        print("Decision Models statement unavailable")
        return 2


def revoke(args, keypair, *, session=requests) -> int:
    try:
        submission_id = str(uuid.UUID(args.submission_id))
    except (ValueError, AttributeError):
        print("Decision Models submission ID is invalid")
        return 2
    try:
        result = _post(
            args=args,
            keypair=keypair,
            operation="decisionmodels_revoke",
            body={"submission_id": submission_id},
            session=session,
        )
        if set(result) - {"status", "submission_id"}:
            raise ValueError("response_invalid")
        print(json.dumps({key: result[key] for key in ("status", "submission_id") if key in result}, sort_keys=True))
        return 0
    except (requests.RequestException, ValueError):
        print("Decision Models revocation result unavailable; run decisionmodels-statement")
        return 2


__all__ = ["register", "revoke", "statement"]
