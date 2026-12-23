"""Classify existing private 404 receipts without making a settlement decision."""

import base64
import hashlib
import json

import pytest
from cryptography.hazmat.primitives import hashes
from cryptography.hazmat.primitives.asymmetric import ec
from cryptography.hazmat.primitives.serialization import Encoding, PublicFormat

from lab_arena.collection_journal import WorkflowJournal
from lab_arena.service import LocalObjectStore
from lead_order_vault.envelope import canonical, RECEIPT_SCHEMA


def _identity_and_receipt(document):
    key = ec.generate_private_key(ec.SECP256K1())
    public = key.public_key().public_bytes(Encoding.X962, PublicFormat.CompressedPoint)
    signed = {
        "document": document,
        "signature": key.sign(canonical(document), ec.ECDSA(hashes.SHA256())).hex(),
    }
    return {"receipts": {"public_key": public.hex()}}, signed


def _journal_evidence(tmp_path, body, *, method="POST", path="/api/v1/chat/completions"):
    request = b'{"model":"synthetic-model"}'
    request_hash = hashlib.sha256(request).hexdigest()
    response_hash = hashlib.sha256(body).hexdigest()
    receipt_doc = {
        "schema": RECEIPT_SCHEMA,
        "host": "openrouter.ai",
        "outcome": "response",
        "standing_job": "run-1",
        "standing_request": "generate-1",
        "provider": "openrouter",
        "method": method,
        "path": path,
        "request_sha256": request_hash,
        "response_status": 404,
        "response_sha256": response_hash,
    }
    identity, receipt = _identity_and_receipt(receipt_doc)
    journal = WorkflowJournal(LocalObjectStore(tmp_path), "pool-" + "a" * 64, "run-1")
    journal.save_provider_call({
        "outcome": "http_error",
        "vault_receipt": receipt,
        "run_id": "run-1",
        "request_id": "generate-1",
        "provider": "openrouter",
        "request_sha256": request_hash,
        "response_sha256": response_hash,
        "provider_generation_id": None,
        "observed_status": 404,
        "complete": False,
        "body_state": "received",
        "request_b64": base64.b64encode(request).decode(),
        "body_b64": base64.b64encode(body).decode(),
    })
    return journal, request_hash, identity


def test_signed_original_404_keeps_usage_and_cost_evidence_separate(tmp_path):
    raw = json.dumps({
        "error": {"message": "provider diagnostic with request_id: private-route-value"},
        "request_id": "private-route-value",
    }).encode()
    journal, request_hash, identity = _journal_evidence(tmp_path, raw)

    classified = journal.read_provider_error("generate-1", request_hash, identity)

    assert classified["evidence_kind"] == "original_provider_response"
    assert classified["provider_status"] == 404
    assert classified["provider_reported_usage"] == "absent"
    assert classified["exact_cost_microusd"] is None
    assert classified["exact_cost_status"] == "unresolved"
    assert classified["pre_generation_status"] == "unverified"
    assert classified["auxiliary_charge_status"] == "unresolved"
    assert classified["billing_lookup_status"] == "separate_evidence_required"
    rendered = json.dumps(classified)
    assert "provider diagnostic" not in rendered
    assert "private-route-value" not in rendered
    assert "synthetic-model" not in rendered


def test_reported_usage_is_not_mistaken_for_an_unbilled_rejection(tmp_path):
    journal, request_hash, identity = _journal_evidence(
        tmp_path,
        b'{"error":{"code":404},"usage":{"cost":"0.01"}}',
    )

    classified = journal.read_provider_error("generate-1", request_hash, identity)

    assert classified["provider_reported_usage"] == "present"
    assert classified["exact_cost_microusd"] == 10000
    assert classified["auxiliary_charge_status"] == "unresolved"


def test_generation_billing_lookup_receipt_is_not_an_original_post(tmp_path):
    journal, request_hash, identity = _journal_evidence(
        tmp_path,
        b'{"error":{"code":404}}',
        method="GET",
        path="/api/v1/generation",
    )

    with pytest.raises(ValueError, match="does not authenticate"):
        journal.read_provider_error("generate-1", request_hash, identity)
