"""Public Muse disclosures and prepaid round commitments. No checkpoint touches the gateway."""
from __future__ import annotations

import re
import time

from lab_arena import signing
from lab_arena.contracts import document_hash
from tools.miner_training import registration
from tools.miner_training.screen import BASE, build_digest, canonical, digest, fields, require

# A reviewed release must populate these after independent approval. No file,
# API, request flag or environment variable can open enrollment.
GATEWAY_PUBLIC_KEY_DER = None
RELEASE = None
MANIFEST = None
RECEIPT = "glimmer_commitment_hash"
SCHEMA = "sn71.glimmer.commitment.v1"

TERMS = dict(
    version="sn71.glimmer.residual.v1", network="finney", netuid=71, base=BASE,
    stages=["discovery", "confirmation"], routes=["decision", "chat", "auto"],
    max_entries=8, discovery_families=32, minimum_confirmation_families=5120,
    required_restarts=2, minimum_sales_gain_bps=200, minimum_efficiency_gain_bps=2000,
    maximum_new_unsafe=0, maximum_lost_valid=0, automatic_customer_release=False,
    registration_cost_microusd=0, payment="miner prepaid per separately signed stage",
    refund="unused prepaid funds to original payer after independently settled final invoices",
    award="one independently confirmed improvement, one recipient, no payment for submitting",
    priority=["earned and committed collection", "supplier obligations", "settlement liabilities and reserves"],
    max_residual_bps=10000, term_epochs=140,
    expiry="140 consecutive quote epochs from first eligible epoch, or earlier replacement or loss of eligibility",
    misses="skip unresolved epochs, no catch-up, hold on stale votes or unreconciled prior distributions",
    claims="NETUID 71 miner only, one sealed update per owner and payer, no previous or equivalent update",
    scope="Research only. No rights to protected cases. No guarantee of entry, payment or return.",
)

REQUIRED = ("delivery", "rights", "incumbent", "serving", "power", "isolation", "prepayment",
            "interruption", "refund", "commercial_audit", "economics", "validator_replay", "release")


def _eligible(release, manifest):
    from leadpoet_canonical.muse_rewards import REVIEWER_PUBLIC_KEY_DER

    fields(release, "round_id previous parent reference opens closes terms_sha256 manifest_sha256")
    require(type(release["round_id"]) is str and re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,127}",
                                                              release["round_id"]), "bad round")
    for k in ("previous", "parent", "reference", "terms_sha256", "manifest_sha256"):
        require(digest(release[k]) != "0" * 64, "empty release commitment")
    require(type(release["opens"]) is int and type(release["closes"]) is int
            and 0 < release["opens"] < release["closes"] and
            release["terms_sha256"] == canonical(TERMS), "unreviewed terms")
    roots = (GATEWAY_PUBLIC_KEY_DER, registration.SOURCE_PUBLIC_KEY_DER, REVIEWER_PUBLIC_KEY_DER)
    require(all(roots) and len(set(roots)) == 3, "independent pins required")
    for key in roots:
        registration.custody.check_pin({"der": key.hex(), "hash": signing.public_key_hash(key)})
    # The digest is reviewed in source. Each field identifies retained evidence,
    # not a software-issued approval. No program may self-certify these receipts.
    fields(manifest, " ".join(REQUIRED) + " build")
    require(canonical(manifest) == release["manifest_sha256"] and manifest["build"] == build_digest(),
            "wrong release manifest")
    require(len({digest(manifest[k]) for k in REQUIRED} | {"0"*64}) == len(REQUIRED) + 1,
            "incomplete or repeated release evidence")


def status():
    release = RELEASE
    if release is not None:
        _eligible(release, MANIFEST)
    active = release is not None and release["opens"] <= time.time() < release["closes"]
    return _disclosure(release, active)


def _disclosure(release, active):
    return dict(schema="sn71.glimmer.program.v1", base=BASE, mode="registration" if active else "closed",
                entries_open=active, training_authorized=False, emission_bps=0,
                residual_limit_bps=TERMS["max_residual_bps"],
                reason=("Commitment only. No GPU or payment authority." if active else
                        "No current independently approved round. Do not pay, rent a GPU or send an adapter."),
                release=release, release_sha256=canonical(release) if release else None,
                terms=TERMS, terms_sha256=canonical(TERMS))


def _validate_receipt(receipt, terms):
    registration.consent_message(terms)
    require(bool(GATEWAY_PUBLIC_KEY_DER) and RELEASE is not None, "unknown signer")
    _eligible(RELEASE, MANIFEST)
    require(receipt["schema"] == SCHEMA and terms["release_sha256"] == canonical(RELEASE)
            and receipt["approval_sha256"] == canonical(terms)
            and all(receipt[k] == terms[k] for k in ("round_id", "release_sha256", "hotkey", "commitment"))
            and all(terms[k] == RELEASE[k] for k in ("round_id", "previous", "parent", "reference"))
            and type(receipt["accepted_at"]) is int
            and RELEASE["opens"] <= receipt["accepted_at"] < RELEASE["closes"]
            and type(receipt["block"]) is int and receipt["block"] > 0
            and type(receipt["block_hash"]) is str and re.fullmatch(r"0x[0-9a-f]{64}",receipt["block_hash"]),
            "invalid commitment receipt")


def verify_receipt(receipt, terms):
    fields(receipt, "schema round_id release_sha256 hotkey commitment approval_sha256 accepted_at block block_hash signature " + RECEIPT)
    _validate_receipt(receipt, terms)
    signing.verify_document_signature(receipt, hash_field=RECEIPT, public_key_der=GATEWAY_PUBLIC_KEY_DER,
                                      expected_public_key_hash=signing.public_key_hash(GATEWAY_PUBLIC_KEY_DER))
    return receipt


def _authority(service):
    from lab_arena.service import ServiceError

    try:
        require(service._config.mode == "live" and service._chain_scope() == ("finney", 71), "wrong scope")
        service._store.require_service_role()
        signer = service._reward_signer()
        require(signer.public_key_der == GATEWAY_PUBLIC_KEY_DER and bool(GATEWAY_PUBLIC_KEY_DER),
                "wrong gateway signer")
        return signer
    except Exception as exc:
        raise ServiceError("glimmer_registration_unavailable", 503) from exc


def live_status(service):
    """A local release is necessary. Only the live authority can report available places."""
    try:
        local = status()
    except (KeyError, ValueError, TypeError, OSError):
        return _disclosure(None, False)
    if not local["entries_open"]:
        return local
    try:
        _authority(service)
        if service._store.glimmer_registration_open(RELEASE, local["release_sha256"]) is True:
            return local
    except Exception:
        # Missing authority, schema or availability never grants admission.
        pass
    return _disclosure(RELEASE, False)


def verified_request(request):
    """Only a signed, commitment-only request matching the reviewed immutable round."""
    from lab_arena.chain import wallet_signature_verifier

    fields(request, "terms consent")
    terms = request["terms"]
    message = registration.consent_message(terms)
    live = status()
    release = live["release"]
    require(release is not None and all(terms[k] == release[k] for k in ("round_id", "previous", "parent", "reference"))
            and terms["release_sha256"] == live["release_sha256"]
            and type(request["consent"]) is str and re.fullmatch("[0-9a-f]{128}", request["consent"])
            and wallet_signature_verifier(terms["hotkey"], request["consent"], message.decode("ascii")),
            "invalid registration")
    return terms


def _request_terms(request):
    from lab_arena.service import ServiceError
    try:
        return verified_request(request)
    except (TypeError, KeyError, ValueError) as exc:
        raise ServiceError("glimmer_registration_invalid", 400) from exc


def _receipt(service, signer, request, original=None):
    """Read exactly what was committed. Never sign a caller-supplied proof."""
    from lab_arena.service import ServiceError

    try:
        row = service._store.glimmer_receipt(request)
        if row is None:
            if original is None:
                raise ServiceError("glimmer_receipt_not_found", 404)
            raise ValueError("missing commitment readback")
        fields(row, "original receipt")
        require(canonical(row["original"]) == canonical(request), "different signed registration")
        record = row["receipt"]
        fields(record, "schema round_id release_sha256 hotkey commitment accepted_at block block_hash")
        require(original is None or canonical(original) == canonical(record), "different commitment readback")
        terms = request["terms"]
        body = dict(record, approval_sha256=canonical(terms))
        _validate_receipt(body, terms)
        receipt = signing.sign_document(signer, dict(body, glimmer_commitment_hash=document_hash(body)),
                                        hash_field=RECEIPT)
        return verify_receipt(receipt, terms)
    except ServiceError:
        raise
    except Exception as exc:
        raise ServiceError("glimmer_receipt_unavailable", 503) from exc


def recover(service, request):
    """No enrollment, chain reads or new admission. The original consent is required after cutoff too."""
    _request_terms(request)
    return _receipt(service, _authority(service), request)


def commit(service, request):
    """Commitment only. Never take a tensor, wallet path, payment, endpoint or evidence from a caller."""
    from lab_arena.chain import ArenaChainError
    from lab_arena.service import ServiceError
    from lab_arena.store import ArenaStoreError

    if not live_status(service)["entries_open"]:
        raise ServiceError("glimmer_registration_closed", 409)
    _request_terms(request)
    signer = _authority(service)
    try:
        graph = service._config.chain.metagraph(finalized=True, refresh=True)
    except ArenaChainError as exc:
        raise ServiceError("glimmer_chain_unavailable", 503) from exc
    snap = {k: getattr(graph, k) for k in ("netuid", "block_number", "block_hash", "hotkeys", "coldkeys", "validator_permit", "stake")}
    try:
        snap.update({k: list(snap[k]) for k in ("hotkeys", "coldkeys", "validator_permit", "stake")})
        registration.check_membership(snap, [request])
    except (TypeError, ValueError) as exc:
        raise ServiceError("glimmer_registration_ineligible", 403) from exc
    try:
        recorded = service._store.glimmer_commit(request, graph.block_number, graph.block_hash)
    except ArenaStoreError as exc:
        raise ServiceError("glimmer_registration_refused", 409) from exc
    return _receipt(service, signer, request, recorded)
