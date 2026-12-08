"""Look up an unsettled provider charge on the original funding account."""

import argparse
import hashlib
import json
import os
import time
import tempfile
from decimal import Decimal
from pathlib import Path
from urllib.parse import quote, urlencode
from uuid import UUID

from lab_arena import broker, provider_costs, store
from lab_arena.credentials import CredentialError, CredentialManager
from scripts.run_lab_arena_service import load_scoped_environment

store.FUNCTION_SIGNATURES.update(
    {
        "collection_pending_billing_v1": (
            ("p_after_job", "uuid"),
            ("p_after_request", "text"),
        ),
        "collection_billing_subject_v1": (("p_job", "uuid"), ("p_request", "text")),
        "collection_settle_generation_v1": (
            ("p_job", "uuid"),
            ("p_request", "text"),
            ("p_generation", "text"),
            ("p_response_hash", "text"),
            ("p_lookup_hash", "text"),
            ("p_cost", "bigint"),
        ),
        "collection_settle_unbilled_refusal_v1": (
            ("p_job", "uuid"),
            ("p_request", "text"),
            ("p_generation", "text"),
            ("p_response_hash", "text"),
            ("p_lookup_hash", "text"),
        ),
    }
)


def exact_generation(http, secret, generation):
    response = http.send(
        method="GET",
        url="https://openrouter.ai/api/v1/generation?" + urlencode({"id": generation}),
        headers={"authorization": "Bearer " + secret},
        body=b"",
        timeout_seconds=12,
    )
    if response.status != 200:
        missing = {"status": "unresolved", "generation_lookup_http": response.status}
        if response.status == 404:
            # The original account has no record of this generation.
            missing["lookup_sha256"] = hashlib.sha256(response.body or b"").hexdigest()
        return None, missing
    try:
        data = json.loads(response.body)
    except (ValueError, UnicodeError):
        return None, {"status": "unresolved", "reason": "invalid_billing_response"}
    cost = provider_costs.openrouter_generation_cost(data, generation_id=generation)
    if cost is None:
        return None, {"status": "unresolved", "reason": "no_exact_cost"}
    return cost, hashlib.sha256(response.body).hexdigest()


def exact_research_bill(http, sealed, native_id, receipt):
    """One receipt-bound, read-only lookup. Only a final bill for this tool is eligible."""
    original = receipt["document"]
    tool, provider = original.get("deepline_operation"), original.get("deepline_provider")
    if (original.get("provider") != "deepline" or original.get("deepline_request_id") != native_id
            or not isinstance(tool, str) or not tool or not isinstance(provider, str) or not provider):
        return None, {"status": "unresolved", "reason": "no_attested_original_tool"}
    response = http.send(
        method="GET", url=broker.DEEPLINE_EXACT_BILLING_URL + quote(native_id, safe=""),
        headers={"authorization": "Bearer " + sealed}, body=b"", timeout_seconds=12,
    )
    if response.status != 200:
        return None, {"status": "unresolved", "generation_lookup_http": response.status}
    try:
        body = json.loads(response.body, parse_float=Decimal)
    except (ValueError, UnicodeError):
        return None, {"status": "unresolved", "reason": "invalid_billing_response"}
    state, cost = provider_costs.deepline_exact_request_cost(
        body, request_id=native_id, operation=tool, provider=provider,
    )
    if state != "matched" or cost is None:
        return None, {"status": "unresolved", "reason": "no_exact_cost"}
    return cost, hashlib.sha256(response.body).hexdigest()


def reconcile(db, vault, http, job, request):
    original = {"p_job": str(UUID(job)), "p_request": request}
    subject = db.rpc("collection_billing_subject_v1", original)
    if not subject:
        return {"status": "unresolved", "reason": "no_known_original_generation"}
    if subject["cost_microusd"] is not None:
        return {"status": "settled", "cost_microusd": subject["cost_microusd"]}
    if not subject["credential"]:
        return {"status": "unresolved", "reason": "funding_revoked"}
    generation = subject["generation"]
    stored = subject["credential"].get("ciphertext_b64") or ""
    research = subject["credential"].get("provider") == "deepline"
    if research and not stored.startswith("lov1."):
        return {"status": "unresolved", "reason": "no_attested_original_tool"}
    if stored.startswith("lov1."):
        from lab_arena import collection_vault

        receipt = db.rpc("collection_vault_billing_receipt_v1", original)
        if not receipt:
            return {"status": "unresolved", "reason": "no_attested_original_generation"}
        try:
            client = collection_vault.client()
        except (ValueError, collection_vault.trust.TrustError):
            # The original bill stays open. Other funding accounts can still reconcile.
            return {"status": "unresolved", "reason": "standing_vault_unavailable"}
        scoped = collection_vault.StandingRequest(client, original["p_job"], None, request)
        scoped.receipt = receipt
        secret, http = stored, collection_vault.VaultTransport(scoped)
    else:
        secret = vault.runtime_key(subject["credential"], "openrouter")
    if research:
        cost, evidence = exact_research_bill(http, secret, generation, receipt)
    else:
        cost, evidence = exact_generation(http, secret, generation)
    if cost is None:
        if not research and "lookup_sha256" in evidence:
            # A 403 or 429 refused before generation is never billed. The database
            # settles only an aged refusal from this exact original receipt at $0.
            settled = db.rpc(
                "collection_settle_unbilled_refusal_v1",
                {
                    **original,
                    "p_generation": generation,
                    "p_response_hash": subject["response_hash"],
                    "p_lookup_hash": evidence["lookup_sha256"],
                },
            )
            if settled.get("status") == "settled":
                return settled
        return evidence
    return db.rpc(
        "collection_settle_generation_v1",
        {
            **original,
            "p_generation": generation,
            "p_response_hash": subject["response_hash"],
            "p_lookup_hash": evidence,
            "p_cost": cost.microusd,
        },
    )


def reconcile_owner(db, http, subject, owner_key):
    # Owner calls do not store a miner key ID. Verify access to a positive native
    # charge from this same job before looking up or crediting its missing charge.
    if not owner_key:
        return {"status": "unresolved", "reason": "owner_key_unavailable"}
    known, _ = exact_generation(http, owner_key, subject["control_generation"])
    if known is None or known.microusd != subject["control_cost"]:
        return {"status": "unresolved", "reason": "owner_account_unverified"}
    cost, evidence = exact_generation(http, owner_key, subject["generation"])
    if cost is None:
        return evidence
    from lab_arena import (
        collection_launch_review,
    )  # registers the restricted owner-ledger RPC

    result = db.rpc(
        "collection_reconcile_launch_judge_v1",
        {
            "p_job": subject["job"],
            "p_source": subject["source"],
            "p_request": subject["request"],
            "p_generation": subject["generation"],
            "p_cost": cost.microusd,
            "p_hash": evidence,
        },
    )
    if result.get("status") != "reconciled":
        raise ValueError("owner receipt was not registered")
    return {"status": "settled", "cost_microusd": cost.microusd}


def reconcile_pending(db, look_up, state_file, *, now, max_calls=2, deadline=None, monotonic=time.monotonic):
    """Bound provider lookups and resume at the last attempted bill, including within a page."""
    if not 1 <= max_calls <= 200:
        raise ValueError("invalid billing lookup limit")
    state = json.loads(state_file.read_bytes()) if state_file.exists() else {}
    cursor = state.get("cursor")
    if cursor is None and now < state.get("next_sweep_at", 0):
        return {"checked": 0, "status": "waiting"}
    outcomes = []
    while len(outcomes) < max_calls and (deadline is None or monotonic() < deadline):
        page = db.rpc("collection_pending_billing_v1", {
            "p_after_job": cursor[0] if cursor else None,
            "p_after_request": cursor[1] if cursor else None,
        })
        if not isinstance(page, list) or len(page) > 2:
            raise ValueError("invalid collection billing page")
        for item in page:
            if len(outcomes) == max_calls or (deadline is not None and monotonic() >= deadline):
                break
            position = [item["job"], item["request"]]
            if cursor is not None and position <= cursor:
                raise ValueError("billing page did not advance")
            try:
                result = look_up(item)
                outcome = dict(provider=item["provider"], status=result["status"],
                               reason=result.get("reason", result.get("generation_lookup_http")))
            except (broker.ProviderTransportError, CredentialError, store.ArenaStoreError) as exc:
                outcome = dict(provider=item["provider"], status="unresolved", reason=type(exc).__name__)
            outcomes.append(outcome)
            cursor = position
        complete = len(page) < 2 and (not page or cursor == [page[-1]["job"], page[-1]["request"]])
        if cursor is None and not complete:
            break
        state = {"next_sweep_at": now + 3600} if complete else {"cursor": cursor}
        # A crash before the cursor is durable repeats receipt verification safely.
        # The SQL settlement itself is idempotent.
        with tempfile.NamedTemporaryFile(mode="w", dir=state_file.parent, delete=False) as stream:
            temporary = Path(stream.name)
            json.dump(state, stream)
            stream.flush()
            os.fsync(stream.fileno())
        temporary.replace(state_file)
        if complete:
            break
    return {"checked": len(outcomes), "outcomes": outcomes}


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--job")
    mode.add_argument(
        "--pending-state",
        type=Path,
        help="Check one bounded billing page from the existing watcher",
    )
    p.add_argument("--request")
    p.add_argument("--environment-file", type=Path, required=True)
    args = p.parse_args(argv)
    if bool(args.job) != bool(args.request):
        p.error("--request is required with --job only")
    os.umask(0o077)
    load_scoped_environment(args.environment_file, vault_caller=True)
    from lab_arena.collection_intake import live_finney_arena

    if not live_finney_arena():
        p.error("Finney SN71 gateway environment required")
    db = store.PostgrestTransport(
        os.environ["LAB_ARENA_SUPABASE_URL"],
        service_key=os.environ["LAB_ARENA_SERVICE_KEY"],
    )
    vault = CredentialManager(kms_key_id=os.environ["LAB_ARENA_CREDENTIAL_KMS_KEY_ID"])
    http = broker.HttpxProviderTransport()
    try:
        if args.pending_state:

            def look_up(item):
                if item["provider"] == "judge":
                    key = os.getenv("LEADPOET_COLLECTION_JUDGE_KEY") or os.getenv(
                        "LAB_ARENA_OPENROUTER_API_KEY"
                    )
                    return reconcile_owner(db, http, item, key)
                return reconcile(db, vault, http, item["job"], item["request"])

            result = reconcile_pending(
                db, look_up, args.pending_state, now=int(time.time()), max_calls=200, deadline=time.monotonic() + 24
            )
            print(json.dumps({"collection_billing": result}, sort_keys=True))
            return 0
        result = reconcile(db, vault, http, args.job, args.request)
        print(json.dumps(result, sort_keys=True))
        return 0 if result["status"] == "settled" else 2
    finally:
        http.close()


if __name__ == "__main__":
    raise SystemExit(main())
