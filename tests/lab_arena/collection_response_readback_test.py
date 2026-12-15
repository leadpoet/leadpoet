"""Retry an exact database read or idempotent funded lease, never a provider dispatch."""

import json
from uuid import uuid4

import httpx
from psycopg2.extras import Json
import pytest

from lab_arena import collection_broker, collection_intake, store
from lab_arena.collection_pool import POOL_TERMS_HASH
from tests.lab_arena.collection_v3_governor_pg_test import (
    A,
    B,
    ROUTES,
    capacity,
    db,
    digest,
    gov,
    pool,
)


@pytest.mark.parametrize("outcome", ["readback", "rollback", "lost_then_rollback"])
def test_governed_claim_response_and_rollback_match_durable_lease(gov, outcome):
    assert capacity(gov)
    token = "sha256:" + digest("replay")
    b = "pool-" + digest("lost-response")
    p = dict(
        p_job=str(uuid4()),
        p_token_hash=token,
        p_batch=b,
        p_mode="live",
        p_commit=gov.harness,
        p_scenarios=["P9-s1001", "P9-s1001"],
        p_models=[A, B],
        p_prices={A: 0, B: 0},
        p_budgets={A: 100, B: 100},
        p_terms_hash=POOL_TERMS_HASH,
        p_expected_model=A,
        p_epoch=201,
        p_routes=ROUTES,
    )
    responses = []

    def handler(request):
        params = json.loads(request.content)
        assert params == p
        args = [
            Json(params[k]) if isinstance(params[k], (dict, list)) else params[k]
            for k, _ in store.FUNCTION_SIGNATURES["collection_governed_claim_v1"]
        ]
        if outcome == "rollback" or (outcome == "lost_then_rollback" and responses):
            with gov.driver.connect(**gov.dsn) as blocker, blocker.cursor() as lock:
                lock.execute("SELECT pg_advisory_xact_lock(hashtextextended('collection_claim:finney:71',0))")
                with pytest.raises(gov.driver.errors.LockNotAvailable) as failure:
                    with gov.driver.connect(**gov.dsn) as caller, caller.cursor() as cur:
                        cur.execute("SET LOCAL ROLE lab_arena_service")
                        cur.execute("SET LOCAL lock_timeout='50ms'")
                        placeholders = ",".join(["%s"] * len(args))
                        cur.execute(f"SELECT public.collection_governed_claim_v1({placeholders})", args)
            return httpx.Response(500, json={"code": failure.value.pgcode})
        row = gov.rpc("governed_claim", *args)
        responses.append(row)
        if len(responses) == 1:
            raise httpx.ReadTimeout(
                "response lost after database committed", request=request
            )
        return httpx.Response(200, json=row)

    collection_intake.register_signatures()
    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        api = store.PostgrestTransport(
            "https://example.invalid", service_key="sb_secret_test", http_client=client
        )
        if outcome == "readback":
            job = api.rpc("collection_governed_claim_v1", p)
            assert responses == [job, job] and job["job_id"] == p["p_job"] and job["slot"] == 0
        else:
            with pytest.raises(store.ArenaStoreUnavailable) as failure:
                api.rpc("collection_governed_claim_v1", p)
            assert failure.value.transaction_rolled_back is (outcome == "rollback")
    assert (
        gov.sql(
            "select count(*) from public.collection_jobs where batch_id=%s",
            (b,),
            owner=True,
        )
        == int(outcome != "rollback")
    )


@pytest.mark.parametrize(
    "function", ["collection_credential_v1", "collection_working_credential_v1", "collection_job_usage_v1"]
)
def test_transient_lease_bound_read_uses_same_body_once(function):
    seen = []

    def handler(request):
        seen.append(request.content)
        return (
            httpx.Response(503)
            if len(seen) == 1
            else httpx.Response(200, json={"ok": True})
        )

    collection_intake.register_signatures()
    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        api = store.PostgrestTransport(
            "https://example.invalid", service_key="sb_secret_test", http_client=client
        )
        assert api.rpc(function, {"p_job": str(uuid4())}) == {"ok": True}
    assert len(seen) == 2 and seen[0] == seen[1]


def test_individual_job_and_consent_reads_recover_only_the_lost_read():

    batch = "pool-" + "a" * 64
    attempts = {}

    def handler(request):
        function = request.url.path.rsplit("/", 1)[-1]
        assert json.loads(request.content) == {"p_batch": batch}
        attempts[function] = attempts.get(function, 0) + 1
        if attempts[function] == 1:
            if function == "collection_batch_jobs_v1":
                raise httpx.ReadTimeout("response not received", request=request)
            return httpx.Response(503)
        return httpx.Response(200, json=[{"job_id": "paid"}])

    collection_intake.register_signatures()
    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        api = store.PostgrestTransport(
            "https://example.invalid", service_key="sb_secret_test", http_client=client
        )
        for function in ("collection_batch_jobs_v1", "collection_training_consents_v1"):
            assert api.rpc(function, {"p_batch": batch}) == [{"job_id": "paid"}]
    assert attempts == {"collection_batch_jobs_v1": 2, "collection_training_consents_v1": 2}


@pytest.mark.parametrize("failure", ["timeout", "unavailable"])
def test_export_inventory_retries_the_same_atomic_read(failure):
    from scripts.collection_export_snapshots import OfferRows

    batch = "pool-" + "a" * 64
    seen = []
    job = {"job_id": "paid", "batch_id": batch}
    grant = {"job_id": "paid", "unresolved": 1}

    def handler(request):
        assert request.url.path.endswith("/collection_export_rosters_v1")
        seen.append(request.content)
        if len(seen) == 1:
            if failure == "timeout":
                raise httpx.ReadTimeout("response not received", request=request)
            return httpx.Response(503)
        return httpx.Response(200, json={batch: {"jobs": [job], "consents": [grant]}})

    collection_intake.register_signatures()
    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        api = store.PostgrestTransport("https://example.invalid", service_key="sb_secret_test", http_client=client)
        ready = OfferRows(api, batch, experiment=True)
    assert ready.rows == [job] and ready.funding == [grant]
    assert len(seen) == 2 and seen[0] == seen[1] and json.loads(seen[0]) == {"p_batches": [batch]}


def test_export_watch_deadline_survives_the_http_transport():
    # Exercise the socket timeout mapping used by the installed HTTPX transport.
    # A watch alarm inside recv must return to the archive publisher with its own type.
    from httpcore._backends.sync import SyncStream
    from unittest.mock import Mock
    from scripts.collection_export_snapshots import ExportWindowExpired

    sock = Mock()
    sock.recv.side_effect = ExportWindowExpired("private export tick exceeded its time budget")
    with pytest.raises(ExportWindowExpired):
        SyncStream(sock).read(16, timeout=2)
    assert sock.recv.call_count == 1
