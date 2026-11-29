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


def test_lost_claim_response_reads_same_committed_lease(gov):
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
        job = api.rpc("collection_governed_claim_v1", p)
    assert responses == [job, job] and job["job_id"] == p["p_job"] and job["slot"] == 0
    assert (
        gov.sql(
            "select count(*) from public.collection_jobs where batch_id=%s",
            (b,),
            owner=True,
        )
        == 1
    )


@pytest.mark.parametrize(
    "function", ["collection_credential_v1", "collection_job_usage_v1"]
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
