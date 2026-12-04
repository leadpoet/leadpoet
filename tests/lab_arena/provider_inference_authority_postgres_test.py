"""Native authority tests for the opt-in provider-inference reservation path."""

import json
from uuid import uuid4

from psycopg2.extras import Json
import pytest

from lab_arena.collection_pool import POOL_TERMS_BY_RATE
from tests.lab_arena.collection_provider_credit_pg_test import proof
from tests.lab_arena.collection_standing_pool_pg_test import digest
from tests.lab_arena.collection_v3_governor_pg_test import A, ROUTES, claim as draw
from tests.lab_arena.collection_single_cap_claim_pg_test import db, pool  # noqa: F401 (pytest fixtures)
from tests.lab_arena.ranked_evaluation_vault_postgres_test import _install, current


SEALED = "lov1.provider-inference-fixture"
ROUTE = ROUTES[A]
CONSENT_SCOPE = "leadpoet.provider_inference.v1"


def _enroll(p, index):
    args = list(p.enrollment(
        index, 0, 20_000_000,
        alter={"terms_sha256": POOL_TERMS_BY_RATE[13000][1]},
    ))
    args[6] = Json(dict(
        args[6].adapted,
        ciphertext_b64=SEALED,
        provider_credit=proof("provider-inference-" + str(index), 20_000_000),
    ))
    result = p.rpc("register", *args)
    assert result.get("status") == "enrolled", result
    metadata = {
        "scope": CONSENT_SCOPE,
        "miner_hotkey": args[1],
        "provider": "openrouter",
        "model": A,
        "region": "global",
        "task_scope": "sales_sandbox",
        "opt_in": True,
        "spend_limit_microusd": 20_000_000,
    }
    consent_hash = "sha256:" + digest(json.dumps(metadata, sort_keys=True, separators=(",", ":")))
    p.sql(
        "UPDATE collection_registrations SET consent = "
        "jsonb_set(jsonb_set(consent,'{body,provider_inference_consent_sha256}',"
        "to_jsonb(%s::text),true),'{body,provider_inference_consent}',%s::jsonb,true) "
        "WHERE registration_id=%s",
        (consent_hash, json.dumps(metadata, sort_keys=True, separators=(",", ":")), args[0]),
        owner=True,
    )
    # Isolate this disposable native test from the historical grants installed
    # by the predecessor chain; production never revokes unrelated enrollments.
    p.sql(
        "UPDATE collection_registrations SET revoked_at=clock_timestamp() "
        "WHERE mode='live' AND registration_id<>%s AND revoked_at IS NULL",
        (args[0],), owner=True,
    )
    return args, metadata, consent_hash


def _job(p, label, registration):
    batch = "pool-" + digest(label)
    p.sql(
        "INSERT INTO collection_selected_slots(batch_id,slot,work_rank,draw_cap) "
        "VALUES(%s,0,0,1000)",
        (batch,), owner=True,
    )
    token = "sha256:" + digest("lease-" + label)
    job = draw(
        p, label, cost=1000, models=(A,) * 6, epoch=205, expected=A,
        token=token, routes={A: ROUTE},
    )
    assert job and job["registration_id"] == registration[0], job
    return job, token


def _claim(job, token, metadata, consent_hash, request, *, maximum=50, **changes):
    request_hash = "sha256:" + digest(request)
    claim = {
        "namespace": "provider_inference",
        "purpose": "provider_inference_v1",
        "job": job["job_id"],
        "lease": token,
        "request": request,
        "provider": "openrouter",
        "method": "POST",
        "route": "/api/v1/chat/completions",
        "model": job["model"],
        "workflow": job["batch_id"],
        "task_scope": "sales_sandbox",
        "region": "global",
        "consent_sha256": consent_hash,
        "envelope_hash": "sha256:" + digest(SEALED),
        "request_hash": request_hash,
        "miner_hotkey": job["miner_hotkey"],
        "opt_in": True,
        "consent": metadata,
        "boot": str(uuid4()),
        "liability": {"provider_route": ROUTE, "max_charge_microusd": maximum},
    }
    claim.update(changes)
    return claim


@pytest.fixture
def provider_pool(current):
    _install(current)
    return current


def test_provider_inference_requires_opt_in_cap_and_native_reservation(provider_pool):
    p = provider_pool
    registration, metadata, consent_hash = _enroll(p, 7)
    job, token = _job(p, "provider-inference-authority", registration)

    # A native reservation is necessary, but a matching consent hash is also
    # required; neither a caller-supplied opt-in nor a guessed hash is enough.
    missing = _claim(job, token, metadata, "sha256:" + digest("wrong"), "inference-missing-opt-in")
    assert p.reserve(job, token, missing["request"], 80) == "reserved"
    assert p.rpc("consume_provider_inference", Json(missing)) is None

    over_cap = _claim(job, token, metadata, consent_hash, "inference-over-cap", maximum=20_000_001)
    assert p.reserve(job, token, over_cap["request"], 1) == "reserved"
    assert p.rpc("consume_provider_inference", Json(over_cap)) is None

    positive = _claim(job, token, metadata, consent_hash, "inference-positive")
    assert p.reserve(job, token, positive["request"], 80) == "reserved"
    result = p.rpc("consume_provider_inference", Json(positive))
    assert result == {
        "authorized": True,
        "boot": positive["boot"],
        "request_hash": positive["request_hash"][7:],
    }
    assert p.rpc("consume_provider_inference", Json(positive)) is None


def test_provider_inference_requires_live_lease_and_preserves_legacy_boundary(provider_pool):
    p = provider_pool
    registration, metadata, consent_hash = _enroll(p, 8)
    job, token = _job(p, "provider-inference-expiry", registration)
    expired = _claim(job, token, metadata, consent_hash, "inference-expired")
    assert p.reserve(job, token, expired["request"], 80) == "reserved"
    with p.driver.connect(**p.dsn) as conn, conn.cursor() as cur:
        cur.execute("SET ROLE lab_arena_owner")
        cur.execute("ALTER TABLE collection_jobs DISABLE TRIGGER collection_reward_job_guard")
        cur.execute(
            "UPDATE collection_jobs SET lease_expires_at=clock_timestamp()-interval '1 second' "
            "WHERE job_id=%s",
            (job["job_id"],),
        )
        cur.execute("ALTER TABLE collection_jobs ENABLE TRIGGER collection_reward_job_guard")
    assert p.rpc("consume_provider_inference", Json(expired)) is None
    assert p.sql(
        "SELECT has_function_privilege('lab_arena_service', "
        "'public.collection_consume_provider_inference_v1(jsonb)', 'EXECUTE')",
        owner=True,
    )
    assert not p.sql(
        "SELECT has_function_privilege('public', "
        "'public.collection_consume_provider_inference_v1(jsonb)', 'EXECUTE')",
        owner=True,
    )
