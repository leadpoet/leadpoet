"""Exercise the production allocator, provider balance, lease proof, and currency of observations."""

from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

import pytest
from psycopg2.extras import Json
from tests.lab_arena.collection_v3_governor_pg_test import (
    NEW_TERMS,
    capacity,
    claim,
    db,
    gov,
    pool,
)
from tests.lab_arena.collection_standing_pool_pg_test import digest


def proof(account, amount, key_room=None):
    return dict(
        account=digest(account),
        account_room=amount,
        key_room=key_room,
        observed_at=datetime.now(timezone.utc).isoformat(),
    )


@pytest.fixture
def funded(gov):
    with gov.driver.connect(**gov.dsn) as conn, conn.cursor() as q:
        q.execute("SET ROLE rate_test_migrator")
        q.execute(
            (
                Path(__file__).resolve().parents[2]
                / "scripts/780-standing-provider-credit.sql"
            ).read_text()
        )
    assert capacity(gov)
    return gov


def register(p, i, priority, signed, balance=None):
    args = list(p.enrollment(i, priority, signed, alter={"terms_sha256": NEW_TERMS}))
    if balance is not None:
        args[6] = Json(dict(args[6].adapted, provider_credit=balance))
    assert p.rpc("register", *args)["status"] == "enrolled"
    return args


def test_false_declared_budget_cannot_outrank_real_normal_funds(funded):
    p = funded
    huge = register(p, 3, 1, 1_000_000, proof("small", 3000))
    healthy = register(p, 4, 1, 13000, proof("healthy", 15000, 12000))
    reserve = register(p, 5, 0, 2_000_000, proof("reserve", 2_000_000))
    token = "sha256:" + digest("grant")
    first = claim(p, "verified-rank", cost=8000, token=token)
    assert first["registration_id"] == healthy[0]
    assert (
        claim(p, "known-insufficient", cost=8000, token=token)["registration_id"]
        == reserve[0]
    )
    # Two known normal grants can still compete for an affordable open slot.
    assert (
        claim(p, "normal-affordable", cost=2000, token=token)["registration_id"]
        == healthy[0]
    )
    assert not p.rpc(
        "observe_job_credit",
        first["job_id"],
        "sha256:" + digest("wrong"),
        Json(proof("healthy", 1)),
    )
    assert p.rpc(
        "observe_job_credit", first["job_id"], token, Json(proof("healthy", 1))
    )
    assert (
        claim(p, "affordable-only", cost=2000, token=token)["registration_id"]
        == huge[0]
    )


def test_shared_wallet_and_oldest_tie_safe_under_concurrent_claims(funded):
    p = funded
    first = register(p, 3, 1, 2_000_000, proof("shared", 10000))
    register(p, 4, 1, 1_000_000, proof("shared", 10000))
    other = register(p, 5, 1, 6000, proof("independent", 6000))
    with ThreadPoolExecutor(2) as threads:
        jobs = list(
            threads.map(lambda n: claim(p, "shared-" + str(n), cost=6000), range(2))
        )
    assert {j["registration_id"] for j in jobs} == {first[0], other[0]}
    fallback = claim(p, "overspend", cost=6000)
    assert (
        fallback["miner_hotkey"] == "5" + "A" * 47
    )  # only the previous reserve remains eligible


def test_unknown_gets_no_declared_price_advantage_and_can_refresh(funded):
    p = funded
    old = register(p, 3, 1, 4000)
    register(p, 4, 1, 1_000_000)
    verified = register(p, 5, 1, 10000, proof("verified", 7000))
    token = "sha256:" + digest("refresh")
    a = claim(p, "before-unverified", cost=4000, token=token)
    assert a["registration_id"] == verified[0]
    b = claim(p, "oldest-unknown", cost=4000, token=token)
    assert b["registration_id"] == old[0]
    assert p.rpc("credential", b["job_id"], token, "openrouter")["credit_due"]
    assert p.rpc("observe_job_credit", b["job_id"], token, Json(proof("old", 1000)))
    assert "credit_due" not in p.rpc("credential", b["job_id"], token, "openrouter")
    assert not p.rpc(
        "credential", b["job_id"], "sha256:" + digest("wrong"), "openrouter"
    )


def test_concurrent_shared_provider_guardrail_and_stale_balance(funded):
    p = funded
    earlier = register(p, 3, 1, 10000, dict(proof("same", 90000), shared_room=8000))
    register(p, 4, 1, 10000, dict(proof("same", 90000), shared_room=8000))
    first = claim(p, "workspace-1", cost=5000)
    assert first["registration_id"] == earlier[0]
    assert claim(p, "workspace-2", cost=5000)["miner_hotkey"] == "5" + "A" * 47
    p.sql(
        "update public.collection_provider_credit set checked_at=now()-interval '20 minutes',observed_at=now()-interval '20 minutes'",
        owner=True,
    )
    fresh = register(p, 5, 1, 5500, proof("fresh", 5500))
    assert claim(p, "old-proof", cost=5000)["registration_id"] == fresh[0]


def test_data_access_roles_cannot_read_keys_or_supply_an_unleased_balance(funded):
    p = funded
    assert not p.sql(
        "select has_table_privilege(current_user,'public.collection_provider_credit','select')"
    )
    assert not p.sql(
        "select has_table_privilege(current_user,'public.collection_keys','select')"
    )
    assert not p.sql(
        "select has_function_privilege(current_user,'public.collection_save_credit_v1(uuid,jsonb)','execute')"
    )
    for role in ("anon", "authenticated", "service_role"):
        assert not p.sql(
            "select has_function_privilege(%s,'public.collection_observe_job_credit_v1(uuid,text,jsonb)','execute')",
            (role,),
        )
    assert not p.rpc(
        "observe_job_credit",
        "00000000-0000-0000-0000-000000000000",
        "sha256:" + digest("absent"),
        Json(proof("x", 999)),
    )


def test_reenrollment_carries_prior_holds_on_same_provider_key(funded):
    p = funded
    first = register(p, 3, 1, 20000, proof("wallet", 90000, 1000))
    token = "sha256:" + digest("old-grant")
    j = claim(p, "inflight-prior", cost=700, token=token)
    assert j["registration_id"] == first[0]
    assert p.reserve(j, token, "unresolved", 300) == "reserved"
    assert p.rpc("revoke", first[0], first[1], "live")["status"] == "revoked"
    new = list(
        p.enrollment(
            4,
            1,
            50000,
            fingerprint=first[6].adapted["fingerprint"],
            alter={"terms_sha256": NEW_TERMS},
        )
    )
    new[6] = Json(dict(new[6].adapted, provider_credit=proof("wallet", 90000, 1000)))
    assert p.rpc("register", *new)["status"] == "enrolled"
    assert claim(p, "over-prior-hold", cost=750)["registration_id"] != new[0]
