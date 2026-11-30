"""Postgres migration test for 797 + 798: live_gtm_research standing pool with OpenRouter + Deepline at 1.50x."""

from pathlib import Path
from uuid import uuid4

import pytest

psycopg2 = pytest.importorskip("psycopg2")
from psycopg2.extras import Json  # noqa: E402

from lab_arena.collection_pool import (  # noqa: E402
    LIVE_RESEARCH_POOL_SCOPE,
    LIVE_RESEARCH_POOL_TERMS_HASH,
    POOL_SCOPE,
    POOL_TERMS_BY_RATE,
    POOL_TERMS_HASH,
)
from lab_arena.collection_programs import INKLING_STUDENT  # noqa: E402
from tests.lab_arena.collection_pool_reward_rate_pg_test import NEW_TERMS, migrate  # noqa: E402
from tests.lab_arena.collection_restored_reward_rate_pg_test import apply, rows  # noqa: E402
from tests.lab_arena.collection_standing_pool_pg_test import db, digest, pool  # noqa: E402
from tests.lab_arena.collection_v3_governor_pg_test import A, ROUTES, capacity, claim, install_governor  # noqa: E402

SCRIPTS = Path(__file__).resolve().parents[2] / "scripts"
MIGRATION_797 = SCRIPTS / "797-standing-inkling-student-allowlist.sql"
MIGRATION_798 = SCRIPTS / "798-standing-live-gtm-research-pool.sql"


def _research_enrollment(
    p,
    index: int,
    priority: int,
    limit: int,
    *,
    with_deepline: bool = True,
    replaces_id: str | None = None,
):
    or_key = str(uuid4())
    dl_key = str(uuid4())
    rid = str(uuid4())
    hk = "5" + ("ABCDEFGHJKLMNPQRSTUVWXYZ"[index] * 47)
    body = dict(
        task_scope=LIVE_RESEARCH_POOL_SCOPE,
        terms_sha256=LIVE_RESEARCH_POOL_TERMS_HASH,
        credentials_sha256="sha256:" + digest(or_key + ":" + dl_key),
        spend_limit_microusd=limit,
        priority=priority,
    )
    if replaces_id is not None:
        body["replaces_registration_id"] = replaces_id
    consent = Json(
        dict(
            round_id="finney:71:locked-collection:live",
            hotkey=hk,
            scope="lab_arena.collection.register.v1",
            body=body,
        )
    )
    openrouter = Json(
        dict(
            key_id=or_key,
            fingerprint="sha256:" + digest("or:" + or_key),
            ciphertext_b64="lov1.fixture_or",
        )
    )
    deepline = (
        Json(
            dict(
                key_id=dl_key,
                fingerprint="sha256:" + digest("dl:" + dl_key),
                ciphertext_b64="lov1.fixture_dl",
            )
        )
        if with_deepline
        else None
    )
    return rid, hk, hk, "live", consent, limit, openrouter, deepline


def _claim_research(
    p,
    batch_label: str,
    *,
    scenarios=("research-enterprise-saas-01", "research-devtools-icp-02"),
    models=(A, A),
    cost=5_000,
    epoch=201,
    expected="*",
    job=None,
    token=None,
    licensed_registration=None,
):
    models = list(models)
    return p.rpc(
        "governed_claim",
        job or str(uuid4()),
        token or "sha256:" + digest(str(uuid4())),
        "pool-" + digest(batch_label),
        "live",
        p.harness,
        Json(list(scenarios)),
        Json(models),
        Json(dict.fromkeys(models, 0)),
        Json(dict.fromkeys(models, cost)),
        LIVE_RESEARCH_POOL_TERMS_HASH,
        expected,
        epoch,
        Json({**{m: ROUTES[m] for m in set(models)}, "_research_registration": licensed_registration}),
    )


def test_797_and_798_apply_idempotently_and_lease_live_gtm_research_with_sales_sandbox_untouched(
    pool,
):
    p = pool
    migrate(p)
    install_governor(p)
    for num in (774, 776, 777, 778, 779, 780, 782, 783, 786, 787, 788, 789, 790, 791, 792, 793, 794, 795):
        apply(p, next(SCRIPTS.glob(f"{num}-*.sql")))
    p.activate()
    sales_grant = p.register(0, 1, 500_000, alter={"terms_sha256": NEW_TERMS})
    assert capacity(p)

    # Record function authorities & pre-existing table rows before 797 + 798.
    checked_fns = (
        "public.collection_register_v1(uuid,text,text,text,jsonb,bigint,jsonb,jsonb)",
        "public.collection_governed_claim_v1(uuid,text,text,text,text,jsonb,jsonb,jsonb,jsonb,text,text,bigint,jsonb)",
        "public.collection_approved_job_price_v1()",
        "public.collection_pool_available_v1(uuid,uuid)",
        "public.collection_reserve_call_v1(uuid,text,text,text,text,bigint)",
        "public.collection_verified_generator_bill_v1(uuid)",
        "public.collection_statement_v1(text,text)",
    )
    authorities_before = {
        sig: p.sql(
            "SELECT to_jsonb(pr)-ARRAY['prosrc','proargdefaults'] FROM pg_proc pr WHERE oid=%s::regprocedure",
            (sig,),
        )
        for sig in checked_fns
    }
    tables_before = {
        name: rows(p, name)
        for name in ("collection_registrations", "collection_jobs", "collection_calls")
    }

    # Apply 797 and 798 twice each to verify strict idempotency.
    apply(p, MIGRATION_797)
    apply(p, MIGRATION_797)
    apply(p, MIGRATION_798)
    defs_after_first = {
        sig: p.sql("SELECT pg_get_functiondef(%s::regprocedure)", (sig,))
        for sig in checked_fns
    }
    apply(p, MIGRATION_798)

    for sig in checked_fns:
        assert (
            p.sql(
                "SELECT to_jsonb(pr)-ARRAY['prosrc','proargdefaults'] FROM pg_proc pr WHERE oid=%s::regprocedure",
                (sig,),
            )
            == authorities_before[sig]
        )
        assert p.sql("SELECT pg_get_functiondef(%s::regprocedure)", (sig,)) == defs_after_first[sig]
    for name, prior in tables_before.items():
        assert rows(p, name) == prior

    # 797 Inkling C3 claim still works cleanly on sales_sandbox:
    inkling_job = claim(
        p,
        "inkling-c3-check",
        cost=500,
        models=(INKLING_STUDENT,),
        routes={INKLING_STUDENT: "primeintellect/fp4"},
    )
    assert inkling_job is not None and inkling_job["model"] == INKLING_STUDENT
    assert inkling_job["deepline_key_id"] is None

    # A live_gtm_research grant WITHOUT a sealed Deepline key cannot enroll or lease research-* work:
    no_dl = _research_enrollment(p, 1, 1, 50_000, with_deepline=False)
    assert p.rpc("register", *no_dl) == {"error": "collection_consent_invalid"}
    assert _claim_research(p, "needs-deepline") is None

    # Enroll live_gtm_research on the SAME hotkey as sales_grant (index 0) WITH openrouter + deepline keys,
    # then atomically top it up via replaces_registration_id!
    initial_res = _research_enrollment(p, 0, 1, 40_000, with_deepline=True)
    assert p.rpc("register", *initial_res)["status"] == "enrolled"
    topped_res = _research_enrollment(
        p, 0, 1, 100_000, with_deepline=True, replaces_id=initial_res[0]
    )
    assert p.rpc("register", *topped_res) == {
        "status": "enrolled",
        "registration_id": topped_res[0],
    }

    assert _claim_research(p, "wrong-license", licensed_registration=sales_grant[0]) is None

    # Lease a research-* job and meter BOTH OpenRouter and Deepline charges at 1.50x!
    raw_token = "a" * 64
    token_hash = "sha256:" + digest(raw_token)
    res_job = _claim_research(p, "live-research-1", cost=5_000, token=token_hash, licensed_registration=topped_res[0])
    assert res_job is not None
    assert res_job["registration_id"] == topped_res[0]
    assert res_job["scenario_id"] == "research-enterprise-saas-01"
    assert res_job["deepline_key_id"] == topped_res[7].adapted["key_id"]
    assert res_job["reward_rate_bps"] == 15_000

    assert (
        p.rpc("credential", res_job["job_id"], token_hash, "openrouter")["ciphertext_b64"]
        == "lov1.fixture_or"
    )
    assert (
        p.rpc("credential", res_job["job_id"], token_hash, "deepline")["ciphertext_b64"]
        == "lov1.fixture_dl"
    )

    assert p.reserve(res_job, token_hash, "or-turn-1", 1_500, provider="openrouter") == "reserved"
    assert p.reserve(res_job, token_hash, "dl-exec-1", 2_000, provider="deepline") == "reserved"
    p.record(res_job, token_hash, "or-turn-1", 1_000, "gen-or-1")
    p.record(res_job, token_hash, "dl-exec-1", 600, "dl-job-1")
    # Ordinary service receipts alone cannot authorize a research reward.
    # The dedicated vault integration tests exercise signed end-to-end settlement.
    assert p.sql("SELECT public.collection_pool_target_v1(%s)", (res_job["job_id"],), owner=True) is None

    stmt = p.rpc("statement", topped_res[1], "live")
    active_res_stmt = next(
        e for e in stmt["enrollments"] if e["registration_id"] == topped_res[0]
    )
    assert active_res_stmt["task_scope"] == LIVE_RESEARCH_POOL_SCOPE
    assert active_res_stmt["spend_limit_microusd"] == 100_000
    assert active_res_stmt["available_microusd"] == 100_000 - 5_000  # full running lease remains held

    # Meanwhile sales_sandbox continues leasing P9-s1001 untouched with deepline_key_id = NULL!
    sales_job = claim(p, "sales-untouched", cost=1_000, models=(A,))
    assert sales_job is not None
    assert sales_job["registration_id"] == sales_grant[0]
    assert sales_job["deepline_key_id"] is None
    assert sales_job["reward_rate_bps"] == 15_000
