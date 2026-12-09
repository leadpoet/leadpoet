"""A Deepline-only independent evidence job is accepted, priced and paid to its Deepline payer.

Company evidence lookups run four fixed Deepline operations and never call a model. They reuse the
signed one-provider research grants and the ``research-*`` scenario pattern. These tests drive the real
claim, reservation, vault consume and receipt RPCs with no OpenRouter call at all.

Claim, reservation, vault consume, the verified bill, the target and the payee split already accepted
such a job. Only the funding guard (``collection_verify_funding_v1``, scripts/728) refused ``accepted``
without a paid OpenRouter call. Migration 900 relaxes it for ``research-evidence-<16 hex>`` pool jobs
paying from their own Deepline key, and nothing else.
"""

from contextlib import closing
from hashlib import sha256
from uuid import uuid4

import pytest

psycopg2 = pytest.importorskip("psycopg2")
from psycopg2.extras import Json  # noqa: E402

from lab_arena.collection_pool import (  # noqa: E402
    LIVE_RESEARCH_POOL_SCOPE,
    LIVE_RESEARCH_POOL_TERMS_HASH,
    POOL_PAYMENT_RULE,
    research_terms_by_rate,
)
from tests.lab_arena.collection_live_gtm_research_pg_test import (  # noqa: E402,F401 (pytest fixtures)
    SCRIPTS,
    apply,
    capacity,
    db,
    install_governor,
    migrate,
    pool,
)
from tests.lab_arena.collection_provider_credit_pg_test import proof  # noqa: E402
from tests.lab_arena.collection_v3_governor_pg_test import A, ROUTES  # noqa: E402

ONE_PROVIDER_TERMS = "sha256:9d6e2a8814e18514a78b1961ab6fa7de744b95f84f6e318a146cc06d8fd828fd"
PDL_FOUND, PREDICTLEADS = 100_000, 56_000  # 1 and 0.56 Deepline credits at $0.10 per credit
MIGRATION_900 = SCRIPTS / "900-accept-deepline-only-evidence-lookups.sql"
GUARD = "public.collection_verify_funding_v1()"
SEPARATE = {"_research_registration": None, "_research_payer_selection": "signed-provider-grants-v1"}


def digest(text):
    return sha256(text.encode()).hexdigest()


def research_chain(p):
    """The live research chain the licensed research flow test installs (its 1.50x branch)."""
    migrate(p)
    install_governor(p)
    for n in (774, 776, 777, 778, 779, 780, 782, 783, 786, 787, 788, 789, 790, 791, 792, 793, 794, 795,
              797, 798, 799, 800, *range(803, 823)):
        migration = next(SCRIPTS.glob(f"{n}-*.sql"))
        if n == 821:  # The online index runs under autocommit in production.
            with closing(p.driver.connect(**p.dsn)) as connection, connection.cursor() as cursor:
                connection.autocommit = True
                cursor.execute("SET ROLE rate_test_migrator")
                cursor.execute(migration.read_text())
        else:
            apply(p, migration)
    apply(p, next(SCRIPTS.glob("827-*.sql")))
    with closing(p.driver.connect(**p.dsn)) as connection, connection.cursor() as cursor:
        connection.autocommit = True
        cursor.execute("SET ROLE rate_test_migrator")
        cursor.execute(next(SCRIPTS.glob("833-*.sql")).read_text())
    for n in (823, 828, 830, 834, 835, 836, 837, 842, 845, 840, 896):
        apply(p, next(SCRIPTS.glob(f"{n}-*.sql")))
    p.activate()
    assert capacity(p)


def guard_authority(p):
    return p.sql("select to_jsonb(pr)-'prosrc' from pg_proc pr where oid=%s::regprocedure", (GUARD,), owner=True)


def install_900(p):
    before = guard_authority(p)
    apply(p, MIGRATION_900)
    once = p.sql("select pg_get_functiondef(%s::regprocedure)", (GUARD,), owner=True)
    apply(p, MIGRATION_900)  # A retried release changes nothing.
    assert p.sql("select pg_get_functiondef(%s::regprocedure)", (GUARD,), owner=True) == once
    assert guard_authority(p) == before
    assert "research-evidence-[a-f0-9]{16}" in once


def enroll(p, index, provider, terms=ONE_PROVIDER_TERMS):
    key, rid = str(uuid4()), str(uuid4())
    hotkey = "5" + ("ABCDEFGHJKLMNPQRSTUVWXYZ"[index] * 47)
    consent = dict(
        round_id="finney:71:locked-collection:live",
        hotkey=hotkey,
        scope="lab_arena.collection.register.v1",
        body=dict(
            task_scope=LIVE_RESEARCH_POOL_SCOPE,
            terms_sha256=terms,
            credentials_sha256="sha256:" + digest(provider + key),
            spend_limit_microusd=1_000_000,
            priority=1,
            funded_provider=provider,
        ),
    )
    sealed = dict(key_id=key, fingerprint="sha256:" + digest("fp:" + key), ciphertext_b64="lov1." + provider + key,
                  provider_credit=proof("wallet-" + key, 10_000_000))
    if provider == "openrouter":
        sealed["management_envelope"] = "lov1.management" + key
    args = (rid, hotkey, hotkey, "live", Json(consent), 1_000_000,
            Json(sealed) if provider == "openrouter" else None,
            Json(sealed) if provider == "deepline" else None)
    assert p.rpc("register", *args) == {"status": "enrolled", "registration_id": rid}
    return dict(rid=rid, hotkey=hotkey, key=key, envelope=sealed["ciphertext_b64"])


def lease(p, token, batch, scenarios, budget=400_000, epoch=201, terms=LIVE_RESEARCH_POOL_TERMS_HASH):
    return p.rpc("governed_claim", str(uuid4()), token, "pool-" + digest(batch), "live", p.harness,
                 Json(scenarios), Json([A] * len(scenarios)), Json({A: 0}), Json({A: budget}),
                 terms, "*", epoch, Json({A: ROUTES[A], **SEPARATE}))


def call(p, job, token, tool_payer, request, reserved, cost, provider_id, outcome="response"):
    """Reserve, vault-consume and settle one Deepline call with a vault-shaped signed receipt."""
    request_hash = digest("request:" + request)
    response_hash = digest("response:" + request)
    assert p.rpc("reserve_call", job["job_id"], token, request, "deepline", request_hash, reserved)["status"] == "reserved"
    boot = str(uuid4())
    authorized = p.rpc("consume_research_request", job["job_id"], token, request, boot, digest(tool_payer["envelope"]),
                       tool_payer["hotkey"], request_hash, None, job["batch_id"], job["scenario_id"], job["model"],
                       None, reserved)
    assert authorized == {"authorized": True, "request_hash": request_hash, "boot": boot}
    document = dict(boot_id=boot, standing_job=job["job_id"], standing_request=request, provider="deepline",
                    outcome=outcome, request_sha256=request_hash, deepline_request_id=provider_id)
    if outcome == "response":
        document.update(response_sha256=response_hash, response_status="200")
    receipt = dict(signature="ab" * 32, public_key="02" + "c" * 64, document=document)
    return p.rpc("record_vault_call", job["job_id"], token, request, response_hash, provider_id, cost, 200, Json(receipt))


def full_plan(p, job, token, tool_payer, pdl_cost, prefix):
    for step, cost in (("info", pdl_cost), ("news", PREDICTLEADS), ("jobs", PREDICTLEADS), ("tech", PREDICTLEADS)):
        reserved = PDL_FOUND if step == "info" else PREDICTLEADS
        assert call(p, job, token, tool_payer, f"evidence-{step}", reserved, cost, f"{prefix}-{step}")["status"] == "recorded"
    return pdl_cost + 3 * PREDICTLEADS


def finish(p, job, token, epoch=201):
    return p.rpc("finish", job["job_id"], token, "accepted",
                 Json(dict(payment_rule=POOL_PAYMENT_RULE, training_status="accepted")),
                 "sha256:" + digest(job["job_id"]), epoch)


def payees(p, job):
    return p.sql("select jsonb_object_agg(s.miner_hotkey,s.price_microusd) from collection_jobs j"
                 " cross join lateral collection_job_payees_v1(j) s where j.job_id=%s", (job["job_id"],), owner=True)


def test_deepline_only_evidence_job_pays_the_deepline_payer(pool):
    p = pool
    research_chain(p)
    assert research_terms_by_rate("openrouter")[15000][1] == ONE_PROVIDER_TERMS
    assert research_terms_by_rate("deepline")[15000][1] == ONE_PROVIDER_TERMS
    model_payer = enroll(p, 1, "openrouter")
    tool_payer = enroll(p, 2, "deepline")
    token = "sha256:" + digest("evidence-lease")
    scenarios = ["research-evidence-0123456789abcdef", "research-evidence-fedcba9876543210"]
    expected = {}
    for slot, pdl_cost in enumerate((PDL_FOUND, 0)):  # a found company, then a People Data Labs miss
        job = lease(p, token, "evidence-block", scenarios)
        assert job is not None and job["scenario_id"] == scenarios[slot]
        assert job["registration_id"] == model_payer["rid"] and job["miner_hotkey"] == model_payer["hotkey"]
        assert p.sql("select k.miner_hotkey from collection_keys k join collection_jobs j on k.key_id=j.deepline_key_id"
                     " where j.job_id=%s", (job["job_id"],), owner=True) == tool_payer["hotkey"]
        settled = full_plan(p, job, token, tool_payer, pdl_cost, f"dl-{slot}")
        target = -(-settled * job["reward_rate_bps"] // 10000)
        assert p.sql("select public.collection_pool_target_v1(%s)", (job["job_id"],), owner=True) == target
        if slot == 0:
            # Before 900 the guard (722, replaced in 728) requires one paid OpenRouter call.
            with pytest.raises(p.driver.Error, match="missing verified collection funding"):
                finish(p, job, token)
            install_900(p)
        assert finish(p, job, token)["status"] == "accepted"
        assert p.sql("select price_microusd from collection_jobs where job_id=%s", (job["job_id"],), owner=True) == target
        # The model payer funded nothing and receives nothing; the Deepline payer receives the whole target.
        assert payees(p, job) == {tool_payer["hotkey"]: target}
        assert p.sql("select count(*) from collection_calls where job_id=%s and provider='openrouter'",
                     (job["job_id"],), owner=True) == 0
        expected[slot] = target
    assert expected == {0: 402_000, 1: 252_000}
    quotes = p.rpc("reward_quotes", 202)
    assert quotes["job_count"] == 2
    assert quotes["quotes_microusd"] == {tool_payer["hotkey"]: 654_000}


def test_900_keeps_other_deepline_only_research_jobs_refused(pool):
    p = pool
    research_chain(p)
    install_900(p)
    enroll(p, 1, "openrouter")
    tool_payer = enroll(p, 2, "deepline")
    token = "sha256:" + digest("non-evidence")
    for scenario in ("research-acme", "research-evidence-ABCDEF0123456789", "research-evidence-0123"):
        job = lease(p, token, "non-evidence-" + scenario, [scenario], budget=300_000)
        assert job is not None
        full_plan(p, job, token, tool_payer, PDL_FOUND, "dl-" + scenario)
        # The verified bill alone would price it; the guard still demands a paid model call.
        assert p.sql("select public.collection_pool_target_v1(%s)", (job["job_id"],), owner=True) == 402_000
        with pytest.raises(p.driver.Error, match="missing verified collection funding"):
            finish(p, job, token)


def test_deepline_only_job_without_a_signed_response_receipt_is_not_paid(pool):
    p = pool
    research_chain(p)
    install_900(p)
    enroll(p, 1, "openrouter")
    tool_payer = enroll(p, 2, "deepline")
    token = "sha256:" + digest("evidence-unsigned")
    job = lease(p, token, "evidence-unsigned", ["research-evidence-" + "a" * 16])
    assert job is not None
    call(p, job, token, tool_payer, "evidence-info", PDL_FOUND, PDL_FOUND, "dl-signed")
    # A provider error is signed with a non-response outcome: it can never support a target.
    call(p, job, token, tool_payer, "evidence-news", PREDICTLEADS, PREDICTLEADS, "dl-error", outcome="tool_error")
    assert p.sql("select public.collection_pool_target_v1(%s)", (job["job_id"],), owner=True) is None


def test_vault_consume_binds_a_request_to_its_own_job_slot_and_batch(pool):
    """The vault gate passes the approving slot's scenario. A request approved for another slot is refused."""
    p = pool
    research_chain(p)
    install_900(p)
    enroll(p, 1, "openrouter")
    tool_payer = enroll(p, 2, "deepline")
    token = "sha256:" + digest("evidence-slots")
    scenarios = ["research-evidence-" + "1" * 16, "research-evidence-" + "2" * 16]
    job = lease(p, token, "evidence-slots", scenarios)
    assert job is not None
    other = scenarios[1] if job["scenario_id"] == scenarios[0] else scenarios[0]
    request_hash = digest("request:evidence-info")
    assert p.rpc("reserve_call", job["job_id"], token, "evidence-info", "deepline", request_hash, PDL_FOUND)["status"] == "reserved"

    def consume(scenario, batch=job["batch_id"]):
        return p.rpc("consume_research_request", job["job_id"], token, "evidence-info", str(uuid4()),
                     digest(tool_payer["envelope"]), tool_payer["hotkey"], request_hash, None, batch, scenario,
                     job["model"], None, PDL_FOUND)

    assert (consume(other) or {}).get("authorized") is not True
    assert (consume(job["scenario_id"], "pool-" + digest("another-block")) or {}).get("authorized") is not True
    assert consume(job["scenario_id"])["authorized"] is True
