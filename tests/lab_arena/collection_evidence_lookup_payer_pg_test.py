"""A Deepline-only independent research job is accepted, priced and paid to its Deepline payer.

Company evidence lookups run four fixed Deepline operations and never call a model. They reuse the
signed one-provider research grants and the ``research-*`` scenario pattern. This test drives the real
claim, reservation, vault consume and receipt RPCs with no OpenRouter call at all.

Finding: claim, reservation, vault consume, the verified bill, the target and the payee split already
accept such a job, but the funding guard refuses ``accepted`` without one paid OpenRouter call
(``collection_verify_funding_v1``, scripts/728). The test pins that refusal and then checks the rest under
the smallest guard change, applied to this disposable database only.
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


def enroll(p, index, provider):
    key, rid = str(uuid4()), str(uuid4())
    hotkey = "5" + ("ABCDEFGHJKLMNPQRSTUVWXYZ"[index] * 47)
    consent = dict(
        round_id="finney:71:locked-collection:live",
        hotkey=hotkey,
        scope="lab_arena.collection.register.v1",
        body=dict(
            task_scope=LIVE_RESEARCH_POOL_SCOPE,
            terms_sha256=ONE_PROVIDER_TERMS,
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


GUARD_BEFORE = "WHERE c.job_id=NEW.job_id AND c.provider='openrouter' AND r.http_status=200 AND r.cost_microusd>0)"
GUARD_AFTER = ("WHERE c.job_id=NEW.job_id AND (c.provider='openrouter' OR (c.provider='deepline'"
               " AND c.key_id=NEW.deepline_key_id AND NEW.batch_id ~ '^pool-[a-f0-9]{64}$'"
               " AND NEW.scenario_id ~ '^research-evidence-[a-f0-9]{16}$')) AND r.http_status=200 AND r.cost_microusd>0)")


def proposed_guard(p):
    """Disposable database only: the smallest guard change a Deepline-only evidence job would need."""
    with closing(p.driver.connect(**p.dsn)) as connection, connection, connection.cursor() as cursor:
        cursor.execute("SET ROLE rate_test_migrator")
        cursor.execute("SELECT pg_get_functiondef('public.collection_verify_funding_v1()'::regprocedure)")
        source = cursor.fetchone()[0]
        assert source.count(GUARD_BEFORE) == 1
        cursor.execute(source.replace(GUARD_BEFORE, GUARD_AFTER))


def call(p, job, token, tool_payer, request, reserved, cost, provider_id):
    """Reserve, vault-consume and settle one Deepline call with a vault-shaped signed receipt."""
    request_hash = digest("request:" + request)
    response_hash = digest("response:" + request)
    assert p.rpc("reserve_call", job["job_id"], token, request, "deepline", request_hash, reserved)["status"] == "reserved"
    boot = str(uuid4())
    authorized = p.rpc("consume_research_request", job["job_id"], token, request, boot, digest(tool_payer["envelope"]),
                       tool_payer["hotkey"], request_hash, None, job["batch_id"], job["scenario_id"], job["model"],
                       None, reserved)
    assert authorized == {"authorized": True, "request_hash": request_hash, "boot": boot}
    receipt = dict(signature="ab" * 32, public_key="02" + "c" * 64, document=dict(
        boot_id=boot, standing_job=job["job_id"], standing_request=request, provider="deepline", outcome="response",
        request_sha256=request_hash, response_sha256=response_hash, response_status="200",
        deepline_request_id=provider_id))
    assert p.rpc("record_vault_call", job["job_id"], token, request, response_hash, provider_id, cost, 200,
                 Json(receipt))["status"] == "recorded"


def test_deepline_only_independent_research_job_pays_the_deepline_payer(pool):
    p = pool
    research_chain(p)
    assert research_terms_by_rate("openrouter")[15000][1] == ONE_PROVIDER_TERMS
    assert research_terms_by_rate("deepline")[15000][1] == ONE_PROVIDER_TERMS
    model_payer = enroll(p, 1, "openrouter")
    tool_payer = enroll(p, 2, "deepline")
    token = "sha256:" + digest("evidence-lease")
    scenarios = ["research-evidence-" + "0123456789abcdef", "research-evidence-" + "fedcba9876543210"]
    budget = 400_000

    def lease():
        return p.rpc("governed_claim", str(uuid4()), token, "pool-" + digest("evidence-block"), "live", p.harness,
                     Json(scenarios), Json([A, A]), Json({A: 0}), Json({A: budget}), LIVE_RESEARCH_POOL_TERMS_HASH,
                     "*", 201, Json({A: ROUTES[A], "_research_registration": None,
                                     "_research_payer_selection": "signed-provider-grants-v1"}))

    expected = {}
    for slot, pdl_cost in enumerate((PDL_FOUND, 0)):  # a found company, then a People Data Labs miss
        job = lease()
        assert job is not None and job["scenario_id"] == scenarios[slot]
        assert job["registration_id"] == model_payer["rid"] and job["miner_hotkey"] == model_payer["hotkey"]
        assert p.sql("select k.miner_hotkey from collection_keys k join collection_jobs j on k.key_id=j.deepline_key_id"
                     " where j.job_id=%s", (job["job_id"],), owner=True) == tool_payer["hotkey"]
        for step, cost in (("info", pdl_cost), ("news", PREDICTLEADS), ("jobs", PREDICTLEADS), ("tech", PREDICTLEADS)):
            reserved = PDL_FOUND if step == "info" else PREDICTLEADS
            call(p, job, token, tool_payer, f"evidence-{step}", reserved, cost, f"dl-{slot}-{step}")
        settled = pdl_cost + 3 * PREDICTLEADS
        target = -(-settled * job["reward_rate_bps"] // 10000)
        assert p.sql("select public.collection_pool_target_v1(%s)", (job["job_id"],), owner=True) == target

        def finish():
            return p.rpc("finish", job["job_id"], token, "accepted",
                         Json(dict(payment_rule=POOL_PAYMENT_RULE, training_status="accepted")),
                         "sha256:" + digest(job["job_id"]), 201)

        if slot == 0:
            # The deployed guard (722, replaced in 728) still requires one paid OpenRouter call.
            with pytest.raises(p.driver.Error, match="missing verified collection funding"):
                finish()
            proposed_guard(p)
        assert finish()["status"] == "accepted"
        assert p.sql("select price_microusd from collection_jobs where job_id=%s", (job["job_id"],), owner=True) == target
        payees = p.sql("select jsonb_object_agg(s.miner_hotkey,s.price_microusd) from collection_jobs j"
                       " cross join lateral collection_job_payees_v1(j) s where j.job_id=%s", (job["job_id"],), owner=True)
        # The model payer funded nothing and receives nothing; the Deepline payer receives the whole target.
        assert payees == {tool_payer["hotkey"]: target}
        assert p.sql("select count(*) from collection_calls where job_id=%s and provider='openrouter'",
                     (job["job_id"],), owner=True) == 0
        expected[slot] = target
    assert expected == {0: 402_000, 1: 252_000}
    quotes = p.rpc("reward_quotes", 202)
    assert quotes["job_count"] == 2
    assert quotes["quotes_microusd"] == {tool_payer["hotkey"]: 654_000}


def test_deepline_only_job_without_a_signed_response_receipt_is_not_paid(pool):
    p = pool
    research_chain(p)
    enroll(p, 1, "openrouter")
    tool_payer = enroll(p, 2, "deepline")
    token = "sha256:" + digest("evidence-unsigned")
    job = p.rpc("governed_claim", str(uuid4()), token, "pool-" + digest("evidence-unsigned"), "live", p.harness,
                Json(["research-evidence-" + "a" * 16]), Json([A]), Json({A: 0}), Json({A: 400_000}),
                LIVE_RESEARCH_POOL_TERMS_HASH, "*", 201,
                Json({A: ROUTES[A], "_research_registration": None,
                      "_research_payer_selection": "signed-provider-grants-v1"}))
    assert job is not None
    call(p, job, token, tool_payer, "evidence-info", PDL_FOUND, PDL_FOUND, "dl-signed")
    # A provider error is signed with a non-response outcome: it can never support a target.
    request_hash = digest("request:evidence-news")
    assert p.rpc("reserve_call", job["job_id"], token, "evidence-news", "deepline", request_hash, PREDICTLEADS)["status"] == "reserved"
    boot = str(uuid4())
    assert p.rpc("consume_research_request", job["job_id"], token, "evidence-news", boot, digest(tool_payer["envelope"]),
                 tool_payer["hotkey"], request_hash, None, job["batch_id"], job["scenario_id"], job["model"], None,
                 PREDICTLEADS)["authorized"]
    receipt = dict(signature="ab" * 32, public_key="02" + "c" * 64, document=dict(
        boot_id=boot, standing_job=job["job_id"], standing_request="evidence-news", provider="deepline",
        outcome="tool_error", request_sha256=request_hash, deepline_request_id="dl-error"))
    p.rpc("record_vault_call", job["job_id"], token, "evidence-news", digest("error"), "dl-error", PREDICTLEADS, 200,
          Json(receipt))
    assert p.sql("select public.collection_pool_target_v1(%s)", (job["job_id"],), owner=True) is None
