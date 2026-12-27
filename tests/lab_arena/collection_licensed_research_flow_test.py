"""Offline provider fixtures with genuine miner signatures, TLS vault, governed SQL and native research grading."""

from contextlib import contextmanager
from io import BytesIO
import hashlib
import json
from types import SimpleNamespace
from uuid import UUID
from zipfile import ZipFile

from bittensor_wallet import Keypair
import pytest
from fastapi.testclient import TestClient

from lab_arena import (
    broker,
    chain,
    collection_intake as intake,
    collection_judge as judge,
    collection_vault,
    contracts,
    output,
    store,
)
from lab_arena.api import create_app
from lab_arena.collection_broker import VERSIONS
from lab_arena.collection_governor import GovernedIntake
from lab_arena.collection_journal import WorkflowJournal
from lab_arena.collection_pool import (
    LIVE_RESEARCH_POOL_SCOPE,
    LIVE_RESEARCH_POOL_TERMS_HASH,
    POOL_PAYMENT_RULE,
)
from lab_arena.collection_research import FrozenResearchCases, RemoteResearch, receive, send
from lab_arena.collection_research_capture import ResearchGrant, REQUIRED_APPROVALS
from lab_arena.collection_research_pool import (
    SCHEMA,
    export_research_pack,
    load_research_pack,
    run_research_pack,
    training_status,
)
from lab_arena.lead_orders.vault_client import VaultClient
from lab_arena.service import ArenaService, LocalObjectStore
from lead_order_vault import envelope, trust
from lead_order_vault.vault import make_handler, UpstreamResponse
from scripts.run_locked_collection import main as run_main
from tests.lab_arena.collection_judge_test import PROMPT
from tests.lab_arena.collection_live_gtm_research_pg_test import (
    apply,
    db,
    pool,
    migrate,
    install_governor,
    capacity,
    SCRIPTS,
)
from tests.lab_arena import collection_research_grading_test as grading_fixture
from tests.lab_arena.collection_research_evidence_test import case as fresh_case
from tests.lab_arena.collection_research_test import params as response_request
from tests.lead_order_vault.vault_test import (
    _base,
    WORKSPACE,
    _openrouter_provider,
    _serving,
    _tls_vault,
    TOKEN,
    _boot_deployment,
    OPENROUTER_KEY,
    MANAGEMENT_KEY,
)
from lab_arena import public_pages

MODEL = "qwen/qwen3.8-27b"
SID = "research-acme"
DL = "dl_" + "z" * 40


def pack(registration):
    return {
        "schema": SCHEMA,
        "mode": "live",
        "task_scope": LIVE_RESEARCH_POOL_SCOPE,
        "payment_rule": POOL_PAYMENT_RULE,
        "terms_sha256": LIVE_RESEARCH_POOL_TERMS_HASH,
        "registration_id": registration,
        "seed": "fixture",
        "research_index_sha256": judge.digest({SID: {}}),
        "scenario_id": SID,
        "model": MODEL,
        "budget_microusd": 10000,
    }


def _key_room_822():
    """Migration 822's collection_research_key_room_v1 body, run inline as the reference."""
    text = next(SCRIPTS.glob("822-*.sql")).read_text()
    head = text.index("CREATE OR REPLACE FUNCTION public.collection_research_key_room_v1(p_key uuid,p_job uuid)")
    start = text.index("$$", head) + 2
    body = text[start:text.index("$$", start)].strip().rstrip(";")
    assert "%" not in body
    return body.replace("p_key", "%(key)s").replace("p_job", "%(job)s")


def assert_key_rooms_match_822(p):
    """Migration 896 only re-plans the usage scan: every key keeps its 822 room, with and without each running job."""
    original = _key_room_822()
    with p.driver.connect(**p.dsn) as conn, conn.cursor() as cur:
        cur.execute("SET LOCAL ROLE lab_arena_owner")
        cur.execute("SELECT prosrc FROM pg_proc WHERE oid='public.collection_research_key_room_v1(uuid,uuid)'::regprocedure")
        assert "collection_calls c WHERE c.key_id=old.key_id OFFSET 0" in cur.fetchone()[0]
        cur.execute("SELECT key_id FROM public.collection_keys ORDER BY key_id")
        keys = [row[0] for row in cur.fetchall()]
        cur.execute("SELECT job_id FROM public.collection_jobs WHERE status='running' ORDER BY job_id")
        jobs = [None, *(row[0] for row in cur.fetchall())]
        rooms = []
        for key in keys:
            for job in jobs:
                cur.execute("SELECT public.collection_research_key_room_v1(%s,%s)", (key, job))
                current = cur.fetchone()[0]
                cur.execute(original, {"key": key, "job": job})
                row = cur.fetchone()
                assert current == (row[0] if row else None), (key, job)
                rooms.append(current)
    return rooms


def test_licensed_manifest_preflight(tmp_path, monkeypatch, capsys):
    from contextlib import nullcontext
    from scripts import run_locked_collection as command

    raw = pack("11111111-1111-4111-8111-111111111111")
    spec = load_research_pack(raw, PROMPT)
    batch = tmp_path / "batch"
    batch.write_text(json.dumps(raw))
    prompt = tmp_path / "prompt"
    prompt.write_text(json.dumps(PROMPT))
    index = tmp_path / "index"
    index.write_text(json.dumps({SID: {}}))
    monkeypatch.setattr(command, "workflow_sources", lambda *args, **kw: nullcontext((None, None)))
    assert (
        run_main(
            [
                "--preflight",
                "--batch",
                str(batch),
                "--prompt",
                str(prompt),
                "--research-case-index",
                str(index),
                "--champion-repo",
                str(tmp_path),
                "--poet-repo",
                str(tmp_path),
            ]
        )
        == 0
    )
    assert json.loads(capsys.readouterr().out)["batch"] == spec.batch_id
    with pytest.raises(ValueError, match="invalid standing research"):
        load_research_pack(dict(raw, task_scope="sales_sandbox"), PROMPT)


def test_public_profile_requires_tariff_and_distinct_source_pin():
    from lab_arena.collection_research_capture import INDEPENDENT_PAYERS
    from lab_arena.collection_workflow import PUBLIC_COMPANY_AGENT_REV
    from lead_order_vault.standing_credit import PLAIN_HTML_TARIFF

    raw = dict(pack(None), payer_selection=INDEPENDENT_PAYERS, required_research_tariff=PLAIN_HTML_TARIFF)
    updated = dict(raw, agent_revision=PUBLIC_COMPANY_AGENT_REV)
    assert load_research_pack(raw, PROMPT).batch_id != load_research_pack(updated, PROMPT).batch_id
    for invalid in (dict(updated, agent_revision="a" * 40),
                    {k: v for k, v in updated.items() if k != "required_research_tariff"}):
        with pytest.raises(ValueError):
            load_research_pack(invalid, PROMPT)


def test_public_html_requires_the_exact_managed_payg_price():
    from lead_order_vault import standing_credit

    plan = {"plan": {"sku": "payg-v1"}}
    pricing = {"summary": "Base scrape is $0.002 per page.", "unit": "call", "currency": "USD",
               "creditsPerUnit": None, "usdPerUnit": None}
    tool = {"toolId": "firecrawl_scrape", "provider": "firecrawl", "callable": True,
            "deprecated": False, "billingSource": "managed_by_deepline", "credentialSource": "managed",
            "cost": {"pricingModel": "fixed", "billingMode": "post_deduct"}, "pricing": pricing}

    def price(entry=tool, payer=plan):
        return standing_credit.authenticated_plain_html_tariff({"data": {"tool": entry}}, payer)

    expected = {standing_credit.PLAIN_HTML_TARIFF: 2000}
    assert price() == expected
    assert price(dict(tool, pricing=dict(pricing, summary="Base scrape is 0.02 Deepline credits per page."))) == expected
    for summary in ("Base scrape is $0.02 per page.", "Base scrape is about $0.002 per page."):
        assert price(dict(tool, pricing=dict(pricing, summary=summary))) is None
    assert price(dict(tool, pricing=dict(pricing, currency="EUR"))) is None
    assert price(dict(tool, credentialSource="byok")) is None
    assert price(payer={"plan": {"sku": "custom"}}) is None


def test_viewer_coverage_and_partial_runs_do_not_become_native_labels():
    base = dict.fromkeys(
        (
            "answered",
            "shape",
            "privacy",
            "training_split",
            "complete_authorized_research_capture",
            "native_coverage",
            "distinct_companies",
            "nonempty_output",
            "native_qualified",
        ),
        True,
    )
    assert training_status(base) == "accepted"
    assert training_status(dict(base, native_qualified=False)) == "code_rejected"
    assert training_status(dict(base, native_coverage=False, source_coverage=True)) is None
    for field in ("answered", "privacy", "training_split", "complete_authorized_research_capture", "shape"):
        assert training_status(dict(base, **{field: False})) is None


def _assert_atomic_cutover_rechecks_credit(p, activation, reserve_key, *, expire):
    """A balance update arriving after a good preview must stop actual activation."""
    from concurrent.futures import ThreadPoolExecutor
    import time

    with ThreadPoolExecutor(max_workers=1) as workers, p.driver.connect(**p.dsn) as changing:
        with changing.cursor() as cur:
            cur.execute("SELECT pg_backend_pid()")
            pid=cur.fetchone()[0]
            if expire:
                cur.execute(
                    "UPDATE collection_provider_credit SET observed_at=clock_timestamp()-interval '14 minutes 57 seconds' "
                    "WHERE key_id=%s RETURNING observed_at+interval '15 minutes'", (reserve_key,)
                )
                expires_at, = cur.fetchone()
            else:
                cur.execute("UPDATE collection_provider_credit SET key_room=0 WHERE key_id=%s", (reserve_key,))
        work=workers.submit(apply,p,activation)
        with p.driver.connect(**p.dsn) as observer, observer.cursor() as c:
            observer.autocommit=True
            until=time.monotonic()+4
            while time.monotonic()<until:
                # The observer transaction can predate the new activation backend.
                c.execute("SELECT pg_stat_clear_snapshot()")
                c.execute("SELECT query_start FROM pg_stat_activity WHERE %s=ANY(pg_blocking_pids(pid))", (pid,))
                blocked = c.fetchone()
                if blocked:
                    break
                time.sleep(.02)
            else:
                pytest.fail("activation did not wait for a concurrent balance change")
            if expire:
                # Prove the credit was fresh at admission and expired under the
                # lock. Elapsed time in Python cannot establish PostgreSQL time.
                assert blocked[0] < expires_at
                until = time.monotonic() + 10
                while time.monotonic() < until:
                    c.execute("SELECT clock_timestamp() >= %s", (expires_at,))
                    if c.fetchone()[0]:
                        break
                    time.sleep(.05)
                else:
                    pytest.fail("provider credit did not expire while activation was blocked")
        changing.commit()
        with pytest.raises(Exception,match="usable 700, required 1000"):
            work.result(timeout=8)
    p.sql("UPDATE collection_provider_credit SET observed_at=clock_timestamp(),key_room=NULL WHERE key_id=%s",(reserve_key,),owner=True)


def _assert_private_originals(p, objects, batch, job_id, identity, expected):
    """Check the raw POSTs against independent reservations, ledger hashes and vault signatures."""
    journal = WorkflowJournal(objects, batch, job_id)
    originals = p.sql("""
        SELECT jsonb_agg(jsonb_build_array(c.request_id,c.request_hash,c.provider,r.response_hash,d.receipt))
        FROM public.collection_calls c
        JOIN public.collection_call_receipts r USING(job_id,request_id)
        JOIN public.collection_vault_dispatches d USING(job_id,request_id)
        WHERE c.job_id=%s AND c.request_id LIKE 'generate-research-%%' AND r.http_status=200
    """, (job_id,), owner=True)
    assert originals
    if expected:
        assert sorted(row[2] for row in originals) == ["deepline", "openrouter", "openrouter"]
    for request_id, request_hash, provider, response_hash, receipt in originals:
        original = journal.read_research_response(request_id, request_hash)
        assert original["vault_receipt"] == receipt
        signed = trust.verify_signed(identity, receipt)
        assert signed["request_sha256"] == request_hash
        assert signed["response_sha256"] == original["response_sha256"] == response_hash
        assert original["provider"] == provider and original["verified"] is False


@pytest.mark.parametrize("rate", [13000, 15000])
@pytest.mark.parametrize("enforcing", [False, True], ids=["notice", "enforcing"])
@pytest.mark.parametrize(("independent","public_html"), [(False, False), (True, False), (True, True)])
def test_signed_research_run_both_apis_native_labels_and_private_export(pool, tmp_path, monkeypatch, enforcing, independent, public_html, rate):
    p = pool
    migrate(p)
    install_governor(p)
    for n in (
        774,
        776,
        777,
        778,
        779,
        780,
        782,
        783,
        786,
        787,
        788,
        789,
        790,
        791,
        792,
        793,
        794,
        795,
        797,
        798,
        799, 800, *range(803, 823),
    ):
        migration = next(SCRIPTS.glob(f"{n}-*.sql"))
        if n == 821:  # The online index uses PostgreSQL autocommit in production.
            from contextlib import closing
            with closing(p.driver.connect(**p.dsn)) as connection, connection.cursor() as cursor:
                connection.autocommit = True
                cursor.execute("SET ROLE rate_test_migrator")
                cursor.execute(migration.read_text())
        else:
            apply(p, migration)
    apply(p, next(SCRIPTS.glob("822-*.sql")))  # An idempotent release may be retried.
    apply(p, next(SCRIPTS.glob("827-*.sql")))
    apply(p, next(SCRIPTS.glob("827-*.sql")))
    with closing(p.driver.connect(**p.dsn)) as connection, connection.cursor() as cursor:
        connection.autocommit = True
        cursor.execute("SET ROLE rate_test_migrator")
        cursor.execute(next(SCRIPTS.glob("833-*.sql")).read_text())
    for n in (823, 828, 830):
        apply(p, next(SCRIPTS.glob(f"{n}-*.sql")))
    apply(p, next(SCRIPTS.glob("834-*.sql")))
    apply(p, next(SCRIPTS.glob("835-*.sql")))
    apply(p, next(SCRIPTS.glob("835-*.sql")))
    for n in (836, 837, 842, 845):
        apply(p, next(SCRIPTS.glob(f"{n}-*.sql")))
    apply(p, next(SCRIPTS.glob("840-*.sql")))
    apply(p, next(SCRIPTS.glob("840-*.sql")))  # The projection is safe to install twice.
    apply(p, next(SCRIPTS.glob("896-*.sql")))
    apply(p, next(SCRIPTS.glob("896-*.sql")))  # The re-planned key room is safe to install twice.
    apply(p, next(SCRIPTS.glob("932-*.sql")))
    p.activate()
    active_epoch = 205 if rate==13000 else 201
    if rate == 15000:
        assert capacity(p)
    if rate == 13000:
        from psycopg2.extras import Json
        from tests.lab_arena.collection_provider_credit_pg_test import proof
        from lab_arena.collection_pool import POOL_TERMS_BY_RATE
        def sandbox(n, terms, *, priority=1, wallet=None, room=1_000_000):
            record = list(p.enrollment(n, priority, 1_000_000, alter={"terms_sha256":POOL_TERMS_BY_RATE[terms][1]}))
            record[6] = Json(dict(record[6].adapted,provider_credit=proof(wallet or ("real-" + str(n)),room)))
            assert p.rpc("register",*record)["status"]=="enrolled"
            return record
        from tests.lab_arena.collection_v3_governor_pg_test import claim, A
        from tests.lab_arena.collection_standing_pool_pg_test import digest
        token = "sha256:"+digest("old-rate-lease")
        old = sandbox(11,15000)
        from tests.lab_arena.collection_bounded_invoice_reads_pg_test import install_index
        from tests.lab_arena.collection_logging_forfeit817_postgres_test import _sign as publish_epoch
        apply(p,next(SCRIPTS.glob("824-*.sql")));install_index(p)
        for n in (829,831,856):
            apply(p,next(SCRIPTS.glob(f"{n}-*.sql")))
        for epoch in (201,202,203):
            assert capacity(p,epoch=epoch)
            example = claim(p,"verified-history-"+str(epoch),cost=2000,models=(A,)*2,token=token,epoch=epoch)
            assert example and p.reserve(example,token,"paid",1000)=="reserved"
            p.record(example,token,"paid",1000,"gen-history-"+str(epoch))
            assert p.finish(example,token,passed=False,epoch=epoch)["status"]=="accepted"
            publish_epoch((p.driver,p.dsn),epoch+1,(epoch+1)*360)
        assert capacity(p,epoch=active_epoch)
        assigned = claim(p,"legacy-finishes-later",cost=200,models=(A,)*2,token=token,epoch=active_epoch)
        assert assigned["registration_id"]==old[0] and assigned["reward_rate_bps"]==15000
        prepare = next(SCRIPTS.glob("859-*.sql")); activate = next(SCRIPTS.glob("860-*.sql"))
        apply(p,prepare);apply(p,prepare)
        with pytest.raises(Exception,match="insufficient 13000 full-epoch funding"):
            apply(p,activate)
        new = sandbox(12,13000,wallet="shared",room=700)
        shared = sandbox(13,13000,priority=0,wallet="shared",room=700)
        # A real funded signer still needs a currently approved draw to support.
        with pytest.raises(Exception,match="insufficient 13000 full-epoch funding"):
            apply(p,activate)
        p.sql("INSERT INTO public.collection_selected_slots(batch_id,slot,work_rank,draw_cap) VALUES(%s,1,0,200)",
              (assigned["batch_id"],),owner=True)
        # $700 micro-USD in one billed wallet cannot cover a $1,000-micro epoch twice.
        with pytest.raises(Exception,match="usable 700, required 1000"):
            apply(p,activate)
        reserve = sandbox(14,13000,priority=0,wallet="independent",room=400)
        readiness = activate.read_text().split("CREATE TEMP VIEW rate_cutover_readiness AS\n",1)[1].split(";",1)[0]
        values = p.sql("SELECT to_jsonb(checked) FROM (" + readiness.replace("%","%%") + ") checked",owner=True)
        assert (values["source_epochs"],values["required_microusd"])==([201,202,203],1000)
        assert (values["provider_wallets"], values["usable_microusd"], values["normal_microusd"],
                values["reserve_marginal_microusd"], values["cheapest_draw_microusd"]) == (2,1100,700,400,200)
        if not independent and not enforcing:
            for expire in (False, True):
                _assert_atomic_cutover_rechecks_credit(p,activate,reserve[6].adapted["key_id"],expire=expire)
        apply(p,activate);apply(p,activate)
        apply(p,prepare)  # A delayed prepare receipt must never reopen an old-rate grant.
        p.sql("DELETE FROM public.collection_selected_slots WHERE batch_id=%s",(assigned["batch_id"],),owner=True)
        after = claim(p,"new-assignment",cost=200,models=(A,),token=token,epoch=active_epoch)
        assert after["registration_id"]==new[0] and after["reward_rate_bps"]==13000
        for job, target in ((assigned,152),(after,132)):
            assert p.reserve(job,token,"gen",200)=="reserved"
            p.record(job,token,"gen",101,"gen-"+job["job_id"])
            assert p.finish(job,token,passed=False,epoch=active_epoch)["status"]=="accepted"
            assert p.rpc("batch_jobs",job["batch_id"])[0]["price_microusd"]== target
        for enrolled in (new,shared,reserve):
            assert p.rpc("revoke",enrolled[0],enrolled[1],"live")["status"] == "revoked"
        assert claim(p,"no-fallback-to-stale-signer",cost=1000,models=(A,),token=token,epoch=active_epoch) is None
        assert p.sql("select revoked_at is null from public.collection_registrations where registration_id=%s",(old[0],),owner=True)


    def connect():
        conn = p.driver.connect(**p.dsn)
        conn.autocommit = True
        return conn

    # Set the cutoff on this test's disposable database only. API callers cannot set it.
    from contextlib import closing
    cutoff = "2001-01-01T00:00:00Z" if enforcing else "2100-01-01T00:00:00Z"
    with closing(connect()) as conn, conn.cursor() as cur:
        cur.execute("CREATE OR REPLACE FUNCTION public.collection_logging_enforce_from_v1()"
                    " RETURNS timestamptz LANGUAGE sql STABLE SET search_path=pg_catalog"
                    " AS %s", ("SELECT '" + cutoff + "'::timestamptz",))
        # A failure in the unrelated Sales Sandbox balance reader must not block a
        # signed research grant. Research wallet and epoch reads still run normally.
        cur.execute("""
            CREATE OR REPLACE FUNCTION public.collection_funding_limits_v1(p_priority integer DEFAULT NULL)
            RETURNS TABLE(all_grants bigint, normal_grants bigint)
            LANGUAGE plpgsql STABLE SECURITY DEFINER SET search_path=pg_catalog AS $$
            BEGIN RAISE EXCEPTION 'unexpected Sales Sandbox funding read'; END $$
        """)

    database = store.PsycopgTransport(connect, role="lab_arena_service")
    intake.register_signatures()
    # A waiting research claim reads the claim's own room expression, only for the current epoch.
    from lab_arena.collection_research_pool import research_room
    with closing(p.driver.connect(**p.dsn)) as connection, connection.cursor() as cursor:
        cursor.execute(
            "SELECT trunc(greatest(0, target_limit_microusd - public.collection_epoch_liability_v1(%s))"
            "::numeric * 10000 / 13000)::bigint FROM public.collection_epoch_capacity WHERE epoch = %s",
            (active_epoch, active_epoch))
        expected, = cursor.fetchone()
    assert expected > 0 and research_room(database, active_epoch) == expected
    assert research_room(database, active_epoch - 1) is None
    monkeypatch.setattr(chain, "verify_hotkey_signature", chain.wallet_signature_verifier)
    miner = Keypair.create_from_uri("//LicensedResearchFixture")
    keys = {
        "openrouter_api_key": OPENROUTER_KEY,
        "openrouter_management_key": MANAGEMENT_KEY,
        "deepline_api_key": DL,
    }
    from lab_arena.collection_pool import research_terms_by_rate, PUBLIC_SCRAPE_SCOPE
    joint_terms = research_terms_by_rate()[rate][1]
    model_terms = research_terms_by_rate("openrouter")[rate][1]
    from lead_order_vault import standing_credit
    tool_terms = research_terms_by_rate("deepline", PUBLIC_SCRAPE_SCOPE if public_html else None)[rate][1]
    profile = {"source_profile": PUBLIC_SCRAPE_SCOPE} if public_html else {}
    tool_miner = Keypair.create_from_uri("//LicensedDeeplineFixture")
    tool_keys = {"deepline_api_key": DL}
    reserve_model = Keypair.create_from_uri("//ReserveModelFixture")
    normal_tool = Keypair.create_from_uri("//NormalToolFixture")
    extra_model_key = "sk-or-v1-" + "7"*64
    extra_tool_key = "dl_" + "7"*40
    shared_tool_key = "dl_" + "6"*40
    # Only these test upstreams change. The entire admission, credit refresh,
    # funding governor, authenticated requests, SQL, grade and export are real.
    model_key_funds = {OPENROUTER_KEY: 0.8, extra_model_key: 0.9}
    tool_wallet_funds = {DL: 4641.651, extra_tool_key: 0.15}
    selected_model_key, selected_tool_key = OPENROUTER_KEY, DL
    if independent:
        keys.pop("deepline_api_key")
    signed = contracts.build_signed_request(
        scope=intake.SCOPE["register"],
        round_id=intake.scope_id("live"),
        hotkey=miner.ss58_address,
        timestamp=1,
        body={
            "task_scope": LIVE_RESEARCH_POOL_SCOPE,
            "spend_limit_microusd": 100000,
            "priority": 1,
            "terms_sha256": model_terms if independent else joint_terms,
            **({"funded_provider": "openrouter"} if independent else {}),
            "credentials_sha256": contracts.document_hash(keys),
        },
        sign_message=lambda m: miner.sign(m.encode()).hex(),
    )
    rid = str(UUID(signed["request_id"]))
    service = object.__new__(ArenaService)
    service._store = SimpleNamespace(_transport=database)
    gateway = TestClient(create_app(service))
    monkeypatch.setenv("LEAD_ORDER_VAULT_CALLER_TOKEN", TOKEN)
    monkeypatch.setenv("LAB_ARENA_STANDING_VAULT", "1")
    _base(monkeypatch)
    price = dict.fromkeys(broker.PRICED_COMPONENTS, "0")
    price.update(prompt="0.000001", completion="0.000001")
    monkeypatch.setattr(collection_vault, "route_prices", lambda *args, **kwargs: price)
    upstream_auth = _openrouter_provider(
        current={
            "data": {
                "organization_id": None,
                "creator_user_id": "local-authority",
                "is_management_key": False,
                "limit_remaining": 0.8,
                "workspace_id": WORKSPACE,
            }
        }
    )
    upstream_auth.responses["/api/v1/credits"] = UpstreamResponse(
        200, [], b'{"data":{"total_credits":2.5,"total_usage":1}}'
    )
    from tests.lab_arena.test_deepline_catalog import frozen, row

    tool_call = {"tool": "exa_search", "payload": {"query": "fictional account"}}
    catalog = frozen(
        row(
            "exa_search",
            provider="exa",
            pricing={"unit": "call", "usdPerUnit": 0.001, "creditsPerUnit": 0.01, "currency": "USD"},
        )
    )
    if public_html:
        page = "https://acme.com/public-filing.htm"
        tool_call = {"tool":"firecrawl_scrape","payload":{"url":page,"onlyMainContent":True,
                     "formats":["markdown"],"proxy":"basic","parsers":[]}}
        schema = {"type":"object","properties":{"url":{"type":"string"},"onlyMainContent":{"type":"boolean"},
                  "formats":{"type":"array","items":{"type":"string"}},"parsers":{"type":"array","items":{"type":"string"}},
                  "proxy":{"type":"string"}}}
        summary = "Base scrape is $0.002 per page." if rate == 13000 else standing_credit.FIRECRAWL_BASE_SUMMARY
        plain_price = {"unit":"call","currency":"USD","summary":summary}
        catalog = frozen(row("firecrawl_scrape",provider="firecrawl",inputSchema=schema,pricing=plain_price))
    tool_name = tool_call["tool"]
    tool_cost = 2000 if public_html else (4 if rate == 13000 else 3)
    per_turn_cost = 11 if rate == 13000 else 10
    model_cost = 2 * per_turn_cost
    model_target = (model_cost * rate + 9999) // 10000
    tool_target = ((model_cost + tool_cost) * rate + 9999) // 10000 - model_target
    if rate == 13000 and not public_html:
        assert (model_target, tool_target) == (29, 5)  # Independent round-ups would incorrectly pay 29 + 6.
    posts = []
    bill_gets = []
    exact_bill = []
    generated, content_reads = [], []
    from lab_arena import collection_logging

    monkeypatch.setattr(collection_logging, "call_checks_active", lambda: enforcing)
    monkeypatch.setattr(collection_logging, "RECORD_SECONDS", 0)

    def upstream(method, host, path, headers, body, timeout, max_bytes):
        bearer = headers.get("authorization", "").removeprefix("Bearer ")
        if independent and host == "openrouter.ai" and path == "/api/v1/key":
            assert bearer in model_key_funds
            data = {"creator_user_id": "funded-" + hashlib.sha256(bearer.encode()).hexdigest()[:6],
                    "organization_id": None, "is_management_key": False, "workspace_id": WORKSPACE,
                    "limit_remaining": model_key_funds[bearer]}
            return UpstreamResponse(200, [], json.dumps({"data":data}).encode())
        if independent and host == "openrouter.ai" and path.startswith("/api/v1/keys/"):
            owner_hash = path.rsplit("/", 1)[1]
            assert bearer == MANAGEMENT_KEY and owner_hash in [hashlib.sha256(k.encode()).hexdigest() for k in model_key_funds]
            return UpstreamResponse(200, [], json.dumps({"data":{"hash":owner_hash,"workspace_id":WORKSPACE,"disabled":False}}).encode())
        if host == "openrouter.ai" and path.startswith("/api/v1/generation/content?id="):
            # The stored-prompt read reaches OpenRouter through the vault with the miner's own key.
            assert method == "GET" and headers["authorization"] == "Bearer " + selected_model_key
            content_reads.append(path.split("=")[1])
            if count == 4:
                data = {"input": {"messages": [{"role": "user", "content": "Research."}]}}
                return UpstreamResponse(200, [], json.dumps({"data": data}).encode())
            not_stored = {"error": {"message": "Content not available for this generation", "code": 404}}
            return UpstreamResponse(404, [], json.dumps(not_stored).encode())
        if host == "gateway.subnet71.com":
            reply = gateway.post(path, content=body, headers=headers)
            return UpstreamResponse(reply.status_code, [], reply.content)
        if public_html and method=="GET" and host=="code.deepline.com" and path==standing_credit.FIRECRAWL_TERMS_PATH:
            assert headers.get("x-deepline-tool-meta-only") == "1"
            assert bearer in (DL,extra_tool_key,shared_tool_key)
            return UpstreamResponse(200,[],json.dumps({"tool":{"toolId":"firecrawl_scrape","provider":"firecrawl",
                  "billingSource":"managed_by_deepline","credentialSource":"managed","callable":True,"deprecated":False,
                  "cost":{"pricingModel":"fixed","billingMode":"post_deduct"},"pricing":plain_price}}).encode())
        if public_html and host=="code.deepline.com" and path==standing_credit.BILLING_PLAN_PATH:
            return UpstreamResponse(200,[],b'{"plan":{"sku":"payg-v1"}}')
        if host == "code.deepline.com" and path == "/api/v2/billing/balance":
            if independent and bearer == shared_tool_key:
                bearer = extra_tool_key  # The actual provider reports one organization for both keys.
            assert bearer in tool_wallet_funds
            balance = {"org_id":"research-org-"+hashlib.sha256(bearer.encode()).hexdigest()[:12],
                       "posted_balance_credits":4641.891, "spendable_balance_credits":tool_wallet_funds[bearer],
                       "rough_usd_balance":464.1891, "temporary_hold_credits":0.24}
            return UpstreamResponse(200, [], json.dumps(balance).encode())
        if host == "code.deepline.com" and path.startswith("/api/v2/billing/usage?request_id="):
            assert method == "GET" and headers["authorization"] == "Bearer " + selected_tool_key
            ident = path.split("=")[1]
            bill_gets.append(ident)
            return UpstreamResponse(
                200, [], json.dumps({"recent": {"request_id": ident, "entries": exact_bill}}).encode()
            )
        if host == "code.deepline.com" and path == f"/api/v2/integrations/{tool_name}/execute":
            assert headers["authorization"] == "Bearer " + selected_tool_key
            posts.append(path)
            ident = f"exec_licensed_{len(posts)}"
            answer = {
                "status": "completed",
                "request_id": ident,
                "billing": {"cost_usd": tool_cost / 1000000},
                "result": {"hits": []},
            }
            if public_html:
                answer["result"] = {"success": True, "data": {
                    "markdown": "Fictional public filing.", "metadata": {"url": page, "sourceURL": page, "statusCode": 200},
                }}
            if count == 3:
                answer["billing"] = {"pricing_status": "pending"}
            return UpstreamResponse(200, [("x-deepline-request-id", ident)], json.dumps(answer).encode())
        if host == "openrouter.ai" and path in {"/api/v1/responses", "/api/v1/chat/completions"}:
            assert headers["authorization"] == "Bearer " + selected_model_key
            request = json.loads(body)
            assert request["provider"]["zdr"] is True
            posts.append(path)
            generated.append(f"gen-licensed-{len(posts)}")
            data = dict(
                id=f"gen-licensed-{len(posts)}",
                model=MODEL,
                provider="DeepInfra",
                usage={"cost": per_turn_cost / 1000000},
                openrouter_metadata={
                    "endpoints": {
                        "available": [{"selected": True, "model": VERSIONS[MODEL], "provider": "DeepInfra"}]
                    }
                },
            )
            if path.endswith("/responses"):
                data.update(
                    status="completed",
                    output=[
                        {
                            "type": "message",
                            "role": "assistant",
                            "content": [{"type": "output_text", "text": "Reviewed."}],
                        }
                    ],
                )
            else:
                data["choices"] = [
                    {
                        "finish_reason": "stop",
                        "message": {
                            "role": "assistant",
                            "content": "Reviewed.",
                            "reasoning": "Compare the original source.",
                        },
                    }
                ]
            return UpstreamResponse(200, [], json.dumps(data).encode())
        return upstream_auth(method, host, path, headers, body, timeout, max_bytes)

    vault, tls = _tls_vault(upstream)
    with _serving(make_handler(vault), tls) as (_, url):
        monkeypatch.setattr(collection_vault, "client", lambda: VaultClient(_boot_deployment(url, tls[1]), TOKEN))
        creds = envelope.seal_standing_keys(signed, vault.identity(), keys, paid=True)
        assert (
            intake.CollectionIntake(database, None, "live").register(signed, miner.ss58_address, creds)[
                "status"
            ]
            == "enrolled"
        )
        tool_funder = None
        if independent:
            dl_signed = contracts.build_signed_request(
                scope=intake.SCOPE["register"], round_id=intake.scope_id("live"),
                hotkey=tool_miner.ss58_address, timestamp=1,
                body={"task_scope": LIVE_RESEARCH_POOL_SCOPE, "spend_limit_microusd": 100000,
                      "priority": 0, "terms_sha256": tool_terms, **profile,
                      "funded_provider": "deepline", "credentials_sha256": contracts.document_hash(tool_keys)},
                sign_message=lambda m: tool_miner.sign(m.encode()).hex(),
            )
            dl_sealed = envelope.seal_standing_keys(dl_signed, vault.identity(), tool_keys, paid=True)
            dl = intake.CollectionIntake(database, None, "live").register(dl_signed, tool_miner.ss58_address, dl_sealed)
            assert dl["status"] == "enrolled"
            tool_funder = dict(registration_id=dl["registration_id"], miner_hotkey=tool_miner.ss58_address,
                               owner_coldkey=tool_miner.ss58_address)
        def enroll_single(actor, provider, material, priority, limit=100000):
            original = contracts.build_signed_request(
                scope=intake.SCOPE["register"], round_id=intake.scope_id("live"),
                hotkey=actor.ss58_address, timestamp=1,
                body={"task_scope":LIVE_RESEARCH_POOL_SCOPE, "spend_limit_microusd":limit,
                      "priority":priority, "terms_sha256":tool_terms if provider=="deepline" else model_terms,
                      **(profile if provider=="deepline" else {}),
                      "funded_provider":provider, "credentials_sha256":contracts.document_hash(material)},
                sign_message=lambda message: actor.sign(message.encode()).hex(),
            )
            payload = envelope.seal_standing_keys(original, vault.identity(), material, paid=True)
            admit = intake.CollectionIntake(database, None, "live").register(original, actor.ss58_address, payload)
            assert admit["status"] == "enrolled"
            return admit["registration_id"]

        if independent:
            backup_registration = enroll_single(reserve_model,"openrouter",{"openrouter_api_key":extra_model_key,
                "openrouter_management_key":MANAGEMENT_KEY},0)
            normal_tool_registration = enroll_single(normal_tool,"deepline",{"deepline_api_key":extra_tool_key},1)
            shared_reg = enroll_single(Keypair.create_from_uri("//SharedToolWallet"),"deepline",{"deepline_api_key":shared_tool_key},0,11000)

        for count, (expected, native, closed) in enumerate(
            (
                ("accepted", "qualified", True),
                ("code_rejected", "rejected", True),
                (None, "qualified", False),
                (None, "qualified", True),
                (None if enforcing else "accepted", "qualified", True),  # Workspace retains a call.
            )
        ):
            model_payer = reserve_model if independent and count == 1 else miner
            tool_payer = normal_tool if independent and count in (0,1,4) else tool_miner
            selected_model_key = extra_model_key if model_payer is reserve_model else OPENROUTER_KEY
            selected_tool_key = extra_tool_key if tool_payer is normal_tool else DL
            if independent:
                # Older real observations are intentionally expired in this disposable DB.
                model_key_funds[OPENROUTER_KEY] = 0 if count==1 else 0.8
                tool_wallet_funds[extra_tool_key] = 0.001 if count==2 else 0.15
                if count==3:
                    assert intake.CollectionIntake(database,None,"live").revoke(normal_tool.ss58_address,normal_tool_registration)["status"]=="revoked"
                if count==4:
                    normal_tool_registration=enroll_single(normal_tool,"deepline",{"deepline_api_key":extra_tool_key},1)
                age = "6 minutes" if count == 1 else "16 minutes"
                p.sql("UPDATE public.collection_provider_credit SET checked_at=checked_at-%s::interval, observed_at=observed_at-%s::interval",
                      (age,age), owner=True)
            raw = dict(pack(rid), seed=str(count), terms_sha256=joint_terms)
            if tool_funder:
                raw.update(payer_selection="signed-provider-grants-v1", registration_id=None)
            if public_html:
                from lab_arena.collection_workflow import PUBLIC_COMPANY_AGENT_REV
                raw["required_research_tariff"] = standing_credit.PLAIN_HTML_TARIFF
                if count % 2 == 0:
                    raw["agent_revision"] = PUBLIC_COMPANY_AGENT_REV
            spec = load_research_pack(raw, PROMPT)
            objects = LocalObjectStore(tmp_path / f"objects-{count}")
            original = output.validate_companies(
                [fresh_case()[1]], schema_version="leadpoet.lab_arena.output.v6"
            )
            case = {
                "labels": {
                    contracts.document_hash(original[0]): {
                        "class": native,
                        "company": "Acme",
                        "source_evidence": ["case source"],
                    }
                },
                "icp": {"output_schema_version": "leadpoet.lab_arena.output.v6"},
                "split": "train",
                "evaluation_date": "2026-11-23",
                "reference": grading_fixture.grading_case()["reference"],
                "grading": grading_fixture.grading_case()["grading"],
                "deepline_catalog": catalog,
            }
            lic = {
                "schema": "collection.research-grant.v1",
                "approvals": dict.fromkeys(REQUIRED_APPROVALS, "sha256:" + "3" * 64),
                "registration_id": rid,
                "owner_coldkey": miner.ss58_address,
                "miner_hotkey": miner.ss58_address,
                "terms_sha256": joint_terms,
                "scenario_id": SID,
                "model": MODEL,
                "batch_id": spec.batch_id,
                "expires_at": 4102444800,
                "hosts": ["acme.com"],
                "deepline_requests": [contracts.document_hash(tool_call)],
                "icp_sha256": contracts.document_hash(case["icp"]),
            }

            @contextmanager
            def channel(job):
                rooms = assert_key_rooms_match_822(p)
                # Independent enrollments hold research-scoped keys, so the comparison covers real rooms.
                assert not independent or any(room is not None for room in rooms)
                if independent and count == 0:
                    remaining = p.sql("SELECT public.collection_research_deepline_credit_v1(key_id,NULL) FROM collection_keys WHERE registration_id=%s",
                                      (shared_reg,), owner=True)
                    assert remaining == 5000  # 0.15 credits = 15,000 micro-USD; this job already holds 10,000.
                    selected = p.sql("SELECT count(*) FROM public.collection_ranked_research_keys_v1('deepline',10000) WHERE registration_id=%s",
                                     (shared_reg,), owner=True)
                    assert selected == 0
                    verified = p.sql("SELECT public.collection_research_key_room_v1(deepline_key_id,NULL) FROM collection_jobs WHERE job_id=%s",
                                     (job["job_id"],), owner=True)
                    assert verified == 90000  # Same grant cannot spend the budget a second time through another lane.
                source, dest = BytesIO(), BytesIO()
                for seq, (op, parameters) in enumerate(
                    (
                        (
                            "openrouter.chat",
                            {
                                "model": MODEL,
                                "messages": [{"role": "user", "content": "Research."}],
                                "max_tokens": 64,
                            },
                        ),
                        ("deepline.execute", tool_call),
                        ("openrouter.responses", response_request(MODEL)),
                    )
                ):
                    send(
                        source,
                        {
                            "type": "provider",
                            "frame": {
                                "operation_id": op,
                                "parameters": parameters,
                                "action_sequence": seq,
                                "timeout_ms": 60000,
                            },
                        },
                    )
                send(
                    source,
                    {
                        "type": "research_result",
                        "job_id": job["job_id"],
                        "companies": original,
                        "execution_completed": closed,
                        "http_capture": {"recorder_complete": True, "direct_connections": 0},
                    },
                )
                # The Primary worker then grades the delivered company fresh,
                # with one platform-funded judge call.
                lease = grading_fixture.grading.build_grade_lease(case, original, job_id=job["job_id"])
                send(source, {"type": "grade_provider", "frame": grading_fixture.judge_frame(original[0])})
                send(source, {"type": "grade_result", "document": grading_fixture.grade_document(lease, [
                    grading_fixture.breakdown(0, qualified=True) if native == "qualified"
                    else grading_fixture.breakdown(0, fit="mismatch", dims=grading_fixture.MISMATCHED)])})
                source.seek(0)
                yield source, dest
                if expected:
                    dest.seek(0)
                    start = receive(dest)
                    assert start["type"] == "research_start"
                    if raw.get("agent_revision"):
                        assert start["allowed_hosts"] == []
                        assert start["public_company_requests"] == [
                            {"tool": "firecrawl_scrape", "payload": public_pages.plain_html_payload(page)}
                        ]
                    else:
                        assert "public_company_requests" not in start
                    amounts = [
                        receive(dest)["document"]["call"]["actual_microusd"]
                        for _ in range(3)
                    ]
                    assert amounts == [per_turn_cost, tool_cost, per_turn_cost]
                    if closed:
                        assert receive(dest) == {"type": "grade_start", "lease": lease}
                        graded = receive(dest)["document"]["call"]
                        assert graded["funding_source"] == "host" and graded["actual_microusd"] == 20

            if tool_funder:
                lic.update(payer_selection="signed-provider-grants-v1", registration_id=None, miner_hotkey=None, owner_coldkey=None)
            if public_html:
                from lab_arena.collection_research_capture import PUBLIC_COMPANY_GRANT
                lic.update(schema=PUBLIC_COMPANY_GRANT,public_urls=[page])
                lic["approvals"].pop("provider_zero_retention")
                wrong_page = dict(lic,public_urls=["https://acme.com/other.htm"])
                with pytest.raises(ValueError, match="frozen URLs"):
                    ResearchGrant(wrong_page, contracts.document_hash(wrong_page))
            grant = ResearchGrant(lic, contracts.document_hash(lic))
            from scripts.collection_review import write_new

            license_path = tmp_path / f"license-{count}.json"
            write_new(license_path, lic)
            monkeypatch.setenv("LAB_ARENA_COLLECTION_RESEARCH_GRANT_FILE", str(license_path))
            monkeypatch.setenv("LAB_ARENA_COLLECTION_RESEARCH_GRANT_SHA256", grant.sha256)
            cases = object.__new__(FrozenResearchCases)
            cases.objects, cases.grade_broker = objects, grading_fixture.fake_broker()
            remote = RemoteResearch(
                channel,
                lambda _: case,
                cases.grade,
                grant=grant,
                objects=objects,
            )
            governed = GovernedIntake(
                database, None, active_epoch, spec.routes, lambda: active_epoch, research_registration=None if independent else rid,
                independent_research=independent, required_research_tariff=raw.get("required_research_tariff")
            )
            pricing = {"models": {MODEL: price}, "endpoint_providers": {MODEL: "DeepInfra"}}

            def run():
                return run_research_pack(
                    spec,
                    remote,
                    governed,
                    database,
                    objects,
                    None,
                    lambda _: pricing,
                    lambda hk: SimpleNamespace(coldkey=hk),
                    lambda: active_epoch,
                )

            if count == 4 and enforcing:
                with pytest.raises(collection_logging.PromptStored):
                    run()
            elif count == 3:
                from lab_arena.collection_broker import CollectionCallError

                with pytest.raises(CollectionCallError, match="unavailable or unverified"):
                    run()
            else:
                assert run() == 1
            jobs = p.rpc("batch_jobs", spec.batch_id)
            assert len(jobs) == 1
            _assert_private_originals(p, objects, spec.batch_id, jobs[0]["job_id"], vault.identity(), expected)
            out = tmp_path / f"research-{count}.zip"
            personal = intake.CollectionIntake(database, None, "live").statement(model_payer.ss58_address)
            personal_job, = (j for j in personal["jobs"] if j["job_id"] == jobs[0]["job_id"])
            assert personal_job["quote_epoch"] == (active_epoch+1 if expected else None)
            if expected:
                assert personal_job["quote_epoch"] in {t["epoch"] for t in personal["weight_targets"]}
                assert jobs[0]["status"] == "accepted" and jobs[0]["price_microusd"] == model_target+tool_target
                if independent:
                    allocations = p.sql("SELECT jsonb_object_agg(s.miner_hotkey,s.price_microusd) FROM public.collection_jobs j CROSS JOIN LATERAL public.collection_job_payees_v1(j) s WHERE job_id=%s",
                                        (jobs[0]["job_id"],), owner=True)
                    assert allocations == {model_payer.ss58_address: model_target, tool_payer.ss58_address: tool_target}
                    for payer,own_cost,own_target in ((model_payer,model_cost,model_target),(tool_payer,tool_cost,tool_target)):
                        statement = intake.CollectionIntake(database,None,"live").statement(payer.ss58_address)
                        personal, = [row for row in statement["jobs"] if row["job_id"]==jobs[0]["job_id"]]
                        assert personal["confirmed_miner_cost_microusd"]==own_cost and personal["price_microusd"]==own_target
                        own_receipts = intake.CollectionIntake(database,None,"live").vault_receipts(payer.ss58_address,{"since":0})["receipts"]
                        own = [row for row in own_receipts if row["job_id"]==jobs[0]["job_id"]]
                        assert {row["provider"]for row in own}==({"openrouter"} if payer is model_payer else {"deepline"})
                meta = export_research_pack(spec, database, objects, out)
                assert (
                    meta["rows"] == 2 and meta["training_status"] == expected and meta["cost_microusd"] == model_cost+tool_cost
                )
                if independent:
                    assert {k:v["settled_microusd"]for k,v in meta["funding"].items()}=={"openrouter":model_cost,"deepline":tool_cost}
                    assert len({f["registration_id"] for f in meta["funding"].values()})==2
                with ZipFile(out) as archive:
                    member = "positive.jsonl" if expected == "accepted" else "negative.jsonl"
                    grade_members = {f"native-grade/{name}.json" for name in
                                     ("lease", "output", "classes", "ledger", "transcript", "summary")}
                    assert set(archive.namelist()) == {member, "metadata.json", "provenance.json"} | grade_members
                    # The platform grader's spend is recorded, but never in the miner's price.
                    assert json.loads(archive.read("native-grade/ledger.json"))["committed_microusd"] == 20
                    assert json.loads(archive.read("native-grade/classes.json"))[0]["class"] == (
                        "qualified" if expected == "accepted" else "wrong_fit")
                    # Only hashes of the private relay transcript leave the store.
                    assert set(json.loads(archive.read("native-grade/transcript.json"))) == {
                        "schema", "event_hashes"}
                    assert json.loads(archive.read("native-grade/summary.json"))["export_redacted"] is False
                    rows = [json.loads(line) for line in archive.read(member).splitlines()]
                    assert all(
                        r["scenario_id"] == r["task"] == spec.raw["scenario_id"]
                        and r["run_id"] == r["run"] == jobs[0]["job_id"]
                        and r["source_manifest_sha256"] == meta["source_manifest_sha256"]
                        for r in rows
                    )
                    assert rows[0]["messages"][-1]["reasoning_content"] == "Compare the original source."
                # An agent upgrade never strands the job: it exports from its own frozen record,
                # by hand from its pack or automatically into the labelled research dataset.
                from lab_arena import collection_research_pool as research_pool
                from scripts.collection_research_exports import sweep
                with monkeypatch.context() as upgraded:
                    upgraded.setattr(research_pool, "PUBLIC_COMPANY_AGENT_REV", "f" * 40)
                    if "agent_revision" in raw:
                        with pytest.raises(ValueError, match="unapproved research agent"):
                            load_research_pack(raw, PROMPT)
                    historical = load_research_pack(raw, PROMPT, historical=True)
                    assert historical.batch_id == spec.batch_id
                    again = export_research_pack(historical, database, objects, tmp_path / f"again-{count}.zip")
                    swept = sweep(tmp_path / f"collection-{count}", database, objects, limit=20)
                assert again == meta and meta["agent_revision"] == jobs[0]["harness_commit"]
                assert jobs[0]["job_id"] in swept["exported"]
                dataset = "positive" if expected == "accepted" else "negative"
                research = tmp_path / f"collection-{count}" / "poet-training" / "research"
                record = json.loads((research / "index.json").read_text())["jobs"][jobs[0]["job_id"]]
                assert (record["dataset"], record["training_status"], record["file"]) == (
                    dataset, expected, f"{dataset}/{jobs[0]['job_id']}.zip")
                with ZipFile(out) as direct, ZipFile(research / record["file"]) as automatic:
                    assert {n: direct.read(n) for n in direct.namelist()} == {
                        n: automatic.read(n) for n in automatic.namelist()}
                # Interrupt after the link, before the index. Recovery reads the frozen evidence
                # again without replacing the archive or asking either provider to run.
                archive = research / record["file"]
                original = archive.stat().st_ino
                (research / "index.json").unlink()
                recovered = sweep(tmp_path / f"collection-{count}", database, objects, limit=20)
                assert jobs[0]["job_id"] in recovered["exported"] and archive.stat().st_ino == original
                restored = json.loads((research / "index.json").read_text())["jobs"][jobs[0]["job_id"]]
                assert restored["archive_sha256"] == record["archive_sha256"]
            else:
                assert jobs[0]["status"] == "failed" and jobs[0]["price_microusd"] == 0
                with pytest.raises(ValueError, match="incomplete"):
                    export_research_pack(spec, database, objects, out)
            if count == 3:
                from scripts.reconcile_collection_generation import reconcile

                job = jobs[0]["job_id"]
                request = "generate-research-1"
                native_id = f"exec_licensed_{len(posts)}"
                assert [x["request"] for x in p.rpc("pending_billing", None, None) if x["job"] == job] == [
                    request
                ]
                charge = {
                    "request_id": native_id,
                    "id": "charge-fixture",
                    "provider": "firecrawl" if public_html else "exa",
                    "operation": tool_name,
                    "batch_count": 1,
                    "credits": 0.00007,
                    "delta": -0.00007,
                    "charge_finality": "final",
                    "charge_state": "posted",
                }
                # A different tool's charge cannot settle an original search.
                exact_bill[:] = [dict(charge, operation="unrelated")]
                assert reconcile(database, None, None, job, request)["status"] == "unresolved"
                exact_bill[:] = [charge]
                assert reconcile(database, None, None, job, request) == {
                    "status": "settled",
                    "cost_microusd": 7,
                }
                assert reconcile(database, None, None, job, request) == {
                    "status": "settled",
                    "cost_microusd": 7,
                }
                assert p.rpc("pending_billing", None, None) == []
                assert p.rpc("batch_jobs", spec.batch_id) == jobs
                assert bill_gets == [native_id] * 3  # one early read; two later checks, no extra POST
            if count == 4 and not enforcing:
                assert p.rpc("logging_banned_hotkeys") == []
                assert p.sql("select count(*) from public.collection_logging_findings", owner=True) == 0
                assert not p.sql("select revoked_at is not null from public.collection_registrations where registration_id=%s",
                                 (rid,), owner=True)
            if count == 4 and enforcing:
                # Confirm the actual signed call receipt and verified cost survive revocation.
                job = jobs[0]["job_id"]
                assert p.sql("select count(*) from public.collection_logging_findings where job_id=%s",
                             (job,), owner=True) == 1
                assert p.sql("select revoked_at is not null from public.collection_registrations where registration_id=%s",
                             (rid,), owner=True)
                receipt = p.sql("select receipt from public.collection_vault_dispatches where job_id=%s",
                                (job,), owner=True)
                assert receipt["document"]["method"] == "POST"
                assert receipt["document"]["generation_id"] == generated[-1]
                assert p.sql("select cost_microusd from public.collection_call_receipts where job_id=%s",
                             (job,), owner=True) == per_turn_cost
                from lab_arena.collection_cli import audit_vault_receipts
                entry = intake.CollectionIntake(database, None, "live")
                rows = entry.vault_receipts(miner.ss58_address, {"since": 0})["receipts"]
                checked = audit_vault_receipts(rows, vault.identity(), miner.ss58_address)
                assert not checked["bad_receipts"]
                assert any(call["provider_request_id"] == generated[-1] for call in checked["calls"])
                with pytest.raises(intake.IntakeError) as denied:
                    intake.CollectionIntake(database, None, "live").register(signed, miner.ss58_address, creds)
                assert denied.value.code == "collection_logging_barred" and denied.value.status == 403
    if independent:
        # Use the real native economic cutover on this disposable chain fixture. One
        # miner's open logging finding must not erase the other key's settled costs.
        from tests.lab_arena.collection_logging_forfeit817_postgres_test import _sign
        epoch = active_epoch+1
        before = p.rpc("reward_quotes", epoch)
        assert before["quotes_microusd"][normal_tool.ss58_address] == tool_target * (2 if enforcing else 3)
        assert before["quotes_microusd"][reserve_model.ss58_address] == model_target
        if enforcing:
            assert miner.ss58_address not in before["quotes_microusd"]
        else:
            assert before["quotes_microusd"][miner.ss58_address] == 2*model_target
        signed_state = _sign((p.driver, p.dsn), epoch, epoch*360)
        assert before == p.rpc("reward_quotes", epoch)
        assert _sign((p.driver, p.dsn), epoch, epoch*360) == signed_state
        if enforcing:
            recorded = p.sql("SELECT coalesce(sum(price_microusd),0) FROM public.collection_forfeited_jobs WHERE miner_hotkey=%s AND epoch=%s", (miner.ss58_address,epoch),owner=True)
            assert recorded == model_target
            assert p.sql("SELECT count(*) FROM public.collection_forfeited_jobs WHERE miner_hotkey=%s",(normal_tool.ss58_address,),owner=True)==0
    assert len(posts) == (12 if enforcing else 14)
    assert sorted(content_reads) == (sorted(generated) if enforcing else [])
    assert len(generated) == (8 if enforcing else 9)

    if not enforcing:
        # These signed jobs exercise a shared payer as well as independently funded model and tool keys.
        for version in (785, 825, 851, 866, 907, 914, 918, 918):
            apply(p, next(SCRIPTS.glob(f"{version}-*.sql")))
        # INC-1307: the newest-funded-call reader keeps this tool and model payer roster.
        with closing(p.driver.connect(**p.dsn)) as conn, conn.cursor() as cur:
            conn.autocommit = True  # 933 builds its index concurrently.
            cur.execute("SET ROLE rate_test_migrator")
            cur.execute(next(SCRIPTS.glob("933-*.sql")).read_text())
        apply(p, next(SCRIPTS.glob("934-*.sql")))
        page = p.sql("select public.collection_public_miners_v1(null)", owner=True)
        public = {row["hotkey"]: row for row in page}
        activity = p.sql("""select jsonb_object_agg(payer, jsonb_build_object('count',n,'last',last_paid)) from (
            select k.miner_hotkey payer,count(distinct c.job_id) n,max(c.created_at) last_paid
            from collection_calls c join collection_call_receipts r using(job_id,request_id)
            join collection_keys k using(key_id) join collection_jobs j using(job_id)
            where j.mode='live' and r.cost_microusd>0 and
              ((c.provider='openrouter' and c.key_id=j.openrouter_key_id) or
               (c.provider='deepline' and c.key_id=j.deepline_key_id)) group by k.miner_hotkey) t""", owner=True)
        quotes = p.rpc("reward_quotes", active_epoch+1)["quotes_microusd"]
        for payer, paid in activity.items():
            assert public[payer]["funded_runs"] == paid["count"]
            assert public[payer]["last_funded_at"] == paid["last"]
            assert public[payer]["epochs"].get(str(active_epoch+1), 0) == quotes.get(payer, 0)
        # A tool payer can be on a different public page from the model payer.
        for i, row in enumerate(page[:-1]):
            tail = p.sql("select public.collection_public_miners_v1(%s)", (row["hotkey"],), owner=True)
            assert tail == page[i+1:]
        # INC-1358: counting accepted jobs directly keeps the model and tool payer roster.
        apply(p, next(SCRIPTS.glob("1030-*.sql")))
        assert p.sql("select public.collection_public_miners_v1(null)", owner=True) == page
