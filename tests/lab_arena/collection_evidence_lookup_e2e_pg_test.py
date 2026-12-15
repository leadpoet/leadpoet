"""Company evidence lookups end to end, with only the upstream providers replaced.

The block is compiled by prepare_evidence_lookup_packs. Every Deepline request goes through
the real TLS vault, so lead_order_vault/vault.py computes each parameters hash itself
(lines ~794-802) and the real gateway gate binds it to its slot. Miner signatures, sealed
keys, governed claims, reservations, signed receipts, migration 903, the funding guard,
run_evidence_pack and export_evidence_pack all run for real against PostgreSQL.
"""

from __future__ import annotations

import hashlib
import json
from types import SimpleNamespace
from zipfile import ZipFile

from bittensor_wallet import Keypair
from fastapi.testclient import TestClient
import pytest

from lab_arena import broker, chain, collection_evidence_lookup as ev, collection_intake as intake, collection_vault
from lab_arena import contracts, store
from lab_arena.api import create_app
from lab_arena.collection_governor import GovernedIntake
from lab_arena.collection_pool import LIVE_RESEARCH_POOL_SCOPE, research_terms_by_rate
from lab_arena.lead_orders.vault_client import VaultClient
from lab_arena.service import ArenaService, LocalObjectStore
from lead_order_vault import envelope
from lead_order_vault.vault import UpstreamResponse, make_handler
from scripts import prepare_evidence_lookup_packs as compiler
from tests.lab_arena.collection_evidence_lookup_payer_pg_test import install_903, research_chain
from tests.lab_arena.collection_evidence_lookup_test import APPROVALS, catalog
from tests.lab_arena.collection_judge_test import PROMPT
from tests.lab_arena.collection_live_gtm_research_pg_test import db, pool  # noqa: F401 (pytest fixtures)
from tests.lead_order_vault.vault_test import (
    MANAGEMENT_KEY,
    OPENROUTER_KEY,
    TOKEN,
    WORKSPACE,
    _base,
    _boot_deployment,
    _openrouter_provider,
    _serving,
    _tls_vault,
)

MODEL = "qwen/qwen3.8-27b"
DL = "dl_" + "e" * 40
DOMAINS = ["acme.com", "globex.com", "initech.com", "zerocost.com", "providererror.com"]
COST = {"info": 0.1, "news": 0.056, "jobs": 0.056, "tech": 0.056}


class InterruptingStore(LocalObjectStore):
    """Fails one journal write: the initech job's request event for its jobs step."""

    interrupted = False

    def put(self, ref, data):
        if (not self.interrupted and "/research-events/" in ref and b"initech.com" in data
                and b'"step":"jobs"' in data):
            InterruptingStore.interrupted = True
            raise OSError("object store unavailable")
        return super().put(ref, data)


def provider_reply(tool, payload, ident):
    """Envelopes as Deepline returned them to the gateway's raw-intent request on 2026-12-09.

    Only the provider records are shortened; status, result.meta, billing and meta keep the
    recorded shape. A People Data Labs miss is a top-level "no_result" with a zero bill.
    """
    domain = payload.get("domain") or payload.get("company_id_or_domain")
    step = next(s for s, t in ev.TOOLS.items() if t == tool)
    if step == "info" and domain == "globex.com":
        return {"job_id": ident, "status": "no_result",
                "result": {"data": None, "meta": {"status": 404, "creditsSpent": 0}},
                "billing": {"credits_charged": 0, "cost_usd": 0, "pricing_status": "final",
                            "settlement_status": "released", "billing_outcome_reason": "provider_reported_zero_usage",
                            "credential_source": "managed"},
                "meta": {"resultFound": False}}
    if step == "info":
        result = {"data": {"name": domain.split(".")[0].title(), "website": domain},
                  "meta": {"status": 200, "creditsSpent": 1}}
    else:
        result = {"data": [{"id": f"{step}-{domain}-1", "type": step, "attributes": {}}],
                  "meta": {"schema_version": "3.3", "record_state": "active", "count": 1, "message_type": "ok",
                           "redirects_to_domain": None, "parent_company_domain": None}}
    if domain == "providererror.com" and step == "news":
        result = {"data": [], "meta": {"status": 429}}
    cost = 0 if domain == "zerocost.com" else COST[step]
    return {"job_id": ident, "status": "completed", "result": result,
            "billing": {"credits_charged": round(cost * 10, 2), "cost_usd": cost, "pricing_status": "final",
                        "settlement_status": "queued", "credential_source": "managed"},
            "meta": {"resultFound": True}}


def test_company_evidence_block_end_to_end(pool, tmp_path, monkeypatch):
    p = pool
    research_chain(p)
    install_903(p)

    def connect():
        conn = p.driver.connect(**p.dsn)
        conn.autocommit = True
        return conn

    with connect() as conn, conn.cursor() as cur:  # This disposable database only: no logging enforcement.
        cur.execute("CREATE OR REPLACE FUNCTION public.collection_logging_enforce_from_v1()"
                    " RETURNS timestamptz LANGUAGE sql STABLE SET search_path=pg_catalog"
                    " AS $$SELECT '2100-01-01T00:00:00Z'::timestamptz$$")
    database = store.PsycopgTransport(connect, role="lab_arena_service")
    intake.register_signatures()
    monkeypatch.setattr(chain, "verify_hotkey_signature", chain.wallet_signature_verifier)
    monkeypatch.setenv("LEAD_ORDER_VAULT_CALLER_TOKEN", TOKEN)
    monkeypatch.setenv("LAB_ARENA_STANDING_VAULT", "1")
    _base(monkeypatch)
    price = dict.fromkeys(broker.PRICED_COMPONENTS, "0")
    price.update(prompt="0.000001", completion="0.000001")
    monkeypatch.setattr(collection_vault, "route_prices", lambda *args: price)
    service = object.__new__(ArenaService)
    service._store = SimpleNamespace(_transport=database)
    gateway = TestClient(create_app(service))
    upstream_auth = _openrouter_provider(current={"data": {
        "organization_id": None, "creator_user_id": "local-authority", "is_management_key": False,
        "limit_remaining": 5, "workspace_id": WORKSPACE}})
    upstream_auth.responses["/api/v1/credits"] = UpstreamResponse(200, [], b'{"data":{"total_credits":10,"total_usage":1}}')
    executed = []

    def upstream(method, host, path, headers, body, timeout, max_bytes):
        bearer = headers.get("authorization", "").removeprefix("Bearer ")
        if host == "gateway.subnet71.com":
            reply = gateway.post(path, content=body, headers=headers)
            return UpstreamResponse(reply.status_code, [], reply.content)
        if host == "openrouter.ai" and path == "/api/v1/key":
            data = {"creator_user_id": "funded-model", "organization_id": None, "is_management_key": False,
                    "workspace_id": WORKSPACE, "limit_remaining": 5}
            return UpstreamResponse(200, [], json.dumps({"data": data}).encode())
        if host == "openrouter.ai" and path.startswith("/api/v1/keys/"):
            owner = path.rsplit("/", 1)[1]
            assert bearer == MANAGEMENT_KEY
            return UpstreamResponse(200, [], json.dumps({"data": {"hash": owner, "workspace_id": WORKSPACE,
                                                                  "disabled": False}}).encode())
        if host == "code.deepline.com" and path == "/api/v2/billing/balance":
            assert bearer == DL
            balance = {"org_id": "evidence-org", "posted_balance_credits": 4000, "spendable_balance_credits": 4000,
                       "rough_usd_balance": 400, "temporary_hold_credits": 0}
            return UpstreamResponse(200, [], json.dumps(balance).encode())
        if host == "code.deepline.com" and path.startswith("/api/v2/integrations/"):
            assert bearer == DL and method == "POST"
            sent = json.loads(body)
            ident = f"exec_evidence_{len(executed) + 1}"
            executed.append((sent["operation"], sent["payload"]))
            answer = provider_reply(sent["operation"], sent["payload"], ident)
            return UpstreamResponse(200, [("x-deepline-request-id", ident)], json.dumps(answer).encode())
        assert host != "code.deepline.com", path  # No other Deepline endpoint is used.
        return upstream_auth(method, host, path, headers, body, timeout, max_bytes)

    model_miner = Keypair.create_from_uri("//EvidenceModelFixture")
    tool_miner = Keypair.create_from_uri("//EvidenceDeeplineFixture")

    def enroll(actor, provider, material, priority):
        original = contracts.build_signed_request(
            scope=intake.SCOPE["register"], round_id=intake.scope_id("live"), hotkey=actor.ss58_address, timestamp=1,
            body={"task_scope": LIVE_RESEARCH_POOL_SCOPE, "spend_limit_microusd": 2_000_000, "priority": priority,
                  "terms_sha256": research_terms_by_rate(provider)[15000][1], "funded_provider": provider,
                  "credentials_sha256": contracts.document_hash(material)},
            sign_message=lambda message: actor.sign(message.encode()).hex(),
        )
        sealed = envelope.seal_standing_keys(original, vault.identity(), material, paid=True)
        admitted = intake.CollectionIntake(database, None, "live").register(original, actor.ss58_address, sealed)
        assert admitted["status"] == "enrolled", admitted
        return admitted["registration_id"]

    vault, tls = _tls_vault(upstream)
    with _serving(make_handler(vault), tls) as (_, url):
        monkeypatch.setattr(collection_vault, "client", lambda: VaultClient(_boot_deployment(url, tls[1]), TOKEN))
        enroll(model_miner, "openrouter", {"openrouter_api_key": OPENROUTER_KEY,
                                           "openrouter_management_key": MANAGEMENT_KEY}, 1)
        enroll(tool_miner, "deepline", {"deepline_api_key": DL}, 1)
        out = tmp_path / "block"
        compiled = compiler.compile_evidence_block(
            domains=DOMAINS, catalog=catalog(), prompt=PROMPT, approvals=APPROVALS, expires_at=4102444800,
            output_dir=out, model=MODEL, terms_sha256=research_terms_by_rate()[15000][1])
        monkeypatch.setenv("LAB_ARENA_COLLECTION_RESEARCH_GRANT_FILE",
                           str(out / "grants" / f"{compiled['batch_id']}.json"))
        monkeypatch.setenv("LAB_ARENA_COLLECTION_RESEARCH_GRANT_SHA256", compiled["grant_sha256"])
        spec = ev.load_evidence_pack(json.loads((out / "packs" / f"{compiled['batch_id']}.json").read_text()), PROMPT)
        objects = InterruptingStore(tmp_path / "objects")
        lookup = ev.EvidenceLookup(ev.EvidenceCases(json.loads((out / "index.json").read_text())),
                                   grant=ev.EvidenceGrant.deployed(), objects=objects)
        governed = GovernedIntake(database, None, 201, spec.routes, lambda: 201, research_registration=None,
                                  independent_research=True)
        pricing = {"models": {MODEL: price}, "endpoint_providers": {MODEL: "DeepInfra"}}
        outcomes = []
        with monkeypatch.context() as m:
            # Skip the runner's own zero-cost check so the zero-cost plan reaches the real funding
            # guard (migration 903 still needs a nonzero settled call). The refusal must close the job.
            m.setattr(ev, "settled_microusd", lambda evidence: 1)
            for _ in DOMAINS:
                try:
                    outcomes.append(ev.run_evidence_pack(spec, lookup, governed, database, objects, None,
                                                         lambda _: pricing, lambda hk: SimpleNamespace(coldkey=hk),
                                                         lambda: 201))
                except OSError:
                    outcomes.append("interrupted")
        assert sorted(map(str, outcomes)) == ["1", "1", "1", "1", "interrupted"]
        assert ev.run_evidence_pack(spec, lookup, governed, database, objects, None, lambda _: pricing,
                                    lambda hk: SimpleNamespace(coldkey=hk), lambda: 201) == 0  # block drained

    jobs = {ev.EvidenceGrant.deployed().slots[j["scenario_id"]]["domain"]: j for j in p.rpc("batch_jobs", spec.batch_id)}
    assert {d: j["status"] for d, j in jobs.items()} == {
        "acme.com": "accepted", "globex.com": "accepted", "initech.com": "failed", "zerocost.com": "failed",
        "providererror.com": "failed"}
    # A billed provider error stops the plan after news. Keep both calls in the ledger.
    assert p.sql("select count(*) from collection_calls where job_id=%s",
                 (jobs["providererror.com"]["job_id"],), owner=True) == 2
    assert p.sql("select jsonb_object_agg(request_id, cost_microusd) from collection_call_receipts where job_id=%s",
                 (jobs["providererror.com"]["job_id"],), owner=True) == {"evidence-info": 100_000, "evidence-news": 56_000}
    assert len(executed) == 16
    assert all(ev.request_hash({"tool": t, "payload": pl}) in ev.EvidenceGrant.deployed().by_hash for t, pl in executed)
    acme_cost = 100_000 + 3 * 56_000
    assert jobs["acme.com"]["price_microusd"] == -(-acme_cost * 15000 // 10000)
    assert jobs["globex.com"]["price_microusd"] == -(-3 * 56_000 * 15000 // 10000)
    assert jobs["initech.com"]["price_microusd"] == 0 and jobs["zerocost.com"]["price_microusd"] == 0
    for domain in ("acme.com", "globex.com"):
        payees = p.sql("select jsonb_object_agg(s.miner_hotkey,s.price_microusd) from collection_jobs j"
                       " cross join lateral collection_job_payees_v1(j) s where j.job_id=%s",
                       (jobs[domain]["job_id"],), owner=True)
        assert payees == {tool_miner.ss58_address: jobs[domain]["price_microusd"]}

    # The interruption kept its paid replies privately and points at them by hash.
    initech = jobs["initech.com"]
    pointer = json.loads(objects.get_bounded(
        f"collection/{spec.batch_id}/{initech['job_id']}/saved/research-interruption.json", 1 << 20))
    saved = json.loads(objects.get_bounded(pointer["key"], 1 << 20))
    assert saved["cause"] == "OSError" and [r["step"] for r in saved["raw_responses"]] == ["info", "news"]
    for ref in saved["raw_responses"]:
        raw = json.loads(objects.get_bounded(ref["key"], 1 << 20))
        assert raw["http_status"] == 200 and hashlib.sha256(objects.get_bounded(ref["key"], 1 << 20)).hexdigest() == ref["sha256"][7:]
    assert p.sql("select count(*) from collection_calls where job_id=%s", (initech["job_id"],), owner=True) == 2

    output = tmp_path / "evidence.zip"
    metadata = ev.export_evidence_pack(spec, database, objects, output)
    assert metadata["records"] == 2
    with ZipFile(output) as archive:
        records = {r["domain"]: r for r in map(json.loads, archive.read("records.jsonl").decode().splitlines())}
        assert sorted(archive.namelist()) == ["metadata.json", "provenance.json", "records.jsonl"]
    assert set(records) == {"acme.com", "globex.com"}
    acme, globex = records["acme.com"], records["globex.com"]
    assert acme["company_name"] == "Acme" and globex["company_name"] is None
    assert acme["info"]["status"] == "ok" and globex["info"]["status"] == "miss"
    assert all(set(acme[s]) == {"status", "error", "result"} for s in ev.STEPS)
    assert sum(acme["provenance"][s]["cost_microusd"] for s in ev.STEPS) == acme_cost
    assert acme["news"]["result"]["result"]["data"][0]["id"] == "news-acme.com-1"
