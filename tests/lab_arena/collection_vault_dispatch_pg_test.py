"""Real signed funding, TLS vault, reservation and settlement. Replace network providers only."""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from uuid import uuid4
from types import SimpleNamespace
import base64
import json

import httpx
import pytest
from psycopg2.extras import Json
from fastapi.testclient import TestClient
from lab_arena.api import create_app
from lab_arena.service import ArenaService, LocalObjectStore
from bittensor_wallet import Keypair

from lab_arena import (
    broker,
    collection_cli,
    collection_intake as intake,
    collection_vault as funding,
    contracts,
    store,
)
from lab_arena.collection_broker import CollectionBroker, CollectionCallError, VERSIONS
from lab_arena.lead_orders.vault_client import VaultClient, VaultTransportError
from lead_order_vault import envelope
from lead_order_vault.vault import make_handler, UpstreamError, UpstreamResponse
from scripts.check_standing_vault import registration, seal_funding
from tests.lead_order_vault.vault_test import (
    _base,
    _boot_deployment,
    WORKSPACE,
    _openrouter_provider,
    _serving,
    _tls_vault,
    TOKEN,
    OPENROUTER_KEY,
    MANAGEMENT_KEY,
)
from tests.lab_arena.collection_standing_pool_pg_test import db, pool
from tests.lab_arena.collection_pool_reward_rate_pg_test import migrate, NEW_TERMS
from tests.lab_arena.collection_v3_governor_pg_test import (
    install_governor,
    claim,
    capacity,
)


def fixed_terms(rate):
    """What the gateway published before 882: one fixed text per rate (this database predates 882)."""
    doc = intake.terms("live", intake.POOL_SCOPE, reward_rate_bps=rate)
    doc["terms"], doc["terms_sha256"] = intake.POOL_TERMS_BY_RATE[rate]
    return doc


def test_native_vault_reservation_and_verified_cost(pool, monkeypatch, tmp_path):
    migrate(pool)
    install_governor(pool)
    with pool.driver.connect(**pool.dsn) as conn, conn.cursor() as q:
        q.execute("SET ROLE rate_test_migrator")
        q.execute(
            (
                Path(__file__).parents[2] / "scripts/780-standing-provider-credit.sql"
            ).read_text()
        )
        q.execute(
            (
                Path(__file__).parents[2] / "scripts/782-standing-vault-dispatch.sql"
            ).read_text()
        )
        q.execute(
            (
                Path(__file__).parents[2]
                / "scripts/814-collection-vault-receipts-read.sql"
            ).read_text()
        )
        q.execute((Path(__file__).parents[2] / "scripts/815-collection-logging-findings.sql").read_text())
    pool.activate()

    def connect():
        c = pool.driver.connect(**pool.dsn)
        c.autocommit = True
        return c

    database = store.PsycopgTransport(connect, role="lab_arena_service")
    miner = Keypair.create_from_uri("//StandingVaultFunding")
    keys = {
        "openrouter_api_key": OPENROUTER_KEY,
        "openrouter_management_key": MANAGEMENT_KEY,
    }
    intake.register_signatures()
    signed = contracts.build_signed_request(
        scope=intake.SCOPE["register"],
        round_id=intake.scope_id("live"),
        hotkey=miner.ss58_address,
        body={
            "credentials_sha256": contracts.document_hash(keys),
            "terms_sha256": NEW_TERMS,
            "task_scope": intake.POOL_SCOPE,
            "spend_limit_microusd": 1_000_000,
            "priority": 1,
        },
        timestamp=1,
        sign_message=lambda m: miner.sign(m).hex(),
    )
    assert registration(signed) == signed
    model = "qwen/qwen3.8-27b"
    tag = "deepinfra/fp8"
    price = dict.fromkeys(broker.PRICED_COMPONENTS, "0")
    price.update(prompt="0.0000001", completion="0.0000001")
    monkeypatch.setenv("LEAD_ORDER_VAULT_CALLER_TOKEN", TOKEN)
    monkeypatch.setenv("LAB_ARENA_STANDING_VAULT", "1")
    def standing_price(m, r, minute, **kwargs):
        # Qwen's standing route is also an evaluation route; a standing call keeps standing pricing.
        assert kwargs == {"standing": True}
        return price

    monkeypatch.setattr(funding, "route_prices", standing_price)
    from functools import partial
    from lead_order_vault import chain as base_chain
    from scripts.prepare_collection_experiment import lock_pool_vault_request

    _base(monkeypatch, epoch=0)
    def public_reads(url, requests):
        assert len(requests) == 6
        return [{"id": item["id"], "jsonrpc": "2.0", "result": base_chain._rpc(url, item["method"], item["params"])}
                for item in reversed(requests)]
    monkeypatch.setattr(base_chain, "_rpc_document", public_reads)
    private_owner = "Private provider account identity"
    network = _openrouter_provider(
        current={
            "data": {
                "organization_id": None,
                "creator_user_id": private_owner,
                "is_management_key": False,
                "limit_remaining": 0.8,
                "workspace_id": WORKSPACE,
            }
        }
    )
    network.responses["/api/v1/credits"] = UpstreamResponse(
        200, [], b'{"data":{"total_credits":2.5,"total_usage":1}}'
    )
    gen_id = "gen-standing-123"
    late_id = "gen-standing-delayed"
    late_cost_available = False
    wires = []
    authorizations = []

    service = object.__new__(ArenaService)
    service._store = SimpleNamespace(_transport=database)
    from gateway.api import arena_proxy
    from scripts.run_arena_proxy_edge import create_app as create_edge

    sidecar = create_app(service)

    async def forward(method, path, *, query, body, headers):
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=sidecar), base_url="http://sidecar") as client:
            return await client.request(method, "/arena/" + path, content=body, headers=headers)

    monkeypatch.setenv("LAB_ARENA_MODE", "live")
    monkeypatch.setattr(arena_proxy, "_request_sidecar", forward)
    gateway = TestClient(create_edge())
    assert (
        gateway.post("/arena/v1/collection/vault/consume", json={}).status_code == 403
    )

    rejection = b' {"error":{"code":429,"message":"private refusal"}} '

    def upstream(method, host, path, headers, body, timeout, max_bytes):
        if host == "gateway.subnet71.com":
            assert (
                OPENROUTER_KEY.encode() not in body
                and MANAGEMENT_KEY.encode() not in body
            )
            auth = json.loads(body)
            authorizations.append(auth)
            reply = gateway.post(path, content=body, headers=headers)
            return UpstreamResponse(reply.status_code, [], reply.content)
        if path == "/api/v1/chat/completions":
            wires.append(json.loads(body))
            if wires[-1]["messages"][0]["content"] == "throttled":
                return UpstreamResponse(429, [], rejection)
            if wires[-1]["messages"][0]["content"] == "interrupted":
                raise UpstreamError("provider_interrupted",observed_headers=[("x-generation-id","gen-standing-interrupted")])
            assert headers["authorization"] == "Bearer " + OPENROUTER_KEY
            assert headers["x-openrouter-metadata"] == "enabled"
            return UpstreamResponse(
                200,
                [],
                json.dumps(
                    {
                        "id": {
                            "delayed-cost": late_id,
                            "reward-positive": "gen-standing-reward",
                            "reward-new": "gen-standing-reward-new",
                            "lost-vault-reply": "gen-standing-unseen",
                        }.get(wires[-1]["messages"][0]["content"], gen_id),
                        **(
                            {"usage": {"cost": 0.000010}}
                            if wires[-1]["messages"][0]["content"]
                            in ("reward-positive", "reward-new", "lost-vault-reply")
                            else {}
                        ),
                        "model": model,
                        "provider": "DeepInfra",
                        "choices": [{"message": {"content": "test"}}],
                        "openrouter_metadata": {
                            "endpoints": {
                                "available": [
                                    {
                                        "selected": True,
                                        "model": VERSIONS[model],
                                        "provider": "DeepInfra",
                                    }
                                ]
                            }
                        },
                    }
                ).encode(),
            )
        if path=="/api/v1/generation?id=gen-standing-interrupted":
            return UpstreamResponse(200,[],b'{"data":{"id":"gen-standing-interrupted","total_cost":0.000003}}')
        if path == "/api/v1/generation?id=" + late_id:
            return (
                UpstreamResponse(
                    200,
                    [],
                    json.dumps(
                        {"data": {"id": late_id, "total_cost": 0.000015}}
                    ).encode(),
                )
                if late_cost_available
                else UpstreamResponse(404, [], b"{}")
            )
        if path == "/api/v1/generation?id=" + gen_id:
            return UpstreamResponse(
                200,
                [],
                json.dumps({"data": {"id": gen_id, "total_cost": 0.000010}}).encode(),
            )
        return network(method, host, path, headers, body, timeout, max_bytes)

    vault, tls = _tls_vault(upstream)
    with _serving(make_handler(vault), tls) as (_, url):
        client = VaultClient(_boot_deployment(url, tls[1]), TOKEN, batch_owner_reads=True)
        monkeypatch.setattr(funding, "client", lambda: client)
        sealed = seal_funding(
            signed,
            vault.identity(),
            lambda prompt: keys[
                (
                    "openrouter_management_key"
                    if "ownership" in prompt
                    else "openrouter_api_key"
                )
            ],
            paid=True,
        )

        class NoPlaintext:
            def __getattr__(self, name):
                raise AssertionError(
                    "the standing key must never be decrypted on the gateway"
                )

        entry = intake.CollectionIntake(database, NoPlaintext(), "live")
        entry.vault_gate = partial(lock_pool_vault_request, tmp_path, 0)
        response = entry.register(signed, miner.ss58_address, sealed, published=fixed_terms(15000))
        assert response["status"] == "enrolled"
        # This previously signed grant is grandfathered after prospective 130% activation.
        with pool.driver.connect(**pool.dsn) as con, con.cursor() as cursor:
            cursor.execute("SET ROLE rate_test_migrator")
            cursor.execute(
                (
                    Path(__file__).parents[2]
                    / "scripts/779-standing-signed-reward-rate.sql"
                ).read_text()
            )
        assert pool.rpc("pool_reward_rate_bps") == 13000

        account = pool.sql(
            "select account_room from public.collection_provider_credit where key_room=800000",
            owner=True,
        )
        assert account == 1500000
        pool.sql(
            "update public.collection_provider_credit set checked_at=now()-interval '1 hour'",
            owner=True,
        )
        network.responses["/api/v1/credits"] = UpstreamResponse(
            200, [], b'{"data":{"total_credits":2.5,"total_usage":1.1}}'
        )
        token = "test-lease"
        lease = store.hash_lease_token(token)
        assert capacity(pool)
        job = claim(
            pool,
            "standing-vault-test",
            models=(model,) * 4,
            cost=500_000,
            token=lease,
            routes={model: tag},
        )
        assert job
        job.update(lease_token=token)
        assert (
            entry.credential(job["job_id"], token, "openrouter") == sealed["envelope"]
        )
        m = CollectionBroker(
            entry,
            database,
            NoPlaintext(),
            job,
            {"models": {model: price}, "endpoint_providers": {model: "DeepInfra"}},
            routes={**dict.fromkeys(VERSIONS, ""), model: tag},
            objects=LocalObjectStore(tmp_path / "private"),
        )
        params = {
            "model": model,
            "messages": [{"role": "user", "content": "synthetic"}],
            "max_tokens": 64,
        }
        answer = m.model_call("turn-1", params)
        assert answer["choices"][0]["message"]["content"] == "test" and len(wires) == 1
        with pytest.raises(CollectionCallError):
            m.model_call("turn-1", params)
        assert len(wires) == 1
        with pytest.raises(CollectionCallError):
            m.model_call(
                "lost-provider",
                dict(params, messages=[{"role": "user", "content": "interrupted"}]),
            )
        assert pool.sql(
            "select cost_microusd is null from public.collection_call_receipts where job_id=%s and request_id='lost-provider'",
            (job["job_id"],),
            owner=True,
        )
        assert (
            pool.sql(
                "select receipt#>>'{document,outcome}' from public.collection_vault_dispatches where job_id=%s and request_id='lost-provider'",
                (job["job_id"],),
                owner=True,
            )
            == "transport_error"
        )
        with pytest.raises(CollectionCallError):
            m.model_call(
                "lost-provider",
                dict(params, messages=[{"role": "user", "content": "interrupted"}]),
            )
        from lab_arena.collection_journal import WorkflowJournal

        # A transport failure exposes the signed receipt but no provider body.
        row = pool.sql(
            "select jsonb_build_object('hash',c.request_hash,'receipt',d.receipt) from public.collection_calls c "
            "join public.collection_vault_dispatches d using(job_id,request_id) "
            "where c.job_id=%s and c.request_id='lost-provider'",
            (job["job_id"],), owner=True,
        )
        journal = WorkflowJournal(m.objects, job["batch_id"], job["job_id"])
        private = journal.read_interrupted_call("lost-provider", row["hash"])
        assert private["vault_receipt"] == row["receipt"]
        assert private["body_state"] == "unavailable" and private["body_b64"] is None
        assert private["provider_generation_id"] == "gen-standing-interrupted"
        assert private["request_b64"] and OPENROUTER_KEY not in json.dumps(private)
        assert len(wires) == 2
        auth = authorizations[0]
        assert (
            "body" not in auth
            and "messages" not in auth
            and OPENROUTER_KEY not in str(auth)
        )

        def consume(a):
            return funding.consume(
                database, a, envelope.reservation_mac(TOKEN.encode(), a)
            )

        with pytest.raises(ValueError, match="reservation"):
            consume(dict(auth, boot=str(uuid4())))
        assert (
            pool.sql(
                "select cost_microusd from public.collection_call_receipts where job_id=%s and request_id=%s",
                (job["job_id"], "turn-1"),
                owner=True,
            )
            == 10
        )
        signed_receipt = pool.sql(
            "select receipt from public.collection_vault_dispatches where job_id=%s and request_id=%s",
            (job["job_id"], "turn-1"),
            owner=True,
        )
        assert signed_receipt["document"]["generation_id"] == gen_id
        assert "standing_credit_sha256" in signed_receipt["document"]
        assert private_owner not in json.dumps(
            signed_receipt
        ) and "account_room" not in json.dumps(signed_receipt)
        assert (
            pool.sql(
                "select account_room from public.collection_provider_credit where key_room=800000",
                owner=True,
            )
            == 1400000
        )
        body_sha = auth["request_hash"]

        def reserve(rid, n=10000):
            return pool.rpc(
                "reserve_call", job["job_id"], lease, rid, "openrouter", body_sha, n
            )["status"]

        def settle(rid):
            return pool.rpc(
                "record_vault_call",
                job["job_id"],
                lease,
                rid,
                "0" * 64,
                None,
                None,
                0,
                None,
            )

        assert reserve("break-before") == "reserved"
        assert settle("break-before")["status"] == "recorded"
        assert (
            pool.sql(
                "select cost_microusd from public.collection_call_receipts where job_id=%s and request_id='break-before'",
                (job["job_id"],),
                owner=True,
            )
            == 0
        )
        with pytest.raises(ValueError):
            consume(dict(auth, request="break-before"))
        assert reserve("break-after") == "reserved"

        def attempt(i):
            try:
                consume(dict(auth, request="break-after", boot=str(uuid4())))
                return True
            except ValueError:
                return False

        with ThreadPoolExecutor(max_workers=6) as threads:
            assert sum(threads.map(attempt, range(6))) == 1
        assert settle("break-after")["status"] == "recorded"
        assert pool.sql(
            "select cost_microusd is null from public.collection_call_receipts where job_id=%s and request_id='break-after'",
            (job["job_id"],),
            owner=True,
        )
        assert reserve("underpriced", 1) == "reserved"
        for wrong in (
            dict(auth, request="underpriced"),
            dict(auth, lease=store.hash_lease_token("bad")),
            dict(auth, model="other/model"),
        ):
            with pytest.raises(ValueError):
                consume(wrong)
        assert not pool.sql(
            "select exists(select 1 from public.collection_vault_dispatches where job_id=%s and request_id='underpriced')",
            (job["job_id"],),
            owner=True,
        )
        with pytest.raises(CollectionCallError):
            m.model_call(
                "late-bill",
                dict(params, messages=[{"role": "user", "content": "delayed-cost"}]),
            )
        assert (
            pool.rpc(
                "finish",
                job["job_id"],
                lease,
                "failed",
                Json({"reason": "unresolved_test_call"}),
                None,
                None,
            )["status"]
            == "failed"
        )
        from scripts.reconcile_collection_generation import reconcile

        late_cost_available = True
        settled = reconcile(
            database, NoPlaintext(), NoPlaintext(), job["job_id"], "late-bill"
        )
        assert settled["status"] == "settled" and settled["cost_microusd"] == 15
        assert (
            reconcile(
                database, NoPlaintext(), NoPlaintext(), job["job_id"], "late-bill"
            )["cost_microusd"]
            == 15
        )
        assert reconcile(database,NoPlaintext(),NoPlaintext(),job["job_id"],"lost-provider")["cost_microusd"]==3
        assert len(wires) == 3
        reward_job = claim(
            pool,
            "standing-vault-reward",
            models=(model,) * 4,
            cost=10000,
            token=lease,
            routes={model: tag},
        )
        reward_job.update(lease_token=token)
        m.job = reward_job
        m.model_call(
            "reward",
            dict(params, messages=[{"role": "user", "content": "reward-positive"}]),
        )
        assert pool.finish(reward_job, lease)["status"] == "accepted"
        assert (
            pool.sql(
                "select price_microusd from public.collection_jobs where job_id=%s",
                (reward_job["job_id"],),
                owner=True,
            )
            == 15
        )
        assert reward_job["reward_rate_bps"] == 15000

        # The funding miner reads the vault's signed receipt for each call on their key.
        own = miner.ss58_address
        page = entry.vault_receipts(own, {"since": 0})
        rows = page["receipts"]
        assert not page["more"] and [(r["job_id"], r["request_id"]) for r in rows] == [
            *((job["job_id"], r) for r in ("break-after", "late-bill", "lost-provider", "turn-1")),
            (reward_job["job_id"], "reward"),
        ]
        assert rows[3]["receipt"] == signed_receipt and rows[3]["provider"] == "openrouter"
        assert rows[3]["scenario_id"] == job["scenario_id"] and rows[3]["model"] == model
        # A call the vault was allowed to make stays visible before its receipt arrives.
        assert rows[0]["receipt"] is None
        shown = json.dumps(rows)
        assert not any(
            private in shown
            for private in (OPENROUTER_KEY, MANAGEMENT_KEY, sealed["envelope"], "synthetic", lease, private_owner)
        )
        paged, cursor = [], {}
        monkeypatch.setattr(intake, "RECEIPT_PAGE_SIZE", 2)
        for _ in range(len(rows)):
            part = entry.vault_receipts(own, {"since": 0, **cursor})
            paged += part["receipts"]
            if not part["more"]:
                break
            cursor = {"after_job": paged[-1]["job_id"], "after_request": paged[-1]["request_id"]}
        assert paged == rows
        monkeypatch.setattr(intake, "RECEIPT_PAGE_SIZE", 200)
        other = Keypair.create_from_uri("//AnotherFundingMiner").ss58_address
        assert entry.vault_receipts(other, {"since": 0}) == {"receipts": [], "more": False}
        assert intake.CollectionIntake(database, NoPlaintext(), "pilot").vault_receipts(own, {"since": 0})["receipts"] == []
        assert entry.vault_receipts(own, {"since": 4_102_444_800})["receipts"] == []
        for invalid in ({}, {"since": "0"}, {"since": 0, "after_job": job["job_id"]}, {"since": 0, "hotkey": other}):
            with pytest.raises(intake.IntakeError):
                entry.vault_receipts(own, invalid)
        assert not pool.sql(
            "select bool_or(has_function_privilege(r,'public.collection_vault_receipts_v1(text,text,bigint,uuid,text,integer)','EXECUTE'))"
            " from unnest(array['anon','authenticated','service_role','public']) r",
            owner=True,
        )
        audit = collection_cli.audit_vault_receipts(rows, vault.identity(), own)
        assert audit["bad_receipts"] == []
        assert [c["request_id"] for c in audit["calls"]] == ["late-bill", "lost-provider", "turn-1", "reward"]
        assert audit["awaiting_receipt"] == [
            {"job_id": job["job_id"], "request_id": "break-after", "reserved_at": rows[0]["reserved_at"]}
        ]
        assert audit["calls"][2]["provider_request_id"] == gen_id and audit["calls"][2]["outcome"] == "response"
        # A receipt counts only for the miner, job and request the vault signed it for.
        forged = dict(rows[3], receipt=dict(signed_receipt, document=dict(signed_receipt["document"], standing_request="reward")))
        moved = dict(rows[3], request_id="reward")
        for wrong in (forged, moved):
            assert collection_cli.audit_vault_receipts([wrong], vault.identity(), own)["bad_receipts"]
        assert len(collection_cli.audit_vault_receipts(rows, vault.identity(), other)["bad_receipts"]) == 4
        assert (
            entry.revoke(miner.ss58_address, response["registration_id"])["status"]
            == "revoked"
        )
        fresh = contracts.build_signed_request(
            scope=signed["scope"],
            round_id=signed["round_id"],
            hotkey=signed["hotkey"],
            body=dict(signed["body"], terms_sha256=intake.POOL_TERMS_BY_RATE[13000][1]),
            timestamp=2,
            sign_message=lambda message: miner.sign(message).hex(),
        )
        new_envelope = seal_funding(
            registration(fresh),
            vault.identity(),
            lambda prompt: keys[
                (
                    "openrouter_management_key"
                    if "ownership" in prompt
                    else "openrouter_api_key"
                )
            ],
            paid=True,
        )
        assert (
            entry.register(fresh, miner.ss58_address, new_envelope, published=fixed_terms(13000))["status"]
            == "enrolled"
        )
        award = claim(
            pool,
            "standing-vault-new-award",
            models=(model,) * 4,
            cost=10000,
            token=lease,
            routes={model: tag},
        )
        assert award["reward_rate_bps"] == 13000
        award.update(lease_token=token)
        m.job = award
        m.model_call(
            "new-reward",
            dict(params, messages=[{"role": "user", "content": "reward-new"}]),
        )
        assert pool.finish(award, lease)["status"] == "accepted"
        assert (
            pool.sql(
                "select price_microusd from public.collection_jobs where job_id=%s",
                (award["job_id"],),
                owner=True,
            )
            == 13
        )
        # A completed provider POST can be invisible to the caller. Drop the
        # response after the real TLS vault replies, before the caller sees it.
        lost = claim(
            pool, "standing-vault-lost-reply", models=(model,) * 4,
            cost=10000, token=lease, routes={model: tag},
        )
        m.job = dict(lost, lease_token=token)
        message = dict(params, messages=[{"role": "user", "content": "lost-vault-reply"}])
        sent = len(wires)
        original_post = httpx.Client.post
        completed = []

        def lose_reply(session, endpoint, **kwargs):
            result = original_post(session, endpoint, **kwargs)
            if endpoint == url + "/v1/standing/call":
                assert result.status_code == 200
                completed.append(result.json()["receipt"]["document"]["generation_id"])
                raise httpx.ReadTimeout("caller lost the vault response")
            return result

        with monkeypatch.context() as patch:
            patch.setattr(httpx.Client, "post", lose_reply)
            with pytest.raises(CollectionCallError, match="reservation retained"):
                m.model_call("unseen", message)
            with pytest.raises(CollectionCallError):
                m.model_call("unseen", message)
        assert completed == ["gen-standing-unseen"] and len(wires) == sent + 1
        missing = pool.sql(
            "select jsonb_build_object('hash',c.request_hash,'receipt',d.receipt,'bill',r.cost_microusd,"
            "'provider_id',r.provider_id) from public.collection_calls c "
            "join public.collection_vault_dispatches d using(job_id,request_id) "
            "join public.collection_call_receipts r using(job_id,request_id) "
            "where c.job_id=%s and c.request_id='unseen' and r.http_status=0",
            (lost["job_id"],), owner=True,
        )
        assert missing["receipt"] is missing["bill"] is missing["provider_id"] is None
        private = WorkflowJournal(m.objects, lost["batch_id"], lost["job_id"]).read_interrupted_call(
            "unseen", missing["hash"]
        )
        assert private["body_state"] == "unavailable" and private["body_b64"] is None
        assert private["vault_receipt"] is None and private["provider_generation_id"] is None
        assert pool.rpc("finish", lost["job_id"], lease, "failed",
                        Json({"reason": "unresolved_test_call"}), None, None)["status"] == "failed"
        shown = collection_cli.audit_vault_receipts(entry.vault_receipts(own, {"since": 0})["receipts"],
                                                     vault.identity(), own)
        assert any(r["job_id"] == lost["job_id"] and r["request_id"] == "unseen"
                   for r in shown["awaiting_receipt"])
        assert all(r["job_id"] != lost["job_id"] for r in shown["calls"])

        limited = claim(
            pool, "standing-vault-throttle", models=(model,) * 4,
            cost=10000, token=lease, routes={model: tag},
        )
        m.job = dict(limited, lease_token=token)
        with pytest.raises(CollectionCallError, match="unavailable or unverified"):
            m.model_call("limited", dict(params, messages=[{"role": "user", "content": "throttled"}]))
        row = pool.sql(
            "select jsonb_build_object('hash',c.request_hash,'receipt',d.receipt,'bill',r.cost_microusd) "
            "from public.collection_calls c join public.collection_vault_dispatches d using(job_id,request_id) "
            "join public.collection_call_receipts r using(job_id,request_id) "
            "where c.job_id=%s and c.request_id='limited' and r.http_status=429",
            (limited["job_id"],), owner=True,
        )
        journal = WorkflowJournal(m.objects, limited["batch_id"], limited["job_id"])
        private = journal.read_interrupted_call("limited", row["hash"])
        assert row["bill"] is None and private["vault_receipt"] == row["receipt"]
        assert private["response_sha256"] == row["receipt"]["document"]["response_sha256"]
        assert base64.b64decode(private["body_b64"]) == rejection
    gateway.close()
    database.close()
