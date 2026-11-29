"""Real signed funding, TLS vault, reservation and settlement. Replace network providers only."""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from uuid import uuid4
from types import SimpleNamespace
import json

import pytest
from fastapi.testclient import TestClient
from lab_arena.api import create_app
from lab_arena.service import ArenaService
from bittensor_wallet import Keypair

from lab_arena import (
    broker,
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
    _openrouter_provider,
    _serving,
    _tls_vault,
    TOKEN,
    DEPLOYMENT,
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


def test_native_vault_reservation_and_verified_cost(pool, monkeypatch):
    migrate(pool)
    install_governor(pool)
    with pool.driver.connect(**pool.dsn) as conn, conn.cursor() as q:
        q.execute("SET ROLE rate_test_migrator")
        q.execute(
            (
                Path(__file__).parents[2] / "scripts/782-standing-vault-dispatch.sql"
            ).read_text()
        )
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
    monkeypatch.setattr(funding, "route_prices", lambda m, r, minute: price)
    _base(monkeypatch)
    network = _openrouter_provider()
    gen_id = "gen-standing-123"
    wires = []
    authorizations = []

    service = object.__new__(ArenaService)
    service._store = SimpleNamespace(_transport=database)
    gateway = TestClient(create_app(service))
    assert (
        gateway.post("/arena/v1/collection/vault/consume", json={}).status_code == 403
    )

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
            if wires[-1]["messages"][0]["content"] == "interrupted":
                raise UpstreamError("provider_interrupted")
            assert headers["authorization"] == "Bearer " + OPENROUTER_KEY
            assert headers["x-openrouter-metadata"] == "enabled"
            return UpstreamResponse(
                200,
                [],
                json.dumps(
                    {
                        "id": gen_id,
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
        if path == "/api/v1/generation?id=" + gen_id:
            return UpstreamResponse(
                200,
                [],
                json.dumps({"data": {"id": gen_id, "total_cost": 0.000010}}).encode(),
            )
        return network(method, host, path, headers, body, timeout, max_bytes)

    vault, tls = _tls_vault(upstream)
    with _serving(make_handler(vault), tls) as (_, url):
        client = VaultClient(dict(DEPLOYMENT, url=url), TOKEN)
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
        response = entry.register(signed, miner.ss58_address, sealed)
        assert response["status"] == "enrolled"
        token = "test-lease"
        lease = store.hash_lease_token(token)
        assert capacity(pool)
        job = claim(
            pool,
            "standing-vault-test",
            models=(model,) * 4,
            cost=1_000_000,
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
    gateway.close()
    database.close()
