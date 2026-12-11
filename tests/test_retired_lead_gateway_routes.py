"""Protect Arena-facing epoch reads while retiring the old lead pipeline."""
from __future__ import annotations

import ast
from pathlib import Path
import sys
from types import ModuleType

from fastapi import FastAPI
from fastapi.testclient import TestClient

from gateway.api import epoch

ROOT = Path(__file__).resolve().parents[1]


def test_chain_epoch_reads_survive_without_a_lead_database(monkeypatch):
    from gateway.utils.epoch import HistoricalEpochUnavailable

    chain = ModuleType("gateway.utils.epoch")

    async def status():
        return {"epoch": 123, "ready": True}

    async def context():
        return object(), 123

    async def info(epoch_id):
        return {"epoch": epoch_id}

    chain.get_epoch_authority_status_async = status
    chain.get_current_epoch_context_async = context
    chain.get_current_epoch_info_from_snapshot = lambda value: {"epoch": 123}
    chain.get_epoch_info_async = info
    chain.HistoricalEpochUnavailable = HistoricalEpochUnavailable
    monkeypatch.setitem(sys.modules, "gateway.utils.epoch", chain)
    app = FastAPI()
    app.include_router(epoch.router)
    with TestClient(app) as client:
        state = client.get("/epoch/state")
        assert state.status_code == 200
        assert state.json() == {"epoch": 123, "ready": True}
        assert state.headers["cache-control"] == "private, no-store"
        assert client.get("/epoch/current").json()["current_epoch_id"] == 123
        assert client.get("/epoch/123/info").json() == {"epoch": 123}
        assert client.get("/epoch/123/leads").status_code == 404


def test_asking_for_a_historical_epoch_is_a_client_error_not_a_server_error(monkeypatch):
    from gateway.utils.epoch import HistoricalEpochUnavailable

    chain = ModuleType("gateway.utils.epoch")

    async def info(epoch_id):
        raise HistoricalEpochUnavailable(
            "historical epoch details require the persisted boundary ledger"
        )

    chain.get_epoch_info_async = info
    chain.HistoricalEpochUnavailable = HistoricalEpochUnavailable
    monkeypatch.setitem(sys.modules, "gateway.utils.epoch", chain)
    app = FastAPI()
    app.include_router(epoch.router)
    with TestClient(app) as client:
        response = client.get("/epoch/41/info")
    assert response.status_code == 404
    # The public endpoint must not echo internal failure text.
    assert "boundary ledger" not in response.text


def test_an_epoch_read_failure_is_a_server_error_without_internal_detail(monkeypatch):
    from gateway.utils.epoch import HistoricalEpochUnavailable

    chain = ModuleType("gateway.utils.epoch")

    async def info(epoch_id):
        raise RuntimeError("subtensor endpoint wss://internal-host:9944 refused")

    chain.get_epoch_info_async = info
    chain.HistoricalEpochUnavailable = HistoricalEpochUnavailable
    monkeypatch.setitem(sys.modules, "gateway.utils.epoch", chain)
    app = FastAPI()
    app.include_router(epoch.router)
    with TestClient(app) as client:
        response = client.get("/epoch/123/info")
    assert response.status_code == 500
    assert "internal-host" not in response.text


def test_gateway_cannot_start_or_register_the_retired_lead_pipeline():
    # Inspect the real bootstrap without connecting to credentials or the chain.
    tree = ast.parse((ROOT / "gateway/main.py").read_text())
    imports = [node for node in ast.walk(tree) if isinstance(node, ast.ImportFrom)]
    assert not any(node.module == "gateway.tasks.epoch_monitor" for node in imports)
    assert not any(node.module == "gateway.api" and any(alias.name in {"validate", "submit", "manifest"} for alias in node.names) for node in imports)
    routers = {
        ast.unparse(node.args[0])
        for node in ast.walk(tree)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
        and node.func.attr == "include_router" and node.args
    }
    assert {"arena_proxy_router", "arena_testnet_proxy_router", "epoch.router"} <= routers
    assert "validate.router" not in routers
    assert "submit.router" not in routers
    assert "manifest.router" not in routers
    assert not any(isinstance(node, ast.Name) and node.id == "EpochMonitor" for node in ast.walk(tree))
    source = (ROOT / "gateway/main.py").read_text()
    assert '"/presign"' not in source
    assert "attest.router" not in source
    assert "attestation.router" in source


def test_gateway_does_not_start_retired_relational_audit_jobs():
    tree = ast.parse((ROOT / "gateway/main.py").read_text())
    imports = [node for node in ast.walk(tree) if isinstance(node, ast.ImportFrom)]
    retired_modules = {
        "gateway.tasks.anchor",
        "gateway.tasks.checkpoints",
    }
    assert not retired_modules.intersection(
        node.module for node in imports if node.module is not None
    )

    called_names = {
        node.func.id
        for node in ast.walk(tree)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
    }
    assert "daily_anchor_task" not in called_names
    assert "checkpoint_task" not in called_names


def test_current_epoch_is_unavailable_not_broken_and_names_nothing_internal(monkeypatch):
    """An unreadable chain/cutover authority is a 503 that leaks no internals.

    Observed 2026-12-11: GET /epoch/current answered 500 after ~32s when the
    durable cutover authority RPC did not come back, and echoed the raw
    exception text to an unauthenticated caller. Its two siblings in this file
    already get both halves right -- /epoch/state answers 503 for the same
    condition, /epoch/{id}/info deliberately suppresses the internal text.
    """
    from Leadpoet.utils.subnet_epoch import SubnetEpochError

    chain = ModuleType("gateway.utils.epoch")

    async def context():
        raise SubnetEpochError(
            "durable epoch namespace state database is unavailable"
        )

    chain.get_current_epoch_context_async = context
    chain.get_current_epoch_info_from_snapshot = lambda value: {}
    monkeypatch.setitem(sys.modules, "gateway.utils.epoch", chain)
    app = FastAPI()
    app.include_router(epoch.router)
    with TestClient(app) as client:
        response = client.get("/epoch/current")

    assert response.status_code == 503
    detail = response.json()["detail"]
    assert detail == "Authoritative subnet epoch state unavailable."
    assert "database" not in detail


def test_an_unexpected_current_epoch_failure_still_says_nothing_internal(monkeypatch):
    chain = ModuleType("gateway.utils.epoch")

    async def context():
        raise RuntimeError("postgrest://user:hunter2@internal-host timed out")

    chain.get_current_epoch_context_async = context
    chain.get_current_epoch_info_from_snapshot = lambda value: {}
    monkeypatch.setitem(sys.modules, "gateway.utils.epoch", chain)
    app = FastAPI()
    app.include_router(epoch.router)
    with TestClient(app) as client:
        response = client.get("/epoch/current")

    assert response.status_code == 500
    assert response.json()["detail"] == "Failed to get current epoch."
