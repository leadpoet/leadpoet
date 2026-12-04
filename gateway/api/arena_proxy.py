"""Thin public proxy to the standalone Lab Arena sidecar.

The gateway owns no Arena state or competition logic. It only exposes the
sidecar on the existing public gateway address. Arena runners can use the
sidecar loopback/private address directly.
"""

from __future__ import annotations

import ipaddress
import json
import os
import re
import ssl
import threading
import time
from collections import OrderedDict
from typing import Mapping

import anyio
import httpx
from fastapi import APIRouter, HTTPException, Request, Response
from starlette.requests import ClientDisconnect

from lab_arena import operations, training_input, training_observations


router = APIRouter(prefix="/arena", tags=["agent-competition"])
testnet_router = APIRouter(prefix="/testnet/arena", tags=["agent-competition-testnet"])

_MAX_REQUEST_BYTES = 1_100_000
# A completion can contain the judge's accepted 2 MiB scoring output plus the
# small signed-request wrapper. The sidecar performs the exact schema checks.
_MAX_COMPLETION_REQUEST_BYTES = (2 * 1_048_576) + 65_536
_MAX_TRAJECTORY_REQUEST_BYTES = 64 * 1024
_MAX_VALIDATOR_EVENTS_REQUEST_BYTES = 32 * 1024
# The two mainnet API ports are reserved for release overlap.  A deployment
# selects one port for this process before it starts; the testnet destination
# remains fixed and cannot fall back to mainnet.
_MAIN_SIDECAR_PORT = os.environ.get("LAB_ARENA_PROXY_MAIN_PORT", "8792")
if _MAIN_SIDECAR_PORT not in {"8792", "8794"}:
    raise RuntimeError("Arena proxy main port is not an approved loopback port")
_SIDECAR_URL = "http://127.0.0.1:" + _MAIN_SIDECAR_PORT
_TESTNET_SIDECAR_URL = "http://127.0.0.1:8793"
_FORWARDED_REQUEST_HEADERS = ("content-type", "x-lab-arena-lease")
_FORWARDED_RESPONSE_HEADERS = (
    "content-type",
    "cache-control",
    "x-content-type-options",
    "retry-after",
)

_HANDOFF_ROUTES = {"v1/current": "current", "v1/runs/claim": "claim", "v1/weight-state": "weights"}
_HANDOFF_STATUSES = {"leased", "no_pending", "no_free_slot", "paused", "stage_closed", "cache_busy", "request_id_reused", "rejected"}
_AUTHENTICATED_CLAIM_DENIALS = {
    "hotkey_banned", "round_ended", "runner_hotkey_unregistered",
    "runner_validator_required", "runner_stake_below_minimum",
    "runner_benchmark_eligibility_unavailable", "declared_parallelism_invalid",
}
_HANDOFF_LAST_LOGGED: OrderedDict = OrderedDict()
_HANDOFF_LOG_WINDOW = 0.0
_HANDOFF_LOG_COUNT = 0
_SIDECAR_SSL_CONTEXT = None
_SIDECAR_SSL_CONTEXT_LOCK = threading.Lock()
_PROVIDER_READ_TIMEOUT_SECONDS = (
    operations.BUDGET_ADMISSION_MAX_SECONDS
    + max(operation.timeout_seconds for operation in operations.OPERATIONS.values())
    + operations.PROVIDER_BILLING_RECONCILIATION_SECONDS
    + operations.PROVIDER_API_TIMEOUT_GRACE_SECONDS
)
# Training captures queue behind the Arena's two-wide capture limiter, so a
# burst of validator uploads waits far longer than it is served. The generic
# 150s deadline cut that queue: the proxy returned 503 while the Arena logged
# 499 and dropped the still-queued capture, losing the run's training input.
# Give the capture routes a deadline that covers the observed queue, and keep
# it well inside the lease TTL that makes a late capture worthless anyway.
_CAPTURE_READ_TIMEOUT_SECONDS = 600.0
_CAPTURE_ROUTE_SUFFIXES = frozenset(
    {"training-input", "training-observations", "training-observation-segments"}
)


def _sidecar_ssl_context() -> ssl.SSLContext:
    global _SIDECAR_SSL_CONTEXT
    # HTTPX builds the default certifi context for every new client, even for
    # plain-HTTP loopback. Configure trust once and do not mutate it; each
    # request still gets its own client, cookies, and TCP connection.
    if _SIDECAR_SSL_CONTEXT is None:
        with _SIDECAR_SSL_CONTEXT_LOCK:
            if _SIDECAR_SSL_CONTEXT is None:
                _SIDECAR_SSL_CONTEXT = httpx.create_ssl_context(trust_env=False)
    return _SIDECAR_SSL_CONTEXT


def _handoff_log_due(key: tuple) -> bool:
    """Bound repeated observations, storage and public traffic amplification."""
    global _HANDOFF_LOG_WINDOW, _HANDOFF_LOG_COUNT
    now = time.monotonic()
    if now - _HANDOFF_LOG_WINDOW >= 60:
        _HANDOFF_LOG_WINDOW, _HANDOFF_LOG_COUNT = now, 0
    # Up to 120 observations per minute, regardless of supplied peers or agents.
    if _HANDOFF_LOG_COUNT >= 120 or now - _HANDOFF_LAST_LOGGED.get(key, float("-inf")) < 30:
        return False
    _HANDOFF_LAST_LOGGED[key] = now
    _HANDOFF_LAST_LOGGED.move_to_end(key)
    if len(_HANDOFF_LAST_LOGGED) > 256:
        _HANDOFF_LAST_LOGGED.popitem(last=False)
    _HANDOFF_LOG_COUNT += 1
    return True


def _log_handoff(request: Request, path: str, body: bytes, upstream: httpx.Response | None) -> None:
    # Observation must never change the original response or retry behavior.
    try:
        _log_handoff_impl(request, path, body, upstream)
    except Exception:
        pass


def _log_handoff_impl(request: Request, path: str, body: bytes, upstream: httpx.Response | None) -> None:
    """Correlate polling with verified actors, never with signed/private bodies.

    This is observation only. The sidecar remains the sole authorization source.
    A peer address is transport evidence, not a validator identity.
    """
    route = _HANDOFF_ROUTES.get(path)
    if route is None or request.method != ("GET" if route == "current" else "POST"):
        return
    http_status = upstream.status_code if upstream is not None else 503
    status, code, hotkey = "upstream_unavailable", "-", "-"
    if upstream is not None:
        status = "ok" if http_status == 200 else "http_error"
        if (route == "claim" or http_status != 200) and len(upstream.content) <= 65_536:
            try:
                # Successful claims can contain private ICPs. Read only the
                # response classification; no content is formatted into logs.
                value = upstream.json()
            except (ValueError, UnicodeError, RecursionError):
                value = None
            if isinstance(value, dict):
                value_status, value_code = value.get("status"), value.get("code")
                if isinstance(value_status, str) and value_status in _HANDOFF_STATUSES:
                    status = value_status
                if isinstance(value_code, str) and value_code in _AUTHENTICATED_CLAIM_DENIALS:
                    code = value_code
        verified = http_status == 200 or (
            route == "claim" and code in _AUTHENTICATED_CLAIM_DENIALS
        )
        if route != "current" and verified and len(body) <= 4096:
            try:
                envelope = json.loads(body)
            except (ValueError, UnicodeError, RecursionError):
                envelope = None
            candidate = envelope.get("hotkey") if isinstance(envelope, dict) else None
            if isinstance(candidate, str) and re.fullmatch(r"[1-9A-HJ-NP-Za-km-z]{46,48}", candidate):
                hotkey = candidate
    try:
        peer = str(ipaddress.ip_address(request.client.host)) if request.client else "-"
    except ValueError:
        peer = "-"
    agent = request.headers.get("user-agent", "")
    agent_class = next((name for name in ("python-httpx", "Python-urllib", "python-requests") if agent.startswith(name + "/")), "other")
    if not _handoff_log_due((route, http_status, status, code, hotkey, peer, agent_class)):
        return
    print(
        "arena_handoff observed_at=%d route=%s http_status=%s status=%s code=%s hotkey=%s peer=%s client=%s"
        % (int(time.time()), route, http_status, status, code, hotkey, peer, agent_class),
        flush=True,
    )


def _arena_enabled() -> bool:
    return os.environ.get("LAB_ARENA_MODE", "off").strip().lower() in {
        "shadow",
        "live",
    }


def _is_public_benchmark_path(arena_path: str) -> bool:
    parts = arena_path.split("/")
    return (
        len(parts) == 4
        and parts[:2] == ["v1", "rounds"]
        and parts[2] not in {"", ".", ".."}
        and parts[3] == "benchmark"
    )


def _is_public_results_path(arena_path: str) -> bool:
    parts = arena_path.split("/")
    return (
        len(parts) == 5
        and parts[:2] == ["v1", "rounds"]
        and parts[2] not in {"", ".", ".."}
        and parts[3] == "results"
        and parts[4] not in {"", ".", ".."}
    )


def _is_public_round_detail_path(arena_path: str) -> bool:
    parts = arena_path.split("/")
    return (
        len(parts) == 3
        and parts[:2] == ["v1", "rounds"]
        and parts[2] not in {"", ".", ".."}
    )


def _is_public_submissions_path(arena_path: str) -> bool:
    parts = arena_path.split("/")
    return (
        len(parts) == 4
        and parts[:2] == ["v1", "rounds"]
        and parts[2] not in {"", ".", ".."}
        and parts[3] == "submissions"
    )


def _is_public_source_code_path(arena_path: str) -> bool:
    parts = arena_path.split("/")
    return (
        len(parts) == 4
        and parts[:2] == ["v1", "submissions"]
        and parts[2] not in {"", ".", ".."}
        and parts[3] == "code"
    )


def _check_declared_body_size(request: Request, limit: int) -> None:
    declared = request.headers.get("content-length")
    if declared is not None:
        try:
            if int(declared) > limit:
                raise HTTPException(status_code=413, detail="body too large")
        except ValueError as exc:
            raise HTTPException(status_code=400, detail="content-length invalid") from exc


async def _bounded_body(request: Request, *, limit: int = _MAX_REQUEST_BYTES) -> bytes:
    _check_declared_body_size(request, limit)
    chunks: list[bytes] = []
    size = 0
    try:
        async for chunk in request.stream():
            size += len(chunk)
            if size > limit:
                raise HTTPException(status_code=413, detail="body too large")
            chunks.append(chunk)
    except ClientDisconnect as exc:
        raise HTTPException(status_code=400, detail="request body incomplete") from exc
    return b"".join(chunks)


async def _request_sidecar(
    method: str,
    path: str,
    *,
    query: str,
    body: bytes,
    headers: Mapping[str, str],
    testnet: bool = False,
) -> httpx.Response:
    parts = path.split("/")
    run_route = len(parts) == 4 and parts[:2] == ["v1", "runs"]
    provider_call = method == "POST" and run_route and parts[3] == "provider"
    capture_call = method == "POST" and run_route and parts[3] in _CAPTURE_ROUTE_SUFFIXES
    # Match the validator's bounded admission, execution, billing and grace
    # window from the operation table, including native Responses calls.
    # Training captures get the capture deadline so a queued upload is not
    # discarded mid-flight. Other routes retain their existing deadline; no
    # paid request is retried here.
    if provider_call:
        read_timeout = _PROVIDER_READ_TIMEOUT_SECONDS
    elif capture_call:
        read_timeout = _CAPTURE_READ_TIMEOUT_SECONDS
    else:
        read_timeout = 150.0
    timeout = httpx.Timeout(connect=3.0, read=read_timeout, write=30.0, pool=3.0)
    async with httpx.AsyncClient(
        timeout=timeout,
        follow_redirects=False,
        trust_env=False,
        verify=_sidecar_ssl_context(),
    ) as client:
        return await client.request(
            method,
            "%s/arena/%s" % (_TESTNET_SIDECAR_URL if testnet else _SIDECAR_URL, path),
            params=query,
            content=body,
            headers=dict(headers),
        )


async def _capture_sidecar_request(request: Request, arena_path: str, **kwargs) -> httpx.Response:
    """Close abandoned capture transports so sidecar admission sees disconnect.

    The caller has fully read the body. The sidecar already drops queued work
    on disconnect and shields admitted storage writes until they finish.
    """
    upstream = None
    error = None
    disconnected = False

    async def forward() -> None:
        nonlocal upstream, error
        try:
            upstream = await _request_sidecar(request.method, arena_path, **kwargs)
        except BaseException as exc:
            error = exc
        finally:
            group.cancel_scope.cancel()

    async def watch_disconnect() -> None:
        nonlocal disconnected
        while True:
            message = await request.receive()
            if message["type"] == "http.disconnect":
                disconnected = True
                group.cancel_scope.cancel()
                return

    async with anyio.create_task_group() as group:
        group.start_soon(watch_disconnect)
        group.start_soon(forward)
    if disconnected:
        raise HTTPException(status_code=499, detail="client disconnected")
    if error is not None:
        raise error
    return upstream


@router.api_route("/{arena_path:path}", methods=("GET", "POST"))
async def proxy_arena_request(arena_path: str, request: Request) -> Response:
    if not _arena_enabled():
        raise HTTPException(status_code=404, detail="agent competition is disabled")
    return await _proxy_request(arena_path, request)


@testnet_router.api_route("/{arena_path:path}", methods=("GET", "POST"))
async def proxy_testnet_request(arena_path: str, request: Request) -> Response:
    # An explicit operator switch and a fixed loopback destination keep testnet
    # requests out of the mainnet service. Never fall back if testnet is down.
    if os.environ.get("LAB_ARENA_TESTNET_ENABLED", "false").strip().lower() != "true":
        raise HTTPException(status_code=404, detail="testnet competition is disabled")
    # ASGI has decoded the path once. A residual percent could be decoded again
    # by an upstream client and must not bypass the exact benchmark guard.
    if "%" in arena_path:
        raise HTTPException(status_code=404, detail="arena path invalid")
    if request.method == "GET" and _is_public_benchmark_path(arena_path):
        raise HTTPException(status_code=403, detail="testnet benchmark is private")
    if request.method == "GET" and _is_public_results_path(arena_path):
        raise HTTPException(status_code=403, detail="testnet results are private")
    if request.method == "GET" and (
        _is_public_round_detail_path(arena_path)
        or _is_public_submissions_path(arena_path)
        or _is_public_source_code_path(arena_path)
    ):
        raise HTTPException(status_code=403, detail="testnet evaluation is private")
    # Temporary compatibility boundary: the current testnet worker predates
    # publication-gated results, source, and finalist projections. Remove these
    # GET guards together only after that worker is upgraded and verified.
    return await _proxy_request(arena_path, request, testnet=True)


@router.head("/v1/runs/{run_id}/training-observations")
async def proxy_observation_head(run_id: str, request: Request) -> Response:
    return await proxy_arena_request("v1/runs/%s/training-observations" % run_id, request)


@testnet_router.head("/v1/runs/{run_id}/training-observations")
async def proxy_testnet_observation_head(run_id: str, request: Request) -> Response:
    return await proxy_testnet_request("v1/runs/%s/training-observations" % run_id, request)


async def _proxy_request(arena_path: str, request: Request, *, testnet: bool = False) -> Response:
    if (
        not arena_path
        or any(ord(char) < 32 or ord(char) == 127 for char in arena_path)
        or any(part in {"", ".", ".."} for part in arena_path.split("/"))
    ):
        raise HTTPException(status_code=404, detail="arena path invalid")

    parts = arena_path.split("/")
    observation_verification = (
        request.method == "HEAD" and len(parts) == 4
        and parts[:2] == ["v1", "runs"] and parts[3] == "training-observations"
        and "if-match" in request.headers
    )
    observation_upload = (
        request.method == "POST" and len(parts) == 4
        and parts[:2] == ["v1", "runs"] and parts[3] == "training-observations"
    )
    # The segmented upload route carries the same private capture payload but
    # authorizes per segment in the Arena handler, so it is bounded here only.
    segment_upload = (
        request.method == "POST" and len(parts) == 4
        and parts[:2] == ["v1", "runs"]
        and parts[3] == "training-observation-segments"
    )
    request_limit = (
        _MAX_COMPLETION_REQUEST_BYTES
        if request.method == "POST"
        and len(parts) == 4
        and parts[:2] == ["v1", "runs"]
        and parts[3] == "complete"
        else _MAX_TRAJECTORY_REQUEST_BYTES
        if request.method == "POST"
        and len(parts) == 4
        and parts[:2] == ["v1", "runs"]
        and parts[3] == "trajectory"
        else training_observations.MAX_OBJECT_BYTES
        if observation_upload
        else training_observations.MAX_SEGMENT_BYTES
        if segment_upload
        else training_input.MAX_INPUT_BYTES
        if request.method == "POST"
        and len(parts) == 4
        and parts[:2] == ["v1", "runs"]
        and parts[3] == "training-input"
        else _MAX_VALIDATOR_EVENTS_REQUEST_BYTES
        if request.method == "POST" and arena_path == "v1/validators/events"
        else _MAX_REQUEST_BYTES
    )
    if observation_upload:
        _check_declared_body_size(request, request_limit)
        lease_token = request.headers.get("x-lab-arena-lease", "")
        if not re.fullmatch(r"[0-9a-f]{64}", lease_token):
            raise HTTPException(status_code=401, detail="lease token invalid")
        # Read-only final-write ownership check before buffering private data.
        # The upload handler rechecks authority after the body arrives.
        try:
            authority = await _request_sidecar(
                "HEAD", arena_path, query="", body=b"",
                headers={"x-lab-arena-lease": lease_token,
                         "x-lab-arena-observation-intent": "final-write"},
                **({"testnet": True} if testnet else {}),
            )
        except httpx.HTTPError as exc:
            raise HTTPException(status_code=503, detail="agent competition is unavailable") from exc
        if authority.status_code != 204:
            if 200 <= authority.status_code < 300:
                raise HTTPException(status_code=503, detail="agent competition is unavailable")
            return _upstream_response(authority)
    body = await _bounded_body(request, limit=request_limit)
    request_headers = {
        name: request.headers[name]
        for name in _FORWARDED_REQUEST_HEADERS
        if name in request.headers
    }
    if not testnet and request.method == "POST" and arena_path == "v1/collection/vault/consume":
        proof = request.headers.get("x-sn71-standing-reservation")
        if proof is not None:
            request_headers["x-sn71-standing-reservation"] = proof
    if observation_verification:
        request_headers["if-match"] = request.headers["if-match"]
    try:
        capture_request = observation_verification or (
            request.method == "POST" and len(parts) == 4
            and parts[:2] == ["v1", "runs"] and parts[3] in _CAPTURE_ROUTE_SUFFIXES
        )
        kwargs = dict(query=request.url.query, body=body, headers=request_headers,
                      **({"testnet": True} if testnet else {}))
        if capture_request:
            upstream = await _capture_sidecar_request(request, arena_path, **kwargs)
        else:
            upstream = await _request_sidecar(request.method, arena_path, **kwargs)
    except httpx.HTTPError as exc:
        if not testnet:
            _log_handoff(request, arena_path, body, None)
        raise HTTPException(status_code=503, detail="agent competition is unavailable") from exc
    if not testnet:
        _log_handoff(request, arena_path, body, upstream)
    return _upstream_response(upstream, observation_verification=observation_verification)


def _upstream_response(upstream: httpx.Response, *, observation_verification: bool = False) -> Response:
    response_headers = {
        name: upstream.headers[name]
        for name in _FORWARDED_RESPONSE_HEADERS
        if name in upstream.headers
    }
    if observation_verification and "etag" in upstream.headers:
        response_headers["etag"] = upstream.headers["etag"]
    return Response(
        content=upstream.content,
        status_code=upstream.status_code,
        headers=response_headers,
    )
