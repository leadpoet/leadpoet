"""``/arena/v1`` routes (labarena.md section 14): a thin FastAPI layer over
``ArenaService``. Every miner and runner request is a signed canonical Arena
document validated by the service; bodies are size-bounded here.
"""

from __future__ import annotations

import json
from datetime import date
from functools import partial
from typing import Any, Optional

import anyio
from anyio import to_thread
from fastapi import FastAPI, Header, HTTPException, Path, Query, Request
from fastapi.responses import JSONResponse, Response
from starlette.concurrency import run_in_threadpool

from lab_arena import contracts, source_bundle, telemetry, trajectory, training_input, training_observations, validator_events
from lab_arena.contracts import ArenaContractError
from lab_arena.service import ArenaService, ServiceError
from lab_arena.store import ArenaStoreUnavailable

MAX_JSON_BODY_BYTES = 1_048_576

# Provider calls hold their worker for the whole upstream model call, so they
# are bounded separately from every other route.
PROVIDER_WORKER_LIMIT = 32
# Workers that must stay available to the non-provider routes while the
# provider leg is at its limit. AnyIO's default pool is 40, which would leave
# a reserve of 8; measured non-provider demand during a provider burst reaches
# 10-20 concurrent workers, so the reserve is sized explicitly instead of
# being whatever the default pool happens to leave over.
NON_PROVIDER_WORKER_RESERVE = 32
# Full input snapshots do CPU-heavy privacy, hashing and compression work.
# Bound active captures independently of the default pool to preserve control
# worker permits. Extra capture threads can increase CPU contention; this
# limit does not guarantee capture latency or bound queued request memory.
TRAINING_INPUT_WORKER_LIMIT = 2
# Segment storage and final verification both perform full privacy/hash scans.
# Bound these together without consuming control-route worker permits.
# Sized from demand rather than from caution: on 2026-11-10 the lane served
# ~2,800 uploads in an hour (~0.8/s) against a real service time of 1-3.5s,
# which needs ~2 permits just to break even — i.e. the old ceiling of 2 ran at
# 100% utilisation, where a queue stops draining and never recovers. Six
# permits put the same demand near 40% utilisation, and still leave the 32
# control-route workers of NON_PROVIDER_WORKER_RESERVE untouched.
TRAINING_OBSERVATION_WORKER_LIMIT = 6
# The storage-confirmation check (HEAD with If-Match) is the runner's last
# resort after its final upload has already failed twice: it asks whether the
# bytes landed anyway, and a refusal here is how a run record is LOST rather
# than merely delayed. Sharing the permits above makes that check unavailable
# exactly when it is needed — observed 2026-11-19 and again 2026-11-22, when
# five checks were refused `lease_expired` because the claim ran out while the
# check queued behind the slow uploads it existed to rescue. It therefore gets
# its own small reserve. Demand is two orders of magnitude below the uploads
# (94 checks against 13,498 segments in the busiest 3.5h observed on
# 2026-11-22, p50 416 ms), so two permits leave it near 1% utilisation while
# adding negligible CPU contention next to the six above.
TRAINING_OBSERVATION_VERIFY_WORKER_LIMIT = 2
# Public result reads fetch run outputs from the object store, so one slow
# S3 leg holds a worker for the whole call. On 2026-11-04 these reads ran for
# up to 22 minutes each; 12-19 of them were in flight at once and the shared
# pool sat pinned at its 64-worker ceiling for 45 minutes, which starved the
# paid lane (run claims, completions and training capture) as well. Public
# reads are anonymous and retriable, so they get eight separate worker permits
# and queue beyond them without consuming the default pool's worker permits.
# Normal demand is far below this: the busiest hour in the last four days was
# 1,468 reads with a p95 of 3.1 s, about 1.3 concurrent.
PUBLIC_OBJECT_READ_WORKER_LIMIT = 8


def _ensure_worker_pool() -> None:
    """Widen the shared worker pool so the non-provider reserve is real.

    Must be called from an async context (AnyIO 3 and 4 both require one to
    resolve the default limiter). Never shrinks a pool that is already large
    enough.
    """

    limiter = to_thread.current_default_thread_limiter()
    wanted = PROVIDER_WORKER_LIMIT + NON_PROVIDER_WORKER_RESERVE
    if limiter.total_tokens < wanted:
        limiter.total_tokens = wanted


def _refuse_declared_oversize(request: Request, limit: int) -> None:
    """Refuse a body whose declared length exceeds the limit before buffering it."""

    declared = request.headers.get("content-length")
    if declared is not None:
        try:
            if int(declared) > limit:
                raise HTTPException(status_code=413, detail="body too large")
        except ValueError:
            raise HTTPException(status_code=400, detail="content-length invalid")


async def _read_json(
    request: Request,
    *,
    limits: Optional[contracts.StrictLimits] = None,
) -> Any:
    limits = limits or contracts.StrictLimits(
        max_depth=12,
        max_list_items=2048,
        max_object_keys=256,
        max_string_bytes=524_288,
        max_total_bytes=MAX_JSON_BODY_BYTES,
    )
    limit = limits.max_total_bytes
    _refuse_declared_oversize(request, limit)
    chunks = []
    total = 0
    async for chunk in request.stream():
        total += len(chunk)
        if total > limit:
            raise HTTPException(status_code=413, detail="body too large")
        chunks.append(chunk)
    raw = b"".join(chunks)
    try:
        document = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, ValueError):
        raise HTTPException(status_code=400, detail="body is not JSON")
    try:
        contracts.check_strict_document(document, limits)
    except ArenaContractError as exc:
        raise HTTPException(status_code=400, detail=str(exc)[:120])
    return document


def _lease_header(value: Optional[str]) -> str:
    if not value or len(value) != 64 or any(ch not in "0123456789abcdef" for ch in value):
        raise HTTPException(status_code=401, detail="lease token invalid")
    return value


def create_app(service: ArenaService) -> FastAPI:
    app = FastAPI(title="Subnet 71 Lab Arena", version=contracts.ARENA_CONTRACT_VERSION, docs_url=None, redoc_url=None, openapi_url=None)

    # Create this in an async context for AnyIO 3 as well as AnyIO 4. Each app
    # admits at most PROVIDER_WORKER_LIMIT provider calls and keeps
    # NON_PROVIDER_WORKER_RESERVE workers for every other route.
    provider_limiter: Optional[anyio.CapacityLimiter] = None
    training_input_limiter: Optional[anyio.CapacityLimiter] = None
    training_observation_limiter: Optional[anyio.CapacityLimiter] = None
    training_observation_verify_limiter: Optional[anyio.CapacityLimiter] = None
    public_object_read_limiter: Optional[anyio.CapacityLimiter] = None

    def _training_observation_limiter() -> anyio.CapacityLimiter:
        nonlocal training_observation_limiter
        if training_observation_limiter is None:
            _ensure_worker_pool()
            training_observation_limiter = anyio.CapacityLimiter(TRAINING_OBSERVATION_WORKER_LIMIT)
        return training_observation_limiter

    def _training_observation_verify_limiter() -> anyio.CapacityLimiter:
        nonlocal training_observation_verify_limiter
        if training_observation_verify_limiter is None:
            _ensure_worker_pool()
            training_observation_verify_limiter = anyio.CapacityLimiter(
                TRAINING_OBSERVATION_VERIFY_WORKER_LIMIT
            )
        return training_observation_verify_limiter

    def _public_object_read_limiter() -> anyio.CapacityLimiter:
        nonlocal public_object_read_limiter
        if public_object_read_limiter is None:
            _ensure_worker_pool()
            public_object_read_limiter = anyio.CapacityLimiter(
                PUBLIC_OBJECT_READ_WORKER_LIMIT
            )
        return public_object_read_limiter

    async def no_store_public_call(
        call: Any, *args: Any, _worker_limiter: Optional[anyio.CapacityLimiter] = None,
        **kwargs: Any,
    ) -> JSONResponse:
        headers = {
            "Cache-Control": "no-store",
            "X-Content-Type-Options": "nosniff",
        }
        try:
            if _worker_limiter is None:
                content = await run_in_threadpool(call, *args, **kwargs)
            else:
                content = await to_thread.run_sync(
                    partial(call, *args, **kwargs), limiter=_worker_limiter,
                )
        except ServiceError as exc:
            telemetry.note_denial(exc.code)
            if exc.code == "validator_events_rate_limited":
                headers["Retry-After"] = "60"
            if exc.code == "round_opening":
                headers["Retry-After"] = "2"
            return JSONResponse(
                status_code=exc.status,
                content={"status": "rejected", "code": exc.code},
                headers=headers,
            )
        return JSONResponse(content=content, headers=headers)

    async def capture_call(
        request: Request, call: Any, *args: Any,
        worker_limiter: anyio.CapacityLimiter, json_response: bool = True, **kwargs: Any,
    ) -> Any:
        """Drop disconnected queued work; retain active workers until completion."""
        response: Any = None
        error: Optional[BaseException] = None
        disconnected = False

        async def capture() -> None:
            nonlocal response, error
            try:
                # Use the route's capture bound directly for dispatch.
                # Unrelated default-worker demand cannot starve this lane.
                if json_response:
                    response = await no_store_public_call(
                        call, *args, _worker_limiter=worker_limiter, **kwargs,
                    )
                else:
                    response = await to_thread.run_sync(
                        partial(call, *args, **kwargs), limiter=worker_limiter,
                    )
            except BaseException as exc:
                # Preserve the original exception without a group envelope.
                error = exc
            finally:
                group.cancel_scope.cancel()

        async def watch_disconnect() -> None:
            nonlocal disconnected
            # The body is fully consumed. Keep receiving while queued so a
            # paused HTTP transport can observe disconnect, without polling.
            while True:
                message = await request.receive()
                if message["type"] == "http.disconnect":
                    disconnected = True
                    group.cancel_scope.cancel()
                    return

        # Cancellation removes queued work. An admitted synchronous capture
        # remains shielded by the thread pool and retains its permit to finish.
        async with anyio.create_task_group() as group:
            group.start_soon(watch_disconnect)
            group.start_soon(capture)
        if disconnected:
            raise HTTPException(status_code=499, detail="client disconnected")
        if error is not None:
            raise error
        return response

    @app.exception_handler(ServiceError)
    async def _service_error(request: Request, exc: ServiceError) -> JSONResponse:
        telemetry.note_denial(exc.code)
        content = {"status": "rejected", "code": exc.code}
        if exc.code == "submission_rejected:source_contains_credentials" and exc.source_path:
            content["source_path"] = exc.source_path
        if exc.code in {
            "submission_rejected:source_license_missing",
            "submission_rejected:source_license_invalid",
        }:
            content["detail"] = (
                "Include the complete AGPL-3.0 license in LICENSE beside "
                "harness.py. Required text: %s"
                % source_bundle.REQUIRED_LICENSE_REFERENCE
            )
        if exc.code == "submission_replacement_closed":
            content["detail"] = (
                "Queued submissions can be replaced only before "
                "the published submission_replacement_cutoff "
                "and before evaluation starts. The accepted submission is unchanged."
            )
        if exc.code == "submission_replacement_ineligible":
            content["detail"] = "This submission is already under review or evaluation and cannot be replaced."
        if exc.code == "submission_replacement_limit_reached":
            content["detail"] = (
                "Only one replacement attempt is allowed per hotkey per daily round, "
                "even if upload or validation fails. This hotkey has already used its attempt. "
                "The last accepted submission is unchanged."
            )
        admission_route = getattr(request.scope.get("route"), "path", None) in {
            "/arena/v1/submissions/presign",
            "/arena/v1/submissions/{submission_id}/finalize",
        }
        headers = None
        if exc.code == "round_opening":
            headers = {"Retry-After": "2"}
        elif exc.status == 503 and admission_route:
            # Pace the existing signed retry below the six-per-minute intake limit.
            headers = {"Retry-After": "15"}
        return JSONResponse(status_code=exc.status, content=content, headers=headers)

    @app.exception_handler(ArenaContractError)
    async def _contract_error(request: Request, exc: ArenaContractError) -> JSONResponse:
        telemetry.note_denial("contract")
        return JSONResponse(status_code=400, content={"status": "rejected", "code": "contract:%s" % str(exc)[:100]})

    @app.exception_handler(ArenaStoreUnavailable)
    async def _store_unavailable(request: Request, exc: ArenaStoreUnavailable) -> JSONResponse:
        telemetry.note_denial("arena_store_unavailable", error=exc)
        return JSONResponse(
            status_code=503,
            content={"status": "unavailable", "code": "arena_store_unavailable"},
            headers={
                "Cache-Control": "no-store",
                "X-Content-Type-Options": "nosniff",
                "Retry-After": "1",
            },
        )

    # -- public -----------------------------------------------------------

    @app.get("/arena/v1/current")
    async def current() -> Any:
        return await no_store_public_call(service.public_current)

    @app.get("/arena/v1/competition")
    async def competition() -> Any:
        return await run_in_threadpool(service.public_competition)

    @app.get("/arena/v1/history")
    async def history(cursor: Optional[str] = Query(None, max_length=1024, pattern=r"^[A-Za-z0-9_-]+$"),
                      limit: int = Query(25, ge=1, le=50),
                      day: Optional[date] = Query(None),
                      hotkey: str = Query("", max_length=128, pattern=r"^[A-Za-z0-9]*$")) -> Any:
        return await no_store_public_call(service.public_history, cursor=cursor, limit=limit, day=day.isoformat() if day else None, hotkey=hotkey)

    @app.get("/arena/v1/glimmer/status")
    async def glimmer_status() -> JSONResponse:
        from lab_arena import glimmer_program

        return await no_store_public_call(glimmer_program.live_status, service)

    @app.get("/arena/v1/glimmer/settlement/{quote_epoch}")
    async def glimmer_settlement(quote_epoch: int = Path(..., ge=0, le=2**63 - 3)) -> JSONResponse:
        return await no_store_public_call(service.public_muse_settlement, quote_epoch)

    async def glimmer_submission(request: Request, handler: Any) -> JSONResponse:
        limits = contracts.StrictLimits(max_depth=3, max_list_items=0, max_object_keys=12,
                                        max_string_bytes=256, max_total_bytes=4096)
        document = await _read_json(request, limits=limits)
        return await no_store_public_call(handler, service, document)

    @app.post("/arena/v1/glimmer/receipt")
    async def glimmer_receipt(request: Request) -> JSONResponse:
        from lab_arena import glimmer_program

        return await glimmer_submission(request, glimmer_program.recover)

    @app.post("/arena/v1/glimmer/commit")
    async def glimmer_commit(request: Request) -> JSONResponse:
        from lab_arena import glimmer_program

        # No file uploads, model calls, storage authorizations or payment references.
        return await glimmer_submission(request, glimmer_program.commit)

    @app.get("/arena/v1/signing-key")
    async def signing_key() -> Any:
        return await run_in_threadpool(service.signing_key_document)

    @app.post("/arena/v1/validators/events")
    async def append_validator_events(request: Request) -> JSONResponse:
        envelope = await _read_json(request, limits=contracts.StrictLimits(
            max_depth=6, max_list_items=validator_events.MAX_EVENTS_PER_REQUEST,
            max_object_keys=32, max_string_bytes=validator_events.MAX_EVENT_BYTES,
            max_total_bytes=validator_events.MAX_REQUEST_BYTES,
        ))
        return await no_store_public_call(service.handle_validator_events, envelope)

    @app.post("/arena/v1/weight-state")
    async def accepted_weight_state(request: Request) -> JSONResponse:
        envelope = await _read_json(request)
        return await no_store_public_call(service.handle_weight_state, envelope)

    @app.post("/arena/v1/chain-outcomes")
    async def record_chain_outcome(request: Request) -> Any:
        document = await _read_json(request)
        return await run_in_threadpool(service.record_chain_outcome, document)

    @app.get("/arena/v1/chain-outcomes")
    async def chain_outcomes(epoch: int) -> Any:
        return await run_in_threadpool(service.public_chain_outcomes, int(epoch))

    @app.get("/arena/v1/rounds/{round_id}")
    async def round_view(round_id: str) -> Any:
        return await no_store_public_call(service.public_round, round_id)

    @app.get("/arena/v1/rounds/{round_id}/benchmark")
    async def round_benchmark(round_id: str) -> JSONResponse:
        return await no_store_public_call(service.public_benchmark, round_id)

    @app.get("/arena/v1/rounds/{round_id}/submissions")
    async def round_submissions(round_id: str) -> Any:
        return await run_in_threadpool(service.public_submissions, round_id)

    @app.get("/arena/v1/rounds/{round_id}/results/{submission_id}")
    async def round_results(round_id: str, submission_id: str) -> JSONResponse:
        return await no_store_public_call(
            service.public_results, round_id, submission_id,
            _worker_limiter=_public_object_read_limiter(),
        )

    @app.get("/arena/v1/submissions/{submission_id}/code")
    async def submission_code(submission_id: str) -> JSONResponse:
        return await no_store_public_call(
            service.public_submission_code, submission_id,
            _worker_limiter=_public_object_read_limiter(),
        )

    # -- miner --------------------------------------------------------------

    @app.get("/arena/v1/collection/miners")
    async def collection_miners(after: Optional[str] = Query(None, min_length=46, max_length=48,
                                                            pattern=r"^[1-9A-HJ-NP-Za-km-z]+$")) -> JSONResponse:
        return await no_store_public_call(service.public_collection_miners, after,
                                          _worker_limiter=_public_object_read_limiter())

    @app.get("/arena/v1/collection/status")
    async def collection_status() -> JSONResponse:
        # The settlement epoch read behind this runs on the chain under a lock,
        # so it holds its worker for seconds. Bound it like its siblings rather
        # than letting it occupy default workers the light routes also need.
        return await no_store_public_call(service.public_collection_status,
                                          _worker_limiter=_public_object_read_limiter())

    @app.get("/arena/v1/collection/terms")
    async def collection_terms(task_scope: Optional[str] = None, offer_id: Optional[str] = None, funded_provider: Optional[str] = None, source_profile: Optional[str] = None) -> Any:
        args = (task_scope, offer_id) if offer_id is not None else (task_scope,)
        if funded_provider is not None:
            args = (task_scope, offer_id, funded_provider)
        if source_profile is not None:
            args = (task_scope, offer_id, funded_provider, source_profile)
        return await no_store_public_call(service.collection_terms, *args)

    @app.post("/arena/v1/collection/vault/registry")
    async def confirm_registry(request: Request) -> Any:
        from lab_arena.lead_orders.registry_authority import confirm

        document = await _read_json(request, limits=contracts.StrictLimits(
            max_depth=2, max_list_items=1, max_object_keys=4,
            max_string_bytes=128, max_total_bytes=1024,
        ))
        try:
            result = await run_in_threadpool(confirm, document, request.headers.get("x-sn71-registry"))
        except (ValueError, OSError, KeyError, TypeError, RecursionError):
            raise HTTPException(status_code=403, detail="registry_inactive") from None
        return JSONResponse(content=result, headers={"Cache-Control": "no-store"})

    @app.post("/arena/v1/collection/vault/consume")
    async def consume_standing_vault(request: Request) -> Any:
        from lab_arena import collection_vault

        if not collection_vault.enabled():
            raise HTTPException(status_code=404, detail="Not Found")
        caller = request.headers.get("x-sn71-standing-reservation")
        document = await _read_json(
            request,
            limits=contracts.StrictLimits(
                max_depth=4, max_list_items=63, max_object_keys=24,
                max_string_bytes=65536, max_total_bytes=1048576
            ),
        )
        try:
            result = await run_in_threadpool(service.consume_standing_vault, document, caller)
        except (ValueError, KeyError, TypeError):
            raise HTTPException(status_code=403, detail="standing_vault_not_authorized") from None
        return JSONResponse(content=result, headers={"Cache-Control": "no-store"})

    @app.post("/arena/v1/collection/{operation}")
    async def collection_request(operation: str, request: Request) -> Any:
        if operation not in (
            "register", "statement", "revoke", "increase", "receipts",
            "decisionmodels_register", "decisionmodels_statement", "decisionmodels_revoke",
        ):
            raise HTTPException(status_code=404, detail="Not Found")
        document = await _read_json(request, limits=contracts.StrictLimits(
            max_depth=5, max_list_items=0, max_object_keys=12, max_string_bytes=4096, max_total_bytes=22528))
        result = await run_in_threadpool(service.handle_collection_request, operation, document)
        return JSONResponse(content=result, headers={"Cache-Control": "no-store"})

    @app.post("/arena/v1/submissions/presign")
    async def submission_presign(request: Request) -> Any:
        """Reserve one bounded private source upload."""

        envelope = await _read_json(request)
        return await run_in_threadpool(service.handle_submission_presign, envelope)

    @app.post("/arena/v1/submissions/{submission_id}/finalize")
    async def submission_finalize(submission_id: str, request: Request) -> Any:
        """Verify and accept the source bytes uploaded for this submission."""

        envelope = await _read_json(request)
        body = envelope.get("body") if isinstance(envelope, dict) else None
        if not isinstance(body, dict) or str(body.get("submission_id") or "") != submission_id:
            raise HTTPException(status_code=400, detail="path submission id does not match body")
        return await run_in_threadpool(
            service.handle_submission_finalize, submission_id, envelope
        )

    @app.get("/arena/v1/submissions/{submission_id}")
    async def submission_status(submission_id: str) -> Any:
        return await run_in_threadpool(service.submission_status, submission_id)

    @app.post("/arena/v1/submissions/{submission_id}/retry-credit-failures")
    async def submission_credit_retry(submission_id: str, request: Request) -> JSONResponse:
        envelope = await _read_json(request)
        return await no_store_public_call(
            service.handle_submission_credit_retry, submission_id, envelope
        )

    @app.post("/arena/v1/submissions/{submission_id}/review")
    async def submission_owner_review(submission_id: str, request: Request) -> JSONResponse:
        try:
            envelope = await _read_json(request)
        except HTTPException as exc:
            return JSONResponse(status_code=exc.status_code, content={"detail": exc.detail},
                                headers={"Cache-Control": "private, no-store",
                                         "X-Content-Type-Options": "nosniff"})
        response = await no_store_public_call(
            service.handle_submission_review, submission_id, envelope,
        )
        response.headers["Cache-Control"] = "private, no-store"
        return response

    # -- runner -------------------------------------------------------------

    @app.post("/arena/v1/runs/claim")
    async def claim(request: Request) -> Any:
        envelope = await _read_json(request)
        return await run_in_threadpool(service.handle_claim, envelope)

    @app.post("/arena/v1/runs/{run_id}/provider")
    async def provider(run_id: str, request: Request, x_lab_arena_lease: Optional[str] = Header(default=None)) -> Any:
        nonlocal provider_limiter
        lease_token = _lease_header(x_lab_arena_lease)
        # Decode within the largest admitted provider frame. The service then
        # applies the operation-specific and frozen-policy bounds before spend.
        frame = await _read_json(request, limits=contracts.FULL_THINKING_RESPONSES_PROVIDER_FRAME_LIMITS)

        def disconnected() -> bool:
            return bool(anyio.from_thread.run(request.is_disconnected))

        def call_provider() -> Any:
            # A request can disconnect while waiting for either limiter. Check
            # before entering any service/provider reservation path.
            if disconnected():
                raise HTTPException(status_code=499, detail="client disconnected")
            return service.handle_provider(run_id, lease_token, frame, disconnected)

        if provider_limiter is None:
            _ensure_worker_pool()
            provider_limiter = anyio.CapacityLimiter(PROVIDER_WORKER_LIMIT)
        # Acquire before the shared worker token: queued providers consume no
        # workers, and these calls still count against the shared pool total.
        async with provider_limiter:
            return await run_in_threadpool(call_provider)

    @app.post("/arena/v1/runs/{run_id}/signal-judgment")
    async def signal_judgment(
        run_id: str, request: Request,
        x_lab_arena_lease: Optional[str] = Header(default=None),
    ) -> JSONResponse:
        from lab_arena.signal_cache_control import MAX_BYTES
        lease_token = _lease_header(x_lab_arena_lease)
        document = await _read_json(request, limits=contracts.StrictLimits(
            max_depth=32, max_list_items=1000, max_object_keys=1000,
            max_string_bytes=MAX_BYTES, max_total_bytes=MAX_BYTES,
        ))
        return await no_store_public_call(
            service.handle_signal_judgment, run_id, lease_token, document,
        )

    @app.post("/arena/v1/runs/{run_id}/trajectory")
    async def append_trajectory(
        run_id: str,
        request: Request,
        x_lab_arena_lease: Optional[str] = Header(default=None),
    ) -> Any:
        lease_token = _lease_header(x_lab_arena_lease)
        document = await _read_json(
            request,
            limits=contracts.StrictLimits(
                max_depth=trajectory.MAX_DEPTH + 2,
                max_list_items=trajectory.MAX_EVENTS_PER_REQUEST,
                max_object_keys=trajectory.MAX_KEYS,
                max_string_bytes=trajectory.MAX_EVENT_BYTES,
                max_total_bytes=trajectory.MAX_REQUEST_BYTES,
            ),
        )
        return await run_in_threadpool(
            service.handle_trajectory, run_id, lease_token, document
        )

    @app.post("/arena/v1/runs/{run_id}/training-input")
    async def capture_training_input(
        run_id: str, request: Request,
        x_lab_arena_lease: Optional[str] = Header(default=None),
    ) -> JSONResponse:
        nonlocal training_input_limiter
        lease_token = _lease_header(x_lab_arena_lease)
        document = await _read_json(request, limits=contracts.StrictLimits(
            max_depth=64, max_list_items=250_000, max_object_keys=250_000,
            max_string_bytes=training_input.MAX_INPUT_BYTES,
            max_total_bytes=training_input.MAX_INPUT_BYTES,
            # Input catalogs contain JSON Schema integer bounds (including
            # uint64). Preserve those exact values without interpreting them
            # as competition amounts; all structural/finite limits still apply.
            max_abs_int=None,
        ))

        if training_input_limiter is None:
            _ensure_worker_pool()
            training_input_limiter = anyio.CapacityLimiter(TRAINING_INPUT_WORKER_LIMIT)
        return await capture_call(
            request, service.handle_training_input, run_id, lease_token, document,
            worker_limiter=training_input_limiter,
        )

    @app.head("/arena/v1/runs/{run_id}/training-observations")
    async def authorize_training_observations(
        run_id: str, request: Request,
        x_lab_arena_lease: Optional[str] = Header(default=None),
        if_match: Optional[str] = Header(default=None),
        x_lab_arena_observation_intent: Optional[str] = Header(default=None),
    ) -> Response:
        lease_token = _lease_header(x_lab_arena_lease)
        headers = {"Cache-Control": "no-store", "X-Content-Type-Options": "nosniff"}
        if x_lab_arena_observation_intent is not None:
            if x_lab_arena_observation_intent != "final-write" or if_match is not None:
                raise HTTPException(status_code=400, detail="observation intent invalid")
            # The gateway sets this only for final POST preauthorization.
            # This is the same proof the final worker rechecks before storage.
            await run_in_threadpool(
                service._training_final_observation_capture_run, run_id, lease_token,
            )
        elif if_match is None:
            await run_in_threadpool(
                service._training_capture_run, run_id, lease_token,
                allow_observation_finalization=True,
            )
        else:
            if (not if_match.startswith('"') or not if_match.endswith('"')
                    or not contracts.SHA256_RE.fullmatch(if_match[1:-1])):
                raise HTTPException(status_code=400, detail="observation digest invalid")
            digest = await capture_call(
                request, service.verify_training_observations, run_id, lease_token, if_match[1:-1],
                worker_limiter=_training_observation_verify_limiter(), json_response=False,
            )
            headers["ETag"] = '"' + digest + '"'
        return Response(status_code=204, headers=headers)

    @app.post("/arena/v1/runs/{run_id}/training-observations")
    async def capture_training_observations(
        run_id: str, request: Request,
        x_lab_arena_lease: Optional[str] = Header(default=None),
    ) -> JSONResponse:
        lease_token = _lease_header(x_lab_arena_lease)
        _refuse_declared_oversize(request, training_observations.MAX_OBJECT_BYTES)
        # Only final observations have a bounded lease-expiry grace. Reject
        # unauthorized bodies before buffering, then recheck after upload.
        await run_in_threadpool(
            service._training_final_observation_capture_run, run_id, lease_token,
        )
        document = await _read_json(request, limits=contracts.StrictLimits(
            max_depth=64, max_list_items=250_000, max_object_keys=250_000,
            max_string_bytes=training_observations.MAX_EVENT_BYTES,
            max_total_bytes=training_observations.MAX_OBJECT_BYTES, max_abs_int=None,
            allow_control_characters_in_values=True,
        ))
        return await capture_call(
            request, service.handle_training_observations, run_id, lease_token, document,
            worker_limiter=_training_observation_limiter(),
        )

    @app.post("/arena/v1/runs/{run_id}/training-observation-segments")
    async def capture_training_observation_segment(
        run_id: str, request: Request,
        x_lab_arena_lease: Optional[str] = Header(default=None),
    ) -> JSONResponse:
        lease_token = _lease_header(x_lab_arena_lease)
        _refuse_declared_oversize(request, training_observations.MAX_SEGMENT_BYTES)
        await run_in_threadpool(
            service._training_capture_run, run_id, lease_token,
            allow_observation_finalization=True,
        )
        document = await _read_json(request, limits=contracts.StrictLimits(
            max_depth=64, max_list_items=20_000, max_object_keys=20_000,
            max_string_bytes=training_observations.MAX_EVENT_BYTES,
            max_total_bytes=training_observations.MAX_SEGMENT_BYTES,
            max_abs_int=None, allow_control_characters_in_values=True,
        ))
        return await capture_call(
            request, service.handle_training_observation_segment, run_id, lease_token, document,
            worker_limiter=_training_observation_limiter(),
        )

    @app.get("/arena/v1/runs/{run_id}/quota")
    async def run_quota(
        run_id: str,
        x_lab_arena_lease: Optional[str] = Header(default=None),
        include_sourcing_cost: bool = False,
    ) -> JSONResponse:
        lease_token = _lease_header(x_lab_arena_lease)
        if include_sourcing_cost:
            return await no_store_public_call(
                service.handle_quota_snapshot,
                run_id,
                lease_token,
                include_sourcing_cost=True,
            )
        return await no_store_public_call(
            service.handle_quota_snapshot, run_id, lease_token
        )

    @app.get("/arena/v1/runs/{run_id}/source")
    async def source(run_id: str, x_lab_arena_lease: Optional[str] = Header(default=None)) -> Any:
        lease_token = _lease_header(x_lab_arena_lease)
        payload = await run_in_threadpool(service.handle_source, run_id, lease_token)
        return Response(content=payload, media_type="application/gzip")

    @app.get("/arena/v1/runs/{run_id}/image-access")
    async def scorer_image_access(
        run_id: str,
        x_lab_arena_lease: Optional[str] = Header(default=None),
    ) -> JSONResponse:
        lease_token = _lease_header(x_lab_arena_lease)
        return await no_store_public_call(
            service.handle_scorer_image_access, run_id, lease_token
        )

    @app.post("/arena/v1/runs/{run_id}/complete")
    async def complete(run_id: str, request: Request) -> Any:
        envelope = await _read_json(
            request, limits=contracts.COMPLETION_REQUEST_LIMITS
        )
        body = envelope.get("body") if isinstance(envelope, dict) else None
        if not isinstance(body, dict) or str(body.get("run_id") or "") != run_id:
            raise HTTPException(status_code=400, detail="path run id does not match body")
        return await run_in_threadpool(service.handle_complete, envelope)

    # Size the pool at startup where the host runs lifespan events; the
    # provider route repeats it for hosts and test transports that do not.
    app.router.add_event_handler("startup", _ensure_worker_pool)

    return app
