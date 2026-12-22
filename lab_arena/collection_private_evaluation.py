"""One private, single-turn evaluation. Save original wire, reply and price before parsing."""
from time import monotonic_ns
from typing import Any, Mapping, Optional

from lab_arena.collection_pool import POOL_PAYMENT_RULE
from lab_arena.ranked_campaign import digest


def run_private_evaluation(
    spec, intake, database, objects, transport, pricing, owner_lookup, epoch, before_claim, on_settled,
    *, source, assigned, prepare, send, parse, artifact_kind, answer_field, parse_assigned=None,
):
    from functools import partial

    from lab_arena import collection_logging
    from lab_arena.collection_broker import CollectionBroker
    from lab_arena.collection_experiment import finish_pool_job
    from lab_arena.collection_journal import DecisionExchange, interrupted_usage
    from lab_arena.collection_pool import job_reward_rate
    from lab_arena.collection_prices import claim_at_current_price
    from lab_arena.collection_workflow import store_artifact

    job, prices = claim_at_current_price(partial(intake.claim_pool, spec, source), pricing, before_claim=before_claim)
    if not job:
        return 0
    exchange = None
    record_ref: Optional[Mapping[str, Any]] = None

    def keep(answer: Any, elapsed_ms: Optional[int], error: Optional[str]) -> Mapping[str, Any]:
        return store_artifact(
            objects,
            spec.batch_id,
            job["job_id"],
            artifact_kind,
            dict(
                exchange.saved or {"request_sha256": exchange.request_sha256},
                **({"usage": interrupted_usage(adapter)} if error else {}),
                job_id=job["job_id"],
                batch_id=spec.batch_id,
                slot=job["slot"],
                **metadata,
                **{answer_field: answer},
                parsed=answer is not None,
                elapsed_ms=elapsed_ms,
                error=error,
            ),
        )

    try:
        assigned(spec, job)
        if job_reward_rate(job) != 13000:
            raise ValueError("private evaluation requires the signed 1.30x reward rate")
        if job["price_microusd"] != 0 or owner_lookup(job["miner_hotkey"]).coldkey != job["owner_coldkey"]:
            raise ValueError("unexpected private evaluation funding owner or quote")
        body, expected, metadata = prepare(job)
        if digest(body) != expected:
            raise ValueError("evaluation request differs from its frozen hash")
        adapter = CollectionBroker(intake, database, transport, job, prices, routes=spec.routes, objects=objects)

        exchange = DecisionExchange(objects, job, "eval-0", expected)
        adapter.record_exchange = exchange.record
        start = monotonic_ns()
        result = send(adapter, body)
        elapsed_ms = exchange.elapsed_ms(start)
        try:
            answer: Any = parse(result) if parse_assigned is None else parse_assigned(result, body, job["slot"])
            if parse_assigned is not None and answer is None:
                raise ValueError("missing assigned response")
        except (ValueError, KeyError, TypeError):
            if parse_assigned is not None or job["slot"] < 2:
                raise
            answer = None
        exchange.settled(result, adapter.usage())
        record_ref = keep(answer, elapsed_ms, None)
    except Exception as exc:
        # A failed call can be billed even if it never delivered a usable exchange.
        if exchange is not None and record_ref is None:
            try:
                record_ref = keep(None, None, type(exc).__name__)
            except Exception:
                record_ref = None
        finish_pool_job(intake, database, job, "failed", {}, record_ref["sha256"] if record_ref else None, epoch)
        if on_settled:
            on_settled("failed")
        raise
    quality = {"training_status": "evaluation_only", "payment_rule": POOL_PAYMENT_RULE}
    try:
        finish_pool_job(intake, database, job, "accepted", quality, record_ref["sha256"], epoch)
    except (collection_logging.PromptStored, collection_logging.PromptCheckUnavailable):
        finish_pool_job(intake, database, job, "failed", {}, record_ref["sha256"], epoch)
        if on_settled:
            on_settled("failed")
        raise
    if on_settled:
        on_settled("accepted")
    return 1
