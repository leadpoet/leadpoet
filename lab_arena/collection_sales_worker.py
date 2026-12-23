"""One leased Sales 1000 workflow inside the existing native evaluation broker.

There is no polling, selection, retry or fallback here. The registered controller
must supply one current lease. Persist a private exchange before the next step.
"""

from hashlib import sha256
from time import monotonic_ns

from lab_arena import broker, ranked_campaign as ranked
from lab_arena.collection_journal import CampaignExchanges, WorkflowJournal
from lab_arena.collection_sales_workflows import _parse, _require


def collect(study, spec, adapter, owner_lookup, verified_identity):
    job = adapter.job
    frozen = study.offer(spec.raw)
    slot = job["slot"]
    _require(
        type(slot) is int
        and 0 <= slot < len(frozen.slots)
        and job["batch_id"] == frozen.batch_id == spec.batch_id
        and adapter.routes == frozen.routes
        and owner_lookup(job["miner_hotkey"]).coldkey == job["owner_coldkey"],
        "sales lease owner or slot differs",
    )
    key = frozen.slots[slot][0]["assignment"]
    wave = frozen.raw["wave"]
    study.check_slot(key, job)
    model = job["model"]
    _require(adapter.versions[model] == frozen.raw["revisions"][model], "sales revision differs")
    saved = WorkflowJournal(adapter.objects, job["batch_id"], job["job_id"])
    journal = CampaignExchanges()
    timestamps = []
    while True:
        events = journal.interrupted()
        usage = adapter.usage()
        body = study.settled_next(
            key,
            wave=wave,
            job=job,
            exchanges=events,
            identity=verified_identity() if events else None,
            usage=usage,
        )
        if body is None:
            return dict(
                job_id=job["job_id"],
                slot=slot,
                exchanges=events,
                latency_ms=timestamps,
                settled_microusd=usage["settled_microusd"],
            )
        index = len(events)
        request_id = f"eval-{index}"
        wire = ranked.wire_bytes(body)
        reserve = broker.max_openrouter_cost_microusd(adapter.pricing, model, body, max_output_tokens=8192)
        cap = study._arms[model]["per_turn_provider_microusd"][index]
        _require(
            0 < reserve <= cap and reserve + usage["settled_microusd"] <= job["budget_microusd"],
            "sales turn exceeds registered reservation",
        )

        def capture(req, req_hash, resp_hash, status, cost, generation, sent, raw, *, vault_receipt=None):
            elapsed = (monotonic_ns() - start) // 1_000_000
            _require(
                len(journal.turns) == index
                and request_id == req
                and sent == wire
                and sha256(sent).hexdigest() == req_hash
                and sha256(raw).hexdigest() == resp_hash,
                "unexpected sales exchange",
            )
            journal.append(req, req_hash, resp_hash, cost, generation, raw, vault_receipt)
            timestamps.append(elapsed)
            saved.save(
                f"sales-turn-{index}",
                dict(exchange=journal.interrupted()[-1], latency_ms=elapsed, status=status),
            )
            _require(
                status == 200 and vault_receipt and type(cost) is int and 0 < cost <= reserve,
                "unverified sales turn",
            )

        adapter.record_exchange = capture
        start = monotonic_ns()
        try:
            reply = adapter._call(
                request_id,
                "openrouter",
                "https://openrouter.ai/api/v1/chat/completions",
                wire,
                reserve,
                model=model,
                timeout=240,
            )
        finally:
            adapter.record_exchange = None
        _require(
            len(journal.turns) == index + 1 and _parse(journal.turns[-1]["response"]) == reply,
            "sales exchange differs from broker response",
        )


def execute(
    spec, study, intake, database, objects, transport, pricing, owner_lookup, epoch, before_claim, on_settled
):
    """Use only the governor's priced lease and the native attested broker."""
    from functools import partial
    from lab_arena import collection_vault
    from lab_arena.collection_broker import CollectionBroker
    from lab_arena.collection_experiment import finish_pool_job
    from lab_arena.collection_pool import POOL_PAYMENT_RULE
    from lab_arena.collection_prices import claim_at_current_price
    from lab_arena.collection_workflow import store_artifact

    spec = study.offer(spec.raw)
    client = collection_vault.client()
    job, prices = claim_at_current_price(
        partial(intake.claim_pool, spec, spec.raw["source"]), pricing, before_claim=before_claim
    )
    if not job:
        return 0
    try:
        adapter = CollectionBroker(
            intake, database, transport, job, prices, routes=spec.routes, objects=objects
        )
        result = collect(study, spec, adapter, owner_lookup, lambda: client._identity)
        ref = store_artifact(objects, spec.batch_id, job["job_id"], "sales-evaluation", result)
    except Exception:
        # Each exchange already has a private journal pointer. Never restart an interrupted chain.
        finish_pool_job(intake, database, job, "failed", {}, None, epoch)
        if on_settled:
            on_settled("failed")
        raise
    quality = {"training_status": "evaluation_only", "payment_rule": POOL_PAYMENT_RULE}
    finish_pool_job(intake, database, job, "accepted", quality, ref["sha256"], epoch)
    if on_settled:
        on_settled("accepted")
    return 1
