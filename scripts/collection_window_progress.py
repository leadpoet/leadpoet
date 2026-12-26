"""Private operator readback for the exact receipts supplied to collection_queue_receipts.

No provider calls, authority changes or repeated submissions. Each group is
independent. Job completion, usable transport and scientific acceptance differ.
"""
from collections import defaultdict
from contextlib import closing
import json
from math import ceil
from statistics import median


# Values are bound parameters. Never read or return prompts, credentials or judgments.
WINDOW = """
WITH wanted AS MATERIALIZED (
 SELECT x.digest, x.batch, x.slot, x.model, s.created_at, s.enabled
 FROM jsonb_to_recordset(%s::jsonb) x(digest text, batch text, slot int, model text, n int, cap bigint)
 LEFT JOIN arena_ops.approved_scopes s ON s.scope_sha256=x.digest
  AND s.slot_count=x.n AND s.max_spend_microusd=x.cap
), picked AS MATERIALIZED (
 SELECT scope_sha256, min(created_at) selected
 FROM arena_ops.priority_audit
 WHERE applied AND scope_sha256 IN (SELECT digest FROM wanted)
 GROUP BY scope_sha256
)
SELECT w.digest,w.slot,w.enabled,p.selected, w.created_at registered,
       j.status, j.lease_expires_at expires, j.created_at started, j.finished_at finished,
       j.artifact_sha256 IS NOT NULL captured, a.calls,a.bills,a.cost,a.held,a.throttles,a.pending,
       a.first_reservation,a.last_usage, r.unavailable_until>transaction_timestamp() cooling,
       s.slot IS NOT NULL queued, q.batch_id IS NOT NULL registered_batch
FROM wanted w LEFT JOIN picked p ON p.scope_sha256=w.digest
LEFT JOIN public.collection_batches q ON q.batch_id=w.batch AND w.enabled IS NOT NULL
 AND q.models->>w.slot=w.model
LEFT JOIN public.collection_selected_slots s ON s.batch_id=q.batch_id AND s.slot=w.slot
LEFT JOIN public.collection_jobs j ON j.batch_id=q.batch_id AND j.slot=w.slot AND j.model=w.model
 AND j.mode='live' AND j.network='finney' AND j.netuid=71
LEFT JOIN public.collection_evaluation_rosters e ON e.batch_id=q.batch_id
LEFT JOIN public.collection_route_backoff r ON r.model=w.model AND r.route=e.route_map->>w.model
LEFT JOIN LATERAL (
 SELECT count(*) calls, count(b.cost_microusd) bills, coalesce(sum(b.cost_microusd),0)::bigint cost,
  coalesce(sum(c.reserved_microusd) FILTER (WHERE b.cost_microusd IS NULL),0)::bigint held,
  count(*) FILTER (WHERE b.job_id IS NULL) pending,
  count(*) FILTER (WHERE b.http_status=429) throttles,
  min(c.created_at) first_reservation, max(u.recorded_at) last_usage
 FROM public.collection_calls c LEFT JOIN public.collection_call_receipts b USING(job_id,request_id)
 LEFT JOIN public.collection_call_usage u USING(job_id,request_id)
 WHERE c.job_id=j.job_id AND c.key_id IS NOT NULL
) a ON true
"""


def summary(rows, now):
    """Timing is empirical. Never infer entitlement or clearance from a slot count."""
    n = len(rows)
    receipted = [r for r in rows if r["status"] == "accepted" and r["finished"] and r["captured"]
                 and r["calls"] and r["calls"] == r["bills"] and r["cost"] > 0]
    finished = [r for r in rows if r["finished"] is not None]
    active = sum(r["status"] in ("running", "ready") for r in rows)
    waiting = [r for r in rows if r["status"] is None]
    selected = rows[0]["selected"]
    first = min((r["started"] for r in rows if r["started"]), default=None)
    last = max((r["finished"] for r in finished), default=None)
    unresolved = sum(r["calls"] - r["bills"] for r in rows)
    blocks = []
    # An unreturned call on a live lease still consumes its full reservation.
    # A returned call without a price, or a lost lease, needs operator inspection.
    pending = sum(r["pending"] for r in rows if r["status"] == "running"
                  and not r["finished"] and r["expires"] and r["expires"] > now)
    if any(r["status"] == "running" and (not r["expires"] or r["expires"] <= now) for r in rows):
        blocks.append("expired_or_missing_lease")
    if unresolved != pending:
        blocks.append("unpriced_calls")
    if len(finished) > len(receipted):
        blocks.append("review_terminal_attempts")
    if len(finished) + active + len(waiting) != n or (first and (not selected or first < selected)):
        blocks.append("check_assignment_history")
    if waiting:
        if rows[0]["enabled"] is None:
            blocks.append("unregistered_scope")
        elif not rows[0]["enabled"]:
            blocks.append("disabled_scope")
        elif not all(r["registered_batch"] for r in waiting):
            blocks.append("batch_unavailable")
        elif selected is None or not all(r["queued"] for r in waiting):
            blocks.append("not_selected")
        if any(r["cooling"] for r in waiting):
            blocks.append("route_backoff")
    if blocks:
        state = "inspect"
    elif len(receipted) == n:
        state = "verify_export"
    elif not active and not first:
        state = "awaiting_claim"
    else:
        state = "in_progress"
    def delay(a, b):
        return round((b-a).total_seconds(), 3) if a and b and b >= a else None

    def elapsed(a, b):
        return sorted(t for r in finished if (t := delay(r[a], r[b])) is not None)

    def upper(samples, q=.95):
        return samples[ceil(q*len(samples))-1] if samples else None

    durations = elapsed("started", "finished")

    return dict(state=state, checks=blocks, started=n-len(waiting), outstanding=active,
                unstarted=len(waiting), terminal=len(finished), receipted_accepted=len(receipted),
                funded_calls=sum(r["calls"] for r in rows), unpriced_calls=unresolved, pending_calls=pending,
                throttles=sum(r["throttles"] for r in rows),
                provider_microusd=sum(r["cost"] for r in rows),
                unsettled_cap_microusd=sum(r["held"] for r in rows),
                registration_to_selection_s=delay(rows[0]["registered"], selected),
                selection_to_first_s=delay(selected, first), waiting_for_first_s=delay(selected, now) if not first else None,
                selection_to_terminal_s=delay(selected, last) if len(finished)==n else None,
                registration_to_terminal_s=delay(rows[0]["registered"], last) if len(finished)==n else None,
                median_job_s=median(durations) if durations else None,
                p95_job_s=upper(durations), p99_job_s=upper(durations, .99),
                p95_to_reservation_s=upper(elapsed("started", "first_reservation")),
                p95_reservation_to_usage_s=upper(elapsed("first_reservation", "last_usage")),
                p95_post_usage_s=upper(elapsed("last_usage", "finished")))


def observe(scopes, slots, port, ca_file):
    """One bounded read-only snapshot using the existing RDS operator procedure."""
    from scripts.arena_rds_migration import connect

    if not 0 < len(slots) <= 4096:
        raise ValueError("review at most 4096 slots at a time")
    with closing(connect(port, ca_file)) as db:
        with db.cursor() as cursor:
            cursor.execute("BEGIN ISOLATION LEVEL REPEATABLE READ READ ONLY")
            cursor.execute("SET LOCAL lock_timeout='2s'")
            cursor.execute("SET LOCAL statement_timeout='10s'")
            cursor.execute("SELECT transaction_timestamp(),current_setting('transaction_read_only')")
            now, mode = cursor.fetchone()
            if mode != "on":
                raise ValueError("read-only connection required")
            cursor.execute(WINDOW, (json.dumps(slots),))
            rows = defaultdict(list)
            names = [field.name for field in cursor.description]
            for values in cursor:
                item = dict(zip(names, values, strict=True))
                rows[item["digest"]].append(item)
    result = []
    for scope in scopes:
        group = rows[scope["scope_sha256"]]
        if len(group) != scope["slot_count"]:
            raise ValueError("ambiguous assignment history")
        result.append(dict(scope, **summary(group, now)))
    return dict(observed_at=now.isoformat(), windows=result)
