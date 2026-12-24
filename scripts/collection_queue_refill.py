"""One operator visit. Never mint approvals or read raw trajectories."""
import argparse
from contextlib import closing
import hashlib
import json
from pathlib import Path
import sys

from lab_arena.collection_pool import is_reward_rate


# A finite target even after outages. Use observed starts, not configured capacity,
# for velocity. The floor keeps one full wave available after a cold start.
def target(lanes, starts_30m, starts_5m=0):
    # Same baseline and bounded burst forecast as the native visit (981).
    return max(lanes, (starts_30m * 144 + 29) // 30, 6 * starts_5m)


SUPPLY = """
WITH hints AS MATERIALIZED (
  SELECT * FROM public.collection_hint_slots_v1()
), ready AS (
  SELECT s.batch_id,s.slot FROM public.collection_selected_slots s
  JOIN public.collection_batches b USING(batch_id)
  JOIN hints h ON h.batch_id=s.batch_id AND h.model=b.models->>s.slot
  WHERE s.work_rank=0 AND NOT EXISTS (
    SELECT FROM public.collection_jobs j WHERE (j.batch_id,j.slot)=(s.batch_id,s.slot))
    AND NOT EXISTS (SELECT FROM public.collection_route_backoff r
         WHERE r.model=h.model AND r.unavailable_until>statement_timestamp())
)
SELECT public.collection_worker_lanes_v1(),public.collection_pool_reward_rate_bps_v1(),
 count(*),
 (SELECT count(*) FROM ready),
 EXISTS(SELECT FROM public.lab_arena_restart_claim_control WHERE singleton
        AND NOT operator_paused AND guard_commitment=''),
 public.collection_pool_fundable_v1(),
 EXISTS(SELECT FROM public.collection_jobs WHERE mode='live' AND network='finney'
        AND netuid=71 AND batch_id LIKE 'pool-%' AND status='running'
        AND lease_expires_at>statement_timestamp()),
 count(*) FILTER (WHERE created_at>=statement_timestamp()-interval '10 minutes'),
 count(*) FILTER (WHERE created_at>=statement_timestamp()-interval '5 minutes')
FROM public.collection_jobs WHERE mode='live' AND network='finney'
 AND netuid=71 AND batch_id LIKE 'pool-%' AND created_at>=statement_timestamp()-interval '30 minutes'
"""

# Explicit owner opt-in only. Do not revisit previously activated or revoked scopes.
RESERVE = """
SELECT s.scope_sha256,r.queue_scope_receipt,s.slot_count
FROM arena_ops.approved_scopes s JOIN arena_ops.collection_queue_scope_registry r USING(scope_sha256)
WHERE s.enabled AND s.purpose LIKE 'auto-refill:%'
AND s.purpose NOT LIKE 'auto-refill: factory %'  -- handled only by the native background visit
AND NOT EXISTS (SELECT FROM arena_ops.priority_audit a WHERE a.scope_sha256=s.scope_sha256 AND a.applied)
AND NOT EXISTS (SELECT FROM arena_ops.classify_registered_draws(r.queue_scope_receipt::jsonb) d
                WHERE d.action IS DISTINCT FROM 'add')
ORDER BY s.created_at,s.scope_sha256 LIMIT 1
"""


def visit(db, priority, *, apply=False):
    """Serialize concurrent refill visits separately from the native claim lock."""
    db.autocommit = False
    with db, db.cursor() as c:
        c.execute("SET TRANSACTION READ ONLY")
        c.execute("SET LOCAL ROLE lab_arena_owner")
        c.execute("SET LOCAL statement_timeout='45s'")
        c.execute("SELECT pg_try_advisory_xact_lock(hashtextextended('collection_refill:finney:71',0))")
        if not c.fetchone()[0]:
            return {"status": "other_visit"}
        c.execute(SUPPLY)
        lanes, rate, starts, ready, enabled, funds, leased, recent, burst = c.fetchone()
        goal = target(lanes, starts, burst)
        result = dict(ready=ready, starts_30m=starts, starts_10m=recent, target=goal, lanes=lanes)
        if not enabled or not is_reward_rate(rate) or not funds:
            return dict(result, status="paused_or_unfunded")
        c.execute(RESERVE)
        reserves = c.fetchall()
        result["reserve_available"] = bool(reserves)
        if ready >= goal:
            # A burst before a routing timeout still counts toward supply sizing.
            # Check liveness over one operator interval, without authorizing a refill.
            if not recent and not leased:
                return dict(result, status="stalled")
            return dict(result, status="covered")
        for digest, raw, count in reserves:
            if hashlib.sha256(raw.encode()).hexdigest() != digest or not count:
                raise ValueError("reserve identity changed")
            preview = priority(raw, False)
            if (preview["scope_sha256"] != digest or preview["applied"]
                    or preview["slot_count"] != count):
                raise ValueError("preview identity changed")
            # A reserve is one untouched window, never a re-prioritization.
            if preview["action_counts"] != {"add": count}:
                continue
            result.update(scope_sha256=digest, proposed=count)
            if not apply:
                return dict(result, status="preview")
            outcome = priority(raw, True)
            if (outcome["scope_sha256"] != digest or not outcome["applied"]
                    or outcome["changed_count"] != count or outcome["action_counts"] != {"add": count}):
                raise ValueError("selection changed during application; inspect queue audit")
            return dict(result, status="refilled", added=count)
        return dict(result, status="reserve_needed")


def main():
    # Only the operator CLI opens a direct database connection. The watch
    # reuses target() on the gateway with its existing service transport.
    from scripts.arena_rds_migration import connect
    from scripts.queue_priority import change_priority

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--local-port", type=int, required=True)
    parser.add_argument("--ca-file", type=Path, required=True)
    parser.add_argument("--apply", action="store_true")
    args = parser.parse_args()
    try:
        with closing(connect(args.local_port, args.ca_file)) as db:
            def priority(raw, apply):
                return change_priority(raw, args.local_port, args.ca_file, apply,
                                       expected_additions=len(json.loads(raw)["slots"]) if apply else None)
            print(json.dumps(visit(db, priority, apply=args.apply), sort_keys=True))
    except Exception as exc:
        print("Refill stopped; verify queue state before retry: " + type(exc).__name__, file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
