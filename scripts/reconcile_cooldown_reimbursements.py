"""Preview or apply verified miner-cost reimbursement for route interruptions.

Read failed standing-pool jobs in a bounded UTC assignment window, verify the
original private interruption, and preview the new reward targets. Supply
--apply to record eligible receipts under the original signed rate. See
docs/locked-collection.md for the owner connection and backfill example.
"""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from datetime import datetime, timedelta, timezone
import json
import os
import re
from tempfile import NamedTemporaryFile
from uuid import UUID
from pathlib import Path

from psycopg2.extras import Json

from lab_arena.collection_incomplete import (
    COOLDOWN_CAUSES,
    verified_interruption_cause,
)
from lab_arena.service import S3ObjectStore
from scripts.arena_rds_migration import connect
from scripts.gateway_iam_session import (
    ADMIN_PROFILE,
    AWS_CLIENT_CONFIG,
    DEFAULT_PROFILE,
    gateway_iam_session,
)


MAX_WINDOW = timedelta(days=7)
MAX_WORKERS = 16
REIMBURSEMENT_RPC = "public.collection_reimburse_verified_interruption_v1"

ELIGIBLE = """
    j.network='finney' AND j.netuid=71 AND j.mode='live'
    AND j.status='failed' AND j.price_microusd=0
    AND j.accepted_epoch IS NULL AND j.artifact_sha256 IS NULL
    AND j.finished_at IS NOT NULL AND g.finished_epoch IS NOT NULL
    AND j.deepline_key_id IS NULL
    AND j.batch_id ~ '^pool-[0-9a-f]{64}$'
    AND g.incomplete_generator_sha256 IS NOT NULL
    AND EXISTS (
      SELECT FROM public.collection_registrations r
      WHERE r.registration_id=j.registration_id
        AND r.miner_hotkey=j.miner_hotkey
        AND r.mode='live'
        AND r.consent#>>'{body,task_scope}'='sales_sandbox'
    )
"""


def parse_utc(value):
    """Parse an explicit ISO-8601 UTC timestamp."""

    try:
        stamp = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError as exc:
        raise argparse.ArgumentTypeError(
            "expected an ISO-8601 timestamp such as 2026-12-04T17:40:00Z"
        ) from exc
    if stamp.tzinfo is None or stamp.utcoffset() != timedelta(0):
        raise argparse.ArgumentTypeError("timestamp must include UTC")
    return stamp.astimezone(timezone.utc)


def window(since, until):
    """Validate a bounded, positive UTC interval."""

    if until <= since:
        raise ValueError("until must be after since")
    if until - since > MAX_WINDOW:
        raise ValueError("window cannot exceed seven days")
    return since, until


PAGE_SIZE = 256


# A pending sweep skips jobs whose pinned original evidence can never be reimbursed.
SETTLED = re.compile(r"^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}/sha256:[0-9a-f]{64}$")

# A failed job takes no new calls and receipt statuses never change. Once every final
# call has a receipt, a generic call error without the owner RPC's final 429 never
# becomes eligible. Same 429 test as collection_reimburse_verified_interruption_v1.
REFUSED_FINAL_CALL = """
    SELECT j.job_id::text FROM public.collection_jobs j
     WHERE j.job_id=ANY(%s::uuid[])
       AND NOT EXISTS(SELECT FROM public.collection_calls c
           JOIN public.collection_call_receipts r USING(job_id,request_id)
           WHERE c.job_id=j.job_id AND c.provider='openrouter'
             AND c.key_id=j.openrouter_key_id AND r.http_status=429
             AND NOT EXISTS(SELECT FROM public.collection_calls later
                            WHERE later.job_id=c.job_id AND later.request_id<>c.request_id
                              AND later.created_at>=c.created_at))
       AND NOT EXISTS(SELECT FROM public.collection_calls last
           WHERE last.job_id=j.job_id
             AND NOT EXISTS(SELECT FROM public.collection_call_receipts r
                            WHERE (r.job_id,r.request_id)=(last.job_id,last.request_id))
             AND NOT EXISTS(SELECT FROM public.collection_calls later
                            WHERE later.job_id=last.job_id AND later.created_at>last.created_at))
"""


def candidate_page(db, since, until, cursor, limit, pending, settled=()):
    with db:
        with db.cursor() as cur:
            cur.execute("SET TRANSACTION READ ONLY")
            cur.execute("SET LOCAL ROLE lab_arena_owner")
            cur.execute("SET LOCAL statement_timeout='15s'")
            if cursor is None:
                predicate = ""
                params = (since, until, limit)
            else:
                predicate = "AND (j.created_at,j.job_id) > (%s,%s::uuid)"
                params = (since, until, cursor[0], cursor[1], limit)
            if pending and settled:
                predicate += """
                    AND NOT (j.job_id::text||'/'||g.incomplete_generator_sha256)=ANY(%s::text[])"""
                params = params[:-1] + (sorted(settled), limit)
            if pending:
                # The owner RPC validates every original receipt. This hint removes
                # free calls and already credited charges before fetching evidence.
                predicate += """
                    AND EXISTS(SELECT FROM public.collection_calls c
                        JOIN public.collection_call_receipts r USING(job_id,request_id)
                        WHERE c.job_id=j.job_id AND c.key_id=j.openrouter_key_id
                          AND c.provider='openrouter' AND r.cost_microusd>0
                          AND r.cost_microusd<=c.reserved_microusd AND r.provider_id IS NOT NULL
                          AND NOT EXISTS(SELECT FROM public.collection_interrupted_reimbursements paid
                              WHERE (paid.job_id,paid.request_id)=(c.job_id,c.request_id)))"""
            cur.execute(
                f"""SELECT j.created_at,j.job_id::text,j.batch_id,
                           g.incomplete_generator_sha256
                      FROM public.collection_jobs j
                      JOIN public.collection_governed_jobs g USING(job_id)
                     WHERE j.created_at >= %s AND j.created_at < %s
                       {predicate}
                       AND {ELIGIBLE}
                     ORDER BY j.created_at,j.job_id
                     LIMIT %s""",
                params,
            )
            return list(cur.fetchall())


def candidate_pages(db, since, until):
    """Yield deterministic pages of immutable proof identifiers."""
    cursor = None
    while page := candidate_page(db, since, until, cursor, PAGE_SIZE, False):
        yield page
        cursor = page[-1][:2]


def verify(objects, rows, workers, settled=None):
    """Hash-verify private evidence and return only eligible proof metadata.

    A pending sweep passes a set that collects jobs whose pinned evidence names
    another cause; those can never be reimbursed.
    """

    def inspect(row):
        _, job_id, batch, expected_digest = row
        cause = verified_interruption_cause(objects, batch, job_id, expected_digest)
        if cause not in COOLDOWN_CAUSES:
            return None, cause is not None
        return {
            "job": job_id,
            "batch": batch,
            "proof": expected_digest,
            "cause": cause,
        }, False

    verified = []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for row, (item, never) in zip(rows, pool.map(inspect, rows)):
            if item is not None:
                verified.append(item)
            elif never and settled is not None:
                settled.add(f"{row[1]}/{row[3]}")
    return verified


def without_refused_final_calls(db, proofs, settled):
    """Drop generic call errors whose final call can never be the required 429."""
    generic = [item["job"] for item in proofs if item.get("cause") == "CollectionCallError"]
    if not generic:
        return proofs
    with db:
        with db.cursor() as cur:
            cur.execute("SET TRANSACTION READ ONLY")
            cur.execute("SET LOCAL ROLE lab_arena_owner")
            cur.execute("SET LOCAL statement_timeout='15s'")
            cur.execute(REFUSED_FINAL_CALL, (generic,))
            refused = {row[0] for row in cur.fetchall()}
    settled.update(f"{item['job']}/{item['proof']}" for item in proofs if item["job"] in refused)
    return [item for item in proofs if item["job"] not in refused]


def record_reimbursements(db, proofs, *, apply):
    """Preview or apply through the same owner-only idempotent RPC."""

    if not proofs:
        return 0, None
    # Commit each page independently.  A later page must not leave an earlier
    # applied credit inside a transaction that a failed page can roll back.
    with db:
        with db.cursor() as cur:
            cur.execute("SET LOCAL ROLE lab_arena_owner")
            cur.execute("SET LOCAL lock_timeout='5s'")
            cur.execute("SET LOCAL statement_timeout='20s'")
            cur.execute(
                f"SELECT {REIMBURSEMENT_RPC}(%s,%s)",
                (Json(proofs), apply),
            )
            result = cur.fetchone()[0]
    if not isinstance(result, dict):
        raise ValueError("reimbursement RPC returned a non-object result")
    recorded = result.get("recorded")
    # One proof can cover several settled provider calls, so the ledger-row
    # count is not bounded by the number of proof objects in this page.
    if type(recorded) is not int or recorded < 0:
        raise ValueError("reimbursement RPC returned an invalid count")
    allowed = {
        "recorded",
        "reimbursed",
        "already_recorded",
        "skipped",
        "eligible",
        "known_microusd",
        "awaiting_open_epoch",
        "deferred_jobs",
        "deferred_target_microusd",
        "amount_microusd",
        "unpriced_calls",
    }
    public_result = {
        key: value
        for key, value in result.items()
        if key in allowed and type(value) is int
    }
    return recorded, public_result


def reconcile(db, objects, since, until, *, apply, workers=6):
    since, until = window(since, until)
    candidates_count = verified_count = recorded = 0
    causes = Counter()
    totals = Counter()
    for rows in candidate_pages(db, since, until):
        candidates_count += len(rows)
        proofs = verify(objects, rows, workers)
        verified_count += len(proofs)
        causes.update(item["cause"] for item in proofs)
        if proofs:
            page_recorded, rpc_result = record_reimbursements(
                db, proofs, apply=apply
            )
            recorded += page_recorded if apply else 0
            totals.update(rpc_result)
    result = {
        "since": since.isoformat().replace("+00:00", "Z"),
        "until": until.isoformat().replace("+00:00", "Z"),
        "candidates": candidates_count,
        "verified": verified_count,
        "by_cause": dict(sorted(causes.items())),
        "recorded": recorded,
    }
    if totals:
        result["database"] = dict(totals)
    return result


def pending_visit(db, objects, since, until, state_file, *, apply, workers, limit=64):
    """Check one page of original unpaid receipts and revisit them after each sweep."""
    if until <= since or not 1 <= limit <= PAGE_SIZE:
        raise ValueError("invalid pending interruption window")
    try:
        position = json.loads(state_file.read_bytes())
    except FileNotFoundError:
        position = {}
    if position and position["since"] != since.isoformat():
        raise ValueError("pending cursor belongs to a different authorization window")
    settled = position.get("settled", [])
    if not isinstance(settled, list) or not all(isinstance(key, str) and SETTLED.match(key) for key in settled):
        raise ValueError("pending cursor has malformed settled jobs")
    settled = set(settled)
    left = parse_utc(position["slice"]) if "slice" in position else since
    horizon = parse_utc(position["horizon"]) if "horizon" in position else until
    if not since <= left < horizon <= until:
        raise ValueError("pending cursor exceeds the authorized window")
    stop = min(horizon, left + MAX_WINDOW)
    cursor = None
    if position.get("after") is not None:
        stamp, job = position["after"]
        cursor = (parse_utc(stamp), str(UUID(job)))
        if not left <= cursor[0] < stop:
            raise ValueError("pending cursor lies outside its slice")
    page = candidate_page(db, left, stop, cursor, limit, True, settled)
    found = set()
    proofs = without_refused_final_calls(db, verify(objects, page, workers, found), found)
    recorded, result = record_reimbursements(db, proofs, apply=apply)
    after = [page[-1][0].isoformat(), page[-1][1]] if len(page) == limit else None
    finished = after is None and stop == horizon
    if apply:
        # Commit first. A crash before checkpointing repeats the original checks.
        # The existing unique receipt keys make this safe. Freeze the upper bound
        # so continuous arrivals cannot prevent another scan for older late bills.
        next_position = {"since": since.isoformat()}
        if settled | found:
            next_position["settled"] = sorted(settled | found)
        if not finished:
            next_position.update(slice=(left if after else stop).isoformat(),
                                 horizon=horizon.isoformat(), after=after)
        with NamedTemporaryFile(mode="w", dir=state_file.parent, delete=False) as temp:
            json.dump(next_position, temp)
            temp.flush()
            os.fsync(temp.fileno())
        os.replace(temp.name, state_file)
    return {"candidates": len(page), "verified": len(proofs), "recorded": recorded,
            "never_eligible": len(found), "sweep_complete": finished, "database": result or {}}


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--since", required=True, type=parse_utc)
    parser.add_argument("--until", type=parse_utc)
    parser.add_argument("--local-port", required=True, type=int)
    parser.add_argument("--ca-file", required=True, type=Path)
    parser.add_argument(
        "--aws-profile",
        choices=(DEFAULT_PROFILE, ADMIN_PROFILE),
        default=DEFAULT_PROFILE,
        help="approved gateway profile for the RDS owner connection",
    )
    parser.add_argument("--pending-state", type=Path,
                        help="check one page of uncredited charges; apply saves the operator cursor")
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--apply", action="store_true")
    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)
    if args.workers < 1 or args.workers > MAX_WORKERS:
        raise SystemExit(f"--workers must be between 1 and {MAX_WORKERS}")
    until = args.until or datetime.now(timezone.utc)
    since = args.since
    if not args.pending_state:
        since, until = window(since, until)
    elif until <= since:
        raise SystemExit("--until must be later than --since")

    session = gateway_iam_session(profile=args.aws_profile)
    objects = S3ObjectStore(
        "leadpoet-attested-v2-artifacts-493765492819",
        client=session.client("s3", config=AWS_CLIENT_CONFIG),
    )
    with closing(
        connect(args.local_port, args.ca_file, profile=args.aws_profile)
    ) as db:
        if args.pending_state is None:
            result = reconcile(db, objects, since, until, apply=args.apply, workers=args.workers)
        else:
            import fcntl
            with args.pending_state.with_suffix(".lock").open("a") as lock:
                try:
                    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    print(json.dumps({"status": "pending_visit_active"}))
                    return
                result = pending_visit(db, objects, since, until, args.pending_state,
                                       apply=args.apply, workers=args.workers)
        print(json.dumps(result, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
