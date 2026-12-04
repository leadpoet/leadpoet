"""Preview or apply verified miner-cost reimbursement for route interruptions.

The command is deliberately bounded. It reads only failed standing-pool jobs
created in the supplied UTC window, verifies each private interruption object
and asks the owner-only database RPC to apply the idempotent reimbursement.
The RPC rechecks provider receipts, the route cooldown and the closed-epoch
guards. This command never changes a job to accepted and never emits object
contents or job identifiers.

Preview:

    python -m scripts.reconcile_cooldown_reimbursements --since 2026-12-04T17:40:00Z

Apply only after reviewing the preview:

    python -m scripts.reconcile_cooldown_reimbursements --since 2026-12-04T17:40:00Z --until 2026-12-04T17:45:00Z --apply
"""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path

from psycopg2.extras import Json

from lab_arena.collection_incomplete import (
    cooldown_interruption_cause,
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


def candidate_pages(db, since, until):
    """Yield deterministic pages of immutable proof identifiers."""

    cursor = None
    while True:
        with db:
            with db.cursor() as cur:
                cur.execute("SET TRANSACTION READ ONLY")
                cur.execute("SET LOCAL ROLE lab_arena_owner")
                cur.execute("SET LOCAL statement_timeout='15s'")
                if cursor is None:
                    predicate = ""
                    params = (since, until, PAGE_SIZE)
                else:
                    predicate = "AND (j.created_at,j.job_id) > (%s,%s::uuid)"
                    params = (since, until, cursor[0], cursor[1], PAGE_SIZE)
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
                page = list(cur.fetchall())
        if not page:
            return
        yield page
        cursor = (page[-1][0], page[-1][1])


def verify(objects, rows, workers):
    """Hash-verify private evidence and return only eligible proof metadata."""

    def inspect(row):
        _, job_id, batch, expected_digest = row
        cause = cooldown_interruption_cause(objects, batch, job_id, expected_digest)
        if cause is None:
            return None
        return {
            "job": job_id,
            "batch": batch,
            "proof": expected_digest,
            "cause": cause,
        }

    verified = []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for item in pool.map(inspect, rows):
            if item is not None:
                verified.append(item)
    return verified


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
        "amount_microusd",
        "unpriced_calls",
    }
    public_result = {
        key: value
        for key, value in result.items()
        if key in allowed and type(value) in (int, bool)
    }
    return recorded, public_result


def reconcile(db, objects, since, until, *, apply, workers=6):
    since, until = window(since, until)
    candidates_count = verified_count = recorded = 0
    causes = Counter()
    rpc_results = []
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
            if rpc_result is not None:
                rpc_results.append(rpc_result)
    result = {
        "since": since.isoformat().replace("+00:00", "Z"),
        "until": until.isoformat().replace("+00:00", "Z"),
        "candidates": candidates_count,
        "verified": verified_count,
        "by_cause": dict(sorted(causes.items())),
        "recorded": recorded,
    }
    if rpc_results:
        result["database"] = aggregate_rpc_results(rpc_results)
    return result


def aggregate_rpc_results(results):
    """Keep only numeric, non-private fields from page-level RPC results."""

    merged = {}
    for result in results:
        if not isinstance(result, dict):
            continue
        for key, value in result.items():
            if type(value) in (int, bool):
                if type(value) is bool:
                    merged[key] = merged.get(key, False) or value
                else:
                    merged[key] = merged.get(key, 0) + value
    return merged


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
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--apply", action="store_true")
    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)
    if args.workers < 1 or args.workers > MAX_WORKERS:
        raise SystemExit(f"--workers must be between 1 and {MAX_WORKERS}")
    until = args.until or datetime.now(timezone.utc)
    since, until = window(args.since, until)

    session = gateway_iam_session(profile=args.aws_profile)
    objects = S3ObjectStore(
        "leadpoet-attested-v2-artifacts-493765492819",
        client=session.client("s3", config=AWS_CLIENT_CONFIG),
    )
    with closing(
        connect(args.local_port, args.ca_file, profile=args.aws_profile)
    ) as db:
        print(
            json.dumps(
                reconcile(
                    db,
                    objects,
                    since,
                    until,
                    apply=args.apply,
                    workers=args.workers,
                ),
                sort_keys=True,
            ),
            flush=True,
        )


if __name__ == "__main__":
    main()
