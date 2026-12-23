"""Preview or prioritize a reviewed collection receipt with the caller's usual LabOperator SSO session."""

import argparse
from contextlib import closing, nullcontext
import hashlib
import json
from pathlib import Path
import sys

import psycopg2
from botocore.exceptions import BotoCoreError, ClientError

from scripts.arena_rds_migration import ACCOUNT, HOST, REGION
from scripts.gateway_iam_session import AWS_CLIENT_CONFIG, DEFAULT_PROFILE, GatewayIamSessionError, gateway_iam_session

SECRET = "leadpoet/arena/queue-priority"
DB_USER = "arena_queue_executor"
ROLE_PREFIX = f"arn:aws:sts::{ACCOUNT}:assumed-role/AWSReservedSSO_LabOperator_81aa5c99f37c690f/"
OPERATORS = {ROLE_PREFIX + "gavin", ROLE_PREFIX + "gavin-admin", ROLE_PREFIX + "pranav"}


class QueuePriorityError(ValueError):
    """Operator-facing messages containing only public configuration details."""


class SelectionCommitted(QueuePriorityError):
    """The database committed but the release hold could not be confirmed."""


def _ready_batches(batches):
    from scripts.collection_evaluation_readiness import ready_batches
    return ready_batches(batches)


def _guard(windows, apply):
    if not apply:
        return nullcontext()
    from lab_arena.collection_base_skills import ROSTERS
    from scripts.collection_queue_receipts import _unique, _reject_constant

    from lab_arena.collection_sales_index import BATCHES
    from lab_arena.collection_sales_recovery_index import BATCHES as first_turn, HISTORY_BATCHES
    recoveries = first_turn | HISTORY_BATCHES
    known = {r.batch_id() for r in ROSTERS}
    check = set()
    for receipt, _ in windows:
        doc = json.loads(receipt, object_pairs_hook=_unique, parse_constant=_reject_constant)
        if not isinstance(doc, dict) or not isinstance(doc.get("slots"), list) or any(
                not isinstance(row, list) or not row or not isinstance(row[0], str) for row in doc["slots"]):
            raise QueuePriorityError("Invalid receipt slots")
        batches = {row[0] for row in doc["slots"]}
        # A stale local checkout cannot turn a new skill scope into an ordinary draw.
        if str(doc.get("scope", "")).startswith("base-skills-") and not batches <= known:
            raise QueuePriorityError("Unknown skill roster. Sync the operator checkout first.")
        if str(doc.get("scope", "")).startswith("sales-1000-") and not batches <= BATCHES.keys():
            raise QueuePriorityError("Unknown Sales 1000 roster. Sync the operator checkout first.")
        if str(doc.get("scope", "")).startswith("sales468-") and not batches <= recoveries.keys():
            raise QueuePriorityError("Unknown or held Sales recovery roster.")
        check.update(recoveries.keys() & batches)
        check.update(BATCHES.keys() & batches)
        check.update(known & batches)
    return _ready_batches(check) if check else nullcontext()


def change_priority(receipt, port, ca_file, apply, *, expected_additions=None):
    return change_windows([(receipt, expected_additions)], port, ca_file, apply)[0]


def change_windows(windows, port, ca_file, apply):
    """Hold the live release steady until all reviewed sibling windows commit together."""
    windows = tuple(windows)
    if not windows or (len(windows) > 1 and any(type(n) is not int or n <= 0 for _, n in windows)):
        raise QueuePriorityError("A pack needs exact per-window limits")
    if not 1 <= port <= 65535 or not ca_file.is_file():
        raise QueuePriorityError("An existing localhost tunnel and regional RDS CA file are required")
    session = gateway_iam_session(profile=DEFAULT_PROFILE)
    identity = session.client("sts", config=AWS_CLIENT_CONFIG).get_caller_identity()
    if identity["Arn"] not in OPERATORS:
        raise QueuePriorityError("Use the approved LabOperator session for Gavin or Pranav")
    secrets = session.client("secretsmanager", region_name=REGION, config=AWS_CLIENT_CONFIG)
    value = secrets.get_secret_value(SecretId=SECRET, VersionStage="AWSCURRENT")
    if value.get("Name") != SECRET or not value.get("SecretString"):
        raise QueuePriorityError("Queue credential is unavailable")
    with _guard(windows, apply) as ensure_live, closing(psycopg2.connect(
        host=HOST, hostaddr="127.0.0.1", port=port, user=DB_USER, dbname="postgres",
        password=value["SecretString"], sslmode="verify-full", sslrootcert=str(ca_file.resolve()),
        connect_timeout=10, application_name="arena_queue_" + identity["Arn"].rsplit("/", 1)[1],
    )) as conn:
        conn.set_session(isolation_level="READ COMMITTED", readonly=not apply)
        with conn, conn.cursor() as cur:
            cur.execute("SET LOCAL lock_timeout='4s'")
            cur.execute("SET LOCAL statement_timeout='30s'")
            results = []
            for receipt, expected_additions in windows:
                cur.execute("SELECT arena_ops.prioritize_registered_draws(%s, %s)", (receipt, apply))
                outcome = cur.fetchone()[0]
                # Validate under the same transaction so a race rolls back the audit and writes.
                if expected_additions is not None and (
                    type(expected_additions) is not int or expected_additions <= 0 or outcome["applied"] is not apply
                    or outcome["scope_sha256"] != hashlib.sha256(receipt.encode()).hexdigest()
                    or outcome["slot_count"] != expected_additions
                    or (apply and outcome["changed_count"] != expected_additions)
                    or outcome["action_counts"] != {"add": expected_additions}
                ):
                    raise QueuePriorityError("Refill window changed before commit")
                results.append(outcome)
            if ensure_live is not None:
                ensure_live()
        # A pong before COMMIT cannot attest to the lock during COMMIT. The
        # same process must still hold both locks after the transaction exits.
        if ensure_live is not None:
            try:
                ensure_live()
            except (OSError, ValueError):
                raise SelectionCommitted(
                    "Selection committed but the release lock is unconfirmed. "
                    "Do not resubmit. Check the native audit and live release."
                ) from None
        return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--receipt", type=Path, required=True)
    parser.add_argument("--local-port", type=int, required=True)
    parser.add_argument("--ca-file", type=Path, required=True)
    parser.add_argument("--apply", action="store_true")
    args = parser.parse_args()
    try:
        with args.receipt.open("rb") as f:
            raw = f.read(2 * 1024 * 1024 + 1)
        if not 0 < len(raw) <= 2 * 1024 * 1024:
            raise QueuePriorityError("Receipt must be between 1 byte and 2 MiB")
        result = change_priority(raw.decode("utf-8"), args.local_port, args.ca_file, args.apply)
    except (QueuePriorityError, GatewayIamSessionError) as exc:
        print(str(exc), file=sys.stderr)
        return 1
    except (OSError, ValueError, BotoCoreError, ClientError, psycopg2.Error) as exc:
        # Provider messages and query parameters can contain private receipt data.
        code = exc.pgcode if isinstance(exc, psycopg2.Error) else type(exc).__name__
        print(f"Queue request failed ({code or 'database connection'}). Preview before retrying.", file=sys.stderr)
        return 1
    print(json.dumps({"receipt_sha256": hashlib.sha256(raw).hexdigest(), "result": result}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
